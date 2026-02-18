"""
Late Fusion BoW Pipeline
========================
Each feature modality (SIFT, LBP, Color, Gabor) has its own:
  - BoW vocabulary (KMeans)
  - Classifier (SVM)
Final prediction = majority vote across modality classifiers.
"""

import os, time, warnings
import numpy as np
import cv2
from glob import glob
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from skimage import segmentation, color, filters, morphology, feature as skf
from skimage.measure import regionprops
from skimage.util import img_as_float
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfTransformer

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CFG = dict(
    train_root   = "../exam_dataset/valid/",
    test_root    = "../exam_dataset/test_degradato/",
    imsize       = 224,

    n_segments   = 400,
    compactness  = 20,
    
    k            = 150,     # BoW vocab size per modality
    n_jobs       = -1,
    rf_n_estimators = 300,
    rf_max_depth    = None,
    lbp_p        = 8,
    lbp_r        = 1,
    lbp_bins     = 32,
)

# Gabor kernel bank (4 orientations × 2 scales = 8 kernels)
GABOR_KERNELS = [
    cv2.getGaborKernel((21, 21), sigma, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]
    for sigma in [1, 3]
]

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_dataset(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    data = []
    for cls in classes:
        files = glob(os.path.join(root, cls, "*.[jJ][pP]*[gG]")) + \
                glob(os.path.join(root, cls, "*.png"))
        data.extend((f, cls) for f in files)
    print(f"[{root}] {len(data)} images | classes: {classes}")
    return data, classes


# ─────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess(path, imsize):
    im = cv2.imread(path)
    if im is None:
        return None
    h, w = im.shape[:2]
    if h > imsize and w > imsize:
        t, l = (h - imsize) // 2, (w - imsize) // 2
        return im[t:t+imsize, l:l+imsize]
    return cv2.resize(im, (imsize, imsize))


# ─────────────────────────────────────────────────────────────
# SUPERPIXEL CENTROIDS
# ─────────────────────────────────────────────────────────────
def get_centroids(rgb, n_segments, compactness):
    labels = segmentation.slic(rgb, n_segments=n_segments,
                                compactness=compactness, start_label=1)
    regions = regionprops(labels)
    if not regions:
        return labels, np.zeros((0, 2), dtype=np.float32)
    # regionprops gives (row, col) → flip to (x, y)
    centroids = np.array([r.centroid[::-1] for r in regions], dtype=np.float32)
    return labels, centroids


# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS  (one function per modality)
# ─────────────────────────────────────────────────────────────
def _region_mask(labels, x, y):
    xi = int(np.clip(x, 0, labels.shape[1] - 1))
    yi = int(np.clip(y, 0, labels.shape[0] - 1))
    return labels == labels[yi, xi]


def feat_sift_one_point(gray, centroids, labels, **_):
    sift = cv2.SIFT_create()
    out = []
    for x, y in centroids:
        kp = cv2.KeyPoint(float(x), float(y), 16)
        _, desc = sift.compute(gray, [kp])
        v = desc[0].astype(np.float32) if desc is not None else np.zeros(128, np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)   # (N, 128)


def feat_sift(gray, centroids, labels, **_):
    sift = cv2.SIFT_create()
    out = []
    
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != 0]
    
    label_to_indices = {}
    if len(unique_labels) < 5000:
        for l in unique_labels:
            # np.where returns (rows, cols)
            ys, xs = np.where(labels == l)
            # Stack and subsample immediately to save memory
            pts = np.column_stack((ys, xs))[::5] 
            label_to_indices[l] = pts
    else:
        raise ValueError("Too many unique labels for optimized path. Use original pixel iteration.")

    for i, (x, y) in enumerate(centroids):
        # Safety clip for centroid coordinates
        cy = int(np.clip(y, 0, labels.shape[0] - 1))
        cx = int(np.clip(x, 0, labels.shape[1] - 1))
        
        lbl = labels[cy, cx]
        
        # If centroid falls on background or unknown label
        if lbl == 0 or lbl not in label_to_indices:
            out.append(np.zeros(128, dtype=np.float32))
            continue
            
        region_pts = label_to_indices[lbl]
        
        if len(region_pts) > 0:
            # Create Keypoints
            # OpenCV KeyPoint expects (x, y), region_pts has (row/y, col/x)
            kps = [cv2.KeyPoint(float(c), float(r), 16) for r, c in region_pts]
            
            # Compute Descriptors
            _, descs = sift.compute(gray, kps)
            
            if descs is not None and len(descs) > 0:
                # Mean Pooling
                v = np.mean(descs, axis=0).astype(np.float32)
                
                # RootSIFT: L1 Normalize -> Sqrt
                v_sum = np.sum(v)
                if v_sum > 0:
                    v /= v_sum
                    v = np.sqrt(v)
                else:
                    v = np.zeros(128, np.float32)
            else:
                v = np.zeros(128, np.float32)
        else:
            v = np.zeros(128, np.float32)
            
        # Final L2 Normalization
        norm = np.linalg.norm(v)
        if norm > 0:
            v /= norm
        out.append(v)
    return np.array(out, dtype=np.float32)

def feat_lbp(gray, centroids, labels, lbp_p, lbp_r, lbp_bins, **_):
    lbp_img = skf.local_binary_pattern(gray, P=lbp_p, R=lbp_r, method='ror')
    out = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        vals = lbp_img[mask]
        h, _ = np.histogram(vals, bins=lbp_bins, range=(0, lbp_bins))
        h = h.astype(np.float32) / (h.sum() + 1e-7)
        out.append(h)
    return np.array(out, dtype=np.float32)   # (N, lbp_bins)


def feat_color(gray, centroids, labels, **_):
    """Mean LAB + mean hue per superpixel region."""
    # Recover BGR from gray is not possible; caller must pass bgr separately.
    # We store bgr in the closure via a wrapper — see extract_all_modalities.
    raise NotImplementedError("use _feat_color_impl")


def _feat_color_impl(bgr, centroids, labels):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Simple white balance (gray world)
    img_f = img_as_float(rgb)
    img_f /= img_f.mean(axis=(0, 1), keepdims=True).clip(1e-7)
    img_f = img_f.clip(0, 1)
    lab = color.rgb2lab(img_f)
    a, b_ch = lab[:, :, 1], lab[:, :, 2]
    hue = np.arctan2(b_ch, a)
    out = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        if mask.any():
            v = np.array([lab[mask, 0].mean(), lab[mask, 1].mean(),
                          lab[mask, 2].mean(), hue[mask].mean()], np.float32)
        else:
            v = np.zeros(4, np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)   # (N, 4)


def feat_gabor(gray, centroids, labels, **_):
    responses = [cv2.filter2D(gray, cv2.CV_32F, k) for k in GABOR_KERNELS]
    out = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        if mask.any():
            v = np.array([r[mask].mean() for r in responses], np.float32)
        else:
            v = np.zeros(len(GABOR_KERNELS), np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)   # (N, 8)


# ─────────────────────────────────────────────────────────────
# EXTRACT ALL MODALITIES FOR ONE IMAGE
# Returns dict: modality_name → (N_centroids, feat_dim) array
# ─────────────────────────────────────────────────────────────
def extract_all_modalities(path, cfg):
    bgr = preprocess(path, cfg["imsize"])
    if bgr is None:
        return None

    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    labels, centroids = get_centroids(rgb, cfg["n_segments"], cfg["compactness"])

    if centroids.shape[0] == 0:
        return None

    return {
        "sift":  feat_sift(gray, centroids, labels),
        "lbp":   feat_lbp(gray, centroids, labels,
                          lbp_p=cfg["lbp_p"], lbp_r=cfg["lbp_r"], lbp_bins=cfg["lbp_bins"]),
        "color": _feat_color_impl(bgr, centroids, labels),
        "gabor": feat_gabor(gray, centroids, labels),
    }


def _worker(path, label, label_map, cfg):
    feats = extract_all_modalities(path, cfg)
    return feats, label_map[label]


# ─────────────────────────────────────────────────────────────
# VOCABULARY + BOW
# ─────────────────────────────────────────────────────────────
def build_vocabulary(all_descs, k):
    """Fit KMeans on stacked descriptors. Returns cluster centers."""
    km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=300)
    km.fit(all_descs)
    return km.cluster_centers_


def descs_to_bow_dep(descs, vocab, k):
    """Assign descriptors to visual words → normalized histogram."""
    if descs is None or len(descs) == 0:
        return np.zeros(k, np.float32)
    D = cdist(descs.astype(np.float64), vocab.astype(np.float64))
    words = D.argmin(axis=1)
    h = np.bincount(words, minlength=k).astype(np.float32)
    return h / (h.sum() + 1e-7) # Normalize with equal weight all the word!

def descs_to_bow_raw(descs, vocab, k):
    """Returns raw frequency counts for TF-IDF processing."""
    if descs is None or len(descs) == 0:
        return np.zeros(k, np.float32)
    
    # Use cdist for assignment
    D = cdist(descs.astype(np.float64), vocab.astype(np.float64))
    words = D.argmin(axis=1)
    
    # Return count vector (not normalized)
    return np.bincount(words, minlength=k).astype(np.float32)

# ─────────────────────────────────────────────────────────────
# MODALITY PIPELINE  (vocab + bow + classifier per modality)
# ─────────────────────────────────────────────────────────────


class ModalityPipeline:
    def __init__(self, name, k, n_estimators, max_depth):
        self.name         = name
        self.k            = k
        self.n_estimators = n_estimators
        self.max_depth    = max_depth
        self.vocab        = None
        self.clf          = None
        # NEW: The TF-IDF logic
        self.tfidf        = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)

    def fit_vocab(self, desc_list):
        stacked = np.vstack([d for d in desc_list if d is not None and len(d)])
        print(f"  [{self.name}] Fitting vocab on {stacked.shape} descriptors...")
        self.vocab = build_vocabulary(stacked, self.k)

    def make_bow(self, desc_list, is_training=False):
        # 1. Generate standard histograms (counts)
        raw_bow = np.array([descs_to_bow_raw(d, self.vocab, self.k) for d in desc_list],
                           dtype=np.float32)
        
        # 2. Apply TF-IDF
        if is_training:
            # Learn the IDF weights from the training set
            transformed_bow = self.tfidf.fit_transform(raw_bow).toarray()
        else:
            # Apply learned weights to test set (don't re-learn!)
            transformed_bow = self.tfidf.transform(raw_bow).toarray()
            
        return transformed_bow

    def fit_classifier(self, bow_matrix, labels):
        self.clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        self.clf.fit(bow_matrix, labels)


# ─────────────────────────────────────────────────────────────
# LATE FUSION
# ─────────────────────────────────────────────────────────────
def late_fusion_predict(pipelines, test_bows):
    """Average probability vectors across modalities → argmax."""
    proba_sum = None
    for pipe in pipelines:
        bow = test_bows[pipe.name]
        p = pipe.clf.predict_proba(bow)
        proba_sum = p if proba_sum is None else proba_sum + p
    return np.argmax(proba_sum, axis=1)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Load paths ───────────────────────────────────────────
    train_data, class_names = load_dataset(CFG["train_root"])
    test_data,  _           = load_dataset(CFG["test_root"])
    label_map = {c: i for i, c in enumerate(class_names)}
    test_data = [(p, l) for p, l in test_data if l in label_map]
    n_classes = len(class_names)

    modality_names = ["sift", "lbp", "color", "gabor"]
    pipelines = {m: ModalityPipeline(m, CFG["k"], CFG["rf_n_estimators"], CFG["rf_max_depth"])
                 for m in modality_names}

    # ── Extract train features (parallel) ────────────────────
    print("\n=== Extracting TRAIN features ===")
    t0 = time.time()
    results = Parallel(n_jobs=CFG["n_jobs"], verbose=5)(
        delayed(_worker)(p, l, label_map, CFG) for p, l in train_data
    )
    print(f"  Done in {time.time()-t0:.1f}s")

    valid = [(feats, lbl) for feats, lbl in results if feats is not None]
    train_feats  = [f for f, _ in valid]   # list of dicts
    train_labels = np.array([l for _, l in valid], dtype=np.int32)

    # ── Per-modality: vocab → BoW → classifier ───────────────
    print("\n=== Training per-modality pipelines ===")
    train_bows = {}
    for name, pipe in pipelines.items():
        desc_list = [f[name] for f in train_feats]
        pipe.fit_vocab(desc_list)
        bow_tr = pipe.make_bow(desc_list, True)
        pipe.fit_classifier(bow_tr, train_labels)
        train_bows[name] = bow_tr
        print(f"  [{name}] classifier trained")

    # ── Extract test features (parallel) ─────────────────────
    print("\n=== Extracting TEST features ===")
    t0 = time.time()
    test_results = Parallel(n_jobs=CFG["n_jobs"], verbose=5)(
        delayed(_worker)(p, l, label_map, CFG) for p, l in test_data
    )
    print(f"  Done in {time.time()-t0:.1f}s")

    valid_te = [(feats, lbl) for feats, lbl in test_results if feats is not None]
    test_feats  = [f for f, _ in valid_te]
    test_labels = np.array([l for _, l in valid_te], dtype=np.int32)

    # ── BoW for each test modality ────────────────────────────
    test_bows = {name: pipe.make_bow([f[name] for f in test_feats])
                 for name, pipe in pipelines.items()}

    # ── Late fusion predict ───────────────────────────────────
    print("\n=== Late Fusion Prediction ===")
    predicted = late_fusion_predict(list(pipelines.values()), test_bows)

    # ── Evaluate ─────────────────────────────────────────────
    CM      = confusion_matrix(test_labels, predicted)
    CM_norm = CM.astype(np.float64) / CM.sum(axis=1, keepdims=True)
    acc     = np.diag(CM_norm).mean()

    print(f"\nNormalized Confusion Matrix:\n{np.round(CM_norm, 3)}")
    print(f"\nAccuracy (mean diagonal): {acc:.4f}  ({acc*100:.2f}%)")

    # Also print per-modality accuracy for comparison
    print("\n=== Per-modality accuracy ===")
    for name, pipe in pipelines.items():
        bow = test_bows[name]
        pred_m = pipe.clf.predict(bow)
        cm_m   = confusion_matrix(test_labels, pred_m)
        acc_m  = np.diag(cm_m.astype(float) / cm_m.sum(axis=1, keepdims=True)).mean()
        print(f"  [{name}]  {acc_m*100:.2f}%")

    # ── Confusion matrix plot ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(8, n_classes), max(7, n_classes)))
    im = ax.imshow(CM_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title=f"Late Fusion — Accuracy {acc*100:.2f}%",
           xlabel="Predicted", ylabel="True",
           xticks=range(n_classes), yticks=range(n_classes))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    thresh = CM_norm.max() / 2
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{CM_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if CM_norm[i, j] > thresh else "black", fontsize=7)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=130)
    plt.show()
    print("Saved → confusion_matrix.png")