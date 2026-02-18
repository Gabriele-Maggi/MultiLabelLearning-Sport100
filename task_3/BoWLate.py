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
# DEBUG  –  set to True to save diagnostic images in ./debug/
# ─────────────────────────────────────────────────────────────
DEBUG      = False
DEBUG_DIR  = "debug"
DEBUG_MAX  = 5          # how many images to visualise (first N only)
_dbg_count = 0          # internal counter, do not edit

def _dbg_save(tag, img_bgr_or_rgb, is_rgb=False):
    """Save a debug image if DEBUG=True and we haven't hit DEBUG_MAX yet."""
    global _dbg_count
    if not DEBUG or _dbg_count >= DEBUG_MAX:
        return
    os.makedirs(DEBUG_DIR, exist_ok=True)
    img = cv2.cvtColor(img_bgr_or_rgb, cv2.COLOR_RGB2BGR) if is_rgb else img_bgr_or_rgb
    # float [0,1] → uint8
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    path = os.path.join(DEBUG_DIR, f"{_dbg_count:03d}_{tag}.jpg")
    cv2.imwrite(path, img)

def _dbg_superpixels(rgb_f, labels, tag="superpixels"):
    """Overlay superpixel boundaries on the image and save."""
    global _dbg_count
    if not DEBUG or _dbg_count >= DEBUG_MAX:
        return
    os.makedirs(DEBUG_DIR, exist_ok=True)
    # skimage mark_boundaries expects float [0,1] rgb
    from skimage.segmentation import mark_boundaries
    vis = mark_boundaries(np.clip(rgb_f, 0, 1), labels, color=(1, 0, 0))
    vis_bgr = cv2.cvtColor((vis * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    path = os.path.join(DEBUG_DIR, f"{_dbg_count:03d}_{tag}.jpg")
    cv2.imwrite(path, vis_bgr)
    _dbg_count += 1         # increment ONCE per image after the last debug save

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CFG = dict(
    train_root   = "../exam_dataset/valid/",
    test_root    = "../exam_dataset/test_degradato/",
    imsize       = 224,

    n_segments   = 300,
    compactness  = 30,

    k            = 150,     # BoW vocab size per modality
    n_jobs       = -1,
    rf_n_estimators = 300,
    rf_max_depth    = None,

    lbp_p        = 8,
    lbp_r        = 1,
    lbp_bins     = 64,

    n_augment    = 3,       # augmented copies per training image (+ 1 original)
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
# WHITE BALANCE  –  white-patch algorithm (flat-area max scaling)
# ─────────────────────────────────────────────────────────────
def white_patch(image, dilation_radius=3, threshold=0.1, use_flat_areas=True):
    """
    Input : uint8 or float RGB image.
    Output: float [0,1] RGB balanced image + flat-area mask.
    """
    img_float = img_as_float(image)
    # Use OpenCV for grayscale so weights are correct regardless of channel order
    gray_u8 = cv2.cvtColor(
        (np.clip(img_float, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
    )
    gray = gray_u8.astype(np.float64) / 255.0

    gradient        = filters.sobel(gray)
    selem           = morphology.disk(dilation_radius)
    expanded        = morphology.dilation(gradient, selem)
    norm_gradient   = expanded / (expanded.max() + 1e-8)

    mask = norm_gradient < threshold if use_flat_areas else norm_gradient >= threshold
    balanced = np.zeros_like(img_float)

    if np.sum(mask) == 0:
        return img_float, mask

    for c in range(3):
        ch        = img_float[:, :, c]
        ch_max    = ch[mask].max() if ch[mask].size > 0 else 1.0
        ch_max    = ch_max if ch_max > 0 else 1.0
        balanced[:, :, c] = np.clip(ch / ch_max, 0, 1)

    return balanced, mask


# ─────────────────────────────────────────────────────────────
# DATA AUGMENTATION  –  illuminant / color-imbalance focused
# ─────────────────────────────────────────────────────────────
def augment_bgr(bgr: np.ndarray) -> np.ndarray:
    """Random gain + gamma + bias on a uint8 BGR image."""
    rng = np.random.default_rng()
    out = bgr.astype(np.float32)
    out *= rng.uniform(0.6, 1.6, size=3).astype(np.float32)   # per-channel gain
    out  = np.clip(out, 0, 255)
    out  = 255.0 * (out / 255.0) ** rng.uniform(0.6, 1.5)     # gamma
    out += rng.uniform(-30, 30, size=3).astype(np.float32)     # color bias
    return np.clip(out, 0, 255).astype(np.uint8)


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
    labels  = segmentation.slic(rgb, n_segments=n_segments,
                                 compactness=compactness, start_label=1)
    regions = regionprops(labels)
    if not regions:
        return labels, np.zeros((0, 2), dtype=np.float32)
    centroids = np.array([r.centroid[::-1] for r in regions], dtype=np.float32)
    return labels, centroids


# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────
def _region_mask(labels, x, y):
    xi = int(np.clip(x, 0, labels.shape[1] - 1))
    yi = int(np.clip(y, 0, labels.shape[0] - 1))
    return labels == labels[yi, xi]


def feat_sift(gray, centroids, labels, **_):
    sift = cv2.SIFT_create()
    out  = []
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels != 0]
    label_to_indices = {}
    for l in unique_labels:
        ys, xs = np.where(labels == l)
        label_to_indices[l] = np.column_stack((ys, xs))[::5]

    for x, y in centroids:
        cy  = int(np.clip(y, 0, labels.shape[0] - 1))
        cx  = int(np.clip(x, 0, labels.shape[1] - 1))
        lbl = labels[cy, cx]
        if lbl == 0 or lbl not in label_to_indices:
            out.append(np.zeros(128, dtype=np.float32)); continue
        pts = label_to_indices[lbl]
        if len(pts) == 0:
            out.append(np.zeros(128, dtype=np.float32)); continue
        kps = [cv2.KeyPoint(float(c), float(r), 16) for r, c in pts]
        _, descs = sift.compute(gray, kps)
        if descs is not None and len(descs):
            v     = np.mean(descs, axis=0).astype(np.float32)
            v_sum = v.sum()
            if v_sum > 0:
                v /= v_sum; v = np.sqrt(v)
            else:
                v = np.zeros(128, np.float32)
        else:
            v = np.zeros(128, np.float32)
        n = np.linalg.norm(v)
        if n > 0: v /= n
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
    return np.array(out, dtype=np.float32)


def _feat_color_impl(bgr, centroids, labels):
    rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img_f = img_as_float(rgb)
    lab   = color.rgb2lab(img_f)
    a, b_ch = lab[:, :, 1], lab[:, :, 2]
    hue   = np.arctan2(b_ch, a)
    out   = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        if mask.any():
            v = np.array([lab[mask, 0].mean(), lab[mask, 1].mean(),
                          lab[mask, 2].mean(), hue[mask].mean()], np.float32)
        else:
            v = np.zeros(4, np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)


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
    return np.array(out, dtype=np.float32)


# ─────────────────────────────────────────────────────────────
# EXTRACT ALL MODALITIES FOR ONE IMAGE
# ─────────────────────────────────────────────────────────────
def extract_all_modalities(path, cfg, augment=False):
    bgr = preprocess(path, cfg["imsize"])
    if bgr is None:
        return None

    # ── 1. White balance (float RGB [0,1]) ──────────────────
    rgb_raw      = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_f, _     = white_patch(rgb_raw)

    # Convert back to uint8 BGR for augmentation and downstream use
    bgr_wb = cv2.cvtColor(
        (np.clip(rgb_f, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
    )

    # ── debug: original vs white-balanced ───────────────────
    _dbg_save("1_original", bgr)
    _dbg_save("2_white_balanced", bgr_wb)

    # ── 2. Optional augmentation ────────────────────────────
    if augment:
        bgr_wb = augment_bgr(bgr_wb)
        _dbg_save("3_augmented", bgr_wb)

    # ── 3. Derive rgb / gray from the final image ───────────
    rgb  = cv2.cvtColor(bgr_wb, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_wb, cv2.COLOR_BGR2GRAY)

    # ── 4. Superpixels ──────────────────────────────────────
    rgb_f_final        = img_as_float(rgb)
    labels, centroids  = get_centroids(rgb_f_final, cfg["n_segments"], cfg["compactness"])
    if centroids.shape[0] == 0:
        return None

    # ── debug: superpixel boundaries ────────────────────────
    _dbg_superpixels(rgb_f_final, labels, "4_superpixels")   # also increments counter

    return {
        "sift":  feat_sift(gray, centroids, labels),
        "lbp":   feat_lbp(gray, centroids, labels,
                          lbp_p=cfg["lbp_p"], lbp_r=cfg["lbp_r"], lbp_bins=cfg["lbp_bins"]),
        "color": _feat_color_impl(bgr_wb, centroids, labels),
        "gabor": feat_gabor(gray, centroids, labels),
    }


def _worker(path, label, label_map, cfg, augment=False):
    feats = extract_all_modalities(path, cfg, augment=augment)
    return feats, label_map[label]


# ─────────────────────────────────────────────────────────────
# VOCABULARY + BOW
# ─────────────────────────────────────────────────────────────
def build_vocabulary(all_descs, k):
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=5, max_iter=300)
    km.fit(all_descs)
    return km.cluster_centers_


def descs_to_bow_raw(descs, vocab, k):
    if descs is None or len(descs) == 0:
        return np.zeros(k, np.float32)
    D     = cdist(descs.astype(np.float64), vocab.astype(np.float64))
    words = D.argmin(axis=1)
    return np.bincount(words, minlength=k).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# MODALITY PIPELINE
# ─────────────────────────────────────────────────────────────
class ModalityPipeline:
    def __init__(self, name, k, n_estimators, max_depth):
        self.name         = name
        self.k            = k
        self.n_estimators = n_estimators
        self.max_depth    = max_depth
        self.vocab        = None
        self.clf          = None
        self.tfidf        = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)

    def fit_vocab(self, desc_list):
        stacked = np.vstack([d for d in desc_list if d is not None and len(d)])
        print(f"  [{self.name}] Fitting vocab on {stacked.shape} descriptors...")
        self.vocab = build_vocabulary(stacked, self.k)

    def make_bow(self, desc_list, is_training=False):
        raw_bow = np.array([descs_to_bow_raw(d, self.vocab, self.k) for d in desc_list],
                           dtype=np.float32)
        if is_training:
            return self.tfidf.fit_transform(raw_bow).toarray()
        return self.tfidf.transform(raw_bow).toarray()

    def fit_classifier(self, bow_matrix, labels):
        self.clf = RandomForestClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            class_weight="balanced", n_jobs=-1, random_state=42,
        )
        self.clf.fit(bow_matrix, labels)


# ─────────────────────────────────────────────────────────────
# LATE FUSION
# ─────────────────────────────────────────────────────────────
def late_fusion_predict(pipelines, test_bows):
    proba_sum = None
    for pipe in pipelines:
        p         = pipe.clf.predict_proba(test_bows[pipe.name])
        proba_sum = p if proba_sum is None else proba_sum + p
    return np.argmax(proba_sum, axis=1)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Load paths ───────────────────────────────────────────
    train_data, class_names = load_dataset(CFG["train_root"])
    test_data,  _           = load_dataset(CFG["test_root"])
    label_map  = {c: i for i, c in enumerate(class_names)}
    test_data  = [(p, l) for p, l in test_data if l in label_map]
    n_classes  = len(class_names)

    modality_names = ["sift", "lbp", "color", "gabor"]
    pipelines = {m: ModalityPipeline(m, CFG["k"], CFG["rf_n_estimators"], CFG["rf_max_depth"])
                 for m in modality_names}

    # ── Extract train features (1 clean + n_augment copies) ─
    print("\n=== Extracting TRAIN features ===")
    t0 = time.time()

    train_jobs = [(p, l, False) for p, l in train_data] + \
                 [(p, l, True)  for p, l in train_data] * CFG["n_augment"]
    print(f"  Dataset expanded: {len(train_data)} → {len(train_jobs)} samples "
          f"(1 original + {CFG['n_augment']} augmented copies each)")

    results = Parallel(n_jobs=CFG["n_jobs"], verbose=5)(
        delayed(_worker)(p, l, label_map, CFG, augment=aug) for p, l, aug in train_jobs
    )
    print(f"  Done in {time.time()-t0:.1f}s")

    valid        = [(feats, lbl) for feats, lbl in results if feats is not None]
    train_feats  = [f for f, _ in valid]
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

    # ── Extract test features ────────────────────────────────
    print("\n=== Extracting TEST features ===")
    t0 = time.time()
    test_results = Parallel(n_jobs=CFG["n_jobs"], verbose=5)(
        delayed(_worker)(p, l, label_map, CFG) for p, l in test_data
    )
    print(f"  Done in {time.time()-t0:.1f}s")

    valid_te    = [(feats, lbl) for feats, lbl in test_results if feats is not None]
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

    print("\n=== Per-modality accuracy ===")
    for name, pipe in pipelines.items():
        pred_m = pipe.clf.predict(test_bows[name])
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