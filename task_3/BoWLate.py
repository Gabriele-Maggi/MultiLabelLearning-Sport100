"""
Late Fusion BoW Pipeline
========================
Each feature modality (SIFT, LBP, Color, Gabor) has its own:
  - BoW vocabulary (KMeans)
  - Classifier (RF + TF-IDF)
Final prediction = average probability across modality classifiers.

Caching: extracted features and trained pipelines are saved to CACHE_DIR.
         Delete the cache folder (or change CFG) to force recomputation.
"""

import os, time, warnings, hashlib, pickle
import numpy as np
import cv2
from glob import glob
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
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
DEBUG_MAX  = 5
_dbg_count = 0

def _dbg_save(tag, img, is_rgb=False):
    global _dbg_count
    if not DEBUG or _dbg_count >= DEBUG_MAX:
        return
    os.makedirs(DEBUG_DIR, exist_ok=True)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if is_rgb else img
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{_dbg_count:03d}_{tag}.jpg"), img)

def _dbg_superpixels(rgb_f, labels, tag="superpixels"):
    global _dbg_count
    if not DEBUG or _dbg_count >= DEBUG_MAX:
        return
    os.makedirs(DEBUG_DIR, exist_ok=True)
    from skimage.segmentation import mark_boundaries
    vis = mark_boundaries(np.clip(rgb_f, 0, 1), labels, color=(1, 0, 0))
    vis_bgr = cv2.cvtColor((vis * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{_dbg_count:03d}_{tag}.jpg"), vis_bgr)
    _dbg_count += 1   # increment ONCE per image, after last debug save

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CFG = dict(
    train_root      = "../exam_dataset/valid/",
    test_root       = "../exam_dataset/test_degradato/",
    imsize          = 224,
    n_segments      = 300,
    compactness     = 30,
    k               = 150,
    n_jobs          = -1,
    rf_n_estimators = 300,
    rf_max_depth    = None,
    lbp_p           = 8,
    lbp_r           = 1,
    lbp_bins        = 64,
    n_augment       = 3,    # augmented copies per training image (+ 1 original)
)

CACHE_DIR = "cache"

# ─────────────────────────────────────────────────────────────
# CACHE HELPERS
# A stable key derived from CFG so changing params busts cache.
# ─────────────────────────────────────────────────────────────
def _cfg_hash(cfg):
    """Short hash of CFG dict for cache invalidation."""
    raw = str(sorted(cfg.items())).encode()
    return hashlib.md5(raw).hexdigest()[:10]

def _cache_path(name, cfg):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{name}_{_cfg_hash(cfg)}.pkl")

def cache_save(name, obj, cfg):
    path = _cache_path(name, cfg)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    print(f"  [cache] saved → {path}")

def cache_load(name, cfg):
    path = _cache_path(name, cfg)
    if os.path.exists(path):
        print(f"  [cache] loading ← {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

# ─────────────────────────────────────────────────────────────
# GABOR KERNELS
# ─────────────────────────────────────────────────────────────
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
# WHITE BALANCE  –  white-patch (flat-area max scaling)
# ─────────────────────────────────────────────────────────────
def gray_edge(image, dilation_radius=3, threshold=0.1, use_flat_areas=True):
    """Input: uint8 or float RGB.  Output: float [0,1] RGB + mask."""
    img_float = img_as_float(image)
    gray_u8   = cv2.cvtColor(
        (np.clip(img_float, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
    )
    
    gray          = gray_u8.astype(np.float64) / 255.0
    gradient      = filters.sobel(gray)
    expanded      = morphology.dilation(gradient, morphology.disk(dilation_radius))
    norm_gradient = expanded / (expanded.max() + 1e-8)
    mask          = norm_gradient < threshold if use_flat_areas else norm_gradient >= threshold
    balanced      = np.zeros_like(img_float)

    masked_pixels = img_float[mask]
    
    if masked_pixels.size == 0:
        return img_float, mask

    channel_means = np.mean(masked_pixels, axis=0)  
    target_gray   = np.mean(channel_means)       

    for c in range(3):
        ch_mean = channel_means[c]
        scale = target_gray / ch_mean if ch_mean > 0 else 1.0
        balanced[:, :, c] = np.clip(img_float[:, :, c] * scale, 0, 1)
    return balanced, mask

# ─────────────────────────────────────────────────────────────
# DATA AUGMENTATION  –  illuminant shift + bloom
# ─────────────────────────────────────────────────────────────

def augment_bgr(bgr: np.ndarray) -> np.ndarray:
    """Random gain + gamma + color bias uint8 BGR image."""
    rng = np.random.default_rng()
    out = bgr.astype(np.float32)

    # 1. Per-channel gain (colored illuminant)
    out *= rng.uniform(0.6, 1.6, size=3).astype(np.float32)
    out  = np.clip(out, 0, 255)

    # 2. Gamma (exposure)
    out = 255.0 * (out / 255.0) ** rng.uniform(0.6, 1.5)

    # 3. Color bias (cast)
    out += rng.uniform(-30, 30, size=3).astype(np.float32)
    out  = np.clip(out, 0, 255).astype(np.uint8)

    return out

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
    unique_labels    = np.unique(labels)[1:]   # skip 0
    label_to_indices = {
        l: np.column_stack(np.where(labels == l))[::5]
        for l in unique_labels
    }
    for x, y in centroids:
        cy, cx = int(np.clip(y, 0, labels.shape[0]-1)), int(np.clip(x, 0, labels.shape[1]-1))
        lbl    = labels[cy, cx]
        if lbl == 0 or lbl not in label_to_indices or len(label_to_indices[lbl]) == 0:
            out.append(np.zeros(128, np.float32)); continue
        kps = [cv2.KeyPoint(float(c), float(r), 16) for r, c in label_to_indices[lbl]]
        _, descs = sift.compute(gray, kps)
        if descs is not None and len(descs):
            v = np.mean(descs, axis=0).astype(np.float32)
            s = v.sum()
            v = np.sqrt(v / s) if s > 0 else np.zeros(128, np.float32)
        else:
            v = np.zeros(128, np.float32)
        n = np.linalg.norm(v)
        out.append(v / n if n > 0 else v)
    return np.array(out, dtype=np.float32)


def feat_lbp(gray, centroids, labels, lbp_p, lbp_r, lbp_bins, **_):
    lbp_img = skf.local_binary_pattern(gray, P=lbp_p, R=lbp_r, method='ror')
    out = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        h, _ = np.histogram(lbp_img[mask], bins=lbp_bins, range=(0, lbp_bins))
        out.append(h.astype(np.float32) / (h.sum() + 1e-7))
    return np.array(out, dtype=np.float32)


def _feat_color_impl(bgr, centroids, labels):
    lab = color.rgb2lab(img_as_float(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    hue = np.arctan2(lab[:, :, 2], lab[:, :, 1])
    out = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        v    = np.array([lab[mask, 0].mean(), lab[mask, 1].mean(),
                         lab[mask, 2].mean(), hue[mask].mean()], np.float32) if mask.any() \
               else np.zeros(4, np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)


def feat_gabor(gray, centroids, labels, **_):
    responses = [cv2.filter2D(gray, cv2.CV_32F, k) for k in GABOR_KERNELS]
    out = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        v    = np.array([r[mask].mean() for r in responses], np.float32) if mask.any() \
               else np.zeros(len(GABOR_KERNELS), np.float32)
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

    # 1. White balance
    rgb_raw  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_f, _ = gray_edge(rgb_raw)
    bgr_wb   = cv2.cvtColor(
        (np.clip(rgb_f, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
    )

    _dbg_save("1_original",       bgr)
    _dbg_save("2_white_balanced", bgr_wb)

    # 2. Optional augmentation (includes bloom)
    if augment:
        bgr_wb = augment_bgr(bgr_wb)
        _dbg_save("3_augmented", bgr_wb)

    # 3. Derive working images
    rgb  = cv2.cvtColor(bgr_wb, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_wb, cv2.COLOR_BGR2GRAY)

    # 4. Superpixels
    rgb_f_final       = img_as_float(rgb)
    labels, centroids = get_centroids(rgb_f_final, cfg["n_segments"], cfg["compactness"])
    if centroids.shape[0] == 0:
        return None

    _dbg_superpixels(rgb_f_final, labels, "4_superpixels")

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
    words = cdist(descs.astype(np.float64), vocab.astype(np.float64)).argmin(axis=1)
    return np.bincount(words, minlength=k).astype(np.float32)

# ─────────────────────────────────────────────────────────────
# MODALITY PIPELINE
# ─────────────────────────────────────────────────────────────
class ModalityPipeline:
    def __init__(self, name, k, n_estimators, max_depth):
        self.name, self.k           = name, k
        self.n_estimators           = n_estimators
        self.max_depth              = max_depth
        self.vocab, self.clf        = None, None
        self.tfidf                  = TfidfTransformer(norm='l2', use_idf=True, smooth_idf=True)

    def fit_vocab(self, desc_list):
        stacked = np.vstack([d for d in desc_list if d is not None and len(d)])
        print(f"  [{self.name}] Fitting vocab on {stacked.shape} descriptors...")
        self.vocab = build_vocabulary(stacked, self.k)

    def make_bow(self, desc_list, is_training=False):
        raw = np.array([descs_to_bow_raw(d, self.vocab, self.k) for d in desc_list],
                       dtype=np.float32)
        return (self.tfidf.fit_transform(raw) if is_training
                else self.tfidf.transform(raw)).toarray()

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

    train_data, class_names = load_dataset(CFG["train_root"])
    test_data,  _           = load_dataset(CFG["test_root"])
    label_map = {c: i for i, c in enumerate(class_names)}
    test_data = [(p, l) for p, l in test_data if l in label_map]
    n_classes = len(class_names)

    modality_names = ["sift", "lbp", "color", "gabor"]

    # ── TRAIN FEATURES ───────────────────────────────────────
    cached = cache_load("train_feats", CFG)
    if cached is not None:
        train_feats, train_labels = cached
        print(f"  Loaded {len(train_feats)} train feature dicts from cache.")
    else:
        print("\n=== Extracting TRAIN features ===")
        t0 = time.time()
        train_jobs = [(p, l, False) for p, l in train_data] + \
                     [(p, l, True)  for p, l in train_data] * CFG["n_augment"]
        print(f"  Dataset expanded: {len(train_data)} → {len(train_jobs)} "
              f"(1 original + {CFG['n_augment']} augmented copies each)")
        results = Parallel(n_jobs=CFG["n_jobs"], verbose=5)(
            delayed(_worker)(p, l, label_map, CFG, aug) for p, l, aug in train_jobs
        )
        print(f"  Done in {time.time()-t0:.1f}s")
        valid        = [(f, lb) for f, lb in results if f is not None]
        train_feats  = [f for f, _ in valid]
        train_labels = np.array([lb for _, lb in valid], dtype=np.int32)
        cache_save("train_feats", (train_feats, train_labels), CFG)

    # ── PIPELINES (vocab + BoW + classifiers) ────────────────
    cached_pipes = cache_load("pipelines", CFG)
    if cached_pipes is not None:
        pipelines  = cached_pipes
        # Re-build train_bows from cached features + cached vocab (needed for nothing
        # at inference, but kept for symmetry / per-modality train acc if desired)
        print("  Loaded trained pipelines from cache.")
    else:
        pipelines = {m: ModalityPipeline(m, CFG["k"], CFG["rf_n_estimators"], CFG["rf_max_depth"])
                     for m in modality_names}
        print("\n=== Training per-modality pipelines ===")
        for name, pipe in pipelines.items():
            desc_list = [f[name] for f in train_feats]
            pipe.fit_vocab(desc_list)
            bow_tr = pipe.make_bow(desc_list, is_training=True)
            pipe.fit_classifier(bow_tr, train_labels)
            print(f"  [{name}] classifier trained")
        cache_save("pipelines", pipelines, CFG)

    # ── TEST FEATURES ─────────────────────────────────────────
    cached_te = cache_load("test_feats", CFG)
    if cached_te is not None:
        test_feats, test_labels = cached_te
        print(f"  Loaded {len(test_feats)} test feature dicts from cache.")
    else:
        print("\n=== Extracting TEST features ===")
        t0 = time.time()
        test_results = Parallel(n_jobs=CFG["n_jobs"], verbose=5)(
            delayed(_worker)(p, l, label_map, CFG) for p, l in test_data
        )
        print(f"  Done in {time.time()-t0:.1f}s")
        valid_te    = [(f, lb) for f, lb in test_results if f is not None]
        test_feats  = [f for f, _ in valid_te]
        test_labels = np.array([lb for _, lb in valid_te], dtype=np.int32)
        cache_save("test_feats", (test_feats, test_labels), CFG)

    # ── TEST BOW + PREDICT ────────────────────────────────────
    test_bows = {name: pipelines[name].make_bow([f[name] for f in test_feats])
                 for name in modality_names}

    print("\n=== Late Fusion Prediction ===")
    predicted = late_fusion_predict(list(pipelines.values()), test_bows)

    # ── EVALUATE ──────────────────────────────────────────────
    CM      = confusion_matrix(test_labels, predicted)
    CM_norm = CM.astype(np.float64) / CM.sum(axis=1, keepdims=True)
    acc     = np.diag(CM_norm).mean()

    print(f"\nNormalized Confusion Matrix:\n{np.round(CM_norm, 3)}")
    print(f"\nAccuracy (mean diagonal): {acc:.4f}  ({acc*100:.2f}%)")

    print("\n=== Per-modality accuracy ===")
    for name in modality_names:
        pred_m = pipelines[name].clf.predict(test_bows[name])
        cm_m   = confusion_matrix(test_labels, pred_m)
        acc_m  = np.diag(cm_m.astype(float) / cm_m.sum(axis=1, keepdims=True)).mean()
        print(f"  [{name}]  {acc_m*100:.2f}%")

    # ── CONFUSION MATRIX PLOT ─────────────────────────────────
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