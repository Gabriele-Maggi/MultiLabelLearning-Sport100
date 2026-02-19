"""
evaluate.py
===========
Runs inference on TWO datasets (clean test + degraded test) using the
saved model bundle from late_fusion_bow.py, then plots:
  - per-modality and fusion accuracy for each split
  - accuracy drop (clean → degraded) per modality and fusion

Usage
-----
  python evaluate.py                          # uses paths from model.pkl
  python evaluate.py --clean /path/clean \\
                     --degraded /path/deg  \\
                     --model model.pkl
"""

import os, sys, argparse, pickle, warnings
import numpy as np
import cv2
from glob import glob
from sklearn.metrics import confusion_matrix, classification_report
from scipy.spatial.distance import cdist
from skimage import segmentation, color, filters, morphology, feature as skf
from skimage.measure import regionprops
from skimage.util import img_as_float
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

GABOR_KERNELS = [
    cv2.getGaborKernel((21, 21), sigma, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]
    for sigma in [1, 3]
]

# ─────────────────────────────────────────────────────────────
# MODEL I/O
# ─────────────────────────────────────────────────────────────
def load_model(path="model_degraded.pkl"):
    if not os.path.exists(path):
        sys.exit(f"[error] model file not found: {path}\n"
                 "  Run late_fusion_bow.py first.")
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    print(f"[model] loaded ← {path}  |  classes: {bundle['class_names']}")
    return bundle["pipelines"], bundle["class_names"], bundle["cfg"]

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_dataset(root, class_names):
    data = []
    for cls in class_names:
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            print(f"  [warn] missing class folder: {cls_dir}")
            continue
        files = glob(os.path.join(cls_dir, "*.[jJ][pP]*[gG]")) + \
                glob(os.path.join(cls_dir, "*.png"))
        data.extend((f, cls) for f in files)
    print(f"  {len(data)} images from {root}")
    return data

# ─────────────────────────────────────────────────────────────
# PREPROCESSING  (identical to training)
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

def white_patch(image, dilation_radius=3, threshold=0.1, use_flat_areas=True):
    img_float = img_as_float(image)
    gray_u8   = cv2.cvtColor(
        (np.clip(img_float, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray          = gray_u8.astype(np.float64) / 255.0
    gradient      = filters.sobel(gray)
    expanded      = morphology.dilation(gradient, morphology.disk(dilation_radius))
    norm_gradient = expanded / (expanded.max() + 1e-8)
    mask          = norm_gradient < threshold if use_flat_areas else norm_gradient >= threshold
    balanced      = np.zeros_like(img_float)
    if np.sum(mask) == 0:
        return img_float, mask
    for c in range(3):
        ch     = img_float[:, :, c]
        ch_max = ch[mask].max() if ch[mask].size > 0 else 1.0
        ch_max = ch_max if ch_max > 0 else 1.0
        balanced[:, :, c] = np.clip(ch / ch_max, 0, 1)
    return balanced, mask

def get_centroids(rgb, n_segments, compactness):
    labels  = segmentation.slic(rgb, n_segments=n_segments,
                                 compactness=compactness, start_label=1)
    regions = regionprops(labels)
    if not regions:
        return labels, np.zeros((0, 2), dtype=np.float32)
    return labels, np.array([r.centroid[::-1] for r in regions], dtype=np.float32)

# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTORS  (identical to training)
# ─────────────────────────────────────────────────────────────
def _region_mask(labels, x, y):
    return labels == labels[int(np.clip(y, 0, labels.shape[0]-1)),
                            int(np.clip(x, 0, labels.shape[1]-1))]

def feat_sift(gray, centroids, labels, **_):
    sift             = cv2.SIFT_create()
    unique_labels    = np.unique(labels)[1:]
    label_to_indices = {l: np.column_stack(np.where(labels == l))[::5]
                        for l in unique_labels}
    out = []
    for x, y in centroids:
        cy, cx = int(np.clip(y, 0, labels.shape[0]-1)), int(np.clip(x, 0, labels.shape[1]-1))
        lbl    = labels[cy, cx]
        if lbl == 0 or lbl not in label_to_indices or len(label_to_indices[lbl]) == 0:
            out.append(np.zeros(128, np.float32)); continue
        _, descs = sift.compute(gray,
                                [cv2.KeyPoint(float(c), float(r), 16)
                                 for r, c in label_to_indices[lbl]])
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
    out     = []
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
                         lab[mask, 2].mean(), hue[mask].mean()], np.float32) \
               if mask.any() else np.zeros(4, np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)

def feat_gabor(gray, centroids, labels, **_):
    responses = [cv2.filter2D(gray, cv2.CV_32F, k) for k in GABOR_KERNELS]
    out       = []
    for x, y in centroids:
        mask = _region_mask(labels, x, y)
        v    = np.array([r[mask].mean() for r in responses], np.float32) \
               if mask.any() else np.zeros(len(GABOR_KERNELS), np.float32)
        v /= np.linalg.norm(v) + 1e-7
        out.append(v)
    return np.array(out, dtype=np.float32)

def extract_all_modalities(path, cfg):
    bgr = preprocess(path, cfg["imsize"])
    if bgr is None:
        return None
    rgb_raw  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_f, _ = white_patch(rgb_raw)
    bgr_wb   = cv2.cvtColor(
        (np.clip(rgb_f, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    rgb  = cv2.cvtColor(bgr_wb, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_wb, cv2.COLOR_BGR2GRAY)
    labels, centroids = get_centroids(img_as_float(rgb),
                                      cfg["n_segments"], cfg["compactness"])
    if centroids.shape[0] == 0:
        return None
    return {
        "sift":  feat_sift(gray, centroids, labels),
        "lbp":   feat_lbp(gray, centroids, labels,
                          lbp_p=cfg["lbp_p"], lbp_r=cfg["lbp_r"], lbp_bins=cfg["lbp_bins"]),
        "color": _feat_color_impl(bgr_wb, centroids, labels),
        "gabor": feat_gabor(gray, centroids, labels),
    }

def _worker(path, label_idx, cfg):
    return extract_all_modalities(path, cfg), label_idx

# ─────────────────────────────────────────────────────────────
# BOW ENCODING
# ─────────────────────────────────────────────────────────────
def descs_to_bow_raw(descs, vocab, k):
    if descs is None or len(descs) == 0:
        return np.zeros(k, np.float32)
    words = cdist(descs.astype(np.float64), vocab.astype(np.float64)).argmin(axis=1)
    return np.bincount(words, minlength=k).astype(np.float32)

def encode_bows(feats, pipelines, modality_names):
    return {
        name: pipelines[name].tfidf.transform(
            np.array([descs_to_bow_raw(f[name], pipelines[name].vocab, pipelines[name].k)
                      for f in feats], dtype=np.float32)
        ).toarray()
        for name in modality_names
    }

# ─────────────────────────────────────────────────────────────
# EVALUATE ONE SPLIT → returns dict of accuracies per modality + fusion
# ─────────────────────────────────────────────────────────────
def evaluate_split(root, pipelines, class_names, cfg, n_jobs):
    label_map      = {c: i for i, c in enumerate(class_names)}
    modality_names = list(pipelines.keys())
    data           = load_dataset(root, class_names)

    if not data:
        sys.exit(f"[error] no images found in {root}")

    results     = Parallel(n_jobs=n_jobs, verbose=3)(
        delayed(_worker)(p, label_map[l], cfg) for p, l in data)
    valid       = [(f, lb) for f, lb in results if f is not None]
    feats       = [f for f, _ in valid]
    true_labels = np.array([lb for _, lb in valid], dtype=np.int32)

    bows = encode_bows(feats, pipelines, modality_names)

    # Fusion
    proba_sum = None
    for name in modality_names:
        p         = pipelines[name].clf.predict_proba(bows[name])
        proba_sum = p if proba_sum is None else proba_sum + p
    fusion_pred = np.argmax(proba_sum, axis=1)

    CM      = confusion_matrix(true_labels, fusion_pred)
    CM_norm = CM.astype(np.float64) / CM.sum(axis=1, keepdims=True)

    accs = {}
    for name in modality_names:
        pred_m = pipelines[name].clf.predict(bows[name])
        cm_m   = confusion_matrix(true_labels, pred_m)
        accs[name] = np.diag(cm_m.astype(float) / cm_m.sum(axis=1, keepdims=True)).mean()
    accs["fusion"] = np.diag(CM_norm).mean()

    return accs, CM_norm, true_labels, fusion_pred

# ─────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────
def plot_confusion(CM_norm, class_names, title, save_path):
    n   = len(class_names)
    fig, ax = plt.subplots(figsize=(max(8, n), max(7, n)))
    im  = ax.imshow(CM_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title=title, xlabel="Predicted", ylabel="True",
           xticks=range(n), yticks=range(n))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    thresh = CM_norm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{CM_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if CM_norm[i, j] > thresh else "black", fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=130)
    print(f"  saved → {save_path}")


def plot_accuracy_and_drop(accs_clean, accs_deg, label_clean, label_deg):
    """
    Two-panel figure:
      Left  – grouped bar chart: accuracy on clean vs degraded per modality + fusion
      Right – drop (clean − degraded) per modality + fusion, colored by severity
    """
    keys   = list(accs_clean.keys())          # modalities + "fusion"
    x      = np.arange(len(keys))
    clean  = np.array([accs_clean[k] * 100 for k in keys])
    deg    = np.array([accs_deg[k]   * 100 for k in keys])
    drop   = clean - deg

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Clean vs Degraded — Accuracy Comparison", fontsize=13, fontweight="bold")

    # ── Left: grouped bars ───────────────────────────────────
    w = 0.35
    b1 = ax1.bar(x - w/2, clean, w, label=label_clean, color="#4C72B0", alpha=0.9)
    b2 = ax1.bar(x + w/2, deg,   w, label=label_deg,   color="#DD8452", alpha=0.9)

    for bar in (*b1, *b2):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    ax1.set(ylabel="Accuracy (%)", ylim=(0, 105),
            xticks=x, title="Accuracy per modality")
    ax1.set_xticklabels([k.upper() for k in keys])
    ax1.legend()
    ax1.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)

    # ── Right: drop bars, colored by severity ────────────────
    colors = ["#2ca02c" if d < 3 else "#ff7f0e" if d < 8 else "#d62728" for d in drop]
    bars   = ax2.bar(x, drop, color=colors, alpha=0.9)

    for bar, val in zip(bars, drop):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"−{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set(ylabel="Accuracy drop (pp)", ylim=(0, max(drop) * 1.3 + 2),
            xticks=x, title="Drop: clean − degraded")
    ax2.set_xticklabels([k.upper() for k in keys])
    ax2.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)

    # Legend for colors
    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(color="#2ca02c", label="< 3 pp  (robust)"),
        Patch(color="#ff7f0e", label="3–8 pp  (moderate)"),
        Patch(color="#d62728", label="> 8 pp  (fragile)"),
    ], fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig("accuracy_drop.png", dpi=130)
    plt.show()
    print("  saved → accuracy_drop.png")

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean",    default=None,  help="Clean test folder")
    parser.add_argument("--degraded", default=None,  help="Degraded test folder")
    parser.add_argument("--model",    default="model_degraded.pkl")
    parser.add_argument("--jobs",     type=int, default=-1)
    args = parser.parse_args()

    pipelines, class_names, cfg = load_model(args.model)

    # Fall back to paths stored in the model's CFG snapshot
    root_clean = args.clean    or cfg.get("test_root",           "../exam_dataset/test/")
    root_deg   = args.degraded or cfg.get("test_degraded_root",  "../exam_dataset/test_degradato/")

    print(f"\n=== Evaluating CLEAN: {root_clean} ===")
    accs_clean, CM_clean, y_clean, pred_clean = \
        evaluate_split(root_clean, pipelines, class_names, cfg, args.jobs)

    print(f"\n=== Evaluating DEGRADED: {root_deg} ===")
    accs_deg, CM_deg, y_deg, pred_deg = \
        evaluate_split(root_deg, pipelines, class_names, cfg, args.jobs)

    # ── Print summary ─────────────────────────────────────────
    print("\n" + "="*55)
    print(f"{'Modality':<10} {'Clean':>8} {'Degraded':>10} {'Drop':>8}")
    print("─"*55)
    for k in accs_clean:
        c, d = accs_clean[k]*100, accs_deg[k]*100
        marker = " ★" if k == "fusion" else ""
        print(f"{k.upper():<10} {c:>7.2f}%  {d:>8.2f}%  {c-d:>6.2f} pp{marker}")
    print("="*55)

    # ── Confusion matrices ────────────────────────────────────
    plot_confusion(CM_clean, class_names,
                   f"Clean test — fusion acc {accs_clean['fusion']*100:.2f}%",
                   "confusion_clean.png")
    plot_confusion(CM_deg, class_names,
                   f"Degraded test — fusion acc {accs_deg['fusion']*100:.2f}%",
                   "confusion_degraded.png")

    # ── Accuracy + drop plot ──────────────────────────────────
    plot_accuracy_and_drop(accs_clean, accs_deg,
                           label_clean=f"Clean ({os.path.basename(root_clean)})",
                           label_deg=f"Degraded ({os.path.basename(root_deg)})")

    # ── Per-class report for degraded (most useful for analysis) ─
    print("\nPer-class report (degraded):")
    print(classification_report(y_deg, pred_deg, target_names=class_names))