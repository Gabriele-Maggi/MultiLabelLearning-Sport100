"""
Combined Bag-of-Words + Superpixel Pipeline
============================================
Merges two approaches:
  1. Global visual vocabulary (trained once on the whole dataset)
  2. Per-superpixel BoW histograms (local spatial encoding)

Two usage modes:
  - CLASSIFICATION: aggregate superpixel histograms -> Random Forest -> test evaluation
  - SEGMENTATION:   use per-superpixel histograms as RAG edge weights -> merge regions

Debug plots produced (saved to ./debug_plots/):
  [1] debug_vocab.png           – keypoints-per-image + descriptor norm distribution
  [2] debug_sift_keypoints.png  – SIFT keypoints overlaid on sample images per class
  [3] debug_bow_histograms.png  – mean BoW histogram per class (train set)
  [4] debug_feature_space.png   – PCA-2D projection of train + test feature vectors
  [5] eval_confusion_matrix.png – confusion matrix on the test set
  [6] eval_report.txt           – full sklearn classification report (test set)
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA
from skimage import segmentation
from skimage.graph import RAG
from skimage import graph as skgraph

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
TRAIN_ROOT    = "../exam_dataset/valid/"
TEST_ROOT     = "../exam_dataset/test/"   # same subfolder structure as train
VOCAB_SIZE    = 100    # K for global K-Means
N_SEGMENTS    = 300    # SLIC superpixels per image
COMPACTNESS   = 15     # SLIC spatial weight
N_ESTIMATORS  = 100    # Random Forest trees
RAG_THRESHOLD = 0.25   # Merge threshold for segmentation mode
DEBUG_DIR     = "./debug_plots/"

os.makedirs(DEBUG_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# STEP 1 – DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_dataset_paths(root_path):
    classes = sorted([d for d in os.listdir(root_path)
                      if os.path.isdir(os.path.join(root_path, d))])
    dataset = []
    for label in classes:
        files = (glob(os.path.join(root_path, label, "*.[jJ][pP]*[gG]")) +
                 glob(os.path.join(root_path, label, "*.png")))
        dataset.extend((f, label) for f in files)
    print(f"  [{root_path}] {len(dataset)} images | classes: {classes}")
    return dataset, classes


# ─────────────────────────────────────────────────────────────
# STEP 2 – BUILD GLOBAL VOCABULARY
# ─────────────────────────────────────────────────────────────
def build_global_vocabulary(dataset_paths, k=100, debug=True):
    """
    Collect SIFT descriptors from ALL training images, cluster into k visual words.
    Vocabulary is built on train only — test images never touch it.
    """
    print("\n--- Building Global Visual Vocabulary ---")
    sift = cv2.SIFT_create()
    all_desc = []
    desc_counts = []

    for i, (path, _) in enumerate(dataset_paths):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        _, des = sift.detectAndCompute(gray, None)
        if des is not None:
            all_desc.append(des)
            desc_counts.append(len(des))
        if i % 20 == 0:
            print(f"  {i}/{len(dataset_paths)} images processed...")

    if not all_desc:
        raise ValueError("No SIFT descriptors found in dataset!")

    matrix = np.vstack(all_desc)
    print(f"  Total descriptors: {matrix.shape[0]}")

    if debug:
        _plot_vocab_debug(matrix, desc_counts)

    print(f"  Clustering into {k} visual words...")
    kmeans = MiniBatchKMeans(n_clusters=k, random_state=42,
                             batch_size=2000, n_init=5)
    kmeans.fit(matrix)
    print("  Vocabulary ready.\n")
    return kmeans


def _plot_vocab_debug(matrix, desc_counts):
    """
    Debug plot 1 — two panels:
      Left:  distribution of SIFT keypoint counts per image.
             A very skewed distribution might mean some images are too
             blurry or featureless and are contributing little to the vocab.
      Right: L2 norm of all raw descriptors.
             A healthy distribution should be roughly unimodal.
             Outliers at extreme norms can indicate noise.
    """
    norms = np.linalg.norm(matrix, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Debug [1/4] — Vocabulary Building", fontsize=13, fontweight="bold")

    axes[0].hist(desc_counts, bins=30, color="steelblue", edgecolor="white")
    axes[0].axvline(np.median(desc_counts), color="orange", linestyle="--",
                    label=f"median = {np.median(desc_counts):.0f}")
    axes[0].set_title("SIFT Keypoints per Image")
    axes[0].set_xlabel("# keypoints")
    axes[0].set_ylabel("# images")
    axes[0].legend()

    axes[1].hist(norms, bins=60, color="mediumpurple", edgecolor="white")
    axes[1].axvline(np.mean(norms), color="red", linestyle="--",
                    label=f"mean = {np.mean(norms):.1f}")
    axes[1].set_title("L2 Norm of All Descriptors")
    axes[1].set_xlabel("L2 norm")
    axes[1].set_ylabel("count")
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(DEBUG_DIR, "debug_vocab.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  [debug] Saved {out}")


# ─────────────────────────────────────────────────────────────
# DEBUG PLOT 2 – SIFT KEYPOINTS ON SAMPLE IMAGES
# ─────────────────────────────────────────────────────────────
def plot_sift_keypoints(dataset_paths, class_names, n_per_class=2):
    """
    For each class show n_per_class images with the top-200 strongest SIFT
    keypoints drawn as circles (size = scale, orientation = arrow direction).
    Useful to check whether SIFT is landing on meaningful regions or mostly
    on background / compression artefacts.
    """
    print("  [debug] Plotting SIFT keypoints...")
    sift = cv2.SIFT_create()
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, n_per_class,
                              figsize=(n_per_class * 4, n_classes * 3.5))
    if n_classes == 1:
        axes = [axes]
    fig.suptitle("Debug [2/4] — SIFT Keypoints per Class", fontsize=13, fontweight="bold")

    by_class = {c: [] for c in class_names}
    for path, label in dataset_paths:
        by_class[label].append(path)

    for row, cls in enumerate(class_names):
        samples = by_class[cls][:n_per_class]
        for col in range(n_per_class):
            ax = axes[row][col] if n_per_class > 1 else axes[row]
            if col < len(samples):
                img  = cv2.imread(samples[col])
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                kps, _ = sift.detectAndCompute(gray, None)
                kps_top = sorted(kps, key=lambda k: k.response, reverse=True)[:200]
                vis = cv2.drawKeypoints(img, kps_top, None,
                                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{cls}  ({len(kps)} kps total)", fontsize=9)
            ax.axis("off")

    plt.tight_layout()
    out = os.path.join(DEBUG_DIR, "debug_sift_keypoints.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  [debug] Saved {out}")


# ─────────────────────────────────────────────────────────────
# STEP 3 – PER-SUPERPIXEL BOW HISTOGRAMS
# ─────────────────────────────────────────────────────────────
def compute_superpixel_bow(image_bgr, kmeans, n_segments=300, compactness=15):
    """
    Returns
    -------
    labels        : (H, W) int  – SLIC superpixel map
    sp_histograms : dict        – {sp_label: normalized BoW histogram}
    keypoints     : list        – raw cv2.KeyPoint list (kept for debug use)
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gray      = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    labels = segmentation.slic(image_rgb, n_segments=n_segments,
                                compactness=compactness,
                                channel_axis=-1, start_label=0)

    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    k = kmeans.n_clusters
    unique_sp = np.unique(labels)
    sp_histograms = {lbl: np.zeros(k, dtype=np.float32) for lbl in unique_sp}

    if descriptors is not None:
        word_ids = kmeans.predict(descriptors)
        for kp, word_id in zip(keypoints, word_ids):
            x, y = int(kp.pt[0]), int(kp.pt[1])
            y = min(y, labels.shape[0] - 1)
            x = min(x, labels.shape[1] - 1)
            sp_histograms[labels[y, x]][word_id] += 1

    for lbl in sp_histograms:
        total = sp_histograms[lbl].sum()
        if total > 0:
            sp_histograms[lbl] /= total

    return labels, sp_histograms, keypoints


# ─────────────────────────────────────────────────────────────
# STEP 4a – AGGREGATE SUPERPIXEL HISTOGRAMS -> IMAGE VECTOR
# ─────────────────────────────────────────────────────────────
def aggregate_to_image_bow(labels, sp_histograms):
    """Pixel-count-weighted average of per-superpixel histograms."""
    k = next(iter(sp_histograms.values())).shape[0]
    image_hist = np.zeros(k, dtype=np.float64)
    for lbl, hist in sp_histograms.items():
        image_hist += hist * np.sum(labels == lbl)
    return (image_hist / labels.size).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# STEP 4b – RAG MERGING FOR SEGMENTATION
# ─────────────────────────────────────────────────────────────
def build_and_merge_rag(image_bgr, labels, sp_histograms, thresh=0.25):
    rag  = RAG(labels, connectivity=2)
    zero = np.zeros_like(next(iter(sp_histograms.values())))
    for n in rag:
        rag.nodes[n]['bow'] = sp_histograms.get(n, zero)
    for x, y, d in rag.edges(data=True):
        d['weight'] = np.linalg.norm(rag.nodes[x]['bow'] - rag.nodes[y]['bow'])
    return skgraph.cut_threshold(labels, rag, thresh=thresh)


# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTION HELPER
# ─────────────────────────────────────────────────────────────
def extract_features(dataset_paths, vocab, label_map, split_name=""):
    print(f"\n--- Extracting BoW Features [{split_name}] ---")
    X, y = [], []
    for i, (path, label) in enumerate(dataset_paths):
        img = cv2.imread(path)
        if img is None:
            continue
        sp_labels, sp_hists, _ = compute_superpixel_bow(img, vocab, N_SEGMENTS, COMPACTNESS)
        X.append(aggregate_to_image_bow(sp_labels, sp_hists))
        y.append(label_map[label])
        if i % 20 == 0:
            print(f"  {i}/{len(dataset_paths)} done...")
    return np.array(X), np.array(y)


# ─────────────────────────────────────────────────────────────
# DEBUG PLOT 3 – MEAN BOW HISTOGRAMS PER CLASS
# ─────────────────────────────────────────────────────────────
def plot_bow_histograms(X_train, y_train, class_names):
    """
    For each class, average all training BoW vectors and plot the histogram.
    The top-5 most activated visual words are highlighted in red.
    If two classes share their top words heavily, expect confusion between them.
    """
    print("  [debug] Plotting mean BoW histograms per class...")
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, 1, figsize=(14, 3.2 * n_classes), sharex=True)
    if n_classes == 1:
        axes = [axes]
    fig.suptitle("Debug [3/4] — Mean BoW Histogram per Class (train set)",
                 fontsize=13, fontweight="bold")

    cmap = plt.cm.get_cmap("tab10", n_classes)
    for i, cls in enumerate(class_names):
        mean_hist = X_train[y_train == i].mean(axis=0)
        top5 = set(np.argsort(mean_hist)[-5:])
        colors = ["red" if j in top5 else cmap(i) for j in range(len(mean_hist))]
        axes[i].bar(range(len(mean_hist)), mean_hist, color=colors, alpha=0.85)
        axes[i].set_ylabel(cls, fontsize=9, rotation=0, labelpad=60, va="center")
        axes[i].set_ylim(0, mean_hist.max() * 1.35)

    axes[-1].set_xlabel("Visual Word Index")
    # Add a legend note
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="red", label="Top-5 words"),
                             Patch(color=cmap(0), alpha=0.85, label="Other words")],
                   loc="upper right", fontsize=8)
    plt.tight_layout()
    out = os.path.join(DEBUG_DIR, "debug_bow_histograms.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  [debug] Saved {out}")


# ─────────────────────────────────────────────────────────────
# DEBUG PLOT 4 – PCA FEATURE SPACE
# ─────────────────────────────────────────────────────────────
def plot_feature_space(X_train, y_train, X_test, y_test, class_names):
    """
    Project all feature vectors (train + test) to 2D with PCA.
    Train = filled circles, test = crosses.

    What to look for:
      - Well-separated clusters per class  -> features are discriminative
      - Train and test points interleaved  -> good generalisation
      - Test points far from train cluster -> distribution shift / overfitting risk
    """
    print("  [debug] Plotting PCA feature space...")
    pca   = PCA(n_components=2, random_state=42)
    Z_all = pca.fit_transform(np.vstack([X_train, X_test]))
    Z_tr, Z_te = Z_all[:len(X_train)], Z_all[len(X_train):]
    ev = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_title(f"Debug [4/4] — PCA Feature Space\n"
                 f"PC1={ev[0]:.1f}%  PC2={ev[1]:.1f}% variance explained",
                 fontsize=12, fontweight="bold")
    cmap = plt.cm.get_cmap("tab10", len(class_names))

    for i, cls in enumerate(class_names):
        c = cmap(i)
        ax.scatter(Z_tr[y_train == i, 0], Z_tr[y_train == i, 1],
                   color=c, marker="o", s=50, alpha=0.55, label=f"{cls} train")
        ax.scatter(Z_te[y_test  == i, 0], Z_te[y_test  == i, 1],
                   color=c, marker="X", s=90, alpha=0.95,
                   edgecolors="black", linewidths=0.5, label=f"{cls} test")

    ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    ax.legend(loc="best", fontsize=8, framealpha=0.7)
    plt.tight_layout()
    out = os.path.join(DEBUG_DIR, "debug_feature_space.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  [debug] Saved {out}")


# ─────────────────────────────────────────────────────────────
# EVALUATION – TEST SET
# ─────────────────────────────────────────────────────────────
def evaluate_on_test(clf, X_test, y_test, class_names):
    """
    Runs inference on the test set and saves:
      - A text classification report (precision, recall, F1 per class)
      - A colour-coded confusion matrix image

    The confusion matrix diagonal = correct predictions.
    Off-diagonal cells reveal which classes the model confuses most.
    """
    print("\n=== Test Set Evaluation ===")
    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)

    report_path = os.path.join(DEBUG_DIR, "eval_report.txt")
    with open(report_path, "w") as f:
        f.write("TEST SET EVALUATION REPORT\n" + "=" * 40 + "\n\n")
        f.write(report)
    print(f"  Report saved -> {report_path}")

    # Confusion matrix
    cm   = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.6),
                                    max(5, len(class_names) * 1.5)))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Confusion Matrix — Test Set", fontsize=13, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out = os.path.join(DEBUG_DIR, "eval_confusion_matrix.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"  Confusion matrix saved -> {out}")

    return y_pred


# ─────────────────────────────────────────────────────────────
# FULL CLASSIFICATION PIPELINE
# ─────────────────────────────────────────────────────────────
def run_classification_pipeline():
    # 1. Load both splits
    print("=== Loading Data ===")
    train_data, train_classes = load_dataset_paths(TRAIN_ROOT)
    test_data,  _             = load_dataset_paths(TEST_ROOT)

    if not train_data:
        print("No training images found. Check TRAIN_ROOT.")
        return

    class_names = train_classes
    label_map   = {name: i for i, name in enumerate(class_names)}
    # Drop test images from unknown classes (robustness)
    test_data = [(p, l) for p, l in test_data if l in label_map]

    # 2. Build vocabulary on TRAIN only
    vocab = build_global_vocabulary(train_data, k=VOCAB_SIZE, debug=True)

    # 3. Debug: SIFT keypoints on sample images
    plot_sift_keypoints(train_data, class_names, n_per_class=2)

    # 4. Extract features for both splits
    X_train, y_train = extract_features(train_data, vocab, label_map, "train")
    X_test,  y_test  = extract_features(test_data,  vocab, label_map, "test")
    print(f"\n  Train shape: {X_train.shape}  |  Test shape: {X_test.shape}")

    # 5. Debug: mean BoW histograms
    plot_bow_histograms(X_train, y_train, class_names)

    # 6. Train
    print("\n--- Training Random Forest ---")
    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    print("  Training complete.")

    # 7. Evaluate on test set
    evaluate_on_test(clf, X_test, y_test, class_names)

    # 8. Debug: PCA feature space
    plot_feature_space(X_train, y_train, X_test, y_test, class_names)

    print(f"\nAll outputs saved in: {os.path.abspath(DEBUG_DIR)}")
    return clf, vocab, class_names, label_map


# ─────────────────────────────────────────────────────────────
# SEGMENTATION DEMO
# ─────────────────────────────────────────────────────────────
def demo_segmentation(image_path, vocab):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot open {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    print(f"\nRunning segmentation on: {image_path}")
    labels_sp, sp_hists, _ = compute_superpixel_bow(img, vocab, N_SEGMENTS, COMPACTNESS)
    labels_merged = build_and_merge_rag(img, labels_sp, sp_hists, thresh=RAG_THRESHOLD)

    n_before, n_after = len(np.unique(labels_sp)), len(np.unique(labels_merged))
    print(f"  Superpixels: {n_before}  ->  Merged regions: {n_after}")

    cmap       = plt.cm.get_cmap("tab20", n_after)
    color_mask = np.zeros((*labels_merged.shape, 4))
    for i, lbl in enumerate(np.unique(labels_merged)):
        color_mask[labels_merged == lbl] = cmap(i)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Segmentation — BoW-RAG Merge", fontsize=13, fontweight="bold")
    axes[0].imshow(img_rgb);  axes[0].set_title("Original")
    axes[1].imshow(segmentation.mark_boundaries(img_rgb, labels_sp, color=(1, 0, 0)))
    axes[1].set_title(f"SLIC ({n_before} superpixels)")
    axes[2].imshow(img_rgb);  axes[2].imshow(color_mask, alpha=0.6)
    axes[2].set_title(f"BoW-RAG Merged ({n_after} regions)")
    for ax in axes: ax.axis("off")
    plt.tight_layout()
    out = os.path.join(DEBUG_DIR, "bow_superpixel_segmentation.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved -> {out}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["classify", "segment"], default="classify")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image for --mode segment")
    args = parser.parse_args()

    if args.mode == "classify":
        run_classification_pipeline()

    elif args.mode == "segment":
        train_data, _ = load_dataset_paths(TRAIN_ROOT)
        vocab = build_global_vocabulary(train_data, k=VOCAB_SIZE, debug=False)
        demo_segmentation(args.image or train_data[0][0], vocab)