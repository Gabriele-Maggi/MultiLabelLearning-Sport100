"""
BoW + SVM Pipeline
==================
Faithful port of the MATLAB BoW script with two changes:

  1. Dataset loading: folder-per-class structure (train/ and test/ dirs)
     instead of MATLAB's numeric filename scheme.
  2. Interest points: SLIC superpixel centroids instead of a dense grid.

Everything else mirrors the MATLAB logic exactly:
  - K=150 visual words via K-Means
  - SVM ECOC with polynomial kernel (degree=2)
  - Nearest-centroid assignment on the test set (pdist2 equivalent)
  - Normalized confusion matrix + mean diagonal accuracy
  - Results cached to data.npz (equivalent of data.mat)
"""

import os
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from glob import glob
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from skimage import segmentation
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
TRAIN_ROOT   = "../exam_dataset/valid/"
TEST_ROOT    = "../exam_dataset/test/"
IMSIZE       = 224
K            = 200    # vocabulary size
N_SEGMENTS   = 200    # SLIC superpixels per image
COMPACTNESS  = 10     # SLIC compactness
CACHE_FILE   = "data.npz"


# ─────────────────────────────────────────────────────────────
# STEP 1 — DATA LOADING  (folder-per-class, from previous pipeline)
# ─────────────────────────────────────────────────────────────
def load_dataset_paths(root_path):
    """
    Returns (dataset, class_names) where dataset is a list of
    (image_path, label_string) tuples.
    Expects:  root_path/class_name/image_file
    """
    classes = sorted([d for d in os.listdir(root_path)
                      if os.path.isdir(os.path.join(root_path, d))])
    dataset = []
    for label in classes:
        files = (glob(os.path.join(root_path, label, "*.[jJ][pP]*[gG]")) +
                 glob(os.path.join(root_path, label, "*.png")))
        dataset.extend((f, label) for f in files)
    print(f"  [{root_path}]  {len(dataset)} images  |  classes: {classes}")
    return dataset, classes


# ─────────────────────────────────────────────────────────────
# STEP 2 — IMAGE PREPROCESSING  (im_prep in MATLAB)
# Centre-crop if larger than IMSIZE, else resize.
# ─────────────────────────────────────────────────────────────
def im_prep(im_bgr: np.ndarray, imsize: int) -> np.ndarray:
    h, w = im_bgr.shape[:2]
    if h > imsize and w > imsize:
        top  = (h - imsize) // 2
        left = (w - imsize) // 2
        return im_bgr[top:top+imsize, left:left+imsize]
    return cv2.resize(im_bgr, (imsize, imsize))


# ─────────────────────────────────────────────────────────────
# STEP 3 — SUPERPIXEL CENTROIDS  (replaces the dense grid)
# ─────────────────────────────────────────────────────────────
def get_superpixel_centroids(gray: np.ndarray) -> np.ndarray:
    """
    Run SLIC on the grayscale image and return the centroid (x, y)
    of each superpixel — same role as points_position in MATLAB.

    Returns
    -------
    centroids : (M, 2) float32   columns = [x, y]
    """
    labels = segmentation.slic(
        gray, n_segments=N_SEGMENTS, compactness=COMPACTNESS,
        channel_axis=None, start_label=0
    )
    centroids = []
    for lbl in np.unique(labels):
        ys, xs = np.where(labels == lbl)
        centroids.append([xs.mean(), ys.mean()])
    return np.array(centroids, dtype=np.float32)


# ─────────────────────────────────────────────────────────────
# STEP 4 — SURF/SIFT DESCRIPTORS AT GIVEN POINTS
# Mirrors: extractFeatures(im, points_position, 'Method', 'SURF')
# ─────────────────────────────────────────────────────────────
def extract_surf_at_points(gray: np.ndarray,
                           points_xy: np.ndarray) -> np.ndarray:
    """
    Compute SURF (or SIFT as fallback) descriptors at the provided
    (x, y) locations with fixed scale — one descriptor per point.
    """
    keypoints = [cv2.KeyPoint(x=float(p[0]), y=float(p[1]), size=16)
                 for p in points_xy]
    try:
        detector = cv2.xfeatures2d.SURF_create(400)
    except AttributeError:
        detector = cv2.SIFT_create()

    _, descriptors = detector.compute(gray, keypoints)
    
    if descriptors is None:
        return np.zeros((0, 128), dtype=np.float32)

    return descriptors.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# STEP 5 — NORMALIZED BOW HISTOGRAM
# Mirrors: H = hist(imfeaturesIDX, 1:K);  H = H ./ sum(H)
# ─────────────────────────────────────────────────────────────
def bow_histogram(word_indices: np.ndarray, k: int) -> np.ndarray:
    H = np.bincount(word_indices, minlength=k).astype(np.float32)
    s = H.sum()
    if s > 0:
        H /= s
    return H


# ─────────────────────────────────────────────────────────────
# HELPER — process one image into descriptors
# ─────────────────────────────────────────────────────────────
def image_to_descriptors(path: str) -> np.ndarray:
    im_bgr = cv2.imread(path)
    if im_bgr is None:
        return np.zeros((0, 128), dtype=np.float32)
    im_bgr   = im_prep(im_bgr, IMSIZE)
    gray     = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    pts      = get_superpixel_centroids(gray)
    return extract_surf_at_points(gray, pts)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Load both splits using the folder-based loader
    print("=== Loading dataset paths ===")
    train_data, class_names = load_dataset_paths(TRAIN_ROOT)
    test_data,  _           = load_dataset_paths(TEST_ROOT)

    # Build label map: class_name -> integer index
    label_map = {name: i for i, name in enumerate(class_names)}
    # Drop test images whose class was not seen at training time
    test_data = [(p, l) for p, l in test_data if l in label_map]

    n_classes = len(class_names)

    # ── FEATURE EXTRACTION + VOCABULARY  (cached like data.mat) ─────────
    if not os.path.exists(CACHE_FILE):

        # ── Extract SURF descriptors from ALL training images ────────────
        print("\n=== Estrazione features ===")
        all_desc   = []   # list of (M_i, D) arrays
        all_labels = []   # parallel list of integer class indices

        t0 = time.time()
        for i, (path, label) in enumerate(train_data):
            desc = image_to_descriptors(path)
            if desc.shape[0] == 0:
                print(f"  WARNING: no descriptors for {path}")
                continue
            all_desc.append(desc)
            # One label entry per descriptor row (mirrors MATLAB repmat)
            all_labels.append(
                np.full(len(desc), label_map[label], dtype=np.int32)
            )
            if i % 20 == 0:
                print(f"  {i}/{len(train_data)} images processed...")

        print(f"  Done in {time.time()-t0:.1f}s")

        features     = np.vstack(all_desc)    # (total_desc, D)
        desc_labels  = np.concatenate(all_labels)  # (total_desc,)
        print(f"  Total descriptors: {features.shape[0]}")

        # ── K-Means vocabulary ───────────────────────────────────────────
        print(f"\n=== Clustering (K={K}) ===")
        t0 = time.time()
        kmeans = KMeans(n_clusters=K, random_state=42, n_init=5, max_iter=300)
        IDX    = kmeans.fit_predict(features)   # visual word per descriptor
        C      = kmeans.cluster_centers_        # (K, D) — the vocabulary
        print(f"  Done in {time.time()-t0:.1f}s")

        # ── BoW histograms for training set ─────────────────────────────
        print("\n=== Rappresentazione BOW training ===")
        BOW_tr    = []
        labels_tr = []

        # Track position in features array per image (same as MATLAB's
        # find(labels(:,1)==class & labels(:,2)==nimage))
        img_idx = 0
        t0 = time.time()
        for path, label in train_data:
            cls_int = label_map[label]
            # Identify the descriptor rows that belong to this image
            mask     = (desc_labels == cls_int)
            # We need per-image grouping, so we rebuild it precisely:
            # re-use the same loop order to track slices
            pass   # handled below via the pre-built per-image structure

        # Rebuild per-image slices cleanly
        BOW_tr    = []
        labels_tr = []
        ptr = 0
        for path, label in train_data:
            im_bgr = cv2.imread(path)
            if im_bgr is None:
                continue
            im_bgr = im_prep(im_bgr, IMSIZE)
            gray   = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
            pts    = get_superpixel_centroids(gray)
            desc   = extract_surf_at_points(gray, pts)
            if desc.shape[0] == 0:
                continue
            n      = desc.shape[0]
            word_ids = IDX[ptr:ptr+n]
            ptr     += n
            H = bow_histogram(word_ids, K)
            BOW_tr.append(H)
            labels_tr.append(label_map[label])

        BOW_tr    = np.array(BOW_tr,    dtype=np.float32)
        labels_tr = np.array(labels_tr, dtype=np.int32)
        print(f"  Done in {time.time()-t0:.1f}s")
        print(f"  BOW_tr shape: {BOW_tr.shape}")

        # ── Cache ────────────────────────────────────────────────────────
        np.savez(CACHE_FILE, BOW_tr=BOW_tr, labels_tr=labels_tr, C=C)
        print(f"  Saved cache -> {CACHE_FILE}")

    else:
        print(f"\nLoading cached data from {CACHE_FILE}...")
        data      = np.load(CACHE_FILE)
        BOW_tr    = data["BOW_tr"]
        labels_tr = data["labels_tr"]
        C         = data["C"]
        print(f"  BOW_tr: {BOW_tr.shape}  |  C: {C.shape}")

    # ── TRAIN CLASSIFIER ─────────────────────────────────────────────────
    print("\n=== Addestramento Ensemble (Random Forest) ===")
    t0 = time.time()

    # n_estimators = number of trees
    # n_jobs = -1 uses all CPU cores (much faster)
    clf = RandomForestClassifier(
        n_estimators=100,
        criterion='gini',
        random_state=42,
        n_jobs=-1  
    )

    clf.fit(BOW_tr, labels_tr)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── BOW HISTOGRAMS FOR TEST SET ───────────────────────────────────────
    # Uses pdist2(imfeatures, C) + min — same as MATLAB test block
    print("\n=== Rappresentazione BOW test ===")
    BOW_te    = []
    labels_te = []

    t0 = time.time()
    for i, (path, label) in enumerate(test_data):
        im_bgr = cv2.imread(path)
        if im_bgr is None:
            print(f"  WARNING: cannot read {path}")
            continue

        im_bgr = im_prep(im_bgr, IMSIZE)
        gray   = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
        pts    = get_superpixel_centroids(gray)
        desc   = extract_surf_at_points(gray, pts)

        if desc.shape[0] == 0:
            BOW_te.append(np.zeros(K, dtype=np.float32))
        else:
            # Nearest centroid assignment (mirrors pdist2 + min(D,[],2))
            D     = cdist(desc.astype(np.float64), C.astype(np.float64))
            words = D.argmin(axis=1)
            BOW_te.append(bow_histogram(words, K))

        labels_te.append(label_map[label])
        if i % 20 == 0:
            print(f"  {i}/{len(test_data)} images processed...")

    BOW_te    = np.array(BOW_te,    dtype=np.float32)
    labels_te = np.array(labels_te, dtype=np.int32)
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"  BOW_te shape: {BOW_te.shape}")

    # ── CLASSIFY TEST SET ────────────────────────────────────────────────
    print("\n=== Classificazione test set ===")
    t0 = time.time()
    predicted_class = clf.predict(BOW_te)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── PERFORMANCE  (mirrors MATLAB CM block) ────────────────────────────
    # CM = confusionmat(labels_te, predicted_class)
    # CM = CM ./ repmat(sum(CM,2), 1, size(CM,2))
    # accuracy = mean(diag(CM))
    CM      = confusion_matrix(labels_te, predicted_class)
    CM_norm = CM.astype(np.float64) / CM.sum(axis=1, keepdims=True)
    accuracy = np.diag(CM_norm).mean()

    print("\nNormalized Confusion Matrix:")
    print(np.round(CM_norm, 3))
    print(f"\nAccuracy (mean diagonal): {accuracy:.4f}  ({accuracy*100:.2f}%)")

    # ── PLOT ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(8, n_classes * 0.9),
                                    max(7, n_classes * 0.85)))
    im = ax.imshow(CM_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Normalized Confusion Matrix\nAccuracy = {accuracy*100:.2f}%",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(n_classes)); ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(range(n_classes)); ax.set_yticklabels(class_names)

    thresh = CM_norm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{CM_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if CM_norm[i, j] > thresh else "black",
                    fontsize=7)

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=130)
    plt.show()
    print("Saved -> confusion_matrix.png")