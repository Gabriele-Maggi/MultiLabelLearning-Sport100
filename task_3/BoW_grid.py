"""
BoW + Random Forest Pipeline with Multi-Feature Extraction
===========================================================
Enriched version with SIFT, LBP, LAB, and Hue features.
Modular classifier with Random Forest ensemble.
Multiprocessing support for faster feature extraction.

Features:
  - SIFT descriptor (128-d) for local structure
  - LBP histogram (16-d) for micro-texture
  - LAB mean (3-d) + Hue mean (1-d) for color
  - Total: 148-d per grid point

MODIFICATION: Superpixel segmentation replaced with a regular grid of points
(GRID_POINTS per image). All other logic is unchanged.
"""

# Results Test: (19.20%)
# Result Test degraded: 12.00%

import os
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from glob import glob
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import confusion_matrix
from skimage import segmentation, color, filters, morphology, feature as skfeature
from skimage.util import img_as_float
from skimage.measure import regionprops
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from joblib import Parallel, delayed
import multiprocessing
from sklearn.decomposition import PCA
import joblib

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
TRAIN_ROOT   = "../exam_dataset/valid/"
TEST_ROOT    = "../exam_dataset/test_degradato/"
IMSIZE       = 224

K            = 200           # vocabulary size
GRID_POINTS  = 200           # number of grid points per image (replaces N_SEGMENTS)
# N_SEGMENTS and COMPACTNESS are no longer used (superpixels removed)

CACHE_FILE   = "chang_aaadata.npz"

# Feature dimensions: 128 (SIFT) + 64 (LBP) + 4 (LAB+Hue) = 196
FEATURE_DIM  = 204
LBP_BINS     = 64            # LBP histogram bins (uniform patterns)
LBP_P        = 8             # LBP neighbors
LBP_R        = 1             # LBP radius

# 64 (SURF) + 16 (LBP) + 4 (Color) = 84


# Superpixel augmentation config (kept for compatibility, has no effect without superpixels)
AUGMENT_SUPERPIXELS = False
AUG_N_SAMPLES       = 2
AUG_STD_DEV         = 5.0

# Multiprocessing config
USE_MULTIPROCESSING = True
N_JOBS = -1  # -1 = all CPU cores

# Random Forest config
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH    = None       # None = unlimited
RF_MIN_SAMPLES  = 2

USE_DBSCAN = False

USE_PCA = True
PCA_COMPONENTS = 0.99

# Gabor filters precomputation
GABOR_KERNELS = []
for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]: # 4 orientations
    for sigma in [1, 3]: # 2 scales
        kernel = cv2.getGaborKernel((21, 21), sigma, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        GABOR_KERNELS.append(kernel)


# ─────────────────────────────────────────────────────────────
# STEP 1 — DATA LOADING (folder-per-class)
# ─────────────────────────────────────────────────────────────
def load_dataset_paths(root_path):
    """
    Returns (dataset, class_names) where dataset is a list of
    (image_path, label_string) tuples.
    Expects: root_path/class_name/image_file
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
# STEP 2 — IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────
def im_prep(im_bgr: np.ndarray, imsize: int) -> np.ndarray:
    h, w = im_bgr.shape[:2]
    if h > imsize and w > imsize:
        top = (h - imsize) // 2
        left = (w - imsize) // 2
        return im_bgr[top:top+imsize, left:left+imsize]
    return cv2.resize(im_bgr, (imsize, imsize))


# ─────────────────────────────────────────────────────────────
# STEP 3 — REGULAR GRID POINTS (replaces superpixel centroids)
# ─────────────────────────────────────────────────────────────
def get_grid_points(image_shape: tuple, n_points: int = GRID_POINTS) -> np.ndarray:
    """
    Generate a regular grid of approximately n_points (x, y) positions
    spread evenly over the image.

    Parameters
    ----------
    image_shape : (H, W) or (H, W, C)
    n_points    : target number of grid points

    Returns
    -------
    points_xy : (n_points, 2) float32 array of (x, y) coordinates
    """
    H, W = image_shape[:2]

    # Compute grid dimensions that give ~n_points cells
    aspect = W / H
    n_rows = max(1, int(np.round(np.sqrt(n_points / aspect))))
    n_cols = max(1, int(np.round(n_points / n_rows)))

    # Evenly spaced coordinates with a half-step margin
    ys = np.linspace(0.5 * H / n_rows, H - 0.5 * H / n_rows, n_rows)
    xs = np.linspace(0.5 * W / n_cols, W - 0.5 * W / n_cols, n_cols)

    grid_x, grid_y = np.meshgrid(xs, ys)
    points_xy = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float32)
    return points_xy


# ─────────────────────────────────────────────────────────────
# WHITE BALANCE HELPER
# ─────────────────────────────────────────────────────────────
def white_patch_with_gradient_mask(image, dilation_radius=3, threshold=0.1, use_flat_areas=True):
    img_float = img_as_float(image)
    gray = color.rgb2gray(img_float)

    gradient = filters.sobel(gray)
    selem = morphology.disk(dilation_radius)
    expanded_gradient = morphology.dilation(gradient, selem)
    norm_gradient = expanded_gradient / (expanded_gradient.max() + 1e-8)

    mask = norm_gradient < threshold if use_flat_areas else norm_gradient >= threshold

    balanced_image = np.zeros_like(img_float)
    if np.sum(mask) == 0:
        print("Warning: Mask is empty. Returning original image.")
        return img_float, mask

    for channel in range(3):
        ch_data = img_float[:, :, channel]
        masked_pixels = ch_data[mask]
        channel_max = masked_pixels.max() if masked_pixels.size > 0 else 1.0
        if channel_max == 0:
            channel_max = 1.0
        balanced_image[:, :, channel] = np.clip(ch_data / channel_max, 0, 1)

    return balanced_image, mask


# ─────────────────────────────────────────────────────────────
# COLOR FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────
def compute_color_feature(image):
    wb_image, _ = white_patch_with_gradient_mask(image)
    lab_image = color.rgb2lab(wb_image)
    a_channel = lab_image[:, :, 1]
    b_channel = lab_image[:, :, 2]
    hue = np.arctan2(b_channel, a_channel)
    return lab_image, hue


# ─────────────────────────────────────────────────────────────
# LBP HISTOGRAM COMPUTATION
# ─────────────────────────────────────────────────────────────
def compute_lbp_histogram(lbp_image, mask, n_bins=LBP_BINS):
    lbp_values = lbp_image[mask]
    lbp_hist, _ = np.histogram(lbp_values, bins=n_bins, range=(0, n_bins))
    lbp_hist = lbp_hist.astype(np.float32) / (np.sum(lbp_hist) + 1e-7)
    return lbp_hist


# ─────────────────────────────────────────────────────────────
# PRE-COMPUTE REGION-BASED FEATURES FOR AN IMAGE
# ─────────────────────────────────────────────────────────────
def precompute_region_features(image_bgr: np.ndarray):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    
    # LBP
    lbp = skfeature.local_binary_pattern(gray, P=LBP_P, R=LBP_R, method='ror')
    
    # Gabor Responses
    gabor_responses = []
    for kernel in GABOR_KERNELS:
        fimg = cv2.filter2D(gray, cv2.CV_32F, kernel)
        gabor_responses.append(fimg)
    
    # Color
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    lab_image, hue_image = compute_color_feature(image_rgb)
    
    return lbp, lab_image, hue_image, gabor_responses


# ─────────────────────────────────────────────────────────────
# MODULE: MULTI-FEATURE EXTRACTOR PER GRID POINT
# ─────────────────────────────────────────────────────────────
def _make_patch_mask(y_int: int, x_int: int, H: int, W: int, half: int = 8) -> np.ndarray:
    """
    Build a boolean patch mask of size (2*half x 2*half) centred at (y_int, x_int),
    clamped to image boundaries.  Used in place of the superpixel region mask.
    """
    mask = np.zeros((H, W), dtype=bool)
    y0 = max(0, y_int - half)
    y1 = min(H, y_int + half)
    x0 = max(0, x_int - half)
    x1 = min(W, x_int + half)
    mask[y0:y1, x0:x1] = True
    return mask


def extract_multi_features_at_point(gray: np.ndarray,
                                    points_xy: np.ndarray,
                                    labels: np.ndarray,        # kept for API compat, unused
                                    lbp_image: np.ndarray,
                                    lab_image: np.ndarray,
                                    hue_image: np.ndarray,
                                    gabor_responses: list) -> np.ndarray:
    """
    Extract concatenated features at each grid point:
    - Multi-scale / multi-sample SIFT descriptor (128-d)
    - LBP histogram over a local patch (LBP_BINS-d)
    - Color stats: mean LAB (3-d) + mean hue (1-d) over local patch
    - Gabor mean responses (len(GABOR_KERNELS)-d)

    Returns: (N_points, FEATURE_DIM) array
    """
    H, W = gray.shape[:2]
    descriptors = []
    SCALES = [16, 32, 64]

    try:
        detector = cv2.SIFT_create()
    except AttributeError:
        detector = cv2.xfeatures2d.SIFT_create()

    for x, y in points_xy:
        feat_list = []

        x_int = int(np.clip(x, 0, W - 1))
        y_int = int(np.clip(y, 0, H - 1))

        # --- A. MULTI-SCALE SIFT at the grid point ---
        all_sift_for_pt = []
        for s in SCALES:
            kp = cv2.KeyPoint(x=float(x), y=float(y), size=s)
            _, sift_desc = detector.compute(gray, [kp])
            if sift_desc is not None:
                d = sift_desc[0].astype(np.float32)
                d /= (np.linalg.norm(d) + 1e-7)
                all_sift_for_pt.append(d)

        if all_sift_for_pt:
            sift_feat = np.mean(all_sift_for_pt, axis=0)
            sift_feat /= (np.linalg.norm(sift_feat) + 1e-7)
            feat_list.append(sift_feat)
        else:
            feat_list.append(np.zeros(128, dtype=np.float32))

        # --- B. Local patch mask (replaces superpixel region mask) ---
        mask = _make_patch_mask(y_int, x_int, H, W, half=8)

        # --- C. LBP HISTOGRAM over patch ---
        feat_list.append(compute_lbp_histogram(lbp_image, mask))

        # --- D. COLOR FEATURES over patch ---
        if np.sum(mask) > 0:
            color_feat = np.array([
                np.mean(lab_image[mask, 0]), np.mean(lab_image[mask, 1]),
                np.mean(lab_image[mask, 2]), np.mean(hue_image[mask])
            ], dtype=np.float32)
            color_feat /= (np.linalg.norm(color_feat) + 1e-7)
        else:
            color_feat = np.zeros(4, dtype=np.float32)
        feat_list.append(color_feat)

        # --- E. GABOR FEATURES over patch ---
        if np.sum(mask) > 0:
            g_feat = np.array([np.mean(resp[mask]) for resp in gabor_responses],
                               dtype=np.float32)
            g_feat /= (np.linalg.norm(g_feat) + 1e-7)
            feat_list.append(g_feat)
        else:
            feat_list.append(np.zeros(len(GABOR_KERNELS), dtype=np.float32))

        descriptors.append(np.concatenate(feat_list).astype(np.float32))

    return (np.array(descriptors, dtype=np.float32)
            if descriptors
            else np.zeros((0, FEATURE_DIM), dtype=np.float32))


# ─────────────────────────────────────────────────────────────
# MODULE: Process one image → descriptors
# ─────────────────────────────────────────────────────────────
def image_to_descriptors(path: str) -> np.ndarray:
    """
    Extract multi-feature descriptors for all grid points in an image.
    Returns: (N_points, FEATURE_DIM) array  — may be (0, FEATURE_DIM) on failure.
    """
    im_bgr = cv2.imread(path)
    if im_bgr is None:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    im_bgr = im_prep(im_bgr, IMSIZE)
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)

    # ── GRID POINTS instead of superpixel centroids ──────────────────────
    points_xy = get_grid_points(im_bgr.shape, GRID_POINTS)
    if points_xy.shape[0] == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    lbp_img, lab_img, hue_img, gabor = precompute_region_features(im_bgr)

    # labels array is no longer used; pass a dummy zeros array
    dummy_labels = np.zeros(im_bgr.shape[:2], dtype=np.int32)

    return extract_multi_features_at_point(
        gray, points_xy, dummy_labels, lbp_img, lab_img, hue_img,
        gabor_responses=gabor
    )


def extract_image_with_label(path: str, label: str, label_map: dict):
    """Wrapper for parallel processing."""
    desc = image_to_descriptors(path)
    return desc, label_map[label], path


# ─────────────────────────────────────────────────────────────
# STEP 5 — NORMALIZED BOW HISTOGRAM
# ─────────────────────────────────────────────────────────────
def bow_histogram(word_indices: np.ndarray, k: int) -> np.ndarray:
    H = np.bincount(word_indices, minlength=k).astype(np.float32)
    s = H.sum()
    if s > 0:
        H /= s
    return H


# ─────────────────────────────────────────────────────────────
# Build BoW for TRAINING from already-computed IDX
# ─────────────────────────────────────────────────────────────
def build_bow_from_idx(IDX: np.ndarray,
                       desc_counts: list,
                       image_labels: list,
                       K: int):
    BOW_list = []
    labels_list = []
    offset = 0

    for count, label_idx in zip(desc_counts, image_labels):
        if count == 0:
            BOW_list.append(np.zeros(K, dtype=np.float32))
        else:
            words = IDX[offset: offset + count]
            BOW_list.append(bow_histogram(words, K))
        labels_list.append(label_idx)
        offset += count

    return np.array(BOW_list, dtype=np.float32), np.array(labels_list, dtype=np.int32)


# ─────────────────────────────────────────────────────────────
# MODULE: Process ONE image → BoW histogram (for parallel test)
# ─────────────────────────────────────────────────────────────
def _bow_for_one_image(path: str, label: str, label_map: dict,
                       C: np.ndarray, K: int, pca=None):
    im_bgr = cv2.imread(path)
    if im_bgr is None:
        return np.zeros(K, dtype=np.float32), label_map[label]

    im_bgr = im_prep(im_bgr, IMSIZE)
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)

    # ── GRID POINTS instead of superpixel centroids ──────────────────────
    points_xy = get_grid_points(im_bgr.shape, GRID_POINTS)
    if points_xy.shape[0] == 0:
        return np.zeros(K, dtype=np.float32), label_map[label]

    lbp_img, lab_img, hue_img, gabor = precompute_region_features(im_bgr)

    dummy_labels = np.zeros(im_bgr.shape[:2], dtype=np.int32)

    desc = extract_multi_features_at_point(
        gray, points_xy, dummy_labels, lbp_img, lab_img, hue_img,
        gabor_responses=gabor
    )

    if desc.shape[0] == 0:
        return np.zeros(K, dtype=np.float32), label_map[label]

    if pca is not None:
        desc = pca.transform(desc)

    D = cdist(desc.astype(np.float64), C.astype(np.float64))
    words = D.argmin(axis=1)

    return bow_histogram(words, K), label_map[label]


def build_bow_representation_parallel(data_paths, label_map, C, K, pca=None):
    results = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(_bow_for_one_image)(path, label, label_map, C, K, pca)
        for path, label in data_paths
    )

    BOW_list    = [r[0] for r in results]
    labels_list = [r[1] for r in results]
    return np.array(BOW_list, dtype=np.float32), np.array(labels_list, dtype=np.int32)


# ─────────────────────────────────────────────────────────────
# MODULE: CLASSIFIER CREATION (Random Forest)
# ─────────────────────────────────────────────────────────────
def create_classifier(n_estimators=RF_N_ESTIMATORS,
                      max_depth=RF_MAX_DEPTH,
                      min_samples_split=RF_MIN_SAMPLES,
                      random_state=42):

    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        criterion='gini',
        random_state=random_state,
        n_jobs=-1,
        verbose=0
    )


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=== Loading dataset paths ===")
    train_data, class_names = load_dataset_paths(TRAIN_ROOT)
    test_data, _ = load_dataset_paths(TEST_ROOT)

    label_map = {name: i for i, name in enumerate(class_names)}
    test_data = [(p, l) for p, l in test_data if l in label_map]

    n_classes = len(class_names)
    print(f"Classes: {class_names}")
    print(f"Feature dim: {FEATURE_DIM} (SIFT:128 + LBP:{LBP_BINS} + Color:4 + Gabor:{len(GABOR_KERNELS)})")
    print(f"Grid points per image: {GRID_POINTS}")
    print(f"Multiprocessing: {USE_MULTIPROCESSING} (n_jobs={N_JOBS})")
    if N_JOBS == -1:
        print(f"  → Will use all {multiprocessing.cpu_count()} CPU cores")

    # ── FEATURE EXTRACTION + VOCABULARY (cached) ─────────────────────
    if not os.path.exists(CACHE_FILE):

        print("\n=== Feature extraction (SIFT + LBP + Color + Gabor) — regular grid ===")
        all_desc = []
        image_labels = []
        desc_counts = []

        t0 = time.time()

        if USE_MULTIPROCESSING:
            print(f"  → Parallel extraction with {N_JOBS} jobs...")
            results = Parallel(n_jobs=N_JOBS, verbose=10)(
                delayed(extract_image_with_label)(path, label, label_map)
                for path, label in train_data
            )
            for desc, label_idx, path in results:
                if desc.shape[0] == 0:
                    print(f"  WARNING: no descriptors for {path}")
                all_desc.append(desc)
                image_labels.append(label_idx)
                desc_counts.append(desc.shape[0])
        else:
            for i, (path, label) in enumerate(train_data):
                desc = image_to_descriptors(path)
                if desc.shape[0] == 0:
                    print(f"  WARNING: no descriptors for {path}")
                all_desc.append(desc)
                image_labels.append(label_map[label])
                desc_counts.append(desc.shape[0])
                if i % 20 == 0:
                    print(f"  {i}/{len(train_data)} images processed...")

        print(f"  Extraction done in {time.time()-t0:.1f}s")

        valid_desc = [d for d in all_desc if d.shape[0] > 0]
        features = np.vstack(valid_desc)
        print(f"  Total descriptors: {features.shape[0]} | Dim: {features.shape[1]}")

        if USE_PCA:
            print(f"\n=== Reducing Dimensions with PCA ({PCA_COMPONENTS}) ===")
            t0_pca = time.time()
            pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
            features = pca.fit_transform(features)
            print(f"  Reduced dim from {FEATURE_DIM} to {features.shape[1]}")
            print(f"  PCA done in {time.time()-t0_pca:.1f}s")
        else:
            pca = None

        if USE_DBSCAN:
            print("\n=== Clustering (DBSCAN) ===")
            t0 = time.time()
            dbscan = DBSCAN(eps=0.2, min_samples=5)
            IDX = dbscan.fit_predict(features)
            unique_labels = set(IDX)
            centers = []
            for label in unique_labels:
                if label != -1:
                    class_member_mask = (IDX == label)
                    centers.append(features[class_member_mask].mean(axis=0))
            C = np.array(centers)
            K = len(C)
            print(f"  DBSCAN found {K} clusters (excluding noise)")
        else:
            print(f"\n=== Clustering (K-Means, K={K}) ===")
            t0 = time.time()
            kmeans = KMeans(n_clusters=K, random_state=42, n_init=5, max_iter=300)
            IDX = kmeans.fit_predict(features)
            C = kmeans.cluster_centers_

        print(f"  Done in {time.time()-t0:.1f}s")

        print("\n=== Building training BoW (reusing KMeans IDX — no re-extraction) ===")
        t0 = time.time()
        BOW_tr, labels_tr = build_bow_from_idx(IDX, desc_counts, image_labels, K)
        print(f"  Done in {time.time()-t0:.1f}s")
        print(f"  BOW_tr shape: {BOW_tr.shape}")

        joblib.dump(pca, "pca_model.pkl")
        np.savez(CACHE_FILE, BOW_tr=BOW_tr, labels_tr=labels_tr, C=C)
        print(f"  Saved cache → {CACHE_FILE}")

    else:
        print(f"\nLoading cached data from {CACHE_FILE}...")
        data = np.load(CACHE_FILE)
        BOW_tr = data["BOW_tr"]
        labels_tr = data["labels_tr"]
        C = data["C"]
        pca = joblib.load("pca_model.pkl") if USE_PCA else None
        print(f"  BOW_tr: {BOW_tr.shape}  |  C: {C.shape}")

    # ── TRAIN CLASSIFIER ─────────────────────────────────────────────────
    print("\n=== Training Random Forest ===")
    t0 = time.time()
    clf = create_classifier()
    clf.fit(BOW_tr, labels_tr)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── BOW HISTOGRAMS FOR TEST SET ───────────────────────────────────────
    print("\n=== Building test BoW ===")
    t0 = time.time()
    BOW_te, labels_te = build_bow_representation_parallel(test_data, label_map, C, K, pca)
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"  BOW_te shape: {BOW_te.shape}")

    # ── CLASSIFY TEST SET ─────────────────────────────────────────────────
    print("\n=== Classification ===")
    t0 = time.time()
    predicted_class = clf.predict(BOW_te)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── PERFORMANCE ───────────────────────────────────────────────────────
    CM = confusion_matrix(labels_te, predicted_class)
    CM_norm = CM.astype(np.float64) / CM.sum(axis=1, keepdims=True)
    accuracy = np.diag(CM_norm).mean()

    print("\nNormalized Confusion Matrix:")
    print(np.round(CM_norm, 3))
    print(f"\nAccuracy (mean diagonal): {accuracy:.4f}  ({accuracy*100:.2f}%)")

    # ── PLOT ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(max(8, n_classes * 0.9), max(7, n_classes * 0.85)))
    im = ax.imshow(CM_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Normalized Confusion Matrix\nAccuracy = {accuracy*100:.2f}%",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels(class_names)

    thresh = CM_norm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, f"{CM_norm[i,j]:.2f}", ha="center", va="center",
                    color="white" if CM_norm[i, j] > thresh else "black", fontsize=7)

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=130)
    plt.show()
    print("Saved → confusion_matrix.png")