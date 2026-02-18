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
  - Total: 148-d per superpixel centroid
"""

import os
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from glob import glob
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix
from skimage import segmentation, color, filters, morphology, feature as skfeature
from skimage.util import img_as_float
from skimage.measure import regionprops
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from joblib import Parallel, delayed
import multiprocessing

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
TRAIN_ROOT   = "../exam_dataset/valid/"
TEST_ROOT    = "../exam_dataset/test_degradato/"
IMSIZE       = 224
K            = 200           # vocabulary size
N_SEGMENTS   = 200           # SLIC superpixels per image
COMPACTNESS  = 10            # SLIC compactness
CACHE_FILE   = "data.npz"

# Feature dimensions: 128 (SIFT) + 16 (LBP) + 4 (LAB+Hue) = 148
FEATURE_DIM  = 148
LBP_BINS     = 16            # LBP histogram bins (uniform patterns)
LBP_P        = 8             # LBP neighbors
LBP_R        = 1             # LBP radius

# Superpixel augmentation config
AUGMENT_SUPERPIXELS = False
AUG_N_SAMPLES       = 2      # Additional samples per superpixel
AUG_STD_DEV         = 5.0    # Pixel std dev for centroid jitter

# Multiprocessing config
USE_MULTIPROCESSING = True
N_JOBS = -1  # -1 = all CPU cores

# Random Forest config
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH    = None       # None = unlimited
RF_MIN_SAMPLES  = 2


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
# STEP 3 — SUPERPIXEL SEGMENTATION & CENTROIDS
# ─────────────────────────────────────────────────────────────
def get_superpixel_labels_and_centroids(rgb):
    """
    Run SLIC on RGB image and return labels + centroids.
    """
    # FIX: channel_axis=-1 tells SLIC this is a 2D color image, not a 3D volume
    labels = segmentation.slic(
        rgb, 
        n_segments=N_SEGMENTS, 
        compactness=COMPACTNESS,
        channel_axis=-1,    
        start_label=1
    )
    
    # Calculate centroids
    regions = regionprops(labels)
    if not regions:
        return labels, np.zeros((0, 2), dtype=np.float32)
        
    centroids = np.array([r.centroid for r in regions], dtype=np.float32)
    
    # regionprops returns (y, x), we need (x, y) for OpenCV
    centroids = centroids[:, ::-1]
    
    return labels, centroids


# ─────────────────────────────────────────────────────────────
# MODULE: SUPERPIXEL AUGMENTATION
# ─────────────────────────────────────────────────────────────
def augment_superpixel_centroids(centroids: np.ndarray, 
                                  labels: np.ndarray,
                                  n_samples: int = AUG_N_SAMPLES,
                                  std_dev: float = AUG_STD_DEV) -> np.ndarray:
    """
    Generate augmented centroid samples by jittering original centroids.
    Each superpixel gets n_samples additional points within its region.
    
    Returns: augmented centroids array (original + augmented)
    """
    if not AUGMENT_SUPERPIXELS or n_samples <= 0:
        return centroids
    
    augmented = [centroids]  # Start with original centroids
    
    for lbl in np.unique(labels):
        ys, xs = np.where(labels == lbl)
        if len(xs) == 0:
            continue
            
        # Compute region bounds for valid jitter
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        
        # Original centroid for this superpixel
        orig_cx = xs.mean()
        orig_cy = ys.mean()
        
        # Generate n_samples jittered points within region
        for _ in range(n_samples):
            # Random jitter within region bounds (clipped)
            jitter_x = np.random.normal(orig_cx, std_dev)
            jitter_y = np.random.normal(orig_cy, std_dev)
            
            # Clip to valid region
            jitter_x = np.clip(jitter_x, x_min, x_max)
            jitter_y = np.clip(jitter_y, y_min, y_max)
            
            augmented.append(np.array([[jitter_x, jitter_y]], dtype=np.float32))
    
    if len(augmented) > 1:
        return np.vstack(augmented)
    return centroids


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
    
    if use_flat_areas:
        mask = norm_gradient < threshold
    else:
        mask = norm_gradient >= threshold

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
        scale_factor = 1.0 / channel_max
        balanced_image[:, :, channel] = np.clip(ch_data * scale_factor, 0, 1)

    return balanced_image, mask


# ─────────────────────────────────────────────────────────────
# COLOR FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────
def compute_color_feature(image):
    """
    Returns LAB image and Hue channel (from LAB a/b).
    """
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
    """
    Compute normalized LBP histogram for a masked region.
    """
    lbp_values = lbp_image[mask]
    lbp_hist, _ = np.histogram(lbp_values, bins=n_bins, range=(0, n_bins))
    lbp_hist = lbp_hist.astype(np.float32) / (np.sum(lbp_hist) + 1e-7)
    return lbp_hist


# ─────────────────────────────────────────────────────────────
# PRE-COMPUTE REGION-BASED FEATURES FOR AN IMAGE
# ─────────────────────────────────────────────────────────────
def precompute_region_features(image_bgr: np.ndarray):
    """
    Pre-compute LBP, LAB, and Hue images for efficient region queries.
    Returns: (lbp_image, lab_image, hue_image)
    """
    # LBP: uniform patterns, P neighbors, R radius
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lbp = skfeature.local_binary_pattern(gray, P=LBP_P, R=LBP_R, method='uniform')
    
    # LAB + Hue with white-balance awareness
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    lab_image, hue_image = compute_color_feature(image_rgb)
    
    return lbp, lab_image, hue_image


# ─────────────────────────────────────────────────────────────
# MODULE: MULTI-FEATURE EXTRACTOR PER SUPERPIXEL CENTROID
# ─────────────────────────────────────────────────────────────
def extract_multi_features_at_point(gray: np.ndarray,
                                    points_xy: np.ndarray,
                                    labels: np.ndarray,
                                    lbp_image: np.ndarray,
                                    lab_image: np.ndarray,
                                    hue_image: np.ndarray) -> np.ndarray:
    """
    Extract concatenated features at each superpixel centroid:
    - SIFT descriptor (128-d)
    - LBP histogram (16-d)
    - Color stats: mean LAB (3-d) + mean hue (1-d)
    
    Returns: (N_points, 148) array
    """
    descriptors = []
    
    # Create SIFT detector once
    try:
        detector = cv2.xfeatures2d.SIFT_create()
    except AttributeError:
        detector = cv2.SIFT_create()
    
    for i, (x, y) in enumerate(points_xy):
        feat_list = []
        
        # 1. SIFT at centroid point (fixed scale)
        kp = cv2.KeyPoint(x=float(x), y=float(y), size=16)
        _, sift_desc = detector.compute(gray, [kp])
        if sift_desc is not None and sift_desc.shape[0] > 0:
            # L2 normalize SIFT for better matching
            feat = sift_desc[0].astype(np.float32)
            feat = feat / (np.linalg.norm(feat) + 1e-7)
            feat_list.append(feat)
        else:
            feat_list.append(np.zeros(128, dtype=np.float32))
        
        # 2. Get mask for this superpixel region
        x_int, y_int = int(np.clip(x, 0, gray.shape[1]-1)), int(np.clip(y, 0, gray.shape[0]-1))
        sp_label = labels[y_int, x_int]
        mask = (labels == sp_label)
        
        # 3. LBP histogram for region (already normalized)
        lbp_hist = compute_lbp_histogram(lbp_image, mask)
        feat_list.append(lbp_hist)
        
        # 4. Color features: mean LAB + mean hue in region
        if np.sum(mask) > 0:
            mean_l = np.mean(lab_image[mask, 0])
            mean_a = np.mean(lab_image[mask, 1])
            mean_b = np.mean(lab_image[mask, 2])
            mean_h = np.mean(hue_image[mask])
            color_feat = np.array([mean_l, mean_a, mean_b, mean_h], dtype=np.float32)
            # L2 normalize color features
            color_feat = color_feat / (np.linalg.norm(color_feat) + 1e-7)
        else:
            color_feat = np.zeros(4, dtype=np.float32)
        feat_list.append(color_feat)
        
        # Concatenate all features
        combined = np.concatenate(feat_list).astype(np.float32)
        descriptors.append(combined)
    
    return np.array(descriptors, dtype=np.float32) if descriptors else np.zeros((0, FEATURE_DIM), dtype=np.float32)


# ─────────────────────────────────────────────────────────────
# MODULE: Process one image into MULTI-FEATURE descriptors
# ─────────────────────────────────────────────────────────────
def image_to_descriptors(path: str) -> np.ndarray:
    """
    Extract multi-feature descriptors for all superpixel centroids in an image.
    Includes optional superpixel augmentation.
    Returns: (N_centroids, FEATURE_DIM) array
    """
    im_bgr = cv2.imread(path)
    if im_bgr is None:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    
    im_bgr = im_prep(im_bgr, IMSIZE)
    
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
    # SLIC segmentation + centroids (on grayscale)
    labels, centroids = get_superpixel_labels_and_centroids(rgb)
    
    if centroids.shape[0] == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    
    # Augment centroids (jittered samples per superpixel)
    if AUGMENT_SUPERPIXELS:
        centroids = augment_superpixel_centroids(centroids, labels)
    
    # Pre-compute region features once per image
    lbp_img, lab_img, hue_img = precompute_region_features(im_bgr)
    
    # Extract multi-features at all centroids
    return extract_multi_features_at_point(gray, centroids, labels, lbp_img, lab_img, hue_img)


# ─────────────────────────────────────────────────────────────
# MODULE: Extract descriptors + labels for one image (for parallel)
# ─────────────────────────────────────────────────────────────
def extract_image_with_label(path: str, label: str, label_map: dict):
    """
    Wrapper for parallel processing: extracts descriptors and returns with label.
    """
    desc = image_to_descriptors(path)
    label_idx = label_map[label]
    return desc, label_idx, path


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
# MODULE: CLASSIFIER CREATION (Random Forest)
# ─────────────────────────────────────────────────────────────
def create_classifier(n_estimators=RF_N_ESTIMATORS, 
                      max_depth=RF_MAX_DEPTH,
                      min_samples_split=RF_MIN_SAMPLES,
                      random_state=42):
    """
    Create a RandomForestClassifier.
    Modular for easy hyperparameter tuning.
    """
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        criterion='gini',
        random_state=random_state,
        n_jobs=-1,
        verbose=0
    )
    return clf


# ─────────────────────────────────────────────────────────────
# MODULE: BUILD BOW REPRESENTATION FOR A DATASET
# ─────────────────────────────────────────────────────────────
def build_bow_representation(data_paths, label_map, C, K):
    """
    Build BoW histograms for a list of images using pre-computed vocabulary C.
    
    Returns: (BOW_array, labels_array)
    """
    BOW_list = []
    labels_list = []
    
    for i, (path, label) in enumerate(data_paths):
        im_bgr = cv2.imread(path)
        if im_bgr is None:
            continue

        im_bgr = im_prep(im_bgr, IMSIZE)
        gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)

        rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        # SLIC segmentation + centroids (on grayscale)
        labels, centroids = get_superpixel_labels_and_centroids(rgb)
        
        if centroids.shape[0] == 0:
            BOW_list.append(np.zeros(K, dtype=np.float32))
            labels_list.append(label_map[label])
            continue
            
        # Augment if enabled
        if AUGMENT_SUPERPIXELS:
            centroids = augment_superpixel_centroids(centroids, labels)
            
        lbp_img, lab_img, hue_img = precompute_region_features(im_bgr)
        desc = extract_multi_features_at_point(gray, centroids, labels, lbp_img, lab_img, hue_img)

        if desc.shape[0] == 0:
            BOW_list.append(np.zeros(K, dtype=np.float32))
        else:
            # Nearest centroid assignment (Euclidean distance)
            D = cdist(desc.astype(np.float64), C.astype(np.float64))
            words = D.argmin(axis=1)
            BOW_list.append(bow_histogram(words, K))

        labels_list.append(label_map[label])
    
    return np.array(BOW_list, dtype=np.float32), np.array(labels_list, dtype=np.int32)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Load both splits using the folder-based loader
    print("=== Loading dataset paths ===")
    train_data, class_names = load_dataset_paths(TRAIN_ROOT)
    test_data, _ = load_dataset_paths(TEST_ROOT)

    # Build label map: class_name -> integer index
    label_map = {name: i for i, name in enumerate(class_names)}
    # Drop test images whose class was not seen at training time
    test_data = [(p, l) for p, l in test_data if l in label_map]

    n_classes = len(class_names)
    print(f"Classes: {class_names}")
    print(f"Feature dim: {FEATURE_DIM} (SIFT:{128} + LBP:{LBP_BINS} + Color:4)")
    print(f"Superpixel augmentation: {AUGMENT_SUPERPIXELS} ({AUG_N_SAMPLES} samples, std={AUG_STD_DEV})")
    print(f"Multiprocessing: {USE_MULTIPROCESSING} (n_jobs={N_JOBS})")
    if N_JOBS == -1:
        print(f"  → Will use all {multiprocessing.cpu_count()} CPU cores")

    # ── FEATURE EXTRACTION + VOCABULARY (cached) ─────────
    if not os.path.exists(CACHE_FILE):

        # ── Extract multi-feature descriptors from ALL training images ───
        print("\n=== Estrazione features multi-sorgente (SIFT + LBP + Color) ===")
        all_desc = []      # list of (M_i, FEATURE_DIM) arrays
        all_labels = []    # parallel list of integer class indices

        t0 = time.time()
        
        if USE_MULTIPROCESSING:
            print(f"  → Running parallel extraction with {N_JOBS} jobs...")
            
            results = Parallel(n_jobs=N_JOBS, verbose=10)(
                delayed(extract_image_with_label)(path, label, label_map)
                for path, label in train_data
            )
            
            # Unpack results
            for desc, label_idx, path in results:
                if desc.shape[0] == 0:
                    print(f"  WARNING: no descriptors for {path}")
                    continue
                all_desc.append(desc)
                all_labels.append(np.full(len(desc), label_idx, dtype=np.int32))
        else:
            for i, (path, label) in enumerate(train_data):
                desc = image_to_descriptors(path)
                if desc.shape[0] == 0:
                    print(f"  WARNING: no descriptors for {path}")
                    continue
                all_desc.append(desc)
                all_labels.append(np.full(len(desc), label_map[label], dtype=np.int32))
                if i % 20 == 0:
                    print(f"  {i}/{len(train_data)} images processed...")

        print(f"  Done in {time.time()-t0:.1f}s")

        features = np.vstack(all_desc)       # (total_desc, FEATURE_DIM)
        desc_labels = np.concatenate(all_labels)  # (total_desc,)
        print(f"  Total descriptors: {features.shape[0]} | Dim: {features.shape[1]}")

        # ── K-Means vocabulary ───────────────────────────────────────
        print(f"\n=== Clustering (K={K}) ===")
        t0 = time.time()
        kmeans = KMeans(n_clusters=K, random_state=42, n_init=5, max_iter=300)
        IDX = kmeans.fit_predict(features)    # visual word per descriptor
        C = kmeans.cluster_centers_           # (K, FEATURE_DIM) — the vocabulary
        print(f"  Done in {time.time()-t0:.1f}s")

        # ── BoW histograms for training set ──────────────────────────
        print("\n=== Rappresentazione BOW training ===")
        t0 = time.time()
        BOW_tr, labels_tr = build_bow_representation(train_data, label_map, C, K)
        print(f"  Done in {time.time()-t0:.1f}s")
        print(f"  BOW_tr shape: {BOW_tr.shape}")

        # ── Cache ────────────────────────────────────────────────────
        np.savez(CACHE_FILE, BOW_tr=BOW_tr, labels_tr=labels_tr, C=C)
        print(f"  Saved cache -> {CACHE_FILE}")

    else:
        print(f"\nLoading cached data from {CACHE_FILE}...")
        data = np.load(CACHE_FILE)
        BOW_tr = data["BOW_tr"]
        labels_tr = data["labels_tr"]
        C = data["C"]
        print(f"  BOW_tr: {BOW_tr.shape}  |  C: {C.shape}")

    # ── TRAIN CLASSIFIER ─────────────────────────────────────────────
    print("\n=== Addestramento Random Forest Ensemble ===")
    t0 = time.time()

    clf = create_classifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_split=RF_MIN_SAMPLES,
        random_state=42
    )
    clf.fit(BOW_tr, labels_tr)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── BOW HISTOGRAMS FOR TEST SET ──────────────────────────────────
    print("\n=== Rappresentazione BOW test ===")
    t0 = time.time()
    BOW_te, labels_te = build_bow_representation(test_data, label_map, C, K)
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"  BOW_te shape: {BOW_te.shape}")

    # ── CLASSIFY TEST SET ────────────────────────────────────────────
    print("\n=== Classificazione test set ===")
    t0 = time.time()
    predicted_class = clf.predict(BOW_te)
    print(f"  Done in {time.time()-t0:.1f}s")

    # ── PERFORMANCE (normalized confusion matrix) ────────────────────
    CM = confusion_matrix(labels_te, predicted_class)
    CM_norm = CM.astype(np.float64) / CM.sum(axis=1, keepdims=True)
    accuracy = np.diag(CM_norm).mean()

    print("\nNormalized Confusion Matrix:")
    print(np.round(CM_norm, 3))
    print(f"\nAccuracy (mean diagonal): {accuracy:.4f}  ({accuracy*100:.2f}%)")

    # ── PLOT ─────────────────────────────────────────────────────────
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
    print("Saved -> confusion_matrix.png")