"""
Superpixel-based Image Segmentation with Clustering
Author: Claude
"""

from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries, slic
from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler

import numpy as np
from skimage.feature import local_binary_pattern

class SuperpixelSegmenter:
    """
    A class for superpixel-based image segmentation and clustering.
    """

    def __init__(self, n_segments=100, compactness=10, sigma=1):
        """
        Initialize the superpixel segmenter.

        Args:
            n_segments: Approximate number of superpixels
            compactness: Balance between color proximity and space proximity
            sigma: Gaussian smoothing parameter
        """
        self.n_segments = n_segments
        self.compactness = compactness
        self.sigma = sigma

    def generate_superpixels(self, image: np.ndarray) -> np.ndarray:
        """
        Generate superpixels using SLIC algorithm.

        Args:
            image: Input image (BGR or RGB format)

        Returns:
            labels: Superpixel label array
        """
        # Convert to LAB color space for better perceptual uniformity
        image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        labels = slic(image_lab, n_segments=self.n_segments, compactness=self.compactness, sigma=self.sigma)

        return labels


    def extract_superpixel_features(
        self, image: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        """
        Extract handcrafted features for each superpixel.
        Features include:
        - HSV color histogram (for color matching)
        - LBP (Local Binary Pattern) for texture
        - Laws texture energy features
        - Position features (centroid)
        - Size (number of pixels)
        
        Args:
            image: Input image (BGR format)
            labels: Superpixel label array
            
        Returns:
            features: Feature matrix (n_superpixels, n_features)
        """
        n_superpixels = np.max(labels) + 1
        features_list = []
        
        # Convert to different color spaces
        image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Compute LBP for entire image (radius=1, n_points=8)
        lbp_image = local_binary_pattern(image_gray, P=8, R=1, method='uniform')
        
        # Compute Laws texture features for entire image
        laws_features = self._compute_laws_features(image_gray)
        
        for sp_id in range(n_superpixels):
            mask = labels == sp_id
            
            # Skip if superpixel is empty
            if not np.any(mask):
                continue
            
            # 1. HSV Color Histogram Features
            hsv_hist = self._compute_hsv_histogram(image_hsv, mask)
            
            # 2. LBP Texture Features
            lbp_hist = self._compute_lbp_histogram(lbp_image, mask)
            
            # 3. Laws Texture Features
            laws_vector = self._extract_laws_features(laws_features, mask)
            
            # 4. Position features (normalized centroid)
            coords = np.argwhere(mask)
            centroid_y = np.mean(coords[:, 0]) / image.shape[0]
            centroid_x = np.mean(coords[:, 1]) / image.shape[1]
            
            # 5. Size feature (normalized)
            size = np.sum(mask) / (image.shape[0] * image.shape[1])
            
            # Combine all features
            feature_vector = np.concatenate([
                #hsv_hist,           # HSV histogram features
                lbp_hist,           # LBP histogram features
                #laws_vector,        # Laws texture features
                [centroid_y],       # 1 feature
                [centroid_x],       # 1 feature
                [size],             # 1 feature
            ])
            
            features_list.append(feature_vector)
        
        return np.array(features_list)


    def _compute_hsv_histogram(self, image_hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute HSV color histogram for a superpixel region.
        
        Args:
            image_hsv: HSV image
            mask: Boolean mask for the superpixel
            
        Returns:
            Concatenated histogram features
        """
        # Extract HSV values for the masked region
        h_values = image_hsv[:, :, 0][mask]
        s_values = image_hsv[:, :, 1][mask]
        v_values = image_hsv[:, :, 2][mask]
        
        # Compute histograms for each channel
        # H: 0-179 (OpenCV uses 0-179 for hue), bins=16
        # S: 0-255, bins=8
        # V: 0-255, bins=8
        h_hist, _ = np.histogram(h_values, bins=16, range=(0, 180))
        s_hist, _ = np.histogram(s_values, bins=8, range=(0, 256))
        v_hist, _ = np.histogram(v_values, bins=8, range=(0, 256))
        
        # Normalize histograms
        h_hist = h_hist.astype(np.float32) / (np.sum(h_hist) + 1e-7)
        s_hist = s_hist.astype(np.float32) / (np.sum(s_hist) + 1e-7)
        v_hist = v_hist.astype(np.float32) / (np.sum(v_hist) + 1e-7)
        
        # Concatenate: 16 + 8 + 8 = 32 features
        return np.concatenate([h_hist, s_hist, v_hist])


    def _compute_lbp_histogram(self, lbp_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Compute LBP histogram for a superpixel region.
        
        Args:
            lbp_image: Pre-computed LBP image
            mask: Boolean mask for the superpixel
            
        Returns:
            Normalized LBP histogram
        """
        # Extract LBP values for the masked region
        lbp_values = lbp_image[mask]
        
        # For uniform LBP with P=8, we have 59 bins (58 uniform patterns + 1 non-uniform)
        n_bins = 32  # You can use 59 for full uniform LBP or reduce for efficiency
        lbp_hist, _ = np.histogram(lbp_values, bins=n_bins, range=(0, n_bins))
        
        # Normalize
        lbp_hist = lbp_hist.astype(np.float32) / (np.sum(lbp_hist) + 1e-7)
        
        return lbp_hist


    def _compute_laws_features(self, image_gray: np.ndarray) -> np.ndarray:
        """
        Compute Laws texture energy features for the entire image.
        
        Laws filters are combinations of:
        L5 = [1, 4, 6, 4, 1]     (Level)
        E5 = [-1, -2, 0, 2, 1]   (Edge)
        S5 = [-1, 0, 2, 0, -1]   (Spot)
        
        Returns:
            Stack of filtered images (one per filter combination)
        """
        # Define Laws 1D kernels
        L5 = np.array([1, 4, 6, 4, 1], dtype=np.float32)
        E5 = np.array([-1, -2, 0, 2, 1], dtype=np.float32)
        S5 = np.array([-1, 0, 2, 0, -1], dtype=np.float32)
        
        # Normalize kernels
        L5 = L5 / np.sum(np.abs(L5))
        E5 = E5 / np.sum(np.abs(E5))
        S5 = S5 / np.sum(np.abs(S5))
        
        kernels_1d = [L5, E5, S5]
        kernel_names = ['L5', 'E5', 'S5']
        
        # Create 2D filters by outer product (excluding symmetric duplicates)
        filters = []
        for i, (k1, n1) in enumerate(zip(kernels_1d, kernel_names)):
            for j, (k2, n2) in enumerate(zip(kernels_1d, kernel_names)):
                if i <= j:  # Avoid duplicates (L5E5 == E5L5)
                    kernel_2d = np.outer(k1, k2)
                    filters.append(kernel_2d)
        
        # Apply filters to image
        filtered_images = []
        image_float = image_gray.astype(np.float32)
        
        for kernel in filters:
            filtered = cv2.filter2D(image_float, -1, kernel)
            # Compute texture energy (absolute value or squared)
            energy = np.abs(filtered)
            filtered_images.append(energy)
        
        return np.stack(filtered_images, axis=-1)

    def _extract_laws_features(self, laws_features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from Laws filtered images for a superpixel.
        
        Args:
            laws_features: Stack of Laws filtered images
            mask: Boolean mask for the superpixel
            
        Returns:
            Feature vector with mean and std for each Laws filter
        """
        features = []
        
        for i in range(laws_features.shape[-1]):
            filtered_region = laws_features[:, :, i][mask]
            features.append(np.mean(filtered_region))
            features.append(np.std(filtered_region))
        
        return np.array(features)

    def cluster_superpixels(
        self, features: np.ndarray, n_clusters: int, method: str = "kmeans"
    ) -> np.ndarray:
        """
        Cluster superpixels based on their features.

        Args:
            features: Feature matrix
            n_clusters: Number of clusters
            method: Clustering method ('kmeans' or 'hierarchical')

        Returns:
            cluster_labels: Cluster assignment for each superpixel
        """
        # Normalize features
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features)

        if method == "kmeans":
            clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        elif method == "hierarchical":
            clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        elif method == "dbscan":
            # DBSCAN does not require n_clusters, but we can set eps and min_samples
            return self.cluster_superpixels_spatial(features_normalized)  
        else:
            raise ValueError(f"Unknown clustering method: {method}")

        cluster_labels = clusterer.fit_predict(features_normalized)
        return cluster_labels

    def cluster_superpixels_spatial(
        self,
        features: np.ndarray,
        eps: float = 0.9,
        min_samples: int = 2,
        spatial_weight: float = 2.0,
    ) -> np.ndarray:
        """
        Cluster superpixels using DBSCAN with spatial proximity weighting.
        No fixed k required — cluster count is determined by the data.

        Args:
            features:       Feature matrix (n_superpixels, n_features)
            centroids:      Superpixel centroid coordinates (n_superpixels, 2) as (row, col)
            eps:            DBSCAN neighborhood radius (in normalized space)
            min_samples:    Minimum neighbors to form a core point
            spatial_weight: How much to upweight spatial position vs. appearance

        Returns:
            cluster_labels: Cluster per superpixel (-1 means noise/outlier)
        """
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features)

        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features_normalized)
        return labels

    def get_cluster_bounding_boxes(
        self, labels: np.ndarray, cluster_assignments: np.ndarray
    ) -> Dict[int, Tuple[int, int, int, int]]:
        """
        Get bounding boxes for each cluster.

        Args:
            labels: Superpixel label array
            cluster_assignments: Cluster assignment for each superpixel

        Returns:
            bboxes: Dictionary mapping cluster_id to (x_min, y_min, x_max, y_max)
        """
        bboxes = {}
        n_clusters = np.max(cluster_assignments) + 1

        for cluster_id in range(n_clusters):
            # Get all superpixels belonging to this cluster
            sp_ids_in_cluster = np.where(cluster_assignments == cluster_id)[0]

            # Create mask for all pixels in this cluster
            cluster_mask = np.zeros_like(labels, dtype=bool)
            for sp_id in sp_ids_in_cluster:
                cluster_mask |= labels == sp_id

            # Find bounding box
            coords = np.argwhere(cluster_mask)
            if len(coords) > 0:
                y_min, x_min = coords.min(axis=0)
                y_max, x_max = coords.max(axis=0)
                bboxes[cluster_id] = (x_min, y_min, x_max, y_max)

        return bboxes

    def crop_clusters(
        self, image: np.ndarray, bboxes: Dict[int, Tuple[int, int, int, int]]
    ) -> Dict[int, np.ndarray]:
        """
        Crop image regions for each cluster.

        Args:
            image: Input image
            bboxes: Dictionary of bounding boxes

        Returns:
            crops: Dictionary mapping cluster_id to cropped image
        """
        crops = {}
        for cluster_id, (x_min, y_min, x_max, y_max) in bboxes.items():
            crops[cluster_id] = image[y_min : y_max + 1, x_min : x_max + 1].copy()
        return crops


def process_image(
    image_path: str,
    n_superpixels: int = 100,
    n_clusters: int = 5,
    clustering_method: str = "kmeans",
) -> Tuple[Dict, Dict, np.ndarray, np.ndarray]:
    """
    Main function to process an image with superpixel segmentation and clustering.

    Args:
        image_path: Path to input image
        n_superpixels: Number of superpixels to generate
        n_clusters: Number of clusters
        clustering_method: 'kmeans' or 'hierarchical'

    Returns:
        bboxes: Dictionary of bounding boxes for each cluster
        crops: Dictionary of cropped images for each cluster
        labels: Superpixel labels
        cluster_map: Full image with cluster assignments
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")

    # Initialize segmenter
    segmenter = SuperpixelSegmenter(n_segments=n_superpixels)

    # Step 1: Generate superpixels
    print("Generating superpixels...")
    labels = segmenter.generate_superpixels(image)
    print(f"Generated {np.max(labels) + 1} superpixels")

    # Step 2: Extract features
    print("Extracting features...")
    features = segmenter.extract_superpixel_features(image, labels)
    print(f"Extracted {features.shape[1]} features per superpixel")

    # Step 3: Cluster superpixels
    print(f"Clustering superpixels using {clustering_method}...")
    cluster_assignments = segmenter.cluster_superpixels(
        features, n_clusters, clustering_method
    )

    # Step 4: Get bounding boxes
    print("Computing bounding boxes...")
    bboxes = segmenter.get_cluster_bounding_boxes(labels, cluster_assignments)

    # Step 5: Crop regions
    print("Cropping regions...")
    crops = segmenter.crop_clusters(image, bboxes)

    # Create cluster map for visualization
    cluster_map = np.zeros_like(labels)
    for sp_id, cluster_id in enumerate(cluster_assignments):
        cluster_map[labels == sp_id] = cluster_id

    return bboxes, crops, labels, cluster_map


def visualize_results(
    image_path: str,
    labels: np.ndarray,
    cluster_map: np.ndarray,
    bboxes: Dict[int, Tuple[int, int, int, int]],
    crops: Dict[int, np.ndarray],
):
    """
    Visualize the segmentation and clustering results.

    Args:
        image_path: Path to original image
        labels: Superpixel labels
        cluster_map: Cluster assignment map
        bboxes: Bounding boxes
        crops: Cropped regions
    """
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Create figure
    n_clusters = len(bboxes)
    n_cols = min(4, n_clusters + 2)
    n_rows = (n_clusters + 4) // n_cols

    fig = plt.figure(figsize=(5 * n_cols, 5 * n_rows))

    # Original image
    plt.subplot(n_rows, n_cols, 1)
    plt.imshow(image_rgb)
    plt.title("Original Image")
    plt.axis("off")

    # To visualize similarly to your original code:
    result = mark_boundaries(image_rgb, labels, color=(1, 0, 0))  # Red boundaries
    plt.subplot(n_rows, n_cols, 2)
    plt.imshow(result)
    plt.title("Superpixel Boundaries (skimage)")
    plt.axis("off")

    # Cluster map
    plt.subplot(n_rows, n_cols, 3)
    plt.imshow(cluster_map, cmap="tab20")
    plt.title("Cluster Map")
    plt.axis("off")

    # Image with bounding boxes
    plt.subplot(n_rows, n_cols, 4)
    img_with_boxes = image_rgb.copy()
    colors = plt.cm.rainbow(np.linspace(0, 1, n_clusters))
    for cluster_id, (x_min, y_min, x_max, y_max) in bboxes.items():
        color = (np.array(colors[cluster_id][:3]) * 255).astype(int)
        cv2.rectangle(img_with_boxes, (x_min, y_min), (x_max, y_max), color.tolist(), 3)
        cv2.putText(
            img_with_boxes,
            f"C{cluster_id}",
            (x_min, y_min - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color.tolist(),
            2,
        )
    plt.imshow(img_with_boxes)
    plt.title("Bounding Boxes")
    plt.axis("off")

    # Individual crops
    for i, (cluster_id, crop) in enumerate(crops.items()):
        if i + 5 <= n_rows * n_cols:
            plt.subplot(n_rows, n_cols, i + 5)
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            plt.imshow(crop_rgb)
            plt.title(f"Cluster {cluster_id}")
            plt.axis("off")

    plt.tight_layout()
    plt.savefig("./segmentation_results.png", dpi=150, bbox_inches="tight")
    print("Visualization saved to: segmentation_results.png")
    plt.close()


# Example usage
if __name__ == "__main__":
    # Example usage (uncomment and modify path as needed)

    image_path = "/home/servizio/Documents/Visual/exam_dataset/train/baseball/012.jpg"

    # Process image
    bboxes, crops, labels, cluster_map = process_image(
        image_path=image_path,
        n_superpixels=200,
        n_clusters=10,
        clustering_method="kmeans",
    )

    # Print results
    print("\nBounding Boxes:")
    for cluster_id, bbox in bboxes.items():
        print(f"Cluster {cluster_id}: {bbox}")

    print("\nCrop Shapes:")
    for cluster_id, crop in crops.items():
        print(f"Cluster {cluster_id}: {crop.shape}")

    # Visualize
    visualize_results(image_path, labels, cluster_map, bboxes, crops)

    # Save individual crops
    for cluster_id, crop in crops.items():
        cv2.imwrite(f"/home/claude/crop_cluster_{cluster_id}.png", crop)

    print("Superpixel segmentation module loaded successfully!")
    print("\nTo use:")
    print("1. bboxes, crops, labels, cluster_map = process_image('path/to/image.jpg')")
    print(
        "2. visualize_results('path/to/image.jpg', labels, cluster_map, bboxes, crops)"
    )






import os

import matplotlib.pyplot as plt
import numpy as np
from skimage import color, graph, io, segmentation


def process_and_display_image(
    image_path, n_segments=400, compactness=10, merge_threshold=25
):
    print(f"Elaborazione dell'immagine: {image_path}")

    try:
        img = io.imread(image_path)
    except FileNotFoundError:
        print(f"Errore: Immagine non trovata a {image_path}.")
        return
    except Exception as e:
        print(f"Errore durante il caricamento dell'immagine: {e}")
        return

    img_float = img_as_float(img)

    print(
        f"Generazione superpixel SLIC con n_segments={n_segments}, compactness={compactness}..."
    )
    labels_slic = segmentation.slic(
        img_float, n_segments=n_segments, compactness=compactness, channel_axis=-1
    )

    print("Costruzione del Region Adjacency Graph (RAG)...")
    graph_slic = graph.rag_mean_color(img, labels_slic)

    print(f"Esecuzione del merging con soglia={merge_threshold}...")
    labels_merged = graph.cut_threshold(labels_slic, graph_slic, thresh=merge_threshold)

    img_slic_boundaries = segmentation.mark_boundaries(
        img, labels_slic, color=(1, 0, 0)
    )

    # Colora ogni superpixel merged con un colore distinto da una colormap
    unique_labels = np.unique(labels_merged)
    cmap = plt.cm.get_cmap("tab20", len(unique_labels))
    color_mask = np.zeros((*labels_merged.shape, 4))  # RGBA
    for i, lbl in enumerate(unique_labels):
        color_mask[labels_merged == lbl] = cmap(i)

    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharex=True, sharey=True)
    ax = axes.ravel()

    ax[0].imshow(img)
    ax[0].set_title("Immagine Originale")
    ax[0].axis("off")

    ax[1].imshow(img_slic_boundaries)
    ax[1].set_title(f"Superpixel SLIC (n={len(np.unique(labels_slic))})")
    ax[1].axis("off")

    # Immagine originale in trasparenza + maschera colorata per ogni superpixel merged
    ax[2].imshow(img)
    ax[2].imshow(color_mask, alpha=0.6)
    ax[2].set_title(f"Superpixel Merged (n={len(unique_labels)})")
    ax[2].axis("off")

    plt.tight_layout()
    plt.show()


def img_as_float(img):
    if img.dtype == np.uint8:
        return img.astype(float) / 255.0
    elif img.dtype == np.uint16:
        return img.astype(float) / 65535.0
    return img.astype(float)


if __name__ == "__main__":
    dataset_folder = "./exam_dataset/train/curling/"

    if not os.path.exists(dataset_folder):
        print(f"Errore: La cartella del dataset '{dataset_folder}' non esiste.")
    else:
        image_files = [
            f
            for f in os.listdir(dataset_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp"))
        ]
        if not image_files:
            print(f"Nessuna immagine trovata nella cartella '{dataset_folder}'.")
        else:
            full_image_path = os.path.join(dataset_folder, image_files[0])
            process_and_display_image(
                full_image_path,
                n_segments=400,
                compactness=10,
                merge_threshold=100,
            )
