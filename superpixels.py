"""
Superpixel-based Image Segmentation with Clustering
Author: Claude
"""

from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries, slic
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler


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

        labels = slic(image_lab, n_segments=20, compactness=10.0, sigma=1)

        return labels

    def extract_superpixel_features(
        self, image: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        """
        Extract handcrafted features for each superpixel.

        Features include:
        - Mean color in RGB
        - Color standard deviation
        - Texture features (using Local Binary Pattern concept)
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

        # Convert to RGB for feature extraction
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        for sp_id in range(n_superpixels):
            mask = labels == sp_id

            # Skip if superpixel is empty
            if not np.any(mask):
                continue

            # Color features
            sp_pixels = image_rgb[mask]
            color_mean = np.mean(sp_pixels, axis=0)
            color_std = np.std(sp_pixels, axis=0)

            # Texture features (simplified LBP-like)
            sp_gray_pixels = image_gray[mask]
            texture_mean = np.mean(sp_gray_pixels)
            texture_std = np.std(sp_gray_pixels)

            # Position features (normalized centroid)
            coords = np.argwhere(mask)
            centroid_y = np.mean(coords[:, 0]) / image.shape[0]
            centroid_x = np.mean(coords[:, 1]) / image.shape[1]

            # Size feature (normalized)
            size = np.sum(mask) / (image.shape[0] * image.shape[1])

            # Combine all features
            feature_vector = np.concatenate(
                [
                    color_mean,  # 3 features (R, G, B mean)
                    color_std,  # 3 features (R, G, B std)
                    [texture_mean],  # 1 feature
                    [texture_std],  # 1 feature
                    [centroid_y],  # 1 feature
                    [centroid_x],  # 1 feature
                    [size],  # 1 feature
                ]
            )

            features_list.append(feature_vector)

        return np.array(features_list)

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
        else:
            raise ValueError(f"Unknown clustering method: {method}")

        cluster_labels = clusterer.fit_predict(features_normalized)
        return cluster_labels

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

    labels = slic(image, n_segments=20, compactness=10.0, sigma=1)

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

    image_path = "/home/servizio/Documents/Visual/exam_dataset/train/baseball/005.jpg"

    # Process image
    bboxes, crops, labels, cluster_map = process_image(
        image_path=image_path,
        n_superpixels=200,
        n_clusters=5,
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
