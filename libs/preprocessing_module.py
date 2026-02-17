from libs.contrastive_model import *
from libs.moco_model import *
from libs.model import *

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import random
import numpy as np
import torchvision.transforms as T
from torchvision.io import read_image
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from glob import glob
import torchvision.transforms.functional as F_t
import cv2


class AdaptivePreprocessor(nn.Module):
    """
    Adaptive preprocessing pipeline for in-the-wild sports photos.
    Output: ImageNet-normalized tensor ready for MobileNet/EfficientNet backbones.
    """
    
    def __init__(self, threshold_noise=0.002, threshold_solar=8.0, 
                 threshold_poster=15, bloom_strength=0.3):
        super().__init__()
        # Thresholds for adaptive logic (optional gating)
        self.tn = threshold_noise
        self.ts = threshold_solar
        self.tp = threshold_poster
        self.bloom_strength = bloom_strength
        self._lap_kernel = None
    
    def _get_lap_kernel(self, device):
        """Lazy initialization of Laplacian kernel on correct device"""
        if self._lap_kernel is None or self._lap_kernel.device != device:
            self._lap_kernel = torch.tensor(
                [[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]], 
                dtype=torch.float32, 
                device=device
            )
        return self._lap_kernel
    
    def get_metrics(self, x):
        """Compute image quality metrics on downscaled version"""
        SIZE = 96
        x_small = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
        
        # 1. Noise Metric (Laplacian Std)
        lap_kernel = self._get_lap_kernel(x.device)
        lap_feat = F.conv2d(x_small.mean(dim=1, keepdim=True), lap_kernel, padding=1)
        noise_score = lap_feat.std()

        # 2. Solarization Metric (extremes vs middle histogram)
        extremes = ((x_small < 0.1) | (x_small > 0.9)).float().mean()
        middle = ((x_small > 0.4) & (x_small < 0.6)).float().mean()
        solar_score = extremes / (middle + 1e-6) if middle > 0.01 else torch.tensor(0.0, device=x.device)

        # 3. Posterization Metric (unique histogram bins)
        hist = torch.histc(x_small.flatten(), bins=32, min=0, max=1)
        poster_score = (hist > 0).float().sum()

        # 4. Channel means for white balance
        c_means = x_small.mean(dim=(2, 3))
        
        return noise_score, solar_score, poster_score, c_means

    def remove_bloom(self, x, strength=0.3):
        """
        Remove bloom/glow using unsharp mask principle.
        ✅ FIXED: sharpen to remove soft glow, not add it.
        """
        glow = F_t.gaussian_blur(x, kernel_size=(15, 15), sigma=(5.0, 5.0))
        # Unsharp mask: enhance high frequencies = remove low-freq glow
        x = x + strength * (x - glow)  # ← KEY FIX: (x - glow), not (glow - x)
        return torch.clamp(x, 0, 1)

    def luminance_based_gamma_correction(
        self,
        image: torch.Tensor,
        gaussian_kernel_size: int = 15,
        gaussian_sigma: float = 5.0,
        device: str = None
    ) -> torch.Tensor:
        """Adaptive gamma correction based on local luminance"""
        if device is None:
            device = image.device
        
        original_shape = image.shape
        is_batched = len(original_shape) == 4
        if not is_batched:
            image = image.unsqueeze(0)
        
        B, C, H, W = image.shape
        assert C == 3, "Input image must have 3 channels (RGB)"
        
        # RGB to luminance: Y = 0.299*R + 0.587*G + 0.114*B
        rgb_to_y = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
        luminance = (image * rgb_to_y).sum(dim=1, keepdim=True)
        
        # Invert luminance: bright areas get less correction
        inverted_luminance = 1.0 - luminance
        
        # Ensure odd kernel size
        if gaussian_kernel_size % 2 == 0:
            gaussian_kernel_size += 1
        
        # Smooth the mask
        filtered_mask = F_t.gaussian_blur(
            inverted_luminance, 
            kernel_size=[gaussian_kernel_size, gaussian_kernel_size],
            sigma=[gaussian_sigma, gaussian_sigma]
        )
        filtered_mask = torch.clamp(filtered_mask, 0.0, 1.0)
        
        # Gamma map: bright areas → gamma<1 (brighten), dark → gamma>1 (darken less)
        gamma = torch.pow(torch.tensor(2.0, device=device), 0.5 - filtered_mask / 0.5)
        
        # Apply pixel-wise gamma
        image_clamped = torch.clamp(image, min=1e-7, max=1.0)
        gamma_map_expanded = gamma.expand(-1, 3, -1, -1)
        corrected_image = torch.pow(image_clamped, gamma_map_expanded)
        corrected_image = torch.clamp(corrected_image, 0.0, 1.0)
        
        # Restore original shape
        if not is_batched:
            corrected_image = corrected_image.squeeze(0)
        
        return corrected_image
    
    def white_balance_grayworld(self, x, clamp=0.1):
        """
        Gray-world white balance with clamping for stability.
        x: [B, 3, H, W] in [0,1]
        """
        c_means = x.mean(dim=(2,3))  # [B, 3]
        gray = c_means.mean(dim=1, keepdim=True)  # [B, 1]
        # Clamp scale to avoid amplifying noise in dark channels
        scale = (gray / (c_means + 1e-6)).clamp(1-clamp, 1+clamp)
        return x * scale.view(-1, 3, 1, 1)

    def normalize_stand(self, x):
        """Normalize [0,1] tensor to ImageNet stats for pretrained models"""
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
        return (x - mean) / std
    
    def denormalize_imagenet(self, x):
        """
        Convert ImageNet-normalized tensor back to [0,1] for visualization.
        ✅ ESSENTIAL for matplotlib.imshow()
        """
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
        return torch.clamp(x * std + mean, 0, 1)

    def forward(self, x):
        """
        Full preprocessing pipeline.
        Input: [B,3,H,W] or [3,H,W] in [0,1]
        Output: [B,3,H,W] ImageNet-normalized, ready for model
        """
        # Ensure 4D batch
        if x.dim() == 3:
            x = x.unsqueeze(0)
        
        x = torch.clamp(x, 0, 1)
        
        # Get metrics (for optional adaptive gating)
        n_score, s_score, p_score, c_means = self.get_metrics(x)

        # 1. Remove bloom/glow (always applied - safe with clamping)
        x = self.remove_bloom(x, strength=self.bloom_strength)
        
        # 2. Adaptive gamma correction (always applied - handles dark/bright)
        x = self.luminance_based_gamma_correction(x)
        
        # 3. Stable white balance
        x = self.white_balance_grayworld(x)
        
        # 4. Normalize for pretrained backbone
        x = self.normalize_stand(x)
        
        return x


def visualize_preprocessing(dataset_path, num_samples=5):
    """Visualize preprocessing: original vs cleaned (denormalized for display)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = AdaptivePreprocessor().to(device).eval()

    # Collect image paths
    image_paths = glob(os.path.join(dataset_path, "**/*.jpg"), recursive=True) + \
                  glob(os.path.join(dataset_path, "**/*.png"), recursive=True)
    
    if not image_paths:
        print(f"Nessuna immagine trovata in {dataset_path}")
        return

    samples = random.sample(image_paths, min(num_samples, len(image_paths)))

    # Load transforms: resize + convert to [0,1] float
    load_transform = T.Compose([
        T.Resize((224, 224)),
        T.ConvertImageDtype(torch.float),
    ])

    originals = []
    processed_list = []

    print("Processing samples...")
    for p in samples:
        # Load and preprocess
        img = read_image(p).to(device)  # [C,H,W], uint8 [0,255]
        img = load_transform(img).unsqueeze(0)  # [1,3,224,224], [0,1]

        with torch.no_grad():
            # Debug metrics
            n, s, p_score, c = preprocessor.get_metrics(img)
            
            # Full preprocessing -> ImageNet normalized
            img_clean = preprocessor(img)
            
            # ✅ DENORMALIZE for visualization
            img_clean_viz = preprocessor.denormalize_imagenet(img_clean)
            
            print(f"File: {os.path.basename(p)} | Noise: {n:.4f} | Solar: {s:.2f} | Poster: {p_score}")

        originals.append(img.squeeze(0).cpu())
        processed_list.append(img_clean_viz.squeeze(0).cpu())  # ← Use denormalized

    # Plot
    fig, axes = plt.subplots(2, len(samples), figsize=(len(samples) * 3, 6))
    if len(samples) == 1:
        axes = axes.reshape(2, 1)  # ensure 2D indexing
    
    for i in range(len(samples)):
        # Original
        axes[0, i].imshow(originals[i].permute(1, 2, 0))
        axes[0, i].set_title("Originale")
        axes[0, i].axis("off")

        # Processed (denormalized)
        axes[1, i].imshow(processed_list[i].permute(1, 2, 0))
        axes[1, i].set_title("Adaptive Clean")
        axes[1, i].axis("off")

    plt.tight_layout()
    os.makedirs("Visualization", exist_ok=True)
    plt.savefig(f"Visualization/comparison_preprocessing.png", dpi=300, bbox_inches="tight")
    print("Saved: Visualization/comparison_preprocessing.png")
    # plt.show()


# =============================================================================
# OPTIONAL: Adaptive gating version (use metrics to skip unnecessary steps)
# =============================================================================
class AdaptivePreprocessorGated(AdaptivePreprocessor):
    """Same as AdaptivePreprocessor but skips steps on already-clean images"""
    
    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        
        x = torch.clamp(x, 0, 1)
        n_score, s_score, p_score, c_means = self.get_metrics(x)

        # Only sharpen if likely bloom (low Laplacian std = soft image)
        if n_score < self.tn:
            x = self.remove_bloom(x, strength=self.bloom_strength)
        
        # Only gamma if solarized or very dark
        if s_score > self.ts or c_means.mean() < 0.3:
            x = self.luminance_based_gamma_correction(x)
        
        # Always apply stable white balance
        x = self.white_balance_grayworld(x)
        
        # Always normalize for model
        x = self.normalize_stand(x)
        
        return x


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    # Replace with your actual dataset path
    DATASET_TRAIN = "exam_dataset/test_degradato" 
    
    # Run visualization
    visualize_preprocessing(DATASET_TRAIN, num_samples=4)
    
    # Quick sanity check
    print("\n🔍 Sanity check:")
    preproc = AdaptivePreprocessor().eval()
    dummy = torch.rand(1, 3, 224, 224)  # [0,1]
    
    with torch.no_grad():
        out = preproc(dummy)
        print(f"   Model input range: [{out.min():.3f}, {out.max():.3f}]  (expect ~[-2.5, 2.5])")
        
        viz = preproc.denormalize_imagenet(out)
        print(f"   Viz range: [{viz.min():.3f}, {viz.max():.3f}]  (must be [0, 1]) ✅")