# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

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
                 threshold_poster=15, bloom_strength=0.3): # thresholds deprecated
        super().__init__()
        
        self.bloom_strength = bloom_strength
        self._lap_kernel = None

    def remove_bloom(self, x, strength=0.3):
        """
        Remove bloom/glow using unsharp mask 
        """
        glow = F_t.gaussian_blur(x, kernel_size=(15, 15), sigma=(5.0, 5.0))
        x = x + strength * (x - glow)  # sharpening 
        return torch.clamp(x, 0, 1)

    def luminance_based_gamma_correction(
        self,
        image: torch.Tensor,
        gaussian_kernel_size: int = 15,
        gaussian_sigma: float = 5.0,
        device: str = None
    ) -> torch.Tensor:

        """Adaptive gamma correction based on local luminance"""
        # As implemented in class with gaussian for fast computation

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
        Gray-world white balance 
        """
        c_means = x.mean(dim=(2,3))  # [B, 3]
        gray = c_means.mean(dim=1, keepdim=True)  # [B, 1]
        scale = (gray / (c_means + 1e-6)).clamp(1-clamp, 1+clamp)
        return x * scale.view(-1, 3, 1, 1)

    def normalize_stand(self, x):
        """Normalize [0,1] tensor to ImageNet stats for pretrained models"""
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
        return (x - mean) / std
    
    def denormalize_imagenet(self, x): # <- for debug
        """
        Convert ImageNet-normalized tensor back to [0,1] for visualization.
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

        # 1. Remove bloom/glow (always applied - safe with clamping)
        x = self.remove_bloom(x, strength=self.bloom_strength)
        
        # 2. Adaptive gamma correction (always applied - handles dark/bright)
        x = self.luminance_based_gamma_correction(x)
        
        # 3. Stable white balance
        x = self.white_balance_grayworld(x)
        
        # 4. Normalize for pretrained backbone
        x = self.normalize_stand(x)
        
        return x

# =============================================================================
# DEBUGSSSS
# =============================================================================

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
        img = read_image(p).to(device)  
        img = load_transform(img).unsqueeze(0)  

        with torch.no_grad():
            # Debug metrics
            # Full preprocessing -> ImageNet normalized
            img_clean = preprocessor(img)
            # print("deb", img_clean)  
            img_clean_viz = preprocessor.denormalize_imagenet(img_clean)
   
        originals.append(img.squeeze(0).cpu())
        processed_list.append(img_clean_viz.squeeze(0).cpu())  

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


if __name__ == "__main__":
    DATASET_TRAIN = "exam_dataset/test_degradato" 
    
    # Run visualization
    visualize_preprocessing(DATASET_TRAIN, num_samples=4)
    
    print("\n Sanity check:")
    preproc = AdaptivePreprocessor().eval()
    dummy = torch.rand(1, 3, 224, 224)  # [0,1]
    
    with torch.no_grad():
        out = preproc(dummy)
        print(f"   Model input range: [{out.min():.3f}, {out.max():.3f}]  (expect ~[-2.5, 2.5])")
        
        viz = preproc.denormalize_imagenet(out)
        print(f"   Viz range: [{viz.min():.3f}, {viz.max():.3f}]  (must be [0, 1])")