from libs.contrastive_model import *
from libs.moco_model import *
from libs.model import *

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import random
import torch
import torchvision.transforms as T
from torchvision.io import read_image
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from glob import glob
import torchvision.transforms.functional as F_t

class AdaptivePreprocessor(nn.Module):
    def __init__(self, threshold_noise=0.002, threshold_solar=8.0, threshold_poster=15, bloom_strength=0.3):
        super().__init__()
        # Thresholds
        self.tn = threshold_noise
        self.ts = threshold_solar
        self.tp = threshold_poster
        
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
        SIZE = 96
        x_small = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
        
        # 1. Noise Metric (Laplacian Std) - get kernel on correct device
        lap_kernel = self._get_lap_kernel(x.device)
        lap_feat = F.conv2d(x_small.mean(dim=1, keepdim=True), lap_kernel, padding=1)
        noise_score = lap_feat.std()

        extremes = ((x_small < 0.1) | (x_small > 0.9)).float().mean()
        middle = ((x_small > 0.4) & (x_small < 0.6)).float().mean()
        solar_score = extremes / (middle + 1e-6) if middle > 0.01 else torch.tensor(0.0, device=x.device)

        hist = torch.histc(x_small.flatten(), bins=32, min=0, max=1)
        poster_score = (hist > 0).float().sum()

        c_means = x_small.mean(dim=(2, 3))
        
        return noise_score, solar_score, poster_score, c_means, calculate_blooming_score(x)

    def calculate_blooming_score(img, threshold_val=0.7, halo_width=10):
        # 2. Identify the Light Source (The bright pixels)
        # Pixels above the threshold are considered the 'source'
        _, source_mask = cv2.threshold(img, threshold_val, 1, cv2.THRESH_BINARY)
        source_pixels = img[source_mask > 0]
        # If no bright pixels are found, the score is 0 (not scored/no bloom)
        if source_pixels.size == 0:
            return 0.0
        avg_source_luminance = np.mean(source_pixels)
        # 3. Identify the Halo Zone
        # Dilate the source mask to create a surrounding area
        kernel = np.ones((halo_width, halo_width), np.uint8)
        dilated_mask = cv2.dilate(source_mask, kernel, iterations=2)
        # Subtract the source from the dilated area to get ONLY the halo
        halo_mask = cv2.subtract(dilated_mask, source_mask)
        halo_pixels = img[halo_mask > 0]
        # 4. Calculate the Score
        if halo_pixels.size == 0:
            return 0.0
        avg_halo_luminance = np.mean(halo_pixels)
        # Simple Ratio: (Halo Brightness / Source Brightness) 
        blooming_score = (avg_halo_luminance / avg_source_luminance) 
        return blooming_score

    # Rest of the methods remain the same
    def remove_bloom(self, x, strength=0.3):
        glow = F_t.gaussian_blur(x, kernel_size=(15, 15), sigma=(5.0, 5.0))
        x = x + strength * (x - glow)
        return torch.clamp(x, 0, 1)

    def forward(self, x):
        x = torch.clamp(x, 0, 1)
        n_score, s_score, p_score, c_means, blooming = self.get_metrics(x)

        if blooming > 0.4
            x = self.remove_bloom(x, strength=self.bloom_strength)

        if p_score > 0 and p_score < self.tp:
            x = F_t.gaussian_blur(x, kernel_size=(3, 3), sigma=(0.5, 0.5))

        avg_gray = c_means.mean(dim=1, keepdim=True)
        if (avg_gray > 0).any():
            scale = avg_gray / (c_means + 1e-6)
            x = x * scale.view(-1, 3, 1, 1)

        return torch.clamp(x, 0, 1)

def visualize_preprocessing(dataset_path, num_samples=5):
    # 1. Setup Device e Modello
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = AdaptivePreprocessor().to(device).eval()

    # 2. Recupero percorsi immagini (subfolders)
    image_paths = glob(os.path.join(dataset_path, "**/*.jpg"), recursive=True) + \
                  glob(os.path.join(dataset_path, "**/*.png"), recursive=True)
    
    if not image_paths:
        print(f"Nessuna immagine trovata in {dataset_path}")
        return

    samples = random.sample(image_paths, min(num_samples, len(image_paths)))

    # 3. Trasformazioni base per il caricamento
    # Carichiamo a 224x224 per MobileNetV2
    load_transform = T.Compose([
        T.Resize((224, 224)),
        T.ConvertImageDtype(torch.float), # Converte in [0, 1]
    ])

    originals = []
    processed_list = []

    print("Processing samples...")
    for p in samples:
        # Carica immagine [C, H, W]
        img = read_image(p).to(device)
        img = load_transform(img).unsqueeze(0) # Batch dimension [1, 3, 224, 224]

        # Applica AdaptivePreprocessor
        with torch.no_grad():
            # Calcoliamo i metadati per debug (opzionale)
            n, s, p_score, c = preprocessor.get_metrics(img)
            img_clean = preprocessor(img)
            
            print(f"File: {os.path.basename(p)} | Noise: {n:.4f} | Solar: {s:.2f} | Poster: {p_score}")

        originals.append(img.squeeze(0).cpu())
        processed_list.append(img_clean.squeeze(0).cpu())

    # 4. Visualizzazione con Matplotlib
    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 3, 6))
    
    for i in range(num_samples):
        # Originali (Riga 1)
        axes[0, i].imshow(originals[i].permute(1, 2, 0))
        axes[0, i].set_title("Originale")
        axes[0, i].axis("off")

        # Processate (Riga 2)
        axes[1, i].imshow(processed_list[i].permute(1, 2, 0))
        axes[1, i].set_title("Adaptive Clean")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(f"Visualization/comparison_preprocessing.png", dpi=300, bbox_inches="tight")
    # plt.show()

# Esecuzione dello script
if __name__ == "__main__":
    # Sostituisci con il tuo percorso reale
    DATASET_TRAIN = "exam_dataset/test_degradato" 
    visualize_preprocessing(DATASET_TRAIN, num_samples=4)