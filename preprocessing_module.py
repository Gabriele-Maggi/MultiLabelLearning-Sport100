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
    def __init__(self, threshold_noise=0.002, threshold_solar=8.0, threshold_poster=15):
        super().__init__()
        self.tn = threshold_noise  # Laplacian StdDev threshold
        self.ts = threshold_solar  # Extreme/Middle ratio threshold
        self.tp = threshold_poster # Unique intensity level threshold (approx)
    
    @torch.no_grad()
    def get_metrics(self, x):
        SIZE = 96
        # Downsample for speed (e.g., to 64x64)
        x_small = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
        
        # 1. Noise Metric (Laplacian Std)
        lap_kernel = torch.tensor([[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]], device=x.device).float()
        lap_feat = F.conv2d(x_small.mean(dim=1, keepdim=True), lap_kernel, padding=1)
        noise_score = lap_feat.std()

        # 2. Solarization Metric (Histogram extremes)
        # Ratio of pixels at <0.1 or >0.9 vs the middle 0.4-0.6
        extremes = ((x_small < 0.1) | (x_small > 0.9)).float().mean()
        middle = ((x_small > 0.4) & (x_small < 0.6)).float().mean()

        # Avoid division by zero: if middle is 0, we can't score it (Score = 0)
        solar_score = extremes / (middle + 1e-6) if middle > 0.01 else 0.0

        # 3. Posterization Metric (Intensity Diversity)
        # Flatten and count unique bins (using a 32-bin histogram for speed)
        hist = torch.histc(x_small, bins=32, min=0, max=1)
        poster_score = (hist > 0).float().sum()

        # 4. Color Balance (Channel Means)
        c_means = x_small.mean(dim=(2, 3)) # Shape [Batch, Channels]
        
        return noise_score, solar_score, poster_score, c_means


        
    @torch.no_grad()
    def remove_bloom(self, x, strength=0.3):
        # Use a large kernel to capture the "glow"
        glow = F_t.gaussian_blur(x, kernel_size=(15, 15), sigma=(5.0, 5.0))
        # Subtract the glow from the original
        x = x + strength * (x - glow)
        return torch.clamp(x, 0, 1)

    def forward(self, x):
        # Ensure x is in [0, 1] range
        n_score, s_score, p_score, c_means = self.get_metrics(x)

        # Apply Corrections based on thresholds
        # Note: If a score is 0, it is 'Not Scored' and we skip correction
        
        # A. Denoise
        # if n_score > self.tn:
        #    x = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            
        # B. Solarization (Undo the flip)
        # if s_score > 9999999999:
        #    if x.mean() > 0.2 and x.mean() < 0.8: 
        #        x = torch.where(x > 0.5, 1.0 - x, x)


        # Use a large kernel to capture the "glow"
        x = self.remove_bloom(x, strength=0.3)

        # C. Posterization (Apply light blur to hide banding)
        if p_score > 0 and p_score < self.tp:
            x = F_t.gaussian_blur(x, kernel_size=(3, 3), sigma=(0.5, 0.5))

        # D. Color Balance (Simple Gray World scaling)
        avg_gray = c_means.mean(dim=1, keepdim=True) # Mean of all channels
        if avg_gray > 0:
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