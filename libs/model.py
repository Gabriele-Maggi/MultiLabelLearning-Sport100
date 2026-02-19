# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

# Base of ALL
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .contrastive_model import *

import random
from PIL import Image, ImageFilter
    
class Model(nn.Module):
    def __init__(self, num_classes=100, pretrained=False):
        """
        Args:
            num_classes (int): Number of output classes.
            pretrained (bool): Whether to load ImageNet weights.
        """
        super(Model, self).__init__()
        
        # Load backbone
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.network = mobilenet_v2(weights=weights)

        # Linearly replace the final classifier layer to match num_classes
        # So if weigths is True we can finetune the imagenet pretrained (1000 classes) on the last linear layer
        in_features = self.network.classifier[-1].in_features
        self.network.classifier[-1] = nn.Linear(in_features, num_classes)

    def get_backbone(self):
        # Return only the backbone
        return self.network.features, self.network.classifier[1].in_features

    def forward(self, x):
        """
        Standard full forward pass with mobilenetv2.
        """
        return self.network(x)

    def get_preprocessing(self):
        """
        Returns the specific transforms (resize, crop, normalize)
        required for mobilenetv2.
        """
        return MobileNet_V2_Weights.DEFAULT.transforms()

    def get_training_transforms(self):
        """
        Returns augmented transforms for training.
        Includes base preprocessing, color jitters, and pixel-level distortions.
        """
        train_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                ),
                # transforms.RandomSolarize(threshold=128, p=0.2), <- not working well
                transforms.RandomPosterize(bits=4, p=0.2),
                RandomBloom(p=0.3, radius=3, alpha=0.5),
                transforms.RandomAffine(
                    degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)
                ),
                transforms.ToTensor(),
                transforms.Normalize( # <-- we kept the standard imageNet Normalization
                    mean=[0.485, 0.456, 0.406], 
                    std=[0.229, 0.224, 0.225],  
                ),
                transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
            ]
        )
        return train_transform

    
    def get_validation_transforms(self):
        """
        Returns transforms for validation/testing (no augmentation).
        """
        return self.get_preprocessing()

    def freeze_backbone(self, freeze=True):
        """
        Freezes all layers except the final classifier for fine-tuning.
        """
        for param in self.network.features.parameters():
            param.requires_grad = not freeze


def load_model(model_base, checkpoint_path, device="cpu", pretrained_backbone=False):
    """
    Loads a saved ContrastiveModel from a checkpoint.
    Args:
        checkpoint_path (str): Path to the .pth or .pt file.
        device (str): 'cuda' or 'cpu'.
        pretrained_backbone (bool): Whether the architecture should initialize
                                    with ImageNet weights before loading checkpoint.
    Returns:
        model (ContrastiveModel): The model with loaded weights in eval mode.
    """
    model = model_base(pretrained=pretrained_backbone)
    state_dict = torch.load(checkpoint_path, map_location=torch.device(device))
    model.load_state_dict(state_dict)

    return model

class RandomBloom(object):
    """
    Applies a bloom/glow effect by blending the original image with 
    a blurred version of itself.
    Args:
        p (float): Probability of applying the transform.
        radius (int): Radius of the Gaussian blur (controls the 'spread' of the bloom).
        alpha (float): Intensity of the bloom (0.0 to 1.0). 
                       Higher values = more glow, less sharpness.
    """
    def __init__(self, p=0.3, radius=3, alpha=0.4):
        self.p = p
        self.radius = radius
        self.alpha = alpha

    def __call__(self, img):
        if random.random() < self.p:
            # Create a blurred version of the image (the "glow")
            glow = img.filter(ImageFilter.GaussianBlur(self.radius))
            
            # Blend the original image with the glow (alpha set how much)
            return Image.blend(img, glow, self.alpha)
        return img
    