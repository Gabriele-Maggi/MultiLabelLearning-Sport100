"""
Multitask Learning Model for Sports-100 Dataset
Predicts three attributes simultaneously: Environment, Object, Type
"""

import json
import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def get_transforms(input_size: int = 224, augment: bool = True):
    """
    Get image transforms for training and validation
    """
    if augment:
        # Training transforms with augmentation
        transform = transforms.Compose(
            [
                transforms.Resize((input_size + 32, input_size + 32)),
                transforms.RandomCrop(input_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        # Validation transforms (no augmentation)
        transform = transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    return transform


def compute_metrics(
    env_preds: torch.Tensor,
    obj_preds: torch.Tensor,
    type_preds: torch.Tensor,
    env_labels: torch.Tensor,
    obj_labels: torch.Tensor,
    type_labels: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute accuracy metrics for all tasks
    """
    env_acc = (env_preds == env_labels).float().mean().item()
    obj_acc = (obj_preds == obj_labels).float().mean().item()
    type_acc = (type_preds == type_labels).float().mean().item()

    # Overall accuracy (all three must be correct)
    all_correct = (
        (
            (env_preds == env_labels)
            & (obj_preds == obj_labels)
            & (type_preds == type_labels)
        )
        .float()
        .mean()
        .item()
    )

    return {
        "env_accuracy": env_acc,
        "obj_accuracy": obj_acc,
        "type_accuracy": type_acc,
        "all_correct_accuracy": all_correct,
    }


if __name__ == "__main__":
    # Example usage
    print("Multitask Sports-100 Model")
    print("=" * 50)

    # Create model
    model = SportsMultitaskModel(
        backbone="resnet50", pretrained=True, use_uncertainty_weighting=True
    )

    print(f"\nModel Architecture:")
    print(f"- Backbone: ResNet50")
    print(f"- Environment classes: 5")
    print(f"- Object classes: 5")
    print(f"- Type classes: 2")
    print(f"- Uncertainty weighting: Enabled")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(
        f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )
    print(
        f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )
    dummy_input = torch.randn(4, 3, 224, 224)
    env_out, obj_out, type_out = model(dummy_input)

    print(f"\nOutput shapes:")
    print(f"- Environment: {env_out.shape}")
    print(f"- Object: {obj_out.shape}")
    print(f"- Type: {type_out.shape}")
