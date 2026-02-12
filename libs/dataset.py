import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from torchvision import datasets, transforms
from torchvision.transforms import v2


class DownstreamDataset(Dataset):
    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]

        if self.transform:
            img = self.transform(img)

        return img, label


class MultiTaskDataset(Dataset):
    """
    Dataset class for Sports-100 with multitask labels
    Wraps a base dataset (e.g., ImageFolder) and adds multitask labels
    """

    def __init__(self, base_dataset, transform=None):
        """
        Args:
            base_dataset: A dataset with images and class indices (e.g., ImageFolder)
            mapping_file: Path to JSON file with sport -> [env, obj, type] mapping
            transform: Image transformations to apply
        """
        mapping_file = "./Artifacts/mapping.json"
        self.base_dataset = base_dataset
        self.transform = transform

        # Load mapping from JSON
        with open(mapping_file, "r") as f:
            self.mapping = json.load(f)

        # Create a mapping from class index to multitask labels
        self.idx_to_labels = {}
        if hasattr(base_dataset, "classes"):
            for idx, class_name in enumerate(base_dataset.classes):
                if class_name in self.mapping:
                    self.idx_to_labels[idx] = self.mapping[class_name]

        print(f"Loaded {len(self.base_dataset)} samples with multitask labels")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, class_idx = self.base_dataset[idx]
        # print(img)
        # Apply transform if provided
        if self.transform:
            img = self.transform(img)

        # Get multitask labels for this class
        labels = self.idx_to_labels.get(class_idx, [0, 0, 0])

        return (
            img,
            torch.tensor(labels[0], dtype=torch.long),  # env_label
            torch.tensor(labels[1], dtype=torch.long),  # obj_label
            torch.tensor(labels[2], dtype=torch.long),  # type_label
            torch.tensor(class_idx),
        )


# Cont dataset
class ContrastiveDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[idx]
        # Positive pair creation:
        return self.transform(img), self.transform(img)
        # Struttura: "nome_cartella": [Env, Obj, Type]
