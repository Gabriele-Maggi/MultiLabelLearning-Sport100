# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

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
            (env, obj, type: names are deprecated to new mappings, but the structure is the same)
            transform: Image transformations to apply
        """
        mapping_file = "./Artifacts/mapping.json" # <--- !! The mapping for the other heads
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


# Contrastive dataset (return a pair of augmented views)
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
        

# Used for segmentation MLL
class SegmentationDataset(Dataset):
    """
    Handles a dataset structure where images and masks have parallel directory structures.
    Expected Structure:
        data/train/
            class_0/
                image01.png
                image02.png
        
        segmentation_maps/train/
            class_0/
                image01.png  
                image02.png
    """
    def __init__(self, base_dataset, transform=None, validation=False):
        """
        Args:
            base_dataset: ImageFolder dataset.
            transform: Transforms for the input image.
            validation: Whether this is validation set (affects seg_maps_root path).
        """
        self.base_dataset = base_dataset
        
        if validation:
            self.seg_maps_root = "./exam_dataset/val_seg_yolo/"
        else:
            self.seg_maps_root = "./exam_dataset/train_seg_yolo/"

        self.transform = transform
        
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        # 1. Get image and path
        img, class_idx = self.base_dataset[idx]
        img_path, _ = self.base_dataset.samples[idx]

        
        # 2. Construct path and load mask
        rel_path = os.path.relpath(img_path, self.base_dataset.root)
        
        rel_path_no_ext, _ = os.path.splitext(rel_path)

        dirname = os.path.dirname(rel_path_no_ext)
        basename = os.path.basename(rel_path_no_ext)
        padded_basename = basename.zfill(3)

        seg_rel_path = os.path.join(dirname, padded_basename + ".png")
        seg_path = os.path.join(self.seg_maps_root, seg_rel_path)
        
        
        # print("aaaaaaaaa", seg_path) # Debug :)

        if os.path.exists(seg_path):
            # print(Image.open(seg_path).size)
            mask_pil = Image.open(seg_path) 
        else:
            padded_basename = basename.zfill(2)
            seg_rel_path = os.path.join(dirname, padded_basename + ".png")
            seg_path = os.path.join(self.seg_maps_root, seg_rel_path)
            # print("aaaaaaaaa", seg_path)
            if os.path.exists(seg_path):
                # print(Image.open(seg_path).size)
                mask_pil = Image.open(seg_path) 
            else:
                print("NO IMAGE FOUND", seg_path)
                # Fallback to a zero mask if file is missing
                mask_pil = Image.new('L', img.size)
    
        if self.transform:
            # Resize mask to 224x224 to ensure standard size transform
            mask_pil = mask_pil.resize((224, 224), resample=Image.NEAREST)
            img = self.transform(img)

        # 4. Convert mask to LongTensor (don't divide by 255)
        seg_mask = torch.from_numpy(np.array(mask_pil, dtype=np.int64))
        
        return img, seg_mask, torch.tensor(class_idx, dtype=torch.long)
