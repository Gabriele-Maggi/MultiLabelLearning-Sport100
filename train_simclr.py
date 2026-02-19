# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

import os

import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from libs import *
from pytorch_metric_learning import losses
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from torchvision import datasets
from tqdm import tqdm
from torch.utils.data import ConcatDataset

def train_model(rank, world_size):
    setup(rank, world_size)

    # 1. Hyperparameters
    BATCH_SIZE = 64
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-3
    DATA_DIR = "exam_dataset"
    NUM_CLASSES = 256
    PRETRAIN = False

    # 2. Model Setup
    model = ContrastiveModel(out_dim=NUM_CLASSES, pretrained=PRETRAIN).to(rank)

    if rank == 0:
        summary(model, (1, 3, 224, 224))

    model = DDP(model, device_ids=[rank])
    # transform = model.module.get_preprocessing()

    # 3. Data Preparation
    folders = [f"{DATA_DIR}/train", f"pretrain_dataset/human-rec-dataset/train"]
    datasets_list = [datasets.ImageFolder(root=folder) for folder in folders]
    combined_dataset = ConcatDataset(datasets_list)

    train_loader, train_sampler = create_ddp_loaders(
        ContrastiveDataset,
        combined_dataset,
        model.module.get_contrastive_transforms(),
        BATCH_SIZE,
    )

    criterion = losses.NTXentLoss(temperature=0.5).to(rank)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Track metrics for plotting
    train_losses = []

    # 4. Training Loop
    for epoch in range(NUM_EPOCHS):
        train_sampler.set_epoch(epoch)
        model.train()

        # Initialize progress bar only on rank 0
        if rank == 0:
            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}",
                total=len(train_loader),
            )
        else:
            pbar = train_loader

        epoch_loss = 0.0
        num_batches = 0

        for img1, img2 in pbar:
            img1, img2 = (
                img1.to(rank, non_blocking=True),
                img2.to(rank, non_blocking=True),
            )

            img1, img2 = global_batch_shuffle_moco(img1, img2)

            batch_size = img1.size(0)
            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            images = torch.cat([img1, img2], dim=0)
            z = model(images)
            # Contrastive loss
            indices = torch.arange(batch_size, device=rank)
            labels = torch.cat([indices, indices], dim=0)
            loss = criterion(z, labels)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            if rank == 0:
                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "avg_loss": f"{epoch_loss / num_batches:.4f}",
                    }
                )

        avg_train_loss = epoch_loss / num_batches

        if rank == 0:
            train_losses.append(avg_train_loss)

    # 6 Save model and plot results 
    if rank == 0:
        print("Saving model...")
        torch.save(model.module.state_dict(), "./Models/mobilenet_v2_simclr_pretrain.pth")
        print("Model saved successfully!")

    cleanup()


def main():
    world_size = torch.cuda.device_count()
    print(f"Spawning training on {world_size} GPUs")
    mp.spawn(train_model, args=(world_size,), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
