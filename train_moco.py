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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from torchvision import datasets
from tqdm import tqdm
from torch.utils.data import ConcatDataset

def train_model(rank, world_size):
    setup(rank, world_size)
    if rank==0:
        print("Setup done starting training...")
    
    RUN = "mixdata"
    # 1. Hyperparameters
    BATCH_SIZE = 190
    NUM_EPOCHS = 150
    
    LEARNING_RATE = 1e-3
    DATA_DIR = "exam_dataset"

    PROJECTION_DIM = 256
    QUEUE_SIZE = 65536  # MoCo queue size
    MOMENTUM = 0.999    # Momentum for key encoder update
    TEMPERATURE = 0.07  # Temperature for contrastive loss
    PRETRAIN = False

    # 2. Model Setup
    model = MoCoModel(
        out_dim=PROJECTION_DIM,
        pretrained=PRETRAIN,
        queue_size=QUEUE_SIZE,
        momentum=MOMENTUM,
        temperature=TEMPERATURE,
    ).to(rank)

    if rank == 0:
        summary(model, [(1, 3, 224, 224), (1, 3, 224, 224)])
        print(f"\nMoCo Configuration:")
        print(f"  Projection Dim: {PROJECTION_DIM}")
        print(f"  Queue Size: {QUEUE_SIZE}")
        print(f"  Momentum: {MOMENTUM}")
        print(f"  Temperature: {TEMPERATURE}")

    model = DDP(model, device_ids=[rank], find_unused_parameters=False)

    # 3. Data Preparation with DistributedSampler
    folders = [f"{DATA_DIR}/train", f"pretrain_dataset/human-rec-dataset/train"]
    datasets_list = [datasets.ImageFolder(root=folder) for folder in folders]
    combined_dataset = ConcatDataset(datasets_list)

    train_loader, train_sampler = create_ddp_loaders(
        ContrastiveDataset,
        combined_dataset,
        model.module.get_contrastive_transforms(),
        BATCH_SIZE,
    )

    # 4. Loss and Optimizer
    criterion = nn.CrossEntropyLoss().to(rank)

    # SGD as paper implementation
    # optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


    # Optional: Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )

    # Track metrics for plotting
    train_losses = []
    train_accuracies = []
    best_loss = float('inf')  # Track best loss for saving best model

    # 5. Training Loop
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
        epoch_correct = 0
        epoch_total = 0
        num_batches = 0

        for img_q, img_k in pbar:
            img_q, img_k = (
                img_q.to(rank, non_blocking=True),
                img_k.to(rank, non_blocking=True),
            )

            # IMAGE SHUFFLING TO INSERT GLOBAL SHARING BETWEEN GPUS
            img_q, img_k = global_batch_shuffle_moco(img_q, img_k)

            optimizer.zero_grad(set_to_none=True)

            # Forward pass - MoCo returns logits and labels
            logits, labels = model(img_q, img_k)

            # Compute loss
            loss = criterion(logits, labels)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Calculate accuracy (positive pairs should be predicted at index 0)
            with torch.no_grad():
                predictions = logits.argmax(dim=1)
                correct = (predictions == labels).sum().item()
                epoch_correct += correct
                epoch_total += labels.size(0)

            epoch_loss += loss.item()
            num_batches += 1

            if rank == 0:
                pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "avg_loss": f"{epoch_loss / num_batches:.4f}",
                        "acc": f"{100.0 * correct / labels.size(0):.2f}%",
                        "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
                    }
                )

        # Compute epoch metrics
        avg_train_loss = epoch_loss / num_batches
        avg_train_acc = 100.0 * epoch_correct / epoch_total

        if rank == 0:
            train_losses.append(avg_train_loss)
            train_accuracies.append(avg_train_acc)
            print(
                f"\nEpoch {epoch + 1}/{NUM_EPOCHS} Summary: "
                f"Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.2f}%"
            )

        # Step the scheduler
        scheduler.step()

        # Save best model
        if rank == 0 and avg_train_loss < best_loss:
            best_loss = avg_train_loss
            best_model_path = f"./Models/moco_{RUN}_best_model.pth"
            torch.save(model.module.state_dict(), best_model_path)
            print(f"Best model saved with loss: {best_loss:.4f}")
   

        # Save checkpoint periodically
        if rank == 0 and (epoch + 1) % 10 == 0:
            checkpoint_path = f"./Models/moco_{RUN}_checkpoint_epoch_{epoch+1}.pth"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": avg_train_loss,
                    "accuracy": avg_train_acc,
                },
                checkpoint_path,
            )
            print(f"Checkpoint saved to {checkpoint_path}")
   

    # 6. Save final model and plot results (only on rank 0)
    if rank == 0:
        print("\nSaving final model...")
        os.makedirs("./Models", exist_ok=True)
        torch.save(model.module.state_dict(), f"./Models/mobilenet_v2_moco_{RUN}_pretrain.pth")
        print("Model saved successfully!")

        # Plot training curves
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label="Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("MoCo Training Loss")
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label="Train Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("MoCo Training Accuracy")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(f"./Models/moco_training_{RUN}_curves.png")
        print("Training curves saved to ./Models/moco_training_curves.png")

    cleanup()


def main():
    world_size = torch.cuda.device_count()
    print(f"Spawning MoCo training on {world_size} GPUs")

    # Ensure queue size is divisible by total batch size
    total_batch_size = 64 * world_size  # BATCH_SIZE * world_size
    queue_size = 65536
    if dist.is_initialized():
        queue_size = ((queue_size // world_size) * world_size)

    if queue_size % total_batch_size != 0:
        print(f"\nWarning: Queue size ({queue_size}) should be divisible by "
              f"total batch size ({total_batch_size}) for optimal performance.")
        print("Consider adjusting QUEUE_SIZE or BATCH_SIZE.")

    mp.spawn(train_model, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()