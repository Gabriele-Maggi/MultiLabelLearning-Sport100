import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from torchvision import datasets
from tqdm import tqdm


def train_multitask_model(rank, world_size):
    setup(rank, world_size)

    # 1. Hyperparameters
    BATCH_SIZE = 256
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-3
    DATA_DIR = "exam_dataset"
    MAPPING_FILE = "./Artifacts/mapping.json"

    # Task-specific settings
    NUM_ENV_CLASSES = 5
    NUM_OBJ_CLASSES = 5
    NUM_TYPE_CLASSES = 2

    PRETRAIN = False  # Load pretrained backbone

    # TensorBoard setup (only on rank 0)
    writer = None
    if rank == 0:
        log_dir = "./runs/multitask_model"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logs will be saved to: {log_dir}")

    # 2. Model Setup
    model = MultiTaskModel(
        pretrained=PRETRAIN,
        num_env_classes=NUM_ENV_CLASSES,
        num_obj_classes=NUM_OBJ_CLASSES,
        num_type_classes=NUM_TYPE_CLASSES,
        shared_hidden_dim=512,
        dropout=0.3,
    ).to(rank)

    if rank == 0:
        summary(model, (1, 3, 224, 224))

    transform = model.get_training_trasforms()
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    # 3. Data Preparation with DistributedSampler
    # Base dataset
    base_train_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/train")

    train_loader, train_sampler = create_ddp_loaders(
        MultiTaskDataset,
        base_train_dataset,
        transform,
        BATCH_SIZE,
    )

    # 4. Optimizer and Scheduler
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")

    # Track metrics for plotting
    train_losses = {"total": [], "env": [], "obj": [], "type": []}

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

        epoch_losses = {"total": 0.0, "env": 0.0, "obj": 0.0, "type": 0.0}
        num_batches = 0

        for images, env_labels, obj_labels, type_labels in pbar:
            # Move to device
            images = images.to(rank, non_blocking=True)
            env_labels = env_labels.to(rank, non_blocking=True)
            obj_labels = obj_labels.to(rank, non_blocking=True)
            type_labels = type_labels.to(rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            env_logits, obj_logits, type_logits = model(images)

            # Compute loss
            total_loss, loss_dict = model.module.compute_loss(
                env_logits, obj_logits, type_logits, env_labels, obj_labels, type_labels
            )

            # Backward pass
            total_loss.backward()
            optimizer.step()

            # Update metrics
            for key, value in loss_dict.items():
                epoch_losses[key] += value
            num_batches += 1

            if rank == 0:
                pbar.set_postfix(
                    {
                        "total": f"{loss_dict['total']:.4f}",
                        "env": f"{loss_dict['env']:.4f}",
                        "obj": f"{loss_dict['obj']:.4f}",
                        "type": f"{loss_dict['type']:.4f}",
                    }
                )

        # Calculate average losses
        avg_losses = {key: val / num_batches for key, val in epoch_losses.items()}

        # Update scheduler
        scheduler.step(avg_losses["total"])

        if rank == 0:
            for key, value in avg_losses.items():
                train_losses[key].append(value)

            # Log to TensorBoard
            writer.add_scalar("Loss/total", avg_losses["total"], epoch)
            writer.add_scalar("Loss/environment", avg_losses["env"], epoch)
            writer.add_scalar("Loss/object", avg_losses["obj"], epoch)
            writer.add_scalar("Loss/type", avg_losses["type"], epoch)
            writer.add_scalar("Learning_rate", optimizer.param_groups[0]["lr"], epoch)

            print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS} Summary:")
            print(f"  Total Loss: {avg_losses['total']:.4f}")
            print(f"  Env Loss: {avg_losses['env']:.4f}")
            print(f"  Obj Loss: {avg_losses['obj']:.4f}")
            print(f"  Type Loss: {avg_losses['type']:.4f}")
            print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}\n")

        # 6. Save model and plot results (only on rank 0)
    if rank == 0:
        print("Saving model...")
        os.makedirs("./Models", exist_ok=True)
        torch.save(model.module.state_dict(), "./Models/multitask_model.pth")
        print("Model saved successfully!")

        # Plot training curves
        plot_multitask_losses(train_losses, NUM_EPOCHS)

        # Close TensorBoard writer
        writer.close()
        print(f"TensorBoard logs saved. Run: tensorboard --logdir=./runs")

    cleanup()


def plot_multitask_losses(losses, num_epochs):
    """Plot training losses for all tasks"""
    epochs = range(1, num_epochs + 1)

    plt.figure(figsize=(12, 8))

    # Plot total loss
    plt.subplot(2, 2, 1)
    plt.plot(epochs, losses["total"], "b-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Total Loss")
    plt.grid(True, alpha=0.3)

    # Plot environment loss
    plt.subplot(2, 2, 2)
    plt.plot(epochs, losses["env"], "r-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Environment Loss")
    plt.grid(True, alpha=0.3)

    # Plot object loss
    plt.subplot(2, 2, 3)
    plt.plot(epochs, losses["obj"], "g-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Object Loss")
    plt.grid(True, alpha=0.3)

    # Plot type loss
    plt.subplot(2, 2, 4)
    plt.plot(epochs, losses["type"], "m-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Type Loss")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./Models/multitask_training_curves.png", dpi=300, bbox_inches="tight")
    plt.savefig("./Models/multitask_training_curves.png", dpi=300, bbox_inches="tight")
    print("Training curves saved to ./Models/multitask_training_curves.png")
    plt.close()


def main():
    world_size = torch.cuda.device_count()
    print(f"Spawning training on {world_size} GPUs")
    mp.spawn(train_multitask_model, args=(world_size,), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
