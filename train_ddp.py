import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import datasets
from model import Model


def setup(rank, world_size):
    print(f"Rank {rank} setting up...")
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    print(f"Rank {rank} setup complete.")


def cleanup():
    dist.destroy_process_group()


def train_model(rank, world_size):
    setup(rank, world_size)

    # 1. Hyperparameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 10
    LEARNING_RATE = 0.001 * world_size  # Scale LR by number of GPUs
    DATA_DIR = "exam_dataset"

    # 2. Model Setup
    # Initialize model and move to specific GPU rank
    model = Model(num_classes=2, pretrained=True).to(rank)
    model = DDP(model, device_ids=[rank])

    transform = model.module.get_preprocessing()  # Access class method via .module

    # 3. Data Preparation with DistributedSampler
    train_dataset = datasets.ImageFolder(
        root=f"{DATA_DIR}/train", transform=transform)

    # Sampler ensures each GPU sees a unique subset of the data
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,  # Sampler handles shuffling
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True
    )

    criterion = nn.CrossEntropyLoss().to(rank)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(NUM_EPOCHS):
        train_sampler.set_epoch(epoch)  # Essential for shuffling in DDP
        model.train()

        for images, labels in train_loader:
            images, labels = images.to(rank), labels.to(rank)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        if rank == 0:
            print(f"Epoch {epoch+1} complete on Master Node.")

    # 5. Save only from rank 0
    if rank == 0:
        torch.save(model.module.state_dict(), "mobilenet_v3_ddp.pth")

    cleanup()


def main():
    world_size = torch.cuda.device_count()
    print(f"Spawning training on {world_size} GPUs")
    mp.spawn(train_model, args=(world_size,), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
