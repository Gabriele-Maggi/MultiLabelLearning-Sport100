import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def setup(rank, world_size):
    print(f"Rank {rank} setting up...")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    print(f"Rank {rank} setup complete.")

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)


def cleanup():
    dist.destroy_process_group()


def create_ddp_loaders(
    dataset_wrapper_class,
    base_dataset,
    transform,
    batch_size,
    num_workers=8,
    pin_memory=True,
    validation=None
):
    if validation is not None:
        ds = dataset_wrapper_class(base_dataset, transform, validation=True)
    else:  
        ds = dataset_wrapper_class(base_dataset, transform)

    sampler = DistributedSampler(ds, shuffle=True)

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True,
    )

    return loader, sampler
