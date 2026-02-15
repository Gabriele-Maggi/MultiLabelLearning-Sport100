import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import os

def setup(rank, world_size):
    """
    Initialize DDP process group.
    
    Args:
        rank: Current process rank
        world_size: Total number of processes
    """
    # Set device BEFORE initializing process group
    torch.cuda.set_device(rank)
    
    # Initialize process group
    dist.init_process_group(
        backend='nccl',  # Use 'gloo' for CPU
        init_method='env://',
        world_size=world_size,
        rank=rank
    )
    
    print(f"Rank {rank} setup complete on {torch.cuda.current_device()}.")
    
    # Set random seeds for reproducibility
    # Note: Each rank should have a different seed for data augmentation diversity
    # But same seed for model initialization
    torch.manual_seed(42 + rank)  # Different seed per rank for augmentations
    torch.cuda.manual_seed(42 + rank)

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

def adjust_learning_rate(optimizer, epoch, base_lr, epochs):
    """
    Cosine learning rate schedule.
    
    Args:
        optimizer: PyTorch optimizer
        epoch: Current epoch
        base_lr: Base learning rate
        epochs: Total number of epochs
    """
    import math
    lr = base_lr * 0.5 * (1. + math.cos(math.pi * epoch / epochs))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def accuracy(output, target, topk=(1,)):
    """
    Computes the accuracy over the k top predictions.
    
    Args:
        output: Model output (logits)
        target: Ground truth labels
        topk: Tuple of k values
        
    Returns:
        List of top-k accuracies
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class AverageMeter:
    """
    Computes and stores the average and current value.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_checkpoint(state, filename='checkpoint.pth'):
    """
    Save model checkpoint.
    
    Args:
        state: Dictionary containing model state, optimizer state, etc.
        filename: Path to save checkpoint
    """
    import os
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)

