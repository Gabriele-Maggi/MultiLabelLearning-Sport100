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

def global_batch_shuffle(data, target):
    """
    Shuffles batches across all DDP ranks using all-to-all communication.
    """
    world_size = dist.get_world_size()
    batch_size = data.size(0)

    # All-to-all requires equal splits
    if batch_size % world_size != 0:
        return data, target

    # 1. Split into chunks for each rank
    data_chunks = list(data.chunk(world_size, dim=0))
    target_chunks = list(target.chunk(world_size, dim=0))

    # 2. Prepare receiving buffers
    data_out = [torch.empty_like(data_chunks[0]) for _ in range(world_size)]
    target_out = [torch.empty_like(target_chunks[0]) for _ in range(world_size)]

    # 3. Exchange data across the network (NCCL backend)
    dist.all_to_all(data_out, data_chunks)
    dist.all_to_all(target_out, target_chunks)

    # 4. Recombine and do a final local shuffle so Rank 0 doesn't always 
    # get the first chunk from every other rank in the same order.
    data_shuffled = torch.cat(data_out, dim=0)
    target_shuffled = torch.cat(target_out, dim=0)
    
    indices = torch.randperm(data_shuffled.size(0), device=data.device)
    return data_shuffled[indices], target_shuffled[indices]

def global_batch_shuffle_moco(img_q, img_k):
    """
    Efficiently swaps chunks of the batch across GPUs.
    Works for MoCo where img_q and img_k must remain paired.
    """
    world_size = dist.get_world_size()
    batch_size = img_q.size(0)

    # Handle edge case for last batch of epoch
    if batch_size % world_size != 0:
        return img_q, img_k

    # 1. Chunking
    q_chunks = list(img_q.chunk(world_size, dim=0))
    k_chunks = list(img_k.chunk(world_size, dim=0))

    # 2. Buffers
    q_out = [torch.empty_like(q_chunks[0]) for _ in range(world_size)]
    k_out = [torch.empty_like(k_chunks[0]) for _ in range(world_size)]

    # 3. All-to-All Exchange
    # This moves data across the high-speed NVLink/Backend
    dist.all_to_all(q_out, q_chunks)
    dist.all_to_all(k_out, k_chunks)

    # 4. Recombine
    img_q_shuffled = torch.cat(q_out, dim=0)
    img_k_shuffled = torch.cat(k_out, dim=0)

    # 5. Local Shuffle (Optional but recommended)
    # Ensures the GPUs don't always process chunks in the same order
    idx = torch.randperm(batch_size, device=img_q.device)
    return img_q_shuffled[idx], img_k_shuffled[idx]