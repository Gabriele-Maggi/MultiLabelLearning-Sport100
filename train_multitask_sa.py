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


def validate_seg_class(model, loss_fn, valid_loader, rank, device, seg_class, debug=False):
    """
    Validation function for segmentation + classification model with accurate metrics.
    
    Args:
        model: Multi-task model
        loss_fn: Loss function
        valid_loader: Validation data loader
        rank: GPU rank
        device: Device to use
        seg_class: Number of segmentation classes
        debug: If True, print detailed debugging info
    
    Returns:
        avg_losses: Dict of average losses
        metrics_dict: Dict of validation metrics
    """
    model.eval()
    loss_fn.eval()

    # Initialize loss accumulators
    sum_loss_total = 0.0
    sum_loss_seg = 0.0
    sum_loss_clf = 0.0
    sum_samples = 0

    # Classification metrics
    sum_correct_clf = 0
    
    # Segmentation pixel accuracy
    sum_seg_correct_pixels = 0
    sum_seg_total_pixels = 0
    
    # Per-class IoU tracking (proper way)
    sum_intersection_per_class = torch.zeros(seg_class, dtype=torch.float64).to(device)
    sum_union_per_class = torch.zeros(seg_class, dtype=torch.float64).to(device)
    
    # For debugging - track prediction distribution
    if debug and rank == 0:
        all_pred_classes = []
        all_true_classes = []

    with torch.no_grad():
        for batch_idx, (images, seg_labels, clf_labels) in enumerate(valid_loader):
            # Move to device
            images = images.to(device, non_blocking=True)
            seg_labels = seg_labels.to(device, non_blocking=True)
            clf_labels = clf_labels.to(device, non_blocking=True)

            # Forward pass
            seg_logits, clf_logits = model(images)

            # Compute losses
            total_loss, loss_dict = loss_fn(
                seg_logits,
                clf_logits,
                seg_labels,
                clf_labels,
            )

            # Get predictions
            seg_preds = torch.argmax(seg_logits, dim=1)  # (B, H, W)
            clf_preds = torch.max(clf_logits, 1)[1]  # (B,)

            # Accumulate losses
            batch_size = clf_labels.size(0)
            sum_loss_total += loss_dict["total"] * batch_size
            sum_loss_seg += loss_dict["segmentation"] * batch_size
            sum_loss_clf += loss_dict["classification"] * batch_size
            sum_samples += batch_size

            # Classification accuracy
            sum_correct_clf += (clf_preds == clf_labels).sum().item()

            # Segmentation pixel accuracy
            correct_pixels = (seg_preds == seg_labels).sum().item()
            total_pixels = seg_labels.numel()
            sum_seg_correct_pixels += correct_pixels
            sum_seg_total_pixels += total_pixels

            # Calculate IoU per class (CORRECTED VERSION)
            for cls in range(seg_class):
                # Masks for current class
                pred_mask = (seg_preds == cls)
                true_mask = (seg_labels == cls)
                
                # Intersection and union
                intersection = (pred_mask & true_mask).sum().float()
                union = (pred_mask | true_mask).sum().float()
                
                # Accumulate per-class metrics
                sum_intersection_per_class[cls] += intersection
                sum_union_per_class[cls] += union
            
            # Debug: collect predictions from first batch
            if debug and rank == 0 and batch_idx == 0:
                all_pred_classes = torch.unique(seg_preds).cpu().tolist()
                all_true_classes = torch.unique(seg_labels).cpu().tolist()
                
                print(f"\n{'='*60}")
                print(f"VALIDATION DEBUG - First Batch")
                print(f"{'='*60}")
                print(f"Batch size: {batch_size}")
                print(f"Seg predictions shape: {seg_preds.shape}")
                print(f"Seg labels shape: {seg_labels.shape}")
                print(f"Unique predicted classes: {all_pred_classes}")
                print(f"Unique true classes: {all_true_classes}")
                print(f"\nPrediction distribution:")
                pred_dist = torch.bincount(seg_preds.flatten().long(), minlength=seg_class)
                for cls in range(min(10, seg_class)):  # Show first 10 classes
                    print(f"  Class {cls}: {pred_dist[cls].item()} pixels ({100*pred_dist[cls].item()/seg_preds.numel():.2f}%)")
                
                print(f"\nLabel distribution:")
                label_dist = torch.bincount(seg_labels.flatten().long(), minlength=seg_class)

                for cls in range(min(10, seg_class)):
                    print(f"  Class {cls}: {label_dist[cls].item()} pixels ({100*label_dist[cls].item()/seg_labels.numel():.2f}%)")
                print(f"{'='*60}\n")

    # Prepare metrics tensor for aggregation across GPUs
    # [losses (3), clf metrics (2), seg pixel metrics (2), per-class IoU metrics (2 * seg_class)]
    metrics_size = 3 + 2 + 2 + (2 * seg_class)
    metrics = torch.zeros(metrics_size, dtype=torch.float64).to(device)
    
    # Pack metrics
    idx = 0
    metrics[idx] = sum_loss_total; idx += 1
    metrics[idx] = sum_loss_seg; idx += 1
    metrics[idx] = sum_loss_clf; idx += 1
    metrics[idx] = sum_correct_clf; idx += 1
    metrics[idx] = sum_samples; idx += 1
    metrics[idx] = sum_seg_correct_pixels; idx += 1
    metrics[idx] = sum_seg_total_pixels; idx += 1
    metrics[idx:idx+seg_class] = sum_intersection_per_class; idx += seg_class
    metrics[idx:idx+seg_class] = sum_union_per_class; idx += seg_class

    # Aggregate across all GPUs
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    # Unpack aggregated metrics
    idx = 0
    global_loss_total = metrics[idx].item(); idx += 1
    global_loss_seg = metrics[idx].item(); idx += 1
    global_loss_clf = metrics[idx].item(); idx += 1
    global_correct_clf = metrics[idx].item(); idx += 1
    global_total_samples = metrics[idx].item(); idx += 1
    global_seg_correct_pixels = metrics[idx].item(); idx += 1
    global_seg_total_pixels = metrics[idx].item(); idx += 1
    global_intersection_per_class = metrics[idx:idx+seg_class]; idx += seg_class
    global_union_per_class = metrics[idx:idx+seg_class]; idx += seg_class

    # Guard against division by zero
    if global_total_samples == 0:
        return {}, {}

    # Calculate average losses
    avg_losses = {
        "total": global_loss_total / global_total_samples,
        "segmentation": global_loss_seg / global_total_samples,
        "classification": global_loss_clf / global_total_samples,
    }

    # Calculate classification accuracy
    clf_accuracy = 100.0 * global_correct_clf / global_total_samples

    # Calculate segmentation pixel accuracy
    pixel_accuracy = 100.0 * global_seg_correct_pixels / global_seg_total_pixels if global_seg_total_pixels > 0 else 0.0
    
    # Calculate mean IoU (PROPER METHOD)
    # IoU per class = intersection / union (only for classes that appear)
    per_class_iou = []
    valid_class_count = 0
    
    for cls in range(seg_class):
        union = global_union_per_class[cls].item()
        if union > 0:  # Only consider classes that appear in predictions or labels
            intersection = global_intersection_per_class[cls].item()
            iou = intersection / union
            per_class_iou.append(iou)
            valid_class_count += 1
    
    # Mean IoU = average of per-class IoUs (only over valid classes)
    if valid_class_count > 0:
        mean_iou = 100.0 * sum(per_class_iou) / valid_class_count
    else:
        mean_iou = 0.0
    
    # Also calculate frequency-weighted IoU as an additional metric
    total_pixels = global_seg_total_pixels
    freq_weighted_iou = 0.0
    if total_pixels > 0:
        for cls in range(seg_class):
            union = global_union_per_class[cls].item()
            if union > 0:
                intersection = global_intersection_per_class[cls].item()
                iou = intersection / union
                # Weight by class frequency in ground truth
                class_freq = union / total_pixels
                freq_weighted_iou += class_freq * iou
        freq_weighted_iou *= 100.0
    
    # Compile metrics dictionary
    metrics_dict = {
        "clf_accuracy": clf_accuracy,
        "seg_pixel_accuracy": pixel_accuracy,
        "seg_mean_iou": mean_iou,
        "seg_freq_weighted_iou": freq_weighted_iou,
        "valid_classes": valid_class_count,
    }
    
    # Additional debugging info on rank 0
    if debug and rank == 0:
        print(f"\n{'='*60}")
        print(f"VALIDATION METRICS SUMMARY")
        print(f"{'='*60}")
        print(f"Total samples validated: {int(global_total_samples)}")
        print(f"Total pixels: {int(global_seg_total_pixels)}")
        print(f"\nLosses:")
        print(f"  Total: {avg_losses['total']:.4f}")
        print(f"  Segmentation: {avg_losses['segmentation']:.4f}")
        print(f"  Classification: {avg_losses['classification']:.4f}")
        print(f"\nClassification:")
        print(f"  Accuracy: {clf_accuracy:.2f}%")
        print(f"\nSegmentation:")
        print(f"  Pixel Accuracy: {pixel_accuracy:.2f}%")
        print(f"  Mean IoU: {mean_iou:.2f}%")
        print(f"  Freq-Weighted IoU: {freq_weighted_iou:.2f}%")
        print(f"  Valid Classes: {valid_class_count}/{seg_class}")
        print(f"\nPer-Class IoU:")
        for cls in range(min(10, seg_class)):  # Show first 10
            union = global_union_per_class[cls].item()
            if union > 0:
                intersection = global_intersection_per_class[cls].item()
                iou = 100.0 * intersection / union
                print(f"  Class {cls}: {iou:.2f}%")
            else:
                print(f"  Class {cls}: N/A (not present)")
        if seg_class > 10:
            print(f"  ... ({seg_class - 10} more classes)")
        print(f"{'='*60}\n")

    return avg_losses, metrics_dict

def train_seg_class_model(rank, world_size):
    setup(rank, world_size)

    # 1. Hyperparameters
    BATCH_SIZE = 128  # Smaller batch size for segmentation (memory intensive)
    NUM_EPOCHS = 250
    LEARNING_RATE = 1e-3
    DATA_DIR = "exam_dataset"  # Update with your dataset path
    
    # Model paths
    MODEL_PATH = "./Models/FINAL-SIMCLR-seg_class_model.pth"
    MODEL_PATH_F = "./Models/FINAL-SIMCLR-seg_class_model_full.pth"
    LOSS_FN_PATH = "./Models/FINAL-SIMCLR-seg_class_loss_fn.pth"

    # Early Stopping Configuration
    EARLY_STOPPING_PATIENCE = 30
    EARLY_STOPPING_MIN_DELTA = 0.001
    BEST_MODEL_PATH = "./Models/FINAL-SIMCLR-seg_class_model_best.pth"
    BEST_MODEL_PATH_F = "./Models/FINAL-SIMCLR-seg_class_model_best_full.pth"
    BEST_LOSS_FN_PATH = "./Models/FINAL-SIMCLR-seg_class_loss_fn_best.pth"
    
    # ==== only: Weight for combining segmentation and classification in early stopping
    SEG_WEIGHT = 0.5  # ==== only: 0.5 = equal importance, adjust based on task priority
    CLF_WEIGHT = 0.5  # ==== only: must sum to 1.0 with SEG_WEIGHT

    # Task-specific settings
    NUM_SEG_CLASSES = 20  # e.g., Pascal VOC
    NUM_CLF_CLASSES = 100  # Update based on your classification task
    PRETRAIN = True
    
    # TensorBoard setup (only on rank 0)
    writer = None
    if rank == 0:
        log_dir = "./runs/seg_class_model"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logs will be saved to: {log_dir}")

    # 2. Model Setup
    model = MultiTask_Seg_Class(
        pretrained=PRETRAIN,
        num_seg_classes=NUM_SEG_CLASSES,
        num_clf_classes=NUM_CLF_CLASSES,
        shared_hidden_dim=512,
        classification_hidden_dim=256,
        dropout=0.3,
    ).to(rank)

    if rank == 0:
        summary(model, (1, 3, 224, 224))

    temp = Model()
    transform = temp.get_training_transforms()
    val_transform = temp.get_validation_transforms()

    loss_fn = SegmentationClassificationLoss(
        num_classes_seg=NUM_SEG_CLASSES,
        num_classes_clf=NUM_CLF_CLASSES
    ).cuda(rank)


    loss_fn = DDP(loss_fn, device_ids=[rank])

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    # 3. Data Preparation
    base_train_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/train")
    train_loader, train_sampler = create_ddp_loaders(
        SegmentationDataset, 
        base_train_dataset,
        val_transform,
        BATCH_SIZE,
    )

    base_val_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/valid")
    val_loader, val_sampler = create_ddp_loaders(
        SegmentationDataset, 
        base_val_dataset,
        val_transform,
        BATCH_SIZE,
    )

    # 4. Optimizer and Scheduler
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_fn.parameters()), lr=LEARNING_RATE
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode="min", 
        factor=0.5,       
        patience=5     
    )

    # Track metrics for plotting
    train_losses = {"total": [], "segmentation": [], "classification": []}
    val_losses = {"total": [], "segmentation": [], "classification": []}
    val_metrics = {"clf_accuracy": [], "seg_pixel_accuracy": [], "seg_mean_iou": []}
    learned_weights = {"w_seg": [], "w_clf": []}

    # Early stopping and best model tracking
    best_val_metric = 0.0  # Track best combined metric (seg + clf)
    best_val_loss = float('inf')
    epochs_no_improve = 0
    early_stop = False

    # Training loop
    for epoch in range(NUM_EPOCHS):
        train_sampler.set_epoch(epoch)
        model.train()
        loss_fn.train()

        # Initialize progress bar only on rank 0
        if rank == 0:
            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}",
                total=len(train_loader),
            )
        else:
            pbar = train_loader

        epoch_losses = {"total": 0.0, "segmentation": 0.0, "classification": 0.0}
        num_batches = 0

        if rank == 0:
            print("===" * 20)
            print(f"Epoch: {epoch + 1}/{NUM_EPOCHS}")
            print("===" * 20)

        for images, seg_labels, clf_labels in pbar:
            # Move to device
            images = images.to(rank, non_blocking=True)
            seg_labels = seg_labels.to(rank, non_blocking=True)
            clf_labels = clf_labels.to(rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            seg_logits, clf_logits = model(images)

            # Compute loss
            total_loss, loss_dict = loss_fn(
                seg_logits,
                clf_logits,
                seg_labels,
                clf_labels,
            )

            # Backward pass
            total_loss.backward()
            optimizer.step()

            # Update metrics
            for key in epoch_losses.keys():
                epoch_losses[key] += loss_dict[key]
            num_batches += 1

            if rank == 0:
                pbar.set_postfix(
                    {
                        "total": f"{loss_dict['total']:.4f}",
                        "seg": f"{loss_dict['segmentation']:.4f}",
                        "clf": f"{loss_dict['classification']:.4f}",
                        "w_seg": f"{loss_dict['w_seg']:.3f}",
                        "w_clf": f"{loss_dict['w_clf']:.3f}",
                    }
                )

        # Calculate training epoch averages
        avg_train_losses = {k: v / num_batches for k, v in epoch_losses.items()}

        # VALIDATION
        avg_val_losses, val_metrics_epoch = validate_seg_class(
            model, loss_fn, val_loader, rank, rank, seg_class=NUM_SEG_CLASSES, debug=True
        )

        # Get learned weights
        with torch.no_grad():
            epoch_weights = {
                "w_seg": (0.5 * torch.exp(-loss_fn.module.task_log_vars[0])).item(),
                "w_clf": (0.5 * torch.exp(-loss_fn.module.task_log_vars[1])).item(),
            }

        # Early stopping and best model logic (rank 0 only)
        if rank == 0:
            # ==== only: Calculate COMBINED metric (segmentation + classification)
            current_seg_metric = val_metrics_epoch["seg_mean_iou"]  # ==== only
            current_clf_metric = val_metrics_epoch["clf_accuracy"]  # ==== only
            current_val_metric = (SEG_WEIGHT * current_seg_metric + CLF_WEIGHT * current_clf_metric)  # ==== only
            
            current_val_loss = avg_val_losses["total"]
            
            is_best = False
            if current_val_metric > best_val_metric + EARLY_STOPPING_MIN_DELTA:
                # New best metric
                best_val_metric = current_val_metric
                best_val_loss = current_val_loss
                epochs_no_improve = 0
                is_best = True
                
                # Save best model
                print(f"\n🌟 NEW BEST MODEL! Combined Metric: {best_val_metric:.2f}%")  # ==== only
                print(f"   Segmentation Mean IoU: {current_seg_metric:.2f}%")  # ==== only
                print(f"   Classification Accuracy: {current_clf_metric:.2f}%")  # ==== only
                print(f"   Saving best model to {BEST_MODEL_PATH}")
                
                os.makedirs("./Models", exist_ok=True)
                
                _model = model.module if hasattr(model, 'module') else model
                _loss = loss_fn.module if hasattr(loss_fn, 'module') else loss_fn

                torch.save(_model.state_dict(), BEST_MODEL_PATH)
                # torch.save(_model, BEST_MODEL_PATH_F)
                torch.save(_loss.state_dict(), BEST_LOSS_FN_PATH)
                
                print(f"   ✓ Best model saved successfully!\n")
            else:
                # No improvement
                epochs_no_improve += 1
                print(f"\n⏳ No improvement for {epochs_no_improve}/{EARLY_STOPPING_PATIENCE} epochs")  # ==== only
                print(f"   Current Combined Metric: {current_val_metric:.2f}% | Best Combined Metric: {best_val_metric:.2f}%")  # ==== only
                print(f"   Current Seg IoU: {current_seg_metric:.2f}% | Clf Acc: {current_clf_metric:.2f}%\n")  # ==== only
                
                # Check if we should stop
                if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                    early_stop = True
                    print(f"\n🛑 EARLY STOPPING triggered after {epoch + 1} epochs")
                    print(f"   Best Combined Metric: {best_val_metric:.2f}%")  # ==== only
                    print(f"   Best Validation Loss: {best_val_loss:.4f}\n")

            # Store training losses
            for key in train_losses.keys():
                train_losses[key].append(avg_train_losses[key])

            # Store validation losses and metrics
            for key in val_losses.keys():
                val_losses[key].append(avg_val_losses[key])
            for key in val_metrics.keys():
                val_metrics[key].append(val_metrics_epoch[key])

            # Store learned weights
            for key in learned_weights.keys():
                learned_weights[key].append(epoch_weights[key])

            # Print epoch summary
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch + 1}/{NUM_EPOCHS} Summary:")
            print(f"{'=' * 60}")
            print(f"Training Losses:   {avg_train_losses}")
            print(f"Validation Losses: {avg_val_losses}")
            print(f"Validation Metrics: {val_metrics_epoch}")
            print(f"Learned Weights:   {epoch_weights}")
            print(f"{'=' * 60}\n")

            # TensorBoard logging
            if writer:
                # Training losses
                for key, value in avg_train_losses.items():
                    writer.add_scalar(f"Loss/Train_{key}", value, epoch)

                # Validation losses
                for key, value in avg_val_losses.items():
                    writer.add_scalar(f"Loss/Val_{key}", value, epoch)

                # Validation metrics
                for key, value in val_metrics_epoch.items():
                    writer.add_scalar(f"Metrics/Val_{key}", value, epoch)

                # Learned weights
                for key, value in epoch_weights.items():
                    writer.add_scalar(f"Weights/{key}", value, epoch)
                
                # ==== only: Early stopping metrics (updated for combined metric)
                writer.add_scalar("EarlyStopping/BestCombinedMetric", best_val_metric, epoch)  # ==== only
                writer.add_scalar("EarlyStopping/CurrentSegIoU", current_seg_metric, epoch)  # ==== only
                writer.add_scalar("EarlyStopping/CurrentClfAcc", current_clf_metric, epoch)  # ==== only
                writer.add_scalar("EarlyStopping/EpochsNoImprove", epochs_no_improve, epoch)
                writer.add_scalar("EarlyStopping/IsBest", 1.0 if is_best else 0.0, epoch)
                writer.add_scalar("EarlyStopping/BestValLoss", best_val_loss, epoch)

        # Learning rate scheduler step
        scheduler.step(avg_val_losses["total"])
        
        # Broadcast early_stop flag to all processes
        early_stop_tensor = torch.tensor([1.0 if early_stop else 0.0], dtype=torch.float32).to(rank)
        dist.broadcast(early_stop_tensor, src=0)
        
        # Break if early stopping triggered
        if early_stop_tensor.item() > 0.5:
            if rank == 0:
                print("\n" + "=" * 60)
                print("Training stopped early!")
                print(f"Best model saved at: {BEST_MODEL_PATH}")
                print(f"Best Combined Metric: {best_val_metric:.2f}%")  # ==== only
                print("=" * 60 + "\n")
            break

    # 6. Save final model and plot results (only on rank 0)
    if rank == 0:
        print(f"\n{'=' * 60}")
        print("TRAINING SUMMARY:")
        print(f"{'=' * 60}")
        print(f"Total Epochs Completed: {epoch + 1}/{NUM_EPOCHS}")
        print(f"Best Combined Metric: {best_val_metric:.2f}%")  # ==== only
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"Best model saved at: {BEST_MODEL_PATH}")
        print(f"Final model saved at: {MODEL_PATH}")
        print(f"{'=' * 60}\n")

        # Plot training curves
        plot_seg_class_metrics(
            train_losses, val_losses, val_metrics, learned_weights, epoch + 1
        )

        # Close TensorBoard writer
        if writer:
            writer.close()
            print(f"TensorBoard logs saved. Run: tensorboard --logdir=./runs")

    cleanup()


def plot_seg_class_metrics(train_losses, val_losses, val_metrics, learned_weights, num_epochs):
    """Plot training/validation losses and metrics for segmentation + classification"""
    epochs = range(1, num_epochs + 1)

    fig = plt.figure(figsize=(20, 10))

    # Row 1: Losses
    plt.subplot(2, 4, 1)
    plt.plot(epochs, train_losses["total"], "b-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["total"], "b--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Total Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 2)
    plt.plot(epochs, train_losses["segmentation"], "r-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["segmentation"], "r--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Segmentation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 3)
    plt.plot(epochs, train_losses["classification"], "g-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["classification"], "g--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Classification Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Row 2: Metrics
    plt.subplot(2, 4, 5)
    plt.plot(epochs, val_metrics["seg_pixel_accuracy"], "m-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Segmentation Pixel Accuracy")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 6)
    plt.plot(epochs, val_metrics["seg_mean_iou"], "c-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Mean IoU (%)")
    plt.title("Segmentation Mean IoU")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 7)
    plt.plot(epochs, val_metrics["clf_accuracy"], "y-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Classification Accuracy")
    plt.grid(True, alpha=0.3)

    # Learned weights
    plt.subplot(2, 4, 4)
    plt.plot(epochs, learned_weights["w_seg"], "r-", linewidth=2, label="Seg Weight")
    plt.plot(epochs, learned_weights["w_clf"], "g-", linewidth=2, label="Clf Weight")
    plt.xlabel("Epoch")
    plt.ylabel("Weight")
    plt.title("Learned Task Weights")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Combined metrics
    plt.subplot(2, 4, 8)
    plt.plot(epochs, val_metrics["seg_mean_iou"], "c-", linewidth=2, label="Seg IoU", alpha=0.7)
    plt.plot(epochs, val_metrics["clf_accuracy"], "y-", linewidth=2, label="Clf Acc", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("Metric (%)")
    plt.title("All Validation Metrics")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./Models/seg_class_training_curves.png", dpi=300, bbox_inches="tight")
    print("Training curves saved to ./Models/seg_class_training_curves.png")
    plt.close()


def main():
    world_size = torch.cuda.device_count()
    print(f"Spawning training on {world_size} GPUs")
    mp.spawn(train_seg_class_model, args=(world_size,), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()