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
import argparse

def validate_multitask(model, loss_fn, valid_loader, rank, device):
    """
    Validation function for multi-task model with accurate metric aggregation across GPUs.
    """
    model.eval()
    loss_fn.eval()

    # Initialize accumulators for each task
    sum_loss_total = 0.0
    sum_loss_env = 0.0
    sum_loss_obj = 0.0
    sum_loss_type = 0.0
    sum_loss_fused = 0.0

    sum_correct_env = 0
    sum_correct_obj = 0
    sum_correct_type = 0
    sum_correct_fused = 0
    sum_samples = 0

    with torch.no_grad():
        for images, env_labels, obj_labels, type_labels, fused_labels in valid_loader:
            # Move to device
            images = images.to(device, non_blocking=True)
            env_labels = env_labels.to(device, non_blocking=True)
            obj_labels = obj_labels.to(device, non_blocking=True)
            type_labels = type_labels.to(device, non_blocking=True)
            fused_labels = fused_labels.to(device, non_blocking=True)

            # Forward pass
            env_logits, obj_logits, type_logits, fused_logits = model(images)

            # Compute losses - CHANGED: use loss_fn
            total_loss, loss_dict = loss_fn(
                env_logits,
                obj_logits,
                type_logits,
                fused_logits,
                env_labels,
                obj_labels,
                type_labels,
                fused_labels,
            )

            # Get predictions
            _, pred_env = torch.max(env_logits, 1)
            _, pred_obj = torch.max(obj_logits, 1)
            _, pred_type = torch.max(type_logits, 1)
            _, pred_fused = torch.max(fused_logits, 1)

            # Accumulate metrics
            batch_size = fused_labels.size(0)
            sum_loss_total += loss_dict["total"] * batch_size
            sum_loss_env += loss_dict["env"] * batch_size
            sum_loss_obj += loss_dict["obj"] * batch_size
            sum_loss_type += loss_dict["type"] * batch_size
            sum_loss_fused += loss_dict["fused"] * batch_size

            sum_correct_env += (pred_env == env_labels).sum().item()
            sum_correct_obj += (pred_obj == obj_labels).sum().item()
            sum_correct_type += (pred_type == type_labels).sum().item()
            sum_correct_fused += (pred_fused == fused_labels).sum().item()
            sum_samples += batch_size

    # Convert to tensors for aggregation across GPUs
    metrics = torch.tensor(
        [
            sum_loss_total,
            sum_loss_env,
            sum_loss_obj,
            sum_loss_type,
            sum_loss_fused,
            sum_correct_env,
            sum_correct_obj,
            sum_correct_type,
            sum_correct_fused,
            sum_samples,
        ],
        dtype=torch.float32,
    ).to(device)

    # Aggregate across all GPUs
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    # Unpack aggregated values
    global_loss_total = metrics[0].item()
    global_loss_env = metrics[1].item()
    global_loss_obj = metrics[2].item()
    global_loss_type = metrics[3].item()
    global_loss_fused = metrics[4].item()
    global_correct_env = metrics[5].item()
    global_correct_obj = metrics[6].item()
    global_correct_type = metrics[7].item()
    global_correct_fused = metrics[8].item()
    global_total_samples = metrics[9].item()

    # Calculate averages
    if global_total_samples == 0:
        return {}, {}

    avg_losses = {
        "total": global_loss_total / global_total_samples,
        "env": global_loss_env / global_total_samples,
        "obj": global_loss_obj / global_total_samples,
        "type": global_loss_type / global_total_samples,
        "fused": global_loss_fused / global_total_samples,
    }

    accuracies = {
        "env": 100.0 * global_correct_env / global_total_samples,
        "obj": 100.0 * global_correct_obj / global_total_samples,
        "type": 100.0 * global_correct_type / global_total_samples,
        "fused": 100.0 * global_correct_fused / global_total_samples,
    }

    return avg_losses, accuracies


def weight_scheduler(epoch, total_epochs, start_val=0.0, end_val=2.0):
    # Linearly interpolate between start and end
    # Ensure it doesn't drop below end_val
    weight = start_val + (end_val - start_val) * (epoch / total_epochs)
    return min(weight, end_val)


def train_multitask_model(rank, world_size, attention_param=True):
    setup(rank, world_size)

    # 1. Hyperparameters
    BATCH_SIZE = 256
    NUM_EPOCHS = 150
    LEARNING_RATE = 1e-3
    DATA_DIR = "exam_dataset"
    MAPPING_FILE = "./Artifacts/mapping.json"
    
    if attention_param:
        TYPE = "attention_6_preprocessing_pipe_"
        ATTENTION = True
    else:
        print("Four head model")
        TYPE = "four-heads-Final"
        ATTENTION = False

    MODEL_PATH = f"./Models/multitask_model_{TYPE}.pth"
    MODEL_PATH_F = f"./Models/multitask_model_{TYPE}_full.pth"
    MODEL_WEIGHT = f"./Models/loss_fn_{TYPE}.pth"

    # NEW: Early Stopping Configuration
    EARLY_STOPPING_PATIENCE = 20  # Stop if no improvement for this many epochs
    EARLY_STOPPING_MIN_DELTA = 0.001  # Minimum change to qualify as improvement
    BEST_MODEL_PATH = f"./Models/FINAL-RES-SCLR-multitask_model_{TYPE}_best.pth"
    BEST_MODEL_PATH_F = f"./Models/FINAL-RES-SCLR-multitask_model_{TYPE}_best_full.pth"
    BEST_LOSS_FN_PATH = f"./Models/loss_fn_{TYPE}_best.pth"
    

    # Task-specific settings
    NUM_ENV_CLASSES = 4
    NUM_OBJ_CLASSES = 4
    NUM_TYPE_CLASSES = 4
    NUM_FUSED_CLASSES = 100
    PRETRAIN = True
    LOAD_PRETRAIN = False

    # TensorBoard setup (only on rank 0)
    writer = None
    if rank == 0:
        log_dir = "./runs/multitask_model"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logs will be saved to: {log_dir}")

    # 2. Model Setup
    model = MultiTaskWithFusionModel(
        pretrained=PRETRAIN,
        num_env_classes=NUM_ENV_CLASSES,
        num_obj_classes=NUM_OBJ_CLASSES,
        num_type_classes=NUM_TYPE_CLASSES,
        num_fused_classes=NUM_FUSED_CLASSES,
        shared_hidden_dim=256,
        dropout=0.3,
        use_attention_fusion=ATTENTION,
    )
    # FINAL-SCLR-multitask_model_attention_6_prep_best
    # state_dict = torch.load(BEST_MODEL_PATH, weights_only=False)
    # model.load_state_dict(state_dict)
    # print("Model loaded successfully!")

    # model = PreprocessingWrapper(model, load_pret="Models/FINAL-SCLR-multitask_model_attention_6_prep_best.pth")
    
    model = model.to(rank)


    if rank == 0:
        summary(model, (1, 3, 224, 224))

    temp = Model()
    transform = temp.get_training_transforms()
    val_transform = temp.get_validation_transforms()

    loss_fn = MultiTaskUncertaintyLoss().cuda(rank)
    loss_fn = DDP(loss_fn, device_ids=[rank])

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    # 3. Data Preparation
    base_train_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/train")
    train_loader, train_sampler = create_ddp_loaders(
        MultiTaskDataset,
        base_train_dataset,
        transform,
        BATCH_SIZE,
    )

    base_val_dataset = datasets.ImageFolder(root=f"{DATA_DIR}/valid")
    val_loader, val_sampler = create_ddp_loaders(
        MultiTaskDataset,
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
        patience=15,      
        threshold=1e-4,  
        cooldown=5      
    )
    # Track metrics for plotting
    train_losses = {"total": [], "env": [], "obj": [], "type": [], "fused": []}
    val_losses = {"total": [], "env": [], "obj": [], "type": [], "fused": []}
    val_accuracies = {"env": [], "obj": [], "type": [], "fused": []}
    learned_weights = {"w_env": [], "w_obj": [], "w_type": [], "w_fused": []}

    # NEW: Early stopping and best model tracking
    best_val_accuracy = 0.0  # Track best fused accuracy
    best_val_loss = float('inf')  # Track best validation loss
    epochs_no_improve = 0  # Counter for early stopping
    early_stop = False  # Flag to break training loop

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

        epoch_losses = {"total": 0.0, "env": 0.0, "obj": 0.0, "type": 0.0, "fused": 0.0}
        num_batches = 0

        if rank == 0:
            print("===" * 20)
            print(f"Epoch: {epoch + 1}/{NUM_EPOCHS}")
            print("===" * 20)

        for images, env_labels, obj_labels, type_labels, fused_labels in pbar:
            # Move to device
            images = images.to(rank, non_blocking=True)
            env_labels = env_labels.to(rank, non_blocking=True)
            obj_labels = obj_labels.to(rank, non_blocking=True)
            type_labels = type_labels.to(rank, non_blocking=True)
            fused_labels = fused_labels.to(rank, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            env_logits, obj_logits, type_logits, fused_logits = model(images)

            # Compute loss
            total_loss, loss_dict = loss_fn(
                env_logits,
                obj_logits,
                type_logits,
                fused_logits,
                env_labels,
                obj_labels,
                type_labels,
                fused_labels,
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
                        "env": f"{loss_dict['env']:.4f}",
                        "obj": f"{loss_dict['obj']:.4f}",
                        "type": f"{loss_dict['type']:.4f}",
                        "fused": f"{loss_dict['fused']:.4f}",
                        "w_env": f"{loss_dict['w_env']:.3f}",
                    }
                )

        # Calculate training epoch averages
        avg_train_losses = {k: v / num_batches for k, v in epoch_losses.items()}

        # VALIDATION - Run validation each epoch
        avg_val_losses, val_accs = validate_multitask(
            model, loss_fn, val_loader, rank, rank
        )

        # Get learned weights
        with torch.no_grad():
            epoch_weights = {
                "w_env": (0.5 * torch.exp(-loss_fn.module.task_log_vars[0])).item(),
                "w_obj": (0.5 * torch.exp(-loss_fn.module.task_log_vars[1])).item(),
                "w_type": (0.5 * torch.exp(-loss_fn.module.task_log_vars[2])).item(),
                "w_fused": (0.5 * torch.exp(-loss_fn.module.task_log_vars[3])).item(),
            }

        # NEW: Early stopping and best model logic (rank 0 only)
        if rank == 0:
            # Check if this is the best model based on fused accuracy
            current_val_accuracy = val_accs["fused"]
            current_val_loss = avg_val_losses["total"]
            
            is_best = False
            if current_val_accuracy > best_val_accuracy + EARLY_STOPPING_MIN_DELTA:
                # New best accuracy
                best_val_accuracy = current_val_accuracy
                best_val_loss = current_val_loss
                epochs_no_improve = 0
                is_best = True
                
                # Save best model
                print(f"\n🌟 NEW BEST MODEL! Validation Accuracy: {best_val_accuracy:.2f}%")
                print(f"   Saving best model to {BEST_MODEL_PATH}")
                
                os.makedirs("./Models", exist_ok=True)
                torch.save(model.module.state_dict(), BEST_MODEL_PATH)
                torch.save(model.module, BEST_MODEL_PATH_F)
                torch.save(loss_fn.module.state_dict(), BEST_LOSS_FN_PATH)
                
                print(f"   ✓ Best model saved successfully!\n")
            else:
                # No improvement
                epochs_no_improve += 1
                print(f"\n⏳ No improvement for {epochs_no_improve}/{EARLY_STOPPING_PATIENCE} epochs")
                print(f"   Current Val Acc: {current_val_accuracy:.2f}% | Best Val Acc: {best_val_accuracy:.2f}%\n")
                
                # Check if we should stop
                if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                    early_stop = True
                    print(f"\n🛑 EARLY STOPPING triggered after {epoch + 1} epochs")
                    print(f"   Best Validation Accuracy: {best_val_accuracy:.2f}%")
                    print(f"   Best Validation Loss: {best_val_loss:.4f}\n")

            # Store training losses
            for key in train_losses.keys():
                train_losses[key].append(avg_train_losses[key])

            # Store validation losses and accuracies
            for key in val_losses.keys():
                val_losses[key].append(avg_val_losses[key])
            for key in val_accuracies.keys():
                val_accuracies[key].append(val_accs[key])

            # Store learned weights
            for key in learned_weights.keys():
                learned_weights[key].append(epoch_weights[key])

            # Print epoch summary
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch + 1}/{NUM_EPOCHS} Summary:")
            print(f"{'=' * 60}")
            print(f"Training Losses:   {avg_train_losses}")
            print(f"Validation Losses: {avg_val_losses}")
            print(f"Validation Accs:   {val_accs}")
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

                # Validation accuracies
                for key, value in val_accs.items():
                    writer.add_scalar(f"Accuracy/Val_{key}", value, epoch)

                # Learned weights
                for key, value in epoch_weights.items():
                    writer.add_scalar(f"Weights/{key}", value, epoch)
                
                # NEW: Early stopping metrics
                writer.add_scalar("EarlyStopping/BestValAccuracy", best_val_accuracy, epoch)
                writer.add_scalar("EarlyStopping/EpochsNoImprove", epochs_no_improve, epoch)
                writer.add_scalar("EarlyStopping/IsBest", 1.0 if is_best else 0.0, epoch)
                writer.add_scalar("EarlyStopping/BestValLoss", best_val_loss, epoch)

        # Learning rate scheduler step
        scheduler.step(avg_val_losses["total"])
        
        # NEW: Broadcast early_stop flag to all processes
        early_stop_tensor = torch.tensor([1.0 if early_stop else 0.0], dtype=torch.float32).to(rank)
        dist.broadcast(early_stop_tensor, src=0)
        
        # Break if early stopping triggered
        if early_stop_tensor.item() > 0.5:
            if rank == 0:
                print("\n" + "=" * 60)
                print("Training stopped early!")
                print(f"Best model saved at: {BEST_MODEL_PATH}")
                print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
                print("=" * 60 + "\n")
            break

    # 6. Save model and plot results (only on rank 0)
    if rank == 0:

        print("Saving final model...")
        os.makedirs("./Models", exist_ok=True)
        
        torch.save(model.module.state_dict(), MODEL_PATH)
        torch.save(model.module, MODEL_PATH_F)
        torch.save(loss_fn.module.state_dict(), MODEL_WEIGHT)
        
        print("Final model saved successfully!")
        print(f"\n{'=' * 60}")
        print("TRAINING SUMMARY:")
        print(f"{'=' * 60}")
        print(f"Total Epochs Completed: {epoch + 1}/{NUM_EPOCHS}")
        print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"Best model saved at: {BEST_MODEL_PATH}")
        print(f"Final model saved at: {MODEL_PATH}")
        print(f"{'=' * 60}\n")

        # Plot training curves
        plot_multitask_metrics(
            train_losses, val_losses, val_accuracies, learned_weights, epoch + 1
        )

        # Close TensorBoard writer
        writer.close()
        print(f"TensorBoard logs saved. Run: tensorboard --logdir=./runs")

    cleanup()


def plot_multitask_metrics(train_losses, val_losses, val_accuracies, learned_weights, num_epochs):
    """Plot training/validation losses and accuracies for all tasks"""
    epochs = range(1, num_epochs + 1)

    fig = plt.figure(figsize=(20, 12))

    # Row 1: Training vs Validation Losses
    plt.subplot(3, 4, 1)
    plt.plot(epochs, train_losses["total"], "b-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["total"], "b--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Total Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 2)
    plt.plot(epochs, train_losses["env"], "r-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["env"], "r--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Environment Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 3)
    plt.plot(epochs, train_losses["obj"], "g-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["obj"], "g--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Object Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 4)
    plt.plot(epochs, train_losses["type"], "m-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["type"], "m--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Type Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Row 2: Fused loss and accuracies
    plt.subplot(3, 4, 5)
    plt.plot(epochs, train_losses["fused"], "c-", linewidth=2, label="Train")
    plt.plot(epochs, val_losses["fused"], "c--", linewidth=2, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Fused Loss (CLS Token)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 6)
    plt.plot(epochs, val_accuracies["env"], "r-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Environment Accuracy")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 7)
    plt.plot(epochs, val_accuracies["obj"], "g-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Object Accuracy")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 8)
    plt.plot(epochs, val_accuracies["type"], "m-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Type Accuracy")
    plt.grid(True, alpha=0.3)

    # Row 3: Combined views
    plt.subplot(3, 4, 9)
    plt.plot(epochs, val_accuracies["fused"], "c-", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Fused Accuracy (CLS Token)")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 10)
    plt.plot(
        epochs, val_accuracies["env"], "r-", linewidth=2, label="Environment", alpha=0.7
    )
    plt.plot(
        epochs, val_accuracies["obj"], "g-", linewidth=2, label="Object", alpha=0.7
    )
    plt.plot(epochs, val_accuracies["type"], "m-", linewidth=2, label="Type", alpha=0.7)
    plt.plot(
        epochs, val_accuracies["fused"], "c-", linewidth=2, label="Fused", alpha=0.7
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("All Task Accuracies")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 11)
    plt.plot(epochs, train_losses["env"], "r-", linewidth=2, label="Env", alpha=0.7)
    plt.plot(epochs, train_losses["obj"], "g-", linewidth=2, label="Obj", alpha=0.7)
    plt.plot(epochs, train_losses["type"], "m-", linewidth=2, label="Type", alpha=0.7)
    plt.plot(epochs, train_losses["fused"], "c-", linewidth=2, label="Fused", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("All Training Losses")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 4, 12)
    plt.plot(epochs, val_losses["env"], "r--", linewidth=2, label="Env", alpha=0.7)
    plt.plot(epochs, val_losses["obj"], "g--", linewidth=2, label="Obj", alpha=0.7)
    plt.plot(epochs, val_losses["type"], "m--", linewidth=2, label="Type", alpha=0.7)
    plt.plot(epochs, val_losses["fused"], "c--", linewidth=2, label="Fused", alpha=0.7)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("All Validation Losses")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./Models/multitask_training_curves.png", dpi=300, bbox_inches="tight")
    print("Training curves saved to ./Models/multitask_training_curves.png")
    plt.close()


def get_fused_weight(epoch, total_epochs, start_val=1.0, end_val=2.0):
    # Calculates a linear increase from 1.0 to 2.0
    weight = start_val + (end_val - start_val) * (epoch / total_epochs)
    return min(weight, end_val)


def main():
    parser = argparse.ArgumentParser(description='Batch training of mumultitask models')
    parser.add_argument('--attention', type=bool, default=True,
                        help='attention or classification head')

    args = parser.parse_args()

    world_size = torch.cuda.device_count()
    print(f"Spawning training on {world_size} GPUs")
    # args.attention

    
    ATT = True
    mp.spawn(train_multitask_model, args=(world_size, ATT,), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()