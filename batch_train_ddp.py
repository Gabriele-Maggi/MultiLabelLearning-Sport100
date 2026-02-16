import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


import argparse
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
from torchvision import datasets, models
from tqdm import tqdm
from datetime import datetime


# ========== BATCH TRAINING CONFIGURATION ==========
TRAINING_CONFIGS = [
    """{
        "name": "baseline",
        "model_type": "baseline_",
        "pretrained": False,
        "use_moco": False,
        "use_contrastive": False,
    },"""
    {
        "name": "moco_base",
        "model_type": "moco_long_",
        "pretrained": False,
        "use_moco": True,
        "use_contrastive": False,
        "moco_path": "Models/moco_best_model.pth",
    },
    # {
    #     "name": "contrastive_pretrained",
    #     "model_type": "contrastive_ssl_",
    #     "pretrained": False,
    #     "use_moco": False,
    #     "use_contrastive": True,
    #     "contrastive_path": "./Models/mobilenet_v2_ssl_pretrain.pth",
    #     "freeze_backbone": False,
    #     "freeze_projector": False,
    #     "use_projector_features": True,
    # },
    # Add more configurations as needed
]
# ==================================================


def validate(model, valid_loader, criterion, rank, device):
    """
    Validation function that accurately aggregates metrics across all GPUs.
    Fixes: Uses weighted averages for loss to handle varying batch sizes correctly.
    """
    model.eval()

    # Store 'sum' of losses/corrects, not 'avg'
    sum_loss = 0.0
    sum_correct = 0
    sum_samples = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            # 1. Calculate Loss (Batch Mean)
            loss = criterion(outputs, labels)

            # 2. Get Predicted Class (Index)
            _, predicted = torch.max(outputs.data, 1)

            # 3. Accumulate Exact Sums
            # Multiply avg loss by batch size to get total loss for this batch
            batch_size = labels.size(0)
            sum_loss += loss.item() * batch_size
            sum_correct += (predicted == labels).sum().item()
            sum_samples += batch_size

    # Convert to tensors for aggregation
    metrics = torch.tensor(
        [sum_loss, sum_correct, sum_samples], dtype=torch.float32
    ).to(device)

    # Aggregate sums across all GPUs
    # This sums up: [Global_Loss_Sum, Global_Correct_Sum, Global_Sample_Count]
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    # Unpack aggregated values
    global_loss_sum = metrics[0].item()
    global_correct_sum = metrics[1].item()
    global_total_samples = metrics[2].item()

    # Calculate True Averages
    # Avoid division by zero if dataset is empty
    if global_total_samples == 0:
        return 0.0, 0.0

    avg_loss = global_loss_sum / global_total_samples
    accuracy = 100.0 * global_correct_sum / global_total_samples

    return avg_loss, accuracy


def train_model(rank, world_size, args, config):
    setup(rank, world_size)

    # 1. Hyperparameters
    BATCH_SIZE = 128
    NUM_EPOCHS = 150
    LEARNING_RATE = 1e-3
    DATA_DIR = "exam_dataset"
    NUM_CLASSES = 100
    
    # ========== Use config values ==========
    PRETRAIN = config["pretrained"]
    MODEL_TYPE = config["model_type"]
    # ========================================
    
    # ========== Early Stopping Configuration ==========
    EARLY_STOPPING_PATIENCE = 10  # Stop if no improvement for 10 epochs
    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    start_epoch = 0
    # =======================================================

    # TensorBoard setup (only on rank 0)
    writer = None
    if rank == 0:
        log_dir = f"./runs/mobilenet_v2_{MODEL_TYPE}_{datetime.now().isoformat()}"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        print(f"\n{'='*60}")
        print(f"Training Configuration: {config['name']}")
        print(f"Model Type: {MODEL_TYPE}")
        print(f"TensorBoard logs: {log_dir}")
        print(f"{'='*60}\n")

    # 2. Model Setup based on configuration
    if config["use_moco"]:
        if rank == 0:
            print(f"Loading MoCo model from {config['moco_path']}")
        moco_model = load_moco_model(config["moco_path"])
        model = create_downstream_moco_model(moco_model).to(rank)
    elif config["use_contrastive"]:
        if rank == 0:
            print(f"Loading Contrastive model from {config['contrastive_path']}")
        con_model = load_contrastive_model(config["contrastive_path"])
        model = create_downstream_model(
            con_model,
            num_classes=NUM_CLASSES,
            freeze_backbone=config.get("freeze_backbone", False),
            freeze_projector=config.get("freeze_projector", False),
            use_projector_features=config.get("use_projector_features", True),
        ).to(rank)
    else:
        if rank == 0:
            print("Creating baseline model")
        model = Model(num_classes=NUM_CLASSES, pretrained=PRETRAIN).to(rank)

    if rank == 0:
        summary(model, (1, 3, 224, 224))

    model = DDP(model, device_ids=[rank])
    
    # 3. Data Preparation with DistributedSampler
    train_dataset = datasets.ImageFolder(
        root=f"{DATA_DIR}/train", transform=Model().get_training_transforms()
    )
    valid_dataset = datasets.ImageFolder(
        root=f"{DATA_DIR}/valid", transform=Model().get_validation_transforms()
    )

    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True
    )
    valid_sampler = DistributedSampler(
        valid_dataset, num_replicas=world_size, rank=rank, shuffle=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        sampler=valid_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    criterion = nn.CrossEntropyLoss().to(rank)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")

    # Track metrics for plotting
    train_losses = []
    val_losses = []
    val_accuracies = []

    # ========== Resume from Checkpoint ==========
    if args.resume:
        checkpoint_path = f"./Models/mobilenet_v2_{MODEL_TYPE}_checkpoint.pth"
        if os.path.isfile(checkpoint_path):
            if rank == 0:
                print(f"\n{'='*60}")
                print(f"📂 Loading checkpoint from: {checkpoint_path}")
                print(f"{'='*60}\n")
            
            checkpoint = torch.load(checkpoint_path, map_location=f'cuda:{rank}')
            
            model_to_load = model.module if hasattr(model, 'module') else model
            model_to_load.load_state_dict(checkpoint['model_state_dict'])
            
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            start_epoch = checkpoint['epoch']
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            patience_counter = checkpoint.get('patience_counter', 0)
            
            train_losses = checkpoint.get('train_losses', [])
            val_losses = checkpoint.get('val_losses', [])
            val_accuracies = checkpoint.get('val_accuracies', [])
            
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            if rank == 0:
                print(f"✅ Checkpoint loaded successfully!")
                print(f"   Resuming from epoch: {start_epoch}")
                print(f"   Best validation accuracy: {best_val_acc:.2f}%")
                print(f"   Best validation loss: {best_val_loss:.4f}")
                print(f"   Patience counter: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
                print(f"   Current learning rate: {optimizer.param_groups[0]['lr']}")
                print(f"{'='*60}\n")
        else:
            if rank == 0:
                print(f"⚠️  Checkpoint file not found: {checkpoint_path}")
                print(f"Starting training from scratch...\n")
    # =================================================

    # 4. Training Loop
    for epoch in range(start_epoch, NUM_EPOCHS):
        train_sampler.set_epoch(epoch)
        model.train()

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

        for images, labels in pbar:
            images, labels = images.to(rank), labels.to(rank)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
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

        # 5. Validation
        val_loss, val_acc = validate(model, valid_loader, criterion, rank, rank)

        if rank == 0:
            train_losses.append(avg_train_loss)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)

            writer.add_scalar("Loss/train", avg_train_loss, epoch)
            writer.add_scalar("Loss/validation", val_loss, epoch)
            writer.add_scalar("Accuracy/validation", val_acc, epoch)
            writer.add_scalar("Learning_rate", optimizer.param_groups[0]["lr"], epoch)
            
            writer.add_scalar("Best/validation_accuracy", best_val_acc, epoch)
            writer.add_scalar("Best/validation_loss", best_val_loss, epoch)

            print(
                f"Epoch {epoch + 1}/{NUM_EPOCHS} - "
                f"Train Loss: {avg_train_loss:.4f} - "
                f"Val Loss: {val_loss:.4f} - "
                f"Val Acc: {val_acc:.2f}%"
            )
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                patience_counter = 0
                
                print(f"🎯 New best validation accuracy: {best_val_acc:.2f}%")
                print("💾 Saving best model...")
                
                os.makedirs("./Models", exist_ok=True)
                
                model_to_save = model.module if hasattr(model, 'module') else model
                torch.save(model_to_save.state_dict(), f"./Models/mobilenet_v2_{MODEL_TYPE}.pth")
                torch.save(model_to_save, f"./Models/mobilenet_v2_{MODEL_TYPE}_full.pth")
                
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model_to_save.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_acc': best_val_acc,
                    'best_val_loss': best_val_loss,
                    'patience_counter': patience_counter,
                    'train_losses': train_losses,
                    'val_losses': val_losses,
                    'val_accuracies': val_accuracies,
                }
                torch.save(checkpoint, f"./Models/mobilenet_v2_{MODEL_TYPE}_checkpoint.pth")
                
                print(f"✅ Best model saved at epoch {epoch + 1}")
                
                writer.add_text("Best_Model", 
                               f"Best model saved at epoch {epoch + 1} with accuracy {best_val_acc:.2f}%",
                               epoch)
            else:
                patience_counter += 1
                print(f"No improvement. Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
            
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n🛑 Early stopping triggered after {epoch + 1} epochs")
                print(f"Best validation accuracy: {best_val_acc:.2f}%")
                writer.add_text("Early_Stopping", 
                               f"Training stopped at epoch {epoch + 1}. Best accuracy: {best_val_acc:.2f}%",
                               epoch)
                break

        scheduler.step(val_loss)

    # 6. Save final model and plot results (only on rank 0)
    if rank == 0:
        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best validation accuracy achieved: {best_val_acc:.2f}%")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print("="*60 + "\n")
        
        print("Saving final model...")
        model_to_save = model.module if hasattr(model, 'module') else model
        torch.save(model.module.state_dict(), f"./Models/mobilenet_{MODEL_TYPE}_final.pth")
        torch.save(model_to_save, f"./Models/mobilenet_{MODEL_TYPE}_full_final.pth")
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_acc': best_val_acc,
            'best_val_loss': best_val_loss,
            'patience_counter': patience_counter,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_accuracies': val_accuracies,
        }
        torch.save(checkpoint, f"./Models/mobilenet_{MODEL_TYPE}_final_checkpoint.pth")
        print("Final model saved successfully!")

        plot_training_curves(train_losses, val_losses, val_accuracies, len(train_losses), MODEL_TYPE)

        writer.add_hparams(
            {
                'batch_size': BATCH_SIZE,
                'learning_rate': LEARNING_RATE,
                'epochs_trained': len(train_losses),
                'early_stopping_patience': EARLY_STOPPING_PATIENCE,
            },
            {
                'best_val_accuracy': best_val_acc,
                'best_val_loss': best_val_loss,
                'final_val_accuracy': val_accuracies[-1] if val_accuracies else 0,
            }
        )

        writer.close()
        print(f"TensorBoard logs saved. Run: tensorboard --logdir=./runs")

    cleanup()
    
    # Return best accuracy for summary
    return best_val_acc


def plot_training_curves(train_losses, val_losses, val_accuracies, num_epochs, model_type):
    """Plot and save training curves"""
    epochs = range(1, num_epochs + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot losses
    ax1.plot(epochs, train_losses, "b-o", label="Training Loss", linewidth=2)
    ax1.plot(epochs, val_losses, "r-o", label="Validation Loss", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot accuracy
    ax2.plot(epochs, val_accuracies, "g-o", label="Validation Accuracy", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    filename = f"training_curves_{model_type}.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"Training curves saved as '{filename}'")
    plt.close()


def run_single_training(config, args):
    """Run training for a single configuration"""
    world_size = torch.cuda.device_count()
    print(f"\n{'='*60}")
    print(f"Starting training: {config['name']}")
    print(f"Using {world_size} GPUs")
    print(f"{'='*60}\n")
    
    # Wrapper to pass config to train_model
    def train_wrapper(rank, world_size, args):
        return train_model(rank, world_size, args, config)
    
    mp.spawn(train_wrapper, args=(world_size, args), nprocs=world_size, join=True)


def main():
    parser = argparse.ArgumentParser(description='Train MobileNetV2 with DDP - Batch Training')
    parser.add_argument('--resume', action='store_true', 
                        help='Resume training from checkpoint')
    parser.add_argument('--config-index', type=int, default=None,
                        help='Train only specific config by index (0-based). If not specified, trains all configs sequentially.')
    args = parser.parse_args()
    
    # Determine which configs to train
    if args.config_index is not None:
        if 0 <= args.config_index < len(TRAINING_CONFIGS):
            configs_to_train = [TRAINING_CONFIGS[args.config_index]]
            print(f"Training single configuration: {TRAINING_CONFIGS[args.config_index]['name']}")
        else:
            print(f"Error: Config index {args.config_index} is out of range (0-{len(TRAINING_CONFIGS)-1})")
            return
    else:
        configs_to_train = TRAINING_CONFIGS
        print(f"Training all {len(TRAINING_CONFIGS)} configurations sequentially")
    
    # Train each configuration
    results = {}
    for i, config in enumerate(configs_to_train):
        print(f"\n\n{'#'*80}")
        print(f"# Training Configuration {i+1}/{len(configs_to_train)}: {config['name']}")
        print(f"{'#'*80}\n")
        
        run_single_training(config, args)
        
        print(f"\n{'='*60}")
        print(f"Completed: {config['name']}")
        print(f"{'='*60}\n")
    
    # Print summary
    print(f"\n\n{'#'*80}")
    print(f"# ALL TRAINING COMPLETED")
    print(f"{'#'*80}")
    print(f"\nTrained {len(configs_to_train)} configuration(s):")
    for i, config in enumerate(configs_to_train, 1):
        print(f"  {i}. {config['name']} ({config['model_type']})")
    print(f"\n{'#'*80}\n")


if __name__ == "__main__":
    main()