import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from libs import *


def evaluate_model(model, test_loader, device, num_classes, class_names=None):
    """
    Comprehensive evaluation function that computes multiple metrics.
    
    Args:
        model: The model to evaluate
        test_loader: DataLoader for test set
        device: Device to run evaluation on
        num_classes: Number of classes
        class_names: List of class names (optional)
    
    Returns:
        Dictionary containing all metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Running evaluation...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    # Macro averages (average across classes)
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Weighted averages (weighted by support)
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Per-class metrics
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Classification report
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]
    
    report = classification_report(
        all_labels, 
        all_preds, 
        target_names=class_names,
        zero_division=0
    )
    
    metrics = {
        'accuracy': accuracy * 100,
        'precision_macro': precision_macro * 100,
        'recall_macro': recall_macro * 100,
        'f1_macro': f1_macro * 100,
        'precision_weighted': precision_weighted * 100,
        'recall_weighted': recall_weighted * 100,
        'f1_weighted': f1_weighted * 100,
        'precision_per_class': precision_per_class * 100,
        'recall_per_class': recall_per_class * 100,
        'f1_per_class': f1_per_class * 100,
        'confusion_matrix': cm,
        'classification_report': report,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }
    
    return metrics


def evaluate_multitask_model(model, test_loader, device, task_info):
    """
    Evaluation function for multi-task models.
    
    Args:
        model: The multi-task model to evaluate
        test_loader: DataLoader for test set
        device: Device to run evaluation on
        task_info: Dictionary with task information (num_classes for each task)
    
    Returns:
        Dictionary containing metrics for each task
    """
    model.eval()
    
    # Initialize storage for each task
    task_preds = {
        'env': [], 'obj': [], 'type': [], 'fused': []
    }
    task_labels = {
        'env': [], 'obj': [], 'type': [], 'fused': []
    }
    
    print("Running multi-task evaluation...")
    with torch.no_grad():
        for images, env_labels, obj_labels, type_labels, fused_labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            env_labels = env_labels.to(device)
            obj_labels = obj_labels.to(device)
            type_labels = type_labels.to(device)
            fused_labels = fused_labels.to(device)
            
            # Forward pass
            env_logits, obj_logits, type_logits, fused_logits = model(images)
            
            # Get predictions
            _, pred_env = torch.max(env_logits, 1)
            _, pred_obj = torch.max(obj_logits, 1)
            _, pred_type = torch.max(type_logits, 1)
            _, pred_fused = torch.max(fused_logits, 1)
            
            # Store predictions and labels
            task_preds['env'].extend(pred_env.cpu().numpy())
            task_preds['obj'].extend(pred_obj.cpu().numpy())
            task_preds['type'].extend(pred_type.cpu().numpy())
            task_preds['fused'].extend(pred_fused.cpu().numpy())
            
            task_labels['env'].extend(env_labels.cpu().numpy())
            task_labels['obj'].extend(obj_labels.cpu().numpy())
            task_labels['type'].extend(type_labels.cpu().numpy())
            task_labels['fused'].extend(fused_labels.cpu().numpy())
    
    # Calculate metrics for each task
    results = {}
    task_names = ['env', 'obj', 'type', 'fused']
    
    for task in task_names:
        preds = np.array(task_preds[task])
        labels = np.array(task_labels[task])
        
        accuracy = accuracy_score(labels, preds)
        precision_macro = precision_score(labels, preds, average='macro', zero_division=0)
        recall_macro = recall_score(labels, preds, average='macro', zero_division=0)
        f1_macro = f1_score(labels, preds, average='macro', zero_division=0)
        
        precision_weighted = precision_score(labels, preds, average='weighted', zero_division=0)
        recall_weighted = recall_score(labels, preds, average='weighted', zero_division=0)
        f1_weighted = f1_score(labels, preds, average='weighted', zero_division=0)
        
        cm = confusion_matrix(labels, preds)
        
        results[task] = {
            'accuracy': accuracy * 100,
            'precision_macro': precision_macro * 100,
            'recall_macro': recall_macro * 100,
            'f1_macro': f1_macro * 100,
            'precision_weighted': precision_weighted * 100,
            'recall_weighted': recall_weighted * 100,
            'f1_weighted': f1_weighted * 100,
            'confusion_matrix': cm,
            'predictions': preds,
            'labels': labels
        }
    
    return results


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(12, 10))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Only show class indices if there are too many classes
    if len(class_names) > 20:
        display_labels = [str(i) for i in range(len(class_names))]
    else:
        display_labels = class_names
    
    sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                xticklabels=display_labels, yticklabels=display_labels)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def print_metrics(metrics, model_name="Model"):
    """Print all metrics in a nice format"""
    print("\n" + "="*70)
    print(f"{model_name} - Test Set Evaluation Results")
    print("="*70)
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:           {metrics['accuracy']:.2f}%")
    print(f"\nMacro-averaged Metrics (averaged across all classes):")
    print(f"  Precision (Macro):  {metrics['precision_macro']:.2f}%")
    print(f"  Recall (Macro):     {metrics['recall_macro']:.2f}%")
    print(f"  F1-Score (Macro):   {metrics['f1_macro']:.2f}%")
    print(f"\nWeighted-averaged Metrics (weighted by class support):")
    print(f"  Precision (Wtd):    {metrics['precision_weighted']:.2f}%")
    print(f"  Recall (Wtd):       {metrics['recall_weighted']:.2f}%")
    print(f"  F1-Score (Wtd):     {metrics['f1_weighted']:.2f}%")
    print("\n" + "="*70)
    print("\nDetailed Classification Report:")
    print("="*70)
    print(metrics['classification_report'])
    print("="*70 + "\n")


def print_multitask_metrics(results, model_name="Multi-Task Model"):
    """Print metrics for multi-task model"""
    print("\n" + "="*70)
    print(f"{model_name} - Test Set Evaluation Results")
    print("="*70)
    
    task_names_full = {
        'env': 'Environment',
        'obj': 'Object',
        'type': 'Type',
        'fused': 'Fused (CLS Token)'
    }
    
    for task, task_full_name in task_names_full.items():
        m = results[task]
        print(f"\n{'─'*70}")
        print(f"Task: {task_full_name}")
        print(f"{'─'*70}")
        print(f"  Accuracy:           {m['accuracy']:.2f}%")
        print(f"  Precision (Macro):  {m['precision_macro']:.2f}%")
        print(f"  Recall (Macro):     {m['recall_macro']:.2f}%")
        print(f"  F1-Score (Macro):   {m['f1_macro']:.2f}%")
        print(f"  Precision (Wtd):    {m['precision_weighted']:.2f}%")
        print(f"  Recall (Wtd):       {m['recall_weighted']:.2f}%")
        print(f"  F1-Score (Wtd):     {m['f1_weighted']:.2f}%")
    
    print("\n" + "="*70 + "\n")


def main():
    # Configuration
    DATA_DIR = "exam_dataset"
    TEST_DIR = f"{DATA_DIR}/test_degradato"
    MODELS_DIR = "Models"
    BATCH_SIZE = 128
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {DEVICE}")
    
    # ========================================================================
    # CHOOSE MODEL TO EVALUATE
    # ========================================================================
    # Options:
    # 1. "baseline" - Standard MobileNetV2 model
    # 2. "contrastive" - Contrastive learning fine-tuned model
    # 3. "multitask" - Multi-task learning model
    
    MODEL_TYPE = "baseline"  # Change this to evaluate different models
    
    # ========================================================================
    # MODEL LOADING
    # ========================================================================
    
    if MODEL_TYPE == "baseline":
        print("\n" + "="*70)
        print("Loading Baseline MobileNetV2 Model")
        print("="*70)
        
        NUM_CLASSES = 100


        #
        model = torch.load(f"{MODELS_DIR}/mobilenet_v2_cont_ddp_best_full.pth", map_location=DEVICE, weights_only=False)
        
        model = model.to(DEVICE)

        # Get transforms and dataset
        test_dataset = datasets.ImageFolder(
            root=TEST_DIR, 
            transform = Model().get_validation_transforms()
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluate
        metrics = evaluate_model(
            model, test_loader, DEVICE, NUM_CLASSES, 
            class_names=test_dataset.classes
        )
        
        # Print results
        print_metrics(metrics, "Baseline MobileNetV2")
        
        # Plot confusion matrix
        plot_confusion_matrix(
            metrics['confusion_matrix'],
            test_dataset.classes,
            f"{MODELS_DIR}/confusion_matrix_baseline.png",
            "Baseline Model - Confusion Matrix"
        )
        
    elif MODEL_TYPE == "multitask":
        print("\n" + "="*70)
        print("Loading Multi-Task Learning Model")
        print("="*70)
        
        NUM_ENV_CLASSES = 5
        NUM_OBJ_CLASSES = 5
        NUM_TYPE_CLASSES = 2
        NUM_FUSED_CLASSES = 100
        
        # Create model
        model = MultiTaskWithFusionModel(
            pretrained=False,
            num_env_classes=NUM_ENV_CLASSES,
            num_obj_classes=NUM_OBJ_CLASSES,
            num_type_classes=NUM_TYPE_CLASSES,
            num_fused_classes=NUM_FUSED_CLASSES,
            shared_hidden_dim=512,
            dropout=0.3,
            
            use_attention_fusion=True
        ).to(DEVICE)
        
        # Load trained weights
        model.load_state_dict(torch.load(f"{MODELS_DIR}/multitask_model_lw.pth",
                                        map_location=DEVICE))
        
        # Get transforms and dataset
        temp_model = Model()
        transform = temp_model.get_validation_transforms()
        
        base_test_dataset = datasets.ImageFolder(root=TEST_DIR)
        test_dataset = MultiTaskDataset(base_test_dataset, transform)
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluate
        task_info = {
            'env': NUM_ENV_CLASSES,
            'obj': NUM_OBJ_CLASSES,
            'type': NUM_TYPE_CLASSES,
            'fused': NUM_FUSED_CLASSES
        }
        
        results = evaluate_multitask_model(model, test_loader, DEVICE, task_info)
        
        # Print results
        print_multitask_metrics(results, "Multi-Task Learning Model")
        
        # Plot confusion matrices for each task
        task_names = {
            'env': 'Environment',
            'obj': 'Object',
            'type': 'Type',
            'fused': 'Fused'
        }
        
        for task, task_name in task_names.items():
            cm = results[task]['confusion_matrix']
            num_classes = task_info[task]
            class_names = [f"C{i}" for i in range(num_classes)]
            
            plot_confusion_matrix(
                cm,
                class_names,
                f"{MODELS_DIR}/confusion_matrix_multitask_{task}.png",
                f"Multi-Task Model - {task_name} Task"
            )
    
    else:
        print(f"Unknown model type: {MODEL_TYPE}")
        print("Available options: 'baseline', 'contrastive', 'multitask'")
        return
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()