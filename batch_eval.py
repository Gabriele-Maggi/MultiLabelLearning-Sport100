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
import json
import argparse
from pathlib import Path
from datetime import datetime
import random
from PIL import Image
import torchvision.transforms as transforms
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


def evaluate_seg_class_model(model, test_loader, device, num_seg_classes, num_clf_classes, class_names=None):
    """
    Evaluation function for segmentation + classification multi-task models.
    
    Args:
        model: The seg+class model to evaluate
        test_loader: DataLoader for test set
        device: Device to run evaluation on
        num_seg_classes: Number of segmentation classes
        num_clf_classes: Number of classification classes
        class_names: List of classification class names (optional)
    
    Returns:
        Dictionary containing metrics for both tasks
    """
    model.eval()
    
    # Storage for predictions
    all_clf_preds = []
    all_clf_labels = []
    all_seg_preds = []
    all_seg_labels = []
    
    # For IoU calculation
    seg_intersection = torch.zeros(num_seg_classes).to(device)
    seg_union = torch.zeros(num_seg_classes).to(device)
    
    print("Running segmentation + classification evaluation...")
    with torch.no_grad():
        for images, seg_labels, clf_labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            seg_labels = seg_labels.to(device)
            clf_labels = clf_labels.to(device)
            
            # Forward pass
            seg_logits, clf_logits = model(images)
            
            # Classification predictions
            _, clf_preds = torch.max(clf_logits, 1)
            all_clf_preds.extend(clf_preds.cpu().numpy())
            all_clf_labels.extend(clf_labels.cpu().numpy())
            
            # Segmentation predictions
            seg_preds = torch.argmax(seg_logits, dim=1)  # (B, H, W)
            
            # Store flattened predictions for overall metrics
            all_seg_preds.extend(seg_preds.cpu().numpy().flatten())
            all_seg_labels.extend(seg_labels.cpu().numpy().flatten())
            
            # Calculate IoU per class
            for cls in range(num_seg_classes):
                pred_mask = (seg_preds == cls)
                label_mask = (seg_labels == cls)
                
                intersection = (pred_mask & label_mask).sum().float()
                union = (pred_mask | label_mask).sum().float()
                
                seg_intersection[cls] += intersection
                seg_union[cls] += union
    
    # Convert to numpy arrays
    all_clf_preds = np.array(all_clf_preds)
    all_clf_labels = np.array(all_clf_labels)
    all_seg_preds = np.array(all_seg_preds)
    all_seg_labels = np.array(all_seg_labels)
    
    # ===== Classification Metrics =====
    clf_accuracy = accuracy_score(all_clf_labels, all_clf_preds)
    clf_precision_macro = precision_score(all_clf_labels, all_clf_preds, average='macro', zero_division=0)
    clf_recall_macro = recall_score(all_clf_labels, all_clf_preds, average='macro', zero_division=0)
    clf_f1_macro = f1_score(all_clf_labels, all_clf_preds, average='macro', zero_division=0)
    
    clf_precision_weighted = precision_score(all_clf_labels, all_clf_preds, average='weighted', zero_division=0)
    clf_recall_weighted = recall_score(all_clf_labels, all_clf_preds, average='weighted', zero_division=0)
    clf_f1_weighted = f1_score(all_clf_labels, all_clf_preds, average='weighted', zero_division=0)
    
    clf_cm = confusion_matrix(all_clf_labels, all_clf_preds)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_clf_classes)]
    
    clf_report = classification_report(
        all_clf_labels, 
        all_clf_preds, 
        target_names=class_names,
        zero_division=0
    )
    
    # ===== Segmentation Metrics =====
    seg_accuracy = accuracy_score(all_seg_labels, all_seg_preds)
    
    # Per-class IoU
    iou_per_class = (seg_intersection / (seg_union + 1e-10)).cpu().numpy()
    mean_iou = iou_per_class.mean()
    
    # Pixel-wise metrics (treat as multi-class classification)
    seg_precision_macro = precision_score(all_seg_labels, all_seg_preds, average='macro', zero_division=0)
    seg_recall_macro = recall_score(all_seg_labels, all_seg_preds, average='macro', zero_division=0)
    seg_f1_macro = f1_score(all_seg_labels, all_seg_preds, average='macro', zero_division=0)
    
    seg_cm = confusion_matrix(all_seg_labels, all_seg_preds)
    
    results = {
        'classification': {
            'accuracy': clf_accuracy * 100,
            'precision_macro': clf_precision_macro * 100,
            'recall_macro': clf_recall_macro * 100,
            'f1_macro': clf_f1_macro * 100,
            'precision_weighted': clf_precision_weighted * 100,
            'recall_weighted': clf_recall_weighted * 100,
            'f1_weighted': clf_f1_weighted * 100,
            'confusion_matrix': clf_cm,
            'classification_report': clf_report,
            'predictions': all_clf_preds,
            'labels': all_clf_labels
        },
        'segmentation': {
            'pixel_accuracy': seg_accuracy * 100,
            'mean_iou': mean_iou * 100,
            'iou_per_class': iou_per_class * 100,
            'precision_macro': seg_precision_macro * 100,
            'recall_macro': seg_recall_macro * 100,
            'f1_macro': seg_f1_macro * 100,
            'confusion_matrix': seg_cm,
            'predictions': all_seg_preds,
            'labels': all_seg_labels
        }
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


def visualize_segmentation_results(model, test_dataset, device, save_dir, num_samples=5, num_seg_classes=19):
    """
    Visualize segmentation results on random test samples
    
    Args:
        model: The segmentation model
        test_dataset: Test dataset
        device: Device to run on
        save_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        num_seg_classes: Number of segmentation classes
    """
    model.eval()
    
    # Create color map for segmentation classes
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_seg_classes, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Background is black
    
    # Select random samples
    indices = random.sample(range(len(test_dataset)), min(num_samples, len(test_dataset)))
    
    print(f"\nGenerating segmentation visualizations for {len(indices)} samples...")
    
    for idx, sample_idx in enumerate(indices):
        try:
            # Get sample
            if hasattr(test_dataset, 'transform'):
                # If dataset has transform attribute, get raw data
                img, seg_label, clf_label = test_dataset.dataset[sample_idx]
                # Apply transform
                img_tensor = test_dataset.transform(img).unsqueeze(0).to(device)
            else:
                img_tensor, seg_label, clf_label = test_dataset[sample_idx]
                img_tensor = img_tensor.unsqueeze(0).to(device)
                # Get original image for visualization
                img = test_dataset.dataset.imgs[sample_idx][0]
                img = Image.open(img).convert('RGB')
            
            # Get predictions
            with torch.no_grad():
                seg_logits, clf_logits = model(img_tensor)
                seg_pred = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy()
            
            # Convert label to numpy if needed
            if isinstance(seg_label, torch.Tensor):
                seg_label = seg_label.cpu().numpy()
            elif isinstance(seg_label, Image.Image):
                seg_label = np.array(seg_label)
            
            # Create visualization
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            # Original image
            axes[0].imshow(img)
            axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
            axes[0].axis('off')
            
            # Ground truth segmentation (colored)
            seg_label_colored = colors[seg_label]
            axes[1].imshow(seg_label_colored)
            axes[1].set_title('Ground Truth Segmentation', fontsize=12, fontweight='bold')
            axes[1].axis('off')
            
            # Predicted segmentation (colored)
            seg_pred_colored = colors[seg_pred]
            axes[2].imshow(seg_pred_colored)
            axes[2].set_title('Predicted Segmentation', fontsize=12, fontweight='bold')
            axes[2].axis('off')
            
            # Overlay: prediction on original image with transparency
            axes[3].imshow(img)
            axes[3].imshow(seg_pred_colored, alpha=0.5)
            axes[3].set_title('Prediction Overlay', fontsize=12, fontweight='bold')
            axes[3].axis('off')
            
            plt.tight_layout()
            save_path = Path(save_dir) / f"segmentation_sample_{idx+1}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"  Sample {idx+1}/{len(indices)} saved to {save_path}")
            
        except Exception as e:
            print(f"  Warning: Could not visualize sample {sample_idx}: {str(e)}")
            continue
    
    # Create class color legend
    fig, ax = plt.subplots(figsize=(10, max(6, num_seg_classes * 0.3)))
    
    # Create color patches
    for i in range(num_seg_classes):
        color_patch = colors[i] / 255.0  # Normalize to [0, 1]
        ax.barh(i, 1, color=color_patch, edgecolor='black', linewidth=0.5)
        ax.text(1.05, i, f'Class {i}', va='center', fontsize=10)
    
    ax.set_xlim(0, 1.5)
    ax.set_ylim(-0.5, num_seg_classes - 0.5)
    ax.set_yticks(range(num_seg_classes))
    ax.set_yticklabels([f'{i}' for i in range(num_seg_classes)])
    ax.set_xlabel('')
    ax.set_ylabel('Class ID', fontsize=12)
    ax.set_title('Segmentation Class Color Map', fontsize=14, fontweight='bold')
    ax.set_xticks([])
    ax.invert_yaxis()
    
    plt.tight_layout()
    legend_path = Path(save_dir) / "segmentation_color_legend.png"
    plt.savefig(legend_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Color legend saved to {legend_path}")
    print("Segmentation visualizations complete!\n")


def plot_metrics_comparison(all_results, save_path):
    """Create a comparison plot of metrics across all models"""
    model_names = list(all_results.keys())
    
    # For baseline models
    baseline_models = [name for name in model_names if all_results[name]['type'] == 'baseline']
    
    if baseline_models:
        metrics_to_plot = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for idx, metric in enumerate(metrics_to_plot):
            values = [all_results[name]['metrics'][metric] for name in baseline_models]
            
            axes[idx].bar(range(len(baseline_models)), values, color='steelblue', alpha=0.7)
            axes[idx].set_xticks(range(len(baseline_models)))
            axes[idx].set_xticklabels(baseline_models, rotation=45, ha='right')
            axes[idx].set_ylabel('Score (%)')
            axes[idx].set_title(f'{metric.replace("_", " ").title()}')
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for i, v in enumerate(values):
                axes[idx].text(i, v + 1, f'{v:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Metrics comparison plot saved to {save_path}")


def save_metrics_to_json(metrics, save_path):
    """Save metrics to JSON file (excluding non-serializable objects)"""
    serializable_metrics = {}
    
    for key, value in metrics.items():
        if key in ['confusion_matrix', 'predictions', 'labels', 'probabilities']:
            # Convert numpy arrays to lists
            if isinstance(value, np.ndarray):
                serializable_metrics[key] = value.tolist()
        elif key == 'classification_report':
            # Keep as string
            serializable_metrics[key] = value
        elif isinstance(value, np.ndarray):
            serializable_metrics[key] = value.tolist()
        else:
            serializable_metrics[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)
    
    print(f"Metrics saved to {save_path}")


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


def print_seg_class_metrics(results, model_name="Segmentation + Classification Model"):
    """Print metrics for segmentation + classification model"""
    print("\n" + "="*70)
    print(f"{model_name} - Test Set Evaluation Results")
    print("="*70)
    
    # Classification metrics
    clf = results['classification']
    print(f"\n{'─'*70}")
    print(f"Task: Classification")
    print(f"{'─'*70}")
    print(f"  Accuracy:           {clf['accuracy']:.2f}%")
    print(f"  Precision (Macro):  {clf['precision_macro']:.2f}%")
    print(f"  Recall (Macro):     {clf['recall_macro']:.2f}%")
    print(f"  F1-Score (Macro):   {clf['f1_macro']:.2f}%")
    print(f"  Precision (Wtd):    {clf['precision_weighted']:.2f}%")
    print(f"  Recall (Wtd):       {clf['recall_weighted']:.2f}%")
    print(f"  F1-Score (Wtd):     {clf['f1_weighted']:.2f}%")
    
    # Segmentation metrics
    seg = results['segmentation']
    print(f"\n{'─'*70}")
    print(f"Task: Segmentation")
    print(f"{'─'*70}")
    print(f"  Pixel Accuracy:     {seg['pixel_accuracy']:.2f}%")
    print(f"  Mean IoU:           {seg['mean_iou']:.2f}%")
    print(f"  Precision (Macro):  {seg['precision_macro']:.2f}%")
    print(f"  Recall (Macro):     {seg['recall_macro']:.2f}%")
    print(f"  F1-Score (Macro):   {seg['f1_macro']:.2f}%")
    
    # Top/Bottom classes by IoU
    iou_per_class = seg['iou_per_class']
    sorted_indices = np.argsort(iou_per_class)
    
    print(f"\n  Top 5 Classes by IoU:")
    for idx in sorted_indices[-5:][::-1]:
        print(f"    Class {idx:2d}: {iou_per_class[idx]:.2f}%")
    
    print(f"\n  Bottom 5 Classes by IoU:")
    for idx in sorted_indices[:5]:
        print(f"    Class {idx:2d}: {iou_per_class[idx]:.2f}%")
    
    print("\n" + "="*70)
    print("\nDetailed Classification Report:")
    print("="*70)
    print(clf['classification_report'])
    print("="*70 + "\n")


def evaluate_single_model(model_config, data_dir, device, batch_size=128):
    """
    Evaluate a single model based on its configuration.
    
    Args:
        model_config: Dictionary containing model configuration
        data_dir: Path to dataset directory
        device: Device to run evaluation on
        batch_size: Batch size for evaluation
    
    Returns:
        Dictionary containing evaluation results
    """
    model_name = model_config['name']
    model_type = model_config['type']
    model_path = model_config['model_path']
    
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print(f"Type: {model_type}")
    print(f"Path: {model_path}")
    print(f"{'='*70}")
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = torch.load(model_path, map_location=device, weights_only=False)
    model = model.to(device)
    model.eval()
    
    test_dir = f"{data_dir}/test"
    
    if model_type == "baseline":
        num_classes = model_config.get('num_classes', 100)
        
        # Get transforms and dataset
        test_dataset = datasets.ImageFolder(
            root=test_dir, 
            transform=Model().get_validation_transforms()
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluate
        metrics = evaluate_model(
            model, test_loader, device, num_classes, 
            class_names=test_dataset.classes
        )
        
        # Print results
        print_metrics(metrics, model_name)
        
        return {
            'type': 'baseline',
            'metrics': metrics,
            'class_names': test_dataset.classes
        }
        
    elif model_type == "multitask":
        num_env_classes = model_config.get('num_env_classes', 5)
        num_obj_classes = model_config.get('num_obj_classes', 5)
        num_type_classes = model_config.get('num_type_classes', 2)
        num_fused_classes = model_config.get('num_fused_classes', 100)
        
        # Get transforms and dataset
        transform = Model().get_validation_transforms()
        base_test_dataset = datasets.ImageFolder(root=test_dir)
        test_dataset = MultiTaskDataset(base_test_dataset, transform)
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluate
        task_info = {
            'env': num_env_classes,
            'obj': num_obj_classes,
            'type': num_type_classes,
            'fused': num_fused_classes
        }
        
        results = evaluate_multitask_model(model, test_loader, device, task_info)
        
        # Print results
        print_multitask_metrics(results, model_name)
        
        return {
            'type': 'multitask',
            'metrics': results,
            'task_info': task_info
        }
    
    elif model_type == "seg_class":
        num_seg_classes = model_config.get('num_seg_classes', 19)
        num_clf_classes = model_config.get('num_clf_classes', 100)
        load_state_dict = model_config.get('load_state_dict', False)
        
        # If loading state_dict, we need to initialize the model first
        if load_state_dict:
            print("Loading model architecture and state_dict separately...")
            # Get model configuration parameters
            pretrained = model_config.get('pretrained', True)
            shared_hidden_dim = model_config.get('shared_hidden_dim', 512)
            classification_hidden_dim = model_config.get('classification_hidden_dim', 256)
            decoder_channels = model_config.get('decoder_channels', [512, 256, 128, 64, 32])
            dropout = model_config.get('dropout', 0.3)
            
            # Import and initialize the model
            try:
                from libs.multitask_seg_class_model import MultiTask_Seg_Class
                model = MultiTask_Seg_Class(
                    pretrained=pretrained,
                    num_seg_classes=num_seg_classes,
                    num_clf_classes=num_clf_classes,
                    shared_hidden_dim=shared_hidden_dim,
                    classification_hidden_dim=classification_hidden_dim,
                    decoder_channels=decoder_channels,
                    dropout=dropout
                )
            except ImportError:
                print("Error: Could not import MultiTask_Seg_Class from libs.multitask_seg_class_model")
                print("Make sure the model class is available in your libs folder")
                raise
            
            # Load state dict
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
            model = model.to(device)
            model.eval()
            print("Model loaded successfully from state_dict")
        # else: model is already loaded above (full model)
        
        # Get transforms and dataset
        transform = model.get_validation_transforms()
        
        # Assuming SegClassDataset exists in libs
        base_test_dataset = datasets.ImageFolder(root=test_dir)
        try:
            test_dataset = SegClassDataset(base_test_dataset, transform)
        except:
            print("Warning: SegClassDataset not found in libs, using placeholder")
            # Create a simple wrapper if SegClassDataset doesn't exist
            class SimpleSegClassDataset:
                def __init__(self, base_dataset, transform):
                    self.dataset = base_dataset
                    self.transform = transform
                    
                def __len__(self):
                    return len(self.dataset)
                
                def __getitem__(self, idx):
                    img, clf_label = self.dataset[idx]
                    # Create dummy segmentation label (you'll need real labels)
                    seg_label = torch.zeros((224, 224), dtype=torch.long)
                    if self.transform:
                        img = self.transform(img)
                    return img, seg_label, clf_label
            
            test_dataset = SimpleSegClassDataset(base_test_dataset, transform)
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluate
        results = evaluate_seg_class_model(
            model, test_loader, device, 
            num_seg_classes, num_clf_classes,
            class_names=base_test_dataset.classes
        )
        
        # Print results
        print_seg_class_metrics(results, model_name)
        
        return {
            'type': 'seg_class',
            'metrics': results,
            'num_seg_classes': num_seg_classes,
            'num_clf_classes': num_clf_classes,
            'test_dataset': test_dataset,
            'model': model  # Store model for visualization
        }
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def batch_evaluate(config_path, output_dir, data_dir="exam_dataset", batch_size=128):
    """
    Batch evaluate multiple models from a JSON configuration file.
    
    Args:
        config_path: Path to JSON configuration file
        output_dir: Directory to save all outputs
        data_dir: Path to dataset directory
        batch_size: Batch size for evaluation
    """
    # Load configuration
    print(f"Loading configuration from {config_path}...")
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    models = config.get('models', [])
    
    if not models:
        print("No models found in configuration file!")
        return
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create timestamped subdirectory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_output_dir = output_path / f"batch_eval_{timestamp}"
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nResults will be saved to: {batch_output_dir}")
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Evaluate each model
    all_results = {}
    
    for idx, model_config in enumerate(models, 1):
        print(f"\n{'#'*70}")
        print(f"Model {idx}/{len(models)}")
        print(f"{'#'*70}")
        
        try:
            model_name = model_config['name']
            
            # Create subdirectory for this model
            model_output_dir = batch_output_dir / model_name.replace(" ", "_")
            model_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Evaluate model
            results = evaluate_single_model(model_config, data_dir, device, batch_size)
            all_results[model_name] = results
            
            # Save visualizations and metrics
            if results['type'] == 'baseline':
                # Save confusion matrix
                plot_confusion_matrix(
                    results['metrics']['confusion_matrix'],
                    results['class_names'],
                    str(model_output_dir / "confusion_matrix.png"),
                    f"{model_name} - Confusion Matrix"
                )
                
                # Save metrics to JSON
                save_metrics_to_json(
                    results['metrics'],
                    str(model_output_dir / "metrics.json")
                )
                
            elif results['type'] == 'multitask':
                # Save confusion matrices for each task
                task_names = {
                    'env': 'Environment',
                    'obj': 'Object',
                    'type': 'Type',
                    'fused': 'Fused'
                }
                
                for task, task_name in task_names.items():
                    cm = results['metrics'][task]['confusion_matrix']
                    num_classes = results['task_info'][task]
                    class_names = [f"C{i}" for i in range(num_classes)]
                    
                    plot_confusion_matrix(
                        cm,
                        class_names,
                        str(model_output_dir / f"confusion_matrix_{task}.png"),
                        f"{model_name} - {task_name} Task"
                    )
                
                # Save metrics to JSON for each task
                for task in task_names.keys():
                    save_metrics_to_json(
                        results['metrics'][task],
                        str(model_output_dir / f"metrics_{task}.json")
                    )
            
            elif results['type'] == 'seg_class':
                # Save confusion matrix for classification
                plot_confusion_matrix(
                    results['metrics']['classification']['confusion_matrix'],
                    [f"C{i}" for i in range(results['num_clf_classes'])],
                    str(model_output_dir / "confusion_matrix_classification.png"),
                    f"{model_name} - Classification"
                )
                
                # Save confusion matrix for segmentation (may be large)
                if results['num_seg_classes'] <= 50:  # Only if not too many classes
                    plot_confusion_matrix(
                        results['metrics']['segmentation']['confusion_matrix'],
                        [f"S{i}" for i in range(results['num_seg_classes'])],
                        str(model_output_dir / "confusion_matrix_segmentation.png"),
                        f"{model_name} - Segmentation"
                    )
                
                # Create IoU bar plot
                iou_per_class = results['metrics']['segmentation']['iou_per_class']
                plt.figure(figsize=(12, max(6, results['num_seg_classes'] * 0.3)))
                y_pos = np.arange(results['num_seg_classes'])
                plt.barh(y_pos, iou_per_class, color='steelblue', alpha=0.7)
                plt.xlabel('IoU (%)', fontsize=12)
                plt.ylabel('Class ID', fontsize=12)
                plt.title(f'{model_name} - Per-Class IoU', fontsize=14, fontweight='bold')
                plt.yticks(y_pos, [f'C{i}' for i in range(results['num_seg_classes'])])
                plt.axvline(x=results['metrics']['segmentation']['mean_iou'], 
                           color='red', linestyle='--', linewidth=2, label=f"Mean IoU: {results['metrics']['segmentation']['mean_iou']:.2f}%")
                plt.legend()
                plt.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                plt.savefig(str(model_output_dir / "iou_per_class.png"), dpi=300, bbox_inches='tight')
                plt.close()
                
                # Save metrics to JSON
                save_metrics_to_json(
                    results['metrics']['classification'],
                    str(model_output_dir / "metrics_classification.json")
                )
                save_metrics_to_json(
                    results['metrics']['segmentation'],
                    str(model_output_dir / "metrics_segmentation.json")
                )
                
                # Generate segmentation visualizations
                print(f"\nGenerating segmentation visualizations...")
                # Use the model stored in results instead of reloading
                visualize_segmentation_results(
                    results['model'],
                    results['test_dataset'],
                    device,
                    str(model_output_dir),
                    num_samples=model_config.get('num_viz_samples', 5),
                    num_seg_classes=results['num_seg_classes']
                )
            
            print(f"\n✓ {model_name} evaluation complete!")
            print(f"  Results saved to: {model_output_dir}")
            
        except Exception as e:
            print(f"\n✗ Error evaluating {model_config.get('name', 'Unknown')}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create comparison plots if we have baseline models
    baseline_models = [name for name, res in all_results.items() if res['type'] == 'baseline']
    if len(baseline_models) > 1:
        print(f"\nCreating comparison plots...")
        plot_metrics_comparison(
            all_results,
            str(batch_output_dir / "metrics_comparison.png")
        )
    
    # Create summary report
    summary_path = batch_output_dir / "summary_report.txt"
    with open(summary_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("BATCH EVALUATION SUMMARY REPORT\n")
        f.write("="*70 + "\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Total models evaluated: {len(all_results)}\n")
        f.write("="*70 + "\n\n")
        
        for model_name, results in all_results.items():
            f.write(f"\n{'─'*70}\n")
            f.write(f"Model: {model_name}\n")
            f.write(f"{'─'*70}\n")
            
            if results['type'] == 'baseline':
                metrics = results['metrics']
                f.write(f"Accuracy:           {metrics['accuracy']:.2f}%\n")
                f.write(f"Precision (Macro):  {metrics['precision_macro']:.2f}%\n")
                f.write(f"Recall (Macro):     {metrics['recall_macro']:.2f}%\n")
                f.write(f"F1-Score (Macro):   {metrics['f1_macro']:.2f}%\n")
                
            elif results['type'] == 'multitask':
                for task in ['env', 'obj', 'type', 'fused']:
                    metrics = results['metrics'][task]
                    f.write(f"\n  Task: {task}\n")
                    f.write(f"    Accuracy:           {metrics['accuracy']:.2f}%\n")
                    f.write(f"    Precision (Macro):  {metrics['precision_macro']:.2f}%\n")
                    f.write(f"    Recall (Macro):     {metrics['recall_macro']:.2f}%\n")
                    f.write(f"    F1-Score (Macro):   {metrics['f1_macro']:.2f}%\n")
            
            elif results['type'] == 'seg_class':
                clf_metrics = results['metrics']['classification']
                seg_metrics = results['metrics']['segmentation']
                
                f.write(f"\n  Classification Task:\n")
                f.write(f"    Accuracy:           {clf_metrics['accuracy']:.2f}%\n")
                f.write(f"    Precision (Macro):  {clf_metrics['precision_macro']:.2f}%\n")
                f.write(f"    Recall (Macro):     {clf_metrics['recall_macro']:.2f}%\n")
                f.write(f"    F1-Score (Macro):   {clf_metrics['f1_macro']:.2f}%\n")
                
                f.write(f"\n  Segmentation Task:\n")
                f.write(f"    Pixel Accuracy:     {seg_metrics['pixel_accuracy']:.2f}%\n")
                f.write(f"    Mean IoU:           {seg_metrics['mean_iou']:.2f}%\n")
                f.write(f"    Precision (Macro):  {seg_metrics['precision_macro']:.2f}%\n")
                f.write(f"    Recall (Macro):     {seg_metrics['recall_macro']:.2f}%\n")
                f.write(f"    F1-Score (Macro):   {seg_metrics['f1_macro']:.2f}%\n")
    
    print(f"\n{'='*70}")
    print("BATCH EVALUATION COMPLETE!")
    print(f"{'='*70}")
    print(f"Total models evaluated: {len(all_results)}")
    print(f"All results saved to: {batch_output_dir}")
    print(f"Summary report: {summary_path}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description='Batch evaluation of multiple models')
    parser.add_argument('--config', type=str, default='eval_config.json',
                        help='Path to JSON configuration file')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--data-dir', type=str, default='exam_dataset',
                        help='Path to dataset directory')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for evaluation')
    
    args = parser.parse_args()
    
    # Check if config file exists
    if not os.path.exists(args.config):
        print(f"Error: Configuration file '{args.config}' not found!")
        print("\nPlease create a configuration file with the following format:")
        print("""
{
    "models": [
        {
            "name": "Baseline MobileNetV2",
            "type": "baseline",
            "model_path": "Models/mobilenet_v2_cont_ddp_best_full.pth",
            "num_classes": 100
        },
        {
            "name": "Multi-Task Model",
            "type": "multitask",
            "model_path": "Models/multitask_model_lw_best_full.pth",
            "num_env_classes": 5,
            "num_obj_classes": 5,
            "num_type_classes": 2,
            "num_fused_classes": 100
        }
    ]
}
        """)
        return
    
    # Run batch evaluation
    batch_evaluate(
        config_path=args.config,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()