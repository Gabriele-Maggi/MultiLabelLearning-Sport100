# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from collections import defaultdict
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from libs import *


def evaluate_on_testset(model, test_dir, device, batch_size=128, is_multitask=False, is_seg_class=False):
    """Evaluate model on a test directory – returns accuracy only."""
    model.eval()
    transform = Model().get_validation_transforms()

    if is_seg_class:
        base_dataset = datasets.ImageFolder(root=test_dir)
        test_dataset = SegmentationDataset(base_dataset, transform)
    elif is_multitask:
        base_dataset = datasets.ImageFolder(root=test_dir)
        test_dataset = MultiTaskDataset(base_dataset, transform)
    else:
        test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            if is_seg_class:
                images, _, labels = batch
            elif is_multitask:
                images, _, _, _, labels = batch
            else:
                images, labels = batch

            images, labels = images.to(device), labels.to(device)

            if is_seg_class:
                _, outputs = model(images)
            elif is_multitask:
                _, _, _, outputs = model(images)
            else:
                outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return accuracy_score(all_labels, all_preds) * 100


def evaluate_with_class_stats(
    model, test_dir, device, batch_size=128,
    is_multitask=False, is_seg_class=False
):
    """
    Like evaluate_on_testset but also returns:
      - class_correct  : {class_idx: count_of_correct_predictions}
      - class_total    : {class_idx: total_samples_for_class}
      - misclf_samples : {(true_idx, pred_idx): [PIL images]}  – up to 1 sample kept
      - correct_samples: {class_idx: PIL image}                – 1 correct sample per class
      - class_names    : list[str]
    """
    model.eval()
    transform = Model().get_validation_transforms()

    # ── Build dataset (raw PIL for sample images) ───────────────────────────
    if is_seg_class:
        base_dataset = datasets.ImageFolder(root=test_dir)
        test_dataset = SegmentationDataset(base_dataset, transform)
    elif is_multitask:
        base_dataset = datasets.ImageFolder(root=test_dir)
        test_dataset = MultiTaskDataset(base_dataset, transform)
    else:
        base_dataset = datasets.ImageFolder(root=test_dir, transform=transform)
        test_dataset = base_dataset

    # Always keep a plain ImageFolder so we can look up class names & PIL imgs
    plain_dataset = datasets.ImageFolder(root=test_dir)
    class_names   = plain_dataset.classes

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    all_preds, all_labels = [], []
    class_correct   = defaultdict(int)
    class_total     = defaultdict(int)
    # confusion_counts[true_cls][pred_cls] = number of times true was predicted as pred (wrong only)
    confusion_counts = defaultdict(lambda: defaultdict(int))

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Class-level eval", leave=False):
            if is_seg_class:
                images, _, labels = batch
            elif is_multitask:
                images, _, _, _, labels = batch
            else:
                images, labels = batch

            images, labels = images.to(device), labels.to(device)

            if is_seg_class:
                _, outputs = model(images)
            elif is_multitask:
                _, _, _, outputs = model(images)
            else:
                outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            preds_np  = predicted.cpu().numpy()
            labels_np = labels.cpu().numpy()

            all_preds.extend(preds_np)
            all_labels.extend(labels_np)

            for true, pred in zip(labels_np, preds_np):
                true, pred = int(true), int(pred)
                class_total[true] += 1
                if true == pred:
                    class_correct[true] += 1
                else:
                    # count wrong predictions to find the most common confusion
                    confusion_counts[true][pred] += 1

    # ── Find best/worst class ────────────────────────────────────────────────
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Per-class accuracy
    class_acc = {
        c: (class_correct[c] / class_total[c] * 100) if class_total[c] > 0 else 0.0
        for c in class_total
    }

    # For each class: which wrong class does the model predict most often?
    # most_confused_with[true_cls] = (most_common_wrong_pred_idx, confusion_rate_pct)
    most_confused_with = {}
    for true_cls, wrong_preds in confusion_counts.items():
        if wrong_preds:
            top_wrong_pred = max(wrong_preds, key=wrong_preds.get)
            confusion_rate = wrong_preds[top_wrong_pred] / class_total[true_cls] * 100
            most_confused_with[true_cls] = (top_wrong_pred, confusion_rate)
        else:
            most_confused_with[true_cls] = (None, 0.0)

    most_correct_idx   = max(class_acc, key=class_acc.get)
    most_incorrect_idx = min(class_acc, key=class_acc.get)

    # Worst-6 classes (for the negative image grid)
    sorted_classes = sorted(class_acc.items(), key=lambda x: x[1])
    worst_6_idxs   = [idx for idx, _ in sorted_classes[:6]]

    # ── Retrieve sample images ───────────────────────────────────────────────
    raw_transform = transforms.Compose([transforms.Resize((224, 224))])
    plain_raw     = datasets.ImageFolder(root=test_dir, transform=raw_transform)

    correct_sample_img = None   # one correct image for the best class

    # One misclassified sample per worst class: {true_cls: {"img": PIL, "pred_idx": int}}
    worst_class_samples = {idx: None for idx in worst_6_idxs}
    incorrect_sample_img = None   # kept for compat (from worst class)
    incorrect_pred_name  = None

    for global_idx, (true_label, pred_label) in enumerate(zip(all_labels, all_preds)):
        true_label = int(true_label)
        pred_label = int(pred_label)

        # Best-class correct sample
        if correct_sample_img is None and true_label == most_correct_idx and pred_label == true_label:
            correct_sample_img = plain_raw[global_idx][0]

        # Per-worst-class misclassified samples
        if true_label in worst_class_samples and worst_class_samples[true_label] is None:
            if pred_label != true_label:
                worst_class_samples[true_label] = {
                    "img"     : plain_raw[global_idx][0],
                    "pred_idx": pred_label,
                }
                if true_label == most_incorrect_idx and incorrect_sample_img is None:
                    incorrect_sample_img = worst_class_samples[true_label]["img"]
                    incorrect_pred_name  = class_names[pred_label]

        # Stop once everything is collected
        if (correct_sample_img is not None
                and all(v is not None for v in worst_class_samples.values())):
            break

    # Ordered list (worst-first) for easy iteration in the plot
    worst_samples_list = [worst_class_samples[idx] for idx in worst_6_idxs]

    stats = {
        "class_acc"           : class_acc,
        "class_names"         : class_names,
        "most_correct_idx"    : most_correct_idx,
        "most_incorrect_idx"  : most_incorrect_idx,
        "most_confused_with"  : most_confused_with,
        "correct_sample_img"  : correct_sample_img,
        "incorrect_sample_img": incorrect_sample_img,
        "incorrect_pred_name" : incorrect_pred_name,
        "worst_samples_list"  : worst_samples_list,   # list[dict|None], len<=6, worst first
        "worst_6_idxs"        : worst_6_idxs,
        "overall_accuracy"    : accuracy_score(all_labels, all_preds) * 100,
    }
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# Result collection
# ──────────────────────────────────────────────────────────────────────────────

def collect_all_results(
    models_dir, test_dir, test_degradato_dir, device, batch_size=128
):
    """Collect results for all models on clean and degraded test sets."""

    results = {"models": [], "clean_accuracy": [], "degraded_accuracy": []}

    models_config = [
        {
            "name": "Baseline",
            "path": f"{models_dir}/mobilenet_v2_baseline_full.pth",
            "is_multitask": False,
            "attention": False,
            "is_seg_class": False,
        },
        {
            "name": "Multi-Label 3+1 Classifier Head",
            "path": f"{models_dir}/FINAL-SCLR-multitask_model_four-heads-Final_prep_best_full.pth",
            "is_multitask": True,
            "attention": False,
            "is_seg_class": False,
        },
        {
            "name": "Multi-Label Attention preprocessing",
            "path": f"{models_dir}/FINAL-RES-SCLR-multitask_model_attention_6_preprocessing_pipe__best_full.pth",
            "is_multitask": True,
            "attention": True,
            "is_seg_class": False,
        },
        # {
        #     "name": "Multi-Label Attention preprocessing",
        #     "path": f"{models_dir}/FINAL-SCLR-multitask_model_attention_6_prep_best_full.pth",
        #     "is_multitask": True,
        #     "attention": True,
        #     "is_seg_class": False,
        # },
        # {
        #     "name": "Multi-Label Attention w/pre-processing",
        #     "path": f"{models_dir}/FINAL-SCLR-multitask_model_attention_6_preprocessing_pipe__best_full.pth",
        #     "is_multitask": True,
        #     "attention": True,
        #     "is_seg_class": False,
        # },
        {
            "name": "Seg+Class Model",
            "path": f"{models_dir}/FINAL-SIMCLR-seg_class_model_best.pth",
            "is_multitask": False,
            "attention": False,
            "is_seg_class": True,
        },
    ]

    for model_config in models_config:
        print(f"\n{'=' * 70}")
        print(f"Evaluating {model_config['name']} Model")
        print(f"{'=' * 70}")

        results["models"].append(model_config["name"])

        if not os.path.exists(model_config["path"]):
            print(f"Warning: Model file not found: {model_config['path']}")
            results["clean_accuracy"].append(0)
            results["degraded_accuracy"].append(0)
            continue

        try:
            print(f"Loading model from: {model_config['path']}")
            if model_config["is_seg_class"]:
                model = MultiTask_Seg_Class(
                    pretrained=True, num_seg_classes=20, num_clf_classes=100
                )
                state_dict = torch.load(
                    model_config["path"], map_location=device, weights_only=False
                )
                model.load_state_dict(state_dict)
            else:
                model = torch.load(
                    model_config["path"], map_location=device, weights_only=False
                )

            model.to(device)
            model.eval()

            print("  Evaluating on clean test set...")
            clean_acc = evaluate_on_testset(
                model, test_dir, device, batch_size,
                model_config["is_multitask"], model_config["is_seg_class"],
            )
            results["clean_accuracy"].append(clean_acc)
            print(f"  Clean Test Accuracy: {clean_acc:.2f}%")

            print("  Evaluating on degraded test set...")
            degraded_acc = evaluate_on_testset(
                model, test_degradato_dir, device, batch_size,
                model_config["is_multitask"], model_config["is_seg_class"],
            )
            results["degraded_accuracy"].append(degraded_acc)
            print(f"  Degraded Test Accuracy: {degraded_acc:.2f}%")

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"Error loading/evaluating model: {e}")
            results["clean_accuracy"].append(0)
            results["degraded_accuracy"].append(0)

    return results, models_config


# ──────────────────────────────────────────────────────────────────────────────
# Per-model class analysis plots
# ──────────────────────────────────────────────────────────────────────────────

def _style_bad_ax(ax):
    """Apply red border + remove ticks on a misclassified-image axis."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#e74c3c")
        spine.set_linewidth(2.5)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_class_analysis_for_model(
    model, model_name, test_dir, device,
    is_multitask, is_seg_class, save_dir,
    batch_size=128,
):
    """
    For a single model produce a figure:
      Col 0 – worst-10 bar chart  (with ↳ confusion label)
      Col 1 – best-10 bar chart
      Col 2 – 1 correct-class sample (top) + empty filler (bottom)
      Col 3 – 2 × 3 grid of misclassified samples from the 6 worst classes
    """
    print(f"  Running class-level analysis for '{model_name}' …")
    stats = evaluate_with_class_stats(
        model, test_dir, device, batch_size, is_multitask, is_seg_class
    )

    class_acc   = stats["class_acc"]
    class_names = stats["class_names"]
    most_correct_idx   = stats["most_correct_idx"]
    most_incorrect_idx = stats["most_incorrect_idx"]
    worst_6_idxs       = stats["worst_6_idxs"]
    worst_samples_list = stats["worst_samples_list"]   # list[dict|None], len 6

    sorted_classes = sorted(class_acc.items(), key=lambda x: x[1])
    worst_10 = sorted_classes[:10]
    best_10  = sorted_classes[-10:][::-1]

    # ── Figure layout ─────────────────────────────────────────────────────────
    # Outer grid: [worst_bars | best_bars | correct_img | neg_grid]
    fig = plt.figure(figsize=(28, 12))
    fig.suptitle(
        f"Class-Level Analysis — {model_name}",
        fontsize=16, fontweight="bold", y=1.01,
    )

    outer_gs = fig.add_gridspec(
        1, 4,
        width_ratios=[3.2, 3.2, 1.8, 4],
        wspace=0.40,
    )

    ax_worst  = fig.add_subplot(outer_gs[0])
    ax_best   = fig.add_subplot(outer_gs[1])
    ax_img_ok = fig.add_subplot(outer_gs[2])

    # Nested 3-row × 2-col grid inside the rightmost column for negative samples
    neg_gs = outer_gs[3].subgridspec(3, 2, hspace=0.55, wspace=0.15)
    neg_axes = [[fig.add_subplot(neg_gs[r, c]) for c in range(2)] for r in range(3)]

    # ── Worst-10 bar chart ────────────────────────────────────────────────────
    w_names = [class_names[idx] for idx, _ in worst_10]
    w_accs  = [acc for _, acc in worst_10]
    w_idxs  = [idx for idx, _ in worst_10]

    bars = ax_worst.barh(
        range(len(w_names)), w_accs,
        color="#e74c3c", alpha=0.85, edgecolor="black", linewidth=0.8,
    )

    ytick_labels = []
    for cls_idx in w_idxs:
        confused_info = stats["most_confused_with"].get(cls_idx)
        if confused_info and confused_info[0] is not None:
            confused_cls_name = class_names[confused_info[0]]
            confused_pct      = confused_info[1]
            label = f"{class_names[cls_idx]}\n  ↳ {confused_cls_name} ({confused_pct:.0f}%)"
        else:
            label = class_names[cls_idx]
        ytick_labels.append(label)

    ax_worst.set_yticks(range(len(w_names)))
    ax_worst.set_yticklabels(ytick_labels, fontsize=8.5)
    ax_worst.invert_yaxis()
    ax_worst.set_xlabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax_worst.set_title(
        "Most Misclassified Classes (Top 10)\n(↳ most confused with)",
        fontsize=12, fontweight="bold", pad=10, color="#c0392b",
    )
    ax_worst.set_xlim([0, 100])
    ax_worst.grid(axis="x", alpha=0.3)
    for bar, acc in zip(bars, w_accs):
        ax_worst.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{acc:.1f}%", va="center", fontsize=8, fontweight="bold",
        )

    # ── Best-10 bar chart ─────────────────────────────────────────────────────
    b_names = [class_names[idx] for idx, _ in best_10]
    b_accs  = [acc for _, acc in best_10]

    bars2 = ax_best.barh(
        range(len(b_names)), b_accs,
        color="#2ecc71", alpha=0.85, edgecolor="black", linewidth=0.8,
    )
    ax_best.set_yticks(range(len(b_names)))
    ax_best.set_yticklabels(b_names, fontsize=9)
    ax_best.invert_yaxis()
    ax_best.set_xlabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax_best.set_title(
        "Most Correctly Classified Classes (Top 10)",
        fontsize=12, fontweight="bold", pad=10, color="#27ae60",
    )
    ax_best.set_xlim([0, 105])
    ax_best.grid(axis="x", alpha=0.3)
    for bar, acc in zip(bars2, b_accs):
        ax_best.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{acc:.1f}%", va="center", fontsize=8, fontweight="bold",
        )

    # ── Correct-class sample (centre column) ─────────────────────────────────
    ax_img_ok.axis("off")
    if stats["correct_sample_img"] is not None:
        ax_img_ok.imshow(stats["correct_sample_img"])
        true_name = class_names[most_correct_idx]
        acc_val   = class_acc[most_correct_idx]
        ax_img_ok.set_title(
            f"✔ Best class\n{true_name}\nAcc: {acc_val:.1f}%",
            fontsize=9, fontweight="bold", color="#27ae60", pad=6,
        )
        for spine in ax_img_ok.spines.values():
            spine.set_visible(True)
            spine.set_color("#2ecc71")
            spine.set_linewidth(2.5)
        ax_img_ok.set_xticks([])
        ax_img_ok.set_yticks([])
    else:
        ax_img_ok.text(0.5, 0.5, "No sample\navailable",
                       ha="center", va="center", fontsize=9, color="gray")
        ax_img_ok.set_title("Best class sample", fontsize=9, fontweight="bold")

    # ── 2 × 3 grid of negative samples (right column) ────────────────────────
    # Add a shared title for the whole grid using a text annotation on the figure
    # (GridSpec cells don't have a shared title natively)
    right_col_center_x = (outer_gs[3].get_position(fig).x0
                          + outer_gs[3].get_position(fig).x1) / 2
    fig.text(
        right_col_center_x, 1.005,
        "Misclassified Samples — 6 Worst Classes",
        ha="center", va="bottom", fontsize=12,
        fontweight="bold", color="#c0392b",
    )

    for slot_idx, (cls_idx, sample) in enumerate(
        zip(worst_6_idxs, worst_samples_list)
    ):
        row, col = divmod(slot_idx, 2)
        ax = neg_axes[row][col]
        ax.axis("off")

        true_name = class_names[cls_idx]
        acc_val   = class_acc[cls_idx]

        if sample is not None:
            ax.imshow(sample["img"])
            pred_name = class_names[sample["pred_idx"]]
            ax.set_title(
                f"✔ {true_name}  ({acc_val:.0f}%)\n✘ pred: {pred_name}",
                fontsize=7.5, fontweight="bold", color="#c0392b", pad=4,
            )
            _style_bad_ax(ax)
        else:
            ax.set_facecolor("#f9f9f9")
            ax.text(0.5, 0.5, f"{true_name}\n(no sample)",
                    ha="center", va="center", fontsize=7.5, color="gray")
            ax.set_title(f"✔ {true_name}  ({acc_val:.0f}%)",
                         fontsize=7.5, color="#c0392b", pad=4)

    plt.tight_layout()

    # Safe filename
    safe_name = model_name.replace(" ", "_").replace("/", "-").replace("+", "plus")
    save_path = os.path.join(save_dir, f"class_analysis_{safe_name}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def run_class_analysis_all_models(models_config, test_dir, device, save_dir, batch_size=128):
    """
    Loop over every model config, load it, and produce a class-analysis plot
    on the *clean* test set.  The degraded set usually shows similar failure
    modes so one set of plots keeps things readable – pass test_degradato_dir
    instead if you prefer the degraded perspective.
    """
    print(f"\n{'=' * 70}")
    print("Generating per-model class-analysis plots …")
    print(f"{'=' * 70}")

    for model_config in models_config:
        model_name   = model_config["name"]
        model_path   = model_config["path"]
        is_multitask = model_config["is_multitask"]
        is_seg_class = model_config["is_seg_class"]

        print(f"\n[Class Analysis] {model_name}")

        if not os.path.exists(model_path):
            print(f"  ⚠  Model file not found, skipping: {model_path}")
            continue

        try:
            if is_seg_class:
                model = MultiTask_Seg_Class(
                    pretrained=True, num_seg_classes=20, num_clf_classes=100
                )
                state_dict = torch.load(model_path, map_location=device, weights_only=False)
                model.load_state_dict(state_dict)
            else:
                model = torch.load(model_path, map_location=device, weights_only=False)

            model.to(device)
            model.eval()

            plot_class_analysis_for_model(
                model=model,
                model_name=model_name,
                test_dir=test_dir,
                device=device,
                is_multitask=is_multitask,
                is_seg_class=is_seg_class,
                save_dir=save_dir,
                batch_size=batch_size,
            )

            del model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ✗ Error during class analysis for '{model_name}': {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Original comparison plots (unchanged logic, minor style tweaks)
# ──────────────────────────────────────────────────────────────────────────────

def plot_comparison_results(results, save_dir):
    """Create comprehensive visualisation of results across all models."""

    if len(results["models"]) == 0:
        print("No results to plot!")
        return

    sns.set_style("whitegrid")
    plt.rcParams["font.size"] = 11
    plt.rcParams["font.weight"] = "normal"

    colors_models = [
        "#2ecc71", "#1abc9c", "#3498db", "#9b59b6", "#34495e",
        "#95a5a6", "#f1c40f", "#f39c12", "#e74c3c", "#d35400",
    ]

    # ── Side-by-side bars ────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    x_pos = np.arange(len(results["models"]))

    for ax, key, title in [
        (axes[0], "clean_accuracy",    "Clean Test Set"),
        (axes[1], "degraded_accuracy", "Degraded Test Set"),
    ]:
        bars = ax.bar(
            x_pos, results[key],
            color=[colors_models[i % len(colors_models)] for i in range(len(results["models"]))],
            alpha=0.8, edgecolor="black", linewidth=1.5,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_xlabel("Model", fontsize=13, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=13, fontweight="bold")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(results["models"], fontsize=11, rotation=15, ha="right")
        ax.set_ylim([0, 105])
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Model Accuracy Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "comparison_side_by_side.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # ── Robustness line plot ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, model_name in enumerate(results["models"]):
        accs = [results["clean_accuracy"][idx], results["degraded_accuracy"][idx]]
        ax.plot(["Clean", "Degraded"], accs,
                marker="o", markersize=12, linewidth=3,
                label=model_name, color=colors_models[idx % len(colors_models)], alpha=0.8)
        for i, (x_val, y_val) in enumerate(zip(["Clean", "Degraded"], accs)):
            ax.annotate(f"{y_val:.2f}%", xy=(i, y_val),
                        xytext=(10, 0), textcoords="offset points",
                        ha="left", fontsize=10, fontweight="bold",
                        color=colors_models[idx % len(colors_models)])
    ax.set_xlabel("Test Set Type", fontsize=14, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=14, fontweight="bold")
    ax.set_title("Robustness to Degradation", fontsize=16, fontweight="bold", pad=20)
    ax.legend(loc="best", fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])
    plt.tight_layout()
    path = os.path.join(save_dir, "comparison_robustness.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # ── Performance drop bars ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    drops = [results["clean_accuracy"][i] - results["degraded_accuracy"][i]
             for i in range(len(results["models"]))]
    bars = ax.bar(
        x_pos, drops,
        color=[colors_models[i % len(colors_models)] for i in range(len(results["models"]))],
        alpha=0.8, edgecolor="black", linewidth=1.5,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xlabel("Model", fontsize=14, fontweight="bold")
    ax.set_ylabel("Accuracy Drop (%)", fontsize=14, fontweight="bold")
    ax.set_title("Performance Drop: Clean → Degraded", fontsize=16, fontweight="bold", pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(results["models"], fontsize=12, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8)
    plt.tight_layout()
    path = os.path.join(save_dir, "comparison_performance_drop.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    print(f"{'Model':<30} {'Clean':>14} {'Degraded':>18} {'Drop':>10}")
    print("-" * 70)
    for idx, name in enumerate(results["models"]):
        drop = results["clean_accuracy"][idx] - results["degraded_accuracy"][idx]
        print(f"{name:<30} {results['clean_accuracy'][idx]:>13.2f}% "
              f"{results['degraded_accuracy'][idx]:>17.2f}% {drop:>9.2f}%")
    print("=" * 70 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    DATA_DIR           = "exam_dataset"
    TEST_DIR           = f"{DATA_DIR}/test"
    TEST_DEGRADATO_DIR = f"{DATA_DIR}/test_degradato"
    MODELS_DIR         = "Models"
    SAVE_DIR           = "Visualization"
    BATCH_SIZE         = 128
    DEVICE             = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(SAVE_DIR, exist_ok=True)

    print(f"Using device: {DEVICE}")
    print(f"\nStarting comprehensive model evaluation …")
    print(f"Clean test directory    : {TEST_DIR}")
    print(f"Degraded test directory : {TEST_DEGRADATO_DIR}")
    print(f"Models directory        : {MODELS_DIR}")

    if not os.path.exists(TEST_DIR):
        print(f"\nWarning: Test directory not found: {TEST_DIR}")
    if not os.path.exists(TEST_DEGRADATO_DIR):
        print(f"Warning: Degraded test directory not found: {TEST_DEGRADATO_DIR}")

    # ── Standard accuracy comparison ─────────────────────────────────────────
    results, models_config = collect_all_results(
        MODELS_DIR, TEST_DIR, TEST_DEGRADATO_DIR, DEVICE, BATCH_SIZE
    )

    if results["models"]:
        print(f"\n{'=' * 70}")
        print("Generating comparison visualisations …")
        print(f"{'=' * 70}")
        plot_comparison_results(results, SAVE_DIR)

    # ── Per-model class analysis (clean test set) ────────────────────────────
    if os.path.exists(TEST_DIR):
        run_class_analysis_all_models(
            models_config=models_config,
            test_dir=TEST_DIR,
            device=DEVICE,
            save_dir=SAVE_DIR,
            batch_size=BATCH_SIZE,
        )

    print(f"\nAll outputs saved to: {SAVE_DIR}/")
    print("Evaluation complete!")


if __name__ == "__main__":
    main()