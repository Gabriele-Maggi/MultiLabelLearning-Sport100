from libs import *
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Class label mappings per head
HEAD_LABELS = {
    'env': {
        'title': 'Environment (Surface)',
        'classes': ['Solid', 'Water', 'Frozen', 'Air']
    },
    'type': {
        'title': 'Format (Objective)',
        'classes': ['Race / Measure', 'Artistic / Judged', 'Duel / Match', 'Team Invasion']
    },
    'obj': {
        'title': 'Interface (Primary Gear)',
        'classes': ['Body Only', 'Direct Object', 'Tool / Implement', 'Vehicle / Mount']
    },
    'fused': {
        'title': 'Fused',
        'classes': None  # No fixed mapping for fused head
    },
}


def get_predictions(model, input_tensor):
    """Run a forward pass and return predicted class indices for each head."""
    with torch.no_grad():
        outputs = model(input_tensor)
    
    preds = {}
    # outputs is expected to be a dict like {'env': tensor, 'type': tensor, 'obj': tensor, 'fused': tensor}
    # Adjust this block if your model returns a list or tuple instead
    if isinstance(outputs, dict):
        for task, logits in outputs.items():
            preds[task] = int(logits.argmax(dim=1).item())
    elif isinstance(outputs, (list, tuple)):
        task_keys = ['env', 'type', 'obj', 'fused']
        for i, logits in enumerate(outputs):
            if i < len(task_keys):
                preds[task_keys[i]] = int(logits.argmax(dim=1).item())
    return preds


def get_pred_label(task, pred_idx):
    """Resolve a predicted index to a human-readable class name."""
    info = HEAD_LABELS.get(task, {})
    classes = info.get('classes')
    if classes and pred_idx < len(classes):
        return classes[pred_idx]
    return f'Class {pred_idx}'


def visualize_gradcam(model, image_path, task_name='fused', target_class_id=None):
    model.eval()
    # Wrap the model
    wrapper_model = MultiTaskWrapper(model, task_name=task_name)

    # Find target layer
    try:
        if hasattr(model.backbone, 'layer4'):
            target_layers = [model.backbone.layer4[-1]]
        elif hasattr(model.backbone, 'features'):
            target_layers = [model.backbone.features[-1]]
        else:
            target_layers = [model.backbone[-1]]
    except Exception as e:
        print(f"Error finding target layer: {e}")
        return None

    # Load and preprocess image
    rgb_img = cv2.imread(image_path, 1)[:, :, ::-1]
    rgb_img = np.float32(rgb_img) / 255
    rgb_img = cv2.resize(rgb_img, (224, 224))
    input_tensor = preprocess_image(
        rgb_img,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    # Generate GradCAM
    cam = GradCAM(model=wrapper_model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class_id)] if target_class_id is not None else None
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]

    # Overlay
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    return visualization


def load_model(checkpoint_path):
    model = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.eval()
    return model


if __name__ == "__main__":
    model = load_model("./Models/FINAL-SCLR-multitask_model_attention_6_prep_best_full.pth")

    test_images = [
        'exam_dataset/test/rugby/1.jpg',
        'exam_dataset/test/basketball/2.jpg',
        'exam_dataset/test/steer wrestling/3.jpg',
        'exam_dataset/test/trapeze/4.jpg',
    ]

    tasks_tit = ['Environment', 'Format', 'Interface', 'Fused']
    tasks     = ['env',         'type',   'obj',        'fused']

    for img_path in test_images:
        if not Path(img_path).exists():
            continue

        # ── Run inference once to get all head predictions ──────────────────
        rgb_img = cv2.imread(img_path, 1)[:, :, ::-1]
        rgb_img_resized = np.float32(cv2.resize(rgb_img, (224, 224))) / 255
        input_tensor = preprocess_image(
            rgb_img_resized,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        predictions = get_predictions(model, input_tensor)

        # ── Plot ─────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, len(tasks), figsize=(15, 4))
        fig.suptitle(f'GradCAM: {Path(img_path).name}', fontsize=13, fontweight='bold')

        for idx, task in enumerate(tasks):
            vis = visualize_gradcam(model, img_path, task_name=task)

            if vis is not None:
                axes[idx].imshow(vis)
                axes[idx].axis('off')

            # Build title: head name + predicted class
            pred_idx   = predictions.get(task, None)
            head_info  = HEAD_LABELS.get(task, {})
            head_title = head_info.get('title', tasks_tit[idx])

            if pred_idx is not None:
                pred_label = get_pred_label(task, pred_idx)
                axes[idx].set_title(
                    f'{head_title}\n→ {pred_label}',
                    fontsize=9, pad=4
                )
            else:
                axes[idx].set_title(head_title, fontsize=9, pad=4)

        plt.tight_layout()
        plt.savefig(
            f'./Visualization/gradcam_2_{Path(img_path).stem}.png',
            dpi=150, bbox_inches='tight'
        )
        plt.close(fig)