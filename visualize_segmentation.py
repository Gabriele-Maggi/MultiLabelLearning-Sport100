from libs import *
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from torchvision import transforms
import random

# ── Class registry ──────────────────────────────────────────────────────────────
CLASS_INFO = {
    0:  ("Background",     [0,   0,   0]),
    1:  ("Person",         [220, 20,  60]),
    2:  ("Sports Ball",    [255, 127,  0]),
    3:  ("Tennis Racket",  [0,   190,  0]),
    4:  ("Baseball Bat",   [139,  90, 43]),
    5:  ("Baseball Glove", [210, 180, 140]),
    6:  ("Frisbee",        [255,  20, 147]),
    7:  ("Kite",           [135, 206, 235]),
    8:  ("Bicycle",        [0,     0, 205]),
    9:  ("Skateboard",     [148,   0, 211]),
    10: ("Surfboard",      [0,   206, 209]),
    11: ("Snowboard",      [173, 216, 230]),
    12: ("Skis",           [100, 149, 237]),
    13: ("Boat",           [70,  130, 180]),
    14: ("Car",            [255, 215,   0]),
    15: ("Motorcycle",     [255,  69,   0]),
    16: ("Airplane",       [192, 192, 192]),
    17: ("Horse",          [160,  82,  45]),
    18: ("Dog",            [255, 165,   0]),
    19: ("Cow/Bull",       [101,  67,  33]),
}

COLOR_TABLE = np.zeros((len(CLASS_INFO), 3), dtype=np.uint8)
for cls_id, (_, rgb) in CLASS_INFO.items():
    COLOR_TABLE[cls_id] = rgb


# ── Model wrapper ───────────────────────────────────────────────────────────────
class SegClassWrapper(torch.nn.Module):
    def __init__(self, model, output_type='classification'):
        super().__init__()
        self.model = model
        self.output_type = output_type

    def forward(self, x):
        seg_logits, clf_logits = self.model(x)
        return clf_logits if self.output_type == 'classification' else seg_logits


# ── Core functions ──────────────────────────────────────────────────────────────
def visualize_gradcam(model, image_path, output_type='classification', target_class_id=None):
    model.eval()
    wrapper_model = SegClassWrapper(model, output_type=output_type)

    try:
        if hasattr(model, 'backbone'):
            if hasattr(model.backbone, 'layer4'):
                target_layers = [model.backbone.layer4[-1]]
            elif hasattr(model.backbone, 'features'):
                target_layers = [model.backbone.features[-1]]
            else:
                target_layers = [model.backbone[-1]]
        elif hasattr(model, 'encoder'):
            if hasattr(model.encoder, 'layer4'):
                target_layers = [model.encoder.layer4[-1]]
            elif hasattr(model.encoder, 'features'):
                target_layers = [model.encoder.features[-1]]
            else:
                target_layers = [model.encoder[-1]]
        else:
            target_layers = [list(model.children())[-2]]
    except Exception as e:
        print(f"Error finding target layer: {e}")
        return None

    rgb_img = cv2.imread(image_path, 1)[:, :, ::-1]
    rgb_img = np.float32(rgb_img) / 255
    rgb_img = cv2.resize(rgb_img, (224, 224))

    input_tensor = preprocess_image(
        rgb_img,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    cam = GradCAM(model=wrapper_model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class_id)] if target_class_id is not None else None
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

    return show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)


def visualize_segmentation(model, image_path, num_classes=20):
    model.eval()

    rgb_img = cv2.imread(image_path, 1)[:, :, ::-1]
    original_img = rgb_img.copy()
    rgb_img = cv2.resize(rgb_img, (224, 224))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    input_tensor = transform(rgb_img).unsqueeze(0)

    with torch.no_grad():
        seg_logits, _ = model(input_tensor)
        seg_pred = torch.argmax(seg_logits, dim=1).squeeze().cpu().numpy()

    colored_mask = COLOR_TABLE[seg_pred]
    blended = cv2.addWeighted(rgb_img.astype(np.uint8), 0.6, colored_mask, 0.4, 0)

    return original_img, colored_mask, blended, seg_pred


def create_comprehensive_visualization(model, image_path, num_classes=20):
    original, mask, blended, seg_pred = visualize_segmentation(model, image_path, num_classes)
    gradcam_clf = visualize_gradcam(model, image_path, output_type='classification')

    # ── Tight layout: 2 rows × 3 cols, legend in right column ──────────────────
    fig = plt.figure(figsize=(14, 8))

    # Pull sport name from path for a nicer title
    sport = Path(image_path).parent.name.title()
    fig.suptitle(f'{sport}  ·  {Path(image_path).name}', fontsize=13, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(2, 3, hspace=0.08, wspace=0.05,
                          left=0.02, right=0.98, top=0.93, bottom=0.02)

    ax_orig   = fig.add_subplot(gs[0, 0])
    ax_cam    = fig.add_subplot(gs[0, 1])
    ax_mask   = fig.add_subplot(gs[1, 0])
    ax_blend  = fig.add_subplot(gs[1, 1])
    ax_legend = fig.add_subplot(gs[:, 2])

    # ── Image panels ────────────────────────────────────────────────────────────
    for ax, img, title in [
        (ax_orig,  original, 'Original'),
        (ax_mask,  mask,     'Seg Mask'),
        (ax_blend, blended,  'Overlay'),
    ]:
        ax.imshow(img)
        ax.set_title(title, fontsize=9, fontweight='bold', pad=3)
        ax.axis('off')

    if gradcam_clf is not None:
        ax_cam.imshow(gradcam_clf)
    ax_cam.set_title('GradCAM (clf)', fontsize=9, fontweight='bold', pad=3)
    ax_cam.axis('off')

    # ── Legend ──────────────────────────────────────────────────────────────────
    present_ids = set(np.unique(seg_pred).tolist())

    patches = []
    for cls_id in sorted(CLASS_INFO.keys()):
        name, rgb = CLASS_INFO[cls_id]
        colour = [c / 255.0 for c in rgb]
        present = cls_id in present_ids
        label = f"[{cls_id:2d}] {name}" + (" ✓" if present else "")
        patch = mpatches.Patch(
            facecolor=colour,
            edgecolor='#555' if present else '#ccc',
            linewidth=0.8 if present else 0.3,
            alpha=1.0 if present else 0.30,
            label=label,
        )
        patches.append(patch)

    leg = ax_legend.legend(
        handles=patches,
        loc='center left',
        fontsize=8,
        frameon=True,
        framealpha=0.95,
        edgecolor='#aaa',
        title='Classes  (✓ present)',
        title_fontsize=8.5,
        ncol=1,
        handlelength=1.2,
        handleheight=1.0,
        borderpad=0.6,
        labelspacing=0.35,
    )
    ax_legend.axis('off')

    return fig


# ── Helpers ─────────────────────────────────────────────────────────────────────
def get_random_test_images(test_dir, n=4, seed=None):
    """Randomly pick n images from any sub-folder of test_dir."""
    test_dir = Path(test_dir)
    all_images = list(test_dir.rglob("*.jpg")) + \
                 list(test_dir.rglob("*.jpeg")) + \
                 list(test_dir.rglob("*.png"))
    if not all_images:
        raise FileNotFoundError(f"No images found under {test_dir}")
    rng = random.Random(seed)
    return [str(p) for p in rng.sample(all_images, min(n, len(all_images)))]


# ── Main ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    MODEL_PATH    = "./Models/FINAL-SIMCLR-seg_class_model_best.pth"
    TEST_DIR      = "exam_dataset/test"
    NUM_IMAGES    = 4          # how many random images to visualise
    NUM_SEG_CLASSES = 20
    OUTPUT_DIR    = "./Visualization"
    RANDOM_SEED   = None       # set an int for reproducibility, None for true random

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Loading model from: {MODEL_PATH}")
    model = MultiTask_Seg_Class(pretrained=True, num_seg_classes=20, num_clf_classes=100)
    state_dict = torch.load(MODEL_PATH, weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()
    print("Model loaded successfully!")

    test_images = get_random_test_images(TEST_DIR, n=NUM_IMAGES, seed=RANDOM_SEED)
    print(f"\nRandomly selected {len(test_images)} images:")
    for p in test_images:
        print(f"  {p}")

    for img_path in test_images:
        print(f"\nProcessing: {img_path}")
        fig = create_comprehensive_visualization(model, img_path, NUM_SEG_CLASSES)

        output_path = f'{OUTPUT_DIR}/segclass_viz_{Path(img_path).parent.name}_{Path(img_path).stem}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close(fig)

    print("\n" + "=" * 60)
    print("Visualization complete!")
    print(f"All visualizations saved to: {OUTPUT_DIR}/")
    print("=" * 60)