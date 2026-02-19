"""
Visualize original images alongside their class-coloured YOLO segmentation masks.

Dataset layout expected:
    train/
        class_A/
            img1.jpg
        class_B/
            ...
    train_seg_yolo/
        class_A/
            img1.png    <- single-channel PNG; pixel value = class id (0-19)
        class_B/
            ...

Each row = one sport class.
Each sample = [Original | Coloured GT Mask] pair (no colourbar).
"""

import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image

# ─────────────────────────────  CONFIG  ──────────────────────────────────────
TRAIN_IMG_DIR   = "./exam_dataset/train/"
TRAIN_SEG_DIR   = "./exam_dataset/train_seg_yolo/"
OUTPUT_FILE     = "seg_masks_plot.png"

SELECTED_CLASSES = ["horse racing", "wheelchair racing", "speed skating"]
MAX_CLASSES       = 6
SAMPLES_PER_CLASS = 2
# ─────────────────────────────────────────────────────────────────────────────

# ── Class registry ────────────────────────────────────────────────────────────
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

# Build a lookup table: index → RGB (uint8), shape (256, 3)
LUT = np.zeros((256, 3), dtype=np.uint8)
for cid, (_, rgb) in CLASS_INFO.items():
    LUT[cid] = rgb

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ── helpers ───────────────────────────────────────────────────────────────────

def colourise_mask(mask: np.ndarray) -> np.ndarray:
    """Map a (H, W) class-id mask to an (H, W, 3) RGB image using CLASS_INFO."""
    ids = mask.astype(np.uint8)
    return LUT[ids]          # fancy indexing → (H, W, 3)


def load_mask(path) -> np.ndarray:
    img = Image.open(path)
    if img.mode == "P":
        return np.array(img)               # palette PNG → raw indices
    if img.mode in ("RGBA", "RGB"):
        img = img.convert("L")
    return np.array(img).astype(np.uint8)


def load_image(path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def find_original(stem: str, cls_subdir: str, img_root: Path):
    """Look for stem.* inside img_root/cls_subdir/."""
    folder = img_root / cls_subdir
    for ext in IMG_EXTENSIONS:
        candidate = folder / (stem + ext)
        if candidate.exists():
            return candidate
    # fallback: flat train/ folder
    for ext in IMG_EXTENSIONS:
        candidate = img_root / (stem + ext)
        if candidate.exists():
            return candidate
    return None


def legend_patches(class_ids: set) -> list:
    """Return matplotlib patches for every class id present in a mask set."""
    patches = []
    for cid in sorted(class_ids):
        if cid in CLASS_INFO:
            name, rgb = CLASS_INFO[cid]
            colour = [v / 255 for v in rgb]
            patches.append(mpatches.Patch(color=colour, label=f"{cid}: {name}"))
    return patches


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    seg_root = Path(TRAIN_SEG_DIR)
    img_root = Path(TRAIN_IMG_DIR)

    if not seg_root.exists():
        raise FileNotFoundError(f"Mask dir not found: '{seg_root.resolve()}'")
    if not img_root.exists():
        raise FileNotFoundError(f"Image dir not found: '{img_root.resolve()}'")

    all_classes = sorted([d.name for d in seg_root.iterdir() if d.is_dir()])
    if not all_classes:
        raise FileNotFoundError(f"No class subfolders found inside '{seg_root}'.")

    classes = (SELECTED_CLASSES if SELECTED_CLASSES
               else random.sample(all_classes, min(MAX_CLASSES, len(all_classes))))
    classes = sorted(classes)

    n_rows = len(classes)
    n_cols = SAMPLES_PER_CLASS * 2          # [orig | mask] * N

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.8, n_rows * 3.0),
        squeeze=False,
    )
    fig.suptitle("Original  |  Coloured GT Mask", fontsize=14,
                 fontweight="bold", y=1.005)

    # column headers (first row only)
    for col in range(n_cols):
        axes[0][col].set_title(
            "Original" if col % 2 == 0 else "GT Mask",
            fontsize=8, color="#444444", pad=4,
        )

    all_ids_seen: set = set()

    for row_idx, cls in enumerate(classes):
        cls_dir    = seg_root / cls
        mask_files = sorted(cls_dir.glob("*.png")) + sorted(cls_dir.glob("*.jpg"))

        if not mask_files:
            print(f"  [WARN] No masks in '{cls_dir}', skipping.")
            for ax in axes[row_idx]:
                ax.axis("off")
            continue

        paired = [(m, find_original(m.stem, cls, img_root)) for m in mask_files]
        paired = [(m, o) for m, o in paired if o is not None]

        if not paired:
            print(f"  [WARN] No matching originals for class '{cls}', skipping.")
            for ax in axes[row_idx]:
                ax.axis("off")
            continue

        samples = random.sample(paired, min(SAMPLES_PER_CLASS, len(paired)))
        while len(samples) < SAMPLES_PER_CLASS:
            samples.append((None, None))

        # row label
        axes[row_idx][0].set_ylabel(
            cls, fontsize=9, fontweight="bold", labelpad=8, rotation=90,
        )

        for s_idx, (mask_path, img_path) in enumerate(samples):
            ax_orig = axes[row_idx][s_idx * 2]
            ax_mask = axes[row_idx][s_idx * 2 + 1]

            if mask_path is None:
                ax_orig.axis("off")
                ax_mask.axis("off")
                continue

            # original image
            ax_orig.imshow(load_image(img_path))
            ax_orig.set_xticks([])
            ax_orig.set_yticks([])
            for sp in ax_orig.spines.values():
                sp.set_linewidth(0.4); sp.set_color("#bbbbbb")

            # coloured segmentation mask
            raw_mask     = load_mask(mask_path)
            coloured     = colourise_mask(raw_mask)
            all_ids_seen.update(np.unique(raw_mask).tolist())

            ax_mask.imshow(coloured, interpolation="nearest")
            ax_mask.set_xticks([])
            ax_mask.set_yticks([])
            for sp in ax_mask.spines.values():
                sp.set_linewidth(0.4); sp.set_color("#bbbbbb")
            ax_mask.set_xlabel(mask_path.stem, fontsize=6,
                               color="#666666", labelpad=3)

    # ── global legend (below the figure) ─────────────────────────────────────
    patches = legend_patches(all_ids_seen - {0})   # skip background in legend
    if patches:
        fig.legend(
            handles=patches,
            loc="lower center",
            ncol=min(len(patches), 7),
            fontsize=7,
            frameon=True,
            title="Class colours",
            title_fontsize=8,
            bbox_to_anchor=(0.5, -0.02),
        )

    plt.tight_layout(h_pad=0.6, w_pad=0.3)
    plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
    print(f"\n Saved figure -> {OUTPUT_FILE}")


if __name__ == "__main__":
    print(f"Images : {Path(TRAIN_IMG_DIR).resolve()}")
    print(f"Masks  : {Path(TRAIN_SEG_DIR).resolve()}")
    print(f"Output : {OUTPUT_FILE}\n")
    main()