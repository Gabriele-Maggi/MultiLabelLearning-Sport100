from libs import *
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision import transforms


class SegClassWrapper(torch.nn.Module):
    """Wrapper to extract specific output from seg_class model"""
    def __init__(self, model, output_type='classification'):
        super().__init__()
        self.model = model
        self.output_type = output_type  # 'classification' or 'segmentation'
    
    def forward(self, x):
        seg_logits, clf_logits = self.model(x)
        if self.output_type == 'classification':
            return clf_logits
        else:
            return seg_logits


def visualize_gradcam(model, image_path, output_type='classification', target_class_id=None):
    """Generate GradCAM visualization for seg_class model"""
    model.eval()
    
    # Wrap the model
    wrapper_model = SegClassWrapper(model, output_type=output_type)
    
    # Find target layer - adapt based on model architecture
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
            # Fallback: try to find last conv layer
            target_layers = [list(model.children())[-2]]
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


def visualize_segmentation(model, image_path, num_classes=20):
    """Generate segmentation mask visualization"""
    model.eval()
    
    # Load and preprocess image
    rgb_img = cv2.imread(image_path, 1)[:, :, ::-1]
    original_img = rgb_img.copy()
    rgb_img = cv2.resize(rgb_img, (224, 224))
    
    # Prepare input tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(rgb_img).unsqueeze(0)
    
    # Get segmentation output
    with torch.no_grad():
        seg_logits, clf_logits = model(input_tensor)
        seg_pred = torch.argmax(seg_logits, dim=1).squeeze().cpu().numpy()
    
    # Create colored segmentation mask
    # Generate distinct colors for each class
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
    
    colored_mask = colors[seg_pred]
    
    # Blend original image with mask
    rgb_img_uint8 = (rgb_img * 255).astype(np.uint8)
    blended = cv2.addWeighted(rgb_img_uint8, 0.6, colored_mask, 0.4, 0)
    
    return original_img, colored_mask, blended, seg_pred


def load_model(checkpoint_path):
    """Load the seg_class model"""
    model = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.eval()
    return model


def create_comprehensive_visualization(model, image_path, num_classes=20):
    """Create a comprehensive visualization with original, GradCAM, and segmentation"""
    
    # Get segmentation visualizations
    original, mask, blended, seg_pred = visualize_segmentation(model, image_path, num_classes)
    
    # Get GradCAM for classification
    gradcam_clf = visualize_gradcam(model, image_path, output_type='classification')
    
    # Get GradCAM for segmentation (optional - shows what influences seg predictions)
    gradcam_seg = None # visualize_gradcam(model, image_path, output_type='segmentation')
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Seg+Class Model Visualization: {Path(image_path).name}', fontsize=16, fontweight='bold')
    
    # Row 1: Original, Classification GradCAM, Segmentation GradCAM
    axes[0, 0].imshow(original)
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    if gradcam_clf is not None:
        axes[0, 1].imshow(gradcam_clf)
        axes[0, 1].set_title('GradCAM: Classification', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
    
    if gradcam_seg is not None:
        axes[0, 2].imshow(gradcam_seg)
        axes[0, 2].set_title('GradCAM: Segmentation', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
    
    # Row 2: Segmentation mask, Blended, Class distribution
    axes[1, 0].imshow(mask)
    axes[1, 0].set_title('Segmentation Mask', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(blended)
    axes[1, 1].set_title('Overlay (60/40)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # Class distribution bar plot
    unique, counts = np.unique(seg_pred, return_counts=True)
    total_pixels = seg_pred.size
    percentages = (counts / total_pixels) * 100
    
    axes[1, 2].barh(unique, percentages, color='steelblue', alpha=0.7)
    axes[1, 2].set_xlabel('Percentage (%)', fontsize=11, fontweight='bold')
    axes[1, 2].set_ylabel('Class ID', fontsize=11, fontweight='bold')
    axes[1, 2].set_title('Class Distribution', fontsize=12, fontweight='bold')
    axes[1, 2].grid(axis='x', alpha=0.3)
    axes[1, 2].invert_yaxis()
    
    plt.tight_layout()
    
    return fig


# Main visualization
if __name__ == "__main__":
    
    # Configuration
    MODEL_PATH = "./Models/FINAL-2-seg_class_model_best.pth"
    NUM_SEG_CLASSES = 20  # Update based on your dataset
    OUTPUT_DIR = "./Visualization"
    
    # Create output directory
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    # Load model
    print(f"Loading model from: {MODEL_PATH}")
    model = MultiTask_Seg_Class(
                pretrained=True,
                num_seg_classes=20,
                num_clf_classes=100,
            )
            # Load the state dict
    state_dict = torch.load(MODEL_PATH, weights_only=False)
    model.load_state_dict(state_dict)
    print("Model loaded successfully!")
    
    # Test images
    test_images = [
        'exam_dataset/test/wheelchair racing/3.jpg',
        'exam_dataset/test/swimming/4.jpg',
        'exam_dataset/test/bike polo/5.jpg',
        'exam_dataset/train/bull riding/002.jpg',
    ]
    
    # Visualize each image
    for img_path in test_images:
        if not Path(img_path).exists():
            print(f"Warning: Image not found: {img_path}")
            continue
        
        print(f"\nProcessing: {img_path}")
        
        # Create comprehensive visualization
        fig = create_comprehensive_visualization(model, img_path, NUM_SEG_CLASSES)
        
        # Save figure
        output_path = f'{OUTPUT_DIR}/segclass_viz_{Path(img_path).stem}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        
        plt.close(fig)
    
    print("\n" + "=" * 60)
    print("Visualization complete!")
    print(f"All visualizations saved to: {OUTPUT_DIR}/")
    print("=" * 60)