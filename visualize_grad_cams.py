from libs import *
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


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
    
    input_tensor = preprocess_image(rgb_img,
                                    mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
    
    # Generate GradCAM
    cam = GradCAM(model=wrapper_model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class_id)] if target_class_id is not None else None
    
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    # Overlay
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    
    return visualization

# Load model
def load_model(checkpoint_path):
    # model = MultiTaskWithFusionModel()
    model = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
   
    model.eval()
    
    return model

# Main visualization
if __name__ == "__main__":
    # Load model
    model = load_model("Models/multitask_model_attention_3_best_full.pth")
    
    # Test images
    test_images = [
    'exam_dataset/test/wheelchair racing/3.jpg',
    'exam_dataset/test/swimming/4.jpg',
    'exam_dataset/test/bike polo/5.jpg',
    'exam_dataset/train/bull riding/002.jpg',
    ]

    tasks = ['env', 'obj', 'type', 'fused']
    
    # Visualize
    for img_path in test_images:
        if not Path(img_path).exists():
            continue
            
        fig, axes = plt.subplots(1, len(tasks), figsize=(15, 4))
        fig.suptitle(f'GradCAM: {Path(img_path).name}')
        
        for idx, task in enumerate(tasks):
            vis = visualize_gradcam(model, img_path, task_name=task)
            
            if vis is not None:
                axes[idx].imshow(vis)
                axes[idx].set_title(f'{task}')
                axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'./Visualization/gradcam_{Path(img_path).stem}.png', dpi=150, bbox_inches='tight')
        