# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

"""
Simple Model Visualization Script
Visualizes the MultiTask_Seg_Class model architecture
"""

import os
import torch
import torch.nn as nn
from libs import MultiTask_Seg_Class

# Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def visualize_model():
    """Create visualizations of the multitask model"""
    
    print("=" * 60)
    print("MULTITASK MODEL VISUALIZATION")
    print("=" * 60)
    
    # Model configuration
    NUM_SEG_CLASSES = 20
    NUM_CLF_CLASSES = 100
    INPUT_SIZE = (1, 3, 224, 224)
    
    # Create model
    print("\n1. Creating model...")
    model = MultiTask_Seg_Class(
        pretrained=False,  
        num_seg_classes=NUM_SEG_CLASSES,
        num_clf_classes=NUM_CLF_CLASSES,
        shared_hidden_dim=512,
        classification_hidden_dim=256,
        decoder_channels=[256, 128, 64, 32],
        dropout=0.3,
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    print(f"Model created on {device}")
    print(f"Segmentation classes: {NUM_SEG_CLASSES}")
    print(f"Classification classes: {NUM_CLF_CLASSES}")
    
    dummy_input = torch.randn(INPUT_SIZE).to(device)
    
    # Print model summary using torchinfo
    print("\n2. Generating model summary...")
    try:
        from torchinfo import summary
        print("\n" + "=" * 60)
        summary(model, input_size=INPUT_SIZE, device=device)
        print("=" * 60)
    except ImportError:
        print("torchinfo not installed. Install with: pip install torchinfo")
    
    # Create architecture visualization with torchview
    print("\n3. Creating architecture diagram...")
    try:
        from torchview import draw_graph
        
        os.makedirs("./visualizations", exist_ok=True)
        
        # Generate architecture graph
        model_graph = draw_graph(
            model, 
            input_data=dummy_input,
            graph_name="MultiTask_Seg_Class_Architecture",
            depth=4,  
            device=device,
            save_graph=True,
            directory="./visualizations",
            filename="model_architecture",
            expand_nested=True,
        )
        
        print("Architecture diagram saved to ./visualizations/model_architecture.png")
        
    except ImportError:
        print("torchview not installed. Install with: pip install torchview")
    except Exception as e:
        print(f"Could not create diagram: {e}")
        print("Tip: Ensure 'graphviz' is installed (sudo apt install graphviz)")
    
    # 3. Test forward pass and print output shapes
    print("\n4. Testing forward pass...")
    with torch.no_grad():
        seg_output, clf_output = model(dummy_input)
    
    print(f"   Input shape:         {tuple(dummy_input.shape)}")
    print(f"   Segmentation output: {tuple(seg_output.shape)} -> ({NUM_SEG_CLASSES} classes, HxW per pixel)")
    print(f"   Classification output: {tuple(clf_output.shape)} -> ({NUM_CLF_CLASSES} class scores)")
    
    # 4. Count parameters
    print("\n5. Model statistics...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   Total parameters:     {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size:           ~{total_params * 4 / (1024**2):.2f} MB (float32)")
    
    # 5. Print layer-by-layer breakdown
    print("\n6. Layer breakdown:")
    print("   " + "-" * 56)
    print(f"   {'Layer Name':<40} {'Parameters':>15}")
    print("   " + "-" * 56)
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"   {name:<40} {param.numel():>15,}")
    
    print("   " + "-" * 56)
    
    # 6. Create simple text-based architecture diagram
    print("\n7. Model Architecture Overview:")
    print("\n" + "=" * 60)
    print("""
    INPUT: [B, 3, 224, 224]
           ↓
    ┌──────────────────────────────────────┐
    │  SHARED ENCODER (ResNet Backbone)    │
    │  - Conv layers + BatchNorm + ReLU    │
    │  - Multiple stages with skip conn.   │
    └──────────────────────────────────────┘
           ↓
           ├─────────────────────────┬─────────────────────────┐
           ↓                         ↓                         ↓
    ┌─────────────────┐      ┌─────────────────┐     ┌────────────────┐
    │ SEGMENTATION    │      │ CLASSIFICATION  │     │ SHARED HEAD    │
    │ DECODER         │      │ HEAD            │     │                │
    │ - Upsampling    │      │ - Global Pool   │     │ - FC layers    │
    │ - Conv blocks   │      │ - FC layers     │     │ - Dropout      │
    └─────────────────┘      └─────────────────┘     └────────────────┘
           ↓                         ↓
    [B, 19, H, W]             [B, 100]
    
    Segmentation Output: Pixel-wise class predictions (19 classes)
    Classification Output: Image-level class scores (100 classes)
    """)
    print("=" * 60)
    
    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE!")
    print("=" * 60)
    print("\nOutputs saved to:")
    print("  - ./visualizations/model_architecture.png")
    print("\nTo view tensorboard logs (if available):")
    print("  tensorboard --logdir=./runs")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    visualize_model()