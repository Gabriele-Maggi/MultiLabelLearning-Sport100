# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from pathlib import Path

def normalize_image(img_array):
    """
    Normalize image with pixel values like 0, 1, 2 for better visualization.
    
    Methods:
    1. Scale to 0-255 range
    2. Apply histogram equalization for contrast enhancement
    """
    # Convert to float for processing
    img_float = img_array.astype(float)
    
    # Method 1: Simple linear scaling to 0-255
    img_min = img_float.min()
    img_max = img_float.max()
    
    if img_max > img_min:
        img_normalized = ((img_float - img_min) / (img_max - img_min) * 255).astype(np.uint8)
    else:
        img_normalized = np.zeros_like(img_float, dtype=np.uint8)
    
    return img_normalized

def process_dataset(dataset_path, output_path, samples_per_class=4):
    """
    Process sample images from each class in the dataset.
    
    Args:
        dataset_path: Path to exam_dataset/train_yolo/folder
        output_path: Path to save normalized images
        samples_per_class: Number of sample images to process per class
    """
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not dataset_path.exists():
        print(f"Error: Dataset path {dataset_path} does not exist")
        return
    
    # Find all subdirectories (classes)
    class_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    if not class_dirs:
        print(f"No class directories found in {dataset_path}")
        return
    
    print(f"Found {len(class_dirs)} classes")
    
    all_results = []
    
    for class_dir in sorted(class_dirs):
        class_name = class_dir.name
        print(f"\nProcessing class: {class_name}")
        
        # Find image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(class_dir.glob(f'*{ext}')))
            image_files.extend(list(class_dir.glob(f'*{ext.upper()}')))
        
        if not image_files:
            print(f"  No images found in {class_dir}")
            continue
        
        # Take up to samples_per_class images
        sample_images = image_files[:samples_per_class]
        print(f"  Found {len(image_files)} images, processing {len(sample_images)} samples")
        
        class_results = []
        
        for img_path in sample_images:
            try:
                # Load image
                img = Image.open(img_path)
                img_array = np.array(img)
                
                # Get original statistics
                unique_values = np.unique(img_array)
                print(f"    {img_path.name}: shape={img_array.shape}, "
                      f"values={unique_values}, min={img_array.min()}, max={img_array.max()}")
                
                # Normalize
                img_normalized = normalize_image(img_array)
                
                # Save normalized image
                output_filename = f"{class_name}_{img_path.stem}_normalized{img_path.suffix}"
                output_file = output_path / output_filename
                Image.fromarray(img_normalized).save(output_file)
                
                class_results.append({
                    'original_path': img_path,
                    'normalized_path': output_file,
                    'original_array': img_array,
                    'normalized_array': img_normalized,
                    'class_name': class_name
                })
                
            except Exception as e:
                print(f"    Error processing {img_path.name}: {e}")
        
        all_results.extend(class_results)
    
    return all_results

def create_visualization(results, output_path):
    """
    Create a comparison visualization of original vs normalized images.
    """
    if not results:
        print("No results to visualize")
        return
    
    # Group by class
    classes = {}
    for result in results:
        class_name = result['class_name']
        if class_name not in classes:
            classes[class_name] = []
        classes[class_name].append(result)
    
    # Create figure for each class
    for class_name, class_results in classes.items():
        n_samples = len(class_results)
        fig, axes = plt.subplots(n_samples, 2, figsize=(10, 3*n_samples))
        
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        fig.suptitle(f'Class: {class_name} - Original vs Normalized', fontsize=16, y=0.995)
        
        for i, result in enumerate(class_results):
            # Original
            axes[i, 0].imshow(result['original_array'], cmap='gray', vmin=0, vmax=255)
            axes[i, 0].set_title(f"Original (range: {result['original_array'].min()}-{result['original_array'].max()})")
            axes[i, 0].axis('off')
            
            # Normalized
            axes[i, 1].imshow(result['normalized_array'], cmap='gray', vmin=0, vmax=255)
            axes[i, 1].set_title(f"Normalized (range: {result['normalized_array'].min()}-{result['normalized_array'].max()})")
            axes[i, 1].axis('off')
        
        plt.tight_layout()
        output_file = Path(output_path) / f'comparison_{class_name}.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved comparison visualization: {output_file}")

if __name__ == "__main__":
    # Set paths - adjust these to match your directory structure
    dataset_path = "exam_dataset/train_seg_yolo/"
    output_path = "./Visualization/"
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Dataset path '{dataset_path}' not found.")
        print("\nPlease provide the correct path to your exam_dataset/train_yolo/folder")
        print("You can modify the dataset_path variable in this script.")
    else:
        # Process images
        results = process_dataset(dataset_path, output_path, samples_per_class=4)
        
        # Create visualization
        if results:
            create_visualization(results, output_path)
            print(f"\n✓ Processing complete!")
            print(f"✓ Normalized images saved to: {output_path}")
            print(f"✓ Total images processed: {len(results)}")