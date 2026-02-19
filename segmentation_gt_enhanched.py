# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

import os
import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIGURATION ---
DATASET_ROOT = "exam_dataset/valid"
OUTPUT_DIR = "exam_dataset/val_seg_yolo"
CONFIDENCE_THRESHOLD = 0.25

# --- CLASS MAPPING ---
YOLO_TO_MASK = {
    # --- Person ---
    0: 1,    # Person 

    # --- Sports Equipment ---
    32: 2,   # Sports Ball (Basketball, Football, Tennis, etc.)
    38: 3,   # Tennis Racket (Tennis, Table Tennis, Badminton)
    34: 4,   # Baseball Bat (Baseball, Cricket)
    35: 5,   # Baseball Glove
    29: 6,   # Frisbee (Ultimate, Disc Golf)
    33: 7,   # Kite (Hang Gliding)
    
    # --- Riding / Sliding / Gliding ---
    1: 8,    # Bicycle (BMX, Cycling)
    36: 9,   # Skateboard
    37: 10,  # Surfboard (Surfing, Sky Surfing)
    31: 11,  # Snowboard
    30: 12,  # Skis
    8: 13,   # Boat (Rowing, Canoe, Sailing)
    2: 14,   # Car (F1, NASCAR)
    3: 15,   # Motorcycle (MotoGP, Sidecar)
    4: 16,   # Airplane (Skydiving context)

    # --- Animals ---
    17: 17,  # Horse (Equestrian, Polo, Barrel Racing)
    16: 18,  # Dog (Mushing)
    19: 19   # Cow (Bull Riding, Steer Wrestling)
}

# --- LOAD MODEL ---
print("Loading YOLOv8 Segmentation model (COCO pretrained)...")

# Using segmentation model instead of detection-only
yolo_model = YOLO("yolov8l-seg.pt")  

os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_image(img_path, save_path):
    # Load Image
    image_bgr = cv2.imread(img_path)
    if image_bgr is None: 
        return
    
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_bgr.shape[:2]
    
    # --- RUN YOLO SEGMENTATION ---
    results = yolo_model(image_rgb, verbose=False, conf=CONFIDENCE_THRESHOLD)[0]
    
    # Initialize empty mask (0 = Background)
    final_semantic_mask = np.zeros((h, w), dtype=np.uint8)
    
    # Check if masks were detected
    if results.masks is None:
        cv2.imwrite(save_path, final_semantic_mask)
        return
    
    # Collect valid detections
    valid_masks = []
    valid_class_ids = []
    
    for i, box in enumerate(results.boxes):
        cls_id = int(box.cls[0].item())
        
        # Only keep classes in our sports list
        if cls_id in YOLO_TO_MASK:
            mask = results.masks.data[i].cpu().numpy()  # Get mask for this detection
            valid_masks.append(mask)
            valid_class_ids.append(YOLO_TO_MASK[cls_id])
    
    if len(valid_masks) == 0:
        cv2.imwrite(save_path, final_semantic_mask)
        return
    
    # --- PAINT MASKS ---
    # More masks, paint before the object and after the others to not overlap
    def get_priority(mask_id):
        if mask_id == 2: return 100         # Ball (smallest, painted last)
        if mask_id in [3,4,5,6]: return 90  # Handheld equipment
        if mask_id == 1: return 50          # Person
        return 10                           # Vehicles/Large items
    
    # Sort by priority (low to high)
    combined = sorted(zip(valid_class_ids, valid_masks), 
                     key=lambda x: get_priority(x[0]))
    
    for mask_id, mask in combined:
        # Resize mask to image size if needed
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        
        binary_mask = (mask > 0.5)
        final_semantic_mask[binary_mask] = mask_id
    
    # Save
    cv2.imwrite(save_path, final_semantic_mask)

# --- EXECUTION LOOP ---
print(f"Processing dataset from {DATASET_ROOT}...")

for root, dirs, files in os.walk(DATASET_ROOT):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            full_input_path = os.path.join(root, file)
            
            # Mirror directory structure
            rel_path = os.path.relpath(root, DATASET_ROOT)
            target_folder = os.path.join(OUTPUT_DIR, rel_path)
            os.makedirs(target_folder, exist_ok=True)
            
            output_filename = os.path.splitext(file)[0] + ".png"
            full_output_path = os.path.join(target_folder, output_filename)
            
            print(f"Segmenting: {file}...")
            process_image(full_input_path, full_output_path)

print("Done!")