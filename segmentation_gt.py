import os
import cv2
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from pathlib import Path
from PIL import Image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from queue import Empty, Full
import time
from collections import deque


# --- CONFIGURATION ---
CHECKPOINT_PATH = "Models/Segmentation/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
INPUT_DIR = "./exam_dataset/train/"
OUTPUT_DIR = "./exam_dataset/train_seg_gt/"
GPUS = [0, 1, 2, 3]
NUM_WORKERS = 2  # Dataloader workers per GPU (increase if CPU has capacity)
PREFETCH_FACTOR = 8  # Prefetch more batches ahead
QUEUE_SIZE = 200  # Large queue for buffering
NUM_IO_WORKERS = 4  # Multiple I/O workers for parallel disk writes
# ---------------------


class PreloadedImageDataset(Dataset):
    """Dataset that preloads all images into memory for faster access."""
    
    def __init__(self, root_dir, preload=True):
        self.root_dir = Path(root_dir)
        self.image_data = []
        self.preload = preload
        
        print("Scanning directory structure...")
        image_paths = []
        for class_dir in sorted(self.root_dir.iterdir()):
            if class_dir.is_dir():
                for img_path in class_dir.rglob('*'):
                    if img_path.is_file() and img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                        relative_path = img_path.relative_to(self.root_dir)
                        image_paths.append((img_path, relative_path))
        
        print(f"Found {len(image_paths)} images")
        
        if preload and len(image_paths) > 0:
            print("Preloading images into memory...")
            for i, (img_path, relative_path) in enumerate(image_paths):
                if i % 500 == 0:
                    print(f"  Loaded {i}/{len(image_paths)} images...")
                
                try:
                    image = np.array(Image.open(img_path).convert('RGB'))
                    self.image_data.append({
                        'image': image,
                        'relative_path': str(relative_path),
                        'filename': img_path.name
                    })
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
            
            print(f"Preloaded {len(self.image_data)} images into memory")
        else:
            self.image_data = [
                {
                    'path': img_path,
                    'relative_path': str(relative_path),
                    'filename': img_path.name
                }
                for img_path, relative_path in image_paths
            ]
    
    def __len__(self):
        return len(self.image_data)
    
    def __getitem__(self, idx):
        data = self.image_data[idx]
        
        if self.preload:
            return data
        else:
            image = np.array(Image.open(data['path']).convert('RGB'))
            return {
                'image': image,
                'relative_path': data['relative_path'],
                'filename': data['filename']
            }


def setup_model(rank, checkpoint):
    """Loads the SAM model on a specific GPU."""
    device = f"cuda:{rank}"
    sam = sam_model_registry[MODEL_TYPE](checkpoint=checkpoint)
    sam.to(device=device)
    sam.eval()
    
    # Enable optimizations
    if hasattr(torch.cuda, 'amp'):
        torch.backends.cudnn.benchmark = True
    
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=16,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.85,
        crop_n_layers=0,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=1000,
    )
    return mask_generator


def serialize_masks(masks):
    """Convert masks to a lightweight serializable format."""
    serialized = []
    for mask_data in masks:
        # Store only essential data, compress segmentation
        serialized.append({
            'segmentation': mask_data['segmentation'].copy(),  # Will use shared memory
            'bbox': mask_data['bbox'],
            'area': mask_data['area'],
            'predicted_iou': mask_data['predicted_iou'],
            'stability_score': mask_data.get('stability_score', 0.0)
        })
    return serialized


def save_single_result(relative_path, masks, output_dir):
    """Saves masks for a single image."""
    output_path = Path(output_dir) / relative_path
    save_dir = output_path.parent / output_path.stem
    save_dir.mkdir(parents=True, exist_ok=True)
    
    if not masks:
        return
    
    height, width = masks[0]['segmentation'].shape
    composite_mask = np.zeros((height, width), dtype=np.uint16)
    metadata = []
    
    # Build composite mask
    for i, mask_data in enumerate(sorted(masks, key=lambda x: x['area'], reverse=True)):
        mask_id = i + 1
        composite_mask[mask_data['segmentation']] = mask_id
        
        metadata.append({
            "id": mask_id,
            "bbox": mask_data['bbox'],
            "area": int(mask_data['area']),
            "predicted_iou": float(mask_data['predicted_iou']),
            "stability_score": float(mask_data['stability_score'])
        })
    
    # Save indexed mask
    cv2.imwrite(str(save_dir / "segmentation_map.png"), composite_mask)
    
    # Create and save colorized visualization
    num_masks = len(masks)
    colored_mask = np.zeros((height, width, 3), dtype=np.uint8)
    np.random.seed(hash(relative_path) % (2**32))
    colors = np.random.randint(0, 255, size=(num_masks + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]
    
    for mask_id in range(1, num_masks + 1):
        colored_mask[composite_mask == mask_id] = colors[mask_id]
    
    cv2.imwrite(str(save_dir / "segmentation_colored.png"), cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR))
    
    # Save metadata
    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def io_worker(worker_id, result_queue, output_dir, total_images, done_counter, done_event):
    """I/O worker that saves results to disk."""
    print(f"[I/O Worker {worker_id}] Started")
    
    local_processed = 0
    
    while True:
        try:
            result = result_queue.get(timeout=0.5)
            
            if result is None:  # Poison pill
                break
            
            save_single_result(
                result['relative_path'],
                result['masks'],
                output_dir
            )
            
            local_processed += 1
            with done_counter.get_lock():
                done_counter.value += 1
                current_total = done_counter.value
            
            if local_processed % 20 == 0:
                print(f"[I/O Worker {worker_id}] Saved {local_processed} images (Total: {current_total}/{total_images})")
                
        except Empty:
            # Check if all GPU workers are done
            if done_event.is_set():
                break
            continue
        except Exception as e:
            print(f"[I/O Worker {worker_id}] Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"[I/O Worker {worker_id}] Completed - saved {local_processed} images")


def process_gpu_worker(rank, gpu_id, dataset, indices, result_queue, done_event):
    """GPU worker that processes images and sends results to I/O queue."""
    print(f"[GPU {gpu_id}] Starting with {len(indices)} images")
    
    # Create subset and dataloader with aggressive prefetching
    subset = torch.utils.data.Subset(dataset, indices)
    dataloader = DataLoader(
        subset,
        batch_size=1,
        num_workers=NUM_WORKERS,
        shuffle=False,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        persistent_workers=True if NUM_WORKERS > 0 else False,
        drop_last=False
    )
    
    # Load model
    mask_generator = setup_model(gpu_id, CHECKPOINT_PATH)
    
    # Process images with minimal blocking
    processed = 0
    start_time = time.time()
    last_log_time = start_time
    
    for batch in dataloader:
        image = batch['image'][0].numpy()
        relative_path = batch['relative_path'][0]
        
        try:
            # Generate masks (GPU computation)
            with torch.inference_mode():
                masks = mask_generator.generate(image)
            
            # Serialize for queue (minimal processing)
            serialized_masks = serialize_masks(masks)
            
            # Non-blocking put with minimal retry
            put_success = False
            for retry in range(3):
                try:
                    result_queue.put({
                        'relative_path': relative_path,
                        'masks': serialized_masks
                    }, block=False)
                    put_success = True
                    break
                except Full:
                    # Queue full, wait very briefly
                    time.sleep(0.001)
            
            if not put_success:
                # Last resort: blocking put with timeout
                result_queue.put({
                    'relative_path': relative_path,
                    'masks': serialized_masks
                }, timeout=0.1)
            
            processed += 1
            
            # Log progress periodically
            current_time = time.time()
            if current_time - last_log_time >= 10.0:  # Every 10 seconds
                elapsed = current_time - start_time
                rate = processed / elapsed
                queue_size = result_queue.qsize()
                print(f"[GPU {gpu_id}] Processed {processed}/{len(dataloader)} images | "
                      f"Rate: {rate:.2f} img/s | Queue: {queue_size}/{QUEUE_SIZE}")
                last_log_time = current_time
                
        except Exception as e:
            print(f"[GPU {gpu_id}] Error processing {relative_path}: {e}")
            import traceback
            traceback.print_exc()
    
    elapsed = time.time() - start_time
    rate = processed / elapsed if elapsed > 0 else 0
    print(f"[GPU {gpu_id}] Completed - {processed} images in {elapsed:.1f}s ({rate:.2f} img/s)")


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: Checkpoint {CHECKPOINT_PATH} not found.")
        return
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load dataset
    print("=" * 60)
    print("LOADING DATASET INTO MEMORY")
    print("=" * 60)
    dataset = PreloadedImageDataset(INPUT_DIR, preload=True)
    
    if len(dataset) == 0:
        print("No images found.")
        return
    
    total_images = len(dataset)
    num_gpus = len(GPUS)
    
    # Split indices among GPUs
    indices = list(range(total_images))
    chunks = []
    chunk_size = total_images // num_gpus
    
    for i in range(num_gpus):
        start = i * chunk_size
        end = (i + 1) * chunk_size if i != num_gpus - 1 else total_images
        chunks.append(indices[start:end])
    
    print("\n" + "=" * 60)
    print("CONFIGURATION")
    print("=" * 60)
    print(f"Total images: {total_images}")
    print(f"GPUs: {len(GPUS)}")
    for i, chunk in enumerate(chunks):
        print(f"  GPU {GPUS[i]}: {len(chunk)} images")
    print(f"DataLoader workers per GPU: {NUM_WORKERS}")
    print(f"Prefetch factor: {PREFETCH_FACTOR}")
    print(f"I/O workers: {NUM_IO_WORKERS}")
    print(f"Result queue size: {QUEUE_SIZE}")
    print("=" * 60 + "\n")
    
    # Create shared objects
    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue(maxsize=QUEUE_SIZE)
    done_counter = ctx.Value('i', 0)
    done_event = ctx.Event()
    
    # Start I/O workers
    io_processes = []
    for i in range(NUM_IO_WORKERS):
        p = ctx.Process(
            target=io_worker,
            args=(i, result_queue, OUTPUT_DIR, total_images, done_counter, done_event)
        )
        p.start()
        io_processes.append(p)
    
    # Start GPU workers
    gpu_processes = []
    for i in range(num_gpus):
        p = ctx.Process(
            target=process_gpu_worker,
            args=(i, GPUS[i], dataset, chunks[i], result_queue, done_event)
        )
        p.start()
        gpu_processes.append(p)
    
    # Monitor progress
    start_time = time.time()
    while any(p.is_alive() for p in gpu_processes):
        time.sleep(5)
        with done_counter.get_lock():
            saved = done_counter.value
        queue_size = result_queue.qsize()
        elapsed = time.time() - start_time
        rate = saved / elapsed if elapsed > 0 else 0
        print(f"[Monitor] Progress: {saved}/{total_images} saved ({100*saved/total_images:.1f}%) | "
              f"Rate: {rate:.2f} img/s | Queue: {queue_size}")
    
    # Wait for GPU workers to complete
    for p in gpu_processes:
        p.join()
    
    print("\n[Monitor] All GPU workers completed, waiting for I/O to finish...")
    
    # Signal I/O workers to stop after queue is empty
    done_event.set()
    
    # Add poison pills for I/O workers
    for _ in range(NUM_IO_WORKERS):
        result_queue.put(None)
    
    # Wait for I/O workers
    for p in io_processes:
        p.join()
    
    total_time = time.time() - start_time
    final_rate = total_images / total_time
    
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE!")
    print("=" * 60)
    print(f"Total time: {total_time:.1f}s")
    print(f"Average rate: {final_rate:.2f} images/second")
    print(f"Images processed: {total_images}")
    print("=" * 60)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()