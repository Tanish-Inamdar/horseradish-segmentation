import os
import random
import time
import cv2
import glob
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# --- CONFIGURATION ---
# Path to your trained weights
MODEL_PATH = "/home/tanishi2/ag group/horseradish-segmentation/YOLO_Distilled_Training/STRAIGHT_yolov8n_from_dinov3_200epochs_LATEST/weights/best.pt"

# Path to your validation images (Check your WeedDataset.yaml path!)
# Based on your YAML, it should be here:
VAL_IMAGES_PATH = "/home/tanishi2/ag group/dataset/val/images" 

OUTPUT_DIR = "inference_results_batch_STRAIGHT_YOLO8n"
NUM_TEST_IMAGES = 10  # How many random images to save
SPEED_TEST_LOOPS = 100  # How many times to run inference for the speed test

def run_speed_benchmark(model, image_path, device):
    """
    Measures pure inference speed (including pre/post-processing).
    """
    print(f"\n---Starting Speed Benchmark on {device} ---")
    
    # Load one image for testing
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not load image for speed test.")
        return

    # 1. WARMUP
    # GPU needs a few dummy runs to initialize CUDA context fully
    print("Warming up GPU...")
    for _ in range(10):
        _ = model(img, verbose=False)

    # 2. BENCHMARK
    print(f"Running {SPEED_TEST_LOOPS} inference loops...")
    start_time = time.time()
    
    for _ in range(SPEED_TEST_LOOPS):
        _ = model(img, verbose=False)
        
    end_time = time.time()
    
    # 3. CALCULATE
    total_time = end_time - start_time
    avg_time_per_img = total_time / SPEED_TEST_LOOPS
    fps = 1 / avg_time_per_img
    
    print(f"Total Time: {total_time:.2f}s")
    print(f"Average Latency: {avg_time_per_img * 1000:.2f} ms")
    print(f"⚡ Estimated FPS: {fps:.2f} frames/second")
    
    if fps < 10:
        print("NOTE: For real-time robotics, we usually aim for >10-15 FPS.")
    else:
        print("Speed looks good for real-time deployment!")

def run_random_visualization(model, image_files):
    """
    Picks random images, runs inference, and saves the overlay.
    """
    print(f"\n--- 👁️ Generating Visuals for {NUM_TEST_IMAGES} Random Images ---")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Pick random samples
    # Ensure we don't try to pick more than exist
    sample_size = min(len(image_files), NUM_TEST_IMAGES)
    test_files = random.sample(image_files, sample_size)
    
    for i, img_path in enumerate(test_files):
        filename = os.path.basename(img_path)
        
        # Run inference
        # save=True automatically saves to runs/segment/predict... 
        # but plotting manually gives us more control if we want custom overlays later.
        results = model(img_path, verbose=False)
        
        for r in results:
            # Plot the results (draws boxes and masks on the image)
            im_array = r.plot()  # plot() returns a BGR numpy array
            
            # Save to our specific output folder
            save_path = os.path.join(OUTPUT_DIR, f"pred_{filename}")
            cv2.imwrite(save_path, im_array)
            
    print(f"Saved {sample_size} predictions to: {os.path.abspath(OUTPUT_DIR)}")

    # Updated section for your yolo_test.py script
def run_quality_eval(model, dataset_yaml):
    print("\n" + "="*50)
    print("RUNNING EVALUATION")
    print("="*50)
    
    # Run validation
    results = model.val(data=dataset_yaml, split='val', verbose=False)
    
    # 1. Macro Metrics (Standard but essential)
    print(f"{'Metric':<25} | {'Box':<10} | {'Mask':<10}")
    print("-" * 50)
    print(f"{'mAP@50-95':<25} | {results.box.map:.4f}   | {results.seg.map:.4f}")
    print(f"{'mAP@50':<25} | {results.box.map50:.4f}   | {results.seg.map50:.4f}")
    
    # 2. Performance & Reliability
    # Precision and Recall are often more meaningful for field use than mAP
    print(f"{'Precision (P)':<25} | {results.box.mp:.4f}   | {results.seg.mp:.4f}")
    print(f"{'Recall (R)':<25} | {results.box.mr:.4f}   | {results.seg.mr:.4f}")
    
    f1_box = 2 * (results.box.mp * results.box.mr) / (results.box.mp + results.box.mr + 1e-6)
    f1_seg = 2 * (results.seg.mp * results.seg.mr) / (results.seg.mp + results.seg.mr + 1e-6)
    print(f"{'F1-Score (Calculated)':<25} | {f1_box:.4f}   | {f1_seg:.4f}")

    # 3. Class-wise Breakdown (Vital for identifying bias)
    print("\n--- CLASS-WISE PERFORMANCE (Mask mAP50) ---")
    for i, name in enumerate(results.names.values()):
        # results.seg.map50 is a list of AP values per class
        class_ap = results.seg.maps[i] 
        print(f"Class [{name:<12}]: {class_ap:.4f}")

    # 4. Inference Speed (Crucial for Edge Robotics)
    # Times are in milliseconds per image
    speed = results.speed
    total_time = sum(speed.values())
    print(f"\n--- LATENCY (Edge Readiness) ---")
    print(f"Pre-process: {speed['preprocess']:.2f}ms")
    print(f"Inference:   {speed['inference']:.2f}ms")
    print(f"Post-process: {speed['postprocess']:.2f}ms")
    print(f"Total Latency: {total_time:.2f}ms ({1000/total_time:.1f} FPS)")
    print("="*50)

# def run_quality_eval(model, dataset_yaml, run_name="DINO-m"):
#     # Run validation
#     results = model.val(data=dataset_yaml, split='val', verbose=False)
    
#     # Calculate Latency and FPS
#     total_latency = sum(results.speed.values())
#     fps = 1000 / total_latency if total_latency > 0 else 0
    
#     # Extract Class-wise mAP50
#     # maps[0] is horseradish, maps[1] is weed based on your YAML
#     hr_box_ap, weed_box_ap = results.box.maps[0], results.box.maps[1]
#     hr_seg_ap, weed_seg_ap = results.seg.maps[0], results.seg.maps[1]

#     # Calculate F1-Scores
#     f1_box = 2 * (results.box.mp * results.box.mr) / (results.box.mp + results.box.mr + 1e-6)
#     f1_seg = 2 * (results.seg.mp * results.seg.mr) / (results.seg.mp + results.seg.mr + 1e-6)

#     print("\n" + "="*30)
#     print("📋 COPY & PASTE TO GOOGLE SHEETS")
#     print("="*30)
#     # Headers for reference
#     print("Label\tF1\tP\tR\tmAP_HR\tmAP_Weed\tFPS\tmAP50-95\tmAP50")

#     # The actual data rows using tabs (\t)
#     print(f"{run_name}-Box\t{f1_box:.4f}\t{results.box.mp:.4f}\t{results.box.mr:.4f}\t"
#           f"{hr_box_ap:.4f}\t{weed_box_ap:.4f}\t{fps:.1f}\t"
#           f"{results.box.map:.4f}\t{results.box.map50:.4f}")

#     print(f"{run_name}-Mask\t{f1_seg:.4f}\t{results.seg.mp:.4f}\t{results.seg.mr:.4f}\t"
#           f"{hr_seg_ap:.4f}\t{weed_seg_ap:.4f}\t{fps:.1f}\t"
#           f"{results.seg.map:.4f}\t{results.seg.map50:.4f}")
#     print("="*30)



def main():
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at: {MODEL_PATH}")
        return

    # Load Model
    model = YOLO(MODEL_PATH, task='segment')
    device = model.device
    print(f"Loaded Model: {MODEL_PATH}")
    print(f"Running on: {device}")

    # Find Images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG']
    all_images = []
    for ext in image_extensions:
        all_images.extend(glob.glob(os.path.join(VAL_IMAGES_PATH, ext)))
    
    if not all_images:
        print(f"o images found in {VAL_IMAGES_PATH}. Check your path!")
        return
    
    print(f"Found {len(all_images)} images in validation set.")

    # --- PART 1: VISUAL RANDOM CHECK ---
    run_random_visualization(model, all_images)

    # --- PART 2: SPEED TEST ---
    # Use the first image found for the speed test
    run_speed_benchmark(model, all_images[0], device)
    
    # --- PART 3: HARD METRICS (Optional but Recommended) ---
    print("\n--- 📊 Running Test Suite  ---")
    # We use the dataset YAML you uploaded
    dataset_yaml = "/home/tanishi2/ag group/horseradish-segmentation/WeedDataset.yaml"
    
    if os.path.exists(dataset_yaml):
        # validation uses the 'val' split defined in your YAML
        metrics = model.val(data=dataset_yaml, split='val', verbose=False)
        run_quality_eval(model, dataset_yaml)
    else:
        print("Skipping metrics, YAML not found.")

if __name__ == "__main__":
    main()