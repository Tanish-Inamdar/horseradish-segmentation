import torch
import numpy as np
from PIL import Image
import cv2
import os
from tqdm import tqdm
from pathlib import Path
from model import DinoV3ForSegmentation
from transformers import AutoImageProcessor

# --- CONFIGURATION & PATHS ---
CKPT_PATH = "/home/tanishi2/ag group/horseradish-segmentation/weights/dinov3_model_trained.pt"
MODEL_NAME = "facebook/dinov3-convnext-large-pretrain-lvd1689m"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_DIR = "/home/tanishi2/Downloads/From_robot_cam_full/From_robot_cam"
OUTPUT_LABEL_DIR = "/home/tanishi2/ag group/dataset/train/pseudo_labels_robot_cam_full" 
VIS_OUTPUT = "/home/tanishi2/ag group/dataset/train/visual_debug_robot_full"

# Class Mapping
WEED_CLASS_ID = 2
HORSERADISH_CLASS_ID = 1
NUM_CLASSES = 3
MIN_AREA_THRESHOLD = 20

CLASS_MAP = {
    0: {"name": "Horseradish", "color": (0, 255, 0)}, # Green
    1: {"name": "Weed", "color": (0, 0, 255)}        # Red
}

# --- MODEL UTILITIES ---
def load_teacher_model(ckpt_path, model_name, num_classes, device):
    print("Loading DINOv3 teacher model...")
    checkpoint = torch.load(ckpt_path, map_location=torch.device('cpu'), weights_only=False)
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    model = DinoV3ForSegmentation(model_name=model_name, num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, image_processor

# def infer_segmentation(image: Image.Image, model, processor, device):
#     original_size = image.size 
#     with torch.no_grad():
#         inputs = processor(images=image, return_tensors="pt").to(device)
#         outputs = model(inputs["pixel_values"])
#         logits = outputs[0]
#         logits_upsampled = torch.nn.functional.interpolate(
#             logits, size=original_size[::-1], mode='bilinear', align_corners=False
#         )
#         pred_mask = torch.argmax(logits_upsampled, dim=1).cpu().numpy().squeeze() 
#     return pred_mask


###WITH-THRESHOLD###
def infer_segmentation(image: Image.Image, model, processor, device, conf_threshold=0.6):
    original_size = image.size 
    with torch.no_grad():
        inputs = processor(images=image, return_tensors="pt").to(device)
        outputs = model(inputs["pixel_values"])
        logits = outputs[0]
        
        # 1. Upsample logits to original image size
        logits_upsampled = torch.nn.functional.interpolate(
            logits, size=original_size[::-1], mode='bilinear', align_corners=False
        )
        # 2. Convert logits to probabilities using Softmax
        probs = torch.nn.functional.softmax(logits_upsampled, dim=1).squeeze()
        # 3. Get the max probability and the corresponding class ID for each pixel
        max_probs, pred_mask = torch.max(probs, dim=0)
        # 4. Apply Confidence Threshold
        # If the confidence is lower than our threshold, set the pixel to Background (0)
        pred_mask[max_probs < conf_threshold] = 0
        pred_mask = pred_mask.cpu().numpy()
    return pred_mask

###WITH-THRESHOLD###

# --- PROCESSING & CONVERSION ---
def mask_to_yolo_format(original_pred_mask, width, height):
    yolo_lines = []
    kernel = np.ones((3, 3), np.uint8)
    
    # Combined mask for plant classes (1 or 2)
    combined_plant_mask = np.logical_or(
        original_pred_mask == HORSERADISH_CLASS_ID, 
        original_pred_mask == WEED_CLASS_ID
    ).astype(np.uint8) * 255
    
    cleaned_mask = cv2.morphologyEx(combined_plant_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        if cv2.contourArea(contour) < MIN_AREA_THRESHOLD:
            continue
            
        # Majority Vote Classification
        contour_mask = np.zeros_like(original_pred_mask, dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, color=1, thickness=cv2.FILLED)
        pixels_inside_contour = original_pred_mask[contour_mask == 1]
        
        h_votes = np.sum(pixels_inside_contour == HORSERADISH_CLASS_ID)
        w_votes = np.sum(pixels_inside_contour == WEED_CLASS_ID)
        yolo_class_id = 0 if h_votes > w_votes else 1

        # Simplify contour
        epsilon = 0.001 * cv2.arcLength(contour, True)
        approx_contour = cv2.approxPolyDP(contour, epsilon, True)
        points = approx_contour.squeeze(axis=1).astype(np.float32)
        points[:, 0] /= width
        points[:, 1] /= height
        
        line_points = " ".join([f"{p:.6f}" for p in points.ravel()])
        yolo_lines.append(f"{yolo_class_id} {line_points}")
            
    return yolo_lines

# --- VISUALIZATION ---
def draw_and_save_viz(image_path, yolo_lines, output_path, class_map):
    img = cv2.imread(str(image_path))
    if img is None: return
    h, w, _ = img.shape

    for line in yolo_lines:
        parts = line.split()
        class_id = int(parts[0])
        info = class_map[class_id]
        coords = np.array(list(map(float, parts[1:]))).reshape(-1, 2)
        coords[:, 0] *= w
        coords[:, 1] *= h
        poly_points = coords.astype(np.int32)
        
        cv2.polylines(img, [poly_points], isClosed=True, color=info["color"], thickness=2)
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly_points], info["color"])
        cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
        
        txt_x, txt_y = int(np.min(poly_points[:, 0])), int(np.min(poly_points[:, 1]))
        (tw, th), _ = cv2.getTextSize(info["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (txt_x, txt_y - th - 10), (txt_x + tw, txt_y), info["color"], -1)
        cv2.putText(img, info["name"], (txt_x, txt_y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.imwrite(str(output_path), img)

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    model, image_processor = load_teacher_model(CKPT_PATH, MODEL_NAME, NUM_CLASSES, DEVICE)
    
    for d in [OUTPUT_LABEL_DIR, VIS_OUTPUT]:
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(('.txt', '.jpg', '.png')): os.remove(os.path.join(d, f))

    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Processing {len(image_files)} images...")

    for image_name in tqdm(image_files, desc="Labels + Viz"):
        img_path = os.path.join(IMAGE_DIR, image_name)
        try:
            image_pil = Image.open(img_path).convert("RGB")
            pred_mask = infer_segmentation(image_pil, model, image_processor, DEVICE)
            yolo_lines = mask_to_yolo_format(pred_mask, image_pil.width, image_pil.height)
            
            if yolo_lines:
                # Save Label
                label_path = os.path.join(OUTPUT_LABEL_DIR, f"{Path(image_name).stem}.txt")
                with open(label_path, 'w') as f:
                    f.write("\n".join(yolo_lines))
                
                # Save Visualization
                draw_and_save_viz(img_path, yolo_lines, os.path.join(VIS_OUTPUT, image_name), CLASS_MAP)
        except Exception as e:
            print(f"Error processing {image_name}: {e}")

    print(f"\nSuccess! Labels: {OUTPUT_LABEL_DIR} | Visuals: {VIS_OUTPUT}")