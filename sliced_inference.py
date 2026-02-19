import torch
import torch.nn.functional as F
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from model import DinoV3ForSegmentation
from transformers import AutoImageProcessor

# --- Configuration ---
CKPT_PATH = "weights/WEED_SCALED_MODEL.pt"
MODEL_NAME = "facebook/dinov3-convnext-large-pretrain-lvd1689m"
IMAGE_TO_TEST = "/home/tanishi2/Downloads/20250710_stitched_900dpi.jpeg" 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Image.MAX_IMAGE_PIXELS = 900000000000000000000

COLOR_MAP = {
    0: (0, 0, 0),        # Black for Background
    1: (0, 255, 0),      # Green for Horseradish
    2: (255, 0, 0),      # Red for Weed
}
WEED_CLASS_ID = 2

def extract_weed_centroids(binary_weed_mask, min_area_threshold=50):
    mask_8bit = (binary_weed_mask > 0).astype(np.uint8) * 255 
    contours, _ = cv2.findContours(mask_8bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for contour in contours:    
        area = cv2.contourArea(contour)
        if area >= min_area_threshold:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                H, W = binary_weed_mask.shape
                centroids.append((cX / W, cY / H, area))
    return centroids

def visualize_mask(original_image: Image.Image, mask: np.ndarray, color_map: dict):
    rgb_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_idx, color in color_map.items():
        rgb_mask[mask == class_idx] = color
    mask_pil = Image.fromarray(rgb_mask)
    overlay = Image.blend(original_image.convert("RGB"), mask_pil, alpha=0.5)
    return overlay



def zoomed_sliding_window_inference(model, image, processor, device, zoom_factor=1.2, window_size=512, stride=448):
    """
    Slices a large image into patches and reconstructs the full mask.
    Includes edge-handling to ensure the bottom and right edges are fully labeled.
    """
    w, h = image.size
    new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
    zoomed_img = image.resize((new_w, new_h), resample=Image.LANCZOS)
    img_np = np.array(zoomed_img)


    
    # Prep canvases for probabilities and overlap counting
    full_mask_probs = torch.zeros((3, new_h, new_w), dtype=torch.float16, device='cpu')
    count_map = torch.zeros((new_h, new_w), dtype=torch.float16, device='cpu')

    # 1. Generate coordinates for the sliding window
    y_coords = list(range(0, new_h - window_size + 1, stride))
    x_coords = list(range(0, new_w - window_size + 1, stride))

    # 2. EDGE HANDLING: Force the last window to align with the absolute edge
    if y_coords[-1] != new_h - window_size:
        y_coords.append(new_h - window_size)
    if x_coords[-1] != new_w - window_size:
        x_coords.append(new_w - window_size)

    model.eval()
    with torch.no_grad():
        for y in y_coords:
            for x in x_coords:
                patch = img_np[y:y+window_size, x:x+window_size]
                
                # Preprocess patch
                inputs = processor(images=patch, return_tensors="pt").to(device)
                
                # Inference - Unpack logits and hidden states (per model.py)
                with torch.amp.autocast(device_type='cuda'):
                    logits, _ = model(inputs['pixel_values'])

                
                # Upsample logits from model internal size (e.g. 224) back to patch size (512)
                logits_upsampled = F.interpolate(
                    logits, 
                    size=(window_size, window_size), 
                    mode='bilinear', 
                    align_corners=False
                )
                
                probs = F.softmax(logits_upsampled, dim=1).squeeze(0)
                
                # Add to master canvas
                full_mask_probs[:, y:y+window_size, x:x+window_size] += probs.to('cpu', dtype=torch.float16)
                count_map[y:y+window_size, x:x+window_size] += 1

    # 3. Average overlapping areas and get final class per pixel
    final_probs = full_mask_probs / count_map.clamp(min=1)
    final_mask = torch.argmax(final_probs, dim=0).cpu().numpy()

    # 4. Resize mask back to original drone dimensions
    final_mask_pil = Image.fromarray(final_mask.astype(np.uint8))
    final_mask_original = final_mask_pil.resize((w, h), resample=Image.NEAREST)
    
    return np.array(final_mask_original)

if __name__ == "__main__":
    print(f"Loading model from {CKPT_PATH}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = DinoV3ForSegmentation(model_name=MODEL_NAME, num_classes=3).to(DEVICE)
    
    checkpoint = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    original_image = Image.open(IMAGE_TO_TEST).convert("RGB")
    
    print("Running sliding window inference...")
    pred_mask = zoomed_sliding_window_inference(model, original_image, processor, DEVICE, zoom_factor=1.2)
    
    weed_mask_255 = (pred_mask == WEED_CLASS_ID).astype(np.uint8) * 255
    weed_centroids = extract_weed_centroids(weed_mask_255, min_area_threshold=50)

    overlay_image = visualize_mask(original_image, pred_mask, COLOR_MAP)
    
    # Final plot logic
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    ax[0].imshow(original_image)
    ax[1].imshow(overlay_image)
    
    img_width, img_height = original_image.size
    for norm_cX, norm_cY, area in weed_centroids:
        ax[1].scatter(norm_cX * img_width, norm_cY * img_height, color='yellow', marker='+', s=30)
    
    plt.savefig("sliding_output_full.jpg")
    print(f"Done! Saved to sliding_output.jpg. Found {len(weed_centroids)} weeds.")
    final_mask_pil = Image.fromarray(pred_mask.astype(np.uint8))
    
    final_mask_pil.save("full_res_label_map_full.png")  

    # 2. Save as a High-Quality Visual Overlay
    # We use the overlay logic to create a high-res visual reference
    overlay_image = visualize_mask(original_image, pred_mask, COLOR_MAP)

    # Ensure we save with maximum quality (100) to avoid compression artifacts
    overlay_image.save("full_res_overlay_full_image.jpg", quality=100, subsampling=0)

    print(f"Maps saved at resolution: {original_image.size}")