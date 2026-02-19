import os
import cv2
import numpy as np
from tqdm import tqdm
import albumentations as A

# --- Configuration ---
ROOT_DIR = "/home/tanishi2/ag group/dataset"
IMAGE_DIR = os.path.join(ROOT_DIR, 'train/images')
LABEL_DIR = os.path.join(ROOT_DIR, 'train/pseudo_labels3')
OUTPUT_DIR = os.path.join(ROOT_DIR, 'train_aug')
AUGMENTATION_FACTOR = 3 

# Corrected Transform (matching your specific parameters)
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
    # Fixed Affine parameter names for newer Albumentations versions
    A.Affine(translate_percent=0.0625, scale=0.1, rotate=10, p=0.5), 
    A.RandomBrightnessContrast(p=0.3, brightness_limit=0.2, contrast_limit=0.2),
    A.GaussNoise(p=0.1),
    A.ElasticTransform(p=0.1, alpha=120, sigma=6), # sigma fixed to 120 * 0.05
    A.MotionBlur(blur_limit=[13, 17], p=0.5),
    A.RandomResizedCrop(size=(640, 640), scale=(0.5, 1.0), p=1.0)
])

def mask_to_polygons(mask, class_id):
    """Converts a binary mask into YOLO polygon format."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) < 3: continue 
        poly = contour.reshape(-1).tolist()
        # Normalize coordinates
        poly_norm = [round(x / (640 if i % 2 == 0 else 640), 6) for i, x in enumerate(poly)]
        polygons.append(f"{class_id} " + " ".join(map(str, poly_norm)))
    return polygons

def process_and_save():
    os.makedirs(os.path.join(OUTPUT_DIR, 'images'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'labels'), exist_ok=True)
    
    image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith('.jpg')]
    class_map = {0: 1, 1: 2} # From your script

    for img_name in tqdm(image_files, desc="Augmenting Dataset"):
        img_path = os.path.join(IMAGE_DIR, img_name)
        lbl_path = os.path.join(LABEL_DIR, img_name.replace('.jpg', '.txt'))
        if not os.path.exists(lbl_path): continue

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        # Replicate your mask creation logic
        full_mask = np.zeros((h, w), dtype=np.uint8)
        labels_info = [] # Store (class_id, mask_value)
        
        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3: continue
                cls_id = int(parts[0])
                poly = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
                poly[:, 0] *= w
                poly[:, 1] *= h
                # We use unique colors for each instance to separate them after augmentation
                inst_id = len(labels_info) + 1
                cv2.fillPoly(full_mask, [poly.astype(np.int32)], inst_id)
                labels_info.append((cls_id, inst_id))

        for i in range(AUGMENTATION_FACTOR):
            aug = transform(image=image, mask=full_mask)
            aug_img, aug_mask = aug['image'], aug['mask']
            
            aug_polygons = []
            for cls_id, inst_id in labels_info:
                binary_mask = (aug_mask == inst_id).astype(np.uint8)
                aug_polygons.extend(mask_to_polygons(binary_mask, cls_id))
            
            save_name = f"aug_{i}_{img_name}"
            cv2.imwrite(os.path.join(OUTPUT_DIR, 'images', save_name), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
            with open(os.path.join(OUTPUT_DIR, 'labels', save_name.replace('.jpg', '.txt')), 'w') as f:
                f.write("\n".join(aug_polygons))

if __name__ == "__main__":
    process_and_save()