import os
import cv2
import numpy as np
from tqdm import tqdm

# 1. Define Absolute Paths (Bulletproof)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw_image")
NEG_DIR = os.path.join(ROOT_DIR, "data", "negatives_synthetic")
POS_PAIR_DIR = os.path.join(ROOT_DIR, "data", "pairs_synthetic", "positive")
NEG_PAIR_DIR = os.path.join(ROOT_DIR, "data", "pairs_synthetic", "negative")

# Create output folders automatically
os.makedirs(NEG_DIR, exist_ok=True)
os.makedirs(POS_PAIR_DIR, exist_ok=True)
os.makedirs(NEG_PAIR_DIR, exist_ok=True)

def create_film_negative(img_bgr):
    """
    Simulates a real color film negative.
    """
    img = img_bgr.astype(np.float32) / 255.0
    
    # 1. Invert the image
    inverted = 1.0 - img
    
    # 2. Apply the "Orange Mask" (simulating film base)
    orange_mask = np.array([0.3, 0.6, 0.9], dtype=np.float32) 
    masked = inverted * orange_mask
    
    # 3. Apply Gamma curve (density response)
    gamma = 0.8
    masked = np.power(masked, gamma)
    
    # 4. Add synthetic grain (noise)
    noise = np.random.normal(0, 0.02, masked.shape)
    masked = masked + noise
    
    # 5. Slight blur (scanner softness)
    masked = cv2.GaussianBlur(masked, (3, 3), 0)
    
    # Clip and convert back to 8-bit
    masked = np.clip(masked, 0.0, 1.0)
    negative_bgr = (masked * 255.0).astype(np.uint8)
    
    return negative_bgr

def main():
    valid_extensions = ('.jpg', '.jpeg', '.png')
    
    # Check if folder exists and has images
    if not os.path.exists(RAW_DIR):
        print(f"Error: Folder not found at {RAW_DIR}")
        return
        
    images = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(valid_extensions)]
    
    if not images:
        print(f"No images found in {RAW_DIR}!")
        return

    print(f"Processing {len(images)} images from {RAW_DIR}...")
    
    for filename in tqdm(images):
        img_path = os.path.join(RAW_DIR, filename)
        img_bgr = cv2.imread(img_path)
        
        if img_bgr is None:
            continue
            
        # Resize to 512x512 for the model
        img_bgr = cv2.resize(img_bgr, (512, 512))
        
        # Generate negative
        neg_bgr = create_film_negative(img_bgr)
        
        # Save paths
        pos_save_path = os.path.join(POS_PAIR_DIR, filename)
        neg_save_path = os.path.join(NEG_PAIR_DIR, filename)
        neg_standalone_path = os.path.join(NEG_DIR, filename)
        
        # Save
        cv2.imwrite(pos_save_path, img_bgr)
        cv2.imwrite(neg_save_path, neg_bgr)
        cv2.imwrite(neg_standalone_path, neg_bgr)

    print(f"\nSuccess! Processed {len(images)} images.")
    print(f"Look in: {NEG_PAIR_DIR} to see the synthetic negatives!")

if __name__ == "__main__":
    main()