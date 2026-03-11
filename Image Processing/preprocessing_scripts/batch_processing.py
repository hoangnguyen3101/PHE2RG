import os
import cv2 as cv
import numpy as np
from tqdm import tqdm
from .utils import extract_suffix
from .image_processing import load_mask, create_composite_images

def batch_process_composite_images(base_path, output_T1, output_T2, output_T1_T2):
    """Batch process composite images from folders"""
    composite_path = os.path.join(base_path, "Composite_Images")
    mask_path = os.path.join(base_path, "Label_Images")

    # Create output directories if they don't exist
    os.makedirs(output_T1, exist_ok=True)
    os.makedirs(output_T2, exist_ok=True)
    os.makedirs(output_T1_T2, exist_ok=True)

    # Build mask lookup by suffix
    mask_files = {extract_suffix(f): f for f in os.listdir(mask_path) if f.endswith('.png')}

    # List all image files
    image_files = [f for f in os.listdir(composite_path) if f.endswith('.png')]

    for filename in tqdm(image_files, desc="Processing images"):
        suffix = extract_suffix(filename)
        if suffix not in mask_files:
            print(f"No matching mask found for: {filename}")
            continue

        # Read image and corresponding mask
        image = cv.imread(os.path.join(composite_path, filename))
        mask_file = mask_files[suffix]
        mask = load_mask(os.path.join(mask_path, mask_file), grayscale=True)

        # Split original image
        B, G, R = cv.split(image)

        # Create composites
        composite_T1_T2, composite_T1, composite_T2 = create_composite_images(B, G, R, mask)

        # Save images
        cv.imwrite(os.path.join(output_T1_T2, filename), composite_T1_T2)
        cv.imwrite(os.path.join(output_T1, filename), composite_T1)
        cv.imwrite(os.path.join(output_T2, filename), composite_T2)