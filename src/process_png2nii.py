import os
import cv2
import numpy as np
import nibabel as nib
from tqdm import tqdm
import re

def stack_axial_slices(input_folder, output_folder):
    """
    Stacks axial PNG slices (e.g., C1_0001_D3.png, C1_0001_D4.png, C1_0001_D5.png)
    into a single 3D NIfTI volume (C1_0001.nii.gz) for each patient.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output directory: {output_folder}")

    # Identify all patient IDs from the filenames
    files = [f for f in os.listdir(input_folder) if f.endswith('.png')]
    patient_ids = set()
    for f in files:
        # Match pattern like C1_0001 from C1_0001_D3.png
        match = re.match(r'(C\d+_\d+)_D\d+\.png', f)
        if match:
            patient_ids.add(match.group(1))

    print(f"Found {len(patient_ids)} patients to process.")

    for pid in tqdm(patient_ids, desc="Stacking Axial Slices"):
        # Find slices for this patient, specifically D3, D4, D5 as requested/observed
        patient_slices = []
        for i in [3, 4, 5]:
            slice_file = f"{pid}_D{i}.png"
            slice_path = os.path.join(input_folder, slice_file)
            
            if os.path.exists(slice_path):
                img = cv2.imread(slice_path)
                if img is not None:
                    # PNGs are (320, 320, 3). Model expects intensity values.
                    # Usually, composite PNGs store different modalities or are just RGB.
                    # We'll preserve the channels if they are meaningful or grayscale them if needed.
                    # Given they are 'composite', we'll take the first channel if they are identical 
                    # or keep as is if the stacking logic in multi_dataset.py handles it.
                    # Looking at multi_dataset.py: it expects (H, W, D) and then transposes.
                    # Let's stack them to get (H, W, Depth) where Depth is 3.
                    
                    # Grayscale conversion if it's just repeated channels
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    patient_slices.append(gray)
                else:
                    print(f"Warning: Could not read {slice_path}")
            else:
                # We skip patients with missing slices for consistency
                continue

        if len(patient_slices) == 3:
            # Stack along the 3rd dimension: (H, W, 3)
            volume = np.stack(patient_slices, axis=-1)
            
            # Create NIfTI image (Identity affine for now)
            ni_img = nib.Nifti1Image(volume.astype(np.float32), np.eye(4))
            
            output_path = os.path.join(output_folder, f"{pid}.nii.gz")
            nib.save(ni_img, output_path)
        else:
            print(f"Skipping {pid}: Found {len(patient_slices)} slices (expected 3).")

if __name__ == "__main__":
    INPUT_FOLDER = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\05_Final_Ground_Truth_Data\T1_T2_composite"
    OUTPUT_FOLDER = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\t1_t2_composite_axial_3D"
    
    stack_axial_slices(INPUT_FOLDER, OUTPUT_FOLDER)
