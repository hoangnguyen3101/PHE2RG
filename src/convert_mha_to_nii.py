import SimpleITK as sitk
import os
from tqdm import tqdm

def convert_folder_mha_to_nii(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")

    files = [f for f in os.listdir(input_folder) if f.endswith('.mha')]
    
    if not files:
        print(f"No .mha files found in {input_folder}")
        return

    print(f"Converting {len(files)} files from {input_folder} to {output_folder}...")
    
    for filename in tqdm(files):
        mha_path = os.path.join(input_folder, filename)
        nii_filename = filename.replace('.mha', '.nii.gz')
        nii_path = os.path.join(output_folder, nii_filename)
        
        try:
            img = sitk.ReadImage(mha_path)
            sitk.WriteImage(img, nii_path)
        except Exception as e:
            print(f"Error converting {filename}: {e}")

if __name__ == "__main__":
    # Base Sagittal MHA Path
    base_mha_path = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\images_mha"
    
    # 1. Convert Images
    print("--- Converting Images ---")
    sagittal_images_input = os.path.join(base_mha_path, "images")
    sagittal_images_output = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\images_nii"
    convert_folder_mha_to_nii(sagittal_images_input, sagittal_images_output)
    
    # 2. Convert Masks
    print("\n--- Converting Masks ---")
    sagittal_masks_input = os.path.join(base_mha_path, "masks")
    sagittal_masks_output = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\masks_nii"
    convert_folder_mha_to_nii(sagittal_masks_input, sagittal_masks_output)
