import json
import os

notebook_path = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\Image Processing\preprocessing_images.ipynb"
output_path = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\Image Processing\preprocessing_images_local.ipynb"

# Path Mappings
mappings = {
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/05_Final_Ground_Truth_Data": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\05_Final_Ground_Truth_Data",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/images_nii_fixed": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\images_nii",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/masks_nii_fixed": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\masks_nii",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/output_fused": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\output_fused",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/s1_image_notes_grok.csv": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\Sagittal_Reports\s1_image_notes_grok.csv",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/S1_composite_images_notes_grok.csv": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\Sagittal_Reports\S1_composite_images_notes_grok.csv",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/images": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\dataset\images_nii",
    "/acfs-home/hoh4002/serag_AI_lab/users/hoh4002/eICU/Spinal_cord/Evaluation/": r"D:\Applied_AI_lab\AICD_HA\src\SPINE\Evaluation\\",
}

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def replace_paths(text):
    for old, new in mappings.items():
        text = text.replace(old, new.replace('\\', '/')) # Use forward slashes for safer string handling in JSON
    return text

for cell in nb['cells']:
    if 'source' in cell:
        cell['source'] = [replace_paths(line) for line in cell['source']]
    if 'outputs' in cell:
        for output in cell['outputs']:
            if 'text' in output:
                output['text'] = [replace_paths(line) for line in output['text']]

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Updated notebook saved to: {output_path}")
