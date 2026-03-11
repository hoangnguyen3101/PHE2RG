import json
import os

notebook_path = r"D:\Applied_AI_lab\AICD_HA\src\SPINE\Image Processing\preprocessing_images.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("Searching for paths in notebook...")
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        if '/acfs-home' in source:
            print(f"--- Cell {i} ---")
            for line in cell['source']:
                if '/acfs-home' in line:
                    print(line.strip())
            print("-" * 20)
