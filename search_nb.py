import json

notebook_path = r'D:\Applied_AI_lab\AICD_HA\src\SPINE\Image Processing\preprocessing_images_local.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        if 'assign_image_paths_to_reports' in source:
            print(f"Found in Cell {i} (execution_count: {cell.get('execution_count')}):")
            print(source)
            print("-" * 40)
