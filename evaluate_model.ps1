$ENV_PATH = "C:\Users\Admin\anaconda3\envs\mri"
$PYTHON_EXE = "$ENV_PATH\python.exe"

# Change directory to M3D
Set-Location "D:\Applied_AI_lab\AICD_HA\src\SPINE\M3D"

# Run demo_csv.py to generate reports
# This will output 'eval_caption.csv' in the specified directory
& $PYTHON_EXE demo_csv.py `
  --model_name_or_path ./models/merged_axial_fold_1 `
  --data_root D:/Applied_AI_lab/AICD_HA/src/SPINE/ `
  --amos_validation_cap_data_path D:/Applied_AI_lab/AICD_HA/src/SPINE/src/kfold_splits/t1_t2_composite/fold_1_image/test.csv `
  --output_dir ./eval_results/axial_fold_1
