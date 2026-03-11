$ENV_PATH = "C:\Users\Admin\anaconda3\envs\mri"
$PYTHON_EXE = "$ENV_PATH\python.exe"

# Change directory to M3D
Set-Location "D:\Applied_AI_lab\AICD_HA\src\SPINE\M3D"

# Run merging script
# Replace model_with_lora path with your actual trained bin file
& $PYTHON_EXE merge_lora_weights_and_save_hf_model.py `
  --version v0 `
  --model_type phi3 `
  --model_with_lora ./output/LaMed-finetune-axial-t1-t2-fold-1/pytorch_model.bin `
  --output_dir ./models/merged_axial_fold_1
