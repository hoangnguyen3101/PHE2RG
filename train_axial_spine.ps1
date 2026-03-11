# ...existing code...
#!/usr/bin/env bash
set -euo pipefail

ENV_PATH="/home/hoangnv/anaconda3/envs/mri"
PYTHON_EXE="$ENV_PATH/bin/python"

# Change directory to M3D
cd "/home/hoangnv/AICD_HA/src/SPINE/M3D"

# Run custom_train.py for Axial data
"$PYTHON_EXE" custom_train.py \
    --version v0 \
    --model_name_or_path microsoft/Phi-3-mini-4k-instruct \
    --model_type phi3 \
    --lora_enable True \
    --vision_tower vit3d \
    --pretrain_mm_mlp_adapter /home/hoangnv/AICD_HA/src/SPINE/weights/mm_projector.bin \
    --pretrain_vision_model /home/hoangnv/AICD_HA/src/SPINE/weights/pretrained_ViT.bin \
    --data_root /home/hoangnv/AICD_HA/src/SPINE/ \
    --amos_train_cap_data_path /home/hoangnv/AICD_HA/src/SPINE/src/kfold_splits/t1_t2_composite/fold_1_image/train.csv \
    --amos_validation_cap_data_path /home/hoangnv/AICD_HA/src/SPINE/src/kfold_splits/t1_t2_composite/fold_1_image/val.csv \
    --bf16 True \
    --output_dir ./output/LaMed-finetune-axial-t1-t2-fold-1 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "steps" \
    --eval_accumulation_steps 1 \
    --eval_steps 0.1 \
    --save_strategy "epoch" \
    --save_steps 1 \
    --save_total_limit 10 \
    --learning_rate 5e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 0.001 \
    --gradient_checkpointing False \
    --dataloader_pin_memory True \
    --dataloader_num_workers 4 \
    --report_to none
# ```# filepath: /home/hoangnv/AICD_HA/SPINE/train_axial_spine.sh
# # ...existing code...
# #!/usr/bin/env bash
# set -euo pipefail

# ENV_PATH="/home/hoangnv/anaconda3/envs/mri"
# PYTHON_EXE="$ENV_PATH/bin/python"

# # Change directory to M3D
# cd "/home/hoangnv/AICD_HA/src/SPINE/M3D"

# # Run custom_train.py for Axial data
# "$PYTHON_EXE" custom_train.py \
#     --version v0 \
#     --model_name_or_path microsoft/Phi-3-mini-4k-instruct \
#     --model_type phi3 \
#     --lora_enable True \
#     --vision_tower vit3d \
#     --pretrain_mm_mlp_adapter /home/hoangnv/AICD_HA/src/SPINE/weights/mm_projector.bin \
#     --pretrain_vision_model /home/hoangnv/AICD_HA/src/SPINE/weights/pretrained_ViT.bin \
#     --data_root /home/hoangnv/AICD_HA/src/SPINE/ \
#     --amos_train_cap_data_path /home/hoangnv/AICD_HA/src/SPINE/src/kfold_splits/t1_t2_composite/fold_1_image/train.csv \
#     --amos_validation_cap_data_path /home/hoangnv/AICD_HA/src/SPINE/src/kfold_splits/t1_t2_composite/fold_1_image/val.csv \
#     --bf16 True \
#     --output_dir ./output/LaMed-finetune-axial-t1-t2-fold-1 \
#     --num_train_epochs 2 \
#     --per_device_train_batch_size 4 \
#     --per_device_eval_batch_size 4 \
#     --gradient_accumulation_steps 1 \
#     --evaluation_strategy "steps" \
#     --eval_accumulation_steps 1 \
#     --eval_steps 0.1 \
#     --save_strategy "epoch" \
#     --save_steps 1 \
#     --save_total_limit 10 \
#     --learning_rate 5e-4 \
#     --weight_decay 0. \
#     --warmup_ratio 0.03 \
#     --lr_scheduler_type "cosine" \
#     --logging_steps 0.001 \
#     --gradient_checkpointing False \
#     --dataloader_pin_memory True \
#     --dataloader_num_workers 4 \
#     --report_to none