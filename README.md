# SPINE: Segmentation-guided Processing and Integration of multimodal spinal MRI for Natural-language Enhanced report generation

We propose **SPINE**, a segmentation-guided, multimodal framework for generating spinal MRI reports using 3D vision–language models. The framework integrates **T1- and T2-weighted MRI** with **anatomical segmentation** to enhance spatial and contextual understanding of spinal structures.

---

## About the Project

SPINE leverages multimodal input (T1, T2, and segmentation) to generate radiology reports for spinal MRI. Experiments were conducted on two public datasets: **515 axial** and **190 sagittal** cases. Three input configurations were explored, with **T1+T2+segmentation (V3)** achieving the best performance on the axial dataset.

For sagittal data, structured gradings were converted into narrative reports using GPT-4o and Grok-3, enabling controlled language generation. Structured supervision improved semantic consistency and accuracy.

---

## Directory Structure

```
SPINE/
├── dataset/                          # Toàn bộ dữ liệu
│   ├── images_mha/                   # Ảnh MHA gốc
│   ├── images_nii/                   # Ảnh NIfTI (T1, T2 riêng lẻ)
│   ├── masks_nii/                    # Masks segmentation
│   ├── output_fused/                 # Ảnh đã fuse (T1+T2+Mask) → đầu vào model
│   ├── t1_t2_composite_axial_3D/     # Ảnh composite axial 3D
│   ├── 05_Final_Ground_Truth_Data/   # Ground truth gốc
│   └── Report/                       # Báo cáo và phân chia dữ liệu
│       ├── Radiologists_Report.csv
│       ├── S1_composite_images_notes_gpt.csv
│       ├── S1_composite_images_notes_grok.csv
│       ├── t1_t2_composite_Radiologists_Report.csv
│       └── kfold_splits/             # Phân chia K-Fold
│           ├── S1_composite_gpt/     # Report GPT-4o (5 folds)
│           │   └── fold_{1..5}_image/  → train.csv, val.csv, test.csv
│           ├── S1_composite_grok/    # Report Grok-3 (5 folds)
│           │   └── fold_{1..5}_image/  → train.csv, val.csv, test.csv
│           └── t1_t2_composite/      # Axial dataset (10 folds)
│               └── fold_{1..10}_image/ → train.csv, val.csv, test.csv
│
├── src/                              # Source code chính
│   ├── custom_train.py               # Script training chính
│   ├── multi_dataset.py              # Dataset classes (SpineCapDataset, SpineCapSegDataset)
│   ├── prompt_templates.py           # Prompt templates cho báo cáo
│   ├── finetune_lora.sh              # Script chạy fine-tuning LoRA
│   ├── demo_csv.py                   # Script evaluation/inference
│   ├── merge_lora_weights_and_save_hf_model.py  # Merge LoRA weights
│   ├── convert_mha_to_nii.py         # Chuyển đổi MHA → NIfTI
│   └── process_png2nii.py            # Chuyển đổi PNG → NIfTI
│
├── Image Processing/                 # Tiền xử lý ảnh
│   ├── preprocessing_images.ipynb    # Notebook xử lý ảnh (server)
│   ├── preprocessing_images_local.ipynb  # Notebook xử lý ảnh (local)
│   └── preprocessing_scripts/        # Scripts mô-đun hóa
│       ├── batch_processing.py       # Xử lý hàng loạt ảnh composite
│       ├── nii_fusion.py             # Hợp nhất T1, T2, Mask → fused volume
│       ├── kfold_split.py            # Tạo phân chia k-fold
│       ├── data_assignment.py        # Gán image_path cho báo cáo
│       ├── fused_assignment.py       # Gán đường dẫn ảnh fused
│       ├── data_merge.py             # Gộp CSV theo case_id
│       ├── image_processing.py       # Tải, tách kênh, hiển thị ảnh
│       ├── file_analysis.py          # Phân tích file theo modality
│       └── sort_csv.py               # Sắp xếp CSV theo số case
│
├── M3D/                              # Framework M3D (base model)
│   ├── LaMed/                        # LaMed model architecture
│   ├── Bench/                        # Benchmark evaluation metrics
│   └── Data/                         # Data utilities
│
├── weights/                          # Pretrained weights
│   ├── mm_projector.bin              # Multi-modal projector
│   └── pretrained_ViT.bin            # Vision Transformer 3D
│
├── output/                           # Kết quả training
├── modify_m3d.sh                     # Copy source code vào M3D framework
├── requirements.txt                  # Python dependencies
└── README.md
```

---

## Cài đặt

### 1. Tạo môi trường

```bash
conda create -n spine python=3.10 -y
conda activate spine
```

### 2. Cài đặt dependencies

```bash
cd /home/hoangnv/AICD_HA/SPINE
pip install -r requirements.txt
```

### 3. Khởi tạo M3D framework

Copy các file source code vào đúng vị trí trong M3D:

```bash
bash modify_m3d.sh
```

> **Lưu ý:** Chạy lại lệnh này mỗi khi thay đổi code trong `src/`.

---

## Quy trình xử lý

### Bước 1: Tiền xử lý ảnh

#### 1a. Chuyển đổi ảnh MHA → NIfTI

```bash
python src/convert_mha_to_nii.py
```

#### 1b. Xử lý hàng loạt ảnh composite

```python
from preprocessing_scripts.batch_processing import batch_process_composite_images

batch_process_composite_images(
    base_path="dataset/images_mha",
    output_T1="dataset/images_nii/T1",
    output_T2="dataset/images_nii/T2",
    output_T1_T2="dataset/t1_t2_composite_axial_3D"
)
```

#### 1c. Hợp nhất ảnh (T1 + T2 + Mask)

```python
from preprocessing_scripts.nii_fusion import fuse_nii_volumes

# Fuse T1, T2, và mask thành 1 volume
# Output: dataset/output_fused/{id}_fused.nii.gz
```

#### 1d. Tạo phân chia K-Fold

```python
from preprocessing_scripts.kfold_split import create_kfold_splits

create_kfold_splits(
    csv_path="dataset/Report/S1_composite_images_notes_gpt.csv",
    output_dir="dataset/Report/kfold_splits/S1_composite_gpt",
    n_splits=5
)
```

Hoặc sử dụng các notebook:
- `Image Processing/preprocessing_images.ipynb` (server)
- `Image Processing/preprocessing_images_local.ipynb` (local)

---

### Bước 2: Training (Fine-tuning LoRA)

#### 2a. Cấu hình `src/finetune_lora.sh`

Sửa các tham số trong file theo nhu cầu:

```bash
# Đường dẫn dữ liệu
--data_root /home/hoangnv/AICD_HA/SPINE
--amos_train_cap_data_path /home/hoangnv/AICD_HA/SPINE/dataset/Report/kfold_splits/<REPORT_TYPE>/<FOLD>/train.csv
--amos_validation_cap_data_path /home/hoangnv/AICD_HA/SPINE/dataset/Report/kfold_splits/<REPORT_TYPE>/<FOLD>/val.csv

# Output
--output_dir ./output/LaMed-finetune-<EXPERIMENT_NAME>

# Hyperparameters
--num_train_epochs 2
--per_device_train_batch_size 2
--learning_rate 5e-4
```

Trong đó `<REPORT_TYPE>` là một trong:
- `S1_composite_gpt` — Report GPT-4o (sagittal, 5 folds)
- `S1_composite_grok` — Report Grok-3 (sagittal, 5 folds)
- `t1_t2_composite` — Axial dataset (10 folds)

#### 2b. Chạy training

```bash
cd /home/hoangnv/AICD_HA/SPINE
bash src/finetune_lora.sh
```

Output sẽ được lưu tại `./output/<EXPERIMENT_NAME>/` bao gồm:
- `pytorch_model.bin` — LoRA weights
- Training logs

---

### Bước 3: Merge LoRA Weights

Sau khi training xong, merge LoRA adapter vào model gốc:

```bash
cd /home/hoangnv/AICD_HA/SPINE/M3D

export PYTHONPATH=$PYTHONPATH:/home/hoangnv/AICD_HA/SPINE/M3D

python merge_lora_weights_and_save_hf_model.py \
    --version v0 \
    --model_type phi3 \
    --model_with_lora /home/hoangnv/AICD_HA/SPINE/output/<EXPERIMENT_NAME>/pytorch_model.bin \
    --output_dir ./models/<MERGED_MODEL_NAME>
```

Output:
- `merged_model.bin` — Model weights đã merge
- `config.json`, `tokenizer.json` — Config và tokenizer

---

### Bước 4: Evaluation / Inference

Chạy inference trên tập test để sinh báo cáo:

```bash
cd /home/hoangnv/AICD_HA/SPINE/M3D

export PYTHONPATH=$PYTHONPATH:/home/hoangnv/AICD_HA/SPINE/M3D

python demo_csv.py \
    --model_name_or_path ./models/<MERGED_MODEL_NAME> \
    --data_root /home/hoangnv/AICD_HA/SPINE \
    --amos_validation_cap_data_path /home/hoangnv/AICD_HA/SPINE/dataset/Report/kfold_splits/<REPORT_TYPE>/<FOLD>/test.csv \
    --output_dir ./eval_results/<EXPERIMENT_NAME>
```

Output: `eval_caption.csv` chứa:

| Question | Ground Truth | Prediction |
|----------|-------------|------------|
| Prompt | Báo cáo chuẩn | Báo cáo sinh ra |

---

## Định dạng CSV

Mỗi file CSV trong `kfold_splits` có 3 cột:

| Cột | Mô tả | Ví dụ |
|-----|--------|-------|
| `case_id` | ID bệnh nhân | `S1_81` |
| `image_path` | Đường dẫn tương đối tới ảnh (từ `data_root`) | `dataset/output_fused/81_fused.nii.gz` |
| `Clinician's Notes` | Báo cáo y khoa | `"Imaging suggests..."` |

> **Quan trọng:** `image_path` phải là đường dẫn **tương đối** (không bắt đầu bằng `/`). Code sẽ nối `data_root` + `image_path` để tạo đường dẫn đầy đủ.

---

## Datasets

- **Axial dataset**: 515 bệnh nhân — [Download](https://doi.org/10.17632/zbf6b4pttk.2)
- **Sagittal dataset**: 190 bệnh nhân — [Download](https://zenodo.org/records/10159290)

## Acknowledgements

This project builds upon open source projects:

- [M3D](https://github.com/BAAI-DCAI/M3D) — Advancing 3D Medical Image Analysis with Multi-Modal Large Language Models
- [LLaVA](https://github.com/haotian-liu/LLaVA) — Large Language and Vision Assistant

We thank the original authors for making their work and weights publicly available.
