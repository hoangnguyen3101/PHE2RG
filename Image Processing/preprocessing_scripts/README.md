# Scripts Tiền Xử Lý

Gói này chứa các script Python mô-đun được tái cấu trúc từ notebook Jupyter gốc cho các tác vụ xử lý ảnh liên quan đến bộ dữ liệu SPINE.

## Các Mô-đun

- `utils.py`: Các hàm tiện ích cho xử lý file và trích xuất dữ liệu.
- `image_processing.py`: Các hàm để tải, tách kênh và hiển thị ảnh.
- `batch_processing.py`: Xử lý hàng loạt ảnh composite.
- `data_assignment.py`: Gán đường dẫn ảnh cho báo cáo.
- `data_merge.py`: Gộp các file CSV dựa trên case_id.
- `kfold_split.py`: Tạo các phân chia k-fold cho đánh giá.
- `nii_fusion.py`: Hợp nhất các volume NIfTI (T1, T2 với mask).
- `fused_assignment.py`: Gán đường dẫn cho ảnh đã hợp nhất.
- `file_analysis.py`: Phân tích các file trong thư mục theo modality.
- `sort_csv.py`: Sắp xếp CSV theo số case.

## Cách Sử Dụng

Import các mô-đun cần thiết và gọi các hàm với tham số phù hợp. Ví dụ:

```python
from preprocessing_scripts.batch_processing import batch_process_composite_images
from preprocessing_scripts.kfold_split import create_kfold_splits

# Xử lý hàng loạt ảnh
batch_process_composite_images(base_path, output_T1, output_T2, output_T1_T2)

# Tạo phân chia k-fold
create_kfold_splits(csv_path, output_dir, n_splits=10)
```

Điều chỉnh đường dẫn và tham số theo bộ dữ liệu của bạn.