import os
import nibabel as nib
import numpy as np
import pywt
import cv2
from tqdm import tqdm

# =============================
# Paths
# =============================
ROOT_DIR = "/home/hoangnv/AICD_HA/SPINE/dataset/images_nii"
OUT_DIR = "/home/hoangnv/AICD_HA/SPINE/dataset/output_fused_walet"

os.makedirs(OUT_DIR, exist_ok=True)


# =============================
# Normalization
# =============================
def zscore_normalize(volume):

    mean = np.mean(volume)
    std = np.std(volume)

    if std == 0:
        return volume

    return (volume - mean) / std


# =============================
# Align volumes (resize + depth)
# =============================
def align_volumes(vol1, vol2):

    # Align depth
    min_D = min(vol1.shape[2], vol2.shape[2])

    vol1 = vol1[:, :, :min_D]
    vol2 = vol2[:, :, :min_D]

    # (H,W,D) → (D,H,W)
    vol1 = np.transpose(vol1, (2,0,1))
    vol2 = np.transpose(vol2, (2,0,1))

    aligned1 = []
    aligned2 = []

    for i in range(min_D):

        s1 = vol1[i]
        s2 = vol2[i]

        if s1.shape != s2.shape:

            target_shape = s1.shape[::-1]

            s2 = cv2.resize(
                s2,
                target_shape,
                interpolation=cv2.INTER_LINEAR
            )

        aligned1.append(s1)
        aligned2.append(s2)

    aligned1 = np.stack(aligned1)
    aligned2 = np.stack(aligned2)

    # (D,H,W) → (H,W,D)
    aligned1 = np.transpose(aligned1,(1,2,0))
    aligned2 = np.transpose(aligned2,(1,2,0))

    return aligned1, aligned2


# =============================
# Wavelet fusion
# =============================
def wavelet_fusion_3d(vol1, vol2, wavelet='db2'):

    coeffs1 = pywt.dwtn(vol1, wavelet)
    coeffs2 = pywt.dwtn(vol2, wavelet)

    fused_coeffs = {}

    for key in coeffs1.keys():

        # Low-frequency
        if key == 'aaa':

            fused_coeffs[key] = (coeffs1[key] + coeffs2[key]) / 2

        # High-frequency
        else:

            fused_coeffs[key] = np.where(
                np.abs(coeffs1[key]) > np.abs(coeffs2[key]),
                coeffs1[key],
                coeffs2[key]
            )

    fused = pywt.idwtn(fused_coeffs, wavelet)

    return fused


# =============================
# Scan dataset
# =============================
all_files = os.listdir(ROOT_DIR)

t1_files = [f for f in all_files if f.endswith("_t1.nii.gz")]
t2_files = [f for f in all_files if f.endswith("_t2.nii.gz")]

t1_ids = set([f.replace("_t1.nii.gz","") for f in t1_files])
t2_ids = set([f.replace("_t2.nii.gz","") for f in t2_files])

# =============================
# Missing modality check
# =============================
t2_without_t1 = sorted(list(t2_ids - t1_ids))
t1_without_t2 = sorted(list(t1_ids - t2_ids))

print("\n========= DATASET REPORT =========")

print("Total T1 files:", len(t1_ids))
print("Total T2 files:", len(t2_ids))

print("\nT2 but no T1:", len(t2_without_t1))
for pid in t2_without_t1:
    print(pid + "_t2.nii.gz")

print("\nT1 but no T2:", len(t1_without_t2))
for pid in t1_without_t2:
    print(pid + "_t1.nii.gz")

# =============================
# Valid pairs
# =============================
valid_ids = sorted(list(t1_ids & t2_ids))

print("\nValid T1-T2 pairs:", len(valid_ids))
print("==================================\n")


# =============================
# Processing
# =============================
for s_id in tqdm(valid_ids, desc="Processing patients"):

    try:

        t1_path = os.path.join(ROOT_DIR, f"{s_id}_t1.nii.gz")
        t2_path = os.path.join(ROOT_DIR, f"{s_id}_t2.nii.gz")

        img1 = nib.load(t1_path)
        img2 = nib.load(t2_path)

        vol1 = img1.get_fdata()
        vol2 = img2.get_fdata()

        # Align shapes
        vol1, vol2 = align_volumes(vol1, vol2)

        # Normalize
        vol1 = zscore_normalize(vol1)
        vol2 = zscore_normalize(vol2)

        # Wavelet fusion
        fused_vol = wavelet_fusion_3d(vol1, vol2)

        # Fix small shape mismatch
        fused_vol = fused_vol[tuple(slice(0, s) for s in vol1.shape)]

        fused_img = nib.Nifti1Image(
            fused_vol,
            img1.affine,
            img1.header
        )

        output_path = os.path.join(
            OUT_DIR,
            f"{s_id}_fused.nii.gz"
        )

        nib.save(fused_img, output_path)

    except Exception as e:

        print(f"\nError at {s_id}: {e}")


print("\n======= Fusion Completed =======")