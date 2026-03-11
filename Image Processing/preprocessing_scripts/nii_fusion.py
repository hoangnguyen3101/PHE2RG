import os
import nibabel as nib
import numpy as np
import cv2
from tqdm import tqdm
from .utils import get_patient_id_and_type, normalize_slice

def fuse_nii_volumes(images_folder, masks_folder, output_folder):
    """Fuse T1 and T2 NIfTI volumes with T1 mask"""
    os.makedirs(output_folder, exist_ok=True)

    # Collect T1 and T2 image file paths
    patient_files = {}
    for f in os.listdir(images_folder):
        if f.endswith(".nii") or f.endswith(".nii.gz"):
            pid, modality = get_patient_id_and_type(f)
            if pid is None or modality is None:
                print(f"Skipping invalid filename: {f}")
                continue
            if pid not in patient_files:
                patient_files[pid] = {}
            patient_files[pid][modality] = os.path.join(images_folder, f)

    # Collect T1 masks only from the mask folder
    mask_files = {}
    for f in os.listdir(masks_folder):
        if f.endswith(".nii") or f.endswith(".nii.gz"):
            pid, modality = get_patient_id_and_type(f)
            if modality == "t1":  # TAKE ONLY T1 MASK
                mask_files[pid] = os.path.join(masks_folder, f)

    # Find valid patients
    valid_patients = [pid for pid in patient_files if "t1" in patient_files[pid] and "t2" in patient_files[pid] and pid in mask_files]

    print(f"Total patients with T1, T2, and T1 mask found: {len(valid_patients)}")

    # Process each patient
    for pid in tqdm(valid_patients, desc="Processing patients"):
        t1_path = patient_files[pid]["t1"]
        t2_path = patient_files[pid]["t2"]
        mask_path = mask_files[pid]  # only T1 mask

        # Load 3D volumes
        t1_img = nib.load(t1_path)
        t2_img = nib.load(t2_path)
        mask_img = nib.load(mask_path)

        t1_volume = t1_img.get_fdata()
        t2_volume = t2_img.get_fdata()
        mask_volume = mask_img.get_fdata()

        # Align slices (D)
        min_D = min(t1_volume.shape[2], t2_volume.shape[2], mask_volume.shape[2])
        t1_volume = t1_volume[:, :, :min_D]
        t2_volume = t2_volume[:, :, :min_D]
        mask_volume = mask_volume[:, :, :min_D]

        # Transpose to (D, H, W)
        t1_volume = np.transpose(t1_volume, (2, 0, 1))
        t2_volume = np.transpose(t2_volume, (2, 0, 1))
        mask_volume = np.transpose(mask_volume, (2, 0, 1))

        D, H, W = t1_volume.shape
        fused_slices = []

        for i in range(D):
            t1_slice = normalize_slice(t1_volume[i])
            t2_slice = normalize_slice(t2_volume[i])
            mask_slice = normalize_slice(mask_volume[i])

            # Check shape consistency and resize if needed
            target_shape = t1_slice.shape[::-1]  # (W, H)
            if t2_slice.shape != t1_slice.shape:
                t2_slice = cv2.resize(t2_slice, target_shape, interpolation=cv2.INTER_LINEAR)
            if mask_slice.shape != t1_slice.shape:
                mask_slice = cv2.resize(mask_slice, target_shape, interpolation=cv2.INTER_NEAREST)

            # Fusion using weighted averaging
            fused_slice = cv2.addWeighted(t1_slice, 1/3, t2_slice, 1/3, 0)
            fused_slice = cv2.addWeighted(fused_slice, 1, mask_slice, 1/2, 0)

            fused_slices.append(fused_slice.astype(np.float32))

        fused_volume = np.stack(fused_slices, axis=0)  # (D, H, W)

        # Transpose back to (H, W, D) for NIfTI saving
        fused_volume = np.transpose(fused_volume, (1, 2, 0))

        # Save the fused volume
        fused_img = nib.Nifti1Image(fused_volume, affine=t1_img.affine)
        output_path = os.path.join(output_folder, f"{pid}_fused.nii.gz")
        nib.save(fused_img, output_path)

        print(f"Saved fused volume for patient {pid} at {output_path} with shape {fused_volume.shape}")

    print(f"\n Completed fusion for {len(valid_patients)} patients ")