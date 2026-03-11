import os
import numpy as np
import cv2 as cv

def extract_suffix(filename):
    """Extract suffix after first underscore (e.g., '0001_D3.png')"""
    return '_'.join(filename.split('_')[1:])

def extract_case_id(filename):
    """Extract case ID from filename"""
    return filename.split('_')[0]

def extract_case_number(case):
    """Extract numeric part from case_id for sorting"""
    try:
        return int(case.split("_")[1])
    except:
        return float("inf")

def normalize_slice(slice_):
    """Normalize slice to 0-255 range"""
    slice_ = slice_ - np.min(slice_)
    max_val = np.max(slice_)
    if max_val > 0:
        slice_ = slice_ / max_val
    return (slice_ * 255).astype(np.uint8)

def get_patient_id_and_type(filename):
    """Extract patient ID and modality from filename"""
    basename = os.path.basename(filename)
    parts = basename.split('_')
    if len(parts) < 2:
        return None, None  # invalid filename
    pid = parts[0]
    modality = parts[1].split('.')[0].lower()  # t1 or t2
    return pid, modality