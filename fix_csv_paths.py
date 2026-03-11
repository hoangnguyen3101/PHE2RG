#!/usr/bin/env python
"""
Standalone script to normalize file paths in CSV files.
Converts Windows absolute paths to relative paths.
This should be run once before training to fix all CSV files in the dataset.

Usage:
    python fix_csv_paths.py
"""

import os
import re
import pandas as pd
import glob


def normalize_path(path):
    """
    Normalize file paths from Windows or cross-platform formats to Unix-style relative paths.
    
    Examples:
        'D:/Applied_AI_lab/AICD_HA/src/SPINE/dataset/output_fused/71_fused.nii.gz' 
        -> 'dataset/output_fused/71_fused.nii.gz'
    """
    if not isinstance(path, str):
        return path
    
    # Convert backslashes to forward slashes
    path = path.replace('\\', '/')
    
    # Remove drive letter prefix (e.g., D:, C:)
    path = re.sub(r'^[A-Za-z]:', '', path)
    
    # Remove leading slashes
    path = path.lstrip('/')
    
    # Remove any prefix up to and including 'SPINE/' (handles absolute Windows paths)
    spine_idx = path.rfind('SPINE/')
    if spine_idx != -1:
        path = path[spine_idx + len('SPINE/'):]
    
    return path


def fix_csv_file(csv_path):
    """
    Fix paths in a CSV file and save it back.
    Returns number of paths fixed.
    """
    print(f"\nProcessing: {csv_path}")
    
    df = pd.read_csv(csv_path)
    paths_fixed = 0
    
    # Check for image_path column
    if 'image_path' in df.columns:
        original_paths = df['image_path'].copy()
        df['image_path'] = df['image_path'].apply(normalize_path)
        
        # Count how many were changed
        changed = (original_paths != df['image_path']).sum()
        if changed > 0:
            paths_fixed += changed
            print(f"  - Fixed {changed} image_path entries")
            
            # Show first few examples
            for i in range(min(3, changed)):
                idx = (original_paths != df['image_path']).idxmax()
                if idx is not None:
                    print(f"    > {original_paths[idx]} -> {df['image_path'][idx]}")
                    original_paths[idx] = None
    
    # Check for mask_path column
    if 'mask_path' in df.columns:
        original_paths = df['mask_path'].copy()
        df['mask_path'] = df['mask_path'].apply(normalize_path)
        
        changed = (original_paths != df['mask_path']).sum()
        if changed > 0:
            paths_fixed += changed
            print(f"  - Fixed {changed} mask_path entries")
            
            # Show first few examples
            for i in range(min(3, changed)):
                idx = (original_paths != df['mask_path']).idxmax()
                if idx is not None:
                    print(f"    > {original_paths[idx]} -> {df['mask_path'][idx]}")
                    original_paths[idx] = None
    
    # Save fixed CSV
    if paths_fixed > 0:
        df.to_csv(csv_path, index=False)
        print(f"  ✓ Saved fixed CSV with {paths_fixed} path corrections")
    
    return paths_fixed


def main():
    """Find and fix all CSV files in kfold_splits directory."""
    
    # Get the directory where this script is (should be SPINE/fix_csv_paths.py)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    spine_dir = script_dir  # This is the SPINE directory
    
    # kfold_splits is in SPINE/src/kfold_splits
    kfold_dir = os.path.join(spine_dir, 'src', 'kfold_splits')
    
    if not os.path.exists(kfold_dir):
        print(f"Error: kfold_splits directory not found at {kfold_dir}")
        return
    
    print(f"Searching for CSV files in: {kfold_dir}")
    
    csv_files = glob.glob(os.path.join(kfold_dir, '**', '*.csv'), recursive=True)
    
    if not csv_files:
        print("No CSV files found.")
        return
    
    print(f"Found {len(csv_files)} CSV files to process\n")
    print("=" * 70)
    
    total_fixed = 0
    for csv_path in sorted(csv_files):
        fixed = fix_csv_file(csv_path)
        total_fixed += fixed
    
    print("=" * 70)
    print(f"\nSummary: Fixed {total_fixed} total path entries across all files")
    
    if total_fixed > 0:
        print("\n✓ CSV files have been normalized and saved.")
        print("You can now run training normally with 'bash src/finetune_lora.sh'")
    else:
        print("\n✓ No path corrections needed - all paths are already normalized.")


if __name__ == '__main__':
    main()
