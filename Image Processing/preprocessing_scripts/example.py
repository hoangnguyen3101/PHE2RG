#!/usr/bin/env python3
"""
Example script demonstrating usage of preprocessing modules.
"""

import os

# Example usage of the modules
if __name__ == "__main__":
    # Import modules
    from preprocessing_scripts.batch_processing import batch_process_composite_images
    from preprocessing_scripts.data_assignment import assign_image_paths_to_reports
    from preprocessing_scripts.kfold_split import create_kfold_splits
    from preprocessing_scripts.nii_fusion import fuse_nii_volumes
    from preprocessing_scripts.file_analysis import analyze_files_in_folder
    from preprocessing_scripts.sort_csv import sort_csv_by_case_number

    # Example paths (adjust to your actual paths)
    base_path = "D:/Applied_AI_lab/AICD_HA/src/SPINE/dataset/05_Final_Ground_Truth_Data"
    output_T1 = os.path.join(base_path, "T1_composite")
    output_T2 = os.path.join(base_path, "T2_composite")
    output_T1_T2 = os.path.join(base_path, "T1_T2_composite")

    # Batch process composite images
    # batch_process_composite_images(base_path, output_T1, output_T2, output_T1_T2)

    # Assign image paths to reports
    # assign_image_paths_to_reports(image_folder, report_csv_path, output_csv_path)

    # Create k-fold splits
    # create_kfold_splits(csv_path, output_dir, n_splits=10)

    # Fuse NIfTI volumes
    # fuse_nii_volumes(images_folder, masks_folder, output_folder)

    # Analyze files
    # analyze_files_in_folder(folder_path)

    # Sort CSV
    # sort_csv_by_case_number(csv_path, output_csv)

    print("Example script completed. Uncomment and adjust paths to run specific functions.")