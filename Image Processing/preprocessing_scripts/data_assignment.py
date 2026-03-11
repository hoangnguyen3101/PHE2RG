import os
import pandas as pd
from .utils import extract_case_id

def assign_image_paths_to_reports(image_folder, report_csv_path, output_csv_path):
    """Assign image paths to reports based on case_id"""
    df = pd.read_excel(report_csv_path).dropna()

    # Fill in missing reports
    df["Clinician's Notes"] = df["Clinician's Notes"]

    df['case_id'] = df['Patient ID'].apply(lambda x: f"C1_{int(x):04d}")

    df = df[df["Clinician's Notes"].str.strip().astype(bool)]
    print(f"After filtering empty notes: {len(df)} rows")

    df = df.drop(columns=['Patient ID'])

    # Build mapping from image filenames
    image_files = [f for f in os.listdir(image_folder) if f.endswith('.nii.gz')]
    print(f"Total image files found: {len(image_files)}")
    case_to_image_path = {extract_case_id(f): os.path.join(image_folder, f) for f in image_files}

    # Show a few mapped keys
    print(f"Example case_id path: {list(case_to_image_path.items())[:5]}")

    # Map image paths
    df['image_path'] = df['case_id'].map(case_to_image_path)

    # Show unmatched
    unmatched = df[df['image_path'].isnull()]
    if not unmatched.empty:
        print(f"{len(unmatched)} case_ids had no matching image:")
        print(unmatched['case_id'].unique()[:10])

    df = df.dropna(subset=['image_path'])
    print(f"Final matched rows: {len(df)}")

    df.to_csv(output_csv_path, index=False)
    print(f"Saved to: {output_csv_path}")