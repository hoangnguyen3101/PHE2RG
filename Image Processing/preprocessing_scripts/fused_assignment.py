import os
import pandas as pd

def assign_paths_to_fused_images(image_dir, report_csv, output_csv):
    """Assign paths to fused images based on reports"""
    # Load the report CSV into a DataFrame
    report_df = pd.read_csv(report_csv)

    # Ensure patient_ID is treated as string for consistent matching
    report_df["case_id"] = report_df["case_id"].astype(str)

    data = []

    # Iterate through image files
    for file_name in os.listdir(image_dir):
        if file_name.endswith("_fused.nii.gz"):
            id = file_name.replace("_fused.nii.gz", "")
            S1_ID = f"S1_{id}"
            image_path = os.path.join(image_dir, file_name)

            # Find the matching report row
            notes = ""
            matched_row = report_df[report_df["case_id"] == S1_ID]
            print(f"File ID: {id}, Matching rows: {len(matched_row)}")
            if not matched_row.empty:
                notes = matched_row.iloc[0]["Clinician's Notes"]

            # Append the record
            data.append({
                "case_id": S1_ID,
                "image_path": image_path,
                "Clinician's Notes": notes
            })

    # Save the result to CSV
    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"CSV saved to {output_csv}")