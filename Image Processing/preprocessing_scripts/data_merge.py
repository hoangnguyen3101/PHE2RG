import pandas as pd

def merge_csv_files(paths_csv, notes_csv, output_csv):
    """Merge two CSV files based on case_id"""
    # Load the two source CSVs
    paths_df = pd.read_csv(paths_csv)   # contains: patient_id, clinical_notes
    notes_df = pd.read_csv(notes_csv)      # contains: patient_id, image_path

    # Ensure patient_id is string in both
    notes_df["case_id"] = notes_df["case_id"].astype(str)
    paths_df["case_id"] = paths_df["case_id"].astype(str)

    # Initialize new DataFrame
    merged_data = []

    # Loop through the path DataFrame
    for _, row in paths_df.iterrows():
        patient_id = row["case_id"]
        image_path = row["image_path"]

        # Find matching note from the notes DataFrame
        note_row = notes_df[notes_df["case_id"] == patient_id]

        if not note_row.empty:
            clinical_note = note_row.iloc[0]["Clinician's Notes"]
        else:
            clinical_note = "No note found"

        # Append to the new DataFrame as a dictionary
        merged_data.append({
            "case_id": patient_id,
            "image_path": image_path,
            "Clinician's Notes": clinical_note
        })

    # Create new DataFrame
    new_df = pd.DataFrame(merged_data)

    # Save to CSV
    new_df.to_csv(output_csv, index=False)

    print("New DataFrame saved as 'merged_dataframe.csv'")