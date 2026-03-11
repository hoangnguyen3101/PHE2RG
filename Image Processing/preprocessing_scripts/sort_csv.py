import pandas as pd
from .utils import extract_case_number

def sort_csv_by_case_number(csv_path, output_csv):
    """Sort CSV by case number"""
    # Load your CSV
    df = pd.read_csv(csv_path)  # must have a column like 'case_id'

    # Ensure 'case_id' is a string
    df["case_id"] = df["case_id"].astype(str)

    # Create a new sort column
    df["case_number"] = df["case_id"].apply(extract_case_number)

    # Sort by the numeric part
    df_sorted = df.sort_values(by="case_number").drop(columns=["case_number"])

    # Save the sorted DataFrame (optional)
    df_sorted.to_csv(output_csv, index=False)

    print("Cases sorted successfully!")