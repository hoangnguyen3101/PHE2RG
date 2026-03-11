import os
import pydicom
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm


def get_patient_id(dicom_file):
    ds = pydicom.dcmread(dicom_file, stop_before_pixels=True)
    return ds.get("PatientID", "unknown")


def dicom_to_nifti(dicom_folder, output_path):

    reader = sitk.ImageSeriesReader()

    series_ids = reader.GetGDCMSeriesIDs(dicom_folder)

    if not series_ids:
        return False

    series_files = reader.GetGDCMSeriesFileNames(dicom_folder, series_ids[0])
    reader.SetFileNames(series_files)

    image = reader.Execute()
    sitk.WriteImage(image, output_path)

    return True


def process_dataset(input_root, output_root, csv_path, duplicate_csv):

    rows = []
    duplicate_rows = []

    processed_patients = set(os.listdir(output_root))

    for study in tqdm(os.listdir(input_root)):

        study_path = os.path.join(input_root, study)

        if not os.path.isdir(study_path):
            continue

        patient_id = None

        for root, _, files in os.walk(study_path):
            for f in files:
                if f.endswith(".dcm"):
                    patient_id = get_patient_id(os.path.join(root, f))
                    break
            if patient_id:
                break

        if patient_id is None:
            continue

        # check duplicate
        if patient_id in processed_patients:

            duplicate_rows.append({
                "original_name": study,
                "patient_id": patient_id
            })

            continue

        processed_patients.add(patient_id)

        patient_folder = os.path.join(output_root, patient_id)
        os.makedirs(patient_folder, exist_ok=True)

        series_map = {
            "sag t1": "sagt1",
            "sag_t1": "sagt1",
            "sag t2": "sagt2",
            "sag_t2": "sagt2"
        }

        for series_folder in os.listdir(study_path):

            series_path = os.path.join(study_path, series_folder)

            if not os.path.isdir(series_path):
                continue

            series_name = series_folder.lower().strip()

            if series_name not in series_map:
                continue

            series_id = series_map[series_name]

            output_file = os.path.join(
                patient_folder,
                f"{patient_id}_{series_id}.nii.gz"
            )

            success = dicom_to_nifti(series_path, output_file)

            if success:
                rows.append({
                    "original_name": study,
                    "patient_id": patient_id,
                    "series_id": series_id
                })

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pd.DataFrame(duplicate_rows).to_csv(duplicate_csv, index=False)


if __name__ == "__main__":
    input_root = "/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_t9"
    output_root = "/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_phenikaa"
    csv_path = "/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_phenikaa/description_t9.csv"
    duplicate_csv = "/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_phenikaa/duplicate_patients.csv"
    os.makedirs(output_root, exist_ok=True)
    process_dataset(input_root, output_root, csv_path, duplicate_csv)
    print("Processing completed.")