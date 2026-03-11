# missing slices
# duplicated slices
# spacing không đều
# nhiều series bị trộn
# orientation khác nhau
import os
import pydicom
import numpy as np
from tqdm import tqdm


def check_series(folder):

    dicom_files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.endswith(".dcm")
    ]

    if len(dicom_files) == 0:
        return None

    instance_numbers = []
    positions = []
    orientations = []
    series_uid = set()

    for f in dicom_files:

        ds = pydicom.dcmread(f, stop_before_pixels=True)

        instance_numbers.append(ds.get("InstanceNumber", None))

        pos = ds.get("ImagePositionPatient", None)
        if pos:
            positions.append(pos[2])  # z coordinate

        ori = ds.get("ImageOrientationPatient", None)
        if ori:
            orientations.append(tuple(np.round(ori, 3)))

        series_uid.add(ds.get("SeriesInstanceUID", "unknown"))

    report = {}

    # kiểm tra nhiều series
    report["multiple_series"] = len(series_uid) > 1

    # kiểm tra duplicate slice
    report["duplicate_instance"] = len(instance_numbers) != len(set(instance_numbers))

    # kiểm tra missing slice
    inst_sorted = sorted([x for x in instance_numbers if x is not None])
    missing = []

    for i in range(len(inst_sorted) - 1):
        if inst_sorted[i + 1] != inst_sorted[i] + 1:
            missing.append((inst_sorted[i], inst_sorted[i + 1]))

    report["missing_slices"] = missing

    # spacing check
    spacing_issue = False
    if len(positions) > 3:
        positions = sorted(positions)
        diffs = np.diff(positions)
        spacing_issue = np.std(diffs) > 0.5

    report["non_uniform_spacing"] = spacing_issue

    # orientation check
    report["mixed_orientation"] = len(set(orientations)) > 1

    return report


def scan_dataset(root):

    problems = []

    for study in tqdm(os.listdir(root)):

        study_path = os.path.join(root, study)

        if not os.path.isdir(study_path):
            continue

        for series in os.listdir(study_path):

            series_path = os.path.join(study_path, series)

            if not os.path.isdir(series_path):
                continue

            result = check_series(series_path)

            if result is None:
                continue

            if any(result.values()):

                problems.append({
                    "study": study,
                    "series": series,
                    **result
                })

    return problems


if __name__ == "__main__":

    dataset_path = "/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_t9"

    problems = scan_dataset(dataset_path)

    print("\nFound problematic series:\n")

    for p in problems:
        print(p)