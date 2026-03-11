import os
import pydicom
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm


# reader = sitk.ImageSeriesReader()
folder = "/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_t9/BUI_THI_SAU_20251011/Ax T2"

# series_ids = reader.GetGDCMSeriesIDs(dicom_folder)

# for sid in series_ids:
#     files = reader.GetGDCMSeriesFileNames(dicom_folder, sid)

# import pydicom
# ds = pydicom.dcmread("/home/hoangnv/AICD_HA/SPINE/dataset/MRI_Spine_t9/BUI_THI_SAU_20251011/Ax T2/image-00000.dcm")
# print(ds.SeriesInstanceUID)

# folder = "AX T2"

uids = set()

for f in os.listdir(folder):

    path = os.path.join(folder, f)

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        uids.add(ds.SeriesInstanceUID)
    except:
        pass

print("Number of series:", len(uids))
print("UIDs:", uids)