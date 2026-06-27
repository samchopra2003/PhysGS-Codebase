import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pathlib import Path
import os
import re
import json
import cv2
import math
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.abo_500.evaluation import show_metrics


import re
# pattern: [material, friction, stiffness, something]
# regex for [material, friction, stiffness, something]
# property_re = re.compile(
#     r"\[[^,\]]+,\s*([+-]?\d*\.?\d+),\s*([+-]?\d*\.?\d+),\s*([+-]?\d*\.?\d+)\]"
# )

# # regex to extract the filename before the first comma
# filename_re = re.compile(r"^(.*?\.png)")

# def extract_stiffness_from_line(line: str):
#     # ---- extract filename ----
#     fmatch = filename_re.search(line)
#     if not fmatch:
#         return None

#     filename = fmatch.group(1)

#     # only accept lines ending in 00.png
#     if not filename.endswith("00.png"):
#         return None

#     # ---- extract stiffness ----
#     pmatch = property_re.search(line)
#     if not pmatch:
#         return None

#     stiffness = float(pmatch.group(2))  # second numeric field
#     return stiffness


# matches: [material, friction, stiffness, something]
property_re = re.compile(
    r"\[[^,\]]+,\s*([+-]?\d*\.?\d+),\s*([+-]?\d*\.?\d+),\s*([+-]?\d*\.?\d+)\]"
)

# matches any .png file before first comma
filename_re = re.compile(r"^(.*?\.png)")

def extract_stiffness_from_line(line: str):
    # ---- Extract filename ----
    fmatch = filename_re.search(line)
    if not fmatch:
        return None

    filename = fmatch.group(1)

    # ---- Accept only first-view files ending with "00.png" ----
    # supports: images_rgb/00.png   OR   gpt_input/00/00.png
    if not filename.endswith("00.png"):
        return None

    # ---- Extract stiffness inside [..] ----
    pmatch = property_re.search(line)
    if not pmatch:
        return None

    stiffness = float(pmatch.group(2))  # second numeric field
    return stiffness


def main():
    root_dir = Path("/home/Downloads/cloth_10")
    csv_path = "/home/Downloads/material_properties/material_props/matprop.xlsx"
    scenes = root_dir / "scenes"

    df = pd.read_excel(csv_path, sheet_name='Sheet1')

    print(df.head())
    # print(df.columns)

    object_list = df["Fabric Number"].tolist()
    conf_rating = df['Confidence Rating (1 thru 4, where 1 is best-fit)'].tolist()
    property_list = df["Bending Stiffness (lbf-in2)"].tolist()

    # print("conf_rating: ", conf_rating)
    # print("object_list: ", object_list)

    masked_object_dict = {}
    conf_dict = {}
    for ind, obj in enumerate(object_list):
        if obj not in masked_object_dict:
            masked_object_dict[obj] = property_list[ind]
            conf_dict[obj] = conf_rating[ind]
        else:
            if conf_rating[ind] < conf_dict[obj]:
                masked_object_dict[obj] = property_list[ind]
                conf_dict[obj] = conf_rating[ind]

    data_path = Path(scenes)
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    preds = []
    gts = []
    for scene_dir in scene_dirs:
        scene_name = scene_dir.name
        legend_file = scene_dir / "gpt_out_conf" / "00.txt"
        with open(legend_file) as f:
            for line in f:
                stiffness = extract_stiffness_from_line(line)
                break

        print("scene_name: ", scene_name)
        num = int(scene_name.split("_")[1])
        gt_val = masked_object_dict[num]
        # print("gt_val: ", gt_val)
        # print("pred: ", stiffness)
        preds.append(stiffness)
        gts.append(gt_val)
    
    preds = np.array(preds)
    gts = np.array(gts)
    preds = np.column_stack((preds, preds))
    # print(preds.shape, gts.shape)

    print("\n")
    show_metrics(preds, gts)


if __name__ == "__main__":
    main()
