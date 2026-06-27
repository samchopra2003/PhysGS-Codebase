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

def main():
    root_dir = Path("/home/Downloads/cloth_10")
    csv_path = "/home/Downloads/material_properties/material_props/matprop.xlsx"
    scenes = root_dir / "scenes"

    df = pd.read_excel(csv_path, sheet_name='Sheet1')

    print(df.head())
    print(df.columns)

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
    
    # print(masked_object_dict)
    # print(conf_dict)

    # # name = "carpet (in drawer scene)"
    # # context = match.group(1) if match else None
    # for i in range(len(object_list)):
    #     match = re.search(r"in\s+([a-zA-Z_]+)\s+scene", object_list[i])
    #     object_list[i] = match.group(1) if match else object_list[i]

    data_path = Path(scenes)
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    preds = []
    gts = []
    for scene_dir in scene_dirs:
        # scene_name = os.path.basename(str(scene_dir)).split("_")[0]
        # scene_name = os.path.basename(str(scene_dir)).rsplit("_", 1)[0]
        # if scene_name not in object_list or not scene_name == "drawer":
        scene_name = scene_dir.name
        # if scene_name not in object_list:
        #     continue
        print("scene_name: ", scene_name)
        lol

        obj_inds = []
        for i in range(len(object_list)):
            if scene_name == object_list[i]:
                obj_inds.append(i)

        for df_ind in obj_inds:
            # df_ind = object_list.index(scene_name)
            df_ind_img = filename_list[df_ind] + ".png"
            # print(df_ind_img)
            x = i_list[df_ind]
            y = j_list[df_ind]
            prop_ind = (y, x)
            gt_prop_val = friction_list_1[df_ind]
            use_shore_A = False
            if math.isnan(gt_prop_val):
                gt_prop_val = friction_list_2[df_ind]
                use_shore_A = True

            mask_image_path = scene_dir / "images" / df_ind_img
            if not mask_image_path.exists():
                df_ind_img = filename_list[df_ind] + ".jpg"
                mask_image_path = scene_dir / "images" / df_ind_img
            
            if use_shore_A:
                legend_path = scene_dir / "legend_hardness_a.txt"
            else:
                legend_path = scene_dir / "legend_hardness_d.txt"
            # Load JSON
            with open(legend_path, "r") as f:
                data = json.load(f)

            # Parse into useful structures
            rgb_to_property = {}
            for material, (rgba, property_str) in data.items():
                rgb = tuple(np.array(rgba[:3]) * 255)           # scale to 0–255
                rgb_uint8 = tuple(np.uint8(round(c)) for c in rgb)  # cast to uint8
                try:
                    property = float(property_str)
                except:
                    continue
                rgb_to_property[rgb_uint8] = property
                # print("material, rgb: ", material, rgb_uint8)

            # print(rgb_to_property)

            img = cv2.imread(mask_image_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # cv2.imwrite("seg_map.png", img_rgb)
            # Reshape to a list of RGB triplets
            pixels = img_rgb.reshape(-1, 3)
            # Find unique colors
            unique_colors = np.unique(pixels, axis=0)

            # Initialize density map
            property_map = np.zeros((img_rgb.shape[0], img_rgb.shape[1]), dtype=np.float32)

            # Fill density map pixel-wise
            for rgb, density in rgb_to_property.items():
                mask = np.all(img_rgb == np.array(rgb, dtype=np.uint8), axis=-1)
                property_map[mask] = density

            # # Optionally visualize or save
            # print("Property map created with shape:", property_map.shape)
            print("Unique densities:", np.unique(property_map))

            pred_prop_val = property_map[prop_ind]
            if pred_prop_val == 0:
                pred_prop_val = 90
            print("predicted property value: ", pred_prop_val)
            print("ground truth property value: ", gt_prop_val)

            preds.append(pred_prop_val)
            gts.append(gt_prop_val)
            # # Save as grayscale image (optional)
            # cv2.imwrite("density_map.png", (property_map / np.max(property_map) * 255).astype(np.uint8))
    
    preds = np.array(preds)
    gts = np.array(gts)
    preds = np.column_stack((preds, preds))
    # print(preds.shape, gts.shape)

    print("\n")
    show_metrics(preds, gts)


if __name__ == "__main__":
    main()
