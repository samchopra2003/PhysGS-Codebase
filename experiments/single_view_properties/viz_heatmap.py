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

from utils_sam.custom_cmap import get_parula

from experiments.abo_500.evaluation import show_metrics

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
import matplotlib.colors as colors

def save_simple_heatmap(
    heatmap,
    save_path,
    label="Expected Coefficient of Friction",
    cmap_name="turbo",
    show_colorbar=False,
    vmin=500,
    vmax=8000,   # <-- manual colorbar limits
):
    plt.figure(figsize=(6, 4))

    # Copy to avoid modifying the original
    heatmap = np.array(heatmap, copy=True)

    # Mask zeros (make them white)
    # masked_heatmap = np.ma.masked_where(heatmap == 0, heatmap)
    masked_heatmap = heatmap

    # Get chosen colormap and set masked values to white
    cmap = cm.get_cmap(cmap_name).copy()
    # cmap.set_bad(color="white")

    # Fix normalization so colormap is consistent even without colorbar
    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    # Plot the heatmap
    im = plt.imshow(masked_heatmap, cmap=cmap, norm=norm)
    plt.axis("off")

    # Optionally add colorbar
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(label, rotation=270, labelpad=15, fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close()

    # If colorbar should be hidden, crop the saved image
    if not show_colorbar:
        from PIL import Image
        img = Image.open(save_path)
        w, h = img.size
        # Crop out roughly the right 15% of the image (where colorbar sits)
        cropped = img.crop((0, 0, int(w * 0.85), h))
        cropped.save(save_path)

    # --- Separate HORIZONTAL colorbar image ---
    cbar_path = save_path.replace(".png", "_colorbar.png")
    fig, ax = plt.subplots(figsize=(4.5, 1.0))
    cb = plt.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax,
        orientation="horizontal",
    )
    cb.set_label(label, fontsize=11)
    cb.ax.tick_params(labelsize=9)
    plt.tight_layout()
    plt.savefig(cbar_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close()



def main():
    root_dir = Path("/home/Downloads/terrain_friction_dataset")
    scenes = root_dir / "scenes"
    desired_scene_dir = "Wood"

    data_path = Path(scenes)
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    preds = []
    gts = []
    for scene_dir in scene_dirs:
        # # scene_name = os.path.basename(str(scene_dir)).split("_")[0]
        # scene_name = os.path.basename(str(scene_dir)).rsplit("_", 1)[0]
        scene_name = scene_dir.name
        # if scene_name not in object_list or not scene_name == "drawer":
        if scene_name != desired_scene_dir:
            continue
        # img_name = scene_name + f"_{1:06d}.png"
        # img_name = "frame" + f"_{1:05d}.png"
        img_name = f"wood.png"
        mask_image_path = scene_dir / "seg_outs" / img_name
        print(mask_image_path.exists())
        
        legend_path = scene_dir / "legend_friction.txt"
        # Load JSON
        with open(legend_path, "r") as f:
            data = json.load(f)

        # Parse into useful structures
        rgb_to_property = {}
        rgb_to_material = {}
        for material, (rgba, property_str) in data.items():
            rgb = tuple(np.array(rgba[:3]) * 255)           # scale to 0–255
            rgb_uint8 = tuple(np.uint8(round(c)) for c in rgb)  # cast to uint8
            try:
                property = float(property_str)
            except:
                continue
            if rgb_uint8 in rgb_to_material.keys():
                continue
            rgb_to_property[rgb_uint8] = property
            rgb_to_material[rgb_uint8] = material
            print("material, rgb, property: ", material, rgb_uint8, property)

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
            print(rgb, density)
            mask = np.all(img_rgb == np.array(rgb, dtype=np.uint8), axis=-1)
            property_map[mask] = density


        # # Optionally visualize or save
        # print("Property map created with shape:", property_map.shape)
        # print("Unique densities:", np.unique(property_map))

        # print("predicted property value: ", pred_prop_val)
        # print("ground truth property value: ", gt_prop_val)
            
        # # Save as grayscale image (optional)
        # cv2.imwrite("density_map.png", (property_map / np.max(property_map) * 255).astype(np.uint8))
        # get_parula()
        save_simple_heatmap(property_map, "friction_map.png", "Friction Coefficient", cmap_name="magma", vmin=0, vmax=1)

if __name__ == "__main__":
    main()
