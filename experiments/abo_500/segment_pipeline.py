import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl

from utils_sam.vis_utils import (
    filter_and_process,
    filter_and_process_w_conf_new,
    make_legend,
    parse_material,
    parse_txt_file,
    parse_txt_file_w_conf_new,
    visualize_and_save_segmentation,
)


PALETTE_SIZE = 40
PALETTE = [mpl.cm.get_cmap("tab20", PALETTE_SIZE)(i) for i in range(PALETTE_SIZE)]
TERRAIN_IMAGE_NAMES = {
    "Carpet": "carpet",
    "Concrete": "concrete",
    "Flooring": "flooring",
    "HardRubber": "hard_rubber",
    "Pebbles": "pebbles",
    "Rocks": "rocks",
    "Wood": "wood",
}


def pick_color(name):
    idx = int(hashlib.md5(name.encode("utf-8")).hexdigest(), 16) % len(PALETTE)
    return PALETTE[idx]


def get_image_path(image_base, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        path = os.path.join(image_base, stem + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No image found for {stem} in {image_base}")


def sorted_seg_folders(vis_seg_base):
    folders = [
        f for f in os.listdir(vis_seg_base)
        if os.path.isdir(os.path.join(vis_seg_base, f))
    ]
    return sorted(
        folders,
        key=lambda x: int(re.search(r"_(\d+)$", x).group(1)) if re.search(r"_(\d+)$", x) else -1,
    )


def load_vlm_outputs(base_path, view_idx):
    gpt_txt = os.path.join(base_path, "gpt_out", f"{view_idx:02d}.txt")
    gpt_conf_txt = os.path.join(base_path, "gpt_out_conf", f"{view_idx:02d}.txt")

    if os.path.exists(gpt_txt):
        parsed_data = parse_txt_file(gpt_txt)
        materials, properties = filter_and_process(parsed_data, view_idx)
        output_kind = "density"
    else:
        parsed_data = parse_txt_file_w_conf_new(gpt_conf_txt)
        materials, properties, _, _ = filter_and_process_w_conf_new(parsed_data, view_idx)
        output_kind = "confidence"

    return materials, properties, output_kind


def vis_material_seg(base_path):
    scene_name = os.path.basename(base_path)
    image_base = os.path.join(base_path, "images_rgb")
    feature_base = os.path.join(base_path, "seg")
    vis_seg_base = os.path.join(base_path, "vis_seg")
    segmented_outs = os.path.join(base_path, "seg_outs")
    legends_out = os.path.join(base_path, "legends_out")

    os.makedirs(segmented_outs, exist_ok=True)
    os.makedirs(legends_out, exist_ok=True)

    material_to_color = {}
    legend_data = {}
    output_kind = "density"

    for view_idx, folder in enumerate(sorted_seg_folders(vis_seg_base)):
        materials, properties, output_kind = load_vlm_outputs(base_path, view_idx)
        if not materials:
            continue

        converted_list, mat_names = parse_material(materials)
        props_by_name = properties if isinstance(properties, dict) else dict(zip(materials, properties))
        props_by_name["green_background"] = 0

        for name in mat_names:
            material_to_color.setdefault(name, pick_color(name))
            legend_data[name] = [material_to_color[name], props_by_name.get(name)]

        legend_colors = [material_to_color[name] for name in mat_names]
        make_legend(
            legend_colors,
            mat_names,
            savefile=os.path.join(legends_out, f"{view_idx:02d}_legend.png"),
            show=False,
        )

        image_stem = TERRAIN_IMAGE_NAMES.get(scene_name, folder)
        img_path = get_image_path(image_base, image_stem)
        s_path = os.path.join(feature_base, image_stem + "_s.npy")
        segmented_path = os.path.join(segmented_outs, f"{image_stem}.png")
        visualize_and_save_segmentation(
            img_path,
            s_path,
            "",
            segmented_path,
            legend_colors,
            converted_list,
            alpha=1.0,
        )

    legend_name = "legend.txt" if output_kind == "density" else "legend_friction.txt"
    with open(os.path.join(base_path, legend_name), "w") as f:
        json.dump(legend_data, f)


def main():
    parser = argparse.ArgumentParser(description="Create material-colored segmentations from VLM outputs.")
    parser.add_argument("--dataset_path", type=str, default="/home/Downloads/data/abo_500")
    args = parser.parse_args()

    data_path = Path(args.dataset_path) / "scenes"
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    for scene_dir in scene_dirs:
        if (
            not (scene_dir / "seg").exists()
            or not (scene_dir / "vis_seg").exists()
            or not ((scene_dir / "gpt_out").exists() or (scene_dir / "gpt_out_conf").exists())
        ):
            continue
        print(f"[scene] {scene_dir.name}")
        vis_material_seg(str(scene_dir))


if __name__ == "__main__":
    main()
