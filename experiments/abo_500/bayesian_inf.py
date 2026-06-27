import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils_sam.filter_utils import bayes_filter
from utils_sam.vis_utils import filter_and_process_w_conf, parse_txt_file_w_conf


def extract_float(value):
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(match.group()) if match else None


def parse_numeric_property(value):
    numeric = extract_float(value)
    if numeric is None:
        return None
    return int(numeric) if float(numeric).is_integer() else numeric


def collect_scene_properties(scene_dir):
    image_base = scene_dir / "images_rgb"
    props_by_name = {}

    for view_idx in range(len(os.listdir(image_base))):
        gpt_txt = scene_dir / "gpt_out_conf" / f"{view_idx:02d}.txt"
        parsed_data = parse_txt_file_w_conf(str(gpt_txt))
        materials, properties, confs = filter_and_process_w_conf(parsed_data, view_idx)

        for mat, prop, conf in zip(materials, properties, confs):
            if None in [mat, prop, conf] or mat == "material":
                continue
            prop = parse_numeric_property(prop)
            conf = extract_float(conf)
            if prop is None or conf is None:
                continue
            props_by_name.setdefault(mat, {"property": [], "conf": []})
            props_by_name[mat]["property"].append(prop)
            props_by_name[mat]["conf"].append(conf)

    return props_by_name


def write_bayesian_legend(scene_dir):
    props_by_name = collect_scene_properties(scene_dir)
    refined_props = bayes_filter(props_by_name)

    with open(scene_dir / "legend.txt", "r") as f:
        mat_data = json.load(f)

    out_dict = {
        material: [mat_data[material][0], value]
        for material, value in refined_props.items()
        if material in mat_data
    }

    with open(scene_dir / "legend_bayes.txt", "w") as f:
        json.dump(out_dict, f)


def main():
    parser = argparse.ArgumentParser(description="Fuse VLM property estimates with Bayesian filtering.")
    parser.add_argument("--dataset_path", type=str, default="/home/Downloads/data/abo_500")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    data_path = dataset_path / "scenes"
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    with open(dataset_path / "splits.json", "r") as f:
        split_data = json.load(f)
    split_scenes = set(split_data[args.split])

    processed = 0
    for scene_dir in scene_dirs:
        if (
            scene_dir.name not in split_scenes
            or (scene_dir / "legend_bayes.txt").exists()
            or not (scene_dir / "legend.txt").exists()
            or not (scene_dir / "gpt_out_conf").exists()
        ):
            continue
        write_bayesian_legend(scene_dir)
        processed += 1
        print(f"{processed:03d} {scene_dir.name}")


if __name__ == "__main__":
    main()
