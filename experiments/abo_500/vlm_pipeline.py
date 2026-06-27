import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils_sam.vlm_utils import GPT4V, Qwen, get_image_files


MATERIAL_LIBRARY = (
    "wood, metal, plastic, glass, fabric, foam, food, ceramic, paper, leather"
)


def build_density_prompt():
    material_list = MATERIAL_LIBRARY.split(", ")
    material_library = "{" + ", ".join(material_list) + "}"
    return f"""Provided a picture. The left image is the original picture of the object (Original Image), and the middle image is the segmented image, mask is in red. The right image is a partial of the object.
Based on the image, firstly provide a brief caption of the part. Secondly, describe what the part is made of (provide the major one). Finally, we combine what the object is and the material of the object to predict the density (kg/m^3) of the part.

Format Requirement:
You must provide your answer as a (brief caption of the part, material of the part, density) pair. Do not include any other text in your answer, as it will be parsed by a code script later.
common material library: {material_library}.
Your answer must look like: caption, material, density.
The material type must be chosen from the above common material library."""


def query_image(image_file, prompt, vlm_type, model_version):
    if vlm_type == "qwen":
        return str(Qwen(image_file, prompt, model_version=model_version))
    return str(GPT4V(image_file, prompt, model_version=model_version))


def query_vlm(base_path, case_name, vlm_type="qwen", model_version=None):
    input_image_path = os.path.join(base_path, "gpt_input", case_name)
    image_files = get_image_files(input_image_path)
    prompt = build_density_prompt()

    results_file_path = os.path.join(base_path, "gpt_out", f"{case_name}.txt")
    os.makedirs(os.path.dirname(results_file_path), exist_ok=True)

    initial_delay = 1.0
    max_delay = 30.0
    with open(results_file_path, "w") as file:
        for image_file in image_files:
            delay = initial_delay
            while True:
                try:
                    message = query_image(image_file, prompt, vlm_type, model_version)
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    jitter = random.uniform(0, delay * 0.25)
                    sleep_time = min(delay + jitter, max_delay)
                    print(f"[warn] {image_file} failed: {e}. Retrying in {sleep_time:.1f}s...")
                    time.sleep(sleep_time)
                    delay = min(delay * 2, max_delay)

            file.write(f"{image_file},{message}\n")
            file.flush()

    print(f"[done] {results_file_path}")


def run_vlm(base_path, vlm_type, model_version):
    gpt_input_dir = os.path.join(base_path, "gpt_input")
    for case_name in sorted(os.listdir(gpt_input_dir)):
        query_vlm(base_path, case_name, vlm_type=vlm_type, model_version=model_version)


def main():
    parser = argparse.ArgumentParser(description="Run VLM density prediction over SAM prompt images.")
    parser.add_argument("--vlm", type=str, default="gpt", choices=["gpt", "qwen"])
    parser.add_argument("--model-version", type=str, default=None,
                        help="VLM model name. Defaults to gpt-4o-mini for --vlm gpt and qwen-vl-max-latest for --vlm qwen.")
    parser.add_argument("--dataset_path", type=str, default="/home/Downloads/data/abo_500")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    args = parser.parse_args()
    model_version = args.model_version or ("qwen-vl-max-latest" if args.vlm == "qwen" else "gpt-4o-mini")

    data_path = Path(args.dataset_path) / "scenes"
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    with open(Path(args.dataset_path) / "splits.json", "r") as f:
        split_data = json.load(f)
    split_scenes = set(split_data[args.split])

    for scene_dir in scene_dirs:
        scene_name = scene_dir.name
        if (
            scene_name not in split_scenes
            or (scene_dir / "gpt_out").exists()
            or (scene_dir / "legend.txt").exists()
            or not (scene_dir / "gpt_input").exists()
        ):
            continue
        print(f"[scene] {scene_name}")
        run_vlm(scene_dir, args.vlm, model_version)


if __name__ == "__main__":
    main()
