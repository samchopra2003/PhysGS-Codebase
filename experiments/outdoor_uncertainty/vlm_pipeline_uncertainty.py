import os
import argparse
import sys
import random, time
from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils_sam.vlm_utils import get_image_files, Qwen, GPT4V


def query_vlm(base_path, case_name, vlm_type="qwen", model_version=None):
    input_image_path = os.path.join(base_path, "gpt_input", case_name)
    # input_image_path = os.path.join(base_path, case_name)
    image_files = get_image_files(input_image_path)

    # material_list = "wood, metal, plastic, glass, fabric, foam, food, ceramic, paper, leather"
    material_list = [
        "soil",
        "mud",
        "grass",
        "gravel",
        "sand",
        "rock",
        "asphalt",
        "concrete",
        "wood",
        "leaf_litter",
        "bark",
        "water",
        "snow",
        "ice"
    ]
    # material_list = material_list.split(", ")
    material_library = "{" + ", ".join(material_list) + "}"

    prompt = f"""
    You are given three related images:
    1. The left image shows the full outdoor scene in its original form (Original Image).
    2. The middle image shows the same scene with a red segmentation overlay highlighting the region of interest.
    3. The right image isolates the visible portion of that region; **black areas are masked and must be ignored.** 
    Only the colored region in the right image is relevant for analysis.

    Your task:
    - Focus **only** on the visible (non-black) region in the right image.
    - Provide a brief caption describing that visible region.
    - Predict the **three most likely materials** the visible region could be composed of, in descending order of likelihood.
    - For each material, estimate:
    - Its **friction coefficient** (0–1 range).
    - Its **stiffness** (Young’s Modulus in **GPa**).
    - Your **confidence** (0–1, two decimal places) in that material prediction.

    ### Output Format (strictly follow this structure):
    (caption, [material_1, friction_1, stiffness_1, confidence_1], [material_2, friction_2, stiffness_2, confidence_2], [material_3, friction_3, stiffness_3, confidence_3])

    ### Example:
    "rough gravel surface, [gravel, 0.72, 30.0, 0.90], [asphalt, 0.68, 50.0, 0.74], [soil, 0.55, 15.0, 0.61])"

    ### Rules:
    - Each confidence value must be between 0.00 and 1.00 (two decimals).
    - Each friction value must be between 0.00 and 1.00.
    - Stiffness (Young’s Modulus) must be given in **GPa**, numeric only (e.g., 50.0).
    - Do **not** include any extra commentary, explanations, or text outside the specified format.
    - Focus only on the **visible region** in the rightmost image; ignore background and masked (black) regions entirely.
    - Material names must be chosen from the provided common material library: {material_library}.
    """

   
    gpt_output_folder = 'gpt_out_uncertain'
    output_file = f'{case_name}.txt'
    results_file_path = os.path.join(base_path, gpt_output_folder, output_file)
    case_msg = ""
    os.makedirs(os.path.dirname(results_file_path), exist_ok=True)

    INITIAL_DELAY = 1.0     # seconds
    MAX_DELAY = 30.0        # cap between retries

    with open(results_file_path, 'w') as file:
        for image_file in image_files:
            delay = INITIAL_DELAY
            while True:  # keep retrying until success
                try:
                    if vlm_type == 'qwen':
                        message = str(Qwen(image_file, prompt, model_version=model_version))
                    else:
                        message = str(GPT4V(image_file, prompt, model_version=model_version))
                    # success → break the retry loop
                    break
                except KeyboardInterrupt:
                    # let ctrl-c stop the script
                    raise
                except Exception as e:
                    # log and back off; add jitter to avoid thundering herd
                    jitter = random.uniform(0, delay * 0.25)
                    sleep_time = min(delay + jitter, MAX_DELAY)
                    print(f"[WARN] {image_file} failed: {e}. Retrying in {sleep_time:.1f}s...")
                    time.sleep(sleep_time)
                    # exponential backoff for next attempt
                    delay = min(delay * 2, MAX_DELAY)

            write_msg = f"{image_file},{message}"
            file.write(f"{write_msg}\n")
            file.flush()

    print("Messages have been written to", results_file_path)


def run_vlm(base_path, vlm_type, model_version):
    all_cases = os.listdir(os.path.join(base_path, "gpt_input"))
    for case_name in sorted(all_cases):
        query_vlm(base_path, case_name, vlm_type=vlm_type, model_version=model_version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument('--vlm', type=str, default="gpt", help="gpt, qwen")
    parser.add_argument('--model-version', type=str, default=None,
                        help="VLM model name. Defaults to gpt-4o-mini for --vlm gpt and qwen-vl-max-latest for --vlm qwen.")
    parser.add_argument('--dataset_path', type=str, default="/home/Downloads/curated_rudg_rellis_dset")
    args = parser.parse_args()
    model_version = args.model_version or ("qwen-vl-max-latest" if args.vlm == "qwen" else "gpt-4o-mini")

    data_path = Path(args.dataset_path) / "scenes"
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    # with open("/home/Downloads/data/abo_500/splits.json", "r") as f:
    #     data = json.load(f)

    # test_data = data["test"]

    for scene_dir in scene_dirs:
        scene_name = scene_dir.name
        if (scene_dir / "gpt_out_uncertain").exists():
            continue
        run_vlm(scene_dir, args.vlm, model_version)

