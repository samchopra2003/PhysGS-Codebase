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
    input_image_path = os.path.join(base_path, "images_rgb")
    image_files = get_image_files(input_image_path)

    prompt = """
    You are given an image of a scene or object.

    Your task:
    - Observe the image and identify the **most dominant material** visible.
    - Provide a short caption describing the visible region (e.g., color, texture, or surface characteristics).
    - Predict the **most likely material** based on visual appearance alone.
    - Estimate:
    - Its **friction coefficient** (range 0–1).
    - Its **stiffness** (in appropriate units depending on the material type, e.g., GPa for solids or lbf·in² for fabrics).
    - Your **confidence** (range 0–1, two decimal places) in this material prediction.

    ### Output Format (strictly follow this structure):
    (caption, [material_1, friction_1, stiffness_1, confidence_1])

    ### Example:
    "shiny metallic surface, [metal, 0.25, 200.0, 0.93]"

    ### Rules:
    - Confidence ∈ [0.00, 1.00], exactly two decimal places.
    - Friction ∈ [0.00, 1.00].
    - Stiffness must be numeric (e.g., 0.03 or 50.0).
    - Do **not** include any commentary, units, or text outside the specified format.
    - Base your answer entirely on the **visual cues** in the provided image (color, gloss, pattern, texture, reflectance).
    """

    gpt_output_folder = 'gpt_4V_out'
    output_file = f'{case_name}.txt'
    results_file_path = os.path.join(base_path, gpt_output_folder, output_file)
    case_msg = ""
    os.makedirs(os.path.dirname(results_file_path), exist_ok=True)

    INITIAL_DELAY = 1.0     # seconds
    MAX_DELAY = 30.0        # cap between retries

    with open(results_file_path, 'w') as file:
        for image_file in image_files:
            print("image_file: ", image_file)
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
    parser.add_argument('--dataset_path', type=str, default="/home/Downloads/terrain_friction_dataset")
    args = parser.parse_args()
    model_version = args.model_version or ("qwen-vl-max-latest" if args.vlm == "qwen" else "gpt-4o-mini")

    data_path = Path(args.dataset_path) / "scenes"
    scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

    # with open("/home/Downloads/data/abo_500/splits.json", "r") as f:
    #     data = json.load(f)

    # test_data = data["test"]

    for scene_dir in scene_dirs:
        scene_name = scene_dir.name
        # if scene_name not in test_data or (scene_dir / "gpt_out_conf").exists() or \
        # if (scene_dir / "gpt_out_conf").exists() or \
        #     not (scene_dir / "gpt_input").exists():
        print(scene_name)
        run_vlm(scene_dir, args.vlm, model_version)

