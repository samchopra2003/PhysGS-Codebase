import os
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils_sam.vlm_utils import get_image_files, Qwen, GPT4V
import random, time


def query_vlm(base_path, case_name, vlm_type="qwen", model_version=None):
    input_image_path = os.path.join(base_path, "gpt_input", case_name)
    # input_image_path = os.path.join(base_path, case_name)
    image_files = get_image_files(input_image_path)

    material_list = "wood, metal, plastic, glass, fabric, foam, food, ceramic, paper, leather"
    material_list = material_list.split(", ")
    material_library = "{" + ", ".join(material_list) + "}"

    # prompt = f"""Provided a picture. The left image is the original picture of the object (Original Image), and the middle image is a partial segmentation diagram (Mask Overlay), mask is in red. The right image is a partial of the object. 
    # Based on the image, firstly provide a brief caption of the part. Secondly, describe what the part is made of (provide the major one). Finally, we combine what the object is and the material of the object to predict the density of the part. Choose whether to use Shore A hardness or Shore D hardness depending on the material. You may provide a range of values for hardness instead of a single value. 

    # Format Requirement:
    # You must provide your answer as a (brief caption of the part, material of the part, hardness, Shore A/D) pair. Do not include any other text in your answer, as it will be parsed by a code script later. 
    # common material library: {material_library}. 
    # Your answer must look like: caption, material, hardness low-high, <Shore A or Shore D>. 
    # The material type must be chosen from the above common material library. Make sure to use Shore A or Shore D hardness, not Mohs hardness."""

    prompt = f"""Provided a picture. The left image is the original picture of the object (Original Image), and the middle image is the segmented image, mask is in red. The right image is a partial of the object. 
    Based on the image, firstly provide a brief caption of the part. Secondly, describe what the part is made of (provide the major one). Finally, we combine what the object is and the material of the object to predict the friction coefficient of the part.

    Format Requirement:
    You must provide your answer as a (brief caption of the part, material of the part, friction coefficient) pair. Do not include any other text in your answer, as it will be parsed by a code script later. 
    Your answer must look like: caption, material, friction coefficient."""
    
    gpt_output_folder = 'gpt_out'
    output_file = f'{case_name}.txt'
    results_file_path = os.path.join(base_path, gpt_output_folder, output_file)
    case_msg = ""
    os.makedirs(os.path.dirname(results_file_path), exist_ok=True)

    # with open(results_file_path, 'w') as file:
    #     for image_file in image_files:
    #         try:
    #             if vlm_type == 'qwen':
    #                 message = str(Qwen(image_file, prompt))
    #             else:
    #                 message = str(GPT4V(image_file, prompt))
    #         except KeyError as e:
    #             message = "error,-1"
    #         except Exception as e:
    #             message = "error,-1"
    #         write_msg = image_file + "," + message
    #         case_msg += case_msg
    #         file.write(f"{write_msg}\n")
    #         file.flush()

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
    parser.add_argument('--dataset_path', type=str, default="/home/Desktop/data/splatblox_bags/bag_1")
    args = parser.parse_args()
    model_version = args.model_version or ("qwen-vl-max-latest" if args.vlm == "qwen" else "gpt-4o-mini")
    run_vlm(args.dataset_path, args.vlm, model_version)

