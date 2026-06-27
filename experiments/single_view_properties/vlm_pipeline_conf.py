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
    # material_list = material_list.split(", ")
    # material_library = "{" + ", ".join(material_list) + "}"

    # prompt = f"""Provided a picture. The left image is the original picture of the object (Original Image), and the middle image is the segmented image, mask is in red. 
    # IMPORTANT: The right image is a partial of the object, the black part is masked, so dont pay attention to it, only pay attention to part of the image which is colored.
    # Based on the image, firstly provide a brief caption of the part. Secondly, describe what the part is made of (provide the major one). Finally, we combine what the object is, the material of the object to predict the friction coefficient of the part,
    # and confidence of the prediction between [0-1], restricted to 2 decimal places, where 0 is no confidence and 1 is the highest confidence.

    # Format Requirement:
    # You must provide your answer as a (brief caption of the part, material of the part, density, confidence) pair. Do not include any other text in your answer, as it will be parsed by a code script later. 
    # common material library: {material_library}. 
    # Your answer must look like: caption, material, density, confidence. 
    # The material type must be chosen from the above common material library."""
    
    # prompt = f"""
    # You are given three related images:
    # 1. The left image shows the complete object in its original form.
    # 2. The middle image shows the same scene with a red segmentation overlay.
    # 3. The right image isolates a specific visible region of interest, where black areas indicate masked-out or irrelevant regions.

    # Your task:
    # - Focus **only** on the visible (non-black) portion of the rightmost image.
    # - **Ignore** any blacked-out areas or information from the left and middle images when describing or reasoning about the visible region.
    # - Provide a short caption describing what the visible region represents.
    # - Identify what material it appears to be made of (selecting from the provided material library).
    # - Estimate its physical density (or friction coefficient, if applicable).
    # - Assign a confidence score between 0.00 and 1.00 (two decimal places), where 0 means no confidence and 1 means maximum confidence.

    # Format requirement:
    # Respond strictly in the following comma-separated format with no extra text:
    # caption, material, density, confidence

    # Material options: {material_library}
    # """

    # material_list = [
    #     "soil",
    #     "mud",
    #     "metal"
    #     "grass",
    #     "gravel",
    #     "sand",
    #     "rock",
    #     "asphalt",
    #     "concrete",
    #     "wood",
    #     "leaf_litter",
    #     "bark",
    #     "water",
    #     "snow",
    #     "ice",
    #     "sky"
    # ]
    material_list = [
        "carpet",
        "concrete",
        "marble",
        "hard_rubber",
        "ice",
        "pebbles",
        "plywood",
        "rocks",
        "snow",
        "soft_rubber",
        "wood",
        "none_of_these",
    ]
    # material_list = [
    #     "lycra",
    #     "faux_fur",
    #     "silk",
    #     "cotton",
    #     "wool",
    #     "taffeta",
    #     "linen",
    #     "corduroy",
    #     "velvet",
    #     "fleece",
    #     "denim",
    #     "upholstery",
    #     "pleather",
    #     "minky",
    #     "damask_upholstery",
    #     "flannel_backed_vinyl",
    #     "outdoor_polyester",
    #     "canvas",
    #     "nylon_ripstop",
    #     "terry_knit",
    #     "laminated_cotton",
    #     "green_background"
    # ]
    # material_list = material_list.split(", ")
    material_library = "{" + ", ".join(material_list) + "}"

    # prompt = f"""
    # You are given three related images:
    # 1. The left image shows the full outdoor scene in its original form (Original Image).
    # 2. The middle image shows the same scene with a red segmentation overlay highlighting the region of interest.
    # 3. The right image isolates the visible portion of that region. Black areas are masked and must be ignored.
    # Only the colored region in the right image is relevant for analysis.

    # Your task:
    # - Focus **only** on the visible (non-black) region in the right image.
    # - Provide a brief caption describing that visible region.
    # - Predict the **most likely material** the visible region is composed of.
    # - For that material, estimate:
    # - Its **friction coefficient** (range 0–1).
    # - Its **stiffness** (Young’s Modulus in **GPa**).
    # - Your **confidence** (range 0–1, two decimal places) in this material prediction.

    # ### Output Format (strictly follow this structure):
    # (caption, [material_1, friction_1, stiffness_1, confidence_1])

    # ### Example:
    # "rough gravel surface, [gravel, 0.72, 30.0, 0.90]"

    # ### Rules:
    # - Confidence ∈ [0.00, 1.00], exactly two decimal places.
    # - Friction ∈ [0.00, 1.00].
    # - Stiffness (Young’s Modulus) must be numeric, in GPa (e.g., 50.0).
    # - Do **not** include any extra commentary, explanations, or units outside the format.
    # - Only describe and evaluate the **colored region** in the rightmost image.
    # - Ignore all black areas and the rest of the scene.
    # """
    # - Material names must be chosen from the provided common material library: {material_library}.
    
    # prompt = f"""
    # You are given three related images:
    # 1. The left image shows the full scene in its original form (Original Image).
    # 2. The middle image shows the same scene with a red segmentation overlay highlighting the region of interest.
    # 3. The right image isolates the visible portion of that region. Black areas are masked and must be ignored.
    # Only the colored region in the right image is relevant for analysis.

    # Your task:
    # - Focus **only** on the visible (non-black) region in the right image.
    # - Provide a brief caption describing that visible region (e.g., texture/pattern/appearance).
    # - Predict the **most likely fabric material** the visible region is composed of (from the library below).
    # - For that material, estimate:
    # - Its **friction coefficient** (range 0–1).
    # - Its **bending stiffness** in **lbf·in²** (numeric).
    # - Your **confidence** (range 0–1, two decimal places) in this material prediction.

    # ### Output Format (strictly follow this structure):
    # (caption, [material_1, friction_1, stiffness_1, confidence_1])

    # ### Example:
    # "plaid textile swatch, [wool, 0.45, 0.04, 0.88]"

    # ### Rules:
    # - Confidence ∈ [0.00, 1.00], exactly two decimal places.
    # - Friction ∈ [0.00, 1.00].
    # - Stiffness must be numeric in **lbf·in²** (e.g., 0.04).
    # - Do **not** include any extra commentary, explanations, or units outside the format.
    # - Only describe and evaluate the **colored region** in the rightmost image; ignore all black areas.
    # - Material names must be chosen from the provided common material library: {material_library}.
    # """

    
    prompt = f"""
    You are an expert in surface materials and tribology.

    You are given three aligned images of the SAME scene:
    1. **Original Image (left):** full scene without any overlay. Use this for GLOBAL context
    (indoor vs outdoor, man-made vs natural, type of environment, lighting, etc.).
    2. **Mask Overlay (middle):** same scene with a red segmentation overlay highlighting the
    region of interest. Use this to understand WHERE the region lies in the scene.
    3. **Part Image (right):** image where only the region of interest remains visible.
    All black pixels are masked out and must be ignored.

    Your prediction must describe and evaluate ONLY the visible (non-black) region in the RIGHT image,
    but you should use the LEFT and MIDDLE images for global cues such as:
    - whether this is an indoor hallway, outdoor road, playground, snowy field, etc.
    - whether the surface is likely polished, rough, worn, wet, icy, rubberized, etc.

    Your task:
    - First, use the **global context** (left + middle images) to infer what kind of surface
    this region belongs to (e.g., indoor polished floor, outdoor gravel path, snowy ground, etc.).
    - Then, use the **local appearance** in the right image (non-black area only) to refine the
    exact material and its properties.
    - Try to be as accurate as possible when trying to predict the properties. If you are predicing
    a rock, then think about whether it shale, mar (lower friction coefficient), or basalt, granite (lower friction coefficient).
    Similarly, for wood, think about the type of wood.

    Concretely, you must:
    1. Provide a brief caption describing ONLY the visible region in the right image
    (color, texture, glossiness, etc.), but you may mention global context if relevant.
    2. Choose the single best material name from the library above.
    3. For that material, estimate:
    - Its **friction coefficient** (0.00–1.00).
    - Its **stiffness** (Young's Modulus in GPa).
    - Your **confidence** in the material choice (0.00–1.00, exactly two decimal places).

    Rules:
    - Confidence ∈ [0.00, 1.00], with exactly two decimal places (e.g., 0.87).
    - Friction ∈ [0.00, 1.00].
    - Stiffness must be numeric, in GPa (e.g., 50.0).
    - Ignore all BLACK pixels in the right image completely.
    - Use the left and middle images ONLY for global scene context; the numeric estimates must
    correspond to the visible region in the right image.
    - Think through the reasoning silently, then output ONLY the final answer.

    ### Output format (exactly):
    "(caption, [material_name, friction, stiffness, confidence])"

    Example format (structure only):
    "rough gravel surface in an outdoor path, [pebbles, 0.72, 30.0, 0.90]"
    """

    gpt_output_folder = 'gpt_out_conf'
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
        # if scene_name == "Flooring":
        if scene_name != "Rocks" and scene_name != "Wood":
            continue
        # if scene_name not in test_data or (scene_dir / "gpt_out_conf").exists() or \
        # if (scene_dir / "gpt_out_conf").exists() or \
        #     not (scene_dir / "gpt_input").exists():
        print(scene_name)
        run_vlm(scene_dir, args.vlm, model_version)

