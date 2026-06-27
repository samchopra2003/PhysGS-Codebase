import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from segment_anything import sam_model_registry

from experiments.abo_500.sam_pipeline import maybe_rename_images_to_images_rgb, run_sam_on_scene
from utils_sam.sam_utils import save_gpt_input, seed_everything


def main():
    seed_everything(42)

    parser = argparse.ArgumentParser(description="Run SAM preprocessing for one scene.")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="/home/Downloads/data/abo_500/scenes/B003LSTD38_ATVPDKIKX0DER",
    )
    parser.add_argument(
        "--sam_ckpt_path",
        type=str,
        default="/home/Desktop/codebases/Gaussian-Property/sam_vit_h_4b8939.pth",
    )
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--no_rename", action="store_true")
    parser.add_argument("--no_save_gpt_input", action="store_true")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    scene_dir = Path(args.dataset_path)
    sam = sam_model_registry["vit_h"](checkpoint=args.sam_ckpt_path).to(args.device)

    run_sam_on_scene(sam, scene_dir, args.batch_size)
    if not args.no_rename:
        maybe_rename_images_to_images_rgb(scene_dir)
    if not args.no_save_gpt_input:
        save_gpt_input(str(scene_dir))


if __name__ == "__main__":
    main()
