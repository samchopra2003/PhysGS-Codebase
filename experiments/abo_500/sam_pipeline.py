import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from utils_sam.sam_utils import create, save_gpt_input, seed_everything


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTS


def chunks(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def load_image_and_alpha(path: Path):
    img_rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img_rgba is None:
        raise ValueError(f"Failed to read image: {path}")

    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Failed to read image color channels: {path}")

    if img_rgba.ndim == 3 and img_rgba.shape[2] == 4:
        alpha = np.where(img_rgba[:, :, 3] >= 125, 255, 0).astype(np.uint8)
    else:
        alpha = np.full(image_bgr.shape[:2], 255, dtype=np.uint8)

    return torch.from_numpy(image_bgr.astype(np.uint8)), alpha


def maybe_rename_images_to_images_rgb(scene_dir: Path):
    old_folder = scene_dir / "images"
    new_folder = scene_dir / "images_rgb"
    if old_folder.exists() and not new_folder.exists():
        os.rename(old_folder, new_folder)


def run_sam_on_scene(sam, scene_dir: Path, batch_size: int):
    img_dir = scene_dir / "images"
    if not img_dir.is_dir():
        print(f"[skip] No images folder: {scene_dir}")
        return

    data_list = sorted([p.name for p in img_dir.iterdir() if is_image_file(p)])
    if not data_list:
        print(f"[skip] No images: {img_dir}")
        return

    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.7,
        box_nms_thresh=0.7,
        stability_score_thresh=0.85,
        crop_n_layers=1,
        crop_n_points_downscale_factor=1,
        min_mask_region_area=300,
    )

    save_folder = scene_dir / "seg"
    save_folder.mkdir(parents=True, exist_ok=True)

    for batch_names in chunks(data_list, batch_size):
        images = []
        alphas = []
        for name in batch_names:
            try:
                image, alpha = load_image_and_alpha(img_dir / name)
            except ValueError as e:
                print(f"[warn] {e}")
                continue
            images.append(image.permute(2, 0, 1)[None, ...])
            alphas.append(alpha[None, ...])

        if images:
            create(
                torch.cat(images, dim=0),
                np.concatenate(alphas, axis=0),
                batch_names,
                str(save_folder),
                mask_generator,
            )


def process_scene(sam, scene_dir: Path, batch_size: int, rename_images: bool, save_prompts: bool):
    if not (scene_dir / "seg").exists():
        run_sam_on_scene(sam, scene_dir, batch_size)
    if rename_images:
        maybe_rename_images_to_images_rgb(scene_dir)
    if save_prompts:
        save_gpt_input(str(scene_dir))


def main():
    seed_everything(11)

    parser = argparse.ArgumentParser(description="Run SAM and create VLM prompt triplets.")
    parser.add_argument("--root_dir", type=str, default="/home/Downloads/data/abo_500/scenes")
    parser.add_argument(
        "--sam_ckpt_path",
        type=str,
        default="/home/Desktop/codebases/Gaussian-Property/sam_vit_h_4b8939.pth",
    )
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--scene_glob", type=str, default="*")
    parser.add_argument("--scene_name", type=str, default=None)
    parser.add_argument("--no_rename", action="store_true")
    parser.add_argument("--no_save_gpt_input", action="store_true")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    scene_dirs = sorted([p for p in root_dir.glob(args.scene_glob) if p.is_dir()])
    if args.scene_name:
        scene_dirs = [p for p in scene_dirs if p.name == args.scene_name]
    if not scene_dirs:
        print(f"[error] No scene directories found in {root_dir}")
        return

    sam = sam_model_registry["vit_h"](checkpoint=args.sam_ckpt_path).to(args.device)
    for idx, scene_dir in enumerate(scene_dirs, 1):
        try:
            print(f"[{idx:03d}/{len(scene_dirs):03d}] {scene_dir.name}")
            process_scene(
                sam,
                scene_dir,
                args.batch_size,
                rename_images=not args.no_rename,
                save_prompts=not args.no_save_gpt_input,
            )
        except KeyboardInterrupt:
            print("\n[abort] Interrupted by user.")
            sys.exit(1)
        except Exception as e:
            print(f"[warn] Scene {scene_dir.name} failed: {e}")


if __name__ == "__main__":
    main()
