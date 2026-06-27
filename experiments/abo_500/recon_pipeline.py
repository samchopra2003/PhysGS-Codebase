import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arguments import get_args
from utils import get_scenes_list


def copy_segmentations_as_training_images(scene_dir):
    src_dir = scene_dir / "seg_outs"
    dst_dir = scene_dir / "images"
    if src_dir.exists() and not dst_dir.exists():
        shutil.copytree(src_dir, dst_dir)


def run_command(cmd):
    subprocess.run(cmd, check=True)


def train_splat(scene_dir, args):
    scene = scene_dir.name
    base_dir = scene_dir / "ns"
    run_command([
        "ns-train", "splatfacto-big",
        "--data", str(scene_dir),
        "--output_dir", str(base_dir),
        "--vis", args.vis_mode,
        "--project_name", args.project_name,
        "--experiment_name", scene,
        "--max_num_iterations", str(args.training_iters),
        "--pipeline.model.background-color", "random",
        "--pipeline.model.camera-optimizer.mode", "off",
        "--steps-per-eval-image", "10000",
        "--steps-per-eval-all-images", "25000",
        "--pipeline.model.random-scale", "2.0",
        "--viewer.quit-on-train-completion", "True",
    ])


def latest_splatfacto_config(scene_dir):
    config_dir_base = scene_dir / "ns" / scene_dir.name / "splatfacto"
    subfolders = sorted([p for p in config_dir_base.iterdir() if p.is_dir()])
    if not subfolders:
        raise FileNotFoundError(f"No splatfacto runs found in {config_dir_base}")
    return subfolders[-1] / "config.yml"


def export_splat(scene_dir):
    run_command([
        "ns-export", "gaussian-splat",
        "--load-config", str(latest_splatfacto_config(scene_dir)),
        "--output-dir", str(scene_dir / "ns"),
        "--ply-color-mode", "rgb",
    ])


def render_dataset(scene_dir):
    run_command([
        "ns-render", "dataset",
        "--load-config", str(latest_splatfacto_config(scene_dir)),
        "--output-path", str(scene_dir / "ns" / "renders"),
        "--rendered-output-names", "rgb",
        "--split", "test",
    ])


def process_scene(scene_dir, args):
    copy_segmentations_as_training_images(scene_dir)

    splat_path = scene_dir / "ns" / "splat.ply"
    if not splat_path.exists():
        train_splat(scene_dir, args)
        export_splat(scene_dir)

    renders_dir = scene_dir / "ns" / "renders"
    if not renders_dir.exists():
        render_dataset(scene_dir)


def main():
    args = get_args()
    scenes_dir = Path(args.data_dir) / "scenes"
    scenes = get_scenes_list(args)

    for idx, scene in enumerate(scenes, 1):
        scene_dir = scenes_dir / scene
        if not scene_dir.is_dir() or not (scene_dir / "seg_outs").exists():
            continue
        print(f"[{idx:03d}/{len(scenes):03d}] {scene}")
        process_scene(scene_dir, args)


if __name__ == "__main__":
    main()
