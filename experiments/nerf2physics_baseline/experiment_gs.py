import numpy as np 
import open3d as o3d
import os
import sys
from pathlib import Path
import subprocess
import shutil

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import get_last_file_in_folder, get_scenes_list
from arguments import get_args


def move_files_to_folder(source_dir, target_dir):
    for file in os.listdir(source_dir):
        shutil.move(os.path.join(source_dir, file), os.path.join(target_dir, file))


if __name__ == '__main__':
    
    args = get_args()

    scenes_dir = os.path.join(args.data_dir, 'scenes')
    scenes = get_scenes_list(args)

    for scene in scenes[0:1]: 
        base_dir = os.path.join(scenes_dir, scene, 'ns')

        # source directory containing subfolders like apple_0, apple_1, etc.
        src_dir = os.path.join(scenes_dir, scene, 'seg_outs')
        # destination directory for renamed images
        dst_dir = os.path.join(scenes_dir, scene, 'images')

        # if not os.path.exists(dst_dir):
        #     shutil.copytree(src_dir, dst_dir)
        #     print(f"Copied folder to: {dst_dir}")
        # else:
        #     print(f"Destination already exists: {dst_dir} — skipping copy.")

        # for folder in os.listdir(src_dir):
        #     folder_path = os.path.join(src_dir, folder)
        #     if os.path.isdir(folder_path) and "_" in folder:
        #         # find the first image file inside this folder
        #         for file in os.listdir(folder_path):
        #             print("file:", file)
        #             if file.lower().endswith((".png", ".jpg", ".jpeg")):
        #                 src_file = os.path.join(folder_path, file)
        #                 dst_file = os.path.join(dst_dir, f"seg_{folder}.png")  # new name
        #                 # copy the file using subprocess
        #                 subprocess.run(["cp", src_file, dst_file], check=True)
        #                 print(f"Copied {src_file} -> {dst_file}")
        #                 break


        # Calling ns-train
        # result = subprocess.run([
        #     'ns-train', 'splatfacto-big',
        #     '--data', os.path.join(scenes_dir, scene),
        #     '--output_dir', base_dir,
        #     '--vis', args.vis_mode,
        #     '--project_name', args.project_name,
        #     '--experiment_name', scene,
        #     '--max_num_iterations', str(args.training_iters),
        #     '--pipeline.model.background-color', 'random',
        #     '--pipeline.model.camera-optimizer.mode', 'off',
        #     '--steps-per-eval-image', '10000',
        # ])

        # folder_path = os.path.join(base_dir, f"{scene}/nerfacto")
        # subprocess.run(["mkdir", "-p", folder_path], check=True)
        # ns_dir = get_last_file_in_folder(os.path.join(base_dir, '%s/nerfacto' % scene))
        scene = "B07MBFDKYY_ATVPDKIKX0DER"
        ns_dir = base_dir
        config_dir_base = f"/home/Downloads/data/abo_500/scenes/{scene}/ns/{scene}/splatfacto"
        subfolders = [f for f in os.listdir(config_dir_base) if os.path.isdir(os.path.join(config_dir_base, f))]
        latest_folder = sorted(subfolders)[-1]  # last one is the most recent
        config_dir = os.path.join(config_dir_base, latest_folder)

        scene_dir = f"/home/Downloads/data/abo_500/scenes/{scene}"

        # # Copying dataparser_transforms (contains scale)
        # result = subprocess.run([
        #     'scp', '-r', 
        #     os.path.join(ns_dir, 'dataparser_transforms.json'), 
        #     os.path.join(base_dir, 'dataparser_transforms.json')
        # ])

        half_bbox_size = args.bbox_size / 2

        # Calling ns-export pcd
        result = subprocess.run([
            'ns-export', 'gaussian-splat',
            '--load-config', os.path.join(config_dir, 'config.yml'),
            '--output-dir', base_dir,
            '--ply-color-mode', 'rgb',
            # '--obb-center', '0', '0', '0',
            # '--obb-scale', '0.0', '0.0', '0.0',
        ])
        pcd_file = os.path.join(scene_dir, 'ns', 'splat.ply')
        rgb_pcd = o3d.io.read_point_cloud(pcd_file)

        # test code
        pts = np.asarray(rgb_pcd.points)
        mask = np.all(np.abs(pts - np.array([0, 0, 0])) <= 0.5, axis=1)  # 0.2m cube
        rgb_pcd = rgb_pcd.select_by_index(np.where(mask)[0])
        o3d.io.write_point_cloud(os.path.join(scene_dir, 'ns', 'splat.ply'), rgb_pcd)
        
        # Calling ns-render 
        # result = subprocess.run([
        #     'ns-render', 'dataset',
        #     '--load-config', os.path.join(ns_dir, 'config.yml'),
        #     '--output-path', os.path.join(base_dir, 'renders'),
        #     '--rendered-output-names', 'raw-depth',
        #     '--split', 'train+test',
        # ])

