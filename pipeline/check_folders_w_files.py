import json
import os
from pathlib import Path

data_dir = "/home/Downloads/friction_and_hardness_dataset"

# with open("/home/Downloads/data/abo_500/splits.json", "r") as f:
#     data = json.load(f)

data_path = Path(data_dir) / "scenes"
scene_dirs = sorted([p for p in data_path.glob("*") if p.is_dir()])

# test_data = data["test"]

ctr = 0
for scene_dir in scene_dirs: 
    scene = scene_dir.name
    scenes_dir = str(scene_dir)
    # if scene not in test_data or not (scene_dir / "seg_outs").exists() \
    if not (scene_dir / "seg").exists():
        # or not (scene_dir / "images").exists():
        continue
    # seg_outs = (scene_dir / "images")
    # num_files = len([f for f in seg_outs.iterdir() if f.is_file()])
    # # print("num_files: ", num_files)
    # if num_files < 30:
    #     continue

    print(scene)
    ctr += 1

print(f"folders with seg_outs: {ctr}/{len(scene_dirs)}")