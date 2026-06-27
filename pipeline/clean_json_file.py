import json
import os

# Path to your transforms.json file
scene_name = "wood_spatula_masked"
root_path = f"/home/Downloads/friction_and_hardness_dataset/scenes/{scene_name}"
json_path = os.path.join(root_path, "transforms_og.json")
renamed_json_path = os.path.join(root_path, "transforms_og.json")
new_json_path = os.path.join(root_path, "transforms.json")

# The prefix to remove
prefix_to_remove = f"/home/azhai/n2p/data/PP/{scene_name}/"

# Backup original file
os.rename(json_path, renamed_json_path)

# Load the JSON data
with open(renamed_json_path, "r") as f:
    data = json.load(f)

# Iterate through all frames and modify file paths
for frame in data.get("frames", []):
    file_path = frame.get("file_path", "")
    if file_path.startswith(prefix_to_remove):
        frame["file_path"] = file_path.replace(prefix_to_remove, "")

# Save updated JSON
with open(new_json_path, "w") as f:
    json.dump(data, f, indent=4)

print("✅ Updated transforms.json saved. Backup created as transforms_og.json.")
