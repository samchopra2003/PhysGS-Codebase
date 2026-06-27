import json
import os
import glob

# Scene and paths
scene_name = "washbasin_masked"
root_path = f"/home/Downloads/friction_and_hardness_dataset/scenes/{scene_name}"
json_path = os.path.join(root_path, "transforms.json")
renamed_json_path = os.path.join(root_path, "transforms_og.json")
images_folder = os.path.join(root_path, "images_rgb")

# Backup original file
os.rename(json_path, renamed_json_path)

# Detect file extension in images folder
image_files = glob.glob(os.path.join(images_folder, "*.*"))
if not image_files:
    raise FileNotFoundError(f"No images found in {images_folder}")

# Extract the most common extension (in case of mixed types)
extensions = [os.path.splitext(f)[1].lower() for f in image_files]
ext = max(set(extensions), key=extensions.count)
print(f"🖼️ Detected image extension: {ext}")

# Load JSON data
with open(renamed_json_path, "r") as f:
    data = json.load(f)

# Update all file paths in frames
for frame in data.get("frames", []):
    file_path = frame.get("file_path", "")
    # Replace old extension with detected one
    base, old_ext = os.path.splitext(file_path)
    frame["file_path"] = f"{base}{ext}"

# Save updated JSON
with open(json_path, "w") as f:
    json.dump(data, f, indent=4)

print("✅ Updated transforms.json saved. Backup created as transforms_og.json.")
