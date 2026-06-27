import json

# Load JSON file
with open("/home/Downloads/data/abo_500/splits.json", "r") as f:
    data = json.load(f)

# Extract the 'val' list
val_list = data["val"]

print(len(val_list))
