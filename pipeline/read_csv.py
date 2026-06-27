#!/usr/bin/env python3
import argparse
import csv
import os
import re
from pathlib import Path

SCENE_IN_PAREN_RE = re.compile(r"\(in\s*(.+?)\s*scene\)", re.IGNORECASE)

def normalize(s: str) -> str:
    """
    Lowercase; replace underscores/hyphens with spaces; remove non-alnum; collapse spaces.
    Helps make substring matching more reliable.
    """
    s = s.lower()
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def extract_search_key(object_field: str) -> str:
    """
    If 'Object' contains '(in X scene)', return X; otherwise return the object name itself (up to any parenthesis).
    """
    m = SCENE_IN_PAREN_RE.search(object_field)
    if m:
        return m.group(1).strip()
    # Otherwise, drop trailing parentheses like 'table (wood)'
    base = object_field.split("(")[0].strip()
    return base if base else object_field.strip()

def collect_folders(base_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        return [Path(root) for root, dirs, _ in os.walk(base_dir) for d in dirs if root]  # we’ll rank on names anyway
    else:
        return [p for p in base_dir.iterdir() if p.is_dir()]

def best_folder_match(search_key: str, folders: list[Path]) -> str | None:
    key_norm = normalize(search_key)
    if not key_norm:
        return None

    # Score folders: 2 if key in folder, 1 if folder in key, else 0; tie-break by shortest folder name
    candidates = []
    for f in folders:
        fname_norm = normalize(f.name)
        if not fname_norm:
            continue
        score = 0
        if key_norm in fname_norm:
            score = 2
        elif fname_norm in key_norm:
            score = 1
        if score > 0:
            candidates.append((score, len(fname_norm), f))

    if not candidates:
        return None

    candidates.sort(key=lambda x: (-x[0], x[1], x[2].name))
    return str(candidates[0][2])


def get_friction_folder_mapping():
    base_dir = "/home/Downloads/friction_and_hardness_dataset"
    csv_file = "friction_measurements.csv"
    base_dir = Path(base_dir)
    if not base_dir.is_dir():
        raise SystemExit(f"Base directory not found: {base_dir}")

    folders = collect_folders(base_dir / "scenes", False)

    csv_file_path = base_dir / csv_file
    folder_mapping = {}
    with open(csv_file_path, newline="", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        fieldnames = list(reader.fieldnames or [])
        if "matched_folder" not in fieldnames:
            fieldnames.append("matched_folder")
        if "search_key" not in fieldnames:
            fieldnames.append("search_key")
        
        for row in reader:
            obj_raw = row.get("Object", "") or row.get("object", "") or ""
            search_key = extract_search_key(obj_raw)
            match = best_folder_match(search_key, folders)
            row["search_key"] = search_key
            row["matched_folder"] = match or ""

            # print(obj_raw, search_key, match)
            folder_mapping[obj_raw] = match

    # print("folder_mapping: ", folder_mapping)
    # print("folder_mapping['drawer']", folder_mapping['drawer'])
    return folder_mapping


def get_hardness_folder_mapping():
    base_dir = "/home/Downloads/friction_and_hardness_dataset"
    csv_file = "hardness_measurements.csv"
    base_dir = Path(base_dir)
    if not base_dir.is_dir():
        raise SystemExit(f"Base directory not found: {base_dir}")

    folders = collect_folders(base_dir / "scenes", False)

    csv_file_path = base_dir / csv_file
    folder_mapping = {}
    with open(csv_file_path, newline="", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        fieldnames = list(reader.fieldnames or [])
        if "matched_folder" not in fieldnames:
            fieldnames.append("matched_folder")
        if "search_key" not in fieldnames:
            fieldnames.append("search_key")
        
        for row in reader:
            obj_raw = row.get("Object", "") or row.get("object", "") or ""
            search_key = extract_search_key(obj_raw)
            match = best_folder_match(search_key, folders)
            row["search_key"] = search_key
            row["matched_folder"] = match or ""

            # print(obj_raw, search_key, match)
            folder_mapping[obj_raw] = match

    # print("folder_mapping: ", folder_mapping)
    # print("folder_mapping['drawer']", folder_mapping['drawer'])
    return folder_mapping


def main():
    # ap = argparse.ArgumentParser(description="Map objects from CSV to matching folders by name.")
    # ap.add_argument("--csv", default="friction_measurements.csv", help="Path to input CSV with columns: Object,Filename,i,j,friction coeff")
    # ap.add_argument("--base-dir", default="/home/Downloads/friction_and_hardness_dataset", help="Directory containing object folders (searched for matches)")
    # ap.add_argument("--out", default="mapped_with_folders.csv", help="Output CSV path (default: mapped_with_folders.csv)")
    # ap.add_argument("--recursive", action="store_true", help="Recursively search for folders under base-dir")
    # args = ap.parse_args()

    # base_dir = Path(args.base_dir)
    # if not base_dir.is_dir():
    #     raise SystemExit(f"Base directory not found: {base_dir}")

    # folders = collect_folders(base_dir / "scenes", args.recursive)

    # csv_file_path = base_dir / args.csv
    # folder_mapping = {}
    # with open(csv_file_path, newline="", encoding="utf-8") as f_in:
    #     reader = csv.DictReader(f_in)
    #     fieldnames = list(reader.fieldnames or [])
    #     if "matched_folder" not in fieldnames:
    #         fieldnames.append("matched_folder")
    #     if "search_key" not in fieldnames:
    #         fieldnames.append("search_key")
        
    #     for row in reader:
    #         obj_raw = row.get("Object", "") or row.get("object", "") or ""
    #         search_key = extract_search_key(obj_raw)
    #         match = best_folder_match(search_key, folders)
    #         row["search_key"] = search_key
    #         row["matched_folder"] = match or ""

    #         # print(obj_raw, search_key, match)
    #         folder_mapping[obj_raw] = match + "/images"

    # # print("folder_mapping: ", folder_mapping)
    # print("folder_mapping['drawer']", folder_mapping['drawer'])

    # folder_mapping = get_friction_folder_mapping()
    folder_mapping = get_hardness_folder_mapping()

    for k, v in folder_mapping.items():
        print("value = ", v)

if __name__ == "__main__":
    main()
