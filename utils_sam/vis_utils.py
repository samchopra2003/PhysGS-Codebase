import os
import random
import argparse
import numpy as np
from io import BytesIO
import matplotlib as mpl
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import re
import cv2
from pathlib import Path

FONT_PATH = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "times-new-roman.ttf"
if FONT_PATH.exists():
    fm.fontManager.addfont(str(FONT_PATH))



def parse_txt_file(file_path):
    parsed_data = []

    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            og_line = line
            line = line.strip()
            if line:
                parts = line.split(',')
                fpath = parts[0]
                match = re.search(r"content='([^']+)'", og_line)
                if match:
                    content = match.group(1)
                    # Split by commas and strip whitespace
                    parts = [s.strip() for s in content.split(",")]
                    parts.insert(0, fpath)
                if len(parts) == 4:
                    # file_path, description, material, hardness, AD_type = parts
                    file_path, description, material, property = parts
                    # Extract 00 and 01 from the file path
                    path_parts = file_path.split('/')
                    image_number = path_parts[-2]
                    part_number = path_parts[-1]
                    parsed_data.append({
                        "image_number": image_number,
                        "part_number": part_number[:2],
                        "material": material.strip().lower().replace(" ", ""),
                        "property": property
                    })

    return parsed_data


def parse_txt_file_w_conf(file_path):
    parsed_data = []

    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            og_line = line
            line = line.strip()
            if line:
                parts = line.split(',')
                fpath = parts[0]
                match = re.search(r"content='([^']+)'", og_line)
                if match:
                    content = match.group(1)
                    # Split by commas and strip whitespace
                    parts = [s.strip() for s in content.split(",")]
                    parts.insert(0, fpath)
                if len(parts) == 5:
                    # file_path, description, material, hardness, AD_type = parts
                    file_path, description, material, property, conf = parts
                    # Extract 00 and 01 from the file path
                    path_parts = file_path.split('/')
                    image_number = path_parts[-2]
                    part_number = path_parts[-1]
                    parsed_data.append({
                        "image_number": image_number,
                        "part_number": part_number[:2],
                        "material": material.strip().lower().replace(" ", ""),
                        "property": property,
                        "confidence": conf,
                    })

    return parsed_data


def parse_txt_file_w_conf_new(file_path):
    parsed_data = []

    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            fpath = line.split(',')[0].strip()

            # Correct regex for content='"..."'
            match = re.search(r"content='\"([^\"]+)\"'", line)
            if not match:
                continue
            content = match.group(1).strip()
            # desc_match = re.match(r'([^,]+),\s*\[([^\]]+)\]', content)
            desc_match = re.match(r'(.+),\s*\[([^\]]+)\]', content)
            if not desc_match:
                continue

            description = desc_match.group(1).strip()
            values = [v.strip() for v in desc_match.group(2).split(',')]
            if len(values) != 4:
                continue
            material, friction, stiffness, conf = values

            # Robust path parsing
            parts = fpath.split('/')
            image_number = ""
            part_number = ""

            # Try to infer indices safely
            if len(parts) >= 2:
                # e.g. .../gpt_input/00/00.png → image=00, part=00
                if parts[-2].isdigit() and parts[-3].isdigit():
                    image_number = parts[-3]
                    part_number  = parts[-2]
                elif parts[-2].isdigit():
                    image_number = parts[-2]
                else:
                    # fallback: try to extract any numeric prefix
                    digits = re.findall(r'\d+', fpath)
                    if digits:
                        image_number = digits[-1]

            parsed_data.append({
                "file_path": fpath,
                "image_number": image_number,
                "part_number": part_number,
                "description": description,
                "material": material.lower(),
                "friction": friction,
                "stiffness": stiffness,
                "confidence": conf,
            })
    return parsed_data



def parse_txt_file_w_uncertainty(file_path):
    parsed_data = []

    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            og_line = line
            line = line.strip()
            if line:
                parts = line.split(',')
                fpath = parts[0]
                match = re.search(r"content='([^']+)'", og_line)
                if match:
                    content = match.group(1)
                    # Split by commas and strip whitespace
                    parts = [s.strip() for s in content.split(",")]
                    parts.insert(0, fpath)
                if len(parts) == 11:
                    file_path, description, material_1, property_1, conf_1 = parts[:5]
                    material_2, property_2, conf_2, material_3, property_3, conf_3 = parts[5:]

                    # --- Clean unwanted characters (brackets, quotes, slashes, escapes, etc.) ---
                    def clean(x):
                        x = re.sub(r'[\[\]\(\)\'"\\/]', '', x)  # remove brackets, quotes, slashes
                        x = x.replace("\\\"", "").replace("\"", "").strip()
                        return x.strip()

                    material_1_list = [clean(material_1), clean(property_1), clean(conf_1)]
                    material_2_list = [clean(material_2), clean(property_2), clean(conf_2)]
                    material_3_list = [clean(material_3), clean(property_3), clean(conf_3)]

                    # Extract numbers from file path
                    path_parts = file_path.split('/')
                    image_number = path_parts[-2]
                    part_number = path_parts[-1]

                    parsed_data.append({
                        "image_number": image_number,
                        "part_number": part_number[:2],
                        "material_list_1": material_1_list,
                        "material_list_2": material_2_list,
                        "material_list_3": material_3_list,
                    })

    return parsed_data

from typing import List, Dict, Any, Optional
def parse_txt_file_w_uncertainty_new(file_path: str) -> List[Dict[str, Any]]:
    """
    Parses lines like:
    /path/.../gpt_input/00/00.png,Choice(... content='(desc, [m1,f1,s1,c1], [m2,f2,s2,c2], [m3,f3,s3,c3])', ...)

    Returns a list of dicts with:
      - image_number (str)
      - part_number (str)
      - description (str)
      - materials: List[ {material:str, friction:float|None, stiffness:float|None, confidence:float|None} ]
    """
    def to_float_safe(x: Optional[str]) -> Optional[float]:
        if x is None:
            return None
        s = str(x).strip().strip('%').replace('"', '').replace("'", '')
        # Allow possible trailing punctuation
        s = re.sub(r'[^\d\.\-eE]+$', '', s)
        try:
            return float(s)
        except ValueError:
            return None

    def clean_token(x: str) -> str:
        # remove surrounding quotes/brackets/spaces
        x = x.strip().strip('"').strip("'").strip()
        return x

    def extract_image_and_part(fpath: str):
        # Expect .../gpt_input/00/00.png
        parts = fpath.split('/')
        image_number = ""
        part_number = ""
        if len(parts) >= 3 and parts[-3].isdigit() and parts[-2].isdigit():
            image_number = parts[-3]
            part_number  = parts[-2]
        elif len(parts) >= 2 and parts[-2].isdigit():
            image_number = parts[-2]
            # part_number may be embedded in filename (e.g., 00.png)
            m = re.match(r'(\d+)', parts[-1])
            if m:
                part_number = m.group(1)
        else:
            # Fallback: grab last two numeric groups anywhere in path
            nums = re.findall(r'/(\d+)(?=/|$)', fpath)
            if len(nums) >= 2:
                image_number, part_number = nums[-2], nums[-1]
            elif len(nums) == 1:
                image_number = nums[-1]
        return image_number, part_number

    parsed_data: List[Dict[str, Any]] = []

    # Precompile regexes
    # Match content='( ... )'   (single quotes around content, parentheses inside)
    rx_content_paren = re.compile(r"content='\((.*?)\)'", re.DOTALL)
    # Fallback: content="( ... )"
    rx_content_paren_dq = re.compile(r'content="\((.*?)\)"', re.DOTALL)
    # Find all [ ... ] groups inside the content
    rx_lists = re.compile(r'\[([^\]]+)\]')

    with open(file_path, 'r') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            # File path is everything before the first comma
            fpath = line.split(',', 1)[0].strip()
            image_number, part_number = extract_image_and_part(fpath)

            # Extract the inner "( ... )" after content=
            m = rx_content_paren.search(line) or rx_content_paren_dq.search(line)
            if not m:
                # Some logs may have content='"...something..."' without parentheses; skip those
                continue

            inner = m.group(1).strip()

            # Description is the text before the first '['
            first_bracket = inner.find('[')
            if first_bracket == -1:
                # No lists found; skip
                continue
            description = clean_token(inner[:first_bracket].rstrip(' ,'))

            # Extract each [ ... ] block and parse items
            materials: List[Dict[str, Any]] = []
            for block in rx_lists.findall(inner):
                # block like: "wood, 0.55, 11.0, 0.80"
                items = [clean_token(t) for t in block.split(',')]
                if len(items) != 4:
                    # Skip unexpected blocks
                    continue
                mat, fric, stiff, conf = items
                materials.append({
                    "material": mat.lower().replace(' ', '_'),
                    "friction": to_float_safe(fric),
                    "stiffness": to_float_safe(stiff),
                    "confidence": to_float_safe(conf),
                })

            if not materials:
                continue

            parsed_data.append({
                "file_path": fpath,
                "image_number": image_number,
                "part_number": part_number,
                "description": description,
                "materials": materials,  # list of top-3 (or however many) material hypotheses
            })

    return parsed_data


def cat_rgba(image1, image2):
    # Ensure both images have the same height for horizontal concatenation
    max_height = max(image1.height, image2.height)

    # Create a new image with width as the sum of both images' widths, and height as the maximum height
    new_image = Image.new('RGBA', (image1.width + image2.width, max_height))

    # Paste the images into the new image
    new_image.paste(image1, (0, 0))  # Paste image1 at (0, 0)
    new_image.paste(image2, (image1.width, 0))  # Paste image2 to the right of image1

    
    return new_image


def filter_and_process_w_conf(parsed_data, target_image_number):
    filtered_data = [item for item in parsed_data if int(item['image_number']) == target_image_number]
    # Find the highest part number
    max_part_number = max(int(item['part_number']) for item in filtered_data)

    # Create a list of materials with None for missing parts
    materials_list = [None] * (max_part_number + 1)
    property_list = [None] * (max_part_number + 1)
    conf_list = [None] * (max_part_number + 1)
    for item in filtered_data:
        part_index = int(item['part_number'])
        materials_list[part_index] = item['material']
        property_list[part_index] = item['property']
        conf_list[part_index] = item['confidence']

    return materials_list, property_list, conf_list


def filter_and_process_w_conf_new(parsed_data, target_image_number):
    """
    Returns four parallel lists (indexed by part index):
      materials, friction, stiffness, confidence
    Missing parts are filled with None.
    """
    def to_int_index(s):
        # Handle '00' -> 0, '', None -> 0 safely
        s = "" if s is None else str(s).strip()
        return int(s.lstrip('0') or '0')

    def to_float_safe(x):
        if x is None:
            return None
        s = str(x).strip().strip('%').replace('"', '')
        try:
            return float(s)
        except ValueError:
            return None

    target_idx = to_int_index(target_image_number)

    # Filter by image_number (tolerate strings with leading zeros)
    # filtered = [
    #     item for item in parsed_data
    #     if to_int_index(item.get('image_number')) == target_idx
    # ]

    # if not filtered:
    #     # Nothing for this image_number
    #     return [], [], [], []

    # Determine size from max part index
    # max_part_idx = max(to_int_index(item.get('part_number')) for item in filtered)
    # size = max_part_idx + 1
    # print("max_part_idx:", max_part_idx)
    size = len(parsed_data)

    materials = [None] * size
    friction  = [None] * size
    stiffness = [None] * size
    confidence = [None] * size

    for idx, item in enumerate(parsed_data):
        # print(item, to_int_index(item.get('part_number')))
        # idx = to_int_index(item.get('part_number'))
        # print(item.get('material'), to_float_safe(item.get('friction')))
        materials[idx]  = (item.get('material') or None)
        friction[idx]   = to_float_safe(item.get('friction'))
        stiffness[idx]  = to_float_safe(item.get('stiffness'))
        confidence[idx] = to_float_safe(item.get('confidence'))

    return materials, friction, stiffness, confidence



# def filter_and_process_w_uncertainty(parsed_data, target_image_number):
#     filtered_data = [item for item in parsed_data if int(item['image_number']) == target_image_number]

#     # Find the highest part number
#     max_part_number = max(int(item['part_number']) for item in filtered_data)

#     # Create a list of materials with None for missing parts
#     materials_list_1 = [None] * (max_part_number + 1)
#     materials_list_2 = [None] * (max_part_number + 1)
#     materials_list_3 = [None] * (max_part_number + 1)
#     for item in filtered_data:
#         part_index = int(item['part_number'])
#         materials_list_1[part_index] = item['material_list_1']
#         materials_list_2[part_index] = item['material_list_2']
#         materials_list_3[part_index] = item['material_list_3']

#     return materials_list_1, materials_list_2, materials_list_3

def filter_and_process_w_uncertainty(parsed_data, target_image_number):
    # filtered_data = [item for item in parsed_data if int(item['image_number']) == target_image_number]

    # Find the highest part number
    max_part_number = len(parsed_data)

    # Create a list of materials with None for missing parts
    # materials = [None] * (max_part_number + 1)
    # confs = [None] * (max_part_number + 1)
    # for item in filtered_data:
    material_list_1 = []
    material_list_2 = []
    material_list_3 = []
    for item in parsed_data:
        # for mat_info in item['materials']:
        #     print(mat_info)
        #     material_list_1.append(mat_info['material'])
        #     confs.append(mat_info['material_list_2'])
        #     props.append()
        material_list_1.append(item['materials'][0])
        material_list_2.append(item['materials'][1])
        material_list_3.append(item['materials'][2])

    return material_list_1, material_list_2, material_list_3


def filter_and_process(parsed_data, target_image_number):
    filtered_data = [item for item in parsed_data if int(item['image_number']) == target_image_number]

    # Find the highest part number
    max_part_number = max(int(item['part_number']) for item in filtered_data)

    # Create a list of materials with None for missing parts
    materials_list = [None] * (max_part_number + 1)
    property_list = [None] * (max_part_number + 1)
    for item in filtered_data:
        part_index = int(item['part_number'])
        materials_list[part_index] = item['material']
        property_list[part_index] = item['property']

    return materials_list, property_list

def visualize_and_save_segmentation(original_image_path, mask_image_path, output_path, m_label, alpha=0.5):
    # Load the original image and mask
    original_image = np.array(Image.open(original_image_path).convert('RGBA'))
    mask_image = np.load(mask_image_path)  # Load mask as grayscale
    seg_map_vis = vis_segmap(mask_image)
    # Get the tab10 colormap
    cmap_tab10 = mpl.colormaps['tab10']

    # Create a color segmentation map with an alpha channel
    segmentation_map = np.zeros((mask_image.shape[0], mask_image.shape[1], 4), dtype=np.uint8)

    unique_labels = np.unique(mask_image)
    for label in unique_labels:
        if label == -1:
            segmentation_map[mask_image == label] = [0, 0, 0, 0]  # Transparent background
        else:
            print(m_label, label)
            color = np.array(cmap_tab10(m_label[label] % 10)[:3]) * 255
            segmentation_map[mask_image == label, :3] = color
            segmentation_map[mask_image == label, 3] = 255  # Fully opaque for labeled regions

    # Blend the original image with the segmentation map using the alpha parameter
    blended_image = np.zeros_like(original_image, dtype=np.uint8)
    for i in range(4):  # Loop through RGBA channels
        blended_image[:, :, i] = (original_image[:, :, i] * (1 - alpha) + 
                                  segmentation_map[:, :, i] * alpha).astype(np.uint8)

    # Create an empty image with an alpha channel for the combined image
    combined_image_with_alpha = np.zeros((original_image.shape[0], original_image.shape[1] * 3, 4), dtype=np.uint8)

    # Add the original image to the left side of the combined image
    combined_image_with_alpha[:, :original_image.shape[1], :] = original_image

    # Add the seg image to the right side of the combined image
    combined_image_with_alpha[:, original_image.shape[1]:2*original_image.shape[1], :] = seg_map_vis

    # Add the blended image to the right side of the combined image
    combined_image_with_alpha[:, 2*original_image.shape[1]:, :] = blended_image

    # Save the combined image with transparency
    plt.imsave(output_path, combined_image_with_alpha)
    return Image.fromarray(combined_image_with_alpha)


def visualize_and_save_segmentation(original_image_path, mask_image_path, output_path, segmented_path, legend_colors, m_label, alpha=0.5):
    # Load the original image and mask
    original_image = np.array(Image.open(original_image_path).convert('RGBA'))
    mask_image = np.load(mask_image_path)  # Load mask as grayscale
    seg_map_vis = vis_segmap(mask_image)
    # Get the tab10 colormap
    cmap_tab10 = mpl.colormaps['tab10']

    # Create a color segmentation map with an alpha channel
    segmentation_map = np.zeros((mask_image.shape[0], mask_image.shape[1], 4), dtype=np.uint8)

    unique_labels = np.unique(mask_image)
    for label in unique_labels:
        if label == -1:
            segmentation_map[mask_image == label] = [0, 0, 0, 0]  # Transparent background
        else:
            print(m_label, label)
            if label >= len(m_label):
                break
            # color = np.array(cmap_tab10(m_label[label] % 10)[:3]) * 255
            color = np.array(legend_colors[m_label[label]])[:3] * 255
            segmentation_map[mask_image == label, :3] = color
            segmentation_map[mask_image == label, 3] = 255  # Fully opaque for labeled regions

    # Blend the original image with the segmentation map using the alpha parameter
    blended_image = np.zeros_like(original_image, dtype=np.uint8)
    for i in range(4):  # Loop through RGBA channels
        blended_image[:, :, i] = (original_image[:, :, i] * (1 - alpha) + 
                                  segmentation_map[:, :, i] * alpha).astype(np.uint8)

    # Create an empty image with an alpha channel for the combined image
    combined_image_with_alpha = np.zeros((original_image.shape[0], original_image.shape[1] * 3, 4), dtype=np.uint8)

    # Add the original image to the left side of the combined image
    combined_image_with_alpha[:, :original_image.shape[1], :] = original_image

    # Add the seg image to the right side of the combined image
    combined_image_with_alpha[:, original_image.shape[1]:2*original_image.shape[1], :] = seg_map_vis

    # Add the blended image to the right side of the combined image
    combined_image_with_alpha[:, 2*original_image.shape[1]:, :] = blended_image

    # Save the combined image with transparency
    # plt.imsave(output_path, combined_image_with_alpha)
    plt.imsave(segmented_path, blended_image)
    return Image.fromarray(combined_image_with_alpha)


def visualize_and_save_heatmap(original_image_path, mask_image_path, output_path, segmented_path, legend_colors, properties, m_label, alpha=0.5):
    # Load the original image and mask
    original_image = np.array(Image.open(original_image_path).convert('RGBA'))
    mask_image = np.load(mask_image_path)  # Load mask as grayscale
    seg_map_vis = vis_segmap(mask_image)
    # Get the tab10 colormap
    cmap_tab10 = mpl.colormaps['tab10']

    H, W = mask_image.shape[:2]

    # RGBA segmentation image
    segmentation_map = np.zeros((H, W, 4), dtype=np.uint8)  # alpha=0 (transparent) by default
    heatmap = np.full((H, W), np.nan, dtype=np.float32)

    # --- build a lookup: color(tuple uint8 RGB) -> property value ---
    # properties: {key: ([r,g,b,a?] in 0..1 or 0..255?, value)}
    def to_u8_rgb(x):
        x = np.array(x[:3], dtype=float)
        if x.max() <= 1.0:  # assume 0..1
            x = (x * 255.0).round()
        return x.astype(np.uint8)

    color_to_prop = {}
    for _, v in properties.items():
        rgb_u8 = tuple(to_u8_rgb(v[0]))
        try:
            color_to_prop[rgb_u8] = float(v[1])
        except (ValueError, TypeError):
            # If it's not numeric (e.g. "friction coefficient"), skip or mark as NaN
            color_to_prop[rgb_u8] = 0

    unique_labels = np.unique(mask_image)
    print(color_to_prop)

    for label in unique_labels:
        if label == -1:
            # leave alpha 0 and heatmap NaN
            continue

        if label >= len(m_label):
            # no mapped material for this label
            continue

        # get the target color for this label (legend_colors[m_label[label]] is assumed 0..1 RGBA/RGB)
        col = legend_colors[m_label[label]]
        rgb_u8 = tuple(to_u8_rgb(col))

        # paint color (RGB) and make those pixels opaque
        mask = (mask_image == label)  # (H, W) bool
        segmentation_map[mask, 0:3] = np.array(rgb_u8, dtype=np.uint8)
        segmentation_map[mask, 3] = 255

        # write property value via lookup (fallback to NaN if not found)
        prop_val = color_to_prop.get(rgb_u8, np.nan)
        heatmap[mask] = prop_val

    # Blend the original image with the segmentation map using the alpha parameter
    blended_image = np.zeros_like(original_image, dtype=np.uint8)
    for i in range(4):  # Loop through RGBA channels
        blended_image[:, :, i] = (original_image[:, :, i] * (1 - alpha) + 
                                  segmentation_map[:, :, i] * alpha).astype(np.uint8)
    # Save the combined image with transparency
    # plt.imsave(output_path, combined_image_with_alpha)
    # plt.imsave(segmented_path, heatmap)
    save_simple_heatmap(
        heatmap=heatmap, 
        save_path="heatmap.png",
        label="Expected Coefficient of Friction"
    )
    return None


def save_simple_heatmap(heatmap, save_path, label="Expected Coefficient of Friction"):
    plt.figure(figsize=(6, 4))
    
    # Plot the heatmap with Reds color scheme
    im = plt.imshow(heatmap, cmap="magma")
    plt.axis("off")

    # Add colorbar with label
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(label, rotation=270, labelpad=15, fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close()


def parse_material(materials):
    material_mapping = {}
    counter = 0
    print("materials: ", materials)

    # Convert the list
    converted_list = []
    m_name_index = []
    for material in materials:
        if material is None or material == "-1":
            converted_list.append(-1)
        else:
            if material not in material_mapping:
                print(material)
                material_mapping[material] = counter
                m_name_index.append(material)
                counter += 1
            converted_list.append(material_mapping[material])

    return converted_list, m_name_index



def make_legend(colors, names, ncol=1, figsize=(2.0, 2.5), savefile=None, show=False):
    plt.style.use('fast')
    plt.rcParams["font.family"] = "Times New Roman"
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor('white')
    plt.axis('off')
    
    # Create legend with color boxes
    ptchs = []
    for color, name in zip(colors, names):
        print(name)
        if len(name) > 10:  # Wrap long names
            name = name.replace(' ', '\n')
        ptchs.append(mpatches.Patch(color=color[:3], label=name))
    
    # Add legend to the figure
    leg = plt.legend(handles=ptchs, ncol=ncol, loc='center left', prop={'size': 18}, 
                     handlelength=1, handleheight=1, facecolor='white', framealpha=0)
    plt.tight_layout()

    # Save the figure to a BytesIO object
    img_bytes = BytesIO()
    if savefile is not None:
        plt.savefig(savefile, dpi=400)

    plt.savefig(img_bytes, format='png', dpi=400)
    img_bytes.seek(0)  # Rewind the buffer

    # Convert the image to a PIL Image object
    img = Image.open(img_bytes)

    if show:
        plt.show()
    plt.close()

    return img  # Return the image as a PIL Image object

    


def vis_segmap(seg_map):
    # Create a blank image
    vis_mask = np.zeros((seg_map.shape[0], seg_map.shape[1], 4), dtype=np.uint8)

    # Get unique values in the mask
    unique_values = np.unique(seg_map)

    # Create color mapping
    colors = {}
    for value in unique_values:
        if value == -1:
            colors[value] = [0, 0, 0, 0]  # Transparent background
        elif value >= 0:
            random_color = np.random.choice(range(256), size=3)
            colors[value] = list([random_color[0], random_color[1], random_color[2], 255])  # Assign random colors

    # Map different numbers to different colors
    for key in colors.keys():
        vis_mask[seg_map == key] = colors[key]
    img = Image.fromarray(vis_mask)
    # img.save("debug.png", "PNG")
    return img
