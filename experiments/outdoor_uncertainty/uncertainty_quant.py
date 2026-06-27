import json
import re
from pathlib import Path
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils_sam.filter_utils import compute_uncertainties

# def parse_material_txt(file_path):
#     # Read raw text
#     with open(file_path, 'r') as f:
#         raw = f.read().strip()
    
#     # --- Fix common JSON issues ---
#     # Remove trailing commas before closing braces/brackets
#     raw = re.sub(r',\s*([\]}])', r'\1', raw)
#     # Add closing brace if missing
#     if not raw.endswith('}'):
#         raw += '}'
    
#     try:
#         data = json.loads(raw)
#     except json.JSONDecodeError as e:
#         raise ValueError(f"JSON parsing error: {e}")
    
#     parsed = []
#     for key, value in data.items():
#         # Expected format:
#         # key: [[r, g, b, a], [mat1, prop1, conf1], [mat2, prop2, conf2], [mat3, prop3, conf3]]
#         if not isinstance(value, list) or len(value) < 4:
#             continue
        
#         rgba = value[0]
#         materials = []
#         for mat in value[1:]:
#             if len(mat) == 3:
#                 material = str(mat[0]).strip()
#                 try:
#                     density = float(mat[1])
#                 except ValueError:
#                     density = None
#                 try:
#                     confidence = float(mat[2])
#                 except ValueError:
#                     confidence = None
#                 materials.append({
#                     "material": material,
#                     "density": density,
#                     "confidence": confidence
#                 })
        
#         parsed.append({
#             "id": key,
#             "rgba": rgba,
#             "materials": materials
#         })
    
#     return parsed


import json
import re
from typing import List, Dict, Any, Optional

def parse_material_txt(file_path: str) -> List[Dict[str, Any]]:
    """
    Expects JSON like:
    {
      "0": [[r,g,b,a], {"material":"water","friction":0.03,"stiffness":2.2,"confidence":0.78},
                      {"material":"ice",...}, {"material":"snow",...}],
      "1": [[r,g,b,a], {...}, {...}, {...}]
    }

    Returns a list of dicts:
    {
      "id": "0",
      "rgba": [r,g,b,a],
      "materials": [
        {"material":"water","friction":0.03,"stiffness":2.2,"confidence":0.78},
        ...
      ]
    }
    """
    def to_float_safe(x: Any) -> Optional[float]:
        if x is None:
            return None
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    # Read raw text
    with open(file_path, 'r') as f:
        raw = f.read().strip()

    # --- Light fixes for common JSON issues (kept for robustness) ---
    raw = re.sub(r',\s*([\]}])', r'\1', raw)  # trailing commas
    if raw and raw[0] != '{':
        raw = '{' + raw
    if raw and raw[-1] != '}':
        raw = raw + '}'

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON parsing error: {e}")

    parsed: List[Dict[str, Any]] = []

    for key, value in data.items():
        # Expect first element to be RGBA list
        if not isinstance(value, list) or len(value) < 2:
            continue

        rgba = value[0]
        if not (isinstance(rgba, list) and len(rgba) in (3, 4)):
            continue
        if len(rgba) == 3:
            rgba = rgba + [1.0]  # default alpha

        # Remaining entries should be dicts with material & numbers
        materials = []
        for entry in value[1:]:
            if not isinstance(entry, dict):
                continue
            material = str(entry.get("material", "")).strip()
            friction  = to_float_safe(entry.get("friction"))
            stiffness = to_float_safe(entry.get("stiffness"))
            confidence = to_float_safe(entry.get("confidence"))

            if not material:
                continue

            materials.append({
                "material": material,
                "friction": friction,
                "stiffness": stiffness,
                "confidence": confidence,
            })

        if not materials:
            continue

        parsed.append({
            "id": str(key),
            "rgba": rgba,
            "materials": materials
        })

    # Optional: keep stable order by numeric id when possible
    try:
        parsed.sort(key=lambda d: int(d["id"]))
    except ValueError:
        parsed.sort(key=lambda d: d["id"])

    return parsed


# def save_heatmap(img, filename, label):
#     fig, ax = plt.subplots(figsize=(8, 6))   # adjust aspect as needed
#     im = ax.imshow(img, cmap='viridis')
    
#     # Remove axis for a clean look
#     ax.axis('off')

#     # Create colorbar that matches the image height
#     cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.08)  # pad increases gap
#     cbar.ax.set_ylabel(label, fontsize=12, labelpad=15, rotation=270, va='bottom')

#     # Remove numeric ticks and border
#     cbar.set_ticks([])
#     cbar.outline.set_visible(False)

#     # Save tightly cropped figure
#     plt.tight_layout()
#     plt.savefig(filename, dpi=300, bbox_inches='tight', pad_inches=0.05)
#     plt.close()

import matplotlib.pyplot as plt
from matplotlib import cm, colors
from PIL import Image

def save_heatmap(
    img,
    filename,
    label="",
    cmap_name="viridis",
    crop_right_pct=0.02,
    save_separate_cbar=True,
    vmin=None,
    vmax=None,
    dpi=300,
):
    """
    Save a heatmap with an inline colorbar, then crop the right crop_right_pct of the image,
    and optionally save a separate HORIZONTAL colorbar image using the same norm/cmap.

    Parameters
    ----------
    img : 2D array-like
        Heatmap values.
    filename : str
        Output image path (e.g., 'out.png').
    label : str
        Label for the colorbar.
    cmap_name : str
        Matplotlib colormap name.
    crop_right_pct : float
        Fraction of width to crop from the right (e.g., 0.15).
    save_separate_cbar : bool
        If True, saves a separate horizontal colorbar image with the same norm/cmap.
    vmin, vmax : float or None
        Value range for normalization. If None, uses min/max from `img`.
    dpi : int
        Output DPI.
    """
    img_arr = np.asarray(img)
    cmap = cm.get_cmap(cmap_name)

    # Normalization for both the inline and the separate colorbar
    if vmin is None:
        vmin = np.nanmin(img_arr)
    if vmax is None:
        vmax = np.nanmax(img_arr)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)

    # ---- Figure with inline colorbar (to be cropped later) ----
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(img_arr, cmap=cmap, norm=norm)
    ax.axis('off')

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
    cbar.ax.set_ylabel(label, fontsize=12, labelpad=15, rotation=270, va='bottom')
    cbar.set_ticks([])
    cbar.outline.set_visible(False)

    plt.tight_layout()
    plt.savefig(filename, dpi=dpi, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

    # ---- Crop off the right crop_right_pct of the saved image ----
    try:
        with Image.open(filename) as im_pil:
            w, h = im_pil.size
            crop_w = int(w * (1.0 - float(crop_right_pct)))
            cropped = im_pil.crop((0, 0, max(1, crop_w), h))
            cropped.save(filename)
    except Exception as e:
        print(f"[WARN] Could not crop '{filename}': {e}")

    # ---- Save a separate horizontal colorbar image ----
    if save_separate_cbar:
        # --- Separate HORIZONTAL colorbar image ---
        cbar_path = filename.replace(".png", "_colorbar.png")
        fig, ax = plt.subplots(figsize=(4.5, 1.0))
        # ax.axis('off')

        cb = plt.colorbar(
            cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=ax,
            orientation="horizontal",
        )
        cb.set_label(label, fontsize=11)
        cb.set_ticks([])               # remove numeric ticks
        cb.ax.tick_params(length=0)    # hide tick lines entirely

        # cb.ax.tick_params(labelsize=9)
        plt.tight_layout()
        plt.savefig(cbar_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
        plt.close()


def main():
    ind = 1
    data_dir = Path("/home/Downloads/curated_rudg_rellis_dset/scenes/rellis")
    legend_txt = data_dir / "legend_uncertain.txt"
    image_file = data_dir / "seg_outs" / f"{ind:02d}.png"
    parsed_data = parse_material_txt(legend_txt)
    print(len(parsed_data))

    img = cv2.imread(image_file, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    H, W = img.shape[:2]
    ale_img = np.full((H, W), 0, dtype=np.float32)   # or zeros
    epi_img = np.full((H, W), 0, dtype=np.float32)
    tot_img = np.full((H, W), 0, dtype=np.float32)

    uncertainties = compute_uncertainties(parsed_data)

    for i in range(len(parsed_data)):
        # assume parsed rgba in [0,1]; scale to uint8 to match img
        rgb = (np.array(parsed_data[i]['rgba'][:3]) * 255).round().astype(np.uint8)

        ale = float(uncertainties[0][i])
        epi = float(uncertainties[1][i])
        tot = float(uncertainties[2][i])

        mask = np.all(img == rgb, axis=-1)         # (H, W) boolean mask

        ale_img[mask] = ale
        epi_img[mask] = epi
        tot_img[mask] = tot

    uncertainty_heatmaps = data_dir / 'uncertainty_heatmaps'
    uncertainty_heatmaps.mkdir(parents=True, exist_ok=True)
    # save_heatmap(ale_img, uncertainty_heatmaps / "ale_heatmap.png", "Aleatoric Uncertainty")
    # save_heatmap(epi_img, uncertainty_heatmaps / "epi_heatmap.png", "Epistemic Uncertainty")
    # save_heatmap(tot_img, uncertainty_heatmaps / "tot_heatmap.png", "Total Uncertainty")
    save_heatmap(ale_img, "ale_heatmap.png", "Aleatoric Uncertainty")
    save_heatmap(epi_img, "epi_heatmap.png", "Epistemic Uncertainty")
    save_heatmap(tot_img, "tot_heatmap.png", "Total Uncertainty")

if __name__ == "__main__":
    main()
