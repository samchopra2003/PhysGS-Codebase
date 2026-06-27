import os
import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils_sam.vis_utils import parse_txt_file, filter_and_process, \
    filter_and_process, parse_material, make_legend, visualize_and_save_segmentation,cat_rgba

def vis_material_seg(base_path, vis_seg_save_base):
    case_list = os.listdir(base_path)
    cmap_tab10 = mpl.colormaps['tab10']

    case_name_last = base_path.split("/")[-1]

    ctr = 0
    image_base = f"{base_path}/images_rgb"
    # for path in case_list:
    for _ in range(len(os.listdir(image_base))):
        # case_name = os.path.join(base_path, path)
        case_name = base_path

        # case_name_last = case_name.split("/")[-1]
        # image_base = f"{case_name}/images_rgb"
        feature_base = f"{case_name}/seg"
        vis_seg_base = f"{case_name}/vis_seg"
        number_view = len(os.listdir(image_base))

        gpt_txt = os.path.join(base_path, "gpt_out", f"{ctr:02d}.txt")
        parsed_data = parse_txt_file(gpt_txt)

        # result_vis_seg_base = os.path.join(vis_seg_save_base, case_name)
        # os.makedirs(result_vis_seg_base, exist_ok=True)

        segmented_outs = os.path.join(case_name, 'seg_outs')
        os.makedirs(segmented_outs, exist_ok=True)

        legends_vis_seg_base = os.path.join(case_name, 'legends_out')
        os.makedirs(legends_vis_seg_base, exist_ok=True)

        folders = [f for f in os.listdir(vis_seg_base) if os.path.isdir(os.path.join(vis_seg_base, f))]
        # Extract numeric suffix and sort by it
        sorted_folders = sorted(folders, key=lambda x: int(re.search(r'_(\d+)$', x).group(1)) if re.search(r'_(\d+)$', x) else -1)

        # for i in range(number_view):
        mat_names_dict = {}
        for i, folder in enumerate(sorted_folders[:1]):
            # id = os.listdir(image_base)[i].split('.')[0]
            id = str(ctr)
            materials, properties = filter_and_process(parsed_data, int(id))
            converted_list, mat_names = parse_material(materials)

            show = False
            legend = make_legend([cmap_tab10(i) for i in range(len(mat_names))], mat_names, 
                        savefile=os.path.join(legends_vis_seg_base, f'{id}_legend.png'), show=show)

            img_name = case_name_last + f"_{ctr:02d}"
            img_path = os.path.join(image_base, img_name + '.png')
            s_path = os.path.join(feature_base, img_name + '_s.npy')
            ss = np.load(s_path)

            # output_path = os.path.join(result_vis_seg_base, f"{id}_seg.png")
            output_path = ''
            segmented_path = os.path.join(segmented_outs, f"{img_name}.png")
            vlm_result = visualize_and_save_segmentation(img_path, s_path, output_path, segmented_path, converted_list, alpha=1.0)

            print(case_name_last)
            final_result_vis = cat_rgba(vlm_result, legend)
            # final_result_vis.save(os.path.join(result_vis_seg_base,"combined_image.png"))

        ctr += 1    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default="gp_cases_dirs")
    args = parser.parse_args()

    base_path = args.dataset_path
    vis_seg_save_base = "./Results_" + base_path.split("/")[-1]
    vis_material_seg(base_path, vis_seg_save_base)





        
