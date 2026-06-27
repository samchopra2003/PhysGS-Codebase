import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arguments import get_args


def ADE(preds, gts):
    point_preds = np.mean(preds, axis=1)
    return np.mean(np.abs(point_preds - gts))


def ALDE(preds, gts):
    point_preds = np.mean(preds, axis=1)
    return np.mean(np.abs(np.log(point_preds) - np.log(gts)))


def APE(preds, gts):
    point_preds = np.mean(preds, axis=1)
    return np.mean(np.abs(point_preds - gts) / gts)


def MnRE(preds, gts):
    point_preds = np.mean(preds, axis=1)
    ratios = np.vstack([point_preds / gts, gts / point_preds])
    return np.mean(np.min(ratios, axis=0))


def show_metrics(preds, gts):
    print("ADE  %.3f" % ADE(preds, gts))
    print("ALDE %.3f" % ALDE(preds, gts))
    print("APE  %.3f" % APE(preds, gts))
    print("MnRE %.3f" % MnRE(preds, gts))


def load_eval_arrays(preds_json_path, gts_json_path):
    with open(preds_json_path, "r") as f:
        preds_dict = json.load(f)
    with open(gts_json_path, "r") as f:
        gts_dict = json.load(f)

    preds = np.zeros((len(preds_dict), 2))
    gts = np.zeros(len(preds_dict))
    for i, (scene_name, pred) in enumerate(preds_dict.items()):
        preds[i] = pred
        gts[i] = gts_dict[scene_name.split("_")[0]]

    return preds, gts


def main():
    args = get_args()
    gts_json_path = args.gts_json_path
    if not os.path.exists(gts_json_path):
        gts_json_path = os.path.join(args.data_dir, "filtered_product_weights.json")

    preds, gts = load_eval_arrays(args.preds_json_path, gts_json_path)
    preds = np.clip(preds, gts.min(), gts.max())
    show_metrics(preds, gts)


if __name__ == "__main__":
    main()
