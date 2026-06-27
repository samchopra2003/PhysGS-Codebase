# PhysGS

Code for **PhysGS: Bayesian-Inferred Gaussian Splatting for Physical Property Estimation**.

Project page: https://samchopra2003.github.io/physgs/  
Paper: https://arxiv.org/abs/2511.18570

<p align="center">
  <img src="assets/overview_enhanced.png" alt="PhysGS overview" width="50%">
</p>

## Repository Layout

```text
experiments/
  abo_500/                  ABO-500 multi-view mass/density pipeline
  single_view_properties/   friction, Shore hardness, terrain, and cloth/fabric scripts
  outdoor_uncertainty/      top-k material hypotheses and uncertainty heatmaps
  nerf2physics_baseline/    legacy NeRF2Physics-style baseline scripts

visualizations/             visualization and rendering helpers

utils_sam/                  SAM/VLM parsing, visualization, Bayesian filtering helpers
pipeline/                   small data preparation utilities
assets/                     fonts and other static assets
```

Shared modules stay at the repository root because multiple experiment folders import them:

```text
arguments.py        central CLI argument definitions used across most scripts
utils.py            dataset, point cloud, image, and transform helpers
carving.py          voxel carving utilities
gpt_inference.py    LLM/VLM prompt and response helpers
feature_fusion.py   CLIP feature fusion utilities and shared CLIP constants
```

`arguments.py` is intentionally not inside an experiment folder. It is the common argument surface for ABO-500, reconstruction, baseline prediction, evaluation, and visualization scripts.

## Environment

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Nerfstudio is required for Gaussian Splatting reconstruction in the ABO-500 pipeline. Follow the official Nerfstudio installation instructions for your CUDA/PyTorch setup.

VLM scripts use the OpenAI client. Set your API key before running those stages:

```bash
export OPENAI_API_KEY=...
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="..."
```

VLM scripts that expose `--model-version` default to `gpt-4o-mini` for `--vlm gpt` and `qwen-vl-max-latest` for `--vlm qwen`; pass `--model-version gpt-5` or another supported model.

## Experiment Families

### ABO-500 Mass/Density

Use `experiments/abo_500/` for the paper's multi-view object-scale mass estimation experiment.

This path predicts per-mask material density, recolors segmentations by material, trains 3DGS, integrates densities over the exported splat/voxel field, and evaluates mass error.

```bash
bash experiments/abo_500/full_abo_pipeline.sh
```

See [experiments/abo_500/README.md](experiments/abo_500/README.md).

### Single-View Physical Properties

Use `experiments/single_view_properties/` for datasets where multi-view 3D reconstruction is unavailable or not the main evaluation path, such as friction/hardness and cloth/fabric stiffness experiments.

These scripts query a VLM for friction coefficient, Shore hardness, stiffness, and confidence from masked prompt images.

See [experiments/single_view_properties/README.md](experiments/single_view_properties/README.md).

### Outdoor Uncertainty

Use `experiments/outdoor_uncertainty/` for RUGD/RELLIS-style outdoor scenes. This branch asks for top-k material hypotheses and computes aleatoric, epistemic, and total uncertainty maps.

See [experiments/outdoor_uncertainty/README.md](experiments/outdoor_uncertainty/README.md).

### NeRF2Physics Baselines

Use `experiments/nerf2physics_baseline/` for legacy NeRF2Physics-style reconstruction, CLIP feature fusion, material proposal, and property prediction scripts retained for baseline comparison.

See [experiments/nerf2physics_baseline/README.md](experiments/nerf2physics_baseline/README.md).

### Visualization

Use `visualizations/` for interactive point-cloud/property visualization and figure helpers.

See [visualizations/README.md](visualizations/README.md).

## Notes

- The `*_conf.py` scripts are confidence/property branches, not the standard ABO density path.
- The `*_uncertainty.py` scripts are for top-k material hypotheses and uncertainty visualization.
- `utils_sam/filter_utils.py` contains the Bayesian aggregation and uncertainty helper functions used by multiple branches.
- Keep shared root modules import-stable unless you are ready to update every experiment folder.
- A few single-view and outdoor helper scripts still contain local dataset paths; their folder READMEs call those out explicitly.

## Citation

```bibtex
@inproceedings{chopra2026physgs,
  title={PhysGS: Bayesian-Inferred Gaussian Splatting for Physical Property Estimation},
  author={Chopra, Samarth and Liang, Jing and Seneviratne, Gershom and Manocha, Dinesh},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={18980--18990},
  year={2026}
}
```
