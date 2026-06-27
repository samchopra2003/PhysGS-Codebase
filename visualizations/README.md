# Visualization Scripts

This folder contains visualization helpers for reconstructed scenes, material/property fields, and NeRF2Physics baseline outputs.

## Scripts

```text
visualization.py                   Interactive point-cloud and feature visualization
visualize_material_segmentation.py Material segmentation visualization helper
viz_nerf2physics.py                NeRF2Physics-style property visualization
```

## Usage

From the repository root:

```bash
python visualizations/visualization.py --scene_name <scene_id>
```

For NeRF2Physics-style property visualization:

```bash
python visualizations/viz_nerf2physics.py --scene_name <scene_id>
```

## Notes

- These scripts import shared root modules such as `arguments.py`, `utils.py`, and `feature_fusion.py`.
- `viz_nerf2physics.py` imports prediction helpers from `experiments/nerf2physics_baseline/`.
- Visualization scripts assume the relevant intermediate files already exist in the scene directory.
