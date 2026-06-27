# NeRF2Physics-Style Baseline Scripts

This folder contains legacy NeRF2Physics-style scripts retained for baseline comparison and reuse. They are not the main PhysGS ABO-500 pipeline.

## Scripts

```text
ns_reconstruction.py     Nerfstudio NeRF reconstruction and export wrapper
feature_fusion.py        Shared root module, not stored here; used by these scripts
captioning.py            BLIP-2 captioning and view selection
material_proposal.py     LLM material/property proposal
predict_property.py      CLIP kernel-regression property prediction
estimate_property.py     Older property estimation/integration script
segment_materials.py     Older material segmentation/legend writer
experiment_gs.py         Experimental Gaussian Splatting helper
```

## Typical Legacy Flow

These scripts follow the older NeRF2Physics-style decomposition:

```bash
python experiments/nerf2physics_baseline/ns_reconstruction.py --data_dir <dataset>
python feature_fusion.py --data_dir <dataset>
python experiments/nerf2physics_baseline/captioning.py --data_dir <dataset>
python experiments/nerf2physics_baseline/material_proposal.py --data_dir <dataset> --property_name density
python experiments/nerf2physics_baseline/predict_property.py --data_dir <dataset>
```

## Notes

- `feature_fusion.py` remains at the repository root because both this folder and visualization/property code import its shared CLIP constants.
- These scripts use the shared `arguments.py` CLI definitions.
- Prefer `experiments/abo_500/` for the PhysGS ABO-500 mass/density pipeline.
