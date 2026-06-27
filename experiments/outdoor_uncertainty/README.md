# Outdoor Uncertainty Experiments

This folder contains the RUGD/RELLIS-style outdoor scene branch used for top-k material hypotheses and uncertainty visualization.

## Scripts

```text
vlm_pipeline_uncertainty.py       Query VLM for top-3 material/property/confidence hypotheses
segment_pipeline_uncertainty.py   Convert top-k predictions into colored segment maps and legends
uncertainty_quant.py              Compute aleatoric, epistemic, and total uncertainty heatmaps
```

## VLM Output Schema

`vlm_pipeline_uncertainty.py` asks the VLM for three material hypotheses per masked region:

```text
(caption,
 [material_1, friction_1, stiffness_1, confidence_1],
 [material_2, friction_2, stiffness_2, confidence_2],
 [material_3, friction_3, stiffness_3, confidence_3])
```

The output is written to:

```text
gpt_out_uncertain/
```

`segment_pipeline_uncertainty.py` parses those outputs and writes:

```text
legend_uncertain.txt
```

`uncertainty_quant.py` uses `legend_uncertain.txt` to compute:

- aleatoric uncertainty
- epistemic uncertainty
- total uncertainty

## Typical Flow

Create masks and prompt triplets:

```bash
python experiments/abo_500/sam_pipeline.py --root_dir <outdoor_dataset>/scenes
```

Query top-k VLM predictions:

```bash
python experiments/outdoor_uncertainty/vlm_pipeline_uncertainty.py --dataset_path <outdoor_dataset> --model-version gpt-5
```

Create uncertainty legends and colored segmentations:

```bash
python experiments/outdoor_uncertainty/segment_pipeline_uncertainty.py --dataset_path <outdoor_dataset>
```

Generate heatmaps:

```bash
python experiments/outdoor_uncertainty/uncertainty_quant.py
```

`uncertainty_quant.py` currently contains a scene-specific default path near `main()`. Update that path before generating heatmaps for a different outdoor scene.

## Notes

- This branch is not the ABO-500 mass pipeline.
- The default material library is outdoor-oriented: soil, mud, grass, gravel, sand, rock, asphalt, concrete, wood, leaf litter, bark, water, snow, and ice.
- `segment_pipeline_uncertainty.py` currently processes the first view for each scene, matching the single-image outdoor uncertainty visualizations.
- Shared options used by scripts that call `get_args()` come from the root `arguments.py`.
