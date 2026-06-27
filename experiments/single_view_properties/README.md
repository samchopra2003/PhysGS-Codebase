# Single-View Physical Property Experiments

This folder collects scripts for datasets where the evaluation is primarily single-view or point/property based rather than the full ABO-500 multi-view mass pipeline.

Examples include:

- friction and Shore hardness datasets
- terrain friction datasets
- MIT cloth/fabric stiffness experiments
- single-image VLM baselines

## Scripts

```text
vlm_predict.py          Friction/Shore-hardness style VLM prediction from masked prompt triplets
vlm_pipeline_conf.py    Single best material + friction/stiffness/confidence branch
vlm_baseline.py         Whole-image VLM baseline without SAM part prompts
eval_fabric.py          Fabric/cloth stiffness evaluation helper
estimate_eval_voxel.py  Point/voxel property evaluation helper
check_terrain_acc.py    Small terrain accuracy/metric helper
viz_heatmap.py          Property heatmap visualization helper
```

## Which VLM Script To Use

Use `vlm_predict.py` when working with the friction/hardness dataset and you want the prompt branch that predicts friction coefficient or Shore hardness from SAM prompt triplets.

Use `vlm_pipeline_conf.py` when you want a structured output with confidence:

```text
(caption, [material_name, friction, stiffness, confidence])
```

This branch is useful for terrain/friction or cloth/fabric experiments where confidence is part of the downstream filtering or evaluation.

## Typical Flow

1. Create SAM masks and prompt triplets. You can reuse:

```bash
python experiments/abo_500/preprocess_sam.py --dataset_path <scene_dir>
```

or the multi-scene version:

```bash
python experiments/abo_500/sam_pipeline.py --root_dir <dataset>/scenes
```

2. Query the VLM:

```bash
python experiments/single_view_properties/vlm_predict.py --dataset_path <scene_dir> --model-version gpt-5
```

or confidence-bearing predictions:

```bash
python experiments/single_view_properties/vlm_pipeline_conf.py --dataset_path <dataset> --model-version gpt-5
```

3. Run the dataset-specific evaluator or visualization script.

## Notes

- These scripts are intentionally separate from the ABO-500 mass pipeline because their prompts, output schemas, and metrics differ.
- Several scripts still contain dataset-specific paths for local friction/hardness or cloth datasets. Treat those as experiment templates and update paths before running.
- `eval_fabric.py` currently reads `gpt_out_conf/00.txt`, which reflects first-view/single-view fabric evaluation.
- Shared options such as `--data_dir`, split selection, and evaluation paths come from the root `arguments.py` in scripts that call `get_args()`.
