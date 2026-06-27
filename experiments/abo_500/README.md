# ABO-500 Mass/Density Pipeline

This folder contains the main multi-view pipeline used for ABO-500 mass estimation.

## Scripts

```text
sam_pipeline.py                 Run SAM over scene images and create VLM prompt triplets
vlm_pipeline.py                 Query VLM for caption, material, and density
segment_pipeline.py             Convert VLM material predictions into colored segmentation images
bayesian_inf.py                 Optional Bayesian fusion for confidence-bearing VLM outputs
recon_pipeline.py               Train/export/render Nerfstudio splatfacto-big reconstructions
estimate_property_pipeline.py   Integrate predicted densities over the exported splat
evaluation.py                   Compute ADE, ALDE, APE, and MnRE
preprocess_sam.py               Single-scene SAM preprocessing wrapper
full_abo_pipeline.sh            End-to-end stage runner
```

## Expected Dataset Layout

The ABO-500 dataset and the friction/hardness dataset can be downloaded from [ajzhai/NeRF2Physics](https://github.com/ajzhai/NeRF2Physics).

The default scripts expect:

```text
/home/Downloads/data/abo_500/
  splits.json
  filtered_product_weights.json
  scenes/
    <scene_id>/
      images/
```

After preprocessing, scene folders will contain intermediate outputs such as:

```text
images_rgb/
seg/
vis_seg/
gpt_input/
gpt_out/
seg_outs/
legend.txt
legend_bayes.txt        optional, if Bayesian fusion is run
ns/
```

## End-to-End Run

From the repository root:

```bash
bash experiments/abo_500/full_abo_pipeline.sh
```

Or run stages manually:

```bash
python experiments/abo_500/sam_pipeline.py --root_dir /home/Downloads/data/abo_500/scenes
python experiments/abo_500/vlm_pipeline.py --dataset_path /home/Downloads/data/abo_500 --split test --model-version gpt-5
python experiments/abo_500/segment_pipeline.py --dataset_path /home/Downloads/data/abo_500
python experiments/abo_500/recon_pipeline.py --data_dir /home/Downloads/data/abo_500 --split test
python experiments/abo_500/estimate_property_pipeline.py --data_dir /home/Downloads/data/abo_500 --split test
python experiments/abo_500/evaluation.py --data_dir /home/Downloads/data/abo_500
```

To integrate Bayesian-refined properties, first run:

```bash
python experiments/abo_500/bayesian_inf.py --dataset_path /home/Downloads/data/abo_500 --split test
python experiments/abo_500/estimate_property_pipeline.py --data_dir /home/Downloads/data/abo_500 --split test --use-bayes
```

You can also select any scene legend explicitly with `--legend-name`, for example `--legend-name legend_bayes.txt`.

## Notes

- `vlm_pipeline.py` is the density/mass VLM path. It writes `gpt_out/`.
- `bayesian_inf.py` consumes `gpt_out_conf/`, so it is only relevant when running confidence-bearing VLM outputs.
- Most command-line defaults come from the shared root `arguments.py`; check that file when changing dataset paths, splits, prediction mode, voxel size, or evaluation paths.
