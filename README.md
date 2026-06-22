# ContextWindGAN

ContextWindGAN is a PyTorch project for single-point wind-profile temporal downscaling. It uses naturally paired hourly Doppler wind lidar profiles from `*_3600s.nc` as input and the corresponding ten-minute profiles from `*_600s.nc` as supervision.

The first implementation only uses two channels:

- input variables: `u`, `v`
- target variables: `u`, `v`
- selected AGL heights: `[250, 275, 300, 325, 350, 375]` m

## Data Layout

Place raw files here:

```text
data/raw/
```

Expected file names are paired by prefix. For example:

```text
paris_dwl_L3V1.42_202206100000_202206110000_3600s.nc
paris_dwl_L3V1.42_202206100000_202206110000_600s.nc
```

The shared prefix is:

```text
paris_dwl_L3V1.42_202206100000_202206110000
```

Files may also be placed in `data/raw/3600s/` and `data/raw/600s/`; the
preprocessor falls back to the mixed `data/raw/` layout when the subfolders do
not contain `.nc` files.

## Height Definition

The NetCDF `altitude` coordinate is height above sea level. The configured
`selected_heights` are interpreted as common AGL heights by using a
station-specific rounded reference altitude:

```text
target_asl = station_altitude_ref + selected_heights_agl
```

The default references are:

```text
PAARBO: 100
PACHEM: 100
PAJUSS: 125
PALUPD: 75
PAROIS: 100
PASIRT: 150
```

For example, PAARBO uses `100 m` as its reference altitude, so the original
`altitude=200 m ASL` layer is treated as `100 m AGL`. Each saved sample keeps
the target ASL heights, actual ASL heights, true AGL heights, station altitude,
and rounded reference altitude in metadata.

The default common AGL layers are:

```text
[250, 275, 300, 325, 350, 375] m AGL
```

These map to different ASL layers by station, for example PAARBO uses
`[350, 375, 400, 425, 450, 475] m ASL`, while PASIRT uses
`[400, 425, 450, 475, 500, 525] m ASL`.

## Sample Definition

For each station and center hourly index `k`, the project builds:

```text
X_hourly: [2, 6, 5]
Y_10min: [2, 6, 6]
```

At training time, the dataset appends the hourly input validity mask as two
additional channels, so the model receives:

```text
x: [4, 6, 5] = [u, v, u_valid_mask, v_valid_mask]
```

This avoids confusing missing hourly inputs filled with zero after
normalization with physically valid wind values.

The hourly context defaults to:

```text
[k-2, k-1, k, k+1, k+2]
```

NetCDF `time` values mark aggregation interval end times. Therefore hourly
`3600s[k]` represents `(T_k - 1h, T_k]`, and each ten-minute `600s[j]`
represents `(T_j - 10min, T_j]`.

The supervised ten-minute target uses the six ten-minute intervals ending at
the same hourly timestamp:

```text
Y = 600s[:, 6*k-5 : 6*k+1, selected_heights]
```

For example, hourly end time `12:00` maps to ten-minute end times `11:10`,
`11:20`, `11:30`, `11:40`, `11:50`, and `12:00`, covering `11:00-12:00`.
Hourly index `k=0` is skipped because it cannot provide a complete preceding
hour of ten-minute labels.

## Preprocessing

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
bash run_preprocess.sh
```

This creates:

```text
data/processed/samples/*.pt
data/splits/train.txt
data/splits/val.txt
data/splits/test.txt
data/processed/norm_stats.pt
```

Splits are chronological by unique `center_time`, so samples from different stations at the same time stay in the same split.

## Training Generator

```bash
bash run_train_generator.sh
```

Outputs:

```text
outputs/checkpoints/best_generator.pt
outputs/checkpoints/latest_generator.pt
outputs/metrics/generator_history.json
outputs/figures/generator_loss.png
```

The generator predicts a residual correction over the configured baseline:

```text
y_pred = baseline + residual
```

## Training GAN

```bash
bash run_train_gan.sh
```

This loads `outputs/checkpoints/best_generator.pt` and trains a conditional discriminator.

Outputs:

```text
outputs/checkpoints/best_gan.pt
outputs/checkpoints/latest_gan.pt
outputs/metrics/gan_history.json
outputs/figures/gan_loss.png
```

## Evaluation

```bash
bash run_evaluate.sh
```

The evaluator compares:

- repeat baseline
- linear baseline
- checkpoint model, either Generator-only or GAN generator

Metrics include MAE, RMSE, R2, U/V MAE, speed MAE, temporal-gradient MAE, height-gradient MAE, and P90/P95/P99 speed error. GAN results are reported as-is; lower MAE is not assumed.

Evaluation outputs:

```text
outputs/metrics/test_metrics.json
outputs/figures/
```

## Dataset And Run Versioning

For formal experiments, avoid repeatedly writing into the default `data/processed` and `outputs`
folders. Use dataset IDs for preprocessing versions and run IDs for training/evaluation versions.

Example dataset build:

```bash
python scripts/preprocess_nc_pairs.py \
  --config configs/experiments/ds_agl250_375_v1.yaml \
  --dataset-id ds_agl250_375_v1
```

This writes samples, splits, normalization stats, `config_used.yaml`, `git_commit.txt`,
`manifest.json`, and `notes.md` under `data/datasets/ds_agl250_375_v1/`.

Example Generator run:

```bash
python scripts/train_generator.py \
  --config configs/experiments/gen_ds_agl250_375_v1_repeat_001.yaml \
  --dataset-id ds_agl250_375_v1 \
  --run-id gen_ds_agl250_375_v1_repeat_001
```

This writes checkpoints, metrics, figures, `config_used.yaml`, `git_commit.txt`,
`dataset_id.txt`, `run_manifest.json`, and `notes.md` under
`outputs/runs/gen_ds_agl250_375_v1_repeat_001/`.

Evaluation keeps the legacy `test_metrics.json` filename and also writes a checkpoint-specific
metrics file such as `test_metrics_best_generator.json`, so Generator and GAN evaluations can be
kept side by side.

## Prediction

Run prediction for one generated `.pt` sample:

```bash
python scripts/predict.py --config configs/default.yaml --checkpoint outputs/checkpoints/best_gan.pt --sample data/processed/samples/sample_xxx.pt
```

Default output:

```text
outputs/prediction.pt
```

## Key Files

```text
src/preprocessing_nc.py      NetCDF pairing, sample generation, splits, normalization
src/dataset.py               WindContextDataset
src/models/generator.py      ContextWindGenerator
src/models/discriminator.py  WindProfileDiscriminator
src/losses.py                masked reconstruction, consistency, gradient, GAN losses
src/metrics.py               evaluation metrics
src/visualize.py             loss curves and sample plots
```
