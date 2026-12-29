# Data Model

Dataset paths are relative to the current working directory (the tool root when started through a launcher). Datasets live under `_work/`; `_temporary/` is used transiently by verification.

## Directory layout

```
_work/.exocat.json                        global enabled CUDA GPU list (written on GPU selection save)
_work/<dataset>/
  settings.json                           persisted per-dataset settings
  input/                                  created on first train; root EXRs are moved here
    <prefix>_in_<frame>.exr
    <prefix>_gt_<frame>.exr
    <prefix>_test_<frame>.exr
  output/
    <dataset>_<ts>.json                   run record
    checkpoint_epoch_<5d>_<ts>.safetensors
    checkpoint_epoch_<5d>_<ts>.json
    model_epoch_<5d>_<ts>.pt
    metrics_<ts>.csv
    train_<ts>.log
    contact_sheets_<ts>/epoch_<5d>.png
    previews_<ts>/<stem>.png
    previews_<ts>/<stem>.exr
    predict_<ts>/<prefix>_out_<frame>.exr
  _cache/
    manifest.json
    frames/<sha1-prefix>.npy
```

`<ts>` is `YYYYMMDD_HHMMSS` captured when the artifact is created: the run record/log/metrics use the run start timestamp (with `_2`, `_3`, ... appended on collision, see `RunRecord.next_suffix`), each checkpoint and its exported `.pt` share the current save timestamp, `contact_sheets_<ts>/` and `previews_<ts>/` use the timestamp when the first previews of a session are written, and `predict_<ts>/` uses the call time. The stable run suffix is stored in checkpoint metadata as `run_suffix`. Cache frame files use the first 16 hex characters of the SHA-1 of the source file name (`data/cache.py:31-33`).

## File-name markers and pairing

`parse_shot_filename()` in [`contract.py`](../../src/exocat/contract.py) accepts `<any prefix>_in_<digits>.exr`, `..._gt_...`, `..._test_...`; the whole pattern is case-insensitive, the prefix must be non-empty, and the frame number is digits.

Pairing is by integer frame number; prefixes are free. Unknown EXR names are ignored with a warning. Byte-identical duplicates on one side are skipped with a warning; conflicting files for the same frame are a dataset error. Unpaired `_in_`/`_gt` frames are skipped with warnings.

`prepare_input()` in [`shots.py`](../../src/exocat/data/shots.py) moves every EXR file from the dataset folder root into `input/`, including files whose names will later be ignored. Collisions are checked before moving anything; on collision the dataset fails with an error and no file is moved or overwritten.

`input/` is created only when there is at least one root EXR to move. `inspect`, `predict` and `verify` use `prepare=False` and do not move files.

## Dataset scan invariants

Implemented in `DatasetScan.scan()` in [`dataset.py`](../../src/exocat/data/dataset.py):

| Rule | Behaviour |
|---|---|
| Format | EXR only; half or float per file; mixed per-channel formats inside one file are rejected. Mixed half/float across files is represented as `dtype="mixed"`. |
| Colour | No colour conversion and no clamping; values are read as float32. Frames are intended as scene-linear ACEScg; generated EXR outputs are float32. |
| Channel rule A | Input channels are all channels in `_in` files, output channels all in `_gt` files; nothing is dropped. |
| Channel sets | Must be identical (names and order) across all paired files of a side; otherwise an error names the reference and offending files. |
| Resolution | All training files must share width and height; an error names the files. Test frames may have any resolution. |
| Crop minimum | Every paired training file must be at least `crop_size` in both dimensions; an error names the file. Test frames have no minimum crop check. |
| Test frames | Input-only; must contain every input channel; extra channels are ignored; a missing channel is an error naming the channel and file. No test frames adds a warning and disables test previews. |
| Corrupt files | Unreadable/corrupt EXR info or decode is a dataset error naming the file. |
| Empty dataset | A folder without EXR files and without `input/` is skipped by CLI/TUI with a warning. |

Channel order in tensors is the file channel order of the first paired file of each side. The canonical order is determined by the first pair (`pairing.pairs[0]`); all training files on that side must match it exactly. Test frames are reordered by name to the input channel order.

## Channel classes

`classify_channel()` in [`contract.py`](../../src/exocat/contract.py): `R`, `G`, `B` are `colour`; `A` is `matte`; all other names are `data`. `Settings.channel_classes` overrides individual names; values must be `colour`, `matte` or `data`. Classes affect loss domains, soft-Dice selection, perceptual colour-channel selection and exposure augmentation.

## Normalisation (`norm`)

Computed per channel over all paired training frames from `_in` and `_gt` separately by `NormAccumulator` in [`stats.py`](../../src/exocat/data/stats.py):

- `p99.5` is the 99.5th percentile of absolute values; values are sampled deterministically when a channel exceeds the sample budget (`max_samples=1_000_000`, per-frame stride then uniform thinning).
- If `p99.5 <= 4`, `norm = 1`.
- If the channel is constant (`min == max` over all frames), `norm = 1` and a warning is emitted.
- Otherwise `norm = nice_round(1 / p99.5)`, where `nice_round` picks the nearest of `{1, 2, 5} × 10^k` by linear mantissa distance.
- Test frames are excluded from statistics.
- Values are written to the run record and baked into the wrapper buffers: input is multiplied by `norm_in`, output is divided by `norm_out`.

## Run record

`RunRecord` in [`config.py`](../../src/exocat/config.py), saved as `output/<dataset>_<ts>.json` before training starts and updated at epochs/checkpoints/finish:

```json
{
  "schema": 1,
  "dataset": "shot01",
  "suffix": "20261226_183520",
  "settings": { "epochs": 500, "checkpoint_interval": 50, "...": "..." },
  "channels": { "in": ["R", "G", "B"], "out": ["R", "G", "B", "A"] },
  "norm": { "in": {"R": 1.0}, "out": {"R": 0.1, "A": 0.5} },
  "versions": { "exocat": "1.0.0", "python": "3.13.x", "torch": "2.16.0", "numpy": "...", "openimageio": "..." },
  "device": "mps",
  "gpu": null,
  "view_transform": "ocio:sRGB - Display:ACES 2.0 - SDR 100 nits (Rec.709)",
  "created": "2026-12-26T18:35:20+03:00",
  "updated": "2026-12-26T18:40:10+03:00",
  "status": "completed",
  "epochs_completed": 2,
  "resume_history": [
    { "time": "...", "epochs": {"from": 1, "to": 2}, "checkpoint_interval": {"from": 1, "to": 1}, "gpu": {"from": "auto", "to": "auto"} }
  ],
  "probe": { "mode": "auto", "memory_budget_bytes": 123 },
  "last_metrics": { "psnr": 30.0, "baseline_psnr": 20.0, "...": 0.0 },
  "latest_model": "model_epoch_00002_20261227_130005.pt",
  "previews_folder": "previews_20261227_130005",
  "contact_sheets_folder": "contact_sheets_20261227_130005",
  "elapsed_seconds": 12.5
}
```

Status values: `running`, `completed`, `stopped`, `failed`. Effective settings store the resolved `model_size` (`S`/`M`/`L`), resolved `batch_size` (integer), resolved `device` kind and probed values. The top-level `gpu` field stores the effective physical CUDA GPU index (`null` for CPU/MPS); `settings.gpu` keeps the per-dataset preference (`auto` or explicit index). `extra` fields (`probe`, `last_metrics`, `latest_model`, `previews_folder`, `contact_sheets_folder`, `elapsed_seconds`, `error`) are passed through by `RunRecord.from_dict`.

## Settings

`Settings` in [`config.py`](../../src/exocat/config.py); defaults are the same for CLI and TUI:

| Field | Default | Allowed |
|---|---|---|
| `epochs` | `500` | integer ≥ 1 |
| `checkpoint_interval` | `50` | integer ≥ 1 |
| `metrics_interval` | `10` | integer ≥ 1; validation metrics evaluated every N epochs (first/last always) |
| `model_size` | `auto` | `auto`, `S`, `M`, `L` |
| `batch_size` | `auto` | `auto` or integer 1..32 |
| `crop_size` | `256` | integer ≥ 1 |
| `loss_domain` | `symlog` | `symlog`, `linear` |
| `symlog_b` | `0.18` | positive finite float |
| `perceptual_loss` | `false` | bool; uses `perceptual_weights` when set, otherwise `vgg/vgg16-397923af.pth`; disabled with a warning when weights are missing |
| `perceptual_weights` | `""` | optional path to a VGG16 weights file; empty means `vgg/vgg16-397923af.pth` in the working folder |
| `ema` | `false` | bool |
| `resolution_stages` | `true` | bool |
| `cache` | `false` | bool |
| `augmentations` | `true` | bool |
| `seed` | `1337` | integer ≥ 0 |
| `device` | `auto` | `auto`, `cpu`, `mps`, `cuda` |
| `gpu` | `auto` | `auto` or non-negative integer CUDA GPU index; ignored on CPU/MPS |
| `quality_threshold` | `null` | positive finite float or null; warns only |
| `residual` | `true` | bool; residual learning is used when input and output channel sets match |
| `channel_classes` | `{}` | map channel name → `colour`/`matte`/`data` |

`validate_resume_change()` locks every field except `epochs`, `checkpoint_interval` and `gpu`, and requires the new epoch count to be strictly greater than the checkpoint's epoch. Old settings files and run records without `gpu` load with `gpu="auto"` / `gpu=null`. `settings.json` is written atomically via a temp file and `os.replace`.

## Global GPU configuration

`_work/.exocat.json` stores the enabled CUDA GPU indices:

```json
{ "enabled_gpus": [0, 1] }
```

`load_enabled_gpus()` defaults to all available CUDA indices when the file is missing or corrupt, intersects saved indices with currently available indices, and enables all available indices when the intersection is empty. `save_enabled_gpus()` writes atomically and rejects a selection that disables every available GPU.

## Checkpoint and export metadata

`training/checkpoint.py` writes two atomic files per checkpoint; only the latest checkpoint pair for a run suffix is kept (older pairs are pruned after a newer checkpoint is exported):

- `checkpoint_epoch_<5d>_<ts>.safetensors`: flat tensor map with prefixes `model.` (all model and buffer tensors), `ema.` (when EMA is enabled), and `optimizer.<index>.<field>` (AdamW state).
- `checkpoint_epoch_<5d>_<ts>.json`: `schema`, `run_suffix`, `epoch`, `step`, `seed`, `settings`, `model` (`ModelSpec`: `size`, `cin`, `cout`, `norm_in`, `norm_out`, `residual`, `residual_map`), `channels`, `norm`, `ema` (`enabled`, `decay`, `started`, `updates`), `export_prefix` (`model.` or `ema.`), `scaler` state, `amp` (`enabled`, `dtype`, `device_type`), `optimizer` param groups and parameter names, `versions`, `created`.

Export reads `model` and `export_prefix` from this JSON. `verify` requires the final `.pt` and a matching checkpoint JSON/safetensors with the same epoch and save timestamp; `predict` and Nuke consume the `.pt` without reading the checkpoint. Old `.pt` files whose checkpoint pair was pruned are not verifiable with `verify`.

## Metrics CSV

`metrics_<ts>.csv`, columns in order: `epoch,step,loss,psnr,baseline_psnr,delta,l1,l2,dice,perceptual,lr,elapsed_s`. Rows are written when validation metrics are evaluated: epoch 1 of the session, the target epoch, and every `metrics_interval` epochs (default 10). `psnr` and `baseline_psnr` are mean per-channel PSNR with peak 1 in normalised linear output space, using MSE floored at `1e-12`.

## Cache manifest

`_cache/manifest.json` stores `version: 1` and `entries` keyed by source file name: `size`, `mtime_ns`, `cache` (relative `.npy` path), `shape`, `dtype`. A cache is valid only when the source file set and every size/mtime match exactly; any change invalidates it. Frames are stored as float32 HWC `.npy`; a corrupt `.npy` is re-decoded on read.

## Events

`events.py` defines typed dataclasses serialised with `to_json()` as one line: `time`, `level`, `tag`, `type`, `message` plus event-specific fields. Worker/scheduled training events (`run_started`, `progress`, `epoch_finished`, `checkpoint_saved`, `preview_saved`, `run_finished`) carry an optional `gpu` physical index; `job_started` announces a scheduled dataset and its GPU. `event_from_dict()` reconstructs events in the parent process. Log lines use fixed columns: 8-cell time, two spaces, 9-cell tag, one space, message; continuation lines leave time and tag blank (20 cells) and keep the message column. Channel blocks wrap names with a 4-cell label field (`in  `, `out `) and a 5-cell hanging indent.

## Invariants across artifacts

- `verify` pairs a `.pt` with the checkpoint JSON/safetensors having the same epoch and save timestamp; `predict` and Nuke use the `.pt` directly.
- `model_epoch_*` names are zero-padded; the recorded `latest_model` in the run record is the final model (the highest checkpoint epoch of the run).
- Every run owns its start suffix; a resume keeps the run record suffix, output folder, log and metrics CSV, while new checkpoints/models/preview folders use their own current timestamps.
- During product operation, `_temporary/` holds transient verification crop files and is removed after subprocess use; tests also create temporary directories there.
