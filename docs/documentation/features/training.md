# Feature: Training

Purpose: train an EXR-to-EXR U-Net per dataset with resumable checkpoints, automatic model/batch selection, optional EMA and perceptual loss, and live typed events.

Related code: [`training/loop.py`](../../../src/exocat/training/loop.py), [`training/losses.py`](../../../src/exocat/training/losses.py), [`training/metrics.py`](../../../src/exocat/training/metrics.py), [`training/checkpoint.py`](../../../src/exocat/training/checkpoint.py), [`training/preview.py`](../../../src/exocat/training/preview.py), [`training/auto.py`](../../../src/exocat/training/auto.py), [`models/`](../../../src/exocat/models/), [`training/scheduler.py`](../../../src/exocat/training/scheduler.py), [`training/runner.py`](../../../src/exocat/training/runner.py), [`training/worker.py`](../../../src/exocat/training/worker.py).

## Model

Sizes (from [`models/sizes.py`](../../../src/exocat/models/sizes.py)):

| Size | Levels | Base | Channels | Frame multiple |
|---|---|---|---|---|
| S | 4 | 32 | 32, 64, 128, 256 | 16 |
| M | 5 | 48 | 48, 96, 192, 384, 768 | 32 |
| L | 6 | 64 | 64, 128, 256, 512, 1024, 2048 | 64 |

- Three explicit TorchScript-friendly U-Net classes (`UNetS`, `UNetM`, `UNetL`) composed of `ConvBlock` (3x3 conv → GroupNorm(8) → ReLU twice), `F.max_pool2d` downsampling, `nn.Upsample(nearest)` + concat + `ConvBlock` upsampling, and a 1x1 head.
- Three wrapper classes (`ExoCatModelS/M/L`) contain the U-Net and the normalisation/residual buffers. `forward_norm()` returns the normalised prediction; `forward()` denormalises and casts to `input.dtype`. Residual learning adds `index_select(normalised_input, residual_map)` when enabled.
- Padding uses replicate padding to a multiple of `frame_multiple`.

## Auto size and batch

`resolve_auto()` in [`auto.py`](../../../src/exocat/training/auto.py):

- If both size and batch are explicit, no probe runs.
- With `auto` size and batch: `L` if it fits with batch ≥ 8, else `M` if it fits with batch ≥ 4, else `S`; batch is the largest fitting value from 1 to 32, capped by the number of dataset pairs for auto selection.
- Memory budget is `0.85 × available device memory` (CUDA free memory; MPS recommended max capped by system available; CPU system available).
- Selection uses an analytic estimator (`estimate_memory_bytes`) with binary search; on CUDA/MPS the chosen candidate is validated with real forward/backward/AdamW probe attempts and reduced if over budget, falling back to a smaller size when required. CPU selection is analytic only.
- Resolved `model_size` and `batch_size` are stored in the run record as effective settings.
- On CUDA, `Settings.gpu` selects `auto` (current/default GPU) or an explicit physical index; the selected device is used for probing, training, checkpoints and previews, its physical index is recorded in the run record `gpu` field, and a `device` log line shows labels such as `cuda:1`. On CPU/MPS the `gpu` preference is ignored.
- During training, an OOM `RuntimeError` reduces the batch by half (minimum 1), emits a warning, restarts the epoch with the new batch and rebuilds the schedule; batch 1 OOM fails the dataset.

## Epoch and schedule

- An epoch is one pass over all pairs with one random crop per pair; `steps_per_epoch = ceil(pairs / batch)`. A partial last batch is kept.
- Fixed optimizer: AdamW, base learning rate `1e-3`, warm-up over the first 5% of total steps, cosine decay to 0, gradient clipping threshold `1.0`, no gradient accumulation.
- Multi-resolution stages (flag on by default): first 30% of steps at 1/4 resolution, next 30% at 1/2, final 40% at full resolution. Crops are area-downscaled in the linear domain with `F.interpolate(mode="area")` before normalisation.
- Mixed precision: fp32 master weights, autocast fp16 on MPS, fp16 or bf16 on CUDA, CPU fp32. Loss is computed in fp32; `torch.amp.GradScaler` is used on the training device. A non-finite loss or gradient disables AMP and retries the step in fp32; persistent non-finite values fail the dataset.
- Seeds: `random`, numpy and torch are seeded from `Settings.seed`; per-epoch crop/augmentation plans are derived from `seed + epoch * 1000003`; byte-level reproducibility is a CPU target only.

## Losses

Implemented in [`losses.py`](../../../src/exocat/training/losses.py):

- Default domain `symlog`: `sign(x) * log1p(|x| / b)` with `b = 0.18`; alternative `linear`.
- Matte channels use the linear domain for L1/L2 and add `soft_dice_loss` (mean over matte channels).
- Default weights L1 = 1, L2 = 0; total = L1 + L2 (0) + soft-Dice.
- Perceptual loss (off by default): VGG16 features loaded from `vgg/vgg16-397923af.pth` in the working folder (or an explicit `perceptual_weights` path; no automatic download); missing weights disable perceptual loss with a warning. Layers relu1_2, relu2_2, relu3_3, relu4_3, weight 0.1, colour channels only, evaluated on the fixed view-transformed frame (`symlog` b=0.18 scaled by `symlog(4)` + sRGB OETF) with ImageNet mean/std normalisation. Colour channels are truncated or repeated to 3 if the dataset does not have exactly 3 colour channels.

## Metrics and previews

- Up to eight metric crops on up to eight distinct frames are chosen once from the seed (`choose_metric_crops`); they are preloaded once and evaluated as one batch in normalised linear space every `metrics_interval` epochs (default 10), plus the first epoch of the session and the target epoch. Between evaluations the last values are reported to progress events; metrics CSV rows are written only when evaluated.
- `psnr` is mean per-channel PSNR with peak 1; baseline uses input channel value for output channels present in the input and 0 for absent channels and is computed once per run. `delta = psnr - baseline_psnr`.
- Optional `quality_threshold` emits a warning when PSNR is below it; it does not block.
- Contact sheets at checkpoint epochs show up to 4 rows of `input | gt | output`. Test previews show `input | output` PNG plus a scene-linear float32 EXR of model output. View transform is OCIO with an ACES view when supported by OpenImageIO and a suitable display/view exists in `$OCIO` or `ocio://default`, otherwise fixed symlog + sRGB; the chosen label is stored in the run record.
- Checkpoints, `.pt`, contact sheets and previews are saved at checkpoint intervals and at the final epoch; metrics CSV is appended when metrics are evaluated; the training log appends emitted events continuously.

## Checkpoints, EMA and resume

- Checkpoints are written at `checkpoint_interval` epochs and at the final epoch, plus a soft-stop checkpoint when the last completed epoch was not already checkpointed. Each checkpoint uses the current timestamp at save time for its filename, writes safetensors (model, EMA when enabled, optimizer) and JSON metadata atomically (with the stable `run_suffix` in metadata), then exports `model_epoch_<5d>_<ts>.pt` with the same timestamp via the torch 2.7.1 subprocess. Only the latest checkpoint pair (`.safetensors` + `.json`) of a run is kept; older checkpoint pairs are removed after the new one is exported, while all `model_epoch_*.pt`, contact sheets and previews are saved at each checkpoint interval. The preview/contact-sheet folder is timestamped when first created.
- EMA (off by default): coefficient 0.999, starts after the first 10% of total steps; when it starts the EMA weights are copied from the model, then updated each step; EMA weights are exported and used for previews once started. Both weight sets live in the checkpoint when EMA is enabled.
- Soft stop: `Ctrl+C` in the CLI or in the TUI sets the stop event; the loop stops at the next step/epoch boundary, saves a checkpoint and `.pt` for the last completed epoch, marks the run record `stopped`. CLI exits 130 on `Ctrl+C`; the TUI stays open on the DONE screen and ignores `Ctrl+C` outside training.
- Resume: loads the newest run record and latest checkpoint of that run; allows only `epochs`, `checkpoint_interval` and `gpu` changes; requires new `epochs > current epoch`; restores model, EMA, optimizer, scaler, step; rebuilds warm-up/cosine for the new total steps evaluated from the current step; appends metrics and log to the same files; updates the run record's effective GPU and resume history entry; persists updates to `settings.json`.

## Multi-GPU scheduler

- `training/scheduler.py` is a pure state machine over ordered `ScheduledJob(dataset, gpu)` entries and enabled CUDA GPU ids. It emits `start`, `wait`, `finish`, `failed`, and `skipped` events and frees slots for re-dispatch when a job finishes.
- Queue order is the supplied dataset order (alphabetical for `train`). `auto` takes the lowest free enabled GPU; an explicit GPU waits for that GPU even if another is free; a later job may fill a different free GPU while a pinned job waits. An explicit GPU that is not enabled fails with `GPU N is disabled or unavailable in the global GPU selection` and does not occupy a slot. Empty datasets are filtered before scheduling and do not occupy a GPU.
- `training/runner.py` spawns one `python -m exocat.training.worker` process per active job with `CUDA_VISIBLE_DEVICES=<physical gpu>`; the worker receives `physical_gpu` so its process uses `cuda:0` while run records/logs keep the original physical index. Workers exchange line-delimited JSON events/results on stdout and accept `stop` on stdin. Each worker limits PyTorch/OpenMP threads to `max(1, cpu_count // 4)` (2 on 8 cores, 4 on 16 cores) through thread env vars and `torch.set_num_threads`.
- Soft stop sends `stop` to all active workers, clears the pending queue as skipped/not-started, and waits for active workers to save checkpoints/`.pt` and return. In the CLI, a second `Ctrl+C` terminates children and exits hard. The parent aggregates results in original dataset order; exit code is 1 if any failed, 130 if stopped/cleared, else 0.
- `exocat train` and `exocat resume --all` use the scheduler when at least two CUDA GPUs are available; otherwise they keep the sequential in-process path. The TUI uses the same scheduler in a daemon thread when at least two CUDA GPUs are available and enabled GPUs exist; otherwise it uses a sequential daemon thread. In-process training/resume rejects an explicit GPU disabled in `_work/.exocat.json`. `resume --all` and TUI batch resume default each dataset to its own run record values and allow common `epochs`/`checkpoint_interval`/`gpu` overrides; datasets without a run record or checkpoint are skipped in the picker (shown as disabled) and in the CLI summary.

## Failure semantics

- Errors after a run record exists (OOM at batch 1 during training, non-finite loss/gradient, export failure) mark the run record `failed`, emit `error_event` and `run_finished(failed)`, and return a failed `TrainResult`; other datasets in a multi-run continue.
- Early errors before a run record exists (dataset validation, corrupt EXR, collision) emit `error_event` and `run_finished(failed)` and return a failed `TrainResult` without creating `output/` artifacts. Root EXR files may already have been moved into `input/` before validation.
