# Glossary

| Term | Meaning in ExoCat |
|---|---|
| `_work/` | Tool-root folder holding one directory per dataset; created by launchers. |
| Dataset | A folder under `_work/`; its name is the dataset name. |
| Input / GT pair | `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr` matched by frame number. |
| Test frame | `<prefix>_test_<frame>.exr` input-only frame for previews/predict/checks; not trained on. |
| `input/` | Folder created on first train; root EXR files are moved here; existing files are not overwritten. |
| Output (`output/`) | Folder next to `input/` holding run record, checkpoints, models, metrics, logs, previews, predict results. |
| Run suffix `<ts>` | `YYYYMMDD_HHMMSS` (with `_2`, `_3` counter on collision) of run start; names the run record, log and metrics CSV, preserved on resume. |
| Run record | `<dataset>_<ts>.json` storing effective settings, channels, norms, versions, status, resume history. |
| Effective settings | Settings after resolving `auto` model/batch/device and OOM batch reductions; stored in run record. |
| Channel class | `colour` (R/G/B), `matte` (A) or `data` (other), overridable per name. |
| `norm` | Per-channel multiplier chosen from p99.5 of absolute training values; baked into model input/output. |
| Residual learning | When enabled and input/output channel sets are equal, model adds mapped normalised input to U-Net output. |
| `symlog` domain | `sign(x) * log1p(|x| / b)` with `b = 0.18`; default loss/metric domain; not used inside `forward()`. |
| Soft-Dice | Continuous Dice loss applied to matte channels in the linear domain. |
| Metric crops | Eight (or fewer than eight pairs) deterministic crops from distinct frames used for per-epoch metrics/baseline. |
| Baseline | "Do nothing" prediction: input channel value for matching output names, 0 for channels absent from input, in normalised linear space. |
| Resolution stages | 30% steps at 1/4, 30% at 1/2, 40% at full crop resolution with linear area downscaling. |
| EMA | Exponential moving average of weights, coefficient 0.999, starts after 10% of steps; optional. |
| Perceptual loss | Optional VGG16 feature L1 loss on view-transformed colour channels, weight 0.1; weights from `vgg/vgg16-397923af.pth` in the program folder (or an explicit path). |
| Checkpoint | `checkpoint_epoch_<5d>_<ts>.safetensors` + `.json` holding weights, optimizer, scaler, EMA, metadata; `<ts>` is current time at save. |
| Final model | `model_epoch_<5d>_<ts>.pt` with the highest epoch number for the newest run; `<ts>` matches its checkpoint save time. |
| Export prefix | Tensor prefix in safetensors used for `.pt` (`model.` or `ema.`). |
| Light check | Export-time load and single-crop eager/scripted comparison (`max|delta| <= 1e-4`). |
| Export gates | Full `verify` checks: parity, device/dtype matrix, size matrix, contract. |
| Frame multiple | `2^depth` padding unit: 16 for S, 32 for M, 64 for L. |
| Cache | Optional `_cache/manifest.json` + `.npy` decoded frame store; invalidated by source size/mtime. |
| DDP | `torchrun` multi-process training; rank 0 writes artifacts, all ranks compute gradients. |
| Service folders | `runtime/` holds uv, Python and environments; `_work/` holds datasets; `_temporary/` holds transient verification crops. |
