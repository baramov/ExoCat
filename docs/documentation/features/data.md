# Feature: Data Pipeline

Purpose: turn a folder of EXR pairs under `_work/<dataset>/` into validated, normalised, optionally cached crops and frames for training, inspect, predict and verification.

## Inputs and outputs

- Input: `_work/<dataset>/` with optional `input/` and root EXR files named with `_in_`, `_gt_`, `_test_` markers.
- Outputs: an in-memory `DatasetScan` (channels, norms, pairs, test files, warnings), an optional `input/` folder with moved files, an optional `_cache/` folder, and crops/frames requested by callers. See [data-model.md](../data-model.md) for schemas and invariants.

Related code: [`data/shots.py`](../../../src/exocat/data/shots.py), [`data/exr.py`](../../../src/exocat/data/exr.py), [`data/stats.py`](../../../src/exocat/data/stats.py), [`data/dataset.py`](../../../src/exocat/data/dataset.py), [`data/cache.py`](../../../src/exocat/data/cache.py), [`data/augment.py`](../../../src/exocat/data/augment.py).

## Behaviour

1. **Discovery:** every non-hidden directory inside `_work/` is a dataset. `inspect_datasets()`, `predict` and `verify` scan without moving files (`prepare=False`); `train_dataset()`/`resume_dataset()` call `DatasetScan.scan(prepare=True)`, which first runs `prepare_input()`.
2. **Move to `input/`:** collisions with existing names are detected before any move and raise `DatasetError` with a hint; otherwise all root EXR files are moved, including files with unknown names. Non-EXR files stay untouched.
3. **Pairing and duplicates:** files are grouped by kind and frame number. Byte-identical duplicates on a side are skipped with a warning; conflicting same-frame files are an error. Unpaired files are skipped with warnings. Test files are collected separately.
4. **Validation:** headers are read first (width, height, channels, dtype); then training files are checked for identical channel lists per side, identical resolution, minimum crop size, and half/float types; test frames are checked for missing input channels and decoded for readability. Only then are training frames decoded for statistics.
5. **Normalisation:** paired training frames are streamed into `NormAccumulator` for `_in` and `_gt` separately; test frames are decoded to verify readability but do not enter statistics.
6. **Channel classes and residual:** classes are resolved with `Settings.channel_classes` overrides; `residual_channel_map()` returns an output→input index list only when the two channel sets have the same length and names and `Settings.residual` is true.
7. **Crop loading:** `CropLoader.load_pair()` reads crops as an OpenImageIO sub-region (`ImageBuf` + `get_pixels(ROI)`) unless cache is enabled, in which case full frames are served from `_cache/` and sliced. Test/input frames are read full with channel selection by name.
8. **Cache:** `FrameCache.prepare()` writes float32 HWC `.npy` files plus `manifest.json`; validity requires the same source file set with identical size and mtime. `estimate_cache_bytes()` sums decoded float32 sizes for all files before building. `--rebuild-cache` forces a rebuild.
9. **Augmentation:** `augment_pair()` applies paired horizontal flip, vertical flip, 90-degree rotation (each probability 0.5) and an exposure factor in `[0.5, 2]` with probability 0.5 to colour channels only, on both input and ground truth. The training loop precomputes a plan per pair per epoch from `seed + epoch * 1000003` so resumes reproduce the same epoch without RNG state.

## Edge cases and errors

| Case | Result |
|---|---|
| Empty dataset | CLI/TUI skips with warning; `DatasetScan.scan` raises `DatasetError("no EXR files found")` if called directly. |
| No pairs (only test/unpaired) | `DatasetError("no EXR pairs found")` with hint. |
| Name collision in `input/` | `DatasetError`; nothing moved. |
| Channel list differs within a side | `DatasetError` naming reference and offending file. |
| Resolution differs | `DatasetError` naming files and sizes. |
| Frame smaller than crop | `DatasetError` naming file and crop size. |
| Test frame missing input channel | `DatasetError` naming file and channels. |
| No test frames | Warning `no test frames: previews disabled`; training continues without test previews. |
| Corrupt/unreadable EXR | `DatasetError` naming file and underlying message. |
| Test frames of another resolution | Allowed; preview/predict run on the full test frame. |

## Limitations

- Cache stores every decoded EXR in the dataset (paired input + output + test) as float32. `CropLoader` keeps a bounded in-memory copy (up to 256 MB) of recently used cached frames to avoid re-reading `.npy` files every step. `predict` does not use the cache.
- Normalisation percentiles are sampled deterministically for very large channels (cap 1,000,000 samples per channel).
- Test frames are not subject to the training `crop_size` minimum; a test frame smaller than the crop can still be used for previews and predict.
