# Limitations

Known limits and technical constraints of the current release.

## Out of scope

- Internal tiling of large frames during inference.
- Custom model knobs (top-level attributes mapped to Nuke/CatFileCreator knobs).
- Upscaling models.
- Output clamping of matte channels (a `Clamp` node in Nuke is left to the user).
- TensorBoard logging; gradient accumulation.
- A general global configuration file: only the enabled CUDA GPU list lives in `_work/.exocat.json`; per-dataset settings are stored in `_work/<dataset>/settings.json`.
- Tiled EXR writing: EXR output is scanline format via OpenImageIO.

## Full-frame inference memory

ExoCat models run the whole frame at once and do not tile internally. Test-frame previews during training, `exocat predict` and the `verify` size matrix also run the model on full frames, so memory use grows with frame size and model size. `verify` measures time and peak memory for 1x1, 2x3, 3x5, 37x53, frame-multiple, 2K and 4K shapes for the model being verified. There is no built-in memory threshold; large frames can fail with out-of-memory errors on machines with insufficient memory.

## Nuke 17.0+ compatibility

- The exported `.pt` is a standalone TorchScript model compatible with the `CatFileCreator` node in Nuke 17.0+.
- ExoCat does not run inside Nuke and does not create `.cat` files; conversion to `.cat` and inference in Nuke are done outside ExoCat.
- The deliverable is only the `.pt`; there is no Nuke-specific script snippet or channel sidecar.

## Platform compatibility

- macOS: Apple Silicon (arm64) only. Intel macOS is not supported and the macOS launcher stops with a clear message.
- Linux x86_64/aarch64 and Windows amd64/arm64 are supported by the provided launchers.
- Exported `.pt` files are created and verified under PyTorch 2.7.1 in the isolated export environment. The compatibility target for Nuke is Nuke 17.0+.

## Perceptual loss and weights

- VGG16 perceptual loss is off by default and uses `vgg/vgg16-397923af.pth` in the current working folder (or an explicit `--perceptual-weights` path); there is no automatic download. The weights are not shipped with ExoCat and are not embedded in `.pt`; the user downloads them separately and accepts their terms (see `NOTICE`).
- In the TUI the SETUP switch turns on only when the weights file is present; in command-line mode a missing file prints a warning and training continues without perceptual loss.
- Perceptual loss uses a fixed differentiable symlog+sRGB view transform for training gradients even when previews use OCIO.

## Data and training limits

- Training frames must fit `crop_size`; smaller training frames are rejected rather than padded. Test frames have no minimum crop check and may have any resolution; they only need all input channels.
- Result quality is not automatically gated: `quality_threshold` only warns.
- Resume allows only `epochs`, `checkpoint_interval` and `gpu` changes; changing batch/model/crop/seed requires a new run. Changing dataset channels invalidates resume; training frames may use a different resolution from the original run if all current training frames share it and are at least `crop_size`. Normalization coefficients from the run record are retained.
- Reproducibility with the same seed is a CPU target; CUDA/MPS runs may differ due to parallel execution. Checkpoint state does not store RNG state; per-epoch plans are derived from `seed + epoch`, so crops and augmentations for an epoch are reproducible.
- Cache stores full decoded frames as float32; disk requirement is estimated from headers and shown before building. `predict` does not use the cache.
- `predict` and `verify` scan the dataset without moving files, decoding frames to compute normalization statistics before running the model.
- Normalization percentiles use deterministic subsampling above 1,000,000 samples per channel.
- Only the latest checkpoint pair per run is kept for resume; old `.pt` files whose checkpoint was pruned cannot be verified with `exocat verify`.

## Runtime and export

- TorchScript scripting, saving and export verification run under torch 2.7.1 in the isolated export environment; training and `predict` use the main environment (torch 2.16 in the pinned lock).
- `verify` requires the final `.pt` and the matching checkpoint JSON/safetensors; `predict` and Nuke use the `.pt` directly.
