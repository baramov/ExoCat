# Limitations

Known limits, intentional v1 non-goals, measured risks and observed host-app behaviour.

## Deferred to later versions

- Internal tiling of large frames during inference.
- Custom model knobs (top-level attributes mapped to host knobs).
- Upscaling models.
- Output clamping of matte channels (host-side `Clamp` node is left to the user).
- TensorBoard logging; gradient accumulation; separate configuration file.
- Tiled EXR writing for previews/cache reads (EXR output is scanline format via OpenImageIO).

## Full-frame inference memory and time (measured)

Host `Inference` runs the whole frame at once (no tiling knob existed in the documented contract;
see below for what Nuke 17.0v4 actually exposes). The following was measured with the pinned
export runtime (torch 2.7.1, `envs/export-torch2.7.1`) on the development Apple Silicon machine
(51.5 GB unified memory, MPS, batch 1, cin 3, cout 4, fp32 eval, no gradient). Times include MPS
synchronisation; peak is `torch.mps.driver_allocated_memory` after the forward pass.

| Size | Frame | Forward time | Peak MPS memory |
|---|---|---|---|
| S | 2048x1080 (2K) | 0.33 s | 4.5 GB |
| S | 3840x2160 (4K) | 0.69 s | 14.8 GB |
| M | 2048x1080 (2K) | 0.59 s | 6.8 GB |
| M | 3840x2160 (4K) | 1.58 s | 22.1 GB |
| L | 2048x1080 (2K) | 0.81 s | 9.9 GB |
| L | 3840x2160 (4K) | 2.37 s | 31.2 GB |

Peak memory is allocator high-water from the MPS driver and can exceed actual physical use; on
machines with less unified memory or discrete GPUs, 4K frames with M/L models can fail with
out-of-memory inside host inference. The `verify` size matrix measures the same full-frame cases
for the model being verified. Test-frame previews generated during training and `exocat predict`
also run the model on full frames, so the same memory envelope applies there.

## Host application findings (development tests)

Tested locally with Nuke 17.0v4 on macOS arm64 (development-only script in `tests_nuke/`):

- `CatFileCreator` requires `modelId` to be non-empty; an empty model ID fails creation with an
  explicit error.
- The actual Python knob names in Nuke 17.0v4 are `torchScriptFile`, `catFile`, `channelsIn`,
  `channelsOut`, `modelId`, `createCatFile` (Creation is triggered by `nuke.execute(node, 1)`);
  `Inference` exposes `modelFile`, `useGPUIfAvailable`, `halfPrecision`, `tileSize`, `gpuName`;
  `channelsIn`/`channelsOut` on Inference are read-only text knobs (showing `None`). See
  [open-questions.md](open-questions.md).
- CPU fp32 parity against `exocat predict` on a trained fixture: max delta 7.7e-7 (16x16) and
  7.5e-7 (odd 13x19), including RGBA output.
- This Nuke 17.0v4 build reports `gpuName = Not available` on the development Mac, so
  `useGPUIfAvailable=true` and `halfPrecision=true` did not exercise a GPU/fp16 path: the output
  matched CPU fp32 to 7.7e-7. fp16 is verified in ExoCat's own export gates on MPS instead
  (deviation ~1.5e-3).
- Channels present in the input but not listed in `Channels Out` are not passed through by
  `Inference`; its output channel set is exactly the listed `Channels Out`. If `Channels Out` has
  fewer entries than the model's output channels, creation succeeds and outputs are mapped
  positionally to the listed channels (extra model outputs dropped). Users must list one output
  channel per model output in order.
- The `Inference` node in Nuke 17.0v4 exposes a `tileSize` enum knob (`None` default), contrary to the
  earlier planning note that it has no tile knob; this was not relied on by v1.

## Platform compatibility

- macOS: Apple Silicon only. Intel macOS is not supported because torch publishes no wheel for the
  pinned versions; the macOS launcher stops with a clear message on Intel.
- Linux x86_64/aarch64 and Windows amd64/arm64 launchers are provided, but have not been executed on
  real Linux/Windows machines in this development session (POSIX logic tested with fake uv/uname).
- Exported `.pt` files target torch 2.7.1 and load in newer runtimes, not older ones. Host
  application versions older than 17.0 are not supported.

## Perceptual loss and weights

- VGG16 perceptual loss is off by default and requires a user-supplied weights file path; there is
  no automatic download. ImageNet training terms are not a clean permissive license; weights are not
  in the repository or embedded in `.pt`; the user accepts the terms by downloading.
- The TUI run setup form exposes the on/off switch but has no weights-path field; the path must come
  from a pre-filled run record or a CLI command (`--perceptual-weights`).
- Perceptual loss uses a fixed differentiable symlog+sRGB view transform for training gradients even
  when previews use OCIO.

## Data and training limits

- Datasets must fit the crop size; frames smaller than the crop are rejected rather than padded.
- Result quality is not automatically gated: `quality_threshold` only warns.
- Resume allows only epochs and checkpoint interval changes; changing batch/model/crop/seed requires a
  new run. Changing dataset channels invalidates resume.
- Byte-level reproducibility is promised on CPU only; GPU/MPS training is deterministic per seed
  setup but not guaranteed bit-exact. Checkpoint state does not store RNG state; per-epoch plans are
  derived from seed+epoch so crops/augmentation for an epoch are reproducible, but optimizer
  stochasticity beyond that is not promised.
- Cache stores full decoded frames as float32; disk requirement is estimated from headers and shown
  before building.
- `predict` scans the dataset (computing norms for validation) before running the model, so on very
  large datasets it decodes frames during scan.
- Normalisation percentiles use deterministic subsampling above 1,000,000 samples per channel.

## Tooling and environment

- `torch 2.16` no longer exposes `torch.jit.load`/`script`/`save` directly on the public `torch.jit`
  module attributes in this environment; `predict` falls back to
  `torch.jit._serialization.load`, and all export scripting/loading happens under torch 2.7.1 in the
  export environment.
- The `exocat` name availability was not checked (web search unavailable during planning).
