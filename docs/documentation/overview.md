# ExoCat — Overview

ExoCat is a standalone Python console application that trains an image-to-image U-Net on pairs of
scene-linear EXR frames and exports the trained network as a portable TorchScript `.pt` file. The
tool owns everything from dataset discovery to training checkpoints and export verification. It
does not require Nuke to run; its `.pt` output is compatible with `CatFileCreator` in Nuke 17
(TorchScript, libtorch 2.7.1+), and conversion to `.cat` is left to the user.

## What the tool does

1. Discovers datasets as folders inside `_work/` relative to the tool root.
2. Recognises pairing-frame files by the markers `_in_`, `_gt_` and `_test_`, moves source EXRs into
   `input/`, validates channel sets and resolution, and computes per-channel normalisation.
3. Trains a U-Net (`S`, `M` or `L`) with AdamW, warm-up and cosine learning rate, optional
   multi-resolution stages, optional EMA and optional VGG16 perceptual loss.
4. Saves the latest resumable checkpoint (safetensors plus JSON metadata) per run and exports a
   TorchScript `.pt` under torch 2.7.1 in an isolated environment every interval.
5. Generates contact sheets and test-frame previews, and provides full export verification gates.
6. Presents all of this through a Textual TUI or through plain/JSON command-line output.

## User scenarios

| Scenario | Entry points |
|---|---|
| Check the local environment | `exocat doctor`, launcher `--check` |
| Look at datasets without changing files | `exocat inspect`, TUI `/inspect` |
| Train one or all datasets | `exocat train [--only <dataset>]`, TUI `/train` setup screen |
| Extend finished or stopped runs | `exocat resume <dataset>` or `exocat resume --all`, TUI Resume picker / `/resume all`, `ctrl+r` on the done screen |
| Run the final model on frames | `exocat predict <dataset>`, TUI Predict picker / `/predict` |
| Run all export gates | `exocat verify <dataset>`, TUI Verify picker / `/verify` |
| Inspect previews | TUI `/preview` or Previews menu item |

## Capabilities and boundaries

- **Data:** EXR only, half or float, unclamped and without implicit colour management. The tool is
  colour-space agnostic except for preview display, which uses an OCIO ACES view when available and a
  fixed symlog + sRGB curve otherwise.
- **Model:** standard PyTorch modules only, one input tensor `1 x Cin x H x W`, one output tensor
  `1 x Cout x H x W`, batch size 1 at inference, output dtype equal to input dtype.
- **Training:** CPU, Apple MPS and CUDA; single process or `torchrun` with one process per GPU.
- **Output:** the only model deliverable is the `.pt` file. Run records, checkpoints, metrics CSV,
  logs, contact sheets and previews live next to it in `<dataset>/output/`.
- **Out of scope in v1:** internal tiling of large frames, custom model knobs, upscaling, output
  clamping of matte channels, TensorBoard, gradient accumulation, a global configuration file
  (per-dataset settings live in `_work/<dataset>/settings.json`).

## System context

```mermaid
flowchart LR
    U[User] -->|launcher / CLI / TUI| L[Launcher scripts]
    L -->|uv sync + run| E[ExoCat process]
    W[("_work/<dataset>/input/*.exr")] --> E
    E -->|run record, checkpoints, logs, previews| O[("_work/<dataset>/output/")]
    E -->|JSON-RPC-like subprocess via uv run| X[Isolated export env torch 2.7.1]
    X -->|TorchScript .pt| O
    U -->|CatFileCreator / Inference in Nuke 17| N[Nuke 17]
    O -->|.pt| N
```

ExoCat does not import or depend on Nuke at runtime.

## Audiences

- **Users:** unpack `exocat-1.0.0.zip`, run a launcher, put datasets in `_work/`, train and export.
- **Developers:** build and test workflows are described in [operations.md](operations.md) and
  [testing.md](testing.md); documentation lives under `docs/documentation/`.

## Further reading

- [README.md](README.md) — documentation map and coverage matrix.
- [architecture.md](architecture.md) — components, flows and threading.
- [data-model.md](data-model.md) — files, records and invariants.
- [interfaces.md](interfaces.md) — CLI, settings, events, TUI and `.pt` contracts.
- [features/data.md](features/data.md), [features/training.md](features/training.md),
  [features/export.md](features/export.md), [features/ui.md](features/ui.md).
- [limitations.md](limitations.md), [decisions/](decisions/), [open-questions.md](open-questions.md).
