# ExoCat — Overview

ExoCat is a standalone Python console application that trains an image-to-image U-Net on pairs of scene-linear ACEScg EXR frames and exports the trained network as a portable TorchScript `.pt` file. It does not require Nuke to run. The `.pt` output is compatible with the `CatFileCreator` node in Nuke 17.0+; conversion to `.cat` is left to the user.

## What the tool does

1. Discovers datasets as folders inside `_work/` relative to the current working directory.
2. Recognises paired training files by the markers `_in_` and `_gt_` and test files by `_test_`, moves root EXRs into `input/` on training start, validates channel sets and resolution, and computes per-channel normalisation.
3. Trains a U-Net (`S`, `M` or `L`) with AdamW, warm-up and cosine learning rate, optional multi-resolution stages, optional EMA and optional VGG16 perceptual loss.
4. Saves the latest resumable checkpoint (safetensors plus JSON metadata) per run and exports a TorchScript `.pt` under torch 2.7.1 in an isolated environment at checkpoint intervals.
5. Generates contact sheets and test-frame previews and provides full export verification gates.
6. Presents all of this through a Textual TUI or through plain/JSON command-line output.

## User scenarios

| Scenario | Entry points |
|---|---|
| Check the local environment | `exocat doctor`, launcher `--check` |
| Inspect datasets without changing files | `exocat inspect`, TUI `Inspect` menu item |
| Train one or all datasets | `exocat train [--only <dataset>]`, TUI `Train` menu item and SETUP screen |
| Extend finished or stopped runs | `exocat resume <dataset>` or `exocat resume --all`, TUI `Resume` picker, `Ctrl+R` on DONE |
| Run the final model on frames | `exocat predict <dataset>`, TUI `Predict` picker |
| Run all export checks | `exocat verify <dataset>`, TUI `Verify` picker |
| Inspect previews | TUI `Previews` menu item and single-dataset picker |

## Capabilities and boundaries

- **Data:** EXR only, half or float, intended for scene-linear ACEScg frames, unclamped and without implicit colour management. Test frames may have a different resolution but must contain all input channels. Generated EXR files (previews and `predict`) are float32.
- **Model:** standard PyTorch modules only; one input tensor `1 x Cin x H x W` and one output tensor `1 x Cout x H x W`; output dtype equals input dtype. Input normalisation and output denormalisation are built into the model.
- **Training:** CPU, Apple MPS and CUDA. On hosts with two or more available CUDA GPUs, one model per enabled GPU is scheduled with a FIFO queue; single-GPU, CPU and MPS hosts train datasets sequentially.
- **Output:** the model deliverable is the `.pt` file. Run records, checkpoints, metrics CSV, logs, contact sheets, previews and predict results live in `<dataset>/output/`.
- **Out of scope:** internal tiling of large frames, custom model knobs, upscaling, output clamping of matte channels, TensorBoard, gradient accumulation, tiled EXR writing, and a general global configuration file. The only global file is `_work/.exocat.json` for the enabled CUDA GPU list; per-dataset settings live in `_work/<dataset>/settings.json`.

## System context

```mermaid
flowchart LR
    U[User] -->|launcher / CLI / TUI| L[Launcher scripts]
    L -->|uv environment check + uv run| E[ExoCat process]
    W[("_work/<dataset>/input/*.exr")] --> E
    E -->|run record, checkpoints, logs, previews| O[("_work/<dataset>/output/")]
    E -->|uv run --project envs/export-torch2.7.1 --frozen| X[Isolated export process, torch 2.7.1]
    X -->|TorchScript .pt| O
    U -->|CatFileCreator in Nuke 17.0+| N[Nuke 17.0+]
    O -->|.pt| N
```

ExoCat does not import or depend on Nuke at runtime.

## Audiences

- **Users:** extract `exocat-1.0.0.zip`, run a launcher, put datasets in `_work/`, train and export.
- **Developers:** build and test workflows are described in [testing.md](testing.md); release layout and launchers in [operations.md](operations.md).

## Further reading

- [README.md](README.md) — documentation map and coverage matrix.
- [architecture.md](architecture.md) — components, flows and threading.
- [data-model.md](data-model.md) — files, records and invariants.
- [interfaces.md](interfaces.md) — CLI, settings, events, TUI and `.pt` contracts.
- [features/data.md](features/data.md), [features/training.md](features/training.md), [features/export.md](features/export.md), [features/ui.md](features/ui.md).
- [limitations.md](limitations.md), [glossary.md](glossary.md).
