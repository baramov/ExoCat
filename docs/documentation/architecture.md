# Architecture

ExoCat is split into a pure core (data scanning, model, training, export, verification), a thin subscriber layer (plain/JSON reporter and Textual TUI), and an isolated export environment. The core emits typed events and does not import UI code. Multi-GPU training in the CLI and TUI uses a pure scheduler plus one child worker process per active GPU; single-device/CPU/MPS paths use worker threads and a queue.

## Components

```mermaid
flowchart TD
    CLI[exocat.cli] --> CFG[config.Settings / RunRecord]
    CLI --> GPU[gpu detection / .exocat.json]
    CLI --> SCHED[training.scheduler / runner / worker]
    CLI --> DATA[data.shots / exr / stats / dataset / cache / augment]
    CLI --> TRN[training.loop]
    CLI --> PRED[predict]
    CLI --> VER[export.verify]
    TRN --> MODELS[models.sizes / blocks / unet / wrapper]
    TRN --> CKPT[training.checkpoint]
    TRN --> PREV[training.preview]
    TRN --> MET[training.metrics]
    TRN --> LOSS[training.losses]
    TRN --> AUTO[training.auto]
    TRN --> DIST[training.dist]
    TRN --> EV[events]
    TRN --> EXP[export.torchscript]
    EXP -->|uv run --project envs/export-torch2.7.1| SUB[(export process torch 2.7.1)]
    CLI --> UI1[ui.plain]
    TUI[ui.tui.app + widgets + ui.logo] --> EV
    TUI --> TRN
    TUI --> GPU
    DATA --> OIIO[(OpenImageIO)]
```

| Module | Responsibility |
|---|---|
| [`src/exocat/contract.py`](../../src/exocat/contract.py) | File-name markers, channel classification, symlog math, timestamp format. |
| [`src/exocat/config.py`](../../src/exocat/config.py) | `Settings`, validation, CLI overrides, `RunRecord` JSON persistence and resume validation. |
| [`src/exocat/gpu.py`](../../src/exocat/gpu.py) | CUDA GPU detection, global enabled-GPU list in `_work/.exocat.json`, toggle/intersection helpers, device labels. |
| [`src/exocat/vgg.py`](../../src/exocat/vgg.py) | VGG16 perceptual-loss weights discovery in the bundled `vgg/` folder and missing-weights fallback. |
| [`src/exocat/errors.py`](../../src/exocat/errors.py) | Typed errors with optional hint and structured `to_dict()`. |
| [`src/exocat/events.py`](../../src/exocat/events.py) | Typed event dataclasses, JSON serialisation and fixed-column log formatting. |
| [`src/exocat/data/shots.py`](../../src/exocat/data/shots.py) | Dataset folder discovery, `input/` move with collision checks, frame pairing and duplicates. |
| [`src/exocat/data/exr.py`](../../src/exocat/data/exr.py) | OpenImageIO read/info/full frame/lazy crop/write EXR/PNG wrapper. |
| [`src/exocat/data/stats.py`](../../src/exocat/data/stats.py) | Streaming per-channel percentile accumulator and round-number normalisation. |
| [`src/exocat/data/dataset.py`](../../src/exocat/data/dataset.py) | Dataset scan/validation, channel resolution, crop loader, `inspect_datasets`. |
| [`src/exocat/data/cache.py`](../../src/exocat/data/cache.py) | Optional decoded-frame `_cache/` with size/mtime invalidation and disk estimate. |
| [`src/exocat/data/augment.py`](../../src/exocat/data/augment.py) | Paired spatial transforms and exposure augmentation. |
| [`src/exocat/models/`](../../src/exocat/models/) | Size table, ConvBlock, three explicit U-Net classes and the scriptable wrapper. |
| [`src/exocat/training/loop.py`](../../src/exocat/training/loop.py) | Public `train_dataset`/`resume_dataset` entry points, session construction, record creation, coordinated scan. |
| [`src/exocat/training/session.py`](../../src/exocat/training/session.py) | Session dataclass, schedules, step/epoch execution, checkpoints, previews, EMA/OOM/soft-stop logic. |
| [`src/exocat/training/losses.py`](../../src/exocat/training/losses.py) | Symlog/linear domain losses, soft-Dice mate, perceptual VGG16. |
| [`src/exocat/training/metrics.py`](../../src/exocat/training/metrics.py) | Metric crops, PSNR, baseline prediction, metrics CSV. |
| [`src/exocat/training/checkpoint.py`](../../src/exocat/training/checkpoint.py) | Atomic safetensors + JSON checkpoint save/restore. |
| [`src/exocat/training/preview.py`](../../src/exocat/training/preview.py) | OCIO/fixed view transform, contact sheets, test-frame previews. |
| [`src/exocat/training/auto.py`](../../src/exocat/training/auto.py) | Auto model/batch selection, analytic memory estimate, device validation, OOM helpers. |
| [`src/exocat/training/scheduler.py`](../../src/exocat/training/scheduler.py) | Pure GPU slot scheduler: FIFO queue, auto/pinned GPU assignment, disabled-GPU failure, pending clear. |
| [`src/exocat/training/runner.py`](../../src/exocat/training/runner.py) | Parent orchestration: spawns worker processes with `CUDA_VISIBLE_DEVICES`, forwards events, handles stop and result aggregation. |
| [`src/exocat/training/worker.py`](../../src/exocat/training/worker.py) | Child process entrypoint: reads job JSON, runs `train_dataset`/`resume_dataset`, streams event/result JSON lines, listens for soft stop. |
| [`src/exocat/training/dist.py`](../../src/exocat/training/dist.py) | `torchrun` detection, process group lifecycle, DDP wrapping, deterministic batches. |
| [`src/exocat/export/torchscript.py`](../../src/exocat/export/torchscript.py) | TorchScript script/save/light-check and `uv` subprocess orchestration. |
| [`src/exocat/export/verify.py`](../../src/exocat/export/verify.py) | Parity, device/dtype, size, and contract gates; verify CLI orchestration. |
| [`src/exocat/predict.py`](../../src/exocat/predict.py) | Run final `.pt` on test frames (or input frames) and write EXR results. |
| [`src/exocat/ui/plain.py`](../../src/exocat/ui/plain.py) | Plain and JSON-lines event reporter. |
| [`src/exocat/ui/theme.py`](../../src/exocat/ui/theme.py) | Palette, glyph sets, width-aware text fitting. |
| [`src/exocat/ui/logo.py`](../../src/exocat/ui/logo.py) | Logo and start wording with plain-text fallback. |
| [`src/exocat/ui/tui/widgets.py`](../../src/exocat/ui/tui/widgets.py) | Pure screen renderers with fixed column layout. |
| [`src/exocat/ui/tui/app.py`](../../src/exocat/ui/tui/app.py) | Textual app class, state dataclass, `run_tui`. |
| [`src/exocat/ui/tui/screens.py`](../../src/exocat/ui/tui/screens.py) | Focusable Canvas widget, CanvasScreen base and all screen/modal classes. |
| [`src/exocat/ui/tui/controller.py`](../../src/exocat/ui/tui/controller.py) | Key dispatch, main menu and dataset picker navigation, setup/resume form editing. |
| [`src/exocat/ui/tui/workers.py`](../../src/exocat/ui/tui/workers.py) | Inspect/train/resume/predict/verify/preview commands, multi-dataset resume scheduling, worker threads, queue drain, done row mapping. |

## Control flow: training a dataset

```mermaid
sequenceDiagram
    participant CLI/TUI
    participant Loop
    participant Scan as data.dataset
    participant Model
    participant Exp as export subprocess (2.7.1)
    CLI/TUI->>Loop: train_dataset(name, dir, settings, emit)
    Loop->>Scan: DatasetScan.scan(prepare=True)
    Scan-->>Loop: channels, norms, pairs, test frames, warnings
    Loop->>Loop: resolve_auto if needed (probe once)
    Loop->>Loop: write run record JSON
    Loop->>Model: build wrapper, AdamW, scaler, loss, EMA
    loop epochs
        Loop->>Loop: train steps (stages, crops, augment, autocast, clip, step)
        Loop->>Loop: metrics on 8 fixed crops, baseline, CSV, run record
        opt checkpoint epoch
            Loop->>Loop: save safetensors + JSON
            Loop->>Exp: export checkpoint + light check
            Exp-->>Loop: .pt saved
            Loop->>Loop: contact sheet + test previews
        end
    end
    Loop-->>CLI/TUI: TrainResult + events
```

Key invariants:

- A run record is written before training starts; at each checkpoint save `checkpoint.py` and `export/torchscript.py` share the current timestamp as suffix so a checkpoint and its `.pt` can be matched; checkpoint metadata also records the stable run suffix.
- `DatasetScan.scan()` validates headers before decoding frames; normalisation is computed from paired training frames only (test frames do not enter statistics).
- In distributed mode only rank 0 moves files, builds the cache, writes checkpoints, previews, logs and metrics; all ranks scan read-only after a barrier.

## Training worker and UI queue

- On CUDA hosts with two or more available GPUs, `exocat train` (outside `torchrun`) builds a pure `Scheduler` over trainable datasets and enabled GPUs, then `ScheduledRunner` spawns one `python -m exocat.training.worker` process per active job with `CUDA_VISIBLE_DEVICES=<physical gpu>`. Worker stdout carries line-delimited JSON event/result messages back to the parent; stdin carries the soft-stop command. Each worker calls `train_dataset`/`resume_dataset` and writes its own dataset `output/`.
- On CPU/MPS or single-GPU hosts, and in `torchrun` mode, `train` keeps the existing sequential in-process path.
- The TUI uses the same `ScheduledRunner` path in a daemon thread when multiple CUDA GPUs are available outside `torchrun`; otherwise it runs a daemon thread calling `loop.train_dataset()` / `loop.resume_dataset()` sequentially on the local device.
- Thread `emit` callbacks push `("event", event)` onto a `queue.Queue`; scheduled runner `JobStarted` events assign dataset rows to per-GPU progress blocks. The Textual app drains the queue from a `set_interval(0.1, ...)` timer at most ten times per second, updates the multi-job `TrainingState` (GPU blocks, active/queue dataset rows), and refreshes the current canvas. A separate sentinel carries training completion, inspect results, verify/predict logs and errors.
- The plain reporter is a synchronous subscriber: `PlainReporter.__call__(event)` writes fixed-column lines or one JSON object per line.

## Export environment boundary

Export and verification run in a separate uv project [`envs/export-torch2.7.1`](../../envs/export-torch2.7.1/pyproject.toml) pinned to `torch==2.7.1`, `safetensors==0.8.0`, `numpy>=2.5.5`. The main CLI invokes `uv run --project envs/export-torch2.7.1 --frozen python -m exocat.export.torchscript ...` with `PYTHONPATH` pointing at `src/`. The subprocess receives paths only and returns a single JSON line on stdout. The export process does not import OpenImageIO; verification inputs (real crops + full frame) are extracted by the main environment and passed as an `.npz`.

## Packaging and runtime view

- `pyproject.toml` uses hatchling, package `src/exocat`, entry point `exocat = exocat.cli:main`, requires Python `>=3.13,<3.14`.
- Launchers provision `uv` in `runtime/uv`, Python 3.13 in `runtime/python`, the main environment in `runtime/main`, the export environment in `runtime/export`, and a uv cache in `runtime/cache`; `_work/` is created in the tool folder. Nothing is written to system Python or user cache directories.
- The release zip ships sources, locks, launchers, README, LICENSE, NOTICE, the `vgg/` folder, the English and Russian user guides under `docs/guide/` and the export project; tests and technical documentation are repository-only.

## Trust boundaries

- EXR files are untrusted input: they are opened through OpenImageIO, validated for shape/channels, and are not executed. Names are matched with a strict regex before any file move.
- The `.pt` is executable TorchScript: verification loads it in the pinned export environment and compares it against the eager model on real crops before it is considered valid.
- The export subprocess is launched with an explicit environment; no shell string interpolation is used for arguments (`subprocess.run(list)`).
