```
  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\_/\
  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )
  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <
  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\
  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|_|_|_)
  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝
  v1.0.0
```
# User Guide

## 1. What ExoCat is

ExoCat is a standalone console application for training an image-to-image neural network on pairs of EXR frames. Its original purpose was simple training of a model compatible with CopyCat, without Nuke on a GPU farm, but ExoCat has grown into a real alternative to CopyCat with advanced features such as a queue and simultaneous work on multiple GPUs. It does not create `.cat` files, but its result is a TorchScript `.pt` model compatible with the `CatFileCreator` node in Nuke 17.0+.

ExoCat can also be used as a universal trainer of `.pt` models for EXR pairs: the input and output channel sets are defined by your files rather than a fixed list. The program computes normalization, trains a U-Net and verifies the exported model. Nuke is not required to run ExoCat.

Training produces:

- the `.pt` model, the main deliverable;
- contact sheets and test previews;
- a training log, a metrics CSV and a JSON run record;
- a checkpoint for resuming training.

## 2. Before you start

- **Operating system:** macOS (Apple Silicon), Linux or Windows.
- **Source data:** pairs of EXR files for training and, optionally, test EXR frames.
- **Frame format:** OpenEXR with half (16-bit) or float (32-bit) channels, intended for scene-linear ACEScg. ExoCat does not convert colors or clamp values.
- **File names:** `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr`; an optional test frame is `<prefix>_test_<frame>.exr`. Markers and the `.exr` extension are case-insensitive; the frame number is an integer.
- **Consistent dataset:** all training files on one side (`_in_` or `_gt_`) must have the same channel names and order, and all training frames in the dataset must share one resolution. Test frames may have a different resolution.
- **Frame size:** training frames must be at least the selected `crop size` in both dimensions. If they are smaller, reduce `crop size` before training. The `inspect` command does not check this setting — see [known_issues.md](../documentation/known_issues.md).
- **Disk space and internet:** the first launch downloads the runtime and requires internet; the launcher shows the estimated download and required disk space before installing.
- **Normalization:** you do not need to normalize EXR frames manually.

## 3. Installation and first launch

1. Extract `exocat-1.0.0.zip` into any folder.
2. Run the launcher for your system:

   - macOS (Apple Silicon): `run-macos.command`;
   - Linux: `run-linux.sh`;
   - Windows: `run-windows.bat`.

3. On the first launch, the launcher shows the install location, estimated download size, required and free disk space, and asks `Install now? [Y/N]`. Press `y` (or `н` in the Russian layout) or `Enter` to continue, `n` to cancel. The launcher installs everything it needs into `runtime/` inside the program folder and creates `_work/`. Later launches check the runtime and start without downloading.
4. Without a terminal, pass a command to the launcher (see section 11). With no terminal and no command, the program prints a hint and exits.

Launcher flags must come **before** ExoCat arguments:

| Flag | Action |
|---|---|
| `--setup` | Prepare or repair the runtime and `_work/`, then exit. The free-space check applies. |
| `--yes` | Install or repair the runtime without asking and start ExoCat. Works without a terminal. |
| `--check` | Check `uv`, both environments and `_work/` without changes. Exits non-zero on failure. |
| `--offline` | Work without network; fail clearly if components are missing. No prompt is shown. |
| `--help`, `-h` | Show launcher usage. |

**If macOS blocks the launcher:** right-click `run-macos.command` and choose **Open**, or allow it in **System Settings → Privacy & Security → Open Anyway**. If the file is not executable, run `bash run-macos.command` from Terminal, or `chmod +x run-macos.command` first.

**Updating:** extract the new archive over the old program folder. Datasets, settings and models in `_work/` are preserved; the launcher updates the changed runtime components.

## 4. Quick start: one dataset

1. Create a dataset folder inside `_work/`, for example `_work/shot01/`.
2. Put EXR pairs into it: at least `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr` with matching frame numbers. Optionally add `<prefix>_test_<frame>.exr`.
3. Start the launcher with no arguments — the terminal UI (TUI) opens.
4. In the main menu choose `Inspect` (`↑`/`↓`, then `Enter`). The `INSPECT` screen summarizes datasets: pairs, test frames, resolution, EXR type and channels. Return to the menu with `Esc`.
5. Choose `Train` and press `Enter` — the `SETUP` screen opens. For the first run, defaults are usually enough. To change a setting, press `Tab` to move to the form, select a field with `←`/`→`, and change the value (`Space`, `+`, `-`, digits). Numeric values are applied as you type.
6. Press `Enter` to start training. On the first training run, ExoCat moves EXR files from the dataset root into `_work/<dataset>/input/`.
7. Wait for the `DONE` screen. It shows the status and the path to the `.pt` model; all results are in `_work/<dataset>/output/`.

## 5. Data: files, channels and folders

### 5.1 Files and pairing

File patterns: `<prefix>_in_<frame>.exr`, `<prefix>_gt_<frame>.exr`, `<prefix>_test_<frame>.exr`. `_in_` and `_gt_` are paired by frame number; prefixes may differ.

- Unpaired frames and EXR files without a marker are skipped with a warning.
- If one side has several files with the same frame number, byte-identical duplicates are skipped and different files cause an error.
- Test frames may have a different resolution but must contain every input channel; extra test channels are ignored.
- Without test frames, training continues with a warning and test previews are disabled.

### 5.2 Channels and classes

The model uses **all** channels from `_in_` files as inputs and **all** channels from `_gt_` files as outputs. Channel names and order must match across all training files on each side; an error names the conflicting files.

By default `R`, `G`, `B` are `colour`, `A` is `matte`, and all other channels are `data`. The class affects the loss domain, soft-Dice for matte channels, perceptual loss and exposure augmentation. Override a class in `settings.json` (`channel_classes`) or with the CLI flag `--channel-class NAME=CLASS` (`colour`, `matte` or `data`).

### 5.3 Checks and normalization

Before training ExoCat validates the dataset: missing pairs, channel mismatches, different training resolutions, frames smaller than `crop size`, missing input channels in test frames and corrupt files. An error names the problematic file. Datasets without EXR files are skipped with a warning.

Normalization is automatic. For each channel, the 99.5th percentile of absolute values (`p99.5`) is computed over training frames: if `p99.5 <= 4`, the scale is `1`; a constant channel also gets `1` with a warning; otherwise the scale is rounded to a convenient number of the form `{1, 2, 5} × 10^k`. Scales are stored in the run record and baked into `.pt`: the model multiplies input values by `norm_in` and divides output values by `norm_out`. Test frames are excluded from statistics.

### 5.4 Dataset folders

```
_work/<dataset>/
  settings.json       saved dataset settings
  input/              source EXR files moved here on first training
  output/             models, reports, logs, metrics, previews, predict
  _cache/             created when the frame cache is enabled
```

Files in `output/`:

- `<dataset>_<ts>.json` — run record;
- `checkpoint_epoch_<5d>_<ts>.safetensors` and `.json` — resumable checkpoint;
- `model_epoch_<5d>_<ts>.pt` — exported models;
- `metrics_<ts>.csv` and `train_<ts>.log` — metrics and training log;
- `contact_sheets_<ts>/` and `previews_<ts>/` — contact sheets and previews;
- `predict_<ts>/` — prediction results.

Timestamps `<ts>` use `YYYYMMDD_HHMMSS`. The run record, log and CSV use the run start time (with `_2`, `_3` appended on collision), checkpoints and models use their own save time, preview folders use the time of the first preview, and `predict` uses the call time. `resume` keeps the same run record, log and CSV while new checkpoints and models use new timestamps. Only the latest checkpoint is kept for resuming; all exported `.pt` files, contact sheets and previews remain in `output/`.

## 6. TUI

The TUI is keyboard-only. Every screen lists its available keys in the footer. Typically `↑`/`↓` select a row, `Enter` confirms, `Esc` goes back, and `q` quits the program on non-training screens.

### 6.1 Main menu

Items: `Inspect`, `Train`, `Resume`, `Predict`, `Verify`, `Select GPU`, `Previews`, `Quit`. Select with `↑`/`↓` and open with `Enter`.

```text
  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\_/\
  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )
  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <
  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\
  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|_|_|_)
  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝

  EXR pairs -> TorchScript .pt                v1.0.0

  ▸ Inspect      check datasets and channels
    Train        set up and start training
    Resume       continue training runs
    Predict      run the final model on test frames
    Verify       check the exported model
    Select GPU   enable/disable CUDA GPUs
    Previews     browse previews and contact sheets
    Quit         close ExoCat

  ↑↓ select · enter open · q quit

  idle · mps · torch 2.16 · 3 datasets in _work
```

### 6.2 SETUP screen (`Train`)

Shows datasets and their settings. Empty datasets are skipped when training starts. Settings are saved to `settings.json` immediately on change.

| Key | Action |
|---|---|
| `↑`/`↓` | Select a dataset (also while the form is focused). |
| `Tab` | Switch focus between the dataset list and the settings form. |
| `←`/`→` | Select a form field. |
| `Space`, `+`, `-` | Toggle or change the selected value. |
| digits, `.` | Enter a number; `.` is accepted for `symlog b`. |
| `Ctrl+D` | Copy the selected dataset settings to all other datasets. |
| `Ctrl+R` | Reset the selected dataset settings to defaults. |
| `Enter` | Start training for non-empty datasets. |
| `Esc` | Return to the main menu. |

The `perceptual loss` field is unavailable when VGG16 weights are missing; the `gpu` field is selectable only on machines with two or more CUDA GPUs. Settings are locked while a run is active.

```text
╭─ exocat ─ SETUP · 3 datasets in _work ───────────────────────────────────────────────────╮
│ DATASETS                                                                        1–3 of 3 │
│    NAME           STATUS     PAIRS  TEST SIZE        EPOCHS    CKPT MODEL                │
│    shot01         ready         48     2 4096x2160   500         50 auto                 │
│ ▸* shot02         new exr       48     1 4096x2160   500         50 auto                 │
│    shot03         empty          -     - -           defaults     - -                    │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ SETTINGS · shot02                                                                        │
│   epochs            500        model size        auto       perceptual loss   off        │
│   checkpoint every  50         batch size        auto       EMA               off        │
│   crop size         256        loss domain       symlog     resolution stages on         │
│   seed              1337       symlog b          0.18       cache             off        │
│   augmentations     on         device            auto       gpu               auto       │
│     horizontal flip · rotation 90° · exposure ±1 stop                                    │
│                                                                                          │
╰─ ↑↓ dataset · tab settings · ctrl+d copy · ctrl+r reset · enter run · esc · q quit ──────╯
```

### 6.3 RESUME screen

Continues one or several selected runs. Only `epochs`, `checkpoint every` and `gpu` are editable; all other settings come from the run record. `↑`/`↓` switch fields, `←`/`→` change the value (for GPU `Space`, `+`, `-` also work), digits enter numbers, `Enter` starts resuming and `Esc` goes back. With several datasets, unchanged fields keep each run's values; an edited field applies to all selected datasets.

### 6.4 SELECT GPU screen

Lists CUDA GPUs with name, memory and enabled state. `↑`/`↓` select a row, `Space` toggles a GPU (the last enabled GPU stays enabled), `Enter`/`Esc` save the list to `_work/.exocat.json` and return. Without CUDA GPUs it shows `no CUDA GPUs detected — selection unavailable`.

### 6.5 Other screens

Example `INSPECT` screen:

```text
╭─ exocat ─ INSPECT · _work ───────────────────────────────────────────────────────────────╮
│ DATASETS                                                                        1–3 of 3 │
│ DATASET        STATUS     PAIRS  TEST SIZE        DTYPE  IN              OUT             │
│ shot01         ready         48     2 4096x2160   half   R G B           R G B A         │
│ shot02         new exr       48     1 4096x2160   half   R G B depth.Z   R G B A         │
│ shot03         empty          -     - -           -      -               -               │
│                                                                                          │
│ ! shot02: norm in depth.Z 0.01                                                           │
│ ! shot03: empty, skipped                                                                 │
╰─ ↑↓ scroll · esc back · q quit · exr half · ACEScg ──────────────────────────────────────╯
```

- **INSPECT** — compact summary per dataset: pairs, test frames, resolution, EXR type and channels. `↑`/`↓` scroll, `Esc` returns to the menu. Full value ranges, normalization and warnings are shown by the `inspect` command (section 11). Note that `inspect` does not check `crop size`.
- **TRAINING** — GPU or device progress blocks on the left, active and queued datasets on the right. There is no log pane. `↑`/`↓` scroll GPU blocks; `Ctrl+C` safely stops training: active runs save a checkpoint and model, queued datasets become `not started (stopped)`, and `DONE` opens while the program stays open. `q` is ignored during training.
- **DONE** — results per dataset. `↑`/`↓` select a row; below the table the model path and a resume hint are shown. `Ctrl+R` opens `RESUME` when the selected dataset has a checkpoint. `Esc` returns to the main menu, `q` quits the program.
- **PREVIEWS** — choose a dataset in a single-selection list, then browse contact sheets and test previews. `↑`/`↓` select a file, `Enter` opens it in the system viewer, `Esc` goes back.
- **PREDICT / VERIFY** — select one or more available datasets (`Space` toggles, `Ctrl+A` toggles all), `Enter` starts the operation. Selected datasets run sequentially in one shared log; `↑`/`↓` scroll the log, `Esc` closes it.
- **Error** — shows the message and a hint; `Esc` returns to the previous screen.

## 7. Settings

Settings are stored per dataset in `_work/<dataset>/settings.json`. When `SETUP` opens, settings load from `settings.json`; if it is missing, from the newest run record; otherwise defaults are used. Changes in `SETUP` are saved immediately. Training and `resume` also write the settings used for the run to `settings.json`.

> The CLI `train` command does not read `settings.json`; it uses the newest run record or defaults as its base. See [known_issues.md](../documentation/known_issues.md) for details and a workaround.

### 7.1 Basic settings

| Setting | Default | What it does and when to change it |
|---|---|---|
| `epochs` | `500` | Number of full passes over the dataset. Defaults are usually fine for a first run. |
| `checkpoint every` | `50` | How often (in epochs) to save a checkpoint, model, contact sheet and previews. |
| `crop size` | `256` | Side of the square training crop. Reduce it if frames are smaller than 256 pixels; in the TUI it steps through `32, 64, 128, 256, 512, 1024`. |
| `batch size` | `auto` | Number of crops per step (`auto` or `1..32`). `auto` picks the largest batch that fits memory, capped by the number of pairs. |
| `model size` | `auto` | U-Net size: `S`, `M`, `L` or `auto`. `S` is the smallest and fastest, `L` the largest. With `auto`, ExoCat tries `L`, then `M`, then `S`; with `batch size auto`, `L` needs a batch of at least 8 and `M` at least 4, so with few pairs `L` or `M` may be unavailable. |
| `device` | `auto` | Compute device: `auto`, `cpu`, `mps` or `cuda`. `auto` picks an available accelerator, otherwise CPU. |
| `gpu` | `auto` | CUDA GPU index or `auto`; ignored on CPU and MPS. |

If memory runs out during training, the batch is halved (minimum 1), a warning is shown, and the current epoch restarts. If batch size 1 still does not fit, training fails.

### 7.2 Advanced settings

Usually no changes are needed for a first run.

| Setting | Default | What it does and when to change it |
|---|---|---|
| `loss domain` | `symlog` | Loss calculation for color and data channels: `symlog` compresses bright values, `linear` works in the linear domain. `matte` channels always use the linear domain. |
| `symlog b` | `0.18` | Transition point of `symlog(x) = sign(x) * log1p(\|x\| / b)`. Smaller `b` compresses highlights more; the default suits most images. |
| `resolution stages` | on | Starts at lower resolution and finishes at full: 30% of steps at 1/4, 30% at 1/2 and 40% at full resolution. |
| `augmentations` | on | Random flips, 90° rotations and exposure changes on color channels during training. |
| `seed` | `1337` | Seed for repeatable crop and augmentation choices. On CPU the same seed should give repeatable results. |
| `cache` | off | Stores decoded frames in `_cache/` as float32 to speed up repeated reads. Uses disk space; `predict` does not use the cache. |
| `EMA` | off | Exponential moving average of weights with coefficient `0.999`: averages weights over training steps and reduces training oscillations. Starts after the first 10% of steps; before that regular weights are exported, after that the smoothed weights (also used for previews). |
| `perceptual loss` | off | Extra VGG16 feature loss (weight `0.1`, color channels only): helps preserve textures and fine detail. Requires `vgg/vgg16-397923af.pth` or `--perceptual-weights`; requires additional computation at each step. VGG weights are not embedded in `.pt`. Without the file the TUI switch is unavailable, and the CLI prints a warning and trains without perceptual loss. |

Additional settings are available through the CLI or `settings.json`:

| Parameter | Default | Purpose |
|---|---|---|
| `metrics_interval` | `10` | How often (in epochs) to evaluate metrics and write a CSV row; the first and last epochs are always evaluated. |
| `perceptual_weights` | empty | Path to the VGG16 weights file; empty means `vgg/vgg16-397923af.pth` in the working folder. |
| `quality_threshold` | not set | PSNR threshold in dB; warns when quality is below it, without stopping training. |
| `residual` | on | Residual learning: the model predicts a correction to the normalized input, which is added to it, instead of the full output. Usually helps when the result is close to the input; works when input and output channel sets match. |
| `channel_classes` | `{}` | Per-channel class overrides: `colour`, `matte` or `data`. |

### 7.3 Changing settings on resume

On `RESUME`, only `epochs` (strictly greater than the checkpoint epoch), `checkpoint every` and `gpu` can change. Other settings are locked by the run record. To change the model, crop, loss or other training settings, start a new run with `Train`.

## 8. How training works

### 8.1 Progress

After `Enter` on `SETUP`, ExoCat validates non-empty datasets and starts training. The `TRAINING` screen shows GPU or device blocks on the left and active and queued datasets on the right. During training:

- loss and speed update continuously;
- PSNR, baseline and delta update periodically;
- the screen shows epoch, step, ETA, memory, resolution stage, batch and crop.

With two or more available CUDA GPUs, one model runs on each enabled GPU and remaining datasets wait in a queue. If a dataset requests a disabled or missing GPU, it fails. With one GPU, CPU or MPS, datasets run one after another.

Example `TRAINING` screen with two GPUs and three queued datasets:

```text
╭─ exocat ─ TRAINING · cuda · 2 GPUs ──────────────────────────────────────────────────────╮
│ GPU 0 · NVIDIA RTX 4090                             shot02 │ ACTIVE             2 active │
│ epoch  ███████████████░░░░░░░░░░       31000/50000  62%    │ ● shot02       GPU 0    62% │
│ step   14880/24000   ETA 08:12         mem 6.1/16 GB       │ ● shot03       GPU 1    24% │
│ loss   0.0183   ▁▁▂▂▃▃▄▄▅▅▆▆▇▇██       0.0312 -> 0.0183    │ QUEUE                     3 │
│ psnr   34.1 dB    baseline 22.7 dB     delta +11.4         │ ○ shot04                    │
│ speed  3.2 it/s   stg 2/3 · 1/2 res    batch 8, crop 256   │ ○ shot05                    │
│ ────────────────────────────────────────────────────────── │ ○ shot06                    │
│ GPU 1 · NVIDIA H200                                 shot03 │                             │
│ epoch  ██████░░░░░░░░░░░░░░░░░░░       4800/20000  24%     │                             │
│ step   5760/24000    ETA 01:45:20      mem 5.8/16 GB       │                             │
│ loss   0.0241   ▁▂▂▃▃▄▄▅▅▆▆▇▇███       0.0400 -> 0.0241    │                             │
│ psnr   31.8 dB    baseline 22.4 dB     delta +9.4          │                             │
│ speed  12.9 it/s  stg 3/3 · full res   batch 8, crop 1024  │                             │
│                                                            │                             │
│                                                            │                             │
│                                                            │ ✓ 1 done · ○ 3 queued       │
╰─ ↑↓ scroll · ctrl+c stop ───────────────────────────────────────────────────── 00:12:40 ─╯
```

### 8.2 Results and metrics

Training saves:

- **contact sheets** `input | gt | output` on training crops — in `contact_sheets_<ts>/`;
- **test previews** `input | output`: a PNG image and an EXR with model output in scene-linear space — in `previews_<ts>/`;
- a metrics CSV and a text log.

After training finishes, the `DONE` screen shows status and results per dataset:

```text
╭─ exocat ─ DONE · 2 done · 0 failed · 1 skipped ──────────────────────────────────────────╮
│   DATASET        PSNR        BASELINE  DELTA   EPOCHS   TIME      NOTE                   │
│ ✓ shot01         33.5 dB     22.3      +11.2   500 ep   00:40:11                         │
│ ✓ shot02         32.9 dB     21.9      +11.0   500 ep   00:39:12                         │
│ ! shot03         -           -         -       -        -         skipped: no EXR files  │
│                                                                                 1–3 of 3 │
│                                                                                          │
│ selected: shot01                                                                         │
│ _work/shot01/output/model_epoch_00500_20261226_180120.pt                                 │
│ more epochs:  ctrl+r resume shot01                                                       │
╰─ ctrl+r resume selected · ↑↓ select · esc back · q quit ─────────────────────────────────╯
```

PSNR measures how close the output is to the target: higher is better. `baseline_psnr` is the PSNR of simply copying each input channel to the same-named output channel (0 for missing channels) in normalized linear space; `delta = psnr - baseline_psnr`. A positive delta means the model beats the baseline. These values are most useful when comparing runs on the same dataset.

PNG previews use an OCIO ACES view when OpenColorIO is supported and a suitable display/view exists in `$OCIO` or `ocio://default`; otherwise a fixed symlog + sRGB view is used. The chosen view is stored in the run record.

### 8.3 Checkpoints, stopping and resuming

A checkpoint, `.pt` model, contact sheet and previews are saved every `checkpoint every` epochs and at the end. `Ctrl+C` in the CLI or TUI stops at the next step/epoch boundary, saves a checkpoint for the last completed epoch and marks the run `stopped`. In the TUI, `DONE` opens and the program stays open.

Only the latest checkpoint pair (`.safetensors` + `.json`) is kept for resuming; older pairs are removed after a new checkpoint is exported successfully. All previously exported `.pt` files, contact sheets and previews remain in `output/`.

## 9. Resuming training and adding frames

To resume, choose `Resume` in the main menu (or press `Ctrl+R` on `DONE` when the dataset has a checkpoint), or run `resume <dataset>` from the CLI. `RESUME` loads the newest run record and checkpoint, restores model, EMA, optimizer, scaler and step, and appends to the same run record, log and CSV. Only the epoch count, checkpoint interval and GPU can change; the new epoch count must exceed the checkpoint epoch.

To add frames, stop training and put new files into `_work/<dataset>/input/` or the dataset root. On `resume`, root files are moved into `input/`. New frames participate from the next epoch; completed epochs are not recalculated.

Requirements for new frames:

- channel set and order must match the original run; changing channels makes `resume` fail and requires a new run;
- all current training frames must share one resolution; it may differ from the original run if all training frames in the dataset share the new resolution and are at least `crop size`;
- test frames may have a different resolution but must contain all input channels;
- normalization from the original run is retained;
- with `cache` enabled, the cache rebuilds automatically when source files change; `--rebuild-cache` forces a rebuild.

## 10. Predict, Verify and Previews

### 10.1 View previews

In the main menu choose `Previews`, then a dataset. The list of contact sheets and test previews from the newest run opens. `↑`/`↓` select a file, `Enter` opens it in the system viewer, `Esc` goes back.

### 10.2 Predict

`Predict` runs the final model on all test frames or, if there are no test frames, on all `_in_` frames. Results are written to `output/predict_<ts>/` as 32-bit float EXR files with output channel names, named `<prefix>_out_<frame>.exr`. Repeated runs create `_2`, `_3` folders without overwriting earlier results.

In the TUI choose `Predict`, select one or more datasets (`Space`, `Ctrl+A`) and press `Enter`; progress appears in the shared log. From the CLI use `predict <dataset>`.

If the device recorded in the run record (CUDA or MPS) is unavailable, `predict` silently falls back to CPU; see [known_issues.md](../documentation/known_issues.md).

### 10.3 Verify

`Verify` performs a full check of the final `.pt` model:

- comparison against the original eager model on real crops and one full frame (`max|delta| <= 1e-4`);
- CPU and GPU/MPS operation, including half precision when a device is available;
- different frame sizes, including `1x1`, `2x3`, `3x5`, 2K and 4K;
- channel count and order checks.

`verify` needs the checkpoint next to the model (JSON and safetensors with the same epoch and save timestamp). Older `.pt` files whose checkpoint has been removed cannot be verified, but can still be used by `predict` and Nuke. When no GPU/MPS exists, those checks are marked skipped and do not fail verification.

In the TUI choose `Verify`, select datasets and press `Enter`; from the CLI use `verify <dataset>`.

## 11. Command line

The command line is intended for automation and render farms. In everyday work, the TUI is more convenient. Commands operate on datasets under `_work/` of the current folder (when started through a launcher, that is the program folder).

Pass the command to the launcher after its flags, for example `./run-linux.sh train --only shot01` (use the launcher for your OS).

| Command | What it does |
|---|---|
| `doctor` | Checks the environment, versions, OpenImageIO/OCIO, the export pin and the dataset count. |
| `inspect` | Shows channels, ranges, normalization and warnings without moving files. Does not check `crop size`. |
| `train` | Trains all non-empty datasets in alphabetical order. |
| `train --only <dataset>` | Trains one dataset. |
| `resume <dataset>` | Continues the newest run of one dataset. |
| `resume --all` | Continues all datasets with a saved run and checkpoint. |
| `predict <dataset>` | Runs the final model on test frames (or input frames) and writes EXR files. |
| `verify <dataset>` | Runs full verification of the final model. |

Common options: `--json` (machine-readable events), `--no-tui`, `--no-color`, `--ascii`. When launched through a launcher they must come **after** the command. The launcher has no `--version` flag; direct entry-point invocation is described in [known_issues.md](../documentation/known_issues.md).

Example:

```sh
./run-linux.sh inspect
./run-linux.sh train --only shot01 --epochs 100 --model-size M
./run-linux.sh train --only shot01 --loss-domain linear --no-augmentations
./run-linux.sh train --only shot01 --perceptual-loss
./run-linux.sh resume shot01 --epochs 800
./run-linux.sh predict shot01
./run-linux.sh verify shot01
```

`resume` accepts only `--epochs`, `--checkpoint-interval`, `--gpu auto|N`, `--rebuild-cache`, `--all` and the common output options. `resume --all` uses each run's checkpoint interval and GPU and sets epochs above the checkpoint epoch.

Exit codes: `0` success, `1` error, `130` stopped by `Ctrl+C`, `2` invalid arguments.

> The CLI `train` command does not read `settings.json`; pass the required settings explicitly or use `Train` in the TUI. See [known_issues.md](../documentation/known_issues.md).

## 12. Export and Nuke

ExoCat exports a standard TorchScript `.pt` model. It accepts a frame of any size with the trained number of input channels, returns the trained output channels in order, and performs input/output normalization and residual addition (when used during training) inside the model. Values are not clamped.

The `.pt` is compatible with the `CatFileCreator` node in Nuke 17.0+. Converting `.pt` to `.cat`, channel mapping and inference are done in Nuke, outside ExoCat. ExoCat does not run inside Nuke and does not create `.cat`; there is no manifest or channel sidecar — the deliverable is only `.pt`.

Before saving a checkpoint, ExoCat exports the model and verifies that it loads and matches the training model on one deterministic crop. If the check fails, `.pt` is not replaced and training reports an error.

## 13. Troubleshooting

| Message or symptom | What to do |
|---|---|
| `offline mode: uv is not installed in runtime/uv` | Run the launcher once without `--offline`. |
| `check failed: main environment does not match uv.lock` | Run the launcher with `--setup` to sync the installation. |
| `no EXR files` / dataset skipped | Put EXR pairs with `_in_` and `_gt_` markers into `_work/<dataset>/` or its `input/`. |
| `input/... already exists...` | Rename or remove the duplicate in the dataset root or `input/`. |
| `channel set differs` / `resolution differs` | Make all training files on each side use the same channels in the same order and the same resolution. |
| `... smaller than crop size ...` | Reduce `crop size` or use larger training frames. Remember that `inspect` does not check this. |
| `no test frames: previews disabled` | Add `_test_` files if you need test previews; training can continue without them. |
| `perceptual loss disabled: weights not found ...` | Put `vgg16-397923af.pth` into `vgg/` or pass `--perceptual-weights PATH`. |
| `out of memory even with batch size 1` | Reduce `crop size` or choose a smaller model size. |
| `GPU N is disabled or unavailable in the global GPU selection` | Enable that GPU in `Select GPU` or choose `auto`/another GPU. |
| Export error | Run the launcher with `--setup` and check `doctor`. |

## 14. Limitations and known issues

- **Memory:** previews, `predict` and `verify` process full frames without tiling; large frames can need a lot of memory. Use `verify` to test the model on large frames before production use.
- **Resume:** only epochs, checkpoint interval and GPU can change; channel set and order must stay the same, while training resolution may change under the conditions in section 9.
- **Reproducibility:** with the same `seed`, CPU training is intended to be repeatable; CUDA and MPS may differ slightly between runs.
- **Compatibility:** macOS (Apple Silicon), Linux and Windows; exported models are compatible with `CatFileCreator` in Nuke 17.0+.
- **Known issues in this release** are described in [known_issues.md](../documentation/known_issues.md): CLI `train` versus `settings.json`, PyTorch version checking on export, `inspect` not checking `crop size`, `predict` falling back to CPU, and launcher `--version` behavior.
- **Full technical reference:** [interfaces.md](../documentation/interfaces.md).

## 15. Glossary

| Term | Meaning |
|---|---|
| EXR | High-dynamic-range image format; ExoCat reads half/float and writes float32. |
| ACEScg | Linear color space assumed for source frames. |
| Input frame (`_in_`) | Frame fed to the model. |
| GT (`_gt_`) | Target frame the model learns to match. |
| Test frame (`_test_`) | Optional input frame for previews and `predict`; not used in training. |
| Dataset | A folder inside `_work/` with frames and results. |
| Channel | Individual color/scalar component of an EXR (for example `R`, `G`, `B`, `A`). |
| Channel class | `colour`, `matte` or `data`; affects losses and augmentation. |
| Epoch | One pass over all dataset pairs. |
| Step | One processing of a batch of crops. |
| Crop | Square `crop size` fragment the model trains on. |
| Batch | Set of crops processed in one step. |
| Checkpoint | Pair of `.safetensors` + `.json` files with weights, optimizer and metadata for resuming. |
| `.pt` | Exported TorchScript model, the main training result. |
| `.cat` | Nuke `CatFileCreator` model format; created outside ExoCat. |
| `norm` | Per-channel normalization multiplier baked into the model. |
| PSNR | Closeness metric in dB; higher is better. |
| Baseline | Prediction made by copying same-named input channels; `delta = PSNR - baseline`. |
| EMA | Exponential moving average of weights; used for export after the first 10% of steps. |
| Perceptual loss | Extra VGG16 feature loss on color channels. |
| TUI | Text interface in the terminal. |
| Launcher | Startup script `run-macos.command`, `run-linux.sh` or `run-windows.bat`. |
