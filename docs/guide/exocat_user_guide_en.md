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

ExoCat is a standalone console application for training a U-Net neural network on pairs of EXR frames and exporting the finished model in TorchScript format (`.pt`), compatible with the `CatFileCreator` node in Nuke 17.0+.

---

## 1. Installation and first launch

### 1.1. Extracting

Extract `exocat-1.0.0.zip` into any folder. The archive root contains the launchers for macOS, Linux and Windows, `README.md`, `LICENSE`, `NOTICE`, and the user guides under `docs/guide/`.

### 1.2. Launch

Choose the launcher for your operating system:

- **macOS (Apple Silicon):** `run-macos.command`
- **Linux:** `run-linux.sh`
- **Windows:** `run-windows.bat`

Internet access is required on the first launch. If the runtime environment is missing or incomplete, the launcher shows the install location, estimated download size, required disk space and free disk space, then asks for confirmation: `Install now? [Y/N]`. Press `y`/`Y` or `н` (Russian layout) to install, `n`/`N` or `т` to cancel; `Enter` accepts `Y`. If there is not enough free disk space, the launcher reports the required space and exits without installing.

With confirmation, the launcher downloads `uv` into `runtime/uv`, installs Python 3.13 into `runtime/python`, syncs the main and export environments into `runtime/main` and `runtime/export`, clears the download cache, and creates `_work/`. Later launches verify the installed environments and start without downloading.

After installation, the launcher starts ExoCat. Without arguments in an interactive terminal, ExoCat opens the interactive terminal interface (**TUI**). Without a terminal, specify a CLI command; without a command, ExoCat prints a short hint and exits.

### 1.3. Launcher flags

Flags are placed before ExoCat arguments:

| Flag | Action |
|---|---|
| `--setup` | Prepare or repair the environments and `_work/` without asking for confirmation, then exit. The free-space check still applies. |
| `--yes` | Install or repair when needed without prompting, then launch ExoCat. Works in non-interactive sessions. |
| `--check` | Verify `uv`, both environments and `_work/` without changing files. Exits non-zero on failure. |
| `--offline` | Pass `--offline` to uv commands; missing components fail with an offline message and no download is attempted. No prompt is shown. |
| `--help`, `-h` | Show launcher usage. |

Examples:

```sh
./run-macos.command --setup
./run-macos.command --check
./run-linux.sh --offline predict shot01
```

### 1.4. Unblocking launch on macOS

macOS can block the first launch of `run-macos.command` with Gatekeeper or report that the file is not executable.

- If Gatekeeper blocks the file, right-click `run-macos.command` and choose **Open**, or allow it in **System Settings → Privacy & Security → Open Anyway**. To remove the quarantine attribute from the extracted folder, run:

  ```sh
  xattr -dr com.apple.quarantine /path/to/exocat-1.0.0
  ```

- If execute permission was lost (for example after copying through cloud storage), open Terminal in the `exocat-1.0.0` folder and run:

  ```sh
  chmod +x run-macos.command
  ./run-macos.command
  ```

  Or start it through the shell without changing permissions:

  ```sh
  bash run-macos.command
  ```

### 1.5. Updating

To update, extract the new archive over the current program folder, replacing existing files. Datasets, settings and models in `_work/` remain untouched. Python and libraries in `runtime/` are kept; on the next launch the launcher detects lock-file changes, asks for confirmation and syncs the environments.

---

## 2. Quick start

1. Create one or more dataset folders inside `_work/`, for example `_work/shot01/` and `_work/shot02/`.
2. Copy EXR files into each dataset folder:
   - `<prefix>_in_<frame>.exr` — input frames;
   - `<prefix>_gt_<frame>.exr` — ground-truth frames; the frame number must match an input frame;
   - `<prefix>_test_<frame>.exr` — optional test frames for previews; the frame number is independent of training frames.
3. Run the launcher for your operating system without arguments. The TUI opens.
4. In the main menu select `Inspect` and press `Enter` to check files, pairs and channels. `Esc` returns to the main menu.
5. Select `Train`, press `Enter`, adjust settings if needed and press `Enter` again to start training.
6. During training, datasets are dispatched to enabled CUDA GPUs or run sequentially on a single GPU, CPU or MPS host (see section 7.7).
7. When training finishes, the **DONE** screen shows the results and paths to the exported `.pt` files.

On the first training run, ExoCat moves EXR files from the root of `_work/<dataset>/` into `_work/<dataset>/input/`.

---

## 3. Data

### 3.1. File format

- Only **OpenEXR** with half (16-bit) or float (32-bit) channels is supported. Mixed half/float files across a dataset are allowed; mixed channel formats inside one file are rejected.
- Frames are treated as scene-linear **ACEScg**. ExoCat performs no colour conversion and no clamping: pixel values are read and written as-is, including negative values and values greater than 1.
- Generated EXR files (test previews and `predict` results) are written as 32-bit float. Contact sheets and PNG previews are 8-bit RGB.
- Test frames (`_test_`) may have a different resolution from training frames, but must contain every input channel (`_in_`); extra channels are ignored.

### 3.2. File names and pairing

File name template: `<any_prefix>_<in|gt|test>_<frame_number>.exr`. The prefix must be non-empty; markers and the `.exr` extension are case-insensitive. Training pairs are matched by frame number between `_in_` and `_gt_`.

- Unpaired `_in_` or `_gt_` frames are skipped with a warning.
- If one side has several files for the same frame, byte-identical duplicates are skipped with a warning; conflicting files for the same frame cause an error.
- EXR files without `_in_`, `_gt_` or `_test_` markers are ignored with a warning.
- Non-EXR files are not moved or read.

### 3.3. Channels and their classes

- The model input channels are all channels of the `_in_` files; output channels are all channels of the `_gt_` files. Nothing is dropped.
- Channel names and their order must match across all training files of the same side (`_in_` or `_gt_`), otherwise the dataset fails and names the conflicting files.
- Default channel classes: `R`, `G`, `B` are `colour`; `A` is `matte`; all other names are `data`.
- Override classes in `channel_classes` in `settings.json` or with the repeatable CLI flag `--channel-class NAME=CLASS`.

### 3.4. Dataset checks before launch

| Situation | Program behaviour |
|---|---|
| No EXR files in the dataset root or `input/` | Dataset is skipped with a warning. |
| Name collision when moving files into `input/` | Error; nothing is moved or overwritten. |
| Different channel sets or order within a side | Error naming the files. |
| Different resolution within training frames | Error naming the files. |
| Training frame smaller than `crop_size` | Error naming the frame and crop size. |
| Corrupt or unreadable EXR file | Error naming the file. |
| Missing input channel in a test frame | Error naming the file and channel. |
| No test frames (`_test_`) | Warning; test previews are disabled. |
| Constant channel | Normalisation scale is set to `1` and a warning is printed. |

### 3.5. Automatic normalisation

For each channel, ExoCat computes a scale from the 99.5th percentile of absolute values (`p99.5`) over all paired training frames, separately for `_in_` and `_gt_`. Test frames do not enter the statistics.

- If `p99.5 <= 4.0`, `norm = 1`.
- If the channel is constant, `norm = 1` and a warning is printed.
- Otherwise `norm` is `1 / p99.5` rounded to the nearest `{1, 2, 5} × 10^k`.

Very large channels are subsampled deterministically to at most 1,000,000 values per channel. The coefficients are stored in the run record and built into the exported `.pt` model: the model scales its input and converts its output back to the original range.

### 3.6. Dataset folder structure

Before training, keep source EXR files in `_work/<dataset>/`.

After training starts, ExoCat creates:

```
_work/<dataset>/
  settings.json                           # persisted dataset settings
  input/                                  # source EXR files are moved here
  output/                                 # training, preview and predict results
    <dataset>_<ts>.json                   # run record
    checkpoint_epoch_<5d>_<ts>.safetensors
    checkpoint_epoch_<5d>_<ts>.json
    model_epoch_<5d>_<ts>.pt
    metrics_<ts>.csv
    train_<ts>.log
    contact_sheets_<ts>/epoch_<5d>.png
    previews_<ts>/<stem>.png
    previews_<ts>/<stem>.exr
    predict_<ts>/<prefix>_out_<frame>.exr
  _cache/                                 # created when cache is enabled
```

`<ts>` is `YYYYMMDD_HHMMSS`:

- run record, log and metrics CSV use the run start time (`_2`, `_3`, … on collision);
- each checkpoint and its exported `.pt` use the save time;
- `previews_<ts>/` and `contact_sheets_<ts>/` use the time of the first preview in the session;
- `predict_<ts>/` uses the predict call time (repeated calls create `_2`, `_3`, … without overwriting earlier results);
- `resume` keeps the original run record, log and metrics CSV; new checkpoints, `.pt` files and preview folders use new timestamps.

The only checkpoint pair kept for a run is the latest one; older `.pt` files, contact sheets and previews remain in `output/`.

---

## 4. Settings

Settings are stored per dataset in `_work/<dataset>/settings.json`. The TUI loads them in this order when **SETUP** opens: `settings.json`, then the newest run record, then defaults. Every edit on SETUP is saved immediately. Training and resume also write the settings used for the run. `--rebuild-cache` forces a cache rebuild.

CLI flags on `train` override the corresponding settings for the datasets trained by that command and are saved as their current settings. RESUME allows changing only `epochs`, `checkpoint_interval` and `gpu`.

| Setting | CLI flag | Default | Description |
|---|---|---|---|
| `epochs` | `--epochs N` | `500` | Total number of training epochs. |
| `checkpoint_interval` | `--checkpoint-interval N` | `50` | Epoch interval for saving a checkpoint, `.pt`, contact sheets and previews. |
| `metrics_interval` | `--metrics-interval N` | `10` | Epoch interval for validation metrics and CSV rows; metrics are also evaluated on the first and last epoch. |
| `model_size` | `--model-size auto\|S\|M\|L` | `auto` | U-Net size. In `auto` mode it is chosen from available memory and the number of pairs. |
| `batch_size` | `--batch-size auto\|1..32` | `auto` | Mini-batch size. In `auto` mode the largest fitting batch is chosen (no larger than the number of pairs). |
| `crop_size` | `--crop-size N` | `256` | Square training crop size. In SETUP it switches through `32, 64, 128, 256, 512, 1024`. |
| `loss_domain` | `--loss-domain symlog\|linear` | `symlog` | Domain for loss and metrics on `colour` and `data` channels. |
| `symlog_b` | `--symlog-b B` | `0.18` | Transition point of the `symlog` compression. |
| `perceptual_loss` | `--perceptual-loss` / `--no-perceptual-loss` | `false` | Use VGG16 perceptual loss. Requires weights in `vgg/vgg16-397923af.pth` or an explicit path. |
| `perceptual_weights` | `--perceptual-weights PATH` | empty | Path to VGG16 weights; empty uses `vgg/vgg16-397923af.pth` in the working folder. |
| `ema` | `--ema` / `--no-ema` | `false` | Exponential moving average of weights. |
| `resolution_stages` | `--resolution-stages` / `--no-resolution-stages` | `true` | Coarse-to-fine training: 30% of steps at 1/4, 30% at 1/2 and 40% at full resolution. |
| `cache` | `--cache` / `--no-cache` | `false` | Cache decoded EXR frames in `_cache/`. |
| `augmentations` | `--augmentations` / `--no-augmentations` | `true` | Random flips, 90° rotations and exposure shifts during training. |
| `seed` | `--seed N` | `1337` | Random seed for crop and augmentation plans. |
| `device` | `--device auto\|cpu\|mps\|cuda` | `auto` | Compute device: CUDA, MPS or CPU. |
| `gpu` | `--gpu auto\|N` | `auto` | CUDA GPU index or `auto`; ignored on `cpu` and `mps`. |
| `quality_threshold` | `--quality-threshold DB` | not set | Minimum target PSNR in dB; prints a warning if the metric is lower. Does not stop training. |
| `residual` | `--residual` / `--no-residual` | `true` | Residual learning when `_in_` and `_gt_` have the same channel set. |
| `channel_classes` | `--channel-class NAME=CLASS` | `{}` | Per-channel class override: `colour`, `matte` or `data`. |

The **SETUP** screen exposes 15 fields: `epochs`, `model_size`, `perceptual_loss`, `checkpoint_interval` (`checkpoint every`), `batch_size`, `ema`, `crop_size`, `loss_domain`, `resolution_stages`, `seed`, `symlog_b`, `cache`, `augmentations`, `device`, `gpu`. The remaining settings can be set through CLI flags or `settings.json` (loaded when SETUP opens).

### 4.1. How `symlog b` works

`symlog(x) = sign(x) * log1p(|x| / b)`.

- For small values (`|x| << b`) the scale is nearly linear (`x / b`).
- For large values (`|x| >> b`) logarithmic compression limits very bright pixels.
- `b` sets the transition point; the default `0.18` corresponds to 18% grey in linear space.
- `symlog` applies to loss and metrics on `colour` and `data` channels and is not built into the model. `matte` channels always use the linear domain.

### 4.2. Effective settings and resume

- The run record stores effective values, including the resolved `model_size`, `batch_size`, `device` and the physical CUDA GPU used.
- On resume only `epochs` (strictly greater than the checkpoint epoch), `checkpoint_interval` and `gpu` may change. Other settings are locked to preserve compatibility with the trained weights.
- To change model size, crop, loss or other training settings, start a new training run with `train`; it creates a new run record with a new timestamp.
- When resuming with added frames, the normalisation coefficients saved in the run record are kept, and the channel set and order must match the original run.

---

## 5. TUI

Run the launcher without arguments in an interactive terminal. The TUI is keyboard-only.

### 5.1. Keys and hotkeys

| Key | Action |
|---|---|
| `Ctrl+C` | During training: soft-stop all active models, save checkpoints and `.pt`, then show DONE without exiting. Outside training: ignored. In the CLI, the second `Ctrl+C` terminates immediately with code 130. |
| `Tab` | On SETUP: switch focus between the dataset list and the settings form. |
| `Ctrl+A` | On dataset pickers: select or deselect all available datasets (multi-select modes). |
| `Ctrl+D` | On SETUP: copy the selected dataset settings to all other datasets in the list. |
| `Ctrl+R` | On SETUP: reset the selected dataset to defaults. On DONE: open RESUME for the selected dataset. |
| `↑` / `↓` | Select a menu item, dataset, field or file; on TRAIN: scroll GPU blocks when they do not fit. |
| `←` / `→` | Select a field in SETUP/RESUME; change values or cycle options. |
| `Space`, `+`, `-` | Cycle/toggle a setting on SETUP; change `gpu` on RESUME; toggle a GPU on SELECT GPU; toggle a dataset in pickers. |
| `Enter` | Open an item, confirm, start training, open a preview file or submit resume. |
| `Esc` | Cancel, go back or save and close SELECT GPU. |
| `q` | Quit on non-training screens. Ignored during training. |

### 5.2. Main screen

The main screen shows the logo, program version, the menu (`Inspect`, `Train`, `Resume`, `Predict`, `Verify`, `Select GPU`, `Previews`, `Quit`) and a status line such as `idle · mps · torch 2.16 · 2 datasets in _work`. Select an item with `↑` / `↓` and open it with `Enter`. Each screen's footer lists the controls available there.

### 5.3. SETUP screen

Open `Train` in the main menu. The screen is titled `SETUP`.

- **Dataset list:** columns `NAME`, `STATUS`, `PAIRS`, `TEST`, `SIZE`, `EPOCHS`, `CKPT`, `MODEL`; `▸` marks the selected row, `*` marks settings that differ from defaults. Status values: `empty`, `new exr`, `ready`, `done`, `failed`.
- `↑` / `↓` always switch the selected dataset, even when the form is focused. `Tab` moves focus between the list and the settings form.
- In the form: `←` / `→` select a field; `Space` / `+` / `=` increase or enable; `-` / `_` decrease or disable; digits (and `.` for `symlog b`) edit numeric values; `Backspace` deletes a digit; `Enter` starts training; `Esc` returns to the main menu without starting.
- `Ctrl+D` copies the selected dataset settings to all other rows; `Ctrl+R` resets the selected row to defaults.
- `crop size` steps through `32, 64, 128, 256, 512, 1024`; direct numeric input is disabled for it.
- `perceptual loss` is greyed out and skipped by `←` / `→` when the weights file is missing. If it was enabled and the file is removed, it switches off automatically.
- `gpu` offers `auto` and all detected CUDA GPU indices. With one or no CUDA GPU it is fixed to `auto`, greyed out and skipped. On a host with two or more CUDA GPUs the field remains selectable even when `device` is `cpu` or `mps`, but its value is ignored on those devices.
- When `augmentations` is on, a hint below the form shows the augmentation types (`horizontal flip · rotation 90° · exposure ±1 stop`).
- Every edit is written immediately to `_work/<dataset>/settings.json`. Settings are locked while training is active.

### 5.4. Dataset picker

Opened by `Resume`, `Predict`, `Verify` and `Previews`. All datasets in `_work/` are shown; unavailable datasets display a reason (`no run record`, `no checkpoint`, `no final model`, `no previews`).

- `↑` / `↓` move; `Enter` continues.
- For `Resume`, `Predict` and `Verify`: `Space` toggles the highlighted available dataset, `Ctrl+A` selects or deselects all available datasets, `Enter` runs the operation.
- For `Previews`: single selection; `Enter` opens the previews screen for the highlighted available dataset.
- `Esc` goes back.

### 5.5. RESUME screen

Opened from `Resume` or by `Ctrl+R` on DONE. Only `epochs`, `checkpoint every` and `gpu` are editable; the other values are shown in the locked summary.

- `↑` / `↓` switch fields; `←` / `→` change epochs/interval by one or cycle GPU; `Space` / `+` / `-` also cycle GPU; digits and `Backspace` edit epochs and interval.
- Previous changed values are shown as `(was N)`.
- With several selected datasets, each field defaults to that run record's value. If values differ, the field shows `per dataset`; if they match, it shows `from run record`. Editing a field applies the common value to all selected datasets.
- `Enter` continues training; `Esc` cancels.

### 5.6. SELECT GPU screen

Opened by `Select GPU`. Lists CUDA GPU index, name, memory and state (`enabled` / `disabled`). On a host without CUDA GPUs the screen shows `no CUDA GPUs detected — selection unavailable`.

- `↑` / `↓` select; `Space` toggles (the last enabled GPU cannot be disabled); `Enter` or `Esc` saves the enabled list to `_work/.exocat.json` and returns.
- Saved indices are intersected with currently available GPUs when loaded; if the intersection is empty, all available GPUs are enabled.

### 5.7. INSPECT screen

Opened by `Inspect`. Shows a compact table of all datasets in `_work/`: status, pair count, test count, resolution, dtype and shortened channel lists. Warnings and normalisation notes appear below the table.

- `↑` / `↓` scroll the table when there are more than six datasets.
- `Esc` returns to the main menu.
- The `inspect` command prints the full channel lists, value ranges and normalisation coefficients.

### 5.8. TRAIN screen

The screen is titled `TRAIN` and has no log pane. It is split into two panels:

- **Left:** vertically stacked progress blocks for enabled GPUs, or one device block for CPU/MPS/single-GPU hosts. Each block shows GPU/device, assigned dataset or `idle`, epoch bar and percentage, step/ETA/memory, loss sparkline, PSNR/baseline/delta, speed, stage, batch and crop. When blocks do not fit vertically, the title shows the GPU range and `↑` / `↓` scrolls.
- **Right:** `ACTIVE` datasets, `QUEUE` datasets and counters for done, failed, skipped and queued datasets.

PSNR, baseline and delta are recalculated every `metrics_interval` epochs (and on the first and last epoch); between evaluations the last values are shown. Loss and speed update every step.

`Ctrl+C` soft-stops all active models and switches to DONE; the TUI stays open. `q` is ignored during training. Use `Ctrl+C` to stop and `q` on DONE to exit.

### 5.9. DONE screen

Shows aggregated results per dataset: status (`✓` done, `✗` failed, `!` skipped or stopped), PSNR, baseline, delta, epochs and elapsed time for completed datasets, plus notes such as `stopped` and `skipped: not started (stopped)`. Selecting a row with `↑` / `↓` shows the model path (relative to the current directory when possible) and a resume hint.

- `Ctrl+R` opens RESUME for the selected dataset when a checkpoint and model exist.
- `Esc` returns to the main menu; `q` quits.

### 5.10. PREVIEWS screen

Opened by `Previews` and a dataset selection. Lists files in the run's `previews_<ts>/` folder (`input | output` PNG and the model-output EXR) and `contact_sheets_<ts>/` folder (`input | gt | output` images by epoch). `↑` / `↓` select, `Enter` opens the file with the system viewer (`open`, `xdg-open` or `os.startfile`), `Esc` goes back, `q` quits.

### 5.11. Auxiliary screens and launch flags

- **ERROR:** error message and hint; `Esc` returns, `q` quits.
- **PREDICT / VERIFY log:** shared scrollable log for the selected datasets; `↑` / `↓` scroll, `Esc` closes, `q` quits.
- Interface flags: `--no-color` disables colours; `--ascii` uses ASCII glyphs and logo; `--no-tui` disables the TUI (without a command, prints a hint); `--json` prints events as one JSON object per line.

---

## 6. CLI commands

Run ExoCat through the launcher with arguments, for example `./run-linux.sh train --only shot01`. All commands operate on datasets inside `_work/` of the current working directory.

| Command | Purpose |
|---|---|
| `doctor` | Check the environment, devices, OpenImageIO/OCIO, export pin and dataset count. |
| `inspect` | Check all datasets without moving files; print full channels, ranges, normalisation coefficients and warnings. |
| `train` | Train all non-empty datasets in `_work/` in alphabetical order. |
| `train --only <dataset>` | Train one dataset. |
| `resume <dataset>` | Continue the newest run of the dataset from its latest checkpoint. |
| `resume --all` | Continue every dataset with a run record and checkpoint; unavailable datasets are skipped. |
| `predict <dataset>` | Run the final `.pt` on test frames (or input frames if no test frames exist) and write EXR results. |
| `verify <dataset>` | Run all verification gates on the final `.pt`. |

Global flags accepted before or after a subcommand: `--no-tui`, `--json`, `--no-color`, `--ascii`. `--version` is accepted before the subcommand and prints `exocat 1.0.0`.

### 6.1. Usage examples

```sh
./run-linux.sh doctor
./run-linux.sh inspect
./run-linux.sh train
./run-linux.sh train --only shot01 --epochs 100 --checkpoint-interval 10 --metrics-interval 10 --model-size M --device cuda --gpu 1
./run-linux.sh train --only shot01 --loss-domain linear --no-augmentations --no-resolution-stages
./run-linux.sh train --only shot01 --perceptual-loss
./run-linux.sh train --only shot01 --cache --rebuild-cache
./run-linux.sh resume shot01 --epochs 800 --checkpoint-interval 50 --gpu 0
./run-linux.sh resume --all --epochs 800
./run-linux.sh predict shot01
./run-linux.sh verify shot01
```

`resume` accepts only `--epochs`, `--checkpoint-interval`, `--gpu auto|N`, `--rebuild-cache`, `--all` and the common output flags. Without flags, `resume --all` uses each run record's `checkpoint_interval` and `gpu` and sets `epochs` to `max(record epochs, current checkpoint epoch + 1)`. Explicit flags apply to every selected dataset. On a multi-GPU host the same GPU queue as `train` is used.

### 6.2. Exit codes

- `0` — success.
- `1` — data, configuration, export or `verify` failure; for batch training it is returned if at least one dataset failed, while other datasets continue.
- `130` — soft stop by `Ctrl+C` (active checkpoints and `.pt` are saved, pending datasets are marked skipped). A second `Ctrl+C` terminates the CLI immediately with the same code.
- `2` — command-line argument error.

### 6.3. Plain and JSON output

- Commands print structured log lines with time and event tag by default and when stdout is not a terminal.
- `--json` prints one JSON object per event, including epoch progress, for render-farm integration.
- `PlainReporter` suppresses progress events in plain mode; JSON mode includes them.
- ANSI colour is used only when stdout is a terminal and `--no-color` is not set.

---

## 7. How training works

### 7.1. Model and auto-selection

ExoCat trains a U-Net in one of three sizes: `S`, `M` or `L`. `S` has 4 levels (32/64/128/256 channels), `M` has 5 levels (48/96/192/384/768), and `L` has 6 levels (64/128/256/512/1024/2048).

- **Auto size and batch:** ExoCat evaluates available memory and the number of pairs. `L` is chosen if a batch of at least 8 fits, otherwise `M` if a batch of at least 4 fits, otherwise `S`. The largest batch from 1 to 32 is then chosen with a 15% memory reserve; in `auto` mode the batch is no larger than the number of pairs. For example, with 7 pairs, `L` cannot be selected because it needs at least 8; `M` is selected if a batch of at least 4 fits in memory.
- **OOM recovery:** if memory runs out during training, `batch_size` is halved (minimum 1) and the current epoch restarts with a warning. Training fails if batch size 1 does not fit.
- **Resolution stages (`resolution_stages`):** the first 30% of steps use 1/4 resolution, the next 30% use 1/2, and the final 40% use full resolution.
- **Augmentations:** random horizontal and vertical flips and 90° rotations (each with probability 0.5), plus a random exposure factor in `[0.5, 2]` with probability 0.5 on `colour` channels only; applied identically to input and ground truth.
- **Mixed precision:** enabled automatically on supported devices (MPS and CUDA; CPU uses fp32). A non-finite loss or gradient disables mixed precision and retries the step in fp32; persistent non-finite values fail the dataset.

### 7.2. Losses and EMA

- The base loss is L1 in the selected domain (`symlog` by default or `linear`). `matte` channels always use the linear domain and additionally use a soft-Dice loss. The default L2 weight is 0.
- **Perceptual loss (VGG16):** optional; adds VGG16 feature L1 loss with weight `0.1` on `colour` channels only. The weights file `vgg16-397923af.pth` is not included and is not downloaded automatically; put it into `vgg/` in the program folder or pass `--perceptual-weights PATH`. Missing weights disable perceptual loss with a warning, and the TUI switch cannot be enabled. VGG16 weights are not embedded in the `.pt`.
- **EMA:** optional exponential moving average with coefficient `0.999`; it starts after the first 10% of steps and is used for export and previews once started.

### 7.3. Metrics and previews

- PSNR is evaluated on up to eight deterministic control crops from distinct dataset frames. Metrics are calculated on the first and last epoch and every `metrics_interval` epochs (default 10); between calculations the interface shows the last values.
- **Baseline PSNR** compares the input `_in_` with the target `_gt_` for matching channels (and 0 for missing output channels) in normalised linear space; `delta` is the quality gain of the network over the baseline.
- **Contact sheets:** `input | gt | output` composites on training crops, saved as PNG at checkpoint epochs (up to 4 rows).
- **Test previews:** model output on full test frames, saved as an `input | output` PNG plus a scene-linear float32 EXR of the model output. The PNG uses an OCIO ACES view when OpenColorIO is available and a suitable display/view exists in `$OCIO` or `ocio://default`; otherwise it uses a fixed symlog+sRGB view. The chosen view label is stored in the run record.
- Metrics rows are appended to `metrics_<ts>.csv` when metrics are evaluated; checkpoints, `.pt`, contact sheets and previews are saved at checkpoint intervals and at the end.

### 7.4. Checkpoints, resume and soft stop

- Checkpoints are saved every `checkpoint_interval` epochs, at the final epoch and on soft stop (without duplicating a checkpoint already saved for that epoch).
- When a checkpoint is saved, ExoCat exports `model_epoch_<5d>_<ts>.pt` and runs a light check that the scripted model loads and matches the eager model on one deterministic random crop.
- Only the latest checkpoint pair (`.safetensors` + `.json`) of a run is kept; all exported `.pt` files, contact sheets and previews remain.
- The final model is the newest recorded exported `.pt` of the latest run (highest epoch).
- `resume` restores model, EMA, optimizer, scaler and step, rebuilds the schedule for the new total steps, appends to the existing log and metrics CSV, and keeps the original run record suffix.
- Soft stop in the CLI (`Ctrl+C`) saves a checkpoint and `.pt`, marks the run `stopped` and exits with code 130. In the TUI it switches to DONE; the TUI stays open.

### 7.5. Adding frames and resuming

To add frames to an existing run, stop training first and put new EXR files into `_work/<dataset>/input/` or the dataset root. On `resume`, root files are moved into `input/`.

- Channel set and order on each side must match the existing files.
- New training frames must have the same resolution as the existing training frames.
- New test frames may have a different resolution but must contain all input channels.
- File naming follows the normal `_in_` / `_gt_` / `_test_` rules.

New frames participate from the next epoch after resume; completed epochs are not recalculated. Normalisation coefficients saved in the run record remain unchanged. Adding or reordering channels makes resume fail with `dataset channels changed since the run started`; restore the previous channel set and order, or start a new training run. With `cache` enabled, the cache rebuilds automatically because the file set changed.

### 7.6. Frame cache

With `cache` enabled, decoded EXR frames are stored as float32 in `_work/<dataset>/_cache/` to speed up repeated reads. Before building, ExoCat prints the estimated disk requirement. If source files change, the cache is rebuilt automatically; `--rebuild-cache` forces a rebuild.

### 7.7. Training on multiple GPUs

- When two or more CUDA GPUs are available, training uses a scheduler that dispatches one model per enabled GPU. Remaining datasets wait in an alphabetical FIFO queue and start when a GPU slot is free.
- With `gpu = auto`, any free enabled GPU is used. With an explicit GPU index, the dataset waits for that GPU even if another one is free.
- If a dataset requests a disabled or missing GPU, it fails with a clear error and is not moved to another GPU.
- On soft stop, active models save checkpoints and `.pt`; queued datasets become `not started` (shown on DONE as `skipped: not started (stopped)`).
- `resume --all` and multi-dataset TUI resume use the same queue when available.
- Hosts with fewer than two available CUDA GPUs (single GPU, CPU or MPS) train datasets sequentially. Empty datasets are skipped and do not occupy a slot.

---

## 8. Export and verification

### 8.1. Output `.pt`

- ExoCat exports a TorchScript model (`.pt`) compatible with the `CatFileCreator` node in Nuke 17.0+. Conversion to `.cat` is done outside ExoCat.
- The model accepts a frame of arbitrary size with the trained number of input channels and returns the trained output channels in order.
- Input normalisation and output denormalisation are built into the model; values are not clamped.
- Residual learning, when used during training, is built into the model.

### 8.2. Export light check

When saving a checkpoint, ExoCat scripts the model in the isolated export environment (`envs/export-torch2.7.1`, `torch==2.7.1`), saves the `.pt`, loads it, and compares its output with the eager model on one deterministic random crop of the training crop size.

The check requires matching shape and dtype, finite output, and `max|delta| <= 1e-4`. If the check fails, the `.pt` is not replaced and training reports an error. Full verification is a separate `verify` command.

### 8.3. `verify` command

Verifies the final `.pt` of the newest run against the matching checkpoint JSON/safetensors (same epoch and save timestamp) on real dataset crops and one full frame:

- **Parity:** at least 20 real crops plus one full frame, eager vs scripted fp32 on CPU, `max|delta| <= 1e-4`.
- **Device/dtype matrix:** CPU fp32; MPS or CUDA fp32 and fp16 when an accelerator is available, with output dtype matching input dtype; fp16 deviation from fp32 is reported separately. GPU rows are skipped with a reason when no accelerator exists.
- **Size matrix:** odd `37x53`, frame-multiple pair, `1x1`, `2x3`, `3x5`, 2K `2048x1080` and 4K `3840x2160`, with time and peak memory.
- **Contract:** batch 1 yields exact `Cin`/`Cout`; wrong channel count is rejected.

`verify` exits with code 0 only when all non-skipped gates pass. Old `.pt` files whose checkpoint pair was pruned cannot be verified with `verify`.

### 8.4. `predict` command

Loads the final `.pt` of the newest run in the main environment, runs it on every test frame `_test_` (or every `_in_` frame if there are no test frames), and writes scene-linear float32 EXR files with the output channel names to `output/predict_<ts>/<prefix>_out_<frame>.exr`. Repeated calls create `_2`, `_3`, … folders without overwriting earlier results.

Before inference, `predict` scans the dataset without moving files, which computes normalisation statistics and decodes the dataset frames.

---

## 9. Troubleshooting

| Message or symptom | Cause and action |
|---|---|
| `offline mode: uv is not installed in runtime/uv` | Run the launcher once without `--offline` to download uv into `runtime/uv`. |
| `check failed: main environment does not match uv.lock` | Run the launcher with `--setup` to sync the environments. |
| `no EXR files` / dataset skipped | Put `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr` into `_work/<dataset>/`. |
| `input/... already exists...` | A root file collides with a file already in `input/`; rename or remove one. |
| `channel set differs` | All files on one side must have the same channels in the same order. |
| `resolution differs` | All training frames in one dataset must have the same width and height. |
| `... smaller than crop size ...` | Reduce `crop_size` or use larger training frames. |
| `perceptual loss disabled: weights not found ...` | Put `vgg16-397923af.pth` into `vgg/` or pass `--perceptual-weights PATH`; training continues without perceptual loss. |
| `out of memory even with batch size 1` | Reduce `crop_size` or choose a smaller model size (`S` or `M`). |
| `GPU N is disabled or unavailable in the global GPU selection` | Enable the GPU in `Select GPU` or choose `auto` or another enabled GPU in SETUP/`--gpu`. |
| `verify` fails or runs slowly on size tests | Full-frame inference uses substantial memory; see [limitations.md](../documentation/limitations.md). |
| Export error | Run the launcher with `--setup` and check `exocat doctor` and the export environment. |
| `inspect` is slow on a large dataset | Scanning decodes EXR frames to compute normalisation statistics; wait for completion or run `inspect` through the launcher. |

---

## 10. Limitations and notes

- **Perceptual loss weights:** VGG16 weights are not included and are not downloaded automatically. Download `vgg16-397923af.pth` yourself and follow its terms of use (see `NOTICE`), then put it into `vgg/` in the program folder or pass `--perceptual-weights PATH`. The file is shared by all datasets; in the TUI the switch is available only when the file exists. When the file is missing, the field is greyed out and skipped, and a previously enabled option switches off automatically; CLI mode prints a warning and trains without perceptual loss.
- **Resume limitations:** only `epochs` (greater than the checkpoint epoch), `checkpoint_interval` and `gpu` can change. Other training settings are locked; changing the channel set or order invalidates resume. Normalisation coefficients saved in the run record are retained.
- **Reproducibility:** with the same seed and environment, CPU training is intended to be repeatable; on CUDA and MPS, small differences between runs are possible because of parallel execution. Per-epoch crop and augmentation plans depend on `seed` and `epoch`.
- **Memory:** inference, test previews and `predict` run on full frames without internal tiling. Large frames can require substantial memory; use `verify` to measure the model on 2K/4K frames.
- **Compatibility:** macOS (Apple Silicon), Linux and Windows. Exported `.pt` files are created and verified under PyTorch 2.7.1 and are compatible with `CatFileCreator` in Nuke 17.0+.
- **Complete reference:** see [interfaces.md](../documentation/interfaces.md) for the full CLI, file and event contract.
