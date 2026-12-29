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

ExoCat is a standalone console application for training a U-Net neural network on pairs of EXR frames and exporting the finished model in TorchScript format (`.pt`), compatible with the `CatFileCreator` node in Nuke 17.0+ (libtorch 2.7.1+).

---

## 1. Installation and first launch

### 1.1. Extracting

Extract the `exocat-1.0.0.zip` archive into any convenient folder. The archive root contains launchers for macOS, Linux and Windows, as well as `README.md`, `LICENSE`, `NOTICE` and the user guides in `docs/guide/`.

### 1.2. Launch

Choose the launcher for your operating system:

- **macOS (Apple Silicon):** `run-macos.command`
- **Linux:** `run-linux.sh`
- **Windows:** `run-windows.bat`

Internet access is required on the first launch. The launcher shows the install location, estimated download size, required disk space and free disk space and asks for confirmation (`Install now? [Y/N]`), then downloads and installs Python and dependencies into the `runtime/` folder inside the extracted directory and creates the `_work/` folder. If there is not enough free disk space, the launcher reports what is required and exits without installing. Subsequent launches do not require internet and are faster (the program only checks the installed environments).

After dependencies are installed, the launcher opens the interactive user interface (**TUI**) in a terminal window.

When launched without a terminal window (for example, from a background script, task scheduler or render farm), specify a command and arguments (see section 6); without them the program prints a short command hint and exits without waiting for input.

### 1.3. Launcher flags

Flags are placed before arguments:

| Flag | Action |
|---|---|
| `--setup` | Prepare or repair the environments and `_work/` without asking, then exit. |
| `--yes` | Same as answering `Y`: install or repair the environments if needed and start ExoCat without asking; works without a terminal. |
| `--check` | Only check the environments and that `_work/` exists, without changing anything. |
| `--offline` | Forbid network access; report a clear error if components are missing. |
| `--help` | Show launcher usage. |

Examples:

```sh
./run-macos.command --setup
./run-macos.command --check
./run-linux.sh --offline predict shot01
```

### 1.4. Unblocking launch on macOS

macOS may block the first launch of `run-macos.command` or report that you do not have permission to execute it.

- **If the system blocks the file (Gatekeeper):** right-click `run-macos.command` → **Open**, or allow it in **System Settings → Privacy & Security → Open Anyway**. You can remove the quarantine from the entire folder in Terminal with:

  ```sh
  xattr -dr com.apple.quarantine /path/to/folder/exocat-1.0.0
  ```

- **If the file does not launch because it lacks execute permission** (this can happen after transferring files through cloud storage or messengers), open Terminal in the `exocat-1.0.0` folder, restore execute permission and launch the launcher:

  ```sh
  chmod +x run-macos.command
  ./run-macos.command
  ```

  Or run the launcher without changing permissions through the shell:

  ```sh
  bash run-macos.command
  ```

### 1.5. Updating

To update ExoCat to a new version, extract the new archive over the current program folder, replacing files.

- All your datasets, settings and finished models in `_work/` remain untouched.
- The previously downloaded Python and libraries in `runtime/` are also preserved — on the next launch the launcher itself updates only the changed components.

---

## 2. Quick start

1. Create folders for one or more datasets inside `_work/`, for example `_work/shot01/`, `_work/shot02/`, etc.
2. Copy EXR files into each folder following the naming template:
   - `<prefix>_in_<frame>.exr` — source (input) frames;
   - `<prefix>_gt_<frame>.exr` — reference frames (the result the model learns); the frame number must match the source frame number;
   - `<prefix>_test_<frame>.exr` — *(optional)* test frames without a reference pair (the frame number can be arbitrary) for visual quality checks during training.
3. Launch the program through your OS launcher (`run-macos.command`, `run-linux.sh` or `run-windows.bat`) without arguments — the interactive user interface opens.
4. In the main menu, select `Inspect` with `↑` / `↓` and press `Enter` — the program checks the files and shows which frame pairs and channels it found.
5. Return to the main menu, select `Train` and press `Enter` — the training setup screen (**SETUP**) opens.
6. Adjust parameters if necessary and press `Enter` to start.
7. Training starts: on a host with several CUDA GPUs, one model runs on each enabled GPU simultaneously and the remaining datasets wait in the queue; on a single GPU, `cpu` or `mps`, datasets train one after another in alphabetical order.
8. When training finishes, the **DONE** screen opens with a results summary and paths to the finished model files (`.pt`).

**Note:** on the first training launch, the program moves the source EXR files from the root of `_work/<dataset>/` into the `_work/<dataset>/input/` service subfolder so they are not mixed with results.

---

## 3. Data

### 3.1. File format

- Only **OpenEXR** (16-bit half or 32-bit float) in the linear ACEScg colour space is supported.
- Colour conversions and hard clipping (clamping) are not performed: pixel values are read and written as-is, including negative values and values greater than 1.
- Test frames (`_test_`) may have a different resolution from training frames, but must contain all input channels (`_in_`); other channels in test files are ignored.

### 3.2. File names and pairing

File name template: `<any_prefix>_<in|gt|test>_<frame_number>.exr` (the `.exr` extension is case-insensitive). The prefix can be arbitrary; training pairs are matched by the frame number between `_in_` and `_gt_`.

- Unpaired `_in_` or `_gt_` frames are skipped with a warning.
- If one side (`_in_` or `_gt_`) has several files with the same frame number, the program compares their contents. Identical files (byte for byte) are skipped with a warning; differing files with the same frame number cause an error.
- EXR files without `_in_`, `_gt_` or `_test_` markers are ignored with a warning.

### 3.3. Channels and their classes

- The model's input channels are all channels from `_in_` files; output channels are all channels from `_gt_` files.
- The set and order of channels must match across all files of the same group (`_in_` or `_gt_`), otherwise the program stops and names the problematic files.
- By default, the program determines the type (class) of each channel: `R`, `G`, `B` are colour (`colour`), `A` is matte (`matte`), and the remaining channels (for example depth, motion vectors, normals) are technical data (`data`).
- If needed, the class of any channel can be overridden in settings (`channel_classes`) or via the CLI flag `--channel-class NAME=CLASS`.

### 3.4. Dataset checks before launch

| Situation | Program reaction |
|---|---|
| No EXR files in the dataset root or in `input/` | Dataset is skipped with a warning. |
| Name collision when moving files into `input/` | Error; existing files are not overwritten. |
| Different frame resolutions within the training set | Error naming the files. |
| Frame size smaller than the selected `crop_size` | Error. |
| Corrupt or unreadable EXR file | Error naming the file. |
| A required input channel is missing from a test frame | Error naming the file and channel. |
| No test frames in the dataset (`_test_`) | Warning; preview generation on test frames is disabled. |
| Channel is completely uniform (constant) | Normalisation scale is set to `1`, a warning is printed. |

### 3.5. Automatic normalisation

For stable training on HDR images, ExoCat calculates a scale factor for each channel over all training frames based on the 99.5th percentile of absolute pixel values (`p99.5`):

- if `p99.5 <= 4.0`, the coefficient is `norm = 1`;
- if the channel is constant, `norm = 1` and a warning is printed;
- otherwise `norm` is chosen by rounding `1 / p99.5` to the nearest convenient number of the form `{1, 2, 5} × 10^k`.

The calculated coefficients are saved in the run record and built into the final `.pt` model, which scales the input itself and returns the result to the original range. Manual normalisation is not required when using the model.

### 3.6. Dataset folder structure

Before training starts, `_work/` contains only dataset folders with your EXR files:

```
_work/<dataset>/
  <prefix>_in_<frame>.exr
  <prefix>_gt_<frame>.exr
  <prefix>_test_<frame>.exr
```

On the first training launch, the program itself creates service folders and files inside the dataset folder:

```
_work/<dataset>/
  settings.json                           # saved dataset settings
  input/                                  # source EXR files are moved here
  output/                                 # all training and export results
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
  _cache/                                 # created when the cache is enabled
```

The `<ts>` label is the creation date and time in `YYYYMMDD_HHMMSS` format:

- the run record, log and metrics table receive the training start time (if it matches, a `_2`, `_3`, etc. suffix is appended);
- each checkpoint and its corresponding `.pt` model file receive the time of their own save;
- the `previews_<ts>/` and `contact_sheets_<ts>/` folders receive the time when the first preview is created, and `predict_<ts>/` receives the time when the prediction command is launched;
- when resuming training (`resume`), writing continues into the original run record, log and metrics files, while new checkpoints and `.pt` models are saved with current timestamps.

---

## 4. Settings

Settings are configured **individually for each dataset** and are automatically saved to `_work/<dataset>/settings.json` on any change in the interface or when training is launched from the command line (`resume` updates only `epochs`, `checkpoint_interval` and `gpu` in this file).

When the **SETUP** screen opens, parameters are loaded from `settings.json`; if it does not exist yet, from the latest run record; and for a new dataset, default values are filled in. To reset the selected dataset's settings to defaults, press `Ctrl + R`.

Command-line flags on `train` override the corresponding parameters of the datasets trained in that run and are saved as their current settings.

| Setting | CLI flag | Default | Description |
|---|---|---|---|
| `epochs` | `--epochs N` | `500` | Total number of training epochs. |
| `checkpoint_interval` | `--checkpoint-interval N` | `50` | Interval (in epochs) for saving a checkpoint, `.pt` model, contact sheets and previews. |
| `metrics_interval` | `--metrics-interval N` | `10` | Interval (in epochs) for calculating quality metrics and writing CSV rows; metrics are always calculated on the first and last epoch. |
| `model_size` | `--model-size auto\|S\|M\|L` | `auto` | U-Net size. In `auto` mode it is selected automatically based on available memory and the number of pairs in the dataset. |
| `batch_size` | `--batch-size auto\|1..32` | `auto` | Minibatch size. In `auto` mode the largest size that fits in memory is chosen (no larger than the number of pairs in the dataset). |
| `crop_size` | `--crop-size N` | `256` | Side length of the square training crop. In the TUI it switches in steps: `32, 64, 128, 256, 512, 1024`. |
| `loss_domain` | `--loss-domain symlog\|linear` | `symlog` | Scale for calculating the loss function and metrics for colour and technical channels. |
| `symlog_b` | `--symlog-b B` | `0.18` | Transition point of `symlog` logarithmic compression (see below). |
| `perceptual_loss` | `--perceptual-loss` / `--no-perceptual-loss` | `false` | Use perceptual loss (VGG16) for better texture detail. The program expects the weights in the `vgg/` folder; if the file is missing, the TUI switch does not turn on, and command-line mode prints a warning and trains without perceptual loss. |
| `perceptual_weights` | `--perceptual-weights PATH` | empty | Path to a VGG16 weights file. By default `vgg/vgg16-397923af.pth` in the program folder is used. |
| `ema` | `--ema` / `--no-ema` | `false` | Exponential moving average (EMA) of weights to smooth training noise. |
| `resolution_stages` | `--resolution-stages` / `--no-resolution-stages` | `true` | Coarse-to-fine training: 30% of steps at 1/4 resolution, 30% at 1/2 and 40% at full resolution. |
| `cache` | `--cache` / `--no-cache` | `false` | Cache decoded EXR frames on disk in `_cache/` to speed up repeated reads. |
| `augmentations` | `--augmentations` / `--no-augmentations` | `true` | Random augmentations during training (flips, 90° rotations, exposure shifts). |
| `seed` | `--seed N` | `1337` | Initial random number generator seed for reproducible crops. |
| `device` | `--device auto\|cpu\|mps\|cuda` | `auto` | Computing device (`cuda` — NVIDIA, `mps` — Apple Silicon, `cpu` — processor). |
| `gpu` | `--gpu auto\|N` | `auto` | CUDA GPU number (`auto` — choose automatically, or `0`, `1`, …). Ignored on `cpu` and `mps`. |
| `quality_threshold` | `--quality-threshold DB` | not set | Minimum target PSNR threshold (in dB). A warning is printed if quality is lower (training is not interrupted). |
| `residual` | `--residual` / `--no-residual` | `true` | Residual learning between input and output when the `_in_` and `_gt_` channel sets match. |
| `channel_classes` | `--channel-class NAME=CLASS` | `{}` | Manual channel class assignment (`colour`, `matte` or `data`). |

### 4.1. How the `symlog b` parameter works

The function `symlog(x) = sign(x) * log1p(|x| / b)` helps the network learn equally well in shadows and midtones as well as on bright HDR highlights:

- at small values (`|x| << b`) the scale is nearly linear (`x / b`);
- at large values (`|x| >> b`) logarithmic compression kicks in (`log(|x| / b)`) so that very bright pixels do not overwhelm gradients in the shadows;
- the `b` parameter sets the transition point (by default `0.18` — the 18% grey level in linear space);
- increasing `b` expands the linear range; decreasing it compresses bright areas more strongly;
- the transform is used only when calculating the loss for `colour` and `data` channels and is not built into the model itself. For mattes (`matte`), linear scale is always used.

### 4.2. Effective settings and resuming training (`resume`)

- The run record stores the values actually applied, including the results of automatic selection of `model_size`, `batch_size`, `device` and the CUDA GPU actually used.
- When resuming training (`resume`), only the total number of epochs (`epochs`, which must be strictly greater than the current checkpoint epoch), the save interval (`checkpoint_interval`) and the GPU (`gpu`) may be changed. Other parameters are locked to preserve compatibility with already trained weights.
- To change model size, crop, loss function or other training parameters, launch a new training run (`train`) — the program creates a separate series of results with a new timestamp.

---

## 5. TUI

Launched by running the launcher without arguments in an interactive terminal. All controls are keyboard-only (mouse is not used).

### 5.1. Hotkeys

| Key | Action |
|---|---|
| `Ctrl + C` | Softly stop all active models and save their checkpoints and `.pt` (exit code 130); pressing again exits immediately. Outside training — exit the program. |
| `Tab` | Switch focus between panels (on the SETUP screen — between the dataset list and the settings form). |
| `Ctrl + A` | On dataset picker screens — select or deselect all available datasets. |
| `Ctrl + D` | On the SETUP screen — copy the selected dataset's settings to all other datasets in the list. |
| `Ctrl + R` | On the SETUP screen — reset the selected dataset's settings to defaults. On the DONE screen — open the resume training screen (`RESUME`) for the selected run. |
| `↑` / `↓` | Select a main-menu item, dataset or file in a list; on the TRAINING screen — scroll GPU blocks when they do not fit on screen. |
| `←` / `→` | Select a parameter in the settings form. |
| `Enter` | Open a main-menu item, confirm an action or start training. |
| `Esc` | Return to the previous screen or cancel an action. |
| `Q` | Quit the program (all settings changes are already saved to disk). |

### 5.2. Main screen

Displays the logo, program version, menu (`Inspect`, `Train`, `Resume`, `Predict`, `Verify`, `Select GPU`, `Previews`, `Quit`) and a status line (for example: `idle · mps · torch 2.16 · 2 datasets in _work`). The active item is marked with `▸` and an accent-coloured label. Select an item with `↑` / `↓` and open it with `Enter`. The footer of every screen lists all controls available there.

### 5.3. SETUP screen (run setup)

Opened via the main-menu `Train` item.

- **Dataset list:** shows a table of datasets (`▸` — currently selected, `*` — settings differ from defaults) and their status (`empty`, `new exr`, `ready`, `done`, `failed`).
- The `↑` / `↓` arrows **always** switch the selected dataset — even when focus is in the settings form.
- The `Tab` key moves focus between the dataset list and the **SETTINGS** parameter panel.
- **Controls in the settings form:**
  - `←` / `→` — select a parameter (the active field is highlighted in square brackets `[...]`);
  - `Space` or `+` — increase the value or enable an option;
  - `-` — decrease the value or disable an option;
  - digits (and the `.` point for `symlog b`) — direct numeric input (`Backspace` erases a character);
  - `Enter` — start training;
  - `Esc` — return to the main screen without starting.
- `Ctrl + D` copies the current dataset's parameters to all other datasets in the list.
- `Ctrl + R` resets the current dataset's parameters to defaults.
- The `crop size` parameter switches only through fixed values (`32, 64, 128, 256, 512, 1024`); direct numeric input is disabled for it.
- The `perceptual loss` field is shown greyed out and skipped by `←` / `→` when `vgg/vgg16-397923af.pth` is missing; if the option was on and the file is removed, it switches off automatically.
- The `gpu` parameter chooses `auto` or an available CUDA GPU number with `Space` / `+` / `-`; with a single CUDA GPU it is fixed to `auto`, shown greyed out and skipped by `←` / `→`. On `cpu` and `mps` it is ignored and also shown greyed out as `auto`.
- When the `augmentations` parameter is enabled, a note about the augmentation types appears below it: `horizontal flip · rotation 90° · exposure ±1 stop`.
- Any changes are written instantly to `_work/<dataset>/settings.json`. During active training, settings editing is locked.

### 5.4. Dataset picker screen (Resume / Predict / Verify / Previews)

Opened via the main-menu `Resume`, `Predict`, `Verify` and `Previews` items. Shows all datasets in `_work/` with `✓` (selected) and `○` (not selected) marks. Unavailable datasets are also shown in the list with a short reason next to them (for example, the dataset has not been trained yet, has no checkpoint, no exported model or no previews).

- `↑` / `↓` — move through the list.
- `Space` — toggle the current available dataset (for **Resume**, **Predict** and **Verify**).
- `Ctrl + A` — select or deselect all available datasets (for **Resume**, **Predict** and **Verify**).
- `Enter` — for **Resume** opens the **RESUME** screen; for **Predict** and **Verify** runs the selected datasets and opens one shared log; for **Previews** opens the **PREVIEWS** screen for the highlighted available dataset.
- `Esc` — return to the previous screen.
- **Previews** selects a single dataset: move with `↑` / `↓` and press `Enter`.

### 5.5. RESUME screen (resuming training)

Opened via the main-menu `Resume` item (after dataset selection) or `Ctrl + R` on the **DONE** screen.

- Only the `epochs` field (with the previous value shown next to it as `(was N)`), `checkpoint interval` and `gpu` can be edited.
- `↑` / `↓` — switch between the three fields; `←` / `→` — change epochs or interval by one or cycle the GPU (`auto` / number); digits — direct numeric input for epochs and interval.
- When several datasets are selected, each defaults to the values from its own run record (the field displays `from run record`). Editing a field applies the common value to all selected datasets.
- Locked parameters are shown below in the line `locked by the run record: ...` (or `locked settings stay per run record: ...` for several datasets) and remain individual for each run.
- `Enter` — continue training, `Esc` — cancel.

### 5.6. SELECT GPU screen (GPU selection)

Opened via the main-menu `Select GPU` item. Shows the available CUDA GPUs, including a single-GPU host; on a machine without CUDA GPUs the program reports that GPU selection is unavailable. The screen lists each GPU's number, name, memory and state (`enabled` / `disabled`). `↑` / `↓` select a row, `Space` toggles the state (the last enabled GPU cannot be disabled), and `Enter` or `Esc` save the selection and return to the previous screen. The selected set is saved and is not reset after a restart.

### 5.7. INSPECT screen (dataset check)

Opened via the main-menu `Inspect` item. Shows a summary of all folders in `_work/`: readiness status, number of `_in_`/`_gt_` pairs, number of test frames, resolution, EXR bit depth, list of input and output channels (long lists are shortened, for example `R G B A +8`). Warnings and calculated normalisation coefficients are shown at the bottom.

- `↑` / `↓` — scroll the table (when there are more than 6 datasets).
- `Esc` — return to the main screen.
- The full channel list, brightness ranges and normalisation coefficients without shortening are shown by the `inspect` command. Run it in a separate terminal window through the launcher for your OS, for example `./run-macos.command inspect`.

### 5.8. TRAINING screen (training progress)

The event log is not shown on this screen; instead the screen is split into two panels:

- **Left:** vertically stacked progress blocks for all GPUs (a single device block on `cpu`, `mps` or a single-GPU host). Each block shows GPU number and name, assigned dataset or `idle`, epoch bar and percent progress, step number and remaining time (ETA), loss with a trend sparkline, PSNR (baseline and `delta` gain), speed, resolution stage, memory used, batch and crop size. When blocks do not fit vertically, a scroll window is used (the GPU range is shown in the title); scroll with `↑` / `↓`.
- **Right:** an `ACTIVE` section with active datasets (their GPU, status and percent progress) and below it a `QUEUE` section with remaining datasets; a counters line at the bottom shows done, failed, skipped and queued datasets.

PSNR, baseline and delta values are updated every `metrics_interval` epochs; loss and speed are updated on every step.

Controls: `Ctrl + C` — soft stop all active models with checkpoint saving; the results screen opens and the program stays open. A second `Ctrl + C` exits immediately. Use `Q` to quit.

### 5.9. DONE screen (training results)

Shows aggregated results for each dataset: status (`✓` — success, `✗` — error, `!` — skipped or stopped), final PSNR, baseline PSNR, `delta` gain, epochs completed and elapsed time. All models are listed: successful, failed, stopped by `Ctrl + C`, and not started because the queue was cleared (`skipped: not started (stopped)`). When a row is selected with `↑` / `↓`, the full path to the final `.pt` file is shown at the bottom.

- `Ctrl + R` — continue training the selected model (`RESUME`).
- `Esc` — go back.
- `Q` — exit the program.

### 5.10. PREVIEWS screen (viewing results)

Opened via the main-menu `Previews` item and dataset selection. Shows the list of generated images in the `previews_<ts>/` folder (`input | output` composite in PNG and the final EXR file) and `contact_sheets_<ts>/` folder (`input | gt | output` table by training epoch). Select a file with `↑` / `↓`, open with the default viewer application with `Enter`, return with `Esc`.

### 5.11. Auxiliary screens and launch flags

- **ERROR** — detailed error description and a fix hint; exit with `Esc`.
- **VERIFY / PREDICT** — shared log and results of model verification or test rendering for the selected datasets; exit with `Esc`.
- Interface launch flags: `--no-color` (disable colours), `--ascii` (use only basic ASCII characters for borders and logo), `--no-tui` (run in plain text log mode without pseudographics), `--json` (output events as one JSON line per event).

---

## 6. CLI commands

For automation and farm launches, ExoCat can be invoked directly with arguments through your system launcher (for example, `./run-linux.sh train --only shot01`). On macOS and Windows, use the corresponding launchers. All commands operate on datasets inside the `_work/` folder of the program's current directory.

| Command | Purpose |
|---|---|
| `doctor` | Check the environment, available devices, OpenImageIO/OCIO and the presence of datasets. |
| `inspect` | Check all datasets without moving files; print the full channel list, value ranges, normalisation coefficients and warnings. |
| `train` | Train all ready datasets in `_work/` in alphabetical order: on a host with several CUDA GPUs, one model per GPU with a queue; on a single GPU, `cpu` or `mps`, sequentially. |
| `train --only <dataset>` | Train only one specified dataset. |
| `resume <dataset>` | Continue training the latest run of the dataset from the last saved checkpoint. |
| `resume --all` | Continue all datasets that have a run record and checkpoint; unavailable datasets are skipped. |
| `predict <dataset>` | Run the final `.pt` model on test frames (or `_in_` input frames if there are no test frames) and save the result as EXR. |
| `verify <dataset>` | Run full verification of the final `.pt` model. |

Common flags for all commands: `--no-tui`, `--json`, `--no-color`, `--ascii`, `--version`.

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

The `resume` command accepts only `--epochs`, `--checkpoint-interval`, `--gpu auto|N`, `--rebuild-cache`, `--all` and common output formatting flags. `resume --all` continues every dataset with a run record and checkpoint: without flags it uses each dataset's `epochs`, `checkpoint_interval` and `gpu` from its run record; explicit flags apply to all selected datasets. On a host with several CUDA GPUs the same queue as `train` is used.

### 6.2. Exit codes

- `0` — success.
- `1` — error in data, settings, export or `verify` check (in batch training, returned if at least one dataset finished with an error; the remaining datasets continue training).
- `130` — soft stop on the first `Ctrl + C` press (active checkpoints and `.pt` are saved, the queue is cleared, and datasets not started are marked skipped). A second `Ctrl + C` press terminates the program immediately with the same code.
- `2` — command-line argument syntax error.

### 6.3. Text and JSON output

- In normal mode with `--no-tui` (or without an interactive terminal), structured log lines with time and event tag are printed to the terminal.
- The `--json` flag switches output to machine-readable format (one JSON object per line for each event and epoch progress), for example for integration with render farm managers.

---

## 7. How training works

### 7.1. Model and auto-selection

ExoCat trains a U-Net neural network in one of three sizes: `S` (fastest and most memory-efficient), `M` (balanced) and `L` (maximum quality and highest memory requirements).

- **Automatic selection of size and batch (`auto`):** the program evaluates available memory and the number of pairs in the dataset. `L` is selected if a batch of ≥ 8 fits; otherwise `M` if a batch of ≥ 4 fits; otherwise `S`. Then the maximum `batch_size` (from 1 to 32) with about 15% free memory headroom is chosen; in `auto` mode the batch size does not exceed the number of pairs in the dataset. For example, with 7 pairs `auto` selects `M` and batch 7; size `L` can be chosen manually if needed.
- **Out-of-memory protection (OOM):** if memory runs out during training, the program automatically halves `batch_size` (down to 1) and restarts the current epoch with a warning. An error occurs only if memory is insufficient even for batch size 1.
- **Resolution stages (`resolution_stages`):** the first 30% of steps train on frames downscaled by 4×, the next 30% by 2×, and the final 40% at full resolution.
- **Augmentations:** random horizontal and vertical flips, 90° rotations (probability 0.5) and random exposure shift within ±1 stop (colour channels only, synchronised between input and target).
- **Mixed precision:** enabled automatically on supported devices. On numerical instability, the program disables it and continues training in full precision.

### 7.2. Loss function

- The base error is measured by the **L1** metric in the selected scale (`symlog` by default or `linear`).
- For matte channels (`matte`), linear scale is always used together with an additional mask-shape loss.
- **Perceptual loss (VGG16):** when enabled, adds a texture similarity estimate (weight `0.1`, applied to colour channels only). Put the downloaded `vgg16-397923af.pth` file into the `vgg/` folder in the program folder (see section 10 for details). VGG16 weights are not included in the final `.pt`.
- **EMA (Exponential Moving Average):** when enabled, maintains a smoothed copy of the weights (coefficient `0.999`, activated after the first 10% of steps), which is used when exporting the final `.pt` model.

### 7.3. Quality metrics and previews

- Quality is evaluated by **PSNR** (in dB) on control crops from different dataset frames. The calculation is performed every `metrics_interval` epochs (10 by default), and also on the first and last epoch; between calculations the interface shows the last obtained values.
- **Baseline PSNR** shows the quality of “doing nothing” (comparing source `_in_` with reference `_gt_` for matching channels), while `delta` is the quality gain from the trained network.
- **Contact sheets (`contact_sheets`):** `input | gt | output` composites on training crops for monitoring convergence.
- **Previews (`previews`):** model run on full test frames, saving both a tone-mapped PNG (via OCIO ACES `sRGB - Display` if the `$OCIO` variable is set, or the built-in `symlog + sRGB` curve) and the original linear EXR.
- Metrics are written to the CSV table `metrics_<ts>.csv` when calculated; other results are saved on every checkpoint interval.

### 7.4. Checkpoints, resuming and stopping

- Checkpoints are saved every `checkpoint_interval` epochs, at the end of training and on soft stop (`Ctrl + C`).
- To save disk space, only the **latest** checkpoint of a run is kept (the previous `.safetensors` + `.json` pair is deleted after the new one is successfully exported), but all exported `model_epoch_*.pt` models, contact sheets and previews are kept for every interval.
- When a checkpoint is saved, the program immediately exports and verifies the corresponding `model_epoch_<5d>_<ts>.pt` file.
- The dataset's final model is the `.pt` file with the highest epoch number from the latest run.
- The `resume` command continues training from the latest checkpoint, restoring weights and training state, and appends new results to the existing log and metrics table.
- Soft stop: `Ctrl + C`; the checkpoint and `.pt` are saved.

#### Adding new frames and continuing training

You can add new frames to a dataset and continue an existing training run with the `resume` command or through the **RESUME** screen without creating a new run. New frames must be compatible with the already trained model:

- stop any active training first: files added while the program is running are not picked up by the current run;
- put new EXR files into `_work/<dataset>/input/` or the root of `_work/<dataset>/`; on resume, files from the root are moved into `input/`;
- the set and order of channels on each side (`_in_` and `_gt_`) must match the existing dataset files;
- new training frames must have the same resolution as the other training frames in the dataset;
- new test frames `_test_` may have a different resolution but must contain all input channels;
- file names and frame pairs must follow the usual `_in_` / `_gt_` / `_test_` naming rules.

New frames participate in training starting from the next epoch after resuming; already completed epochs are not recalculated. Normalisation coefficients for channels saved in the run record remain unchanged. With `cache` enabled, the cache updates automatically because the file set changed.

If you add new channels or change the order of existing ones, resume fails with `dataset channels changed since the run started`. Remove or fix the new files, restore the previous channel set and order, and repeat resume. If you need new channels, start a new training run (`train`).

### 7.5. Frame caching (`cache`)

- When `cache` is enabled, decoded EXR frames are saved to disk in `_work/<dataset>/_cache/`, which accelerates training when frames are re-read.
- Before building the cache, the program estimates and prints the required disk space.
- If source files in `input/` change, the cache is updated automatically; use the `--rebuild-cache` flag to force a rebuild.

### 7.6. Training on multiple GPUs

- If the host has several CUDA GPUs and more than one is enabled in the `Select GPU` menu, the program trains one model on each enabled GPU at the same time. Remaining datasets wait in an alphabetical queue and start on a GPU as soon as it frees.
- For a dataset with `gpu = auto`, any free enabled GPU is used. When a specific `gpu` number is set, the dataset waits for that GPU even if another one is free.
- If a dataset requests a GPU that is disabled in the `Select GPU` menu or missing on the host, the dataset fails with a clear error and is not moved to another GPU.
- On soft stop (`Ctrl + C`), all active models save checkpoints and `.pt`, and datasets still in the queue receive the `not started` status.
- `resume --all` and resuming several datasets in the TUI on a host with several CUDA GPUs use the same GPU queue as training.
- On a host with one CUDA GPU, and on `cpu` and `mps`, datasets train sequentially one at a time. Empty datasets are skipped and do not occupy a queue slot.

---

## 8. Export and model verification

### 8.1. What you get

- A ready TorchScript model (`.pt`) is exported, compatible with TorchScript environments based on libtorch 2.7.1 or newer (including the `CatFileCreator` node in Nuke 17.0+).
- The model accepts a frame of arbitrary size with the same number of input channels it was trained with, and returns output channels in the order defined during training.
- Input normalisation and output denormalisation are built into the model; values are not clamped.
- If residual learning was used during training, it is also built into the model.

### 8.2. Automatic check on export

When saving a checkpoint, ExoCat automatically verifies that the exported `.pt` model loads and produces the same result as the training model. If the check fails, `.pt` is not saved and training reports an error.

### 8.3. `verify` command

Runs an extended verification of the final `.pt` model on real dataset crops and a full dataset frame:

- coincidence of results from the original and exported models;
- operation on CPU and GPU, including half precision, and matching data type;
- handling of non-standard and large resolutions, including 2K and 4K, with time and peak memory measurements;
- matching input and output channel counts.

### 8.4. `predict` command

Loads the final `.pt` model of the latest run, processes all test frames `_test_` (or all input `_in_` frames if there are no test frames) and saves the result as 32-bit linear OpenEXR in `output/predict_<ts>/<prefix>_out_<frame>.exr`. This lets you evaluate the model on full frames before using it in your workflow.

---

## 9. Troubleshooting

| Message or symptom | Cause and solution |
|---|---|
| `offline mode: uv is not installed in runtime/uv` | Launch the launcher once with internet access and without the `--offline` flag to install the environment for the first time. |
| `check failed: main environment does not match uv.lock` | Launch the launcher with the `--setup` flag to synchronise libraries. |
| `no EXR files` / dataset skipped | Check that `_work/<dataset>/` contains files with `_in_` and `_gt_` markers in their names. |
| `input/... already exists...` | Name conflict between files in the dataset root and files already moved into the `input/` subfolder. Delete or rename the duplicate. |
| `channel set differs` | All files in one group (`_in_` or `_gt_`) must have the same set of channels in exactly the same order. |
| `resolution differs` | All training frames within one dataset must have the same width and height. |
| `... smaller than crop size ...` | Frame dimensions are smaller than the selected `crop_size`. Reduce `crop_size` in settings or use larger frames. |
| `perceptual loss disabled: weights not found ...` | `vgg16-397923af.pth` was not found in the `vgg/` folder in the program folder. Put it there to enable perceptual loss; training continues without it. |
| `out of memory even with batch size 1` | Not enough memory. Reduce `crop_size` (for example, from `512` to `256`) or choose a smaller model size (`S` or `M`). |
| `GPU N is disabled or unavailable in the global GPU selection` | The GPU is disabled in the `Select GPU` menu or missing. Enable it there or choose `auto` or another enabled GPU in the `gpu` setting. |
| `verify` fails or runs slowly on resolution tests | Verifying a full 4K frame requires a large amount of memory (see section 10). |
| Model export error | Launch the launcher with `--setup` and check status with the `doctor` command via the launcher. |
| The program takes a long time on `inspect` with a large dataset | When scanning, ExoCat reads EXR frames to calculate normalisation statistics. Wait for completion or run `inspect` via the launcher from the command line to monitor progress. |

---

## 10. Limitations and notes

- **Weights for Perceptual Loss:** VGG16 weights are not included in the package and are not downloaded by the program automatically — download `vgg16-397923af.pth` yourself in compliance with the ImageNet licence and put it into the `vgg/` folder in the program folder (the folder is already included). The file is available to all datasets; in the TUI perceptual loss is toggled with space in SETUP. When the file is missing, the field is shown greyed out and skipped by `←` / `→`, and a previously enabled option switches off automatically; command-line mode prints a warning and trains without perceptual loss. A custom path, if needed, can be set with `--perceptual-weights PATH` or the `perceptual_weights` field in dataset settings.
- **`resume` limitations:** when resuming training, only the epoch count (`epochs`), checkpoint save interval (`checkpoint_interval`) and GPU (`gpu`) can be changed.
- **Reproducibility:** bit-exact repeatability of results is guaranteed only when training on CPU. On GPU (`cuda` and `mps`), minor differences between runs are possible due to parallel computation; crop and augmentation selection for each epoch is tied to `seed` and `epoch`.
- **Compatibility:** macOS (Apple Silicon), Linux and Windows. Exported `.pt` files are verified on PyTorch 2.7.1+.
