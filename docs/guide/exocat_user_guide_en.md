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

ExoCat trains a U-Net neural network on pairs of EXR frames and exports the finished model as a TorchScript `.pt` file compatible with the `CatFileCreator` node in Nuke 17.0+.

---

## 1. Installation and first launch

Extract `exocat-1.0.0.zip` into any folder and run the launcher for your system:

- macOS (Apple Silicon): `run-macos.command`
- Linux: `run-linux.sh`
- Windows: `run-windows.bat`

The first launch needs an internet connection. The launcher shows the install location, download and disk-space estimates, and asks `Install now? [Y/N]`. Press `y` (or `н` in the Russian layout) or `Enter` to continue, `n` to cancel. The launcher prepares everything the program needs inside its own folder and creates `_work/`; later launches start right away.

Launcher options, if needed: `--setup` prepares or repairs the installation and exits, `--check` checks it without changes, `--offline` works without network, `--yes` installs and starts without asking. Without a terminal, pass a CLI command (see section 6).

**If macOS blocks the launcher:** right-click `run-macos.command` and choose **Open**, or allow it in **System Settings → Privacy & Security → Open Anyway**. If the file is not executable, run `bash run-macos.command` from Terminal, or `chmod +x run-macos.command` first.

**Updating:** extract the new archive over the old folder. Datasets, settings and models in `_work/` are preserved; the launcher updates only what changed.

---

## 2. Quick start

1. Create a dataset folder inside `_work/`, for example `_work/shot01/`.
2. Put your EXR pairs there:
   - `<prefix>_in_<frame>.exr` — input frame;
   - `<prefix>_gt_<frame>.exr` — target frame with the same frame number;
   - `<prefix>_test_<frame>.exr` — optional test frame for previews.
3. Start ExoCat. In the main menu choose `Inspect` if you want to check the files, then `Train`.
4. Adjust settings if needed and start training. With several enabled CUDA GPUs, datasets train in parallel, one model per GPU; otherwise they run one after another.
5. When training finishes, the `DONE` screen shows the results and the path to the exported `.pt` model. Files are in `_work/<dataset>/output/`.

On the first training run, ExoCat moves source EXR files from the dataset folder into `_work/<dataset>/input/`.

---

## 3. Data

### Files

ExoCat reads OpenEXR files with half (16-bit) or float (32-bit) channels, intended as scene-linear ACEScg frames. It does not convert colors or clamp values. Generated EXR files (previews and `predict`) are written as 32-bit float; preview PNGs are 8-bit images.

### Names and pairing

File names follow the pattern `<prefix>_in_<frame>.exr`, `<prefix>_gt_<frame>.exr` and `<prefix>_test_<frame>.exr`. The prefix can be anything; markers and the `.exr` extension are not case-sensitive. `_in_` and `_gt_` are paired by frame number.

- Unpaired frames and EXR files without a marker are skipped with a warning.
- If two files on the same side have the same frame number, identical files are skipped; different files cause an error.
- Test frames may have a different resolution, but must contain all input channels. Extra channels are ignored.

### Channels

The model uses all channels from `_in_` files as inputs and all channels from `_gt_` files as outputs. The names and order of channels must match across all training files on each side. By default `R`, `G`, `B` are treated as color, `A` as matte, and all other channels as data; channel types can be overridden from the command line or in settings.

### Checks and normalization

ExoCat checks files before training: missing pairs, channel mismatches, different training resolutions, frames smaller than the crop size, missing input channels in test frames, and corrupt files are reported with an error naming the file. Datasets without EXR files are skipped.

Normalization is automatic: ExoCat measures the training data, stores per-channel scale factors in the run record, and builds them into the `.pt` model. You do not need to normalize frames yourself. Constant channels and missing test frames produce warnings; without test frames, test previews are disabled.

### Dataset folders

```
_work/<dataset>/
  settings.json       saved settings
  input/              source EXR files moved here on first training
  output/             models, logs, metrics, previews and predict results
  _cache/             created when the frame cache is enabled
```

Run records, checkpoints and previews use timestamps; `resume` continues the same run record and log while saving new checkpoints with new timestamps. Only the latest checkpoint is kept for resuming; all exported `.pt` files and previews remain in `output/`.

---

## 4. Settings

Settings are saved per dataset and loaded automatically when `SETUP` opens. Changes on `SETUP` are saved immediately. CLI flags passed to `train` override the corresponding settings and are saved for those datasets.

| Setting | Default | What it does |
|---|---|---|
| `epochs` | `500` | Number of training epochs. |
| `checkpoint every` | `50` | How often, in epochs, to save a checkpoint, model, contact sheet and previews. |
| `model size` | `auto` | U-Net size: `auto`, `S`, `M` or `L`. |
| `batch size` | `auto` | Number of crops processed at once; `auto` picks the largest size that fits memory, up to the number of pairs. |
| `crop size` | `256` | Square crop size for training. |
| `loss domain` | `symlog` | How strongly bright values are compressed during training; `symlog` is the recommended default. |
| `symlog b` | `0.18` | Fine-tunes compression of bright highlights. The default suits most images. |
| `perceptual loss` | off | Optional texture-oriented loss; needs the weights file in `vgg/`. |
| `EMA` | off | Smooths model weights; EMA starts after the first 10% of steps, before that exported models and previews use regular weights, after that the smoothed weights. |
| `resolution stages` | on | Starts training at lower resolution and finishes at full resolution. |
| `cache` | off | Stores decoded frames on disk to speed up repeated reads. |
| `augmentations` | on | Random flips, 90° rotations and exposure changes during training. |
| `seed` | `1337` | Seed for repeatable crop and augmentation choices. |
| `device` | `auto` | Compute device: `auto`, `cpu`, `mps` or `cuda`. |
| `gpu` | `auto` | CUDA GPU index or `auto`; ignored on CPU and MPS. |

Advanced options are available from the command line or in `settings.json`; see [interfaces.md](../documentation/interfaces.md).

On `RESUME`, only `epochs` (must exceed the checkpoint epoch), `checkpoint every` and `gpu` can be changed. To change other training settings, start a new training run.

---

## 5. Using the TUI

The main menu contains `Inspect`, `Train`, `Resume`, `Predict`, `Verify`, `Select GPU`, `Previews` and `Quit`. Every screen shows its available keys in the footer.

- **SETUP (`Train`)**: shows datasets and their settings. Select a dataset to edit its settings; press `Enter` to start training. Empty datasets are skipped. `Ctrl+D` copies the selected settings to all datasets, `Ctrl+R` resets the selected dataset to defaults.
- **INSPECT**: shows a compact summary of every dataset: pairs, test frames, resolution, type and channels. Use the `inspect` command for full channel lists, value ranges and normalization coefficients.
- **TRAIN**: shows progress blocks for the GPU(s) or device on the left and active/queued datasets on the right. `Ctrl+C` stops training safely, saves a checkpoint and model, and brings you to `DONE`; the program stays open. `q` quits on the other screens and is ignored while training is running.
- **DONE**: shows results for each dataset. Select a row to see the model path; `Ctrl+R` opens `RESUME` when the dataset has a checkpoint and model.
- **RESUME**: continue one or several datasets. Only the number of epochs, checkpoint interval and GPU can be changed; other settings stay as in the run record. With several datasets, unchanged fields keep each run's own values.
- **SELECT GPU**: enable or disable CUDA GPUs for training. At least one GPU stays enabled; the list is saved in `_work/.exocat.json`.
- **PREVIEWS**: view contact sheets and test previews for a dataset; `Enter` opens the selected file in the system viewer.
- **PREDICT / VERIFY**: select one or more datasets and watch the shared log while the operation runs.

If an operation fails, the error screen shows the message and a hint. `Esc` returns to the previous screen and `q` closes the program.

---

## 6. Command line

For automation, pass a command to the launcher, for example `./run-linux.sh train --only shot01` (use the launcher for your OS). Commands work with datasets inside `_work/` of the current folder.

| Command | What it does |
|---|---|
| `doctor` | Checks the environment and available devices. |
| `inspect` | Shows full dataset checks: channels, ranges, normalization and warnings, without moving files. |
| `train` | Trains all non-empty datasets in alphabetical order. |
| `train --only <dataset>` | Trains one dataset. |
| `resume <dataset>` | Continues the latest run of one dataset. |
| `resume --all` | Continues all datasets that have a saved run and checkpoint. |
| `predict <dataset>` | Runs the final model on test frames (or input frames if there are no tests) and writes EXR results. |
| `verify <dataset>` | Runs full verification of the final model. |

Common options: `--json` (machine-readable events), `--no-tui`, `--no-color`, `--ascii`; when launched through a launcher they must follow the command. `--version` is not supported by the launcher: it prints the version only when `exocat --version` is invoked directly.

Examples:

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

---

## 7. How training works

- **Model size:** `S` is the smallest and fastest; `M` and `L` are larger. With `auto`, ExoCat tries `L`, `M`, `S` and picks the largest size for which a batch fits in memory; with `batch size auto`, `L` needs a batch of at least 8 and `M` at least 4, and the batch is capped by the number of pairs, so with few pairs `L` or `M` may be unavailable. If memory runs out during training, it reduces the batch size and restarts the epoch; if batch size 1 still does not fit, training stops with an error.
- **Progress and results:** during training, PSNR, baseline and delta values are updated periodically; loss and speed update continuously. Results are saved to the log and metrics CSV in `output/`. Contact sheets show `input | gt | output` on training crops; test previews show `input | output` as PNG plus the model output as EXR. PNG previews use an OCIO ACES view when available, otherwise a built-in view.
- **Checkpoints and stop:** checkpoints, `.pt` models, contact sheets and previews are written at `checkpoint every` intervals and at the end. `Ctrl+C` stops training and saves the current progress.
- **Resume and new frames:** you can add new frames to a dataset and resume, as long as the channel set and order stay the same. New frames are used from the next epoch; normalization from the original run stays unchanged. The training resolution may change if all training frames in the dataset share the same resolution and are at least `crop size`. Adding or reordering channels requires a new training run.
- **Multiple GPUs:** with two or more available CUDA GPUs, one model runs on each enabled GPU and remaining datasets wait in a queue. If a dataset requests a disabled or missing GPU, it fails with an error. With one GPU, CPU or MPS, datasets run one after another. Empty datasets are skipped.

**Perceptual loss weights:** the additional weights are not included and are not downloaded automatically. Download `vgg16-397923af.pth`, follow its terms of use (see `NOTICE`), and put it into the `vgg/` folder inside the program folder (or pass `--perceptual-weights PATH`). Without the file, the TUI switch is unavailable; CLI mode prints a warning and trains without perceptual loss.

---

## 8. Export and model verification

ExoCat exports a `.pt` model compatible with the `CatFileCreator` node in Nuke 17.0+. The model handles scaling and residual learning automatically, accepts frames of any size and does not clamp values. Conversion to `.cat` and inference in Nuke are done outside ExoCat.

When a checkpoint is saved, ExoCat exports the `.pt` and checks that it loads and matches the training model on a test crop. If the check fails, the `.pt` is not replaced and training reports an error.

`verify` performs a full check of the final model on real crops and one full frame: comparison with the original model, CPU and GPU/MPS operation (including half precision when available), different frame sizes including 2K and 4K, and channel count checks. GPU/MPS checks are skipped when no such device exists. `verify` needs the checkpoint saved next to the model; older `.pt` files whose checkpoint was removed cannot be verified, though they can still be used.

`predict` runs the final model on all test frames (or all `_in_` frames if there are no test frames) and writes 32-bit float EXR files with the output channel names to `output/predict_<ts>/`. Repeated calls create `_2`, `_3` folders without overwriting earlier results.

---

## 9. Troubleshooting

| Message or symptom | What to do |
|---|---|
| `offline mode: uv is not installed in runtime/uv` | Run the launcher once without `--offline`. |
| `check failed: main environment does not match uv.lock` | Run the launcher with `--setup` to sync the installation. |
| `no EXR files` / dataset skipped | Put EXR pairs with `_in_` and `_gt_` markers into `_work/<dataset>/`. |
| `input/... already exists...` | Rename or remove the duplicate file in the dataset root or `input/`. |
| `channel set differs` / `resolution differs` | Make all training files on each side use the same channels in the same order and the same resolution. |
| `... smaller than crop size ...` | Reduce `crop size` or use larger training frames. |
| `perceptual loss disabled: weights not found ...` | Put `vgg16-397923af.pth` into `vgg/` or pass `--perceptual-weights PATH`. |
| `out of memory even with batch size 1` | Reduce `crop size` or choose a smaller model size. |
| `GPU N is disabled or unavailable in the global GPU selection` | Enable that GPU in `Select GPU` or choose `auto`/another GPU. |
| Export error | Run the launcher with `--setup` and check `exocat doctor`. |

---

## 10. Limitations and notes

- **Memory:** previews, `predict` and `verify` process full frames without tiling; large frames can need a lot of memory. Use `verify` to test the model on large frames before production use.
- **Resume:** only epochs, checkpoint interval and GPU can change; the channel set and order must stay the same, while the training resolution may change if all training frames in the dataset share the same resolution and are at least `crop size`.
- **Reproducibility:** with the same seed, CPU training is intended to be repeatable; CUDA and MPS may differ slightly between runs.
- **Compatibility:** macOS (Apple Silicon), Linux and Windows. Exported `.pt` models are compatible with `CatFileCreator` in Nuke 17.0+.
- **Full reference:** see [interfaces.md](../documentation/interfaces.md) for the complete CLI, file formats and event reference.
