```
  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\_/\
  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )
  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <
  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\
  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|   |_)
  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝
```

ExoCat is a standalone console application for training a U-Net neural network on pairs of EXR frames
and exporting the finished model in TorchScript format (`.pt`), compatible with the `CatFileCreator`
node in Nuke 17.0+ (libtorch 2.7.1+).

---

## Core Features

* **Scene-linear EXR pipeline:** half or float ACEScg frames are read and written without colour
  conversion or hard clipping (clamping).
* **Automatic training setup:** model size and batch size are selected for available memory,
  resolution stages speed up convergence, and OOM recovery adjusts the batch automatically.
* **Resilient training:** checkpoints, resume, optional EMA and VGG16 perceptual loss, plus an
  optional decoded-frame cache.
* **Multi-GPU training:** one model per CUDA GPU with a FIFO queue; single GPU, CPU and MPS hosts
  train datasets sequentially.
* **Verified export:** a TorchScript `.pt` model with built-in normalisation, verified automatically
  before saving.
* **Terminal-first workflow:** keyboard-driven TUI plus plain log and JSON output for scripts and
  render farms.
* **Self-contained launchers:** everything installs into the unpacked folder under `runtime/`.

---

## Installation

1. Download `exocat-1.0.0.zip` and unpack it anywhere.
2. Run the launcher for your operating system:
   * macOS (Apple Silicon): `run-macos.command`
   * Linux: `run-linux.sh`
   * Windows: `run-windows.bat`
3. The first launch needs internet: it installs Python and dependencies into `runtime/` and creates
   `_work/`. Later launches check the environment and start in about a second.

On macOS, if Gatekeeper blocks the launcher, right-click `run-macos.command` and choose **Open**.

---

## Usage

### Data

Put each dataset in its own folder inside `_work/`:

```
_work/<dataset>/
  <prefix>_in_<frame>.exr
  <prefix>_gt_<frame>.exr
  <prefix>_test_<frame>.exr   optional
```

Prefix is free; pairing is by frame number. `_in_`/`_gt_` pairs are used for training, optional
`_test_` frames for visual checks. On the first training start the tool creates `input/`, moves root
EXR files into it, creates `output/` for results and saves `settings.json`. Enabling the cache adds
`_cache/`.

### TUI

Start the launcher without arguments to open the interactive TUI. The main menu drives Inspect,
Train, Resume, Predict, Verify, Select GPU, Previews and Quit with `↑↓` and `Enter`; the active item
uses `▸` and an accent label. There is no text command input or Ctrl+P palette. Resume, Predict,
Verify and Previews open a dataset picker (`Space` toggles a row, `Ctrl + A` toggles all available;
Previews selects one dataset). Each dataset keeps its settings in `_work/<dataset>/settings.json`;
on SETUP, `Ctrl + D` copies settings to all datasets.

### Configuration

Each dataset has its own settings, edited in the SETUP screen or overridden with command-line flags.
On multi-GPU hosts the `Select GPU` menu item chooses which CUDA GPUs are enabled; per-dataset `gpu` can be `auto`
or a GPU index and is ignored on CPU/MPS. Resume allows changing only epoch count, checkpoint
interval and GPU.

### Command line

Run commands through the launcher. For example on Linux:

```sh
./run-linux.sh train --only shot01
./run-linux.sh resume shot01 --epochs 800
```

On macOS use `./run-macos.command`, on Windows `run-windows.bat`. No command accepts a dataset path;
all datasets are resolved under `_work/`. `--json` prints one event per line, and `--no-tui`,
`--no-color`, `--ascii` adjust output. `Ctrl+C` stops training softly, saves a checkpoint and `.pt`,
and exits with code 130; a second `Ctrl+C` exits immediately.

---

## Commands

| Command | Purpose |
|---|---|
| `doctor` | check the environment and available devices |
| `inspect` | scan datasets in `_work/`: pairs, channels, ranges, norm |
| `train` | train every dataset in `_work/` in alphabetical order; on several CUDA GPUs one model per GPU with a queue, otherwise sequentially |
| `train --only <dataset>` | train a single dataset |
| `resume <dataset>` | continue the newest run of a dataset |
| `resume --all` | continue all datasets with a run record and checkpoint |
| `predict <dataset>` | run the final model of a dataset on its frames |
| `verify <dataset>` | run full export checks on the final model |

---

## Limitations

* Exported `.pt` files are intended for TorchScript runtimes with libtorch 2.7.1 or newer; older
  runtimes are not supported.
* The perceptual loss needs VGG16 weights supplied by the user and is off by default; weights are
  not downloaded or shipped and are not embedded in `.pt`. In the TUI the option can only be
  toggled; the path is set with `--perceptual-weights` and saved in `_work/<dataset>/settings.json`
  (`perceptual_weights`).
* Resume allows only epoch count, checkpoint interval and GPU changes; changing other settings
  requires a new run.
* Quality threshold does not block training; it only warns.
* Reproducibility is bit-exact on CPU only; GPU results may vary slightly between runs.

---

## Compatibility

macOS (Apple Silicon), Linux and Windows.
Exported `.pt` files are verified under torch 2.7.1+.

---

## Documentation

The full documentation lives in the repository under `docs/`:

* English user guide: `docs/guide/exocat_user_guide_en.md`
* Russian user guide: `docs/guide/exocat_user_guide_ru.md`
* Technical documentation: `docs/documentation/README.md`
