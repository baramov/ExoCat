# ExoCat

A standalone console tool that trains an image-to-image U-Net on pairs of EXR frames prepared by the
user and exports a TorchScript `.pt` file. Datasets are read from `_work/` inside the tool folder,
results are written next to the data, and the exported model follows the single-input single-output
tensor contract expected by external inference hosts. Nuke is not required and is not referenced by
the tool.

---

## Core Features

* **Automatic dataset discovery:** every folder in `_work/` is a dataset; pairs are recognised by the
  `_in_`, `_gt_` and `_test_` markers and matched by frame number.
* **Scene-linear EXR pipeline:** half or float EXR frames are read and written without colour
  conversion or clamping, with per-channel normalisation computed from the dataset.
* **External training:** multi-resolution U-Net training with symlog or linear L1/L2 loss, soft-Dice
  matte loss, checkpoints, resume and optional EMA and perceptual loss.
* **Isolated TorchScript export:** the model scripts and is verified under torch 2.7.1 in its own
  environment; the deliverable is only a `.pt` file.
* **Terminal interface:** a keyboard-driven TUI with run setup, inspect, training, previews and
  results screens, plus plain log and JSON output for scripted use.

---

## Installation

Download the latest release zip `exocat-1.0.0.zip` from the Releases page, unpack it anywhere and run
the launcher for your operating system:

* macOS: double-click `run-macos.command` (Apple Silicon only);
* Linux: `./run-linux.sh`;
* Windows: `run-windows.bat`.

The first launch downloads `uv`, Python 3.13 and the dependencies into `_env/` inside the unpacked
folder and creates `_work/`. Nothing is written to the system Python or to user cache directories.

If macOS blocks a launcher downloaded through a browser, right-click the file and choose Open, or
allow it in System Settings > Privacy and Security, or remove the quarantine attribute:

```sh
xattr -dr com.apple.quarantine exocat-1.0.0
```

If the executable bit is lost after unpacking, run `bash run-macos.command`.

---

## Usage

### Data layout

Put each dataset into its own folder inside `_work/`:

```
_work/<dataset>/
  input/        created by the tool; EXR files are moved here
  output/       run records, checkpoints, models, logs, previews
```

Files in a dataset folder root are named `<prefix>_in_<frame>.exr`, `<prefix>_gt_<frame>.exr` and
`<prefix>_test_<frame>.exr`. On the first training start the tool creates `input/` and moves all EXR
files from the dataset root into it.

### Configuration

Datasets are configured per dataset on the TUI run setup screen, or with command-line flags. The
effective settings of a run are written to its run record `<dataset>_<timestamp>.json` in `output/`
and read back by `resume`.

### Command line

```sh
exocat doctor
exocat inspect
exocat train
exocat train --only <dataset>
exocat resume <dataset>
exocat predict <dataset>
exocat verify <dataset>
```

No command accepts a path.

### TUI

Run `exocat` without arguments in an interactive terminal to open the TUI. The start screen lists the
logical commands. Before a run starts the run setup screen shows the datasets in `_work/` and lets you
edit the settings of each dataset. Mouse is not supported.

---

## Commands

| Command | Purpose |
|---|---|
| `exocat` | open the TUI |
| `exocat doctor` | check torch, devices, OpenImageIO and the export pin |
| `exocat inspect` | scan datasets in `_work/` |
| `exocat train` | train every dataset in `_work/` in alphabetical order |
| `exocat train --only <dataset>` | train a single dataset |
| `exocat resume <dataset>` | continue the newest run of a dataset |
| `exocat predict <dataset>` | run the final model of a dataset on its frames |
| `exocat verify <dataset>` | run the full export gates on the final model |

---

## Limitations

* Nuke 17.0 or newer is required to convert the exported `.pt` into a `.cat` file; the tool itself
  does not use Nuke.
* Models are exported under torch 2.7.1; inference runs on full frames, internal tiling is not
  implemented in v1.
* The perceptual loss needs VGG16 weights supplied by the user and is off by default.

---

## Testing

```sh
uv sync
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
uv run ruff check .
uv run ruff format --check .
```

---

## Compatibility

* Python 3.13 on macOS arm64, Linux x86_64/aarch64 and Windows amd64.
* Intel macOS is not supported because torch publishes no wheel for the pinned versions.
* Exported `.pt` files target torch 2.7.1 and are verified for Nuke 17.0+.
