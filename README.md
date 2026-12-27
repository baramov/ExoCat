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

Download `exocat-1.0.0.zip` and unpack it anywhere. Run the launcher for your operating system:

* macOS (Apple Silicon): `run-macos.command`
* Linux: `run-linux.sh`
* Windows: `run-windows.bat`

The first launch needs internet: it installs Python and dependencies into `runtime/` and creates
`_work/`. Later launches check the environment and start in about a second.

On macOS, if Gatekeeper blocks the launcher, right-click `run-macos.command` and choose **Open**.

---

## Quick Start

Put each dataset in its own folder inside `_work/`:

```
_work/<dataset>/
  <prefix>_in_<frame>.exr
  <prefix>_gt_<frame>.exr
  <prefix>_test_<frame>.exr   optional
```

Launch the program without arguments and use the main menu: Inspect, Train, Resume, Predict, Verify,
Select GPU, Previews or Quit.

The same actions are available as console commands through the launcher:

```sh
./run-linux.sh doctor
./run-linux.sh inspect
./run-linux.sh train
./run-linux.sh resume shot01 --epochs 800
./run-linux.sh resume --all --epochs 800
./run-linux.sh predict shot01
./run-linux.sh verify shot01
```

On macOS use `./run-macos.command`; on Windows use `run-windows.bat`.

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
