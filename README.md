```
  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\_/\
  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )
  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <
  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\
  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|_|_|_)
  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝
```

ExoCat is a standalone console application for training a U-Net neural network on pairs of EXR frames and exporting the finished model in TorchScript format (`.pt`), compatible with the `CatFileCreator` node in Nuke 17.0+.

---

## Core Features

- **Scene-linear EXR pipeline:** half or float ACEScg frames are read without colour conversion or clamping; generated EXR outputs are float32.
- **Automatic training setup:** model size and batch size are selected for available memory, resolution stages train coarse-to-fine, and OOM recovery adjusts the batch automatically.
- **Resilient training:** checkpoints, resume, optional EMA and VGG16 perceptual loss, and a decoded-frame cache.
- **Multi-GPU training:** one model per enabled CUDA GPU with a FIFO queue on multi-GPU hosts; single GPU, CPU and MPS hosts train datasets sequentially.
- **Verified export:** a TorchScript model with built-in normalisation, verified automatically before saving.
- **Terminal workflow:** keyboard-driven TUI, plus plain log and JSON output for scripts and render farms.
- **Self-contained launchers:** uv, Python, dependencies and environments are installed into `runtime/` inside the extracted folder, and `_work/` is created beside it.

---

## Installation

1. Download the latest version from the Releases page and extract it anywhere.

2. Run the launcher for your operating system:

    - macOS: `run-macos.command` (Apple Silicon only)
    - Linux: `run-linux.sh`
    - Windows: `run-windows.bat`

The first launch requires an internet connection: it installs Python and dependencies into `runtime/` and creates the `_work/` folder. Subsequent launches only verify the environment and start much faster.

On macOS, if Gatekeeper blocks the launcher, right-click `run-macos.command` and choose **Open**.

---

## Quick Start

1. Place paired EXR frames into `_work/<dataset>/`: `<prefix>_in_<frame>.exr` for inputs and `<prefix>_gt_<frame>.exr` for ground truth (and optionally `<prefix>_test_<frame>.exr` for previews).
2. Run the launcher.
3. In the main menu choose **Train**, adjust settings if needed and press `Enter`.
4. Once training finishes, the trained model and preview outputs are saved in `_work/<dataset>/output/`.

ExoCat can also be run from the command line via the launcher; see the user guide for available commands.

---

## Compatibility

- macOS (Apple Silicon), Linux and Windows.
- Exported `.pt` files are created and verified under PyTorch 2.7.1 and are compatible with the `CatFileCreator` node in Nuke 17.0+.

---

## Limitations

- Training frames must be at least `crop_size`; test frames may have any resolution but must contain every input channel.
- Only the latest checkpoint pair is kept per run; resume allows changing only `epochs`, `checkpoint_interval` and `gpu`.
- VGG16 perceptual-loss weights are not included and are not downloaded automatically.
- Full-frame inference and previews do not tile internally and can require substantial memory.

---

## License

ExoCat is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

---

## Documentation

Full documentation is available in the repository under `docs/`:

- [English user guide](docs/guide/exocat_user_guide_en.md)
- [Russian user guide](docs/guide/exocat_user_guide_ru.md)
- [Technical documentation](docs/documentation/README.md)
