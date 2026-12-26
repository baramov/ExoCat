# ExoCat

A standalone console tool that trains an image-to-image U-Net on pairs of EXR frames prepared by the
user and exports a verified TorchScript `.pt` file. Datasets live in `_work/` inside the tool folder,
results are written next to the data, and the exported model follows a single-input single-output
tensor contract for host applications that run TorchScript with libtorch 2.7.1 or newer. No host
application is required to run ExoCat.

---

## Core Features

* **Automatic dataset discovery:** every folder in `_work/` is a dataset; pairs are recognised by
  the `_in_`, `_gt_` and `_test_` markers and matched by frame number.
* **Scene-linear EXR pipeline:** half or float EXR frames are read and written without colour
  conversion or clamping, with per-channel normalisation computed from the dataset.
* **External training:** multi-resolution U-Net training with symlog or linear L1/L2 loss, soft-Dice
  matte loss, checkpoints, resume, automatic model/batch selection, OOM recovery, and optional EMA
  and VGG16 perceptual loss.
* **Isolated TorchScript export:** models are scripted and verified under torch 2.7.1 in their own
  environment; the deliverable is only a `.pt` file.
* **Terminal interface:** a keyboard-driven TUI with run setup, inspect, training, previews and
  results screens, plus plain log and JSON output for scripted use.
* **Self-contained launchers:** `uv`, Python 3.13 and both environments are provisioned inside the
  unpacked folder under `runtime/`; nothing is written to system Python or user cache directories.

---

## Installation

Download the latest release zip `exocat-1.0.0.zip` from the Releases page, unpack it anywhere and run
the launcher for your operating system:

* macOS (Apple Silicon only): double-click `run-macos.command`;
* Linux: `./run-linux.sh`;
* Windows: `run-windows.bat`.

The first launch needs internet and downloads `uv`, Python 3.13 and the dependencies into `runtime/`
inside the unpacked folder and creates `_work/`. Later launches only check the environments and start
in about a second.

Launcher flags (put them before tool arguments): `--setup` prepares/repairs environments and exits;
`--check` verifies the environments and exits without changing anything; `--offline` forbids network
access and prints a clear message if something is missing.

If macOS blocks a launcher downloaded through a browser (Gatekeeper), right-click the file and
choose Open, or allow it in System Settings > Privacy and Security, or remove the quarantine
attribute:

```sh
xattr -dr com.apple.quarantine exocat-1.0.0
```

If the executable bit is lost after unpacking, run `bash run-macos.command`. On Windows, confirm the
SmartScreen prompt if shown.

To update, unpack a new zip over the old folder. `runtime/` and `_work/` are kept and the environments
are repaired against the new lock files.

---

## Usage

### Data layout

Put each dataset into its own folder inside `_work/`:

```
_work/<dataset>/
  input/        created by the tool; EXR files are moved here on first training start
  output/       run records, checkpoints, models, logs, metrics, contact sheets, previews (timestamps
              reflect each artifact save time; run record/log/metrics use the run start time)
  _cache/       optional decoded-frame cache
```

EXR files in a dataset folder root are named `<prefix>_in_<frame>.exr`,
`<prefix>_gt_<frame>.exr` and `<prefix>_test_<frame>.exr`. Prefix is free; pairing is by frame
number. On the first training start the tool creates `input/` and moves all root EXR files into it
(never overwriting an existing file; a name collision is an error). Test frames are input-only and
never enter training.

### Configuration

Each dataset has its own settings, selected on the TUI run setup screen:

* the screen lists datasets with status and a settings summary; `↑↓` selects a dataset, `tab`
  moves between the list and the form, `ctrl+a` copies the selected settings to all datasets,
  `enter` starts, `esc` cancels;
* settings load from `_work/<dataset>/settings.json` if present, otherwise from the newest run record,
  otherwise defaults; every edit is saved there immediately and survives quitting/restarting;
  `ctrl+r` resets the selected dataset settings to defaults; datasets differing from defaults show `*`;
* the form covers epochs, checkpoint interval, model size, batch size, crop size, loss domain,
  symlog b, perceptual loss, EMA, resolution stages, cache, augmentations, seed and device;
* settings are locked while a run is active; resume edits only epoch count and checkpoint interval.

Everything is equivalent on the command line; flags override the settings of every dataset the
command trains:

| Flag | Default | Description |
|---|---|---|
| `--epochs N` | `500` | training epochs |
| `--checkpoint-interval N` | `50` | checkpoint/export/contact-sheet interval in epochs |
| `--model-size auto\|S\|M\|L` | `auto` | U-Net size |
| `--batch-size auto\|1..32` | `auto` | minibatch size |
| `--crop-size N` | `256` | square training crop size |
| `--loss-domain symlog\|linear` | `symlog` | loss/metric domain for non-matte channels |
| `--symlog-b B` | `0.18` | symlog linear threshold |
| `--perceptual-loss/--no-perceptual-loss` | off | VGG16 perceptual loss (needs weights path) |
| `--perceptual-weights PATH` | empty | user-supplied VGG16 weights file |
| `--ema/--no-ema` | off | weight EMA (0.999, starts after 10% steps) |
| `--resolution-stages/--no-resolution-stages` | on | 30/30/40% stages at 1/4, 1/2, full resolution |
| `--cache/--no-cache` | off | decoded frame cache in `_cache/` |
| `--augmentations/--no-augmentations` | on | flips, 90° rotation, exposure ±1 stop |
| `--seed N` | `1337` | random seed |
| `--device auto\|cpu\|mps\|cuda` | `auto` | training device |
| `--quality-threshold DB` | unset | PSNR warning threshold (never blocks) |
| `--residual/--no-residual` | on | residual learning when input/output channel sets match |
| `--channel-class NAME=CLASS` | defaults | override channel class (colour/matte/data) |

Plus `train --only <dataset>`, `--rebuild-cache` on train/resume, and for `resume` only `--epochs`,
`--checkpoint-interval` and `--rebuild-cache`.

The current settings of each dataset live in `_work/<dataset>/settings.json`; the effective settings
of each run are also written to its run record `<dataset>/output/<dataset>_<timestamp>.json` when the
run starts.

### Command line

```sh
exocat doctor
exocat inspect
exocat train
exocat train --only <dataset>
exocat resume <dataset> [--epochs N] [--checkpoint-interval N]
exocat predict <dataset>
exocat verify <dataset>
```

No command accepts a dataset path. Global flags `--no-tui`, `--json`, `--no-color`, `--ascii` are
accepted before or after the subcommand. `--json` prints one event JSON object per line. Outside an
interactive terminal, or with `--no-tui`, plain fixed-column log lines are printed. `Ctrl+C` stops
softly, saves a checkpoint and `.pt`, and exits with code 130; a second `Ctrl+C` exits immediately.

### TUI

Run `exocat` in an interactive terminal. The start screen shows the logo and commands; typing `/`
starts a slash command input. The interface has a run setup screen, inspect table, training
dashboard (log pane, progress, datasets panel, hardware), done table, error box, previews list and
help overlay. Keys: `ctrl+c`, `ctrl+p` command palette, `ctrl+l` log, `tab` next panel, `ctrl+a`
copy settings, `ctrl+r` reset setup settings / resume on done, `↑↓`, `enter`, `esc`, `?`, `q`. Slash
commands: `/inspect`,
`/train`, `/resume <dataset>`, `/predict <dataset>`, `/verify <dataset>`, `/stop`, `/preview`,
`/help`, `/quit`. Mouse is not supported. All interface text is English.

---

## Commands

| Command | Purpose |
|---|---|
| `exocat` | open the TUI in an interactive terminal |
| `exocat doctor` | check torch, devices, OpenImageIO and the export pin |
| `exocat inspect` | scan datasets in `_work/`: pairs, channels, ranges, norm |
| `exocat train` | train every dataset in `_work/` in alphabetical order |
| `exocat train --only <dataset>` | train a single dataset |
| `exocat resume <dataset>` | continue the newest run of a dataset |
| `exocat predict <dataset>` | run the final model of a dataset on its frames |
| `exocat verify <dataset>` | run full export gates on the final model |

---

## Limitations

* Exported `.pt` files target torch 2.7.1 and host runtimes that support TorchScript archives from
  that version or newer (17.0+); older runtimes are not supported.
* Inference runs on full frames; internal tiling is not implemented in v1. Measured full-frame
  forward peak memory on an Apple Silicon development machine was about 4.5/14.8 GB (S, 2K/4K),
  6.8/22.1 GB (M), 9.9/31.2 GB (L), so large 4K frames with M/L models can exhaust memory.
* The perceptual loss needs VGG16 weights supplied by the user and is off by default; weights are
  not shipped and not embedded in `.pt`. The weights are ImageNet-trained; the user accepts their
  terms.
* Models are exported without custom knobs, upscaling or output clamping; matte clamping is left to
  the host graph.
* Resume allows only epoch count and checkpoint interval changes; changing other settings requires
  a new run.
* Quality threshold never blocks training; it only warns.

---

## Testing

```sh
uv sync
uv sync --project envs/export-torch2.7.1
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
uv run pytest -q -m slow
uv run ruff check .
uv run ruff format --check .
```

Local-only host parity tests live in `tests_nuke/` and are marked `nuke`; they are not part of CI
and require the host application installed. Detailed documentation is in `docs/documentation/` in
the repository.

---

## Compatibility

* Python 3.13 on macOS arm64, Linux x86_64/aarch64 and Windows amd64/arm64.
* Intel macOS is not supported because torch publishes no wheel for the pinned versions.
* Exported `.pt` files are verified under torch 2.7.1 and load in newer TorchScript runtimes.
* Environments are managed by `uv` from lock files (`uv.lock` and `envs/export-torch2.7.1/uv.lock`);
  no dependency is redistributed with the tool.
