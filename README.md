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

* **Automatic dataset discovery:** every folder in `_work/` is a dataset; pairs are recognised by
  the `_in_`, `_gt_` and `_test_` markers and matched by frame number.
* **Scene-linear EXR pipeline:** half or float input EXR frames are read without colour conversion
  or clamping; preview and `predict` result EXRs are also written scene-linear without colour
  conversion or clamping, with per-channel normalisation computed from the dataset.
* **Training:** automatic model and batch selection, resolution stages, checkpoints, resume, OOM
  recovery, optional EMA and optional VGG16 perceptual loss.
* **Multi-GPU hosts:** on machines with several CUDA GPUs, one model runs per GPU with a FIFO queue;
  remaining datasets start as soon as a GPU frees, while single-GPU, CPU and MPS hosts train
  datasets sequentially.
* **Verified export:** the result is a `.pt` model with built-in normalisation; each exported model
  is checked automatically before saving.
* **Terminal interface:** a keyboard-driven TUI with run setup, inspect, training, previews and
  results screens, plus plain log and JSON output for scripted use.
* **Self-contained launchers:** everything is installed inside the unpacked folder under `runtime/`;
  system Python and user cache directories are not modified.

---

## Installation

Download the latest release zip `exocat-1.0.0.zip` from the Releases page, unpack it anywhere and run
the launcher for your operating system:

* macOS (Apple Silicon): `run-macos.command`;
* Linux: `run-linux.sh`;
* Windows: `run-windows.bat`.

The first launch needs internet and installs the required components into `runtime/` inside the
unpacked folder and creates `_work/`. Later launches only check the environments and start in about
a second.

Launcher flags (put them before tool arguments): `--setup` prepares/repairs environments and exits;
`--check` verifies the environments without changing anything; `--offline` forbids network access and
prints a clear message if something is missing; `--help` prints launcher usage.

If macOS blocks a launcher downloaded through a browser (Gatekeeper), right-click the file and
choose Open, or allow it in System Settings > Privacy and Security, or remove the quarantine
attribute:

```sh
xattr -dr com.apple.quarantine exocat-1.0.0
```

If the executable bit is lost after unpacking, run `chmod +x run-macos.command` or `bash
run-macos.command`. On Windows, confirm the SmartScreen prompt if shown.

To update, unpack a new zip over the old folder. `runtime/` and `_work/` are kept and the
environments are updated automatically on the next launch.

---

## Usage

### Data layout

Put each dataset into its own folder inside `_work/`:

```
_work/<dataset>/
  <prefix>_in_<frame>.exr
  <prefix>_gt_<frame>.exr
  <prefix>_test_<frame>.exr   optional
```

Prefix is free; pairing is by frame number. On the first training start the tool creates `input/`
and moves all root EXR files into it (without overwriting existing files; a name collision is an
error), creates `output/` for results and saves `settings.json`. Enabling the cache adds `_cache/`.
Test frames are input-only and do not enter training.

### Configuration

Each dataset has its own settings, selected on the TUI run setup screen:

* the screen lists datasets with status and a settings summary; `↑↓` selects a dataset, `tab`
  moves between the list and the form, `ctrl+a` copies the selected settings to all datasets,
  `ctrl+r` resets the selected dataset to defaults, `enter` starts, `esc` cancels;
* settings load from `_work/<dataset>/settings.json` if present, otherwise from the newest run record,
  otherwise defaults; every edit is saved there immediately and survives quitting/restarting;
  datasets differing from defaults show `*`;
* the form covers epochs, checkpoint interval, model size, batch size, crop size, loss domain,
  symlog b, perceptual loss, EMA, resolution stages, cache, augmentations, seed, device and gpu;
* on machines with several CUDA GPUs, `/selectgpu` chooses which GPUs are enabled (the enabled list
  is remembered in `_work/`); per-dataset `gpu` can be `auto` or a GPU index and is ignored on
  CPU/MPS;
* on machines with several enabled CUDA GPUs, training runs one model per GPU in alphabetical
  queue order: `auto` takes any free enabled GPU, an explicit `gpu` waits for that GPU, and a GPU
  disabled in the global selection fails with a clear error; single-GPU, CPU and MPS hosts run
  datasets sequentially;
* settings are locked while a run is active; resume edits only epoch count, checkpoint interval and
  gpu.

Everything is equivalent on the command line; flags override the settings of every dataset the
command trains and are saved as their current settings:

| Flag | Default | Description |
|---|---|---|
| `--epochs N` | `500` | training epochs |
| `--checkpoint-interval N` | `50` | checkpoint/export/contact-sheet interval in epochs |
| `--metrics-interval N` | `10` | validation metrics/CSV interval in epochs (first and last epoch always) |
| `--model-size auto\|S\|M\|L` | `auto` | model size |
| `--batch-size auto\|1..32` | `auto` | minibatch size (auto selection is capped by dataset pair count) |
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
| `--gpu auto\|N` | `auto` | CUDA GPU index (ignored on CPU/MPS) |
| `--quality-threshold DB` | unset | PSNR warning threshold (does not block) |
| `--residual/--no-residual` | on | residual learning when input/output channel sets match |
| `--channel-class NAME=CLASS` | defaults | override channel class (colour/matte/data) |

Plus `train --only <dataset>`, `--rebuild-cache` on train/resume, and for `resume` only `--epochs`,
`--checkpoint-interval`, `--gpu` and `--rebuild-cache`.

The current settings of each dataset live in `_work/<dataset>/settings.json`; the effective settings
of each run are also written to its run record in `<dataset>/output/` when the run starts.

### Command line

```sh
exocat doctor
exocat inspect
exocat train
exocat train --only <dataset>
exocat resume <dataset> [--epochs N] [--checkpoint-interval N] [--gpu auto|N]
exocat predict <dataset>
exocat verify <dataset>
```

No command accepts a dataset path. Global flags `--no-tui`, `--json`, `--no-color`, `--ascii` are
accepted before or after the subcommand. `--json` prints one event JSON object per line. Outside an
interactive terminal, or with `--no-tui`, plain fixed-column log lines are printed. `Ctrl+C` stops
softly, saves a checkpoint and `.pt`, and exits with code 130; a second `Ctrl+C` exits immediately.

### TUI

Run `exocat` in an interactive terminal. The start screen shows the logo and commands; typing `/`
starts a slash command input. The interface has a run setup screen, GPU selection screen, inspect
table, training dashboard (stacked progress blocks for every GPU on the left; active datasets and
queue on the right), done table, error box, previews list and help overlay. On multi-GPU hosts the
training dashboard shows each active model on its GPU. Keys: `ctrl+c` soft stop (second press hard
exit), `ctrl+p` command palette, `tab` next panel, `ctrl+a` copy settings, `ctrl+r` reset setup
settings / resume on done, `↑↓` select or scroll GPU blocks, `enter`, `esc`, `?`, `q`. Slash
commands: `/inspect`, `/train`, `/resume <dataset>`, `/predict <dataset>`, `/verify <dataset>`,
`/selectgpu`, `/stop`, `/preview`, `/help`, `/quit`. `/stop` and the first `Ctrl+C` stop all active
models, save their checkpoints and `.pt`, and mark queued datasets as not started on DONE. Mouse is
not supported. All interface text is English.

---

## Commands

| Command | Purpose |
|---|---|
| `exocat` | open the TUI in an interactive terminal |
| `exocat doctor` | check the environment and available devices |
| `exocat inspect` | scan datasets in `_work/`: pairs, channels, ranges, norm |
| `exocat train` | train every dataset in `_work/` in alphabetical order; on several CUDA GPUs one model per GPU with a queue, otherwise sequentially |
| `exocat train --only <dataset>` | train a single dataset |
| `exocat resume <dataset>` | continue the newest run of a dataset |
| `exocat predict <dataset>` | run the final model of a dataset on its frames |
| `exocat verify <dataset>` | run full export checks on the final model |

---

## Limitations

* Exported `.pt` files are intended for TorchScript runtimes with libtorch 2.7.1 or newer; older
  runtimes are not supported.
* The perceptual loss needs VGG16 weights supplied by the user and is off by default; weights are
  not shipped and not embedded in `.pt`. In the TUI the option can only be toggled; the weights path
  is set with `--perceptual-weights` or in saved settings.
* Resume allows only epoch count, checkpoint interval and GPU changes; changing other settings
  requires a new run.
* Quality threshold does not block training; it only warns.
* Reproducibility is bit-exact on CPU only; GPU results may vary slightly between runs.

---

## Compatibility

macOS (Apple Silicon), Linux and Windows.
Exported `.pt` files are verified under torch 2.7.1+.
