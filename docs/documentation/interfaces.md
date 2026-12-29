# Interfaces

This document is the contract reference for the CLI, settings/flags, event stream, TUI commands and the exported model. ExoCat is standalone and does not import or require Nuke; the `.pt` contract is a generic TorchScript single-input/single-output model compatible with `CatFileCreator` in Nuke 17.0+.

## Command line

Entry point: `exocat = exocat.cli:main` ([`cli.py`](../../src/exocat/cli.py)). No command takes a dataset path; all datasets are resolved under `_work/` in the current working directory.

| Command | Purpose | Exit code |
|---|---|---|
| `exocat` | Open the TUI in an interactive terminal; outside a terminal, with `--no-tui` or with `--json`, prints a hint and exits. | 0 |
| `exocat doctor` | Report exocat/Python, torch/device, OpenImageIO/OCIO, export pin and dataset count. | 0 if export pin matches `2.7.1`, else 1 |
| `exocat inspect` | Scan all datasets in `_work/` without moving files; print pairs/channels/ranges/norm and notes. | 0 |
| `exocat train` | Train every non-empty dataset in alphabetical order, then print a summary. On hosts with two or more available CUDA GPUs, one model per enabled GPU is scheduled with a FIFO queue; otherwise training runs sequentially. | 0, 1 if any failed, 130 if stopped or queue cleared by soft stop; 1 takes precedence over 130 if both apply |
| `exocat train --only <dataset>` | Train a single dataset. | same as `train` |
| `exocat resume <dataset>` | Continue the newest run of a dataset from its highest checkpoint. | same as `train` |
| `exocat resume --all` | Continue every dataset with a run record and checkpoint, using per-record defaults and common overrides; datasets without a record/checkpoint are skipped. | same as `train` |
| `exocat predict <dataset>` | Run the final model of the newest run on test frames (or input frames if no tests) and write EXR results. | 0 / 1 |
| `exocat verify <dataset>` | Run all export gates on the final model of the newest run. | 0 / 1 |

When `exocat` is invoked directly, global flags are accepted before or after the subcommand: `--no-tui`, `--json`, `--no-color`, `--ascii`. `--version` is accepted before the subcommand and prints `exocat <version>`. The launchers parse leading `--*` arguments themselves and reject unknown ones with exit code 2, so arguments passed through a launcher must start with the subcommand; `--version` and global flags before the subcommand cannot be passed through a launcher.

`--json` writes one JSON object per event line (including progress events). Without a TTY the plain reporter is used. `--no-color` disables ANSI coloring; color is otherwise enabled only when stdout is a TTY. There is no `--color` flag.

### Training flags

All setting fields in [data-model.md](data-model.md#settings) have matching flags on `train`: `--epochs`, `--checkpoint-interval`, `--metrics-interval`, `--model-size`, `--batch-size`, `--crop-size`, `--loss-domain`, `--symlog-b`, `--perceptual-loss/--no-perceptual-loss`, `--perceptual-weights`, `--ema/--no-ema`, `--resolution-stages/--no-resolution-stages`, `--cache/--no-cache`, `--augmentations/--no-augmentations`, `--seed`, `--device`, `--gpu auto|N`, `--quality-threshold`, `--residual/--no-residual`, and repeatable `--channel-class NAME=CLASS`. Also `--only DATASET` and `--rebuild-cache`.

`--perceptual-loss` uses `vgg/vgg16-397923af.pth` in the working folder when `--perceptual-weights` is not set; if the weights file is missing, a warning is printed and the dataset trains without perceptual loss. Explicit CLI flags override the corresponding fields for every dataset trained by the command; training writes the resulting settings to `settings.json`. `resume` accepts only `--epochs`, `--checkpoint-interval`, `--gpu auto|N`, `--rebuild-cache`, `--all`; any other setting is locked by the run record. Without flags, `resume --all` uses each run record's `checkpoint_interval` and `gpu` and sets `epochs` to `max(record.settings.epochs, current_epoch + 1)`; explicit flags apply to every selected dataset and use the multi-GPU queue when available. `gpu` is accepted and ignored when the effective device is CPU or MPS.

### Exit codes and signals

- `0`: success.
- `1`: configuration/data/export/verification failure, including any failed dataset in a multi-run.
- `130`: soft stop requested by the first `Ctrl+C` (checkpoint and `.pt` are saved). A second `Ctrl+C` exits immediately with 130.
- Argparse usage errors exit with 2.

### Plain output

`PlainReporter` ([`ui/plain.py`](../../src/exocat/ui/plain.py)) prints events with fixed columns (see [data-model.md](data-model.md#events)). Progress events are suppressed in plain text and included in JSON mode. ANSI color is used only when stdout is a TTY and `--no-color` is absent.

## Event stream

All events live in [`events.py`](../../src/exocat/events.py). Core functions accept an `emit(event)` callback; the plain reporter and TUI subscribe to it. Main event types:

| Type | Tag | Key fields |
|---|---|---|
| `dataset_scanned` | `scan` | `dataset`, `pairs`, `tests`, `width`, `height`, `dtype` |
| `input_moved` | `input` | `dataset`, `count` |
| `channels_reported` | `channels` | `dataset`, `channels_in`, `channels_out`, `norm_in`, `norm_out` |
| `model_selected` | `model` | `dataset`, `size`, `residual`, `batch`, `crop` |
| `training_config` | `loss` | `dataset`, `loss_domain`, `l1`, `l2`, `lr`, `amp` |
| `checkpoint_saved` | `ckpt` | `dataset`, `epoch`, `model_name`, `path`, optional `gpu` |
| `job_started` | `sched` | `dataset`, `gpu` physical index for scheduled jobs |
| `run_started` | `run` | `dataset`, `suffix`, `resumed`, optional `gpu` |
| `progress` | `train` | `dataset`, `epoch`, `total_epochs`, `step`, `total_steps`, `loss`, `psnr`, `baseline_psnr`, `delta`, `lr`, `speed`, `eta`, `stage`, `stage_count`, `stage_label`, `batch`, `crop`, `memory_used_gb`, `memory_total_gb`, optional `gpu` |
| `epoch_finished` | `train` | same fields plus `l1`, `l2`, `dice`, `perceptual`, `elapsed`, optional `gpu` |
| `preview_saved` | `preview` | `dataset`, `epoch`, `paths`, optional `gpu` |
| `warning` | `warn` | `dataset`, `message` (`level="warn"`) |
| `error_event` | `error` | `dataset`, `message`, `hint` (`level="error"`) |
| `run_finished` | `done` | `dataset`, `status`, `reason`, `final_model`, `epochs_completed`, `elapsed`, `psnr`, `baseline_psnr`, `delta`, optional `gpu` |
| `log` | arbitrary | free-form `message` |

`format_log_lines(event, width=...)` returns the physical log lines; the TUI passes the pane width, the plain reporter passes terminal width, and the training log file uses width 88.

## TUI interface

Implemented in [`ui/tui/app.py`](../../src/exocat/ui/tui/app.py) with pure renderers in [`ui/tui/widgets.py`](../../src/exocat/ui/tui/widgets.py); layouts are verified at fixed column widths.

- **Layout:** start screen with logo, menu and idle line; SETUP; dataset picker; RESUME; SELECT GPU; INSPECT; TRAINING with per-GPU progress blocks on the left and active/queue dataset panel on the right (no log pane, footer retained); DONE; error box; PREVIEWS; PREDICT/VERIFY shared log screen.
- **Width:** full layout is designed at 92 columns; narrower terminals drop table columns (SETUP: `SIZE`, `TEST`, `MODEL`; INSPECT: `SIZE`, `TEST`, `DTYPE`); screens are verified to fit 80, 92 and 120 columns without overflow.
- **Keys:** the main screen is a menu (`Inspect`, `Train`, `Resume`, `Predict`, `Verify`, `Select GPU`, `Previews`, `Quit`) driven by `↑↓` and `Enter`; the active item uses `▸` and an accent label. On SETUP, `Tab` moves between the dataset list and the form; `Ctrl+D` copies the selected dataset settings to all datasets; `Ctrl+R` resets the selected SETUP row to defaults and opens RESUME on DONE. `↑↓` navigate lists or scroll GPU blocks on TRAINING; `Enter` confirms/starts; `Esc` cancels/backs; `q` quits on non-training screens and is ignored while training is active. In multi-select dataset pickers, `Space` toggles one available row and `Ctrl+A` selects/deselects all available rows; PREVIEWS uses the same picker in single-selection mode. The footer of each screen lists the controls available there. `Ctrl+C` during training is the only TUI soft-stop key (it stops active models without exiting) and is ignored outside training.
- **GPU selection screen:** lists CUDA GPU index, name and memory with enabled/disabled state; `↑↓` select, `Space` toggles (the last enabled GPU stays enabled), `Enter`/`Esc` save the enabled list to `_work/.exocat.json` and return. Without CUDA GPUs the screen shows `no CUDA GPUs detected — selection unavailable`.
- **Run setup form fields (in navigation order):** `epochs`, `model size`, `perceptual loss`, `checkpoint every`, `batch size`, `EMA`, `crop size`, `loss domain`, `resolution stages`, `seed`, `symlog b`, `cache`, `augmentations`, `device`, `gpu`. `↑↓` always select a dataset (also while the form is focused); `Tab` moves between the list and the form; in the form `←→` select a field and `Space`/`+`/`-` cycle, toggle or step the value; digits edit numeric values and `.` is accepted for `symlog b`; `crop size` steps through `32, 64, 128, 256, 512, 1024`; `gpu` cycles through `auto` and detected CUDA GPU indices (or only `auto` when the field is unavailable on machines with one or no CUDA GPU); `Ctrl+D` copies selected settings to all rows; `Ctrl+R` resets the selected row to defaults; settings are saved to `_work/<dataset>/settings.json` immediately on each change, so they persist across restarts (rows differing from defaults show `*`); settings are locked while a run is active.
- **Dataset picker:** shared by `Resume`, `Predict`, `Verify` and `Previews`. For the first three `↑↓` moves, `Space` toggles an available row, `Ctrl+A` toggles all available rows, `Enter` continues, `Esc` goes back; unavailable datasets stay visible with a reason (`no run record`, `no checkpoint`, `no final model`). PREVIEWS is single-selection (`↑↓` moves, `Enter` opens the highlighted available dataset, `Esc` back) with reasons `no run record` or `no previews`.
- **Resume form:** only `epochs`, `checkpoint every` and `gpu` are editable; other settings are shown in the locked summary from the run record. `↑↓` switches fields; `←→` changes epochs/interval or cycles GPU choices; `Space`/`+`/`-` also cycle GPU; digits edit epochs/interval. With multiple selected datasets, unedited fields keep each run record's own values (shown as `from run record` when equal and `per dataset` when different); editing a field applies that value to all selected datasets.
- **Predict/Verify logs:** all selected datasets run sequentially into one shared `LogScreen` with dataset-prefixed events.
- **CLI resume:** `exocat resume <dataset>` resumes one run; `exocat resume --all` discovers every dataset with a run record and checkpoint, uses each record's defaults, applies common `--epochs`/`--checkpoint-interval`/`--gpu` overrides, and uses the multi-GPU queue when available. Datasets without a run record or checkpoint are reported as skipped.

## Model export contract (`.pt`)

The exported file is produced by `torch.jit.script` (not `trace`) under torch 2.7.1 in the export environment. The wrapper is a top-level `nn.Module` containing the U-Net as an attribute; it uses only standard modules, buffers and operations.

- Input: one tensor `1 x Cin x H x W`, any `H`/`W`; float32 or float16; CPU or GPU/MPS.
- Output: one tensor `1 x Cout x H x W`, same spatial size, same dtype as input, same device.
- `forward()`: multiplies by `norm_in`, pads bottom/right with replicate padding to a multiple of `frame_multiple` (16/32/64 for `S`/`M`/`L`), runs the U-Net, crops back, optionally adds residual-normalized input mapped by `residual_map`, divides by `norm_out`, casts to `input.dtype`.
- No input/output clamp; no symlog or loss code in `forward()`.
- Wrong tensor rank or wrong `Cin` raises an error.
- Attributes are created in `__init__`; tensors created in `forward()` inherit dtype/device from the input via buffered tensors. `eval()` is set before scripting.
- Export is JSON-metadata driven (`model`, `export_prefix`) and includes a light check: script compiles, file loads, output shape/dtype match, output is finite and `max|delta| <= 1e-4` on one deterministic crop.

## Export verification gates (`exocat verify`)

| Gate | Checks |
|---|---|
| Parity | At least 20 real crops from the dataset plus one full frame; eager vs scripted fp32 on CPU; `max|delta| <= 1e-4`. |
| Device/dtype matrix | CPU fp32; GPU/MPS fp32 and fp16 when available; no exceptions, output dtype equals input dtype; fp16 deviation vs fp32 reported separately. Skipped with reason when no GPU/MPS exists. |
| Size matrix | Odd `37x53`, a multiple of `2^depth` (`frame_multiple x 2*frame_multiple`), very small `1x1`, `2x3`, `3x5`, 2K `2048x1080`, 4K `3840x2160`; reports time and peak memory; failure on exception/shape mismatch. |
| Contract | Batch 1 input yields batch 1 output with exact `Cin`/`Cout`; wrong channel count is rejected. |

`--skip-size-matrix` exists only in the internal export subprocess; the product CLI `verify` always runs the full matrix. `verify` requires the final `.pt` and matching checkpoint JSON/safetensors; old `.pt` files whose checkpoint was pruned are not verifiable. `predict` and Nuke use the `.pt` directly without checkpoint metadata.

## Scripting entry points

- `python -m exocat.cli ...` is equivalent to `exocat ...`.
- `python -m exocat.export.torchscript export|verify|pin ...` runs inside the export environment.
