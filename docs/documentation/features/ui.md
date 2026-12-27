# Feature: Terminal Interface

Purpose: provide an interactive terminal UI and script-friendly plain/JSON output over the same
core event stream and training worker.

Related code: [`ui/tui/app.py`](../../../src/exocat/ui/tui/app.py),
[`ui/tui/widgets.py`](../../../src/exocat/ui/tui/widgets.py),
[`ui/plain.py`](../../../src/exocat/ui/plain.py),
[`ui/theme.py`](../../../src/exocat/ui/theme.py),
[`ui/logo.py`](../../../src/exocat/ui/logo.py).

## Structure

- **Pure renderers** in `widgets.py` take state dataclasses and a width and return exact plain-text
  lines. They render the start menu, setup (3 and 20 datasets), dataset picker, resume (single and
  multiple datasets), GPU selection, inspect, training (20 and 3 datasets), done, error, previews
  and verify/predict logs with fixed cell geometry.
- **Canvas widget** renders styled `rich.text.Text` lines with `no_wrap=True`, using the palette:
  text `#D7D7D7`, muted `#7C7C7C`, border `#3A3A3A`, accent `#58C4DD`, success `#7FD18B`, warning
  `#E6C36A`, error `#F08A8A`. Background stays transparent; `--no-color` disables styling.
- **Screens** are Textual `Screen` subclasses (`StartScreen`, `SetupScreen`, `DatasetPickerScreen`,
  `ResumeScreen`, `GpuSelectScreen`, `InspectScreen`, `TrainingScreen`, `DoneScreen`,
  `ErrorScreen`, `PreviewsScreen`, `LogScreen`). Keys are handled in `CanvasScreen.on_key` and
  dispatched through `ExoCatApp.handle_key`. The built-in Textual command palette is disabled
  (`ENABLE_COMMAND_PALETTE = False`) and `Ctrl+P` is not bound, so no palette or help overlay can
  appear.
- **Main menu:** the start screen renders a keyboard menu (`Inspect`, `Train`, `Resume`, `Predict`,
  `Verify`, `Select GPU`, `Previews`, `Quit`) with `↑↓`/`Enter`; the active row highlights `▸` and
  the item label in the accent colour, while its description stays text-coloured.
- **No text input:** the TUI has no slash commands, input line or `HelpScreen`; every screen's
  footer lists all controls available there, and `q` quits from any screen.
- **Dataset pickers:** `Resume`, `Predict`, `Verify` and `Previews` share `DatasetPickerScreen` with
  per-row availability reasons (`no run record`, `no checkpoint`, `no final model`, `no previews`).
  The first three are multi-select (`space` toggles, `ctrl+a` toggle-all, `Enter` launches);
  `Previews` is single-select (`Enter` opens the highlighted available dataset). Predict keeps the
  input-frame fallback when no test frames exist. SETUP uses `ctrl+d` to copy settings so `ctrl+a`
  is free for pickers.
- **Workers and queue:** training runs through multi-job state with per-GPU progress blocks: on
  multi-CUDA hosts the TUI uses `ScheduledRunner` worker processes in a daemon thread, otherwise a
  local sequential daemon thread calls `train_dataset`/`resume_dataset`. Events and sentinels enter a
  `queue.Queue`; a 0.1 s timer drains it on the UI thread, updates `AppState` and refreshes canvases.
  TRAINING has no log pane.
- **Logo:** an ASCII-art EXOCAT wordmark in shadow style with the cat at the right; `--ascii`,
  `TERM=dumb`, or terminals narrower than 64 cells fall back to a plain `EXOCAT` text screen. The
  idle line shows mode, device, torch major.minor and dataset count.

## Responsive layout

- The primary layout is 92 columns. Every screen fits 80, 92 and 120 columns; table column widths
  are padded with display cell widths (wide characters cannot shift columns).
- Narrow mode drops table columns in order: `SIZE`, `TEST`, `MODEL`, `DTYPE` (setup has no DTYPE;
  inspect has no MODEL).
- Lists show at most six rows with a right-aligned window range `a–b of n` (ASCII `-` in ascii
  mode); the selected setup/done row stays inside the window.
- Long dataset names use middle ellipsis, phrases/reasons tail ellipsis, channel lists show up to four
  names plus `+N`; paths wrap without truncation; log channel lists wrap with a hanging indent at
  the names column.

## Run setup and resume

- Setup rows are built from datasets in `_work/`: settings load from `_work/<dataset>/settings.json`
  if present, else from the newest run record, else defaults; status is `empty`, `new exr`, `ready`,
  `done` or `failed`; pairs/test/size come from a fast file-header summary without full decode.
- Edits are persisted to `_work/<dataset>/settings.json` atomically on every change, so they survive
  leaving the screen, quitting and restarting the app; rows whose settings differ from defaults are
  marked `*`. `Ctrl+D` deep-copies the selected row settings to all rows; `Ctrl+R` resets the
  selected row to defaults and persists them. Training start also saves the chosen settings for each
  trained dataset, and resume updates the persisted epochs/interval.
- Starting validates every non-empty row; `begin_training` builds GPU blocks (one per enabled CUDA
  GPU on multi-GPU hosts, or one device block for CPU/MPS/single GPU) and dataset rows (queued or
  skipped/empty), then starts the scheduled worker processes or the local sequential thread.
- The SETUP form includes `device` and `gpu` (`auto` or detected CUDA GPU index); the GPU value is
  ignored on CPU/MPS.
- `resume` loads the newest run record and checkpoint, shows old epochs as `(was N)`, allows editing
  only epochs, checkpoint interval and GPU, and validates the new target against the checkpoint
  epoch. Multi-dataset resume defaults each row to its run record values, applies edited fields to
  all selected datasets, and uses the same scheduled queue as training on multi-CUDA hosts.
- The main-menu `Select GPU` item opens the GPU selection screen whenever at least one CUDA GPU is
  available (including a single-GPU host); with no CUDA GPUs it reports `no GPU selection available`.
  The screen lists GPU index, name and
  memory, toggles with `space`, refuses to disable the last enabled GPU, and saves on `enter`/`esc`
  to `_work/.exocat.json`. Saved enabled GPUs are intersected with currently available GPUs on
  load; an empty intersection enables all available GPUs.
- Quitting is immediate; there are no unsaved settings to confirm because every edit is on disk.

## Training dashboard and keys

- TRAINING has no log pane. Body split at 92 columns: left content 58 cells, right content 27 cells,
  separator ` │ `. **Left** has vertically stacked 6-line progress blocks for enabled GPUs (or one
  block for `mps`/`cpu`/single device), separated by a horizontal `─` line. Each block has a header
  with GPU id/name and assigned dataset or `idle`, fixed-column epoch bar/progress/percent,
  step/ETA/memory, loss sparkline with first→last loss, PSNR/baseline/delta, and
  speed/`stg`/batch/crop. There is no compact mode: when blocks do not fit vertically, a scrollable
  window shows the GPU range in the title and `↑↓` scrolls; the footer always advertises `↑↓ scroll`.
- **Right** panel: `ACTIVE` rows (glyph, middle-ellipsis dataset, GPU label, progress detail), then
  `QUEUE` rows for remaining datasets (with `+N more` when truncated), and a bottom counters line
  (`done/failed/skipped/queued` icons) with no extra leading cell.
- The footer stays fixed at the bottom. `Ctrl+C` during training is the only soft-stop control: it
  saves checkpoints/`.pt`, clears the pending queue, and switches to DONE without exiting; outside
  training it is ignored. `q` quits from any non-training screen. Pending datasets appear as skipped
  `not started (stopped)` on DONE.
- On completion the done screen aggregates all models: rows in a six-row window, range line, selected
  path and resume hint; statuses include done, failed, skipped, stopped (note `stopped`) and queued
  cleared jobs (`skipped: not started (stopped)`). `Ctrl+R` opens resume for the selected dataset;
  `Esc` goes back and `q` quits.
- The main-menu `Previews` item opens the single-selection dataset picker with per-row availability
  (`no run record`, `no previews`); the previews screen lists the latest `previews_<ts>/` and
  `contact_sheets_<ts>/` folders recorded in the run record; `Enter` opens the selected file with the
  platform opener (`open`, `xdg-open`, `os.startfile`), `Esc` goes back and `q` quits.
- Verify and predict run every selected dataset sequentially and emit their events into one shared
  bordered `LogScreen` (dataset-prefixed when several are selected); `Esc` closes it and `q` quits.
- Resume of several selected datasets opens the RESUME form with per-record defaults and optional
  common `epochs`/`checkpoint interval`/`gpu` overrides; on multi-CUDA hosts it uses the same
  `ScheduledRunner` queue as training.

## Plain and JSON output

`PlainReporter` prints fixed-column log lines at terminal width (or 88 outside terminals), colors
tags only on TTY unless `--no-color`. `--json` prints one event JSON object per line including
progress events. The CLI prints a final `summary` log line (`N done, N failed, N skipped, N stopped`)
and a `failed/skipped <dataset>: <reason>` line for each non-done result.
