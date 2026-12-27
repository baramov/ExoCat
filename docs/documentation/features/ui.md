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
  multiple datasets), GPU selection, inspect, training (20 and 3 datasets), done, error, previews,
  commands and help with fixed cell geometry.
- **Canvas widget** renders styled `rich.text.Text` lines with `no_wrap=True`, using the palette:
  text `#D7D7D7`, muted `#7C7C7C`, border `#3A3A3A`, accent `#58C4DD`, success `#7FD18B`, warning
  `#E6C36A`, error `#F08A8A`. Background stays transparent; `--no-color` disables styling.
- **Screens** are Textual `Screen` subclasses (`StartScreen`, `SetupScreen`, `DatasetPickerScreen`,
  `ResumeScreen`, `GpuSelectScreen`, `InspectScreen`, `TrainingScreen`, `DoneScreen`,
  `ErrorScreen`, `PreviewsScreen`, `LogScreen`, `CommandPalette`) plus `ModalScreen` `HelpScreen`.
  Keys are handled in `CanvasScreen.on_key` and dispatched through `ExoCatApp.handle_key`; the
  built-in Textual command palette is disabled and `Ctrl+P` opens the custom `CommandPalette` canvas
  screen rendered by `render_commands` in the ExoCat design (search query, list, arrows, enter, esc).
- **Main menu:** the start screen renders a keyboard menu (`Inspect`, `Train`, `Resume`, `Predict`,
  `Verify`, `Select GPU`, `Previews`, `Help`, `Quit`) with `↑↓`/`Enter` and keeps slash command
  input as an optional accelerator (`/` starts the input line).
- **Text input** is rendered inside the screens at fixed screen positions (no separate Textual
  `Input` widget on the canvas). Commands start with `/`; at an empty prompt `/` starts input, `q` quits and
  `?` opens help. `Backspace` edits, `Enter` executes slash commands or confirms the current screen.
- **Dataset pickers:** `Resume`, `Predict` and `Verify` share `DatasetPickerScreen` with per-row
  availability reasons (`no run record`, `no checkpoint`, `no final model`), `space` toggling,
  `ctrl+a` toggle-all and `Enter` launching the next step. Predict keeps the input-frame fallback
  when no test frames exist. SETUP uses `ctrl+d` to copy settings so `ctrl+a` is free for pickers.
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
  marked `*`. `Ctrl+A` deep-copies the selected row settings to all rows; `Ctrl+R` resets the
  selected row to defaults and persists them. Training start also saves the chosen settings for each
  trained dataset, and resume updates the persisted epochs/interval.
- Starting validates every non-empty row; `begin_training` builds GPU blocks (one per enabled CUDA
  GPU on multi-GPU hosts, or one device block for CPU/MPS/single GPU) and dataset rows (queued or
  skipped/empty), then starts the scheduled worker processes or the local sequential thread.
- The SETUP form includes `device` and `gpu` (`auto` or detected CUDA GPU index); the GPU value is
  ignored on CPU/MPS.
- `resume` loads the newest run record and checkpoint, shows old epochs as `(was N)`, allows editing
  only epochs, checkpoint interval and GPU, and validates the new target against the checkpoint
  epoch.
- `/selectgpu` opens the GPU selection screen only when more than one CUDA GPU exists; otherwise it
  reports `no GPU selection available`. The screen lists GPU index, name and memory, toggles with
  `space`, refuses to disable the last enabled GPU, and saves on `enter`/`esc` to
  `_work/.exocat.json`. Saved enabled GPUs are intersected with currently available GPUs on load;
  an empty intersection enables all available GPUs.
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
- The input line and footer stay fixed for slash commands. `/stop` or `Ctrl+C` soft-stops all active
  models (checkpoints/`.pt` saved), clears the pending queue, and switches to DONE; the program stays
  open. `Ctrl+C` during training behaves like `/stop` without exiting and is ignored outside training;
  exit with `q` or `/quit`. Pending datasets appear as skipped `not started (stopped)` on DONE.
- On completion the done screen aggregates all models: rows in a six-row window, range line, selected
  path and resume hint; statuses include done, failed, skipped, stopped (note `stopped`) and queued
  cleared jobs (`skipped: not started (stopped)`). `Ctrl+R` opens resume for the selected/last
  dataset; `q` quits.
- Previews screen lists the latest `previews_<ts>/` and `contact_sheets_<ts>/` folders recorded in the
  run record; `Enter` opens the selected file with the platform opener (`open`, `xdg-open`,
  `os.startfile`).
- Verify and predict run every selected dataset sequentially and emit their events into one shared
  bordered `LogScreen` (dataset-prefixed when several are selected); the help overlay shows the
  key/command table; `Esc` closes it.
- Resume of several selected datasets opens the RESUME form with per-record defaults and optional
  common `epochs`/`checkpoint interval`/`gpu` overrides; on multi-CUDA hosts it uses the same
  `ScheduledRunner` queue as training.

## Plain and JSON output

`PlainReporter` prints fixed-column log lines at terminal width (or 88 outside terminals), colors
tags only on TTY unless `--no-color`. `--json` prints one event JSON object per line including
progress events. The CLI prints a final `summary` log line (`N done, N failed, N skipped, N stopped`)
and a `failed/skipped <dataset>: <reason>` line for each non-done result.
