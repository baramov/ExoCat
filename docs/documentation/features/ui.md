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
  lines. They render the start screen, setup (3 and 20 datasets), resume, GPU selection, inspect,
  training (20 and 3 datasets), done, error, previews and help with fixed cell geometry.
- **Canvas widget** renders styled `rich.text.Text` lines with `no_wrap=True`, using the palette:
  text `#D7D7D7`, muted `#7C7C7C`, border `#3A3A3A`, accent `#58C4DD`, success `#7FD18B`, warning
  `#E6C36A`, error `#F08A8A`. Background stays transparent; `--no-color` disables styling.
- **Screens** are Textual `Screen` subclasses (`StartScreen`, `SetupScreen`, `ResumeScreen`,
  `GpuSelectScreen`, `InspectScreen`, `TrainingScreen`, `DoneScreen`, `ErrorScreen`,
  `PreviewsScreen`, `LogScreen`) plus `ModalScreen` `HelpScreen`. Keys are handled in `CanvasScreen.on_key` and
  dispatched through `ExoCatApp.handle_key`; the app also provides a Textual command palette
  (`Ctrl+P`) with its own provider.
- **Text input** is rendered inside the screens at fixed screen positions (no separate Textual
  `Input` widget on the canvas). Commands start with `/`; at an empty prompt `/` starts input, `q` quits and
  `?` opens help. `Backspace` edits, `Enter` executes slash commands or confirms the current screen.
- **Workers and queue:** training, resume, inspect, verify and predict run in daemon threads and push
  tagged tuples to a `queue.Queue`; a 0.1 s timer drains it on the UI thread, updates `AppState` and
  refreshes canvases. The training log buffer is bounded to 500 events.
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
- Starting validates every non-empty row; training launches in the worker.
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

- Six fixed right-panel rows: header with current index/total, current dataset row, up to two latest
  finished datasets (done/failed, then skipped if fewer than two), counters row for larger lists
  (`done/failed/skipped/queued` icons), hardware line (`device · torch X.Y · amp`). Left panel has
  epoch block progress, step/ETA, loss sparkline and first→last loss, PSNR/baseline/delta, speed and
  stage, memory and batch/crop.
- `Ctrl+C` first press sets the stop event and exits 130 after the checkpoint is saved; second press
  calls `os._exit(130)`. `Ctrl+L` focuses log; up/down scroll it. `/stop` stops without exiting.
- On completion the done screen shows rows in a six-row window, range line, selected path and resume
  hint; `Ctrl+R` opens resume for the selected/last dataset; `q` quits.
- Previews screen lists the latest `previews_<ts>/` and `contact_sheets_<ts>/` folders recorded in the
  run record; `Enter` opens the selected file with the platform opener (`open`, `xdg-open`,
  `os.startfile`).
- Verify and predict emit their log events into a bordered `LogScreen`; the help overlay shows the
  key/command table; `Esc` closes it.

## Plain and JSON output

`PlainReporter` prints fixed-column log lines at terminal width (or 88 outside terminals), colors
tags only on TTY unless `--no-color`. `--json` prints one event JSON object per line including
progress events. The CLI prints a final `summary` log line (`N done, N failed, N skipped, N stopped`)
and a `failed/skipped <dataset>: <reason>` line for each non-done result.
