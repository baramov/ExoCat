# ADR-0005: Event Stream, Pure TUI Renderers and Worker Queue

## Status

Accepted.

## Context

TUI layouts are column-verified at 92 columns. Recreating exact borders, table column positions,
ellipsis rules, channel wrapping and compact modes with generic widgets is error-prone, while
interactive Textual widgets are still needed for navigation, forms, key handling and async updates.
The core must not depend on the interface.

## Decision

- Core emits typed events through a callback; plain and JSON reporters and the TUI subscribe. Log
  line formatting (`format_log_lines`) is shared by plain output, TUI panes and training log files.
- Pure rendering functions in `ui/tui/widgets.py` accept state dataclasses and width and return
  exact text lines; tests embed expected screen lines and assert equality at 92 columns and fit at
  80/92/120, plus compact column drops and `--ascii` glyph replacement.
- The Textual app renders those lines through a single focusable `Canvas` widget using Rich `Text`
  with no-wrap; styling is applied by `style_lines` using the defined palette, disabled by
  `--no-color`. Terminal background stays transparent.
- Each flow is a Textual `Screen` (Canvas screens only; no help modal or command palette); key
  dispatch lives in the app state machine for menu, list/form navigation and digit/arrow editing.
  There is no text input or slash-command layer in the TUI.
- Training/inspect/verify/predict run in worker threads and push tagged tuples to a `queue.Queue`;
  a 0.1 s timer drains the queue and refreshes the UI (≤10 redraws/s), keeping the event log bounded
  at 500 events.
- Textual's built-in command palette is disabled (`ENABLE_COMMAND_PALETTE = False`) and `Ctrl+P` is
  not bound, so no default palette can break the ExoCat design.

## Consequences

- Mockup correctness is directly testable without a terminal or screenshot comparison.
- Some Textual widgets (DataTable, Input, RichLog, ProgressBar, Sparkline) are not used for layout;
  Textual is still the screen/runtime/key infrastructure and tests use `App.run_test`.
- Screen edits are persisted immediately to `_work/<dataset>/settings.json` and not discarded on
  screen leave or app quit; `Ctrl+R` on the setup screen resets the selected dataset to defaults.
  Run records still store effective settings for each run, and resume keeps the persisted settings
  in sync for epochs and checkpoint interval.
