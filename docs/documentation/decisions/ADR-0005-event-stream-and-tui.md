# ADR-0005: Event Stream, Pure TUI Renderers and Worker Queue

## Status

Accepted.

## Context

The TUI mockups are machine-generated and column-verified at 92 columns. Recreating exact borders,
table column positions, ellipsis rules, channel wrapping and compact modes with generic widgets is
error-prone, while interactive Textual widgets are still needed for navigation, forms, key handling,
command palette and async updates. The core must not depend on the interface.

## Decision

- Core emits typed events through a callback; plain and JSON reporters and the TUI subscribe. Log
  line formatting (`format_log_lines`) is shared by plain output, TUI panes and training log files.
- Pure rendering functions in `ui/tui/widgets.py` accept state dataclasses and width and return
  exact text lines; tests embed the approved mockup lines and assert equality at 92 columns and fit
  at 80/92/120, plus compact column drops and `--ascii` glyph replacement.
- The Textual app renders those lines through a single focusable `Canvas` widget using Rich `Text`
  with no-wrap; styling is applied by `style_lines` using the approved palette, disabled by
  `--no-color`. Terminal background stays transparent.
- Each flow is a Textual `Screen` (`ModalScreen` for help); key dispatch lives in
  the app state machine for list/form navigation, digit/arrow editing, slash commands and palette.
- Training/inspect/verify/predict run in worker threads and push tagged tuples to a `queue.Queue`;
  a 0.1 s timer drains the queue and refreshes the UI (≤10 redraws/s), keeping the event log bounded
  at 500 events.
- The command palette uses Textual's built-in provider mechanism with ExoCat commands.

## Consequences

- Mockup correctness is directly testable without a terminal or screenshot comparison.
- Some Textual widgets (DataTable, Input, RichLog, ProgressBar, Sparkline) are not used for layout;
  Textual is still the screen/runtime/palette/key infrastructure and tests use `App.run_test`.
- Screen edits are persisted immediately to `_work/<dataset>/settings.json` and never discarded on
  screen leave or app quit; `Ctrl+R` on the setup screen resets the selected dataset to defaults.
  Run records still store effective settings for each run, and resume keeps the persisted settings
  in sync for epochs and checkpoint interval. (Revised after user feedback replacing session-only
  settings and the quit confirmation.)
