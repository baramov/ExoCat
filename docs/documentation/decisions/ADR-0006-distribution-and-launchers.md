# ADR-0006: Distribution Layout and Isolated Launchers

## Status

Accepted.

## Context

Users unpack a zip and double-click/shell-run a launcher with no Python or uv preinstalled. Nothing
may be written to system Python or user cache directories. Developers instead clone the repository
and use `uv sync`. Lock files are the single source of versions.

## Decision

- Release zip `exocat-<version>.zip` ships sources (`src/exocat/`), `pyproject.toml`, `uv.lock`,
  `.python-version`, `envs/export-torch2.7.1/`, three launchers, README, LICENSE, NOTICE. Tests,
  `tests_nuke/`, `docs/`, `_hangoff/` and `.git` are not shipped.
- Launchers (`run-macos.command`, `run-linux.sh`, `run-windows.bat`) perform: root detection,
  platform/arch checks, download official uv binary into `runtime/uv` if missing, `uv python install
  3.13` into `runtime/python`, `uv sync --frozen --no-dev` for main into `runtime/main` and export into
  `runtime/export`, create `_work/`, then `exec` `uv run --no-sync exocat "$@"`.
- All uv state is redirected with `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`,
  `UV_PROJECT_ENVIRONMENT`; default `UV_PYTHON_PREFERENCE=only-managed` keeps Python inside `runtime`.
- Launcher flags `--setup` (prepare and exit), `--check` (verify locks/imports/pin/_work without
  modifying), `--offline` (forbid network, clear messages for missing pieces).
- macOS launcher rejects Intel with a clear Apple Silicon message. No code signing/notarization;
  README documents Gatekeeper workarounds.

## Consequences

- Updating by unpacking a new zip over the old folder preserves `runtime/` and `_work/`; frozen sync
  repairs environments against the new locks.
- First run needs internet and downloads uv, Python and dependencies; later runs spend about a
  second in frozen sync/check.
- POSIX launcher flow is unit-tested with fake uv/uname; real Linux/Windows first-run validation is
  an open item in [open-questions.md](../open-questions.md).
