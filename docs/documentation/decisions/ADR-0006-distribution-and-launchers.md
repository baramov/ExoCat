# ADR-0006: Distribution Layout and Isolated Launchers

## Status

Accepted.

## Context

Users extract a zip and run a launcher with no Python or uv preinstalled. Nothing may be written to system Python or user cache directories. Developers instead clone the repository and use `uv sync`. Lock files are the single source of versions.

## Decision

- Release zip `exocat-<version>.zip` ships sources (`src/exocat/`), `pyproject.toml`, `uv.lock`, `.python-version`, `envs/export-torch2.7.1/`, three launchers, README, LICENSE, NOTICE, the empty `vgg/` folder with its placeholder note and the English and Russian user guides under `docs/guide/`. Tests, technical documentation and VCS metadata are not shipped.
- Launchers (`run-macos.command`, `run-linux.sh`, `run-windows.bat`) perform: root detection, platform/arch checks, readiness check (uv, `uv sync --check --frozen`, import checks); when the environment is missing or incomplete and no consent flag is passed, show install location, estimated download and disk sizes, free space, check free space, ask `Install now? [Y/N]` with a single keypress, then download official uv binary into `runtime/uv` if missing, `uv python install 3.13` into `runtime/python`, `uv sync --frozen --no-dev` for main into `runtime/main` and export into `runtime/export`, verify readiness, `uv cache clean`, create `_work/`, then `exec` `uv run --no-sync exocat "$@"`.
- All uv state is redirected with `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `UV_PROJECT_ENVIRONMENT`; default `UV_PYTHON_PREFERENCE=only-managed` keeps Python inside `runtime`; `runtime/cache` is cleared after every successful install or repair so it does not accumulate across updates.
- Launcher flags `--setup` (prepare and exit without prompt), `--yes` (consent without prompt, install if needed and launch), `--check` (verify locks/imports/pin/_work without modifying), `--offline` (forbid network, clear messages for missing pieces, no prompt). Declining the prompt exits with code 0; insufficient space and non-interactive sessions without consent exit with code 1.
- macOS launcher rejects Intel with a clear Apple Silicon message. No code signing/notarization; README documents Gatekeeper workarounds.

## Consequences

- Updating by extracting a new zip over the old folder preserves `runtime/` and `_work/`; frozen sync repairs environments against the new locks.
- First run needs internet, user confirmation and enough free disk space; it downloads uv, Python and dependencies, then clears the uv cache. Later runs only check the installed environments and start without network access or cache writes.
- POSIX launcher flow is covered by unit tests; full first-run provisioning on real Linux and Windows hosts is not part of CI (see [testing.md](../testing.md)).
