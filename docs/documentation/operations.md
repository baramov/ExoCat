# Operations

How ExoCat is installed, launched, updated, diagnosed and released.

## Release zip layout

`exocat-<version>.zip` contains:

```
exocat-<version>/
  run-macos.command
  run-linux.sh
  run-windows.bat
  README.md
  LICENSE
  NOTICE
  pyproject.toml
  uv.lock
  .python-version
  src/exocat/
  envs/export-torch2.7.1/
```

Not shipped: `tests/`, `tests_nuke/`, `docs/`, `_hangoff/`, `.git`, caches. `runtime/` and `_work/`
are created inside the unpacked folder on first launch.

## Launcher behaviour

Each launcher (`run-macos.command`, `run-linux.sh`, `run-windows.bat`):

1. Resolves the folder containing the launcher and changes into it.
2. Checks platform/architecture: macOS must be arm64 (Intel stops with a clear message); Linux
   supports x86_64 and aarch64; Windows selects x86_64 or arm64 uv asset.
3. Ensures `uv` exists in `runtime/uv`, downloading the official uv release binary when missing (curl on
   macOS/Linux; curl.exe or PowerShell on Windows).
4. Installs Python 3.13 into `runtime/python` with `UV_PYTHON_INSTALL_DIR` and
   `uv python install 3.13 --no-bin --no-registry` (no symlinks in `~/.local/bin` and no Windows
   registry entry); forces managed Python by default (`UV_PYTHON_PREFERENCE=only-managed`).
5. Runs `uv sync --frozen --no-dev` for the main project into `runtime/main` and for
   `envs/export-torch2.7.1` into `runtime/export`, with `UV_CACHE_DIR=runtime/cache` and
   `UV_PYTHON_INSTALL_DIR=runtime/python`.
6. Creates `_work/` if missing.
7. Runs `uv run --no-sync --project <root> exocat <remaining arguments>` with `runtime/main` as project
   environment. Without arguments this starts the TUI when attached to a terminal.

Flags parsed before tool arguments:

| Flag | Effect |
|---|---|
| `--setup` | Prepare/repair environments and `_work/`, then exit without launching ExoCat. |
| `--check` | Verify uv exists, both environments match their locks (`uv sync --check --frozen`), main imports `exocat`, `torch`, `OpenImageIO`, export environment is torch 2.7.1, and `_work/` exists. Exits non-zero with a clear message on failure; changes nothing. |
| `--offline` | Passes `--offline` to every uv command; missing uv/Python/packages fail with a clear offline message instead of downloading. |
| `--help` | Print launcher usage. |

All arguments after these flags are passed to `exocat` (for example `run-macos.command train --only
shot01`). The launcher uses `exec` so ExoCat's exit code becomes the launcher's exit code.

Health check and repair are the same step: `uv sync --frozen` is a no-op when the environment matches
the lock and installs/removes exactly differing packages, creating a missing environment.

### Updating

Unpack the new zip over the old folder. `runtime/` and `_work/` are preserved; the next launch's
`uv sync --frozen` repairs both environments against the new lock files. `_work/` is never touched.

### macOS Gatekeeper

No code signing or notarization is used. If a launcher downloaded through a browser is blocked, use
one of: right-click → Open; System Settings → Privacy & Security → Open Anyway;
`xattr -dr com.apple.quarantine exocat-<version>`; or download with `curl`. If the executable bit
is lost, run `bash run-macos.command`. Windows users may see a SmartScreen prompt.

## Developer workflow

```sh
uv sync
uv sync --project envs/export-torch2.7.1
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
uv run ruff check .
uv run ruff format --check .
uv run exocat doctor
```

The export project is needed for any test or command that scripts or verifies a model.

## Observability and artifacts

- Console: plain fixed-column events or JSON lines; TUI screens and log pane.
- Per dataset in `<dataset>/`: `settings.json` with the current run settings (updated immediately on
  TUI edits and on train/resume).
- Per run in `<dataset>/output/`: run record JSON, metrics CSV, training log, checkpoints, `.pt`
  files, contact sheets, previews.
- `exocat doctor` reports versions, device, OIIO/OCIO availability and export pin.
- `exocat verify` prints every gate result and passes/fails with exit code.

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| Launcher says `offline mode: uv is not installed` | Run once without `--offline` to download uv into `runtime/uv`. |
| `check failed: main environment does not match uv.lock` | Run the launcher without `--check`, or `--setup`, to repair with `uv sync --frozen`. |
| `no EXR files` / dataset skipped | Put `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr` into `_work/<dataset>/`. |
| `input/<name> already exists...` | A root file collides with a file already in `input/`; rename or remove one. |
| `channel set differs` / `resolution differs` | Make all files on a side use the same channels in the same order and all training frames share resolution. |
| `frame is WxH, smaller than crop size N` | Reduce crop size or use larger frames. |
| `perceptual loss needs a weights file path` | Download VGG16 weights manually and pass `--perceptual-weights <path>` alongside `--perceptual-loss`. |
| `out of memory even with batch size 1` | Reduce crop size or choose a smaller model size. |
| `verify` size gate fails or is very slow | Full-frame inference memory grows with size; see measured table in [limitations.md](limitations.md). |
| Export subprocess failure | Check `uv sync --project envs/export-torch2.7.1 --frozen` and the export pin in `exocat doctor`. |

## Release checklist (v1.0.0)

1. All tests green: default suite, slow suite (includes DDP), and local `-m nuke` Nuke 17 parity test.
2. Model scripts verified under torch 2.7.1 and `exocat verify` gates passed on fixture.
3. Documentation set and README updated; LICENSE and NOTICE in place.
4. No secrets; `_backup/`, `_temporary/`, `_hangoff/`, caches and weights are ignored and absent from
   the release zip.
5. Build `exocat-<version>.zip` from the tagged commit using the layout above; compute SHA-256;
   publish release notes with the hash.
6. Tag `v<version>` on the release commit (`v1.0.0`).

## Build release zip

Release artifacts are written to `_releases/exocat-<version>.zip` in the tool root. `_releases/` is
an ignored service folder covered by the `_*/` pattern and is never committed; the zip is uploaded
to the GitHub Release manually. The zip is built from a clean tagged tree containing only the
shipped paths listed above. Exclude `__pycache__`, `*.pyc`, `.DS_Store`, `.venv`, `runtime`, `_work`,
`_temporary`, `_backup`, tests, documentation and git metadata. Keep executable bits on
`run-macos.command` and `run-linux.sh`. The GitHub Release description carries the SHA-256 of the
zip.
