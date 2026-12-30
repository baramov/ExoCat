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
  vgg/
    README.md
  docs/guide/exocat_user_guide_en.md
  docs/guide/exocat_user_guide_ru.md
  docs/documentation/
  pyproject.toml
  uv.lock
  .python-version
  src/exocat/
  envs/export-torch2.7.1/
```

Not shipped: tests, `.git`, caches, `vgg/*.pth`. `runtime/` and `_work/` are created inside the extracted folder on first launch.

## Launcher behavior

Each launcher (`run-macos.command`, `run-linux.sh`, `run-windows.bat`):

1. Resolves the folder containing the launcher and changes into it.
2. Checks platform/architecture: macOS must be arm64 (Intel stops with a clear message); Linux supports x86_64 and aarch64; Windows selects an x86_64 or arm64 uv asset.
3. Checks whether the runtime environment is ready: `uv` exists in `runtime/uv`, both environments match their locks (`uv sync --check --frozen --no-dev`), and the import checks pass. When ready, the launcher creates `_work/` if missing and starts ExoCat without running `uv sync`, prompting or downloading.
4. When the environment is missing or incomplete and no `--setup`, `--yes` or `--offline` flag was passed, the launcher checks free disk space before asking and exits with code 1 with a clear message when space is insufficient. In an interactive terminal it shows the install location, estimated download size, required disk space and free space, prints `Install now? [Y/N]`, and reads a single keypress without Enter: `y`/`Y` or the Russian-layout `н`/`Н` installs, `n`/`N` or `т`/`Т` cancels, `Enter` selects the default `Y`, other keys are ignored. Cancelling exits with code 0 and changes nothing. Without a terminal and without `--setup`/`--yes`, the launcher prints a hint and exits with code 1. `--offline` performs no prompt and takes the offline path instead.
5. With consent (or with `--setup`/`--yes`), ensures `uv` exists in `runtime/uv`, downloading the official uv release binary when missing (curl on macOS/Linux; curl.exe or PowerShell on Windows); installs Python 3.13 into `runtime/python` with `UV_PYTHON_INSTALL_DIR` and `uv python install 3.13 --no-bin --no-registry`; runs `uv sync --frozen --no-dev` for the main project into `runtime/main` and for `envs/export-torch2.7.1` into `runtime/export`, with `UV_CACHE_DIR=runtime/cache` and `UV_PYTHON_INSTALL_DIR=runtime/python`; forces managed Python by default (`UV_PYTHON_PREFERENCE=only-managed`); verifies readiness and then clears `runtime/cache` with `uv cache clean`.
6. Creates `_work/` if missing.
7. Runs `uv run --no-sync --project <root> exocat <remaining arguments>` with `runtime/main` as project environment. Without arguments this starts the TUI when attached to a terminal. POSIX launchers use `exec`; the Windows launcher propagates `%ERRORLEVEL%`.

Flags parsed before tool arguments:

| Flag | Effect |
|---|---|
| `--setup` | Prepare/repair environments and `_work/` without the confirmation prompt, then exit without launching ExoCat. The free-space check still applies. |
| `--yes` | Same consent as answering `Y`: install or repair when needed, then launch ExoCat without prompting; works in non-interactive sessions. The free-space check applies. |
| `--check` | Verify uv exists, both environments match their locks (`uv sync --check --frozen --no-dev`), main imports `exocat`, `torch`, `OpenImageIO`, export environment is torch 2.7.1, and `_work/` exists. Exits non-zero with a clear message on failure; changes nothing. |
| `--offline` | Passes `--offline` to uv commands; missing uv/Python/packages fail with a clear offline message instead of downloading. No prompt is shown. |
| `--help`, `-h` | Print launcher usage. |

All arguments after these flags are passed to `exocat` (for example `run-macos.command train --only shot01`). The POSIX launchers use `exec`, so ExoCat's exit code becomes the launcher's exit code; Windows propagates `%ERRORLEVEL%`.

Health check and repair are the same step: `uv sync --frozen --no-dev` is a no-op when the environment matches the lock and installs/removes exactly differing packages, creating a missing environment. After a successful install or repair the launcher runs `uv cache clean` so `runtime/cache` stays empty and does not accumulate old versions across updates; the next install or update downloads packages again. A ready environment skips both sync and cache clean.

Size estimates are stored as constants per platform in each launcher. Download size constants are computed from wheel `size` entries in `uv.lock` and `envs/export-torch2.7.1/uv.lock` plus uv and Python overhead, rounded up; required disk space is rounded up again to cover unpacking and peak installation usage. A unit test recomputes the POSIX launcher download constants from the lock files and fails when they drift; the Windows constants are checked by content assertions.

| Platform | Download | Required free disk space |
|---|---|---|
| macOS arm64 | ~0.4 GB | ~3 GB |
| Linux x86_64 | ~6.3 GB | ~25 GB |
| Linux arm64 | ~3.6 GB | ~15 GB |
| Windows x64 | ~0.6 GB | ~4 GB |

### Updating

Extract the new zip over the old folder. `runtime/` and `_work/` are preserved; the next launch detects that the environments do not match the new lock files, asks for confirmation and runs `uv sync --frozen --no-dev` to repair both environments. `_work/` is left untouched.

### macOS Gatekeeper

No code signing or notarization is used. If a launcher downloaded through a browser is blocked, use one of: right-click → Open; System Settings → Privacy & Security → Open Anyway; `xattr -dr com.apple.quarantine exocat-<version>`; or download with `curl`. If the executable bit is lost, run `bash run-macos.command`. Windows users may see a SmartScreen prompt.

## Observability and artifacts

- Command line: plain fixed-column events or JSON lines.
- TUI: screens plus a shared scrollable log screen for predict and verify operations; TRAINING itself has no log pane.
- Global in `_work/.exocat.json`: enabled CUDA GPU list (written on GPU selection screen save).
- Per dataset in `<dataset>/`: `settings.json` with current settings (updated immediately on TUI edits and on train/resume, including resume GPU changes).
- Per run in `<dataset>/output/`: run record JSON, metrics CSV, training log, checkpoints, `.pt` files, contact sheets, previews, `predict` results.
- `exocat doctor` reports versions, device, OIIO/OCIO availability and export pin.
- `exocat verify` prints every gate result and passes/fails with exit code.

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| Launcher says `offline mode: uv is not installed` | Run once without `--offline` to download uv into `runtime/uv`. |
| `Not enough free disk space for the ExoCat runtime environment` | Free up space on the drive holding the tool folder or move the tool there; the required size is shown in the message. |
| `ExoCat runtime environment is not installed` in a non-interactive session | Run the launcher with `--setup` to install and exit, or `--yes` to install and start. |
| `check failed: main environment does not match uv.lock` | Run the launcher without `--check`, or with `--setup`, to repair with `uv sync --frozen --no-dev`. |
| `no EXR files` / dataset skipped | Put `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr` into `_work/<dataset>/`. |
| `input/<name> already exists...` | A root file collides with a file already in `input/`; rename or remove one. |
| `channel set differs` / `resolution differs` | Make all files on a side use the same channels in the same order and all training frames share resolution. |
| `frame is WxH, smaller than crop size N` | Reduce crop size or use larger training frames. |
| `perceptual loss disabled: weights not found ...` | Put `vgg16-397923af.pth` into `vgg/` in the program folder to enable perceptual loss; training continues without it. |
| `out of memory even with batch size 1` | Reduce crop size or choose a smaller model size. |
| `GPU N is disabled or unavailable in the global GPU selection` | Enable that GPU with the `Select GPU` menu item or choose an enabled GPU / `auto` in SETUP or `--gpu`. |
| `worker exited with code N without a result` | Check stderr from the worker process; the dataset is marked failed and other scheduled jobs continue. |
| `verify` size gate fails or is very slow | Full-frame inference memory grows with frame size; see [limitations.md](limitations.md). |
| Export subprocess failure | Run the launcher with `--setup`; check `exocat doctor` and that `runtime/export` contains torch 2.7.1. |

## Build release zip

Release artifacts are built from the tagged tree containing the shipped paths listed above and uploaded to the release page manually. Exclude `__pycache__`, `*.pyc`, `.DS_Store`, `.venv`, `runtime`, `_work`, `_temporary`, `_backup`, `vgg/*.pth`, tests and VCS metadata. Keep executable bits on `run-macos.command` and `run-linux.sh`. The release description carries the SHA-256 of the zip. The archive is built from the current documentation files; rebuilding the zip after documentation changes requires updating the SHA-256 and release tag reference in the release notes.

A published release, its tag and its `exocat-<version>.zip` archive are immutable. Do not rebuild or replace the archive or move the release tag after publication. Any subsequent fixes, documentation changes or features are released under a new version and tag (for example `1.0.1` or `1.1.0`).
