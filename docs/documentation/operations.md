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
  docs/guide/exocat_user_guide_en.md
  docs/guide/exocat_user_guide_ru.md
  pyproject.toml
  uv.lock
  .python-version
  src/exocat/
  envs/export-torch2.7.1/
```

Not shipped: tests, technical documentation, `.git` and caches. `runtime/` and `_work/` are created inside the extracted folder on first launch.

## Launcher behaviour

Each launcher (`run-macos.command`, `run-linux.sh`, `run-windows.bat`):

1. Resolves the folder containing the launcher and changes into it.
2. Checks platform/architecture: macOS must be arm64 (Intel stops with a clear message); Linux supports x86_64 and aarch64; Windows selects x86_64 or arm64 uv asset.
3. Checks whether the runtime environment is ready: `uv` exists in `runtime/uv`, both environments match their locks (`uv sync --check --frozen`), and the import checks pass. When ready, the launcher creates `_work/` if missing and starts ExoCat without running `uv sync`, prompting or writing to `runtime/cache`.
4. When the environment is missing or incomplete and no `--setup`, `--yes` or `--offline` flag was passed, the launcher asks for confirmation in a terminal. It shows the install location, estimated download size, required disk space and free space, then prints `Install now? [Y/N]` and reads a single keypress without Enter: `y`/`Y` or the Russian-layout `н` installs, `n`/`N` or `т` cancels, Enter selects the default `Y`, other keys are ignored. The launcher checks free disk space before asking and exits with code 1 with a clear message when space is insufficient; cancelling exits with code 0 and changes nothing. Without a terminal and without `--setup`/`--yes`, the launcher prints a hint and exits with code 1.
5. With consent (or with `--setup`/`--yes`), ensures `uv` exists in `runtime/uv`, downloading the official uv release binary when missing (curl on macOS/Linux; curl.exe or PowerShell on Windows); installs Python 3.13 into `runtime/python` with `UV_PYTHON_INSTALL_DIR` and `uv python install 3.13 --no-bin --no-registry` (no symlinks in `~/.local/bin` and no Windows registry entry); runs `uv sync --frozen --no-dev` for the main project into `runtime/main` and for `envs/export-torch2.7.1` into `runtime/export`, with `UV_CACHE_DIR=runtime/cache` and `UV_PYTHON_INSTALL_DIR=runtime/python`; forces managed Python by default (`UV_PYTHON_PREFERENCE=only-managed`); verifies readiness and then clears `runtime/cache` with `uv cache clean`.
6. Creates `_work/` if missing.
7. Runs `uv run --no-sync --project <root> exocat <remaining arguments>` with `runtime/main` as project environment. Without arguments this starts the TUI when attached to a terminal.

Flags parsed before tool arguments:

| Flag | Effect |
|---|---|
| `--setup` | Prepare/repair environments and `_work/` without the confirmation prompt and free-space check, then exit without launching ExoCat. |
| `--yes` | Same consent as answering `Y`: install or repair when needed, then launch ExoCat without prompting; works in non-interactive sessions. |
| `--check` | Verify uv exists, both environments match their locks (`uv sync --check --frozen`), main imports `exocat`, `torch`, `OpenImageIO`, export environment is torch 2.7.1, and `_work/` exists. Exits non-zero with a clear message on failure; changes nothing. |
| `--offline` | Passes `--offline` to every uv command; missing uv/Python/packages fail with a clear offline message instead of downloading. No prompt is shown. |
| `--help` | Print launcher usage. |

All arguments after these flags are passed to `exocat` (for example `run-macos.command train --only shot01`). The launcher uses `exec` so ExoCat's exit code becomes the launcher's exit code.

Health check and repair are the same step: `uv sync --frozen` is a no-op when the environment matches the lock and installs/removes exactly differing packages, creating a missing environment. After a successful install or repair the launcher runs `uv cache clean` so `runtime/cache` stays empty and does not accumulate old versions across updates; the next install or update downloads packages again.

Size estimates are stored as constants per platform in each launcher: download size is the sum of wheel `size` entries in `uv.lock` and `envs/export-torch2.7.1/uv.lock` for that platform plus uv and Python overhead, rounded up; required disk space is rounded up again to cover unpacking and peak installation usage. A unit test recomputes the downloads from the lock files and fails when the constants drift.

| Platform | Download | Required free disk space |
|---|---|---|
| macOS arm64 | ~0.4 GB | ~3 GB |
| Linux x86_64 | ~6.3 GB | ~25 GB |
| Linux arm64 | ~3.6 GB | ~15 GB |
| Windows x64 | ~0.6 GB | ~4 GB |

### Updating

Extract the new zip over the old folder. `runtime/` and `_work/` are preserved; the next launch detects that the environments do not match the new lock files, asks for confirmation and runs `uv sync --frozen` to repair both environments. `_work/` is left untouched.

### macOS Gatekeeper

No code signing or notarization is used. If a launcher downloaded through a browser is blocked, use one of: right-click → Open; System Settings → Privacy & Security → Open Anyway; `xattr -dr com.apple.quarantine exocat-<version>`; or download with `curl`. If the executable bit is lost, run `bash run-macos.command`. Windows users may see a SmartScreen prompt.

## Observability and artifacts

- Command line: plain fixed-column events or JSON lines; TUI screens and log pane.
- Global in `_work/.exocat.json`: enabled CUDA GPU list for multi-GPU hosts (written on GPU selection screen save).
- Per dataset in `<dataset>/`: `settings.json` with the current run settings (updated immediately on TUI edits and on train/resume, including resume GPU changes).
- Per run in `<dataset>/output/`: run record JSON, metrics CSV, training log, checkpoints, `.pt` files, contact sheets, previews.
- `exocat doctor` reports versions, device, OIIO/OCIO availability and export pin.
- `exocat verify` prints every gate result and passes/fails with exit code.

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| Launcher says `offline mode: uv is not installed` | Run once without `--offline` to download uv into `runtime/uv`. |
| `Not enough free disk space for the ExoCat runtime environment` | Free up space in the drive holding the tool folder or move it to a drive with enough space; the required size table is shown in the message. |
| `ExoCat runtime environment is not installed` in a non-interactive session | Run the launcher with `--setup` to install and exit, or `--yes` to install and start. |
| `check failed: main environment does not match uv.lock` | Run the launcher without `--check`, or `--setup`, to repair with `uv sync --frozen`. |
| `no EXR files` / dataset skipped | Put `<prefix>_in_<frame>.exr` and `<prefix>_gt_<frame>.exr` into `_work/<dataset>/`. |
| `input/<name> already exists...` | A root file collides with a file already in `input/`; rename or remove one. |
| `channel set differs` / `resolution differs` | Make all files on a side use the same channels in the same order and all training frames share resolution. |
| `frame is WxH, smaller than crop size N` | Reduce crop size or use larger frames. |
| `perceptual loss disabled: weights not found ...` | Put `vgg16-397923af.pth` into the `vgg/` folder in the program folder to enable perceptual loss; training continues without it. |
| `out of memory even with batch size 1` | Reduce crop size or choose a smaller model size. |
| `GPU N is disabled or unavailable in the global GPU selection` | Enable that GPU with the `Select GPU` menu item or choose an enabled GPU / `auto` in SETUP or `--gpu`. |
| `worker exited with code N without a result` | Check stderr from the worker process; the dataset is marked failed and other scheduled jobs continue. |
| `verify` size gate fails or is very slow | Full-frame inference memory grows with size; see measured table in [limitations.md](limitations.md). |
| Export subprocess failure | Run the launcher with `--setup`; check `exocat doctor` and that `runtime/export` contains torch 2.7.1. |

## Build release zip

Release artifacts are built outside the repository from a clean tagged tree containing only the shipped paths listed above, and the zip is uploaded to the GitHub Release manually. Exclude `__pycache__`, `*.pyc`, `.DS_Store`, `.venv`, `runtime`, `_work`, `_temporary`, `_backup`, `vgg/*.pth`, tests, technical documentation and VCS metadata. Keep executable bits on `run-macos.command` and `run-linux.sh`. The GitHub Release description carries the SHA-256 of the zip.
