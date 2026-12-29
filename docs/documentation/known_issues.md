# Known Issues

Known discrepancies and undocumented limitations in the current release that are not fixed yet.

## CLI `train` ignores settings saved in `settings.json`

**Affected:** `exocat train`, `exocat train --only <dataset>`, and values edited in the TUI `SETUP` screen.

**Current behavior:** The TUI `SETUP` screen loads per-dataset settings from `_work/<dataset>/settings.json`, falling back to the newest run record and then to defaults, and saves every edit to `settings.json`. The CLI `train` command uses a different base: it takes the newest run record settings when a record exists, otherwise the defaults, and never loads `settings.json`. CLI flags override that base, and the resulting settings are then written back to `settings.json`. As a result, CLI `train` without flags ignores settings edited in `SETUP` or in `settings.json`; with a previous run present it silently uses the previous run record settings. Running CLI `train` can also overwrite the `settings.json` values that were saved from the TUI.

**Workaround:** Start training from the TUI `Train` screen to use the settings stored in `settings.json`. For CLI `train`, pass every required setting explicitly on the command line; settings that are not passed are inherited from the newest run record or, for a new dataset, from defaults rather than from `settings.json`.

**Relevant code:** `src/exocat/cli.py` (`_prepare_train_jobs`), `src/exocat/ui/tui/workers.py` (`_build_setup_row`), `src/exocat/training/loop.py` (`train_dataset`).

## Export is verified only under PyTorch 2.7.1 while README states 2.7.1+

**Affected:** README compatibility statement for exported `.pt` models; `exocat doctor` export pin check.

**Current behavior:** The README says exported `.pt` files are verified under PyTorch 2.7.1+. The export environment is pinned to `torch==2.7.1`, and the pin check in the export environment accepts only version `2.7.1` after stripping a `+...` build suffix (for example, `2.7.1+cpu` matches, `2.7.2` does not). Export and `exocat verify` run only in that pinned environment, so newer PyTorch versions are not exercised by the shipped verification path.

**Workaround:** Treat the verified compatibility target as exactly PyTorch 2.7.1. Verify a model separately under any other PyTorch version before relying on it there.

**Relevant code:** `envs/export-torch2.7.1/pyproject.toml`, `src/exocat/export/torchscript.py` (`_pin_command`, `run_in_export_env`), `src/exocat/export/verify.py`.

## `inspect` does not check frames against the configured crop size

**Affected:** `exocat inspect` and the TUI `INSPECT` screen.

**Current behavior:** Dataset inspection scans with `crop_size=1` regardless of the dataset settings, so it validates channels, resolution consistency, test channels and readability but does not report frames that are smaller than the configured training crop size. A dataset can appear ready in `inspect` and then fail when training starts with `frame is WxH, smaller than crop size N`. `inspect` also does not read `_work/<dataset>/settings.json` to determine the intended crop size.

**Workaround:** Before training, compare the dataset resolution reported by `inspect` with the intended `crop size`; every training frame must be at least that size in both dimensions.

**Relevant code:** `src/exocat/data/dataset.py` (`inspect_datasets`), `src/exocat/data/dataset.py` (`_validate_minimum_size`).

## `predict` silently falls back to CPU when the recorded device is unavailable

**Affected:** `exocat predict <dataset>` and TUI `Predict`.

**Current behavior:** `predict` loads the final `.pt` on the device recorded in the run (`record.device`). If that device is CUDA and CUDA is unavailable, or it is MPS and MPS is unavailable, the command silently uses CPU instead. No warning or event is emitted, and there is no CLI option to choose the prediction device. Full-frame inference on CPU can be much slower and have different memory use than on the training device, especially for large frames.

**Workaround:** Run `predict` on a host where the recorded device is available, and account for full-frame CPU inference when predicting large frames without an accelerator.

**Relevant code:** `src/exocat/predict.py` (`_resolve_device`, `predict_dataset`), `src/exocat/cli.py` (`predict` command).

## Launchers reject `--version` before the command

**Affected:** `run-macos.command`, `run-linux.sh`, `run-windows.bat`.

**Current behavior:** The launchers parse their own leading flags (`--setup`, `--check`, `--offline`, `--yes`) and reject any other leading argument starting with `--` with exit code 2. As a result, `--version` cannot be passed through a launcher: `run-linux.sh --version` fails with `unknown launcher flag: --version`; passing `--version` after a subcommand also fails because `exocat` accepts it only before the subcommand. Direct invocation of the installed entry point works and prints `exocat 1.0.0`.

**Workaround:** Invoke the entry point directly from the extracted program folder. On macOS/Linux run `./runtime/main/bin/exocat --version`; on Windows run `runtime\main\Scripts\exocat.exe --version` (or `.\runtime\main\Scripts\exocat.exe --version` in PowerShell).

**Relevant code:** launcher argument parsing in `run-macos.command`, `run-linux.sh`, `run-windows.bat`; `src/exocat/cli.py` (`build_parser`); `tests/unit/test_launchers.py`.
