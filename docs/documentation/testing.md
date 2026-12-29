# Testing

ExoCat uses pytest with markers registered in `pyproject.toml`:

| Marker | Meaning | Default run |
|---|---|---|
| `unit` | Pure logic, no I/O or tiny pure checks | included |
| `pipeline` | Multiple stages on tiny generated fixtures (EXR I/O via OIIO, training loop, export subprocess, Textual pilot) | included |
| `model_eval` | Threshold-based evaluation (none in the current suite) | excluded by CI command |
| `slow` | Long tests: L-size model forward and two-process CPU parity checks | excluded by default |
| `gpu` | Tests needing GPU/MPS (none required; device gates detect availability) | excluded by default |
| `nuke` | Local-only Nuke 17 tests under `tests/nuke/` (needs application and license) | excluded by CI command |

Default command:

```sh
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
```

## Suites

- `tests/unit/`: contract/name parsing, config/run-record validation, settings overrides, GPU detection/global config/toggle/intersection, scheduler fake-slot scenarios, runner protocol/env/spawn failure/crash/stop with fake workers, CLI job preparation and scheduler path selection, events/log formatting/roundtrip, shot discovery/move/pairing, EXR read/write/crop, stats/nice rounding, augment, cache invalidation, model sizes/wrapper math, losses, metrics, checkpoint roundtrip, auto probe logic, preview/view transform, plain reporter, inspect, VGG16 weights discovery and fallback, TUI mockups and controller/worker units, launchers.
- `tests/pipeline/`: export in torch 2.7.1 with light check, training loop (checkpoints, last epoch, soft stop, resume, cache, EMA, OOM batch reduction, missing perceptual weights warning), CLI (doctor, inspect, train, resume, failed dataset summary, JSON mode, `--gpu` acceptance/rejection and resume GPU persistence), predict, verify gates, Textual TUI flows (main menu, dataset pickers including previews, multi-dataset resume, predict/verify shared logs, setup editing, ctrl+d copy, gpu cycling, perceptual loss toggle requiring weights, GPU selection, settings persistence/reset, immediate quit, end-to-end training done screen, previews, resume screen, soft stop, scheduled multi-GPU event rendering and DONE aggregation). Slow tests cover the L-model forward and two-process CPU parity.
- `tests/nuke/`: `test_nuke_parity.py` (marker `nuke`) trains a tiny fixture, runs `predict`, invokes an installed Nuke 17 executable with `-t run_inference_parity.py` to create a `.cat` via `CatFileCreator` and render through `Inference`, then compares output EXR values to `predict` on a regular 16x16 test frame and an odd 13x19 frame (CPU fp32, GPU flag, half flag). It also covers a residual model. It is development-only and is not part of CI or the release.

## Fixtures and isolation

- EXR fixtures are generated in test `tmp_path` or `_temporary` directories using `exocat.data.exr.write_exr`; no binary images are committed.
- TUI pipeline tests create temporary directories `_temporary/exocat_tui_*`; pure mockup tests do not perform I/O.
- Export/verify/TUI training tests invoke the real export environment through `uv run --project envs/export-torch2.7.1 --frozen`; that environment must be synced (`uv sync --project envs/export-torch2.7.1`).
- Nuke tests use `_temporary/nuke_parity_*` and `_temporary/nuke_residual_*` and remove their temporary folders in `finally`.

## Running

```sh
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
uv run pytest -q -m slow
uv run pytest -q tests/nuke/test_nuke_parity.py -m nuke
uv run ruff check .
uv run ruff format --check .
```

## CI

GitHub Actions workflow (`.github/workflows/ci.yml`) runs on Ubuntu without GPU: installs uv, syncs the main project and export environment, runs ruff check/format and the default pytest suite (excluding slow/gpu/model_eval/nuke), creating `_temporary` first. Export scripting is covered because the workflow syncs `envs/export-torch2.7.1` (torch 2.7.1).

## Not covered by automated CI

- Real production datasets and real 4K training runs.
- Full first-run provisioning on real Linux and Windows hosts; launcher logic is covered by unit tests and the Windows batch script is content-checked only.
- Real multi-GPU CUDA scheduling and execution in CI (hosts without CUDA; scheduler, runner, worker protocol, TUI multi-job events and monkeypatched CUDA checks are covered with fake slots). Validate on Linux/Windows hosts manually using [`tests/manual/validate_multi_gpu.py`](../../tests/manual/validate_multi_gpu.py):
  1. From the repository root with at least two CUDA GPUs run `uv run python tests/manual/validate_multi_gpu.py`; it creates three tiny datasets under `_temporary/`, runs the CLI in JSON mode with `--device cuda`, checks at least two physical GPUs were started, all runs finished done, and run records carry effective `gpu` indices; add `--keep` to inspect the generated folders.
  2. Confirm JSON output contains `job_started` events with different physical GPUs, datasets start in parallel (one model per enabled GPU), and remaining datasets start when a slot frees.
  3. Run the TUI on the same host, train three datasets, and confirm TRAIN shows stacked GPU blocks without a log pane, active rows on the right with GPU labels, queued rows below, and `↑↓` scrolls when there are more GPU blocks than height allows. Press `Ctrl+C` during training and confirm active models save checkpoints/`.pt`, queued datasets show `not started (stopped)` on DONE, and the TUI stays open.
  4. Open `Select GPU` from the main menu, disable one GPU, restart training with an explicit `--gpu <disabled>` and confirm the dataset fails with the disabled/unavailable GPU error; `--gpu auto` uses enabled GPUs only.
- Nuke GPU/fp16 inference path: there is a local `tests/nuke` test, but it is not run in CI and requires an installed Nuke 17 with an appropriate license.
- Gatekeeper and SmartScreen prompts on downloaded archives.
