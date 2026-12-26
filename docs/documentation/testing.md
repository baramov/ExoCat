# Testing

ExoCat uses pytest with markers registered in `pyproject.toml`:

| Marker | Meaning | Default run |
|---|---|---|
| `unit` | Pure logic, no I/O or tiny pure checks | included |
| `pipeline` | Multiple stages on tiny generated fixtures (EXR I/O via OIIO, training loop, export subprocess, Textual pilot) | included |
| `model_eval` | Threshold-based evaluation (none in the current suite) | excluded by CI command |
| `slow` | Long tests: L-size model forward and two-process DDP parity | excluded by default |
| `gpu` | Tests needing GPU/MPS (none required; device gates detect availability) | excluded by default |
| `nuke` | Local-only Nuke 17 tests under `tests_nuke/` (needs application and license) | excluded and outside `tests/` |

Default command:

```sh
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
```

## Suites

- `tests/unit/`: contract/name parsing, config/run-record validation, settings overrides, events and
  log formatting, shot discovery/move/pairing, EXR read/write/crop, stats/nice rounding, augment,
  cache invalidation, model sizes/wrapper math, losses, metrics, checkpoint roundtrip, auto probe
  logic, preview/view transform, dist helpers, plain reporter, inspect, TUI mockups, launchers.
- `tests/pipeline/`: export in torch 2.7.1 with light check, training loop (checkpoints, last epoch,
  soft stop, resume, cache, EMA, OOM batch reduction), CLI (doctor, inspect, train, resume, failed
  dataset summary, JSON mode), predict, verify gates, Textual TUI flows (navigation, setup editing,
  settings persistence and reset, immediate quit, end-to-end training done screen, previews, resume screen, soft stop), DDP
  two-process CPU gloo parity (`slow`), L-model forward (`slow`).
- `tests_nuke/`: `test_nuke_parity.py` (marker `nuke`) trains a tiny fixture, runs `predict`, invokes
  `/Applications/Nuke17.0v4/.../Nuke17.0 -t run_inference_parity.py` to create a `.cat` via
  `CatFileCreator` and render through `Inference`, then compares output EXR values to `predict` on a
  regular 16x16 test frame and an odd 13x19 frame (CPU fp32, GPU flag, half flag). It is development
  only and not part of CI or the release.

## Fixtures and isolation

- All EXR fixtures are generated inside test `tmp_path`/`_temporary` directories using
  `exocat.data.exr.write_exr`; no binary images are committed.
- TUI tests work in `_temporary/exocat_tui_*` directories and use Textual `App.run_test(size=...)`.
- Export/verify/TUI training tests invoke the real export environment through `uv run --project
  envs/export-torch2.7.1 --frozen`; that environment must be synced (`uv sync --project
  envs/export-torch2.7.1`).
- Nuke tests use `_temporary/nuke_parity_*` and remove their temporary folder in `finally`.

## Running

```sh
uv run pytest -q -m "not slow and not gpu and not model_eval and not nuke"
uv run pytest -q -m slow
uv run pytest -q tests_nuke/test_nuke_parity.py -m nuke
uv run ruff check .
uv run ruff format --check .
```

## CI

GitHub Actions workflow (`.github/workflows/ci.yml`) runs on Ubuntu without GPU: installs uv, syncs
the main project and export environment, runs ruff check/format and the default pytest suite
(excluding slow/gpu/model_eval/nuke). Export scripting is covered because the workflow syncs
`envs/export-torch2.7.1` (torch 2.7.1).

## Not covered by automated tests

- Real production datasets and real 4K training runs.
- Linux and Windows launcher execution on real machines (POSIX launcher logic is tested with fake
  uv/uname binaries; Windows batch is syntax/content checked only).
- Nuke GPU/fp16 path (Nuke 17.0v4 reported no local GPU on the development Mac; see
  [limitations.md](limitations.md)).
- Gatekeeper/SmartScreen prompts on real downloaded zips.
