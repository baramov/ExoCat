# ADR-0001: TorchScript Export Pinned to torch 2.7.1 in an Isolated Environment

## Status

Accepted.

## Context

The host runtime accepts TorchScript `.pt` files and packages them into `.cat` files; TorchScript
archives are loadable in newer runtimes but not older ones. Planning inspection found libtorch 2.1.0
in Nuke 15.2 and 2.7.1 in Nuke 17.0 within the local installation. The main development
environment intentionally tracks the newest torch (2.16.0), which may script different bytecode than
the pinned host runtime.

## Decision

- Support host versions with libtorch 2.7.1 or newer only (Nuke 17.0+).
- Keep the main environment on torch 2.16.0 for training and ordinary tools.
- Run all TorchScript scripting, saving, light checks and full `verify` gates in a separate uv
  project `envs/export-torch2.7.1` pinned to `torch==2.7.1`, `safetensors==0.8.0`, `numpy>=2.5.5`.
- Main CLI calls the export project through `uv run --project ... --frozen` in a subprocess, passing
  paths and weights as arguments and reading one JSON line from stdout.
- The export subprocess must not import OpenImageIO; verification crops are extracted in the main
  environment and passed as an `.npz`.

## Consequences

- `.pt` artifacts are reproducible against the pinned runtime and verified in the same runtime.
- Exporting requires the export uv environment to be synced; launchers provision `runtime/export` and
  tests require `uv sync --project envs/export-torch2.7.1`.
- Each checkpoint export starts a Python process under uv (about a second of overhead), accepted for
  correctness and isolation.
- `predict` in the main environment loads `.pt` with torch 2.16, which is newer than the export
  runtime; a fallback to the internal serialization loader is required because the public
  `torch.jit.load` attribute is absent in the resolved torch 2.16 build.
