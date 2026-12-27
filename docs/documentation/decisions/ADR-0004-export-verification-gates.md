# ADR-0004: Export Verification Gates and Deliverable Surface

## Status

Accepted.

## Context

The exported TorchScript file is the only artifact handed to the user for Nuke 17 `CatFileCreator`. Tensor contract
violations (dtype promotion, device mismatch, dynamic shape issues, padding on odd sizes, full-frame
memory) would only surface in production unless proven earlier. Verification must not require
importing OpenImageIO in the pinned torch 2.7.1 environment.

## Decision

- Scripting uses `torch.jit.script`, never `trace`; weights fp32; `.eval()`; all preprocessing inside
  `forward()`; tensors created in `forward()` inherit dtype/device through buffers and casts.
- Every checkpoint export runs a light check in the subprocess: script compiles, file loads, one
  deterministic crop matches eager within 1e-4, shape/dtype/finite checks.
- `exocat verify` extracts 20 real crops and one full frame in the main environment, saves an `.npz`
  in `_temporary/`, and runs the verification subprocess in torch 2.7.1:
  - parity fp32 CPU: ≥20 crops + full frame, `max|delta| <= 1e-4`;
  - device/dtype matrix: CPU fp32, accelerator fp32 and fp16 (module converted with `.half()`),
    output dtype == input dtype, fp16 deviation reported separately, skipped with reason when no
    accelerator exists;
  - size matrix: odd 37×53, frame-multiple pair, 1×1, 2×3, 3×5, 2048×1080, 3840×2160 with time and
    peak memory;
  - contract: batch 1 shape, exact Cin/Cout, wrong channel count rejected.
- Verification fails on any non-skipped gate failure; result is one JSON line summarised to events.
- Deliverable is only `.pt`: no manifest, no channel-name sidecar, no Nuke-specific snippet. Channel names
  are recoverable from the run record/checkpoint next to the model.

## Consequences

- Full-frame verification for M/L models can be heavy (about 31 GB peak for L 4K on MPS in the
  reference measurements); the gate intentionally exposes this risk.
- Nuke integration remains minimal: the wrapper only assumes a single input and output tensor.
- `verify` takes time on large frames and temporarily uses disk for the crops `.npz`; cleanup is
  automatic.
