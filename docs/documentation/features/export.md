# Feature: Export and Verification

Purpose: turn a trained checkpoint into a portable TorchScript `.pt` under the pinned runtime and prove the artifact matches the eager model across real data, dtypes, devices and frame sizes.

Related code: [`export/torchscript.py`](../../../src/exocat/export/torchscript.py), [`export/verify.py`](../../../src/exocat/export/verify.py), [`models/wrapper.py`](../../../src/exocat/models/wrapper.py), [`predict.py`](../../../src/exocat/predict.py).

## Export flow

1. Training writes `checkpoint_epoch_<5d>_<ts>.safetensors` and `.json`; JSON contains `model` spec and `export_prefix` (`model.` or `ema.`).
2. The main process calls `export_checkpoint(metadata, weights, out)` which runs in the export environment (`uv run --project envs/export-torch2.7.1 --frozen python -m exocat.export.torchscript export ...`). The subprocess environment sets `PYTHONPATH` to `src/` and points `UV_PROJECT_ENVIRONMENT` at `runtime/export` when present.
3. The subprocess builds `ModelSpec.build()`, loads weights with the prefix, calls `.eval()`, scripts with `torch.jit.script`, saves to a temporary file and atomically replaces `model_epoch_<5d>_<ts>.pt`.
4. **Light check** in the same subprocess: load the saved temporary file, run on one deterministic random crop of `crop_size`, compare shape, dtype, finiteness and `max|delta| <= 1e-4` against eager output. Any mismatch raises and the `.pt` is not replaced.
5. Output JSON on stdout: `ok`, `max_delta`, `torch`, `size`, `cin`, `cout`, `crop`, `params`, `out`.

There is no manifest, channel sidecar or Nuke-specific script snippet: the deliverable is only the `.pt`. The `.pt` is compatible with the `CatFileCreator` node in Nuke 17.0+; conversion to `.cat` happens outside ExoCat.

## Verification gates (`exocat verify <dataset>`)

The main environment finds the newest run record, its final `.pt` (recorded in the run record), and the matching checkpoint JSON/safetensors (same epoch and save timestamp). It scans the dataset without moving files, extracts 20 real crops of the training crop size plus one full input frame into a temporary `.npz` under `_temporary/`, then runs the verification command in the export environment. The temporary directory is removed after the call (removal is best-effort if the directory is not empty).

| Gate | Details | Pass condition |
|---|---|---|
| Parity | Eager vs scripted fp32 CPU on every crop and the full frame | At least 20 crops; shapes/dtypes match; finite; `max|delta| <= 1e-4` for crops and full frame |
| Device matrix | CPU fp32, GPU/MPS fp32, GPU/MPS fp16 (model converted with `.half()`); report fp16 delta vs fp32 | No exceptions; shape matches; output dtype equals input dtype; finite; fp16 delta reported separately (not a failure criterion) |
| Size matrix | `37x53`, `frame_multiple x 2*frame_multiple`, `1x1`, `2x3`, `3x5`, `2048x1080`, `3840x2160` on best available accelerator (CPU fallback) | No exception; output shape matches input; time and peak memory reported |
| Contract | Batch 1 input with exact `Cin`; wrong channel count input | Output shape `1 x Cout x H x W`; wrong channels rejected |

When no GPU/MPS device exists, GPU rows are marked skipped and do not fail the gate. The full gate JSON is printed by the subprocess and summarized through `verify` log events; exit code is 0 only if all non-skipped gates pass. `--skip-size-matrix` exists only in the internal export subprocess; the product CLI always runs the full matrix.

`verify` requires the matching checkpoint pair next to the `.pt`; because only the latest checkpoint pair is kept, old `.pt` files whose checkpoint was pruned cannot be verified. `predict` and Nuke load the `.pt` without checkpoint metadata.

## Predict

`exocat predict <dataset>` loads the final `.pt` of the newest run into the main environment (using `torch.jit.load` or the internal serialization loader when torch 2.16 does not expose the public attribute), runs it on every test frame (or every `_in_` frame if no test frames exist), checks batch/output channel/spatial dims, and writes scene-linear float32 EXR results with the output channel names into `output/predict_<ts>/` named `<prefix>_out_<frame>.exr`. Repeated calls create `_2`, `_3` folders without overwriting previous results.

Before inference, `predict` scans the dataset without moving files; the scan decodes frames to compute normalisation statistics, so it is not instant on very large datasets. See [limitations.md](../limitations.md) for full-frame memory considerations.
