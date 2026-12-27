# ADR-0002: Data Contract, Pairing and Normalisation

## Status

Accepted.

## Context

Datasets are user-prepared EXR pairs with arbitrary prefixes and no manifest. The tool must not
lose data, must not convert colours implicitly, and must produce deterministic tensor channel order and
normalisation shared by training and export.

## Decision

- Recognise only `_in_`, `_gt_`, `_test_` markers with `^prefix_(in|gt|test)_frame.exr$`; pair by
  integer frame number; ignore unknown EXR files with warnings.
- Move root EXRs into `input/` on first training start; pre-check collisions before moving and do not
  overwrite; collision is a dataset error.
- Enforce identical channel lists (names and order) across paired files per side, identical
  resolution for training frames, and minimum crop size; test frames only need required input
  channels of any resolution.
- Compute per-channel `norm` from training pairs only: 99.5th percentile of absolute values,
  deterministic sampling above 1M values, `norm=1` when p99.5 <= 4 or channel is constant (with
  warning), otherwise `1/p99.5` rounded to nearest `{1,2,5}×10^k`.
- Bake `norm_in` multiply and `norm_out` divide into scriptable wrapper buffers; residual adds
  normalised input remapped by an index buffer when input and output channel sets match and
  `Settings.residual` is true.
- Treat `R/G/B` as colour, `A` as matte, others as data; allow overrides in settings.

## Consequences

- Training loss/metrics operate in normalised linear or symlog space, while the exported model
  accepts and returns scene-linear values without clamping.
- Residual identity behaves as raw identity when `norm_in == norm_out`; otherwise residual is a
  residual in normalised output space and still algebraically correct for prediction.
- Cache stores full decoded frames; crop reads use OpenImageIO `ImageBuf.get_pixels` with ROI so
  scanline EXR crops do not decode the full frame (tiled EXR would decode fewer blocks).
