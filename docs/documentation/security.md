# Security

## Assets and trust boundaries

| Boundary | Untrusted side | Controls |
|---|---|---|
| EXR dataset files | User-supplied files in `_work/` | Strict filename regex; header/channel/resolution validation before decoding; OpenImageIO errors wrapped as `DataError`/`DatasetError`; no shell execution; file moves are collision-checked and never overwrite. |
| Exported `.pt` | TorchScript archive is executable code | Produced and loaded only in the isolated torch 2.7.1 environment; export includes a light eager-vs-script parity check; `verify` checks parity on real crops plus device/dtype/size/contract gates. `predict` only loads the final model from the dataset's own output folder. |
| Export subprocess | Main CLI → separate uv environment | Arguments passed as a list (no shell); explicit environment with `PYTHONPATH` to `src/`; JSON result parsed from the final stdout line; non-zero exit surfaces stderr tail as an error. |
| Launcher downloads | uv release archive | HTTPS download from the official `astral.sh`/GitHub release URL; extraction inside `runtime/uv` temp folder; only the `uv` binary is moved out; `--offline` forbids all network access and fails clearly. |
| Model weights | Optional perceptual VGG16 weights, user supplied | Never downloaded automatically; path must exist and shape of conv1_1 is validated; weights are not embedded in exported `.pt` and never committed. |
| Secrets | Repository/release | No `.env`, credentials or tokens are used or required; `.env` is gitignored. |
| Network | Product runtime | ExoCat itself performs no network access. Network is used only by launchers/uv for provisioning packages and Python on first run or update. |

## Input handling details

- EXR files are read as data through OpenImageIO wrappers; colour conversions are never applied.
- Test frames are validated for required input channels; extra channels ignored.
- Paths displayed in previews/done screens are dataset-relative where possible; no path CLI arguments
  are accepted, so `_work` is the only dataset root.
- `.plt`/cache files are written inside `_work/<dataset>/_cache/`; temp verification crops use
  `_temporary/` created in the tool root and are removed after verification.

## Licensing and redistribution

- Project license: Apache-2.0 ([LICENSE](../../LICENSE)); see [NOTICE](../../NOTICE).
- All dependencies use permissive licenses compatible with Apache-2.0 and are installed by uv from
  their original indexes; none are redistributed in the release zip.
- VGG16 weights are ImageNet-trained; policy is off by default, user downloads them, not shipped,
  terms noted in NOTICE and [limitations.md](limitations.md).
- No third-party trademarks or documentation text are copied into the repository; the logo is
  original ASCII art.

## Known risks

- A TorchScript `.pt` loaded from an untrusted source can execute operations; only load models
  produced by a trusted ExoCat/uv pipeline. No hash sidecar is shipped because only the `.pt` is the
  deliverable by design; users should treat it like code.
- Large full-frame inference can exhaust memory (measured in [limitations.md](limitations.md)).
- Development Nuke tests execute local Nuke scripts; they are not shipped and not run in CI.
