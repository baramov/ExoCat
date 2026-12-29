# Security

## Assets and trust boundaries

| Boundary | Untrusted side | Controls |
|---|---|---|
| EXR dataset files | User-supplied files in `_work/` | Header/channel/resolution validation before decoding; OpenImageIO errors wrapped as `DataError`/`DatasetError`; no shell execution; root EXR moves are collision-checked and do not overwrite existing files. Marker parsing happens after root EXR files are moved into `input/`; unknown names are then ignored with a warning. |
| Exported `.pt` | TorchScript archive is executable code | Export and `verify` run in the isolated torch 2.7.1 environment; export includes a light eager-vs-script parity check; `verify` checks parity on real crops plus device/dtype/size/contract gates. `predict` loads the model named by `latest_model` in the dataset's run record in the main environment; the recorded filename is not checked to stay inside the dataset's output folder, so a modified run record can point to another `.pt` file. |
| Export subprocess | Main process → separate uv environment | Arguments passed as a list (no shell); environment copied from the parent with `PYTHONPATH` and `UV_PROJECT_ENVIRONMENT` overrides; JSON result parsed from the final stdout line; non-zero exit surfaces stderr tail as an error. |
| Launcher downloads | uv release archive and locked packages | HTTPS download from `https://github.com/astral-sh/uv/releases/latest/download/` for uv and from locked package indexes via uv; first install and updates require user confirmation in a terminal or an explicit `--setup`/`--yes` flag; free disk space is checked; uv extraction happens inside a temp folder under `runtime/uv` and only the uv binary is moved out; `--offline` forbids network access and fails clearly. |
| Model weights | Optional perceptual VGG16 weights, user supplied | Not downloaded automatically; read from `vgg/vgg16-397923af.pth` in the working folder or an explicit path; conv1_1 shape is validated; user weights under `vgg/` are git-ignored, are not embedded in exported `.pt` and are not committed. |
| Secrets | Repository/release | No `.env`, credentials or tokens are used or required; no secret files are part of the release. |
| Network | Product runtime | ExoCat itself performs no network access. Network is used only by launchers/uv for provisioning packages and Python on first run or update. |

## Input handling details

- EXR files are read as data through OpenImageIO wrappers; color conversions are not applied.
- Test frames are validated for required input channels; extra channels ignored.
- Paths displayed in previews/done screens are relative to the current working directory where possible; no path CLI arguments are accepted, so `_work/` under the current working directory is the only dataset root.
- Cache files are written inside `_work/<dataset>/_cache/`; temporary verification crops use `_temporary/` under the current working directory and are removed after verification (best-effort).

## Licensing and redistribution

- Project license: Apache-2.0 ([LICENSE](../../LICENSE)); see [NOTICE](../../NOTICE).
- Dependencies are installed by uv from their original package indexes and are not redistributed in the release zip; each dependency keeps its own license.
- VGG16 weights are trained on ImageNet; they are not shipped and not embedded in `.pt`. The user downloads them separately and accepts their terms; see `NOTICE` and [limitations.md](limitations.md).
- The logo is ASCII art defined in [`src/exocat/ui/logo.py`](../../src/exocat/ui/logo.py); no third-party documentation text is included.

## Known risks

- A TorchScript `.pt` loaded from an untrusted source can execute operations; only load models produced by a trusted ExoCat/uv pipeline. No hash sidecar is shipped because only the `.pt` is the deliverable; users should treat it like code.
- Large full-frame inference can exhaust memory; see [limitations.md](limitations.md).
