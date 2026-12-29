# ExoCat Documentation

Entry point and coverage map for ExoCat technical documentation. ExoCat is a standalone console tool that reads EXR pairs from `_work/`, trains a U-Net, and exports a verified TorchScript `.pt` artifact.

## Document map

| Document | Contents |
|---|---|
| [overview.md](overview.md) | Purpose, user scenarios, system context, audiences, boundaries. |
| [architecture.md](architecture.md) | Components, control flows, worker and export boundaries, packaging, trust boundaries. |
| [data-model.md](data-model.md) | Folder layout, naming/pairing, validation invariants, norms, run record, settings, checkpoint and cache schemas. |
| [interfaces.md](interfaces.md) | CLI commands/flags, exit codes, event schema, TUI keys/screens, `.pt` contract and verification gates. |
| [features/data.md](features/data.md) | Dataset discovery, EXR I/O, pairing, statistics, cache, augmentation. |
| [features/training.md](features/training.md) | Model, auto batch/size, schedule, losses, metrics, previews, checkpoints, resume, multi-GPU queue. |
| [features/export.md](features/export.md) | Export flow, light check, verify gates, predict. |
| [features/ui.md](features/ui.md) | Terminal UI screens, responsive layout, setup/resume forms, keys, plain/JSON reporters. |
| [operations.md](operations.md) | Release layout, launchers/flags, updating, Gatekeeper, troubleshooting, release packaging. |
| [testing.md](testing.md) | Markers, test suites, fixtures, commands, CI, uncovered areas. |
| [security.md](security.md) | Trust boundaries, input handling, subprocess isolation, licensing, risks. |
| [limitations.md](limitations.md) | Deferred features, platform and data limits, runtime and export constraints. |
| [glossary.md](glossary.md) | Domain and project terms. |
| [known_issues.md](known_issues.md) | Current known discrepancies and undocumented limitations. |

## Coverage map

| Top-level area | Files | Documented in |
|---|---|---|
| Package entry | `src/exocat/__init__.py`, `cli.py` | [interfaces.md](interfaces.md), [operations.md](operations.md) |
| Config/errors/contract | `config.py`, `gpu.py`, `vgg.py`, `errors.py`, `contract.py` | [data-model.md](data-model.md), [glossary.md](glossary.md) |
| Events/formatting | `events.py` | [data-model.md](data-model.md#events), [interfaces.md](interfaces.md#event-stream) |
| Data layer | `data/{shots,exr,stats,dataset,augment,cache}.py` | [features/data.md](features/data.md), [data-model.md](data-model.md) |
| Models | `models/{sizes,blocks,unet,wrapper}.py` | [features/training.md](features/training.md), [interfaces.md](interfaces.md#model-export-contract-pt) |
| Training | `training/{loop,session,losses,metrics,checkpoint,preview,auto,scheduler,runner,worker}.py` | [features/training.md](features/training.md) |
| Export/verify/predict | `export/{torchscript,verify}.py`, `predict.py` | [features/export.md](features/export.md) |
| UI plain/theme/logo | `ui/{plain,theme,logo}.py` | [features/ui.md](features/ui.md) |
| TUI | `ui/tui/{app,screens,controller,workers,widgets}.py` | [features/ui.md](features/ui.md) |
| Launchers/distribution | `run-macos.command`, `run-linux.sh`, `run-windows.bat`, `vgg/`, `envs/export-torch2.7.1/` | [operations.md](operations.md) |
| Tests | `tests/`, including local-only `tests/nuke/` | [testing.md](testing.md) |
| CI | `.github/workflows/ci.yml` | [testing.md](testing.md#ci) |
