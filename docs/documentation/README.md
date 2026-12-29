# ExoCat Documentation

Entry point and coverage map for ExoCat technical documentation. The project is a standalone console tool that reads EXR pairs from `_work/`, trains a U-Net, and exports a verified TorchScript `.pt` artifact.

## Document map

| Document | Contents |
|---|---|
| [overview.md](overview.md) | Purpose, user scenarios, system context, audiences, boundaries. |
| [architecture.md](architecture.md) | Components, control flows, threading/queue, export subprocess boundary, packaging, trust boundaries. |
| [data-model.md](data-model.md) | Folder layout, naming/pairing, validation invariants, norms, run record, settings, checkpoint and cache schemas, events. |
| [interfaces.md](interfaces.md) | CLI commands/flags, exit codes, event schema, TUI keys/screens, `.pt` contract and verification gates. |
| [features/data.md](features/data.md) | Dataset discovery, EXR, pairing, stats, cache, augmentation. |
| [features/training.md](features/training.md) | Model, auto batch/size, schedule, losses, metrics, previews, checkpoints, resume, DDP. |
| [features/export.md](features/export.md) | Export flow, light check, verify gates, predict. |
| [features/ui.md](features/ui.md) | Terminal UI screens, responsive layout, setup/resume forms, keys, plain/JSON reporters. |
| [operations.md](operations.md) | Release layout, launchers/flags, updating, Gatekeeper, troubleshooting and release packaging. |
| [testing.md](testing.md) | Markers, test suites, fixtures, commands, CI, uncovered areas. |
| [security.md](security.md) | Trust boundaries, input handling, subprocess isolation, licensing, risks. |
| [limitations.md](limitations.md) | Deferred features, full-frame memory/time reference, Nuke 17 compatibility constraints, platform and data limits. |
| [open-questions.md](open-questions.md) | Open technical questions outside current contracts. |
| [glossary.md](glossary.md) | Domain and project terms. |
| [decisions/](decisions/) | Architectural decision records (ADR-0001..0006). |

## Coverage map

| Top-level area | Files | Documented in |
|---|---|---|
| Package entry | `src/exocat/__init__.py`, `cli.py` | [interfaces.md](interfaces.md), [operations.md](operations.md) |
| Config/errors/contract | `config.py`, `gpu.py`, `vgg.py`, `errors.py`, `contract.py` | [data-model.md](data-model.md), [glossary.md](glossary.md) |
| Events/formatting | `events.py` | [data-model.md](data-model.md#events), [interfaces.md](interfaces.md#event-stream) |
| Data layer | `data/{shots,exr,stats,dataset,augment,cache}.py` | [features/data.md](features/data.md), [data-model.md](data-model.md) |
| Models | `models/{sizes,blocks,unet,wrapper}.py` | [features/training.md](features/training.md), [interfaces.md](interfaces.md#model-export-contract-pt) |
| Training | `training/{loop,session,losses,metrics,checkpoint,preview,auto,dist,scheduler,runner,worker}.py` | [features/training.md](features/training.md) |
| Export/verify/predict | `export/{torchscript,verify}.py`, `predict.py` | [features/export.md](features/export.md) |
| UI plain/theme/logo | `ui/{plain,theme,logo}.py` | [features/ui.md](features/ui.md) |
| TUI | `ui/tui/{app,screens,controller,workers,widgets}.py` | [features/ui.md](features/ui.md) |
| Launchers/distribution | `run-macos.command`, `run-linux.sh`, `run-windows.bat`, `vgg/`, `envs/export-torch2.7.1/` | [operations.md](operations.md) |
| Tests | `tests/`, including local-only `tests/nuke/` | [testing.md](testing.md) |
| CI | `.github/workflows/ci.yml` | [testing.md](testing.md#ci) |

## Decision records

- [ADR-0001](decisions/ADR-0001-torchscript-export-pin.md) — TorchScript export pinned to torch 2.7.1 in isolated env.
- [ADR-0002](decisions/ADR-0002-data-contract-and-normalisation.md) — data contract and normalisation.
- [ADR-0003](decisions/ADR-0003-training-defaults.md) — training defaults, losses, stages, resume.
- [ADR-0004](decisions/ADR-0004-export-verification-gates.md) — export verification gates and deliverable surface.
- [ADR-0005](decisions/ADR-0005-event-stream-and-tui.md) — event stream, pure TUI renderers, worker queue.
- [ADR-0006](decisions/ADR-0006-distribution-and-launchers.md) — distribution layout and isolated launchers.

## Engineering notes

Technical implementation notes and reference measurements are in [`docs/log/20261226.md`](../log/20261226.md) and [`docs/log/20261227.md`](../log/20261227.md).
