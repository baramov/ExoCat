"""Start-screen logo and wording copied from the approved mockup."""

from __future__ import annotations

from exocat.ui.theme import glyphs

LOGO_LINES: tuple[str, ...] = (
    "  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\\_/\\",
    "  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )",
    "  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <",
    "  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\\",
    "  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|   |_)",
    "  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝",
)
START_COMMAND_LINES: tuple[str, ...] = (
    "  /inspect              scan datasets in _work",
    "  /train                train every dataset, one after another",
    "  /resume <dataset>     continue the newest run, more epochs allowed",
    "  /predict <dataset>    run the final model on frames",
    "  /verify <dataset>     export gates",
    "  /help    /quit",
)
IDLE_LINE_TEMPLATE = "  idle · mps · torch 2.16 · 20 datasets in _work"
TAGLINE_PREFIX = "  EXR pairs -> TorchScript .pt"
LOGO_REQUIRED_WIDTH = max(
    len(line) for line in LOGO_LINES
)  # 64 columns including the two-space margin


def _tagline(version: str) -> str:
    label = "v" + version.lstrip("v")
    return TAGLINE_PREFIX + " " * max(1, 52 - len(TAGLINE_PREFIX) - len(label)) + label


def idle_line(
    version_mode: str,
    device: str,
    torch_version: str,
    dataset_count: int,
    *,
    ascii_mode: bool = False,
) -> str:
    g = glyphs(ascii_mode)
    datasets = "dataset" if dataset_count == 1 else "datasets"
    return (
        f"  {version_mode} {g['separator']} {device} {g['separator']} "
        f"torch {torch_version} {g['separator']} {dataset_count} {datasets} in _work"
    )


def render_start_lines(
    *,
    version: str,
    mode: str,
    device: str,
    torch_version: str,
    dataset_count: int,
    ascii_mode: bool = False,
    term_dumb: bool = False,
    width: int = 80,
) -> list[str]:
    fallback = ascii_mode or term_dumb or width < LOGO_REQUIRED_WIDTH
    if fallback:
        body = [
            f"  EXOCAT  v{version.lstrip('v')}",
            "",
            "  EXR pairs -> TorchScript .pt",
            "",
            *START_COMMAND_LINES,
            "",
        ]
    else:
        body = [
            *LOGO_LINES,
            "",
            _tagline(version),
            "",
            *START_COMMAND_LINES,
            "",
        ]
    body.append(
        idle_line(mode.lower(), device, torch_version, dataset_count, ascii_mode=ascii_mode)
    )
    return body
