"""Start-screen logo and wording copied from the approved mockup."""

from __future__ import annotations

from exocat.ui.theme import glyphs

LOGO_LINES: tuple[str, ...] = (
    "  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\\_/\\",
    "  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )",
    "  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <",
    "  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\\",
    "  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|_|_|_)",
    "  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝",
)
START_MENU_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("inspect", "Inspect", "check datasets and channels"),
    ("train", "Train", "set up and start training"),
    ("resume", "Resume", "continue training runs"),
    ("predict", "Predict", "run the final model on test frames"),
    ("verify", "Verify", "check the exported model"),
    ("selectgpu", "Select GPU", "enable/disable CUDA GPUs"),
    ("previews", "Previews", "browse previews and contact sheets"),
    ("quit", "Quit", "close ExoCat"),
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
    menu_selected: int = 0,
) -> list[str]:
    fallback = ascii_mode or term_dumb or width < LOGO_REQUIRED_WIDTH
    menu = _render_menu(menu_selected, ascii_mode)
    if fallback:
        body = [
            "",
            f"  EXOCAT  v{version.lstrip('v')}",
            "",
            "  EXR pairs -> TorchScript .pt",
            "",
            *menu,
            "",
        ]
    else:
        body = [
            "",
            *LOGO_LINES,
            "",
            _tagline(version),
            "",
            *menu,
            "",
        ]
    body.append(
        idle_line(mode.lower(), device, torch_version, dataset_count, ascii_mode=ascii_mode)
    )
    return body


def _render_menu(selected: int, ascii_mode: bool) -> list[str]:
    g = glyphs(ascii_mode)
    sep = g["separator"]
    if not START_MENU_ITEMS:
        return []
    selected = max(0, min(selected, len(START_MENU_ITEMS) - 1))
    lines = []
    for index, (_key, label, description) in enumerate(START_MENU_ITEMS):
        marker = g["selected"] if index == selected else " "
        lines.append(f"  {marker} {label:<12} {description}")
    lines.append("")
    lines.append(f"  ↑↓ select {sep} enter open {sep} q quit")
    return lines
