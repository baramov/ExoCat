"""Pure screen renderers for the TUI, matching the approved mockups."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text

from exocat.config import Settings
from exocat.data.dataset import InspectEntry
from exocat.events import Event, format_log_lines
from exocat.ui.theme import PALETTE, fit_middle, fit_tail, glyphs, pad_cell

BOX_CHARS = set("╭╮╰╯│├┤─┬┴┼")
STATUS_ROLES = {
    "✓": "success",
    "✗": "error",
    "●": "accent",
    "○": "muted",
    "▸": "accent",
}


@dataclass
class SetupRow:
    name: str
    status: str
    pairs: int | None
    tests: int | None
    width: int | None
    height: int | None
    settings: Settings = field(default_factory=Settings)
    device: str = "mps"
    edited: bool = False


@dataclass
class SetupState:
    rows: list[SetupRow]
    selected: int = 0
    form_focus: bool = False
    field_index: int = 0
    device: str = "mps"
    input_text: str = ""
    ascii_mode: bool = False
    locked: bool = False


@dataclass
class ResumeState:
    dataset: str
    suffix: str
    old_settings: Settings
    new_epochs: int
    new_interval: int
    new_gpu: int | str = "auto"
    field_index: int = 0
    input_text: str = ""
    ascii_mode: bool = False


@dataclass
class GpuEntry:
    index: int
    name: str
    memory_gb: float = 0.0
    enabled: bool = True


@dataclass
class GpuSelectState:
    entries: list[GpuEntry]
    selected: int = 0
    ascii_mode: bool = False


@dataclass
class InspectState:
    entries: list[InspectEntry]
    scroll: int = 0
    note_scroll: int = 0
    input_text: str = ""
    ascii_mode: bool = False


@dataclass
class TrainingDatasetRow:
    name: str
    status: str
    detail: str = ""


@dataclass
class TrainingState:
    version: str
    dataset: str
    device: str
    events: list[Event] = field(default_factory=list)
    datasets: list[TrainingDatasetRow] = field(default_factory=list)
    epoch: int = 0
    total_epochs: int = 1
    step: int = 0
    total_steps: int = 1
    loss: float = 0.0
    sparkline: str = ""
    sparkline_values: list[float] = field(default_factory=list)
    loss_first: float = 0.0
    loss_last: float = 0.0
    psnr: float = 0.0
    baseline_psnr: float = 0.0
    delta: float = 0.0
    speed: float = 0.0
    eta_seconds: float | None = None
    stage: int = 3
    stage_count: int = 3
    stage_label: str = "full res"
    memory_used_gb: float = 0.0
    memory_total_gb: float = 0.0
    batch: int = 1
    crop: int = 256
    amp: str = "fp32"
    torch_version: str = "2.16"
    elapsed_seconds: float = 0.0
    input_text: str = ""
    ascii_mode: bool = False
    log_scroll: int = 0


@dataclass
class DoneRow:
    dataset: str
    status: str
    psnr: float | None = None
    baseline: float | None = None
    delta: float | None = None
    epochs: int | None = None
    elapsed_seconds: float | None = None
    note: str = ""
    model_path: str = ""
    can_resume: bool = True


@dataclass
class DoneState:
    rows: list[DoneRow]
    selected: int = 0
    input_text: str = ""
    ascii_mode: bool = False


@dataclass
class ErrorState:
    dataset: str
    message: str
    hint: str | None = None
    ascii_mode: bool = False


@dataclass
class PreviewFile:
    name: str
    description: str = ""


@dataclass
class PreviewsState:
    dataset: str
    preview_folder: str
    previews: list[PreviewFile] = field(default_factory=list)
    sheets_folder: str = ""
    sheets: list[PreviewFile] = field(default_factory=list)
    selected: int = 0
    ascii_mode: bool = False
    input_text: str = ""


@dataclass
class HelpState:
    ascii_mode: bool = False


def _g(ascii_mode: bool) -> dict[str, str]:
    return glyphs(ascii_mode)


def _ellipsis(ascii_mode: bool) -> str:
    return "..." if ascii_mode else "…"


def _top_border(label: str, width: int) -> str:
    fill = max(0, width - 5 - cell_len(label))
    return "╭─ " + label + " " + "─" * fill + "╮"


def _divider(width: int) -> str:
    return "├" + "─" * max(0, width - 2) + "┤"


def _box_line(content: str, width: int) -> str:
    inner = max(1, width - 4)
    return "│ " + pad_cell(content, inner) + " │"


def _bottom_border(width: int, left: str = "", right: str = "") -> str:
    if not left and not right:
        return "╰" + "─" * max(0, width - 2) + "╯"
    if not right:
        available = max(0, width - 5)
        left = fit_tail(left, available, ellipsis="…").rstrip()
        prefix = "╰─ " + left + " "
        fill = max(0, width - cell_len(prefix) - 1)
        return prefix + "─" * fill + "╯"
    prefix = "╰─ " + left + " "
    suffix = " " + right + " ─╯"
    fill = max(0, width - cell_len(prefix) - cell_len(suffix))
    return prefix + "─" * fill + suffix


def _boxed(
    width: int,
    label: str,
    body: list[str],
    *,
    footer_left: str = "",
    footer_right: str = "",
) -> list[str]:
    lines = [_top_border(label, width)]
    lines.extend(_box_line(line, width) for line in body)
    lines.append(_bottom_border(width, footer_left, footer_right))
    return lines


@dataclass(frozen=True)
class _Column:
    key: str
    width: int
    align: str = "left"


def _fit_columns(
    columns: list[_Column],
    rows: list[dict[str, str]],
    headers: dict[str, str],
    inner_width: int,
    drop_order: tuple[str, ...],
    ellipsis: str,
) -> list[str]:
    active = list(columns)
    for key in drop_order:
        if sum(col.width for col in active) <= inner_width:
            break
        active = [col for col in active if col.key != key]

    def render_row(cells: dict[str, str]) -> str:
        parts: list[str] = []
        for col in active:
            value = cells.get(col.key, "")
            align = col.align
            if col.key in {"name", "dataset", "note", "in", "out"}:
                if col.key in {"note", "out", "in", "status"}:
                    text = fit_tail(value, col.width, ellipsis=ellipsis, align=align)
                elif col.key in {"name", "dataset"}:
                    text = fit_middle(value, max(1, col.width - 1), ellipsis=ellipsis) + " "
                else:
                    text = fit_middle(value, col.width, ellipsis=ellipsis)
            else:
                text = pad_cell(value, col.width, align=align)
            parts.append(text)
        line = "".join(parts)
        if cell_len(line) < inner_width:
            line += " " * (inner_width - cell_len(line))
        return line

    result = [render_row(headers)]
    result.extend(render_row(row) for row in rows)
    return result


def _visible_window(count: int, selected: int, size: int = 6) -> tuple[int, int]:
    if count <= size:
        return 0, count
    start = max(0, min(selected - 2, count - size))
    return start, start + size


def _range_label(start: int, end: int, total: int, ascii_mode: bool) -> str:
    dash = "-" if ascii_mode else "–"
    return f"{start + 1}{dash}{end} of {total}"


def _list_header(left: str, right: str, inner_width: int) -> str:
    right_width = cell_len(right)
    left_width = inner_width - right_width
    return fit_tail(left, left_width, align="left") + pad_cell(right, right_width)


def _on_off(value: bool) -> str:
    return "on" if value else "off"


def _setup_table(
    state: SetupState,
    inner_width: int,
    g: dict[str, str],
    ellipsis: str,
) -> list[str]:
    columns = [
        _Column("markers", 3),
        _Column("name", 15),
        _Column("status", 11),
        _Column("pairs", 5, "right"),
        _Column("gap_a", 2),
        _Column("test", 4, "right"),
        _Column("gap_b", 1),
        _Column("size", 12),
        _Column("epochs", 10),
        _Column("ckpt", 4, "right"),
        _Column("gap_c", 1),
        _Column("model", 20),
    ]
    headers = {
        "markers": "   ",
        "name": "NAME",
        "status": "STATUS",
        "pairs": "PAIRS",
        "gap_a": "  ",
        "test": "TEST",
        "gap_b": " ",
        "size": "SIZE",
        "epochs": "EPOCHS",
        "ckpt": "CKPT",
        "gap_c": " ",
        "model": "MODEL",
    }
    start, end = _visible_window(len(state.rows), state.selected)
    visible = state.rows[start:end]
    rows: list[dict[str, str]] = []
    for offset, row in enumerate(visible):
        index = start + offset
        selected_mark = g["selected"] if index == state.selected else " "
        edited_mark = g["edited"] if row.edited else " "
        empty = row.status == "empty"
        size = f"{row.width}x{row.height}" if row.width and row.height else "-"
        rows.append(
            {
                "markers": f"{selected_mark}{edited_mark} ",
                "name": row.name,
                "status": row.status,
                "pairs": "-" if row.pairs is None else str(row.pairs),
                "gap_a": "  ",
                "test": "-" if row.tests is None else str(row.tests),
                "gap_b": " ",
                "size": size,
                "epochs": "defaults" if empty else str(row.settings.epochs),
                "ckpt": "-" if empty else str(row.settings.checkpoint_interval),
                "gap_c": " ",
                "model": "-" if empty else row.settings.model_size,
            }
        )
    table = _fit_columns(columns, rows, headers, inner_width, ("size", "test", "model"), ellipsis)
    range_text = _range_label(start, end, len(state.rows), state.ascii_mode)
    return [_list_header("DATASETS", range_text, inner_width)] + table


def _form_group(label: str, value: str) -> str:
    return f"{label:<17} {value:<10}"


def _mark_selected_value(value: str, active: bool) -> str:
    if not active:
        return value
    inner = value if len(value) <= 8 else value[:8]
    return f"[{inner}]"


def _setup_form(state: SetupState, g: dict[str, str]) -> list[str]:
    if not state.rows:
        return ["SETTINGS", ""] + [""] * 5 + ["    "]
    row = state.rows[min(state.selected, len(state.rows) - 1)]
    s = row.settings
    device = row.device if s.device == "auto" else s.device
    sep = g["separator"]
    plus_minus = "+/-" if state.ascii_mode else "±"
    active = state.field_index if state.form_focus else -1

    def value(index: int, text: str) -> str:
        return _mark_selected_value(text, index == active)

    lines = [f"SETTINGS {sep} {row.name}"]
    lines.append(
        _form_row(
            ("epochs", value(0, str(s.epochs))),
            ("model size", value(1, s.model_size)),
            ("perceptual loss", value(2, _on_off(s.perceptual_loss))),
        )
    )
    lines.append(
        _form_row(
            ("checkpoint every", value(3, str(s.checkpoint_interval))),
            ("batch size", value(4, str(s.batch_size))),
            ("EMA", value(5, _on_off(s.ema))),
        )
    )
    lines.append(
        _form_row(
            ("crop size", value(6, str(s.crop_size))),
            ("loss domain", value(7, s.loss_domain)),
            ("resolution stages", value(8, _on_off(s.resolution_stages))),
        )
    )
    lines.append(
        _form_row(
            ("seed", value(9, str(s.seed))),
            ("symlog b", value(10, f"{s.symlog_b:g}")),
            ("cache", value(11, _on_off(s.cache))),
        )
    )
    lines.append(
        _form_row(
            ("augmentations", value(12, _on_off(s.augmentations))),
            ("device", value(13, device)),
            ("gpu", value(14, str(s.gpu))),
        )
    )
    lines.append(f"    flip 0.5 {sep} rot90 0.5 {sep} exposure {plus_minus}1 stop 0.5")
    return lines


def _form_row(
    first: tuple[str, str],
    second: tuple[str, str],
    third: tuple[str, str] | None,
) -> str:
    left = _form_group(*first)
    middle = _form_group(*second)
    right = _form_group(*third) if third is not None else ""
    line = "  " + left + " " + middle + (" " + right if right else "")
    return line


def render_setup(state: SetupState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    plural = "dataset" if len(state.rows) == 1 else "datasets"
    title = f"SETUP {g['separator']} {len(state.rows)} {plural} in _work"
    table = _setup_table(state, inner_width, g, ellipsis)
    form = _setup_form(state, g)
    form.append("")
    form.append("> " + state.input_text)
    if state.form_focus:
        footer = (
            f"↑↓ dataset {g['separator']} ←→ field {g['separator']} space/+/- change "
            f"{g['separator']} ctrl+r reset {g['separator']} enter start {g['separator']} esc"
        )
    else:
        footer = (
            f"↑↓ dataset {g['separator']} tab settings {g['separator']} ctrl+a copy "
            f"{g['separator']} ctrl+r reset {g['separator']} enter start {g['separator']} esc"
        )
    lines = [_top_border(f"exocat ─ {title}", width)]
    lines.extend(_box_line(line, width) for line in table)
    lines.append(_divider(width))
    lines.extend(_box_line(line, width) for line in form)
    lines.append(_bottom_border(width, footer))
    return lines


def render_resume(state: ResumeState, *, width: int = 92) -> list[str]:
    g = _g(state.ascii_mode)
    sep = g["separator"]
    old = state.old_settings
    lines = [f"  {'epochs':<17} {state.new_epochs}"]
    if state.new_epochs != old.epochs:
        lines[0] += f"   (was {old.epochs})"
    lines.append(f"  {'checkpoint every':<17} {state.new_interval}")
    gpu_line = f"  {'gpu':<17} {state.new_gpu}"
    if state.new_gpu != old.gpu:
        gpu_line += f"   (was {old.gpu})"
    lines.append(gpu_line)
    lines.append("")
    lines.append("  locked by the run record:")
    loss_label = f"{old.loss_domain} L1"
    locked = (
        f"  model size {old.model_size} {sep} batch {old.batch_size} {sep} "
        f"crop {old.crop_size} {sep} {loss_label} {sep} "
        f"stages {_on_off(old.resolution_stages)} {sep} cache {_on_off(old.cache)} {sep} "
        f"seed {old.seed}"
    )
    lines.append(locked)
    lines.append("")
    lines.append("> " + state.input_text)
    return _boxed(
        width,
        f"exocat ─ RESUME {sep} {state.dataset} {sep} run {state.suffix}",
        lines,
        footer_left=f"enter resume {sep} esc cancel",
    )


def _format_memory_gb(value: float) -> str:
    if value >= 10:
        return f"{value:.0f} GB"
    return f"{value:.1f} GB"


def render_gpu_select(state: GpuSelectState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    total = len(state.entries)
    enabled_count = sum(1 for entry in state.entries if entry.enabled)
    start, end = _visible_window(total, state.selected)
    range_text = _range_label(start, end, total, state.ascii_mode)
    body = [_list_header("GPUS", range_text, inner_width)]
    for offset, entry in enumerate(state.entries[start:end]):
        index = start + offset
        marker = g["selected"] if index == state.selected else " "
        check = g["done"] if entry.enabled else g["queued"]
        status = "enabled" if entry.enabled else "disabled"
        prefix = f"{marker} {check} {pad_cell(f'GPU {entry.index}', 8)} "
        memory = pad_cell(_format_memory_gb(entry.memory_gb), 8, align="right")
        suffix = f"{memory} {pad_cell(status, 8)}"
        name_width = max(8, inner_width - cell_len(prefix) - cell_len(suffix) - 1)
        line = prefix + fit_middle(entry.name, name_width, ellipsis=ellipsis) + " " + suffix
        body.append(line)
    body.append("")
    body.append("at least one GPU stays enabled")
    body.append("")
    sep = g["separator"]
    title = f"SELECT GPU {sep} {enabled_count} of {total} enabled"
    footer = f"↑↓ select {sep} space toggle {sep} enter/esc save and back"
    return _boxed(width, f"exocat ─ {title}", body, footer_left=footer)


def _channels_short(channels: list[str], width: int, ellipsis: str) -> str:
    if not channels:
        return "-"
    text = " ".join(channels)
    if len(channels) <= 4 and cell_len(text) <= width:
        return pad_cell(text, width)
    max_shown = min(4, len(channels))
    for count in range(max_shown, 0, -1):
        remaining = len(channels) - count
        candidate = " ".join(channels[:count])
        if remaining > 0:
            candidate += f" +{remaining}"
        if cell_len(candidate) <= width:
            return pad_cell(candidate, width)
    return fit_tail(channels[0], width, ellipsis=ellipsis)


def _inspect_notes(entries: list[InspectEntry]) -> list[str]:
    notes: list[str] = []
    for entry in entries:
        for note in entry.notes:
            notes.append(f"{entry.name}: {note}")
    return notes


def _inspect_table(
    state: InspectState,
    inner_width: int,
    ellipsis: str,
) -> list[str]:
    columns = [
        _Column("dataset", 15),
        _Column("status", 11),
        _Column("pairs", 5, "right"),
        _Column("gap_a", 2),
        _Column("test", 4, "right"),
        _Column("gap_b", 1),
        _Column("size", 12),
        _Column("dtype", 7),
        _Column("in", 16),
        _Column("out", 15),
    ]
    headers = {
        "dataset": "DATASET",
        "status": "STATUS",
        "pairs": "PAIRS",
        "gap_a": "  ",
        "test": "TEST",
        "gap_b": " ",
        "size": "SIZE",
        "dtype": "DTYPE",
        "in": "IN",
        "out": "OUT",
    }
    start = max(0, min(state.scroll, max(0, len(state.entries) - 6)))
    visible = state.entries[start : start + 6]
    rows: list[dict[str, str]] = []
    for entry in visible:
        size = f"{entry.width}x{entry.height}" if entry.width and entry.height else "-"
        rows.append(
            {
                "dataset": entry.name,
                "status": entry.status,
                "pairs": "-" if entry.pairs is None else str(entry.pairs),
                "gap_a": "  ",
                "test": "-" if entry.tests is None else str(entry.tests),
                "gap_b": " ",
                "size": size,
                "dtype": entry.dtype or "-",
                "in": _channels_short(entry.channels_in, 16, ellipsis),
                "out": _channels_short(entry.channels_out, 15, ellipsis),
            }
        )
    table = _fit_columns(columns, rows, headers, inner_width, ("size", "test", "dtype"), ellipsis)
    end = start + len(visible)
    range_text = _range_label(start, end, len(state.entries), state.ascii_mode)
    return [_list_header("DATASETS", range_text, inner_width)] + table


def _inspect_footer_text(entries: list[InspectEntry], ascii_mode: bool) -> str:
    g = _g(ascii_mode)
    dtype = next((entry.dtype for entry in entries if entry.dtype), "mixed")
    return f"↑↓ scroll {g['separator']} /train to start {g['separator']} exr {dtype} {g['separator']} ACEScg"


def render_inspect(state: InspectState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    body = _inspect_table(state, inner_width, ellipsis)
    notes = _inspect_notes(state.entries)
    body.append("")
    visible_notes = notes[state.note_scroll : state.note_scroll + 4]
    for note in visible_notes:
        body.append(fit_tail(f"{g['skipped']} {note}", inner_width, ellipsis=ellipsis))
    hidden = len(notes) - state.note_scroll - len(visible_notes)
    if hidden > 0:
        body.append(
            fit_tail(
                f"{g['skipped']} +{hidden} more, scroll with ↑↓",
                inner_width,
                ellipsis=ellipsis,
            )
        )
    if state.input_text:
        body.append("> " + state.input_text)
    return _boxed(
        width,
        f"exocat ─ INSPECT {g['separator']} _work",
        body,
        footer_left=_inspect_footer_text(state.entries, state.ascii_mode),
    )


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _sparkline_text(state: TrainingState, ascii_mode: bool) -> str:
    if state.sparkline:
        return state.sparkline
    values = state.sparkline_values[-16:]
    if not values:
        return " " * 16
    chars = "_.-=+*#" if ascii_mode else "▁▂▃▄▅▆▇"
    low, high = min(values), max(values)
    span = high - low
    if span <= 0:
        return chars[0] * len(values)
    out = []
    for value in values:
        index = int(round((value - low) / span * (len(chars) - 1)))
        out.append(chars[max(0, min(index, len(chars) - 1))])
    return "".join(out)


def _format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _train_left_lines_compact(state: TrainingState, left_width: int) -> list[str]:
    g = _g(state.ascii_mode)
    sep = g["separator"]
    bar_width = max(4, min(24, left_width - 22))
    ratio = state.epoch / state.total_epochs if state.total_epochs else 0.0
    filled = int(ratio * bar_width)
    bar = "█" * filled + "░" * (bar_width - filled)
    percent = int(round(ratio * 100))
    line1 = f"epoch  {bar}  {state.epoch}/{state.total_epochs}   {percent}%"
    step_text = _format_count(state.step)
    total_text = _format_count(state.total_steps)
    if state.eta_seconds is not None:
        eta_text = _format_eta(state.eta_seconds)
    elif state.speed > 0:
        eta_text = _format_eta((state.total_steps - state.step) / state.speed)
    else:
        eta_text = "-"
    left2 = f"step   {step_text} / {total_text}"
    line2 = left2.ljust(max(0, min(37, left_width - 10))) + f"ETA {eta_text}"
    spark = _sparkline_text(state, state.ascii_mode)
    line3 = f"loss   {state.loss:.4f}   {spark}   {state.loss_first:.4f} -> {state.loss_last:.4f}"
    line4 = (
        f"psnr   {state.psnr:.1f} dB     baseline {state.baseline_psnr:.1f} dB"
        f"     {state.delta:+.1f}"
    )
    line5 = (
        f"speed  {state.speed:.1f} it/s    stage {state.stage}/{state.stage_count} "
        f"{sep} {state.stage_label}"
    )
    line6 = (
        f"mem    {state.memory_used_gb:.1f} / {state.memory_total_gb:.0f} GB    "
        f"batch {state.batch} {sep} crop {state.crop}"
    )
    return [
        fit_tail(line, left_width, ellipsis=_ellipsis(state.ascii_mode))
        for line in (line1, line2, line3, line4, line5, line6)
    ]


def _train_left_lines(state: TrainingState, left_width: int) -> list[str]:
    if left_width < 52:
        return _train_left_lines_compact(state, left_width)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    sep = g["separator"]
    context_col = 24
    detail_col = 34
    spark_col = 16
    spark_width = 16
    bar_width = detail_col - 9
    ratio = state.epoch / state.total_epochs if state.total_epochs else 0.0
    filled = int(ratio * bar_width)
    bar = "█" * filled + "░" * (bar_width - filled)
    percent_text = f"{int(round(ratio * 100))}%"
    progress = f"{_format_count(state.epoch)} / {_format_count(state.total_epochs)}"
    epoch_prefix = f"epoch  {bar}  {progress}  "
    line1 = epoch_prefix + percent_text
    percent_col = cell_len(epoch_prefix)
    step_text = _format_count(state.step)
    total_text = _format_count(state.total_steps)
    if state.eta_seconds is not None:
        eta_text = _format_eta(state.eta_seconds)
    elif state.speed > 0:
        eta_text = _format_eta((state.total_steps - state.step) / state.speed)
    else:
        eta_text = "-"
    line2 = pad_cell(f"step   {step_text} / {total_text}", detail_col) + f"ETA {eta_text}"
    spark = pad_cell(_sparkline_text(state, state.ascii_mode), spark_width)
    line3 = (
        pad_cell(f"loss   {state.loss:.4f}", spark_col)
        + spark
        + "  "
        + f"{state.loss_first:.4f} -> {state.loss_last:.4f}"
    )
    baseline = f"baseline {state.baseline_psnr:.1f} dB"
    psnr_prefix = pad_cell(f"psnr   {state.psnr:.1f} dB", context_col) + baseline
    delta_text = f"{state.delta:+.1f}"
    delta_gap = max(1, percent_col - 1 - cell_len(psnr_prefix))
    line4 = psnr_prefix + " " * delta_gap + delta_text
    line5 = pad_cell(f"speed  {state.speed:.1f} it/s", context_col) + (
        f"stage {state.stage}/{state.stage_count} {sep} {state.stage_label}"
    )
    line6 = (
        pad_cell(
            f"mem    {state.memory_used_gb:.1f} / {state.memory_total_gb:.0f} GB",
            context_col,
        )
        + f"batch {state.batch} {sep} crop {state.crop}"
    )
    return [
        fit_tail(line, left_width, ellipsis=ellipsis)
        for line in (line1, line2, line3, line4, line5, line6)
    ]


def _panel_rows(state: TrainingState) -> list[tuple[str, str, str]]:
    current_index = 0
    for index, row in enumerate(state.datasets):
        if row.name == state.dataset:
            current_index = index
            break
    current = (
        state.datasets[current_index]
        if state.datasets
        else TrainingDatasetRow(state.dataset, "training", "0%")
    )
    others = [row for i, row in enumerate(state.datasets) if i != current_index]
    finished = [row for row in others if row.status in {"done", "failed"}]
    skipped = [row for row in others if row.status == "skipped"]
    shown: list[TrainingDatasetRow] = list(reversed(finished))[:2]
    if len(shown) < 2:
        for row in skipped:
            if len(shown) < 2:
                shown.append(row)
    rows: list[tuple[str, str, str]] = [(current.name, "training", current.detail)]
    for row in shown:
        rows.append((row.name, row.status, row.detail))
    while len(rows) < 3:
        rows.append(("", "", ""))
    rows.append(_panel_counters(others, state.ascii_mode) if len(others) > 2 else ("", "", ""))
    return rows


def _panel_counters(others: list[TrainingDatasetRow], ascii_mode: bool) -> tuple[str, str, str]:
    g = glyphs(ascii_mode)
    done_count = sum(1 for row in others if row.status == "done")
    queued_count = sum(1 for row in others if row.status in {"queued", "pending"})
    skipped_count = sum(1 for row in others if row.status == "skipped")
    failed_count = sum(1 for row in others if row.status == "failed")
    parts: list[str] = []
    if done_count:
        parts.append(f"{g['done']} {done_count} done")
    if failed_count:
        parts.append(f"{g['failed']} {failed_count} failed")
    if skipped_count:
        parts.append(f"{g['skipped']} {skipped_count} skipped")
    if queued_count or not parts:
        parts.append(f"{g['queued']} {queued_count} queued")
    return ("__counters__", "", f" {g['separator']} ".join(parts))


def _panel_row_line(entry: tuple[str, str, str], right_width: int, ascii_mode: bool) -> str:
    name, status, detail = entry
    if name == "__counters__":
        return pad_cell(detail, right_width)
    if not name:
        return " " * right_width
    g = _g(ascii_mode)
    glyph = {
        "training": g["running"],
        "done": g["done"],
        "failed": g["failed"],
        "skipped": g["queued"],
        "queued": g["queued"],
    }.get(status, " ")
    gaps = {
        "training": "   ",
        "done": "     ",
        "skipped": "   ",
        "failed": "   ",
        "queued": "   ",
    }
    gap = gaps.get(status, "   ")
    name_field = fit_middle(name, 8, ellipsis=_ellipsis(ascii_mode)) + " "
    text = f"{glyph} {name_field}{status}{gap}{detail}"
    return fit_tail(text, right_width, ellipsis=_ellipsis(ascii_mode))


def _train_right_lines(state: TrainingState, right_width: int) -> list[str]:
    g = _g(state.ascii_mode)
    count = len(state.datasets)
    index = 0
    for i, row in enumerate(state.datasets):
        if row.name == state.dataset:
            index = i + 1
            break
    header = _list_header("DATASETS", f"{index} of {count}", right_width)
    panel_rows = _panel_rows(state)
    lines = [header]
    for entry in panel_rows[:4]:
        lines.append(_panel_row_line(entry, right_width, state.ascii_mode))
    hardware = (
        f"{state.device} {g['separator']} torch {state.torch_version} {g['separator']} {state.amp}"
    )
    lines.append(fit_tail(hardware, right_width, ellipsis=_ellipsis(state.ascii_mode)))
    return lines


def _wrap_path_lines(path: str, width: int) -> list[str]:
    if cell_len(path) <= width:
        return [path]
    chunks: list[str] = []
    remaining = path
    while cell_len(remaining) > width:
        cut = width
        while cut > 0 and cell_len(remaining[:cut]) > width:
            cut -= 1
        chunks.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        chunks.append(remaining)
    return chunks


def render_training(
    state: TrainingState, *, width: int = 92, height: int | None = None
) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    log_lines: list[str] = []
    for event in state.events:
        log_lines.extend(format_log_lines(event, width=inner_width))
    if height is not None:
        log_height = max(1, height - 11)
        if len(log_lines) > log_height:
            start = max(0, len(log_lines) - log_height - state.log_scroll)
            log_lines = log_lines[start : start + log_height]
        if state.log_scroll:
            log_lines = log_lines[:log_height]
    log_lines = [
        fit_tail(line, inner_width, ellipsis=_ellipsis(state.ascii_mode)) for line in log_lines
    ]
    right_width = 29 if inner_width >= 60 else max(10, inner_width // 3)
    left_width = inner_width - right_width - 2
    left = _train_left_lines(state, left_width)
    right = _train_right_lines(state, right_width)
    separator = "│"
    panel_rows = [
        fit_tail(left[i], left_width) + separator + " " + pad_cell(right[i], right_width)
        for i in range(6)
    ]
    lines = [
        _top_border(
            f"exocat {state.version} ─ TRAIN {g['separator']} {state.dataset} {g['separator']} {state.device}",
            width,
        )
    ]
    lines.extend(_box_line(item, width) for item in log_lines)
    lines.append("├" + "─" * (left_width + 1) + "┬" + "─" * (right_width + 2) + "┤")
    lines.extend(_box_line(item, width) for item in panel_rows)
    lines.append("├" + "─" * (left_width + 1) + "┴" + "─" * (right_width + 2) + "┤")
    lines.append(_box_line("> " + state.input_text, width))
    footer = f"ctrl+c stop {g['separator']} ctrl+p commands {g['separator']} ? help"
    lines.append(_bottom_border(width, footer, _format_duration(state.elapsed_seconds)))
    return lines


def _done_row_cells(row: DoneRow, g: dict[str, str]) -> dict[str, str]:
    indicator = (
        g["done"]
        if row.status == "done"
        else g["failed"]
        if row.status == "failed"
        else g["skipped"]
    )
    done = row.status == "done"
    return {
        "indicator": indicator,
        "space": " ",
        "dataset": row.dataset,
        "psnr": f"{row.psnr:.1f} dB" if done and row.psnr is not None else "-",
        "baseline": f"{row.baseline:.1f}" if done and row.baseline is not None else "-",
        "delta": f"{row.delta:+.1f}" if done and row.delta is not None else "-",
        "epochs": f"{row.epochs} ep" if done and row.epochs is not None else "-",
        "time": _format_duration(row.elapsed_seconds)
        if done and row.elapsed_seconds is not None
        else "-",
        "note": row.note,
    }


def _done_counts(rows: list[DoneRow]) -> tuple[int, int, int]:
    return (
        sum(1 for row in rows if row.status == "done"),
        sum(1 for row in rows if row.status == "failed"),
        sum(1 for row in rows if row.status == "skipped"),
    )


def render_done(state: DoneState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    fixed = [
        ("indicator", 1),
        ("space", 1),
        ("dataset", 15),
        ("psnr", 12),
        ("baseline", 10),
        ("delta", 8),
        ("epochs", 9),
        ("time", 10),
    ]
    note_width = max(4, inner_width - sum(width for _, width in fixed))
    headers = {
        "indicator": " ",
        "space": " ",
        "dataset": "DATASET",
        "psnr": "PSNR",
        "baseline": "BASELINE",
        "delta": "DELTA",
        "epochs": "EPOCHS",
        "time": "TIME",
        "note": "NOTE",
    }
    columns = [_Column(key, width) for key, width in fixed] + [_Column("note", note_width)]
    start, end = _visible_window(len(state.rows), state.selected)
    visible = state.rows[start:end]
    cells = [_done_row_cells(row, g) for row in visible]
    table = _fit_columns(columns, cells, headers, inner_width, (), ellipsis)
    range_text = _range_label(start, end, len(state.rows), state.ascii_mode)
    body = list(table)
    body.append(pad_cell(range_text, inner_width, align="right"))
    body.append("")
    selected_row = state.rows[state.selected] if state.rows else None
    if selected_row is not None:
        body.append(f"selected: {selected_row.dataset}")
        if selected_row.model_path:
            body.extend(_wrap_path_lines(selected_row.model_path, inner_width))
        if selected_row.can_resume:
            body.append(f"more epochs:  /resume {selected_row.dataset}")
    if state.input_text:
        body.append("> " + state.input_text)
    done_count, failed_count, skipped_count = _done_counts(state.rows)
    sep = g["separator"]
    title = (
        f"DONE {sep} {done_count} done {sep} {failed_count} failed {sep} {skipped_count} skipped"
    )
    footer = f"ctrl+r resume last {sep} ↑↓ select {sep} q quit"
    return _boxed(width, f"exocat ─ {title}", body, footer_left=footer)


def render_error(state: ErrorState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    body = _wrap_path_lines(state.message, inner_width)
    if state.hint:
        body.append("")
        body.extend(_wrap_path_lines(f"hint: {state.hint}", inner_width))
    return _boxed(width, f"✗ {state.dataset}", body)


def render_previews(state: PreviewsState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    body: list[str] = []
    body.extend(_wrap_path_lines(state.preview_folder, inner_width))
    for item in state.previews:
        name = fit_middle(item.name, 24, ellipsis=ellipsis)
        desc = fit_tail(item.description, inner_width - 26, ellipsis=ellipsis)
        body.append("  " + name + desc)
    if state.sheets_folder:
        body.extend(_wrap_path_lines(state.sheets_folder, inner_width))
        for item in state.sheets:
            name = fit_middle(item.name, 24, ellipsis=ellipsis)
            desc = (
                fit_tail(item.description, inner_width - 26, ellipsis=ellipsis)
                if item.description
                else ""
            )
            body.append("  " + name + desc)
    if state.input_text:
        body.append("> " + state.input_text)
    sep = g["separator"]
    title = f"PREVIEWS {sep} {state.dataset}"
    return _boxed(
        width,
        f"exocat ─ {title}",
        body,
        footer_left=f"enter open in system viewer {sep} esc back",
    )


HELP_KEYS = [
    ("ctrl+c", "stop run, save checkpoint"),
    ("ctrl+p", "command palette"),
    ("ctrl+l", "focus log"),
    ("tab", "next panel"),
    ("ctrl+a", "copy settings to all datasets"),
    ("ctrl+r", "reset settings / resume on done"),
    ("↑↓", "select dataset"),
    ("?", "this help"),
    ("q", "quit"),
]
HELP_COMMANDS = [
    "/inspect",
    "/train",
    "/resume <dataset>",
    "/predict <dataset>",
    "/verify <dataset>",
    "/selectgpu",
    "/preview",
    "/quit",
]


def render_help(state: HelpState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    left_width = 57
    right_width = inner_width - left_width - 2
    rows = max(len(HELP_KEYS), len(HELP_COMMANDS))
    body = [_column_split("KEYS", "COMMANDS", left_width, right_width)]
    body.append("__DIVIDER__")
    for index in range(rows):
        left = ""
        if index < len(HELP_KEYS):
            key, desc = HELP_KEYS[index]
            left = f"{key:<10}{desc}"
        right = HELP_COMMANDS[index] if index < len(HELP_COMMANDS) else ""
        body.append(_column_split(left, right, left_width, right_width))
    lines = [_top_border("help", width)]
    for item in body:
        if item == "__DIVIDER__":
            lines.append("├" + "─" * (left_width + 1) + "┬" + "─" * (right_width + 2) + "┤")
        else:
            lines.append(_box_line(item, width))
    lines.append(_bottom_border(width, "esc close"))
    return lines


def _column_split(left: str, right: str, left_width: int, right_width: int) -> str:
    return fit_tail(left, left_width) + "│ " + fit_tail(right, right_width)


def _style_role_at(line: str, index: int, char: str) -> str | None:
    if char in BOX_CHARS:
        return "border"
    if char in STATUS_ROLES:
        return STATUS_ROLES[char]
    if char == "!" and (index == 2 or (line.startswith("╭─ ") and index == 3)):
        return "warning"
    return None


def _style_for_role(role: str | None) -> Style:
    if role is None:
        return Style(color=PALETTE["text"])
    if role == "border":
        return Style(color=PALETTE["border"])
    return Style(color=PALETTE.get(role, PALETTE["text"]))


def style_lines(lines: list[str]) -> list[Text]:
    styled: list[Text] = []
    for line in lines:
        text = Text(no_wrap=True, overflow="ignore")
        current: str | None = None
        buffer = ""
        for index, char in enumerate(line):
            role = _style_role_at(line, index, char)
            if role != current:
                if buffer:
                    text.append(buffer, style=_style_for_role(current))
                buffer = ""
                current = role
            buffer += char
        if buffer:
            text.append(buffer, style=_style_for_role(current))
        styled.append(text)
    return styled
