"""Pure screen renderers for the TUI, matching the approved mockups."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text

from exocat.config import Settings
from exocat.data.dataset import InspectEntry
from exocat.ui.logo import START_MENU_ITEMS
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
    perceptual_available: bool = True
    gpu_selectable: bool = True


@dataclass
class SetupState:
    rows: list[SetupRow]
    selected: int = 0
    form_focus: bool = False
    field_index: int = 0
    device: str = "mps"
    ascii_mode: bool = False
    locked: bool = False


@dataclass
class ResumeTarget:
    dataset: str
    suffix: str
    old_settings: Settings
    current_epoch: int
    default_epochs: int
    device: str = ""


@dataclass
class ResumeState:
    dataset: str
    suffix: str
    old_settings: Settings
    new_epochs: int
    new_interval: int
    new_gpu: int | str = "auto"
    field_index: int = 0
    ascii_mode: bool = False
    targets: list[ResumeTarget] = field(default_factory=list)
    epochs_override: int | None = None
    interval_override: int | None = None
    gpu_override: int | str | None = None


@dataclass
class DatasetChoice:
    name: str
    available: bool = True
    selected: bool = False
    reason: str = ""
    detail: str = ""


@dataclass
class DatasetPickerState:
    mode: str
    entries: list[DatasetChoice] = field(default_factory=list)
    selected: int = 0
    ascii_mode: bool = False
    multi: bool = True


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
    ascii_mode: bool = False


@dataclass
class TrainingDatasetRow:
    name: str
    status: str
    detail: str = ""
    gpu: int | None = None
    gpu_label: str = ""


@dataclass
class GpuProgressState:
    label: str
    name: str = ""
    gpu_index: int | None = None
    assigned: str = ""
    status: str = "idle"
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
    has_progress: bool = True

    def start_dataset(self, dataset: str) -> None:
        self.assigned = dataset
        self.status = "training"
        self.has_progress = False
        self.epoch = 0
        self.total_epochs = 1
        self.step = 0
        self.total_steps = 1
        self.loss = 0.0
        self.sparkline = ""
        self.sparkline_values = []
        self.loss_first = 0.0
        self.loss_last = 0.0
        self.psnr = 0.0
        self.baseline_psnr = 0.0
        self.delta = 0.0
        self.speed = 0.0
        self.eta_seconds = None
        self.stage = 0
        self.stage_count = 0
        self.stage_label = "full resolution"
        self.memory_used_gb = 0.0
        self.memory_total_gb = 0.0
        self.batch = 1
        self.crop = 256

    def stop_dataset(self) -> None:
        self.assigned = ""
        self.status = "idle"
        self.has_progress = False


@dataclass
class TrainingState:
    device: str
    gpus: list[GpuProgressState] = field(default_factory=list)
    datasets: list[TrainingDatasetRow] = field(default_factory=list)
    torch_version: str = "2.16"
    elapsed_seconds: float = 0.0
    ascii_mode: bool = False
    scroll_offset: int = 0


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


def _mark_selected_value(value: str, active: bool, max_len: int = 8) -> str:
    if not active:
        return value
    inner = value if len(value) <= max_len else value[:max_len]
    return f"[{inner}]"


def _augmentation_hint(ascii_mode: bool) -> str:
    if ascii_mode:
        return "horizontal flip - rotation 90 deg - exposure +/-1 stop"
    return "horizontal flip · rotation 90° · exposure ±1 stop"


def _setup_form(state: SetupState, g: dict[str, str]) -> list[str]:
    if not state.rows:
        return ["SETTINGS", ""] + [""] * 5 + ["    "]
    row = state.rows[min(state.selected, len(state.rows) - 1)]
    s = row.settings
    device = row.device if s.device == "auto" else s.device
    sep = g["separator"]
    active = state.field_index if state.form_focus else -1

    def value(index: int, text: str, *, selectable: bool = True) -> str:
        return _mark_selected_value(text, selectable and index == active)

    lines = [f"SETTINGS {sep} {row.name}"]
    lines.append(
        _form_row(
            ("epochs", value(0, str(s.epochs))),
            ("model size", value(1, s.model_size)),
            (
                "perceptual loss",
                value(
                    2,
                    _on_off(s.perceptual_loss),
                    selectable=row.perceptual_available,
                ),
            ),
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
    gpu_value = str(s.gpu) if row.gpu_selectable else "auto"
    lines.append(
        _form_row(
            ("augmentations", value(12, _on_off(s.augmentations))),
            ("device", value(13, device)),
            ("gpu", value(14, gpu_value, selectable=row.gpu_selectable)),
        )
    )
    if s.augmentations:
        lines.append(f"    {_augmentation_hint(state.ascii_mode)}")
    return lines


_FORM_VALUE_COLUMNS = {"left": 22, "middle": 51, "right": 80}


def setup_muted_spans(state: SetupState, *, width: int = 92) -> dict[int, list[tuple[int, int]]]:
    if not state.rows:
        return {}
    row = state.rows[min(state.selected, len(state.rows) - 1)]
    inner_width = max(20, width - 4)
    table = _setup_table(
        state,
        inner_width,
        _g(state.ascii_mode),
        _ellipsis(state.ascii_mode),
    )
    form_start = len(table) + 2
    spans: dict[int, list[tuple[int, int]]] = {}
    if not row.perceptual_available:
        val = _on_off(row.settings.perceptual_loss)
        start = _FORM_VALUE_COLUMNS["right"]
        spans[form_start + 1] = [(start, start + len(val))]
    if not row.gpu_selectable:
        start = _FORM_VALUE_COLUMNS["right"]
        spans.setdefault(form_start + 5, []).append((start, start + len("auto")))
    if row.settings.augmentations:
        hint = _augmentation_hint(state.ascii_mode)
        prefix = "    "
        start = 2 + len(prefix)
        spans.setdefault(form_start + 6, []).append((start, start + cell_len(hint)))
    return spans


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
    if state.form_focus:
        footer = (
            f"↑↓ dataset{g['separator']}tab list{g['separator']}←→ field"
            f"{g['separator']}spc/+/-/digits{g['separator']}ctrl+d copy"
            f"{g['separator']}ctrl+r reset{g['separator']}enter{g['separator']}esc"
            f"{g['separator']}q quit"
        )
    else:
        footer = (
            f"↑↓ dataset {g['separator']} tab settings {g['separator']} ctrl+d copy "
            f"{g['separator']} ctrl+r reset {g['separator']} enter run "
            f"{g['separator']} esc {g['separator']} q quit"
        )
    lines = [_top_border(f"exocat ─ {title}", width)]
    lines.extend(_box_line(line, width) for line in table)
    lines.append(_divider(width))
    lines.extend(_box_line(line, width) for line in form)
    lines.append(_bottom_border(width, footer))
    return lines


def _resume_batch_value(
    targets: list[ResumeTarget],
    override: int | str | None,
    getter,
) -> tuple[str, str]:
    if override is not None:
        return str(override), ""
    values = [getter(target) for target in targets]
    if all(value == values[0] for value in values):
        return str(values[0]), "   (from run record)"
    return "per dataset", ""


def render_resume(state: ResumeState, *, width: int = 92) -> list[str]:
    g = _g(state.ascii_mode)
    sep = g["separator"]
    old = state.old_settings
    batch = len(state.targets) > 1
    active = state.field_index

    def field_line(index: int, label: str, value: object, note: str = "") -> str:
        shown = _mark_selected_value(str(value), index == active, max_len=32)
        return f"  {label:<17} {shown}{note}"

    if batch:
        epochs_value, epochs_note = _resume_batch_value(
            state.targets, state.epochs_override, lambda target: target.default_epochs
        )
        interval_value, interval_note = _resume_batch_value(
            state.targets,
            state.interval_override,
            lambda target: target.old_settings.checkpoint_interval,
        )
        gpu_value, gpu_note = _resume_batch_value(
            state.targets, state.gpu_override, lambda target: target.old_settings.gpu
        )
        lines = [
            field_line(0, "epochs", epochs_value, epochs_note),
            field_line(1, "checkpoint every", interval_value, interval_note),
            field_line(2, "gpu", gpu_value, gpu_note),
        ]
        names = ", ".join(target.dataset for target in state.targets)
        lines.append(f"  {'datasets':<17} {names}")
    else:
        epochs_note = f"   (was {old.epochs})" if state.new_epochs != old.epochs else ""
        gpu_note = f"   (was {old.gpu})" if state.new_gpu != old.gpu else ""
        lines = [
            field_line(0, "epochs", state.new_epochs, epochs_note),
            field_line(1, "checkpoint every", state.new_interval),
            field_line(2, "gpu", state.new_gpu, gpu_note),
        ]
    lines.append("")
    lines.append(
        "  locked by the run record:" if not batch else "  locked settings stay per run record:"
    )
    loss_label = f"{old.loss_domain} L1"
    locked = (
        f"  model size {old.model_size} {sep} batch {old.batch_size} {sep} "
        f"crop {old.crop_size} {sep} {loss_label} {sep} "
        f"stages {_on_off(old.resolution_stages)} {sep} cache {_on_off(old.cache)} {sep} "
        f"seed {old.seed}"
    )
    lines.append(locked)
    if batch:
        title = f"exocat ─ RESUME {sep} {len(state.targets)} datasets"
    else:
        title = f"exocat ─ RESUME {sep} {state.dataset} {sep} run {state.suffix}"
    footer = (
        f"↑↓ field {sep} ←→/space change {sep} digits/backspace edit "
        f"{sep} enter resume {sep} esc cancel {sep} q quit"
    )
    return _boxed(width, title, lines, footer_left=footer)


def render_dataset_picker(state: DatasetPickerState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    sep = g["separator"]
    mode = state.mode.upper()
    body: list[str] = []
    if not state.entries:
        body.append("no datasets in _work")
        body.append("")
    else:
        start, end = _visible_window(len(state.entries), state.selected, size=8)
        body.append(
            _list_header(
                "DATASETS",
                _range_label(start, end, len(state.entries), state.ascii_mode),
                inner_width,
            )
        )
        for offset, entry in enumerate(state.entries[start:end]):
            index = start + offset
            marker = g["selected"] if index == state.selected else " "
            if state.multi:
                check = g["done"] if entry.selected else g["queued"]
            else:
                check = g["done"] if entry.available else g["queued"]
            name = fit_middle(entry.name, 18, ellipsis=ellipsis)
            note = entry.detail if entry.available else entry.reason or "unavailable"
            body.append(
                f"{marker} {check} {name} {fit_tail(note, max(4, inner_width - 22), ellipsis=ellipsis)}"
            )
        selected = sum(1 for entry in state.entries if entry.available and entry.selected)
        available = sum(1 for entry in state.entries if entry.available)
        body.append("")
        if state.multi:
            body.append(f"selected {selected} of {len(state.entries)}")
        else:
            body.append(f"{available} of {len(state.entries)} available")
    if state.multi:
        action = {"resume": "resume", "predict": "predict", "verify": "verify"}.get(
            state.mode, state.mode
        )
        footer = (
            f"↑↓ move {sep} space toggle {sep} ctrl+a all "
            f"{sep} enter {action} {sep} esc back {sep} q quit"
        )
    else:
        footer = f"↑↓ move {sep} enter open {sep} esc back {sep} q quit"
    return _boxed(width, f"exocat ─ {mode} {sep} select datasets", body, footer_left=footer)


def _format_memory_gb(value: float) -> str:
    if value >= 10:
        return f"{value:.0f} GB"
    return f"{value:.1f} GB"


def render_gpu_select(state: GpuSelectState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    sep = g["separator"]
    if not state.entries:
        body = ["no CUDA GPUs detected — selection unavailable", ""]
        return _boxed(
            width,
            f"exocat ─ SELECT GPU {sep} 0 of 0 enabled",
            body,
            footer_left=f"esc back {sep} q quit",
        )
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
    title = f"SELECT GPU {sep} {enabled_count} of {total} enabled"
    footer = f"↑↓ select {sep} space toggle {sep} enter/esc save and back {sep} q quit"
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
    return (
        f"↑↓ scroll {g['separator']} esc back {g['separator']} q quit "
        f"{g['separator']} exr {dtype} {g['separator']} ACEScg"
    )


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


def _sparkline_text(gpu: GpuProgressState, ascii_mode: bool, width: int = 16) -> str:
    if gpu.sparkline:
        return gpu.sparkline
    values = gpu.sparkline_values[-width:]
    if not values:
        return " " * width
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


def _eta_text(gpu: GpuProgressState) -> str:
    if gpu.eta_seconds is not None:
        return _format_eta(gpu.eta_seconds)
    if gpu.speed > 0:
        return _format_eta((gpu.total_steps - gpu.step) / gpu.speed)
    return "-"


def _progress_bar(ratio: float, width: int, ascii_mode: bool) -> str:
    filled = int(max(0.0, min(1.0, ratio)) * width)
    fill = "#" if ascii_mode else "█"
    empty = "." if ascii_mode else "░"
    return fill * filled + empty * (width - filled)


def _gpu_header_line(
    gpu: GpuProgressState,
    width: int,
    sep: str,
    ellipsis: str,
) -> str:
    left = f"{gpu.label} {sep} {gpu.name}" if gpu.name else gpu.label
    right = gpu.assigned or "idle"
    max_right = max(4, width // 2)
    if cell_len(right) > max_right:
        right = fit_middle(right, max_right, ellipsis=ellipsis).rstrip()
    return _list_header(left, right, width)


def _gpu_block_full(gpu: GpuProgressState, width: int, ascii_mode: bool) -> list[str]:
    g = _g(ascii_mode)
    sep = g["separator"]
    ellipsis = _ellipsis(ascii_mode)
    bar_width = max(4, min(25, width - 33))
    lines = [_gpu_header_line(gpu, width, sep, ellipsis)]
    if not gpu.assigned or not gpu.has_progress:
        lines.extend(
            [
                f"epoch  {_progress_bar(0.0, bar_width, ascii_mode):<{bar_width}}       -  -",
                f"step   {'-':<14}ETA {'-':<14}mem -",
                f"loss   {'-':<9}{' ' * 16}{'-':>13} -> -",
                f"psnr   {'-':<7}    baseline {'-':<7}     delta {'-':<5}",
                f"speed  {'-':<11}{'-':<21}batch -, crop -",
            ]
        )
        return [fit_tail(line, width, ellipsis=ellipsis) for line in lines]
    ratio = gpu.epoch / gpu.total_epochs if gpu.total_epochs else 0.0
    bar = _progress_bar(ratio, bar_width, ascii_mode)
    percent = int(round(ratio * 100))
    progress = f"{gpu.epoch}/{gpu.total_epochs}"
    line2 = f"epoch  {bar:<{bar_width}}       {progress}  {percent:>2}%"
    step_text = f"{gpu.step}/{gpu.total_steps}"
    line3 = (
        f"step   {step_text:<14}ETA {_eta_text(gpu):<14}"
        f"mem {gpu.memory_used_gb:.1f}/{gpu.memory_total_gb:.0f} GB"
    )
    spark = pad_cell(_sparkline_text(gpu, ascii_mode, 16), 16)
    line4 = f"loss   {gpu.loss:.4f}   {spark}{gpu.loss_first:>13.4f} -> {gpu.loss_last:.4f}"
    psnr_value = f"{gpu.psnr:.1f} dB"
    baseline_value = f"{gpu.baseline_psnr:.1f} dB"
    line5 = f"psnr   {psnr_value:<7}    baseline {baseline_value:<7}     delta {gpu.delta:+.1f}"
    speed_text = f"{gpu.speed:.1f} it/s"
    if gpu.stage_count > 0:
        stage_part = f"stg {gpu.stage}/{gpu.stage_count} {sep} {gpu.stage_label}"
    else:
        stage_part = gpu.stage_label
    line6 = f"speed  {speed_text:<11}{stage_part:<21}batch {gpu.batch}, crop {gpu.crop}"
    lines.extend([line2, line3, line4, line5, line6])
    return [fit_tail(line, width, ellipsis=ellipsis) for line in lines]


def _gpu_separator(width: int) -> str:
    return "─" * max(0, width)


def _active_row_line(row: TrainingDatasetRow, right_width: int, ascii_mode: bool) -> str:
    g = _g(ascii_mode)
    ellipsis = _ellipsis(ascii_mode)
    gpu_text = row.gpu_label or (f"GPU {row.gpu}" if row.gpu is not None else "")
    suffix = f"{pad_cell(gpu_text, 7)}{pad_cell(row.detail, 5, align='right')}"
    name_width = max(4, right_width - 2 - cell_len(suffix) - 1)
    line = f"{g['running']} " + fit_middle(row.name, name_width, ellipsis=ellipsis) + " " + suffix
    return fit_tail(line, right_width, ellipsis=ellipsis)


def _queue_row_line(row: TrainingDatasetRow, right_width: int, ascii_mode: bool) -> str:
    g = _g(ascii_mode)
    ellipsis = _ellipsis(ascii_mode)
    suffix = f" {pad_cell(row.gpu_label, 6)}" if row.gpu_label else ""
    name_width = max(4, right_width - 2 - cell_len(suffix))
    line = f"{g['queued']} " + fit_middle(row.name, name_width, ellipsis=ellipsis) + suffix
    return fit_tail(line, right_width, ellipsis=ellipsis)


def _training_counters_line(
    rows: list[TrainingDatasetRow],
    ascii_mode: bool,
    width: int,
) -> str:
    g = _g(ascii_mode)
    active = sum(1 for row in rows if row.status in {"training", "stopping"})
    done = sum(1 for row in rows if row.status == "done")
    failed = sum(1 for row in rows if row.status == "failed")
    skipped = sum(1 for row in rows if row.status in {"skipped", "stopped"})
    queued = sum(1 for row in rows if row.status in {"queued", "pending"})
    parts: list[str] = []
    if done:
        parts.append(f"{g['done']} {done} done")
    if failed:
        parts.append(f"{g['failed']} {failed} failed")
    if skipped:
        parts.append(f"{g['skipped']} {skipped} skipped")
    if queued:
        parts.append(f"{g['queued']} {queued} queued")
    if not parts and active:
        parts.append(f"{g['running']} {active} active")
    if not parts:
        parts.append(f"{g['queued']} 0 queued")
    text = f" {g['separator']} ".join(parts)
    return fit_tail(text, width, ellipsis=_ellipsis(ascii_mode))


def _queue_section_lines(
    queued: list[TrainingDatasetRow],
    capacity: int,
    right_width: int,
    ascii_mode: bool,
) -> list[str]:
    ellipsis = _ellipsis(ascii_mode)
    if capacity <= 0:
        return []
    if len(queued) <= capacity:
        return [_queue_row_line(row, right_width, ascii_mode) for row in queued]
    shown = queued[: max(0, capacity - 1)]
    lines = [_queue_row_line(row, right_width, ascii_mode) for row in shown]
    hidden = len(queued) - len(shown)
    if hidden > 0:
        lines.append(fit_tail(f" {ellipsis} +{hidden} more", right_width, ellipsis=ellipsis))
    return lines


def _train_right_lines(
    state: TrainingState,
    right_width: int,
    body_rows: int,
) -> list[str]:
    ellipsis = _ellipsis(state.ascii_mode)
    active = [row for row in state.datasets if row.status in {"training", "stopping"}]
    queued = [row for row in state.datasets if row.status in {"queued", "pending"}]
    if body_rows <= 0:
        return []
    reserve_counters = body_rows >= 4
    main_budget = body_rows - (1 if reserve_counters else 0)
    lines = [_list_header("ACTIVE", f"{len(active)} active", right_width)]
    active_capacity = max(0, main_budget - 1)
    lines.extend(
        _active_row_line(row, right_width, state.ascii_mode) for row in active[:active_capacity]
    )
    remaining = main_budget - len(lines)
    if remaining >= 1:
        lines.append(_list_header("QUEUE", str(len(queued)), right_width))
        lines.extend(
            _queue_section_lines(
                queued,
                remaining - 1,
                right_width,
                state.ascii_mode,
            )
        )
    while len(lines) < main_budget:
        lines.append("")
    if reserve_counters:
        lines.append(_training_counters_line(state.datasets, state.ascii_mode, right_width))
    return [fit_tail(line, right_width, ellipsis=ellipsis) for line in lines[:body_rows]]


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
    sep = g["separator"]
    ellipsis = _ellipsis(state.ascii_mode)
    body_rows = max(4, (height if height is not None else 24) - 2)
    right_width = 27 if inner_width >= 60 else max(10, inner_width // 3)
    left_width = inner_width - right_width - 3
    gpus = list(state.gpus) or [GpuProgressState(label=state.device)]
    scroll_info: tuple[int, int, int] | None = None
    capacity = max(1, (body_rows + 1) // 7)
    total = len(gpus)
    if total <= capacity:
        start = 0
        visible = gpus
    else:
        max_start = max(0, total - capacity)
        start = max(0, min(state.scroll_offset, max_start))
        visible = gpus[start : start + capacity]
        scroll_info = (start, start + len(visible), total)
    left_lines: list[str] = []
    for index, gpu in enumerate(visible):
        if index:
            left_lines.append(_gpu_separator(left_width))
        left_lines.extend(_gpu_block_full(gpu, left_width, state.ascii_mode))
    while len(left_lines) < body_rows:
        left_lines.append("")
    left_lines = left_lines[:body_rows]
    right_lines = _train_right_lines(state, right_width, body_rows)
    panel_rows = [
        fit_tail(left_lines[index], left_width, ellipsis=ellipsis)
        + " │ "
        + pad_cell(right_lines[index], right_width)
        for index in range(body_rows)
    ]
    title = f"exocat ─ TRAIN {sep} {state.device}"
    if len(gpus) > 1:
        title += f" {sep} {len(gpus)} GPUs"
    if scroll_info is not None:
        start, end, total = scroll_info
        title += f" {sep} GPUs {_range_label(start, end, total, state.ascii_mode)}"
    lines = [_top_border(title, width)]
    lines.extend(_box_line(item, width) for item in panel_rows)
    footer = f"↑↓ scroll {sep} ctrl+c stop"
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
            body.append(f"more epochs:  ctrl+r resume {selected_row.dataset}")
    done_count, failed_count, skipped_count = _done_counts(state.rows)
    sep = g["separator"]
    title = (
        f"DONE {sep} {done_count} done {sep} {failed_count} failed {sep} {skipped_count} skipped"
    )
    footer = f"ctrl+r resume selected {sep} ↑↓ select {sep} esc back {sep} q quit"
    return _boxed(width, f"exocat ─ {title}", body, footer_left=footer)


def render_error(state: ErrorState, *, width: int = 92) -> list[str]:
    inner_width = max(20, width - 4)
    label = f"exocat ─ ✗ {state.dataset}".rstrip()
    body = _wrap_path_lines(state.message, inner_width)
    if state.hint:
        body.append("")
        body.extend(_wrap_path_lines(f"hint: {state.hint}", inner_width))
    return _boxed(width, label, body, footer_left="esc back · q quit")


def _preview_body_lines(
    state: PreviewsState,
    inner_width: int,
    g: dict[str, str],
    ellipsis: str,
) -> tuple[list[str], int]:
    body: list[str] = []
    index = 0
    selected_line = 0
    body.extend(_wrap_path_lines(state.preview_folder, inner_width))
    for item in state.previews:
        if index == state.selected:
            selected_line = len(body)
        marker = g["selected"] if index == state.selected else " "
        name = fit_middle(item.name, 24, ellipsis=ellipsis)
        desc = fit_tail(item.description, inner_width - 26, ellipsis=ellipsis)
        body.append(f"{marker} " + name + desc)
        index += 1
    if state.sheets_folder:
        body.extend(_wrap_path_lines(state.sheets_folder, inner_width))
        for item in state.sheets:
            if index == state.selected:
                selected_line = len(body)
            marker = g["selected"] if index == state.selected else " "
            name = fit_middle(item.name, 24, ellipsis=ellipsis)
            desc = (
                fit_tail(item.description, inner_width - 26, ellipsis=ellipsis)
                if item.description
                else ""
            )
            body.append(f"{marker} " + name + desc)
            index += 1
    return body, selected_line


def render_previews(
    state: PreviewsState, *, width: int = 92, height: int | None = None
) -> list[str]:
    inner_width = max(20, width - 4)
    g = _g(state.ascii_mode)
    ellipsis = _ellipsis(state.ascii_mode)
    body, selected_line = _preview_body_lines(state, inner_width, g, ellipsis)
    sep = g["separator"]
    title = f"PREVIEWS {sep} {state.dataset}"
    if height is not None:
        body_rows = max(1, height - 2)
        if len(body) > body_rows:
            max_start = len(body) - body_rows
            start = min(max(0, selected_line - body_rows // 2), max_start)
            visible = body[start : start + body_rows]
            title += (
                f" {sep} {_range_label(start, start + len(visible), len(body), state.ascii_mode)}"
            )
            body = visible
    return _boxed(
        width,
        f"exocat ─ {title}",
        body,
        footer_left=f"↑↓ select {sep} enter open in system viewer {sep} esc back {sep} q quit",
    )


_START_MENU_LABELS = {label for _key, label, _description in START_MENU_ITEMS}


def _start_menu_description_start(line: str) -> int | None:
    if len(line) <= 17 or line[:2] != "  " or line[2] not in " ▸>" or line[3] != " ":
        return None
    label = line[4:16].strip()
    if label in _START_MENU_LABELS and line[16] == " ":
        return 17
    return None


def _style_role_at(line: str, index: int, char: str) -> str | None:
    if char in BOX_CHARS:
        return "border"
    if char in STATUS_ROLES:
        return STATUS_ROLES[char]
    if char == "!" and (index == 2 or (line.startswith("╭─ ") and index == 3)):
        return "warning"
    if line.startswith(("  ▸ ", "  > ")) and 4 <= index < 16:
        return "accent"
    description_start = _start_menu_description_start(line)
    if description_start is not None and index >= description_start:
        return "muted"
    return None


def _style_for_role(role: str | None) -> Style:
    if role is None:
        return Style(color=PALETTE["text"])
    if role == "border":
        return Style(color=PALETTE["border"])
    return Style(color=PALETTE.get(role, PALETTE["text"]))


def style_lines(
    lines: list[str],
    muted_spans: dict[int, list[tuple[int, int]]] | None = None,
) -> list[Text]:
    styled: list[Text] = []
    for line_index, line in enumerate(lines):
        text = Text(no_wrap=True, overflow="ignore")
        current: str | None = None
        buffer = ""
        spans = (muted_spans or {}).get(line_index, ())
        for index, char in enumerate(line):
            role = _style_role_at(line, index, char)
            if role is None and any(start <= index < end for start, end in spans):
                role = "muted"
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
