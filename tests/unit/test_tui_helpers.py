"""Unit tests for TUI theme and widget helper formatting edge cases."""

import pytest

from exocat.ui import theme
from exocat.ui.tui import widgets as w

pytestmark = pytest.mark.unit


def test_theme_helpers_handle_zero_width_truncation_and_alignment():
    assert theme.spinner_chars(True) == "|/-\\"
    assert theme.spinner_chars(False) == theme.UNICODE_SPINNER
    assert theme.pad_cell("abc", 0) == ""
    assert theme.pad_cell("abcdef", 4) == "abcd"
    assert theme.pad_cell("ab", 6, "right") == "    ab"
    assert theme.pad_cell("ab", 6, "center") == "  ab  "
    assert theme.pad_cell("ab", 6) == "ab    "
    assert theme.pad_cell("abcdef", 4, "right") == "abcd"

    assert theme.fit_tail("abc", 0) == ""
    assert theme.fit_tail("abc", 5, align="right") == "  abc"
    assert theme.fit_tail("abcdef", 4, ellipsis="...", align="left") == "a..."
    assert theme.fit_tail("abcdef", 2, ellipsis="...") == ".."

    assert theme.fit_middle("abc", 0) == ""
    assert theme.fit_middle("abc", 5) == "abc  "
    assert theme.fit_middle("abcdefgh", 5, ellipsis="…") == "ab…gh"
    assert theme.fit_middle("abcdefgh", 2, ellipsis="…") == "…h"
    assert theme.fit_middle("abcdefgh", 6, ellipsis="...") == "a...gh"


def test_border_bottom_variants_handle_one_sided_and_two_sided_footers():
    assert w._bottom_border(10) == "╰────────╯"
    left_only = w._bottom_border(20, left="footer text")
    assert left_only.startswith("╰─ footer text ")
    assert left_only.endswith("╯")
    assert w._bottom_border(12, left="very long footer text").startswith("╰─ very")
    both = w._bottom_border(30, left="left", right="right")
    assert both.startswith("╰─ left ")
    assert both.endswith(" right ─╯")


def test_fit_columns_drops_columns_and_formats_named_cells():
    columns = [
        w._Column("name", 8),
        w._Column("pairs", 5, align="right"),
        w._Column("note", 10),
    ]
    rows = [{"name": "long-dataset-name", "pairs": "12", "note": "a note"}]
    headers = {"name": "NAME", "pairs": "PAIRS", "note": "NOTE"}
    lines = w._fit_columns(
        columns, rows, headers, inner_width=14, drop_order=("note",), ellipsis="…"
    )
    assert len(lines) == 2
    assert "NOTE" not in lines[0]
    assert len(lines[0]) == 14
    assert "NAME" in lines[0]


def test_resume_batch_value_formats_override_and_inconsistent_values():
    class Target:
        def __init__(self, value):
            self.value = value

    targets = [Target(5), Target(5)]
    assert w._resume_batch_value(targets, 7, lambda t: t.value) == ("7", "")
    assert w._resume_batch_value(targets, None, lambda t: t.value) == ("5", "   (from run record)")
    mixed = [Target(5), Target(6)]
    assert w._resume_batch_value(mixed, None, lambda t: t.value) == ("per dataset", "")


def test_format_helpers_cover_missing_and_small_values():
    assert w._format_memory_gb(8.5) == "8.5 GB"
    assert w._format_memory_gb(12.4) == "12 GB"
    assert w._channels_short([], 10, "…") == "-"
    assert w._format_duration(None) == "-"
    assert w._format_duration(3661.4) == "01:01:01"
    assert w._format_eta(None) == "-"
    assert w._format_eta(75) == "01:15"
    assert w._format_eta(3675) == "01:01:15"
    assert w._format_count(1234567) == "1 234 567"


def test_sparkline_and_eta_text_branches():
    empty = w.GpuProgressState(label="gpu")
    assert w._sparkline_text(empty, ascii_mode=False, width=4) == "    "
    constant = w.GpuProgressState(label="gpu", sparkline_values=[1.0, 1.0, 1.0])
    assert w._sparkline_text(constant, ascii_mode=False) == "▁▁▁"
    varying = w.GpuProgressState(label="gpu", sparkline_values=[0.0, 1.0])
    assert len(w._sparkline_text(varying, ascii_mode=True)) == 2
    cached = w.GpuProgressState(label="gpu", sparkline="custom")
    assert w._sparkline_text(cached, False) == "custom"

    no_eta = w.GpuProgressState(label="gpu", eta_seconds=None, speed=0)
    assert w._eta_text(no_eta) == "-"
    by_eta = w.GpuProgressState(label="gpu", eta_seconds=90)
    assert w._eta_text(by_eta) == "01:30"
    by_speed = w.GpuProgressState(
        label="gpu", eta_seconds=None, speed=2.0, total_steps=100, step=40
    )
    assert w._eta_text(by_speed) == "00:30"


def test_gpu_header_truncates_long_assignment():
    gpu = w.GpuProgressState(label="GPU 0", name="Card", assigned="dataset-with-a-very-long-name")
    line = w._gpu_header_line(gpu, width=24, sep="·", ellipsis="…")
    assert "GPU 0" in line
    assert "…" in line
    assert len(line) == 24


def test_training_counters_and_queue_lines_cover_all_statuses():
    rows = [
        w.TrainingDatasetRow("a", "done"),
        w.TrainingDatasetRow("b", "failed"),
        w.TrainingDatasetRow("c", "fetched"),
        w.TrainingDatasetRow("d", "stopped"),
        w.TrainingDatasetRow("e", "queued"),
        w.TrainingDatasetRow("f", "training"),
    ]
    line = w._training_counters_line(rows, ascii_mode=False, width=80)
    assert "done" in line and "failed" in line and "skipped" in line and "queued" in line
    active_only = w._training_counters_line(
        [w.TrainingDatasetRow("x", "training")], ascii_mode=False, width=80
    )
    assert "active" in active_only
    empty = w._training_counters_line([], ascii_mode=False, width=80)
    assert "0 queued" in empty

    queued = [w.TrainingDatasetRow(f"d{index}", "queued") for index in range(5)]
    assert w._queue_section_lines(queued, 0, 20, False) == []
    assert len(w._queue_section_lines(queued, 5, 20, False)) == 5
    hidden = w._queue_section_lines(queued, 3, 20, False)
    assert len(hidden) == 3
    assert "+3 more" in hidden[-1]


def test_train_right_lines_handles_zero_height_and_long_path_wrapping():
    state = w.TrainingState(device="mps", ascii_mode=False)
    assert w._train_right_lines(state, 27, 0) == []
    lines = w._train_right_lines(state, 27, 6)
    assert len(lines) == 6
    wrapped = w._wrap_path_lines("abcdefghijklmnopqrstuvwxyz", 10)
    assert all(len(chunk) <= 10 for chunk in wrapped)
    assert "".join(wrapped) == "abcdefghijklmnopqrstuvwxyz"
    long_path = "_work/" + "shot" * 30 + "/output/predict_20260101_000000/very_long_output_name.exr"
    chunks = w._wrap_path_lines(long_path, 12)
    assert len(chunks) > 1
    assert "".join(chunks) == long_path


def test_start_menu_description_start_validates_shape():
    assert w._start_menu_description_start("  ▸ Inspect      check datasets and channels") == 17
    assert w._start_menu_description_start("short") is None
    assert w._start_menu_description_start("xx Inspect      check datasets and channels") is None
    assert w._start_menu_description_start("  ? Inspect      check datasets and channels") is None
    assert w._start_menu_description_start("  ▸ Unknown      check datasets and channels") is None
    assert w._start_menu_description_start("  ▸ InspectX     check datasets and channels") is None
