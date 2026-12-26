import io
import json

import pytest

from exocat.events import ChannelsReported, DatasetScanned, ProgressEvent, WarningEvent
from exocat.ui import theme
from exocat.ui.plain import PlainReporter

pytestmark = pytest.mark.unit


def test_plain_reporter_formats_lines_fixed_columns():
    stream = io.StringIO()
    reporter = PlainReporter(stream, width=88)
    reporter(
        DatasetScanned(
            timestamp="12:04:11",
            dataset="shot07",
            pairs=48,
            tests=1,
            width=4096,
            height=2160,
            dtype="half",
        )
    )
    assert (
        stream.getvalue()
        == "12:04:11  scan      shot07: 48 pairs, 1 test frame, 4096x2160, exr half\n"
    )


def test_plain_reporter_skips_progress_unless_enabled():
    stream = io.StringIO()
    reporter = PlainReporter(stream)
    reporter(ProgressEvent(dataset="s", epoch=1, total_epochs=2, step=1, total_steps=2, loss=0.1))
    assert stream.getvalue() == ""
    stream2 = io.StringIO()
    PlainReporter(stream2, show_progress=True)(
        ProgressEvent(dataset="s", epoch=1, total_epochs=2, step=1, total_steps=2, loss=0.1)
    )
    assert stream2.getvalue() != ""


def test_plain_reporter_json_mode_writes_one_object_per_line():
    stream = io.StringIO()
    reporter = PlainReporter(stream, json_mode=True, width=88)
    reporter(WarningEvent(timestamp="12:04:12", dataset="shot07", message="no test frames"))
    reporter(
        DatasetScanned(
            timestamp="12:04:11",
            dataset="shot07",
            pairs=48,
            tests=1,
            width=4096,
            height=2160,
            dtype="half",
        )
    )
    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["type"] == "warning" and first["level"] == "warn"
    assert json.loads(lines[1])["pairs"] == 48


def test_plain_reporter_no_color_and_color_modes():
    stream = io.StringIO()
    PlainReporter(stream, color=True, width=88)(
        WarningEvent(timestamp="12:04:12", dataset="s", message="oops")
    )
    assert "\x1b[" in stream.getvalue()
    stream2 = io.StringIO()
    PlainReporter(stream2, color=True, no_color=True, width=88)(
        WarningEvent(timestamp="12:04:12", dataset="s", message="oops")
    )
    assert "\x1b[" not in stream2.getvalue()


def test_channel_block_uses_wrapped_names_and_plain_reporter():
    stream = io.StringIO()
    event = ChannelsReported(
        timestamp="12:04:12",
        dataset="shot",
        channels_in=[
            "R",
            "G",
            "B",
            "A",
            "depth.Z",
            "forward.u",
            "forward.v",
            "backward.u",
            "backward.v",
            "deep.front",
            "deep.back",
            "disparityL.x",
            "disparityL.y",
            "disparityR.x",
            "disparityR.y",
            "mask.a",
            "rotopaint_mask.a",
            "mask_planartrack.a",
            "mask_splinewarp.a",
        ],
        channels_out=["R", "G", "B", "A"],
        norm_in={"depth.Z": 0.01},
    )
    PlainReporter(stream, width=88)(event)
    text = stream.getvalue()
    assert "in   R G B" in text
    assert "out  R G B A" in text
    assert "norm in depth.Z 0.01" in text


def test_theme_glyphs_ascii_fallback_and_width_helpers():
    assert theme.glyphs(False)["done"] == "✓"
    assert theme.glyphs(True)["done"] == "v"
    assert theme.cell_width("▸") == 1
    assert theme.pad_cell("abc", 5) == "abc  "
    assert theme.pad_cell("7", 3, align="right") == "  7"
    assert theme.fit_tail("abcdefgh", 5) == "abcd…"
    assert theme.fit_tail("abc", 5, align="right") == "  abc"
    assert theme.fit_middle("abcdefghij", 7) == "abc…hij"
    assert theme.fit_middle("short", 7) == "short  "
    assert len(theme.fit_tail("широкая строка", 8)) > 0
    assert theme.cell_width(theme.fit_tail("широкая строка", 8)) == 8
    assert theme.sparkline_chars(False)[0] == "▁"
