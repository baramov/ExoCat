import pytest

from exocat.events import ChannelsReported, DatasetScanned, format_log_lines

pytestmark = pytest.mark.unit

HANDBOOK_BLOCK = [
    "12:04:12  channels  in   R G B A depth.Z forward.u forward.v backward.u backward.v",
    "                         deep.front deep.back disparityL.x disparityL.y disparityR.x",
    "                         disparityR.y mask.a rotopaint_mask.a mask_planartrack.a",
    "                         mask_splinewarp.a",
    "                    out  R G B A",
    "                    norm in depth.Z 0.01, forward.u 0.1",
]


def test_channel_block_matches_handbook_columns():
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
        norm_in={"depth.Z": 0.01, "forward.u": 0.1},
        norm_out={},
    )
    assert format_log_lines(event, width=88) == HANDBOOK_BLOCK


def test_log_line_has_fixed_columns_and_wraps_long_paths():
    event = DatasetScanned(
        timestamp="12:04:11",
        dataset="shot07",
        pairs=48,
        tests=1,
        width=4096,
        height=2160,
        dtype="half",
    )
    lines = format_log_lines(event)
    assert lines == ["12:04:11  scan      shot07: 48 pairs, 1 test frame, 4096x2160, exr half"]
    from exocat.events import LogEvent

    long = LogEvent(timestamp="12:04:12", tag="cache", message="path " + "a" * 80)
    wrapped = format_log_lines(long, width=60)
    assert all(len(line) <= 60 for line in wrapped)
    assert all(line.startswith(" " * 20) for line in wrapped[1:])
    assert "".join(
        line.removeprefix(" " * 20 if i else "12:04:12  cache     ")
        for i, line in enumerate(wrapped)
    ).replace(" ", "") == ("path" + "a" * 80)
