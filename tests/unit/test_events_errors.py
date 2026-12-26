import json

import pytest

from exocat.errors import ConfigError, DatasetError, ExoCatError
from exocat.events import ChannelsReported, DatasetScanned, LogEvent, WarningEvent

pytestmark = pytest.mark.unit


def test_error_hierarchy_and_dict():
    err = DatasetError(
        "shot02", "input/plate_in_1001.exr already exists", hint="rename one of them"
    )
    assert isinstance(err, ExoCatError)
    assert err.dataset == "shot02"
    assert err.hint == "rename one of them"
    assert "plate_in_1001.exr" in str(err)
    payload = err.to_dict()
    assert payload == {
        "error": "dataset",
        "dataset": "shot02",
        "message": "input/plate_in_1001.exr already exists",
        "hint": "rename one of them",
    }
    assert ConfigError("bad value").to_dict()["hint"] is None


def test_event_json_is_one_object_per_line():
    event = DatasetScanned(
        timestamp="12:04:11",
        dataset="shot07",
        pairs=48,
        tests=1,
        width=4096,
        height=2160,
        dtype="half",
    )
    payload = json.loads(event.to_json())
    assert payload["type"] == "dataset_scanned"
    assert payload["time"] == "12:04:11"
    assert payload["level"] == "info"
    assert payload["tag"] == "scan"
    assert payload["message"] == "shot07: 48 pairs, 1 test frame, 4096x2160, exr half"
    assert payload["dataset"] == "shot07"
    assert payload["pairs"] == 48


def test_log_event_and_warning_levels():
    log = LogEvent(timestamp="12:04:12", tag="model", message="hello")
    assert log.level == "info"
    assert json.loads(log.to_json())["message"] == "hello"
    warn = WarningEvent(timestamp="12:04:12", dataset="shot07", message="no test frames")
    assert warn.level == "warn"
    assert warn.tag == "warn"


def test_channels_reported_message_matches_mockup():
    event = ChannelsReported(
        timestamp="12:04:12",
        dataset="shot02",
        channels_in=["R", "G", "B", "depth.Z"],
        channels_out=["R", "G", "B", "A"],
        norm_in={"depth.Z": 0.01},
        norm_out={},
    )
    assert event.tag == "channels"
    lines = event.lines()
    assert lines == [
        "in R G B depth.Z",
        "out R G B A",
        "norm in depth.Z 0.01",
    ]
    assert event.dataset == "shot02"
