import numpy as np
import pytest

from exocat.data import exr
from exocat.data.dataset import inspect_datasets

pytestmark = pytest.mark.pipeline


def varying(size=8, channels=("R", "G", "B"), base=1.0, scale=0.5):
    x = np.linspace(0.0, scale, size, dtype=np.float32)
    arr = np.empty((size, size, len(channels)), dtype=np.float32)
    for i in range(len(channels)):
        arr[:, :, i] = base * (1.0 + x[None, :] * (1.0 + 0.1 * i))
    return arr


def write_pair(root, frame, inp_channels, gt_channels, size=8, inp=None, gt=None):
    if inp is None:
        inp = varying(size, inp_channels)
    if gt is None:
        gt = varying(size, gt_channels)
    exr.write_exr(root / f"a_in_{frame}.exr", inp, inp_channels, dtype="half")
    exr.write_exr(root / f"a_gt_{frame}.exr", gt, gt_channels, dtype="half")


def test_inspect_reports_statuses_channels_pairs_and_notes(tmp_path):
    work = tmp_path / "_work"
    (work / "shot03").mkdir(parents=True)
    shot01 = work / "shot01"
    shot01.mkdir(parents=True)
    write_pair(shot01, 1001, ["R", "G", "B"], ["R", "G", "B", "A"], size=8)
    test = varying(8, ["R", "G", "B"])
    exr.write_exr(shot01 / "a_test_1050.exr", test, ["R", "G", "B"], dtype="half")
    shot02 = work / "shot02"
    shot02.mkdir(parents=True)
    depth = varying(8, ["depth.Z"], base=100.0, scale=0.1)
    inp2 = np.concatenate([varying(8, ["R", "G", "B"]), depth], axis=-1)
    write_pair(shot02, 1001, ["R", "G", "B", "depth.Z"], ["R", "G", "B", "A"], size=8, inp=inp2)
    entries = inspect_datasets(work)
    assert [e.name for e in entries] == ["shot01", "shot02", "shot03"]
    e1, e2, e3 = entries
    assert e1.status == "new exr"
    assert e1.pairs == 1 and e1.tests == 1
    assert e1.width == 8 and e1.height == 8 and e1.dtype == "half"
    assert e1.channels_in == ["R", "G", "B"]
    assert e1.channels_out == ["R", "G", "B", "A"]
    assert e1.notes == []
    assert (shot01 / "a_in_1001.exr").exists()
    assert not (shot01 / "input").exists()
    assert e2.status == "new exr"
    assert any("norm in depth.Z 0.01" in note for note in e2.notes)
    assert any("no test frames, previews disabled" in note for note in e2.notes)
    assert e3.status == "empty"
    assert e3.pairs is None
    assert e3.notes == ["empty, skipped"]


def test_inspect_reports_failed_dataset_with_error(tmp_path):
    work = tmp_path / "_work"
    bad = work / "bad"
    bad.mkdir(parents=True)
    (bad / "a_in_1001.exr").write_bytes(b"broken")
    (bad / "a_gt_1001.exr").write_bytes(b"broken")
    entries = inspect_datasets(work)
    assert entries[0].status == "failed"
    assert entries[0].error is not None
    assert "a_in_1001.exr" in entries[0].error


def test_inspect_notes_many_output_channels(tmp_path):
    work = tmp_path / "_work"
    ds = work / "many"
    ds.mkdir(parents=True)
    out_channels = ["R", "G", "B", "A"] + [f"c{i}" for i in range(8)]
    write_pair(ds, 1001, ["R", "G", "B"], out_channels, size=8)
    entry = inspect_datasets(work)[0]
    assert entry.channels_out == out_channels
    assert "12 output channels, full list in the log" in entry.notes


def test_inspect_notes_keep_custom_warning_and_more_than_six_output_channels():
    from types import SimpleNamespace

    from exocat.data.dataset import _inspect_notes

    scan = SimpleNamespace(
        warnings=["no test frames: previews disabled", "custom warning", "custom warning"],
        norm_in={"R": 2.0, "G": 1.0},
        norm_out={"A": 0.5},
        channels_out=["a", "b", "c", "d", "e", "f", "g"],
    )
    notes = _inspect_notes(scan)
    assert "no test frames, previews disabled" in notes
    assert "custom warning" in notes
    assert "norm in R 2" in notes
    assert "norm out A 0.5" in notes
    assert "7 output channels, full list in the log" in notes
