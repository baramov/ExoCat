import json
import os

import numpy as np
import pytest

from exocat.data import cache, exr
from exocat.errors import DataError

pytestmark = pytest.mark.pipeline


def make_dataset(tmp_path, n=2):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    files = []
    for i in range(n):
        pixels = np.full((4, 5, 3), float(i + 1), dtype=np.float32)
        path = input_dir / f"a_in_{1001 + i}.exr"
        exr.write_exr(path, pixels, ["R", "G", "B"], dtype="float")
        files.append(path)
    return tmp_path, files


def test_estimate_cache_bytes_sums_decoded_float32_frames(tmp_path):
    _, files = make_dataset(tmp_path, n=3)
    assert cache.estimate_cache_bytes(files) == 3 * (4 * 5 * 3 * 4)


def test_prepare_builds_cache_and_get_frame_returns_same_pixels(tmp_path):
    ds, files = make_dataset(tmp_path, n=2)
    fc = cache.FrameCache(ds)
    assert fc.is_valid(files) is False
    built = fc.prepare(files)
    assert built == 2
    assert fc.is_valid(files) is True
    manifest = json.loads((ds / "_cache" / "manifest.json").read_text())
    assert len(manifest["entries"]) == 2
    loaded = fc.get_frame(files[1])
    expected = exr.read_frame(files[1])
    assert np.array_equal(loaded, expected)
    assert (ds / "_cache" / "manifest.json").exists()


def test_cache_is_invalidated_when_source_mtime_changes(tmp_path):
    ds, files = make_dataset(tmp_path, n=1)
    fc = cache.FrameCache(ds)
    fc.prepare(files)
    stat = files[0].stat()
    os.utime(files[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert fc.is_valid(files) is False
    assert fc.prepare(files) == 1


def test_cache_is_invalidated_when_source_size_changes(tmp_path):
    ds, files = make_dataset(tmp_path, n=1)
    fc = cache.FrameCache(ds)
    fc.prepare(files)
    pixels = np.full((4, 5, 3), 9.0, dtype=np.float32)
    exr.write_exr(files[0], pixels, ["R", "G", "B"], dtype="float")
    assert fc.is_valid(files) is False
    fc.prepare(files)
    assert np.array_equal(fc.get_frame(files[0]), pixels)


def test_new_source_file_invalidates_cache(tmp_path):
    ds, files = make_dataset(tmp_path, n=1)
    fc = cache.FrameCache(ds)
    fc.prepare(files)
    extra = files[0].with_name("a_in_2000.exr")
    exr.write_exr(extra, np.ones((4, 5, 3), dtype=np.float32), ["R", "G", "B"], dtype="float")
    assert fc.is_valid(files + [extra]) is False


def test_rebuild_flag_decodes_again_even_when_valid(tmp_path):
    ds, files = make_dataset(tmp_path, n=1)
    fc = cache.FrameCache(ds)
    fc.prepare(files)
    calls = {"n": 0}

    def decoder(path):
        calls["n"] += 1
        return exr.read_frame(path)

    fc.prepare(files, rebuild=True, decoder=decoder)
    assert calls["n"] == 1


def test_corrupt_cache_file_is_rebuilt_on_read(tmp_path):
    ds, files = make_dataset(tmp_path, n=1)
    fc = cache.FrameCache(ds)
    fc.prepare(files)
    manifest = json.loads((ds / "_cache" / "manifest.json").read_text())
    cache_file = ds / "_cache" / manifest["entries"][files[0].name]["cache"]
    cache_file.write_bytes(b"garbage")
    loaded = fc.get_frame(files[0])
    assert np.array_equal(loaded, exr.read_frame(files[0]))


def test_estimate_rejects_unreadable_file(tmp_path):
    bad = tmp_path / "bad_in_1.exr"
    bad.write_bytes(b"nope")
    with pytest.raises(DataError):
        cache.estimate_cache_bytes([bad])


def test_progress_callback_reports_counts(tmp_path):
    ds, files = make_dataset(tmp_path, n=3)
    fc = cache.FrameCache(ds)
    seen = []
    fc.prepare(files, on_progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]
