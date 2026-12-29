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


def test_manifest_invalid_shapes_and_missing_entries_are_rejected(tmp_path):
    from exocat.data.cache import FrameCache

    cache = FrameCache(tmp_path)
    assert cache.load_manifest() is None
    cache.cache_dir.mkdir(parents=True)
    cache.manifest_path.write_text("[]")
    assert cache.load_manifest() is None
    cache.manifest_path.write_text('{"version": 1}')
    assert cache.load_manifest() is None
    cache.manifest_path.write_text('{"entries": {}}')
    assert cache.load_manifest() == {"entries": {}}


def test_save_manifest_without_loaded_manifest_does_nothing(tmp_path):
    from exocat.data.cache import FrameCache

    cache = FrameCache(tmp_path)
    cache.save_manifest()
    assert not cache.cache_dir.exists()


def test_cache_validity_and_get_frame_rebuild_manifest(tmp_path):
    import numpy as np

    from exocat.data.cache import FrameCache

    source = tmp_path / "frame.exr"
    source.write_bytes(b"data")
    files = [source]
    cache = FrameCache(tmp_path)

    def decoder(path):
        return np.full((2, 3, 1), 7.0, dtype=np.float32)

    assert cache.prepare(files, decoder=decoder) == 1
    assert cache.prepare(files, decoder=decoder) == 0
    assert cache.is_valid(files)
    cached_file = cache.cache_dir / cache.load_manifest()["entries"]["frame.exr"]["cache"]
    cached_file.unlink()
    assert not cache.is_valid(files)
    source.unlink()
    assert not cache.is_valid(files)

    source.write_bytes(b"data2")
    fresh = FrameCache(tmp_path / "fresh")
    (tmp_path / "fresh").mkdir()
    read = fresh.get_frame(source, decoder=decoder)
    assert np.allclose(read, 7.0)
    assert fresh.load_manifest()["entries"]["frame.exr"]["shape"] == [2, 3, 1]
