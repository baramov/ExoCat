import numpy as np
import pytest

from exocat.config import Settings
from exocat.data import cache as frame_cache
from exocat.data import exr
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.errors import ConfigError, DatasetError

pytestmark = pytest.mark.pipeline


def write_frame(path, value, channels, h=8, w=10, dtype="float"):
    arr = np.stack(
        [np.full((h, w), value + i, dtype=np.float32) for i in range(len(channels))], axis=-1
    )
    exr.write_exr(path, arr, channels, dtype=dtype)
    return arr


def make_dataset(tmp_path, name="shot01", pairs=2, test=True, extra_in=False):
    root = tmp_path / "_work" / name
    root.mkdir(parents=True)
    channels_in = ["R", "G", "B", "depth.Z"] if extra_in else ["R", "G", "B"]
    for i in range(pairs):
        frame = 1001 + i
        write_frame(root / f"plate_in_{frame}.exr", 1.0 + i, channels_in)
        write_frame(root / f"plate_gt_{frame}.exr", 10.0 + i, ["R", "G", "B", "A"])
    if test:
        write_frame(root / "plate_test_1050.exr", 2.0, ["R", "G", "B", "extra"])
    return root, channels_in


def settings(crop=4):
    return Settings(crop_size=crop)


def test_scan_moves_input_and_reports_pairs_channels_and_norm(tmp_path):
    root, _ = make_dataset(tmp_path)
    scan = DatasetScan.scan("shot01", root, settings=settings())
    assert scan.moved_count == 5
    assert (root / "input" / "plate_in_1001.exr").exists()
    assert [p.frame for p in scan.pairs] == [1001, 1002]
    assert [p.name for p in scan.test_files] == ["plate_test_1050.exr"]
    assert scan.channels_in == ["R", "G", "B"]
    assert scan.channels_out == ["R", "G", "B", "A"]
    assert scan.width == 10 and scan.height == 8
    assert scan.dtype == "float"
    assert scan.norm_in == {"R": 1.0, "G": 1.0, "B": 1.0}
    assert scan.norm_out == {"R": 0.1, "G": 0.1, "B": 0.1, "A": 0.05}
    assert scan.ranges_in["R"] == (1.0, 2.0)
    assert scan.ranges_out["R"] == (10.0, 11.0)
    assert scan.residual is False
    assert scan.warnings == []
    assert scan.channel_classes["R"] == "colour"
    assert scan.channel_classes["A"] == "matte"


def test_scan_does_not_move_when_prepare_false_and_reads_root(tmp_path):
    root, _ = make_dataset(tmp_path)
    scan = DatasetScan.scan("shot01", root, settings=settings(), prepare=False)
    assert scan.moved_count == 0
    assert not (root / "input").exists()
    assert len(scan.pairs) == 2


def test_scan_residual_enabled_when_sets_equal_and_can_be_disabled(tmp_path):
    from exocat.data.dataset import residual_channel_map

    root = tmp_path / "_work" / "same"
    root.mkdir(parents=True)
    for i in range(2):
        write_frame(root / f"a_in_{i}.exr", 1.0, ["R", "G", "B"])
        write_frame(root / f"a_gt_{i}.exr", 2.0, ["R", "G", "B"])
    scan = DatasetScan.scan("same", root, settings=settings())
    assert scan.channels_in == ["R", "G", "B"]
    assert scan.channels_out == ["R", "G", "B"]
    assert scan.residual is True
    assert scan.residual_map == [0, 1, 2]
    disabled = DatasetScan.scan(
        "same", root, settings=Settings(crop_size=4, residual=False), prepare=False
    )
    assert disabled.residual is False
    assert disabled.residual_map == []
    assert residual_channel_map(["R", "G", "B"], ["B", "G", "R"]) == [2, 1, 0]
    assert residual_channel_map(["R", "G"], ["R", "G", "B"]) is None


def test_scan_warns_when_no_test_frames(tmp_path):
    root, _ = make_dataset(tmp_path, test=False)
    scan = DatasetScan.scan("shot01", root, settings=settings())
    assert scan.test_files == []
    assert any("no test frames" in w for w in scan.warnings)


def test_test_frame_extra_channels_are_ignored_when_loading(tmp_path):
    root, _ = make_dataset(tmp_path, test=True)
    scan = DatasetScan.scan("shot01", root, settings=settings())
    loader = CropLoader(scan)
    frame = loader.load_test_frame(scan.test_files[0])
    assert frame.shape == (8, 10, 3)
    assert frame[0, 0].tolist() == [2.0, 3.0, 4.0]


def test_test_frame_missing_input_channel_is_error(tmp_path):
    root, _ = make_dataset(tmp_path, test=False)
    write_frame(root / "plate_test_1050.exr", 1.0, ["R", "G"])
    with pytest.raises(DatasetError) as info:
        DatasetScan.scan("shot01", root, settings=settings())
    assert "plate_test_1050.exr" in info.value.message
    assert "B" in info.value.message


def test_differing_channels_on_one_side_are_error_naming_files(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1)
    write_frame(root / "plate_in_1002.exr", 1.0, ["R", "G", "B", "A"])
    write_frame(root / "plate_gt_1002.exr", 1.0, ["R", "G", "B", "A"])
    with pytest.raises(DatasetError) as info:
        DatasetScan.scan("shot01", root, settings=settings())
    assert "plate_in_1001.exr" in info.value.message
    assert "plate_in_1002.exr" in info.value.message


def test_differing_resolutions_are_error_naming_files(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1)
    write_frame(root / "plate_in_1002.exr", 1.0, ["R", "G", "B"], h=9, w=10)
    write_frame(root / "plate_gt_1002.exr", 1.0, ["R", "G", "B", "A"], h=9, w=10)
    with pytest.raises(DatasetError) as info:
        DatasetScan.scan("shot01", root, settings=settings())
    assert "plate_in_1001.exr" in info.value.message or "plate_in_1002.exr" in info.value.message
    assert "resolution" in info.value.message


def test_frame_smaller_than_crop_is_error(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1)
    with pytest.raises(DatasetError) as info:
        DatasetScan.scan("shot01", root, settings=Settings(crop_size=32))
    assert "smaller than crop size" in info.value.message


def test_corrupt_file_is_error(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1)
    (root / "plate_in_1001.exr").write_bytes(b"broken")
    with pytest.raises(DatasetError) as info:
        DatasetScan.scan("shot01", root, settings=settings())
    assert "plate_in_1001.exr" in info.value.message


def test_unpaired_files_skipped_with_warning(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1, test=False)
    write_frame(root / "plate_in_2000.exr", 1.0, ["R", "G", "B"])
    scan = DatasetScan.scan("shot01", root, settings=settings())
    assert [p.frame for p in scan.pairs] == [1001]
    assert any("plate_in_2000.exr" in w for w in scan.warnings)


def test_scan_warns_about_ignored_exr_without_marker(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1, test=False)
    write_frame(root / "weird.exr", 1.0, ["R", "G", "B"])
    scan = DatasetScan.scan("shot01", root, settings=settings())
    assert any("weird.exr" in w for w in scan.warnings)


def test_channel_class_override_changes_colour_and_matte_mask(tmp_path):
    root, _ = make_dataset(tmp_path, extra_in=False)
    s = Settings(crop_size=4, channel_classes={"B": "data", "A": "colour"})
    scan = DatasetScan.scan("shot01", root, settings=s)
    assert scan.channel_classes["B"] == "data"
    assert scan.channel_classes["A"] == "colour"
    assert scan.colour_mask_in == [True, True, False]
    assert scan.colour_mask_out == [True, True, False, True]
    assert scan.matte_mask_out == [False, False, False, False]


def test_crop_loader_reads_crops_and_cache_matches_direct(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=2)
    scan = DatasetScan.scan("shot01", root, settings=settings(), prepare=False)
    direct = CropLoader(scan)
    inp, gt = direct.load_pair(0, x=2, y=1, crop_size=4)
    assert inp.shape == (4, 4, 3)
    assert gt.shape == (4, 4, 4)
    assert inp[0, 0].tolist() == [1.0, 2.0, 3.0]
    assert gt[0, 0].tolist() == [10.0, 11.0, 12.0, 13.0]
    fc = frame_cache.FrameCache(root)
    files = [p.input_path for p in scan.pairs] + [p.gt_path for p in scan.pairs]
    fc.prepare(files)
    cached = CropLoader(scan, fc)
    inp2, gt2 = cached.load_pair(0, x=2, y=1, crop_size=4)
    assert np.array_equal(inp, inp2)
    assert np.array_equal(gt, gt2)
    assert np.array_equal(
        cached.load_test_frame(scan.test_files[0]), direct.load_test_frame(scan.test_files[0])
    )


def test_norm_is_computed_from_training_frames_only(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1, test=False)
    write_frame(root / "plate_test_1500.exr", 1000.0, ["R", "G", "B"])
    scan = DatasetScan.scan("shot01", root, settings=settings())
    assert scan.norm_in["R"] == 1.0


def test_empty_dataset_raises(tmp_path):
    root = tmp_path / "_work" / "empty"
    root.mkdir(parents=True)
    with pytest.raises(DatasetError):
        DatasetScan.scan("empty", root, settings=settings())


def test_invalid_settings_rejected_before_scan(tmp_path):
    root, _ = make_dataset(tmp_path, pairs=1)
    with pytest.raises(ConfigError):
        DatasetScan.scan("shot01", root, settings=Settings(crop_size=0))
