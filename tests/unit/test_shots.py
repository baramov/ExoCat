import pytest

from exocat.data import shots
from exocat.errors import DatasetError

pytestmark = pytest.mark.unit


def touch(path, content=b"exr"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_list_datasets_is_alphabetical_and_ignores_files(tmp_path):
    touch(tmp_path / "_work" / "shot02" / "a_in_1.exr")
    touch(tmp_path / "_work" / "shot01" / "a_in_1.exr")
    touch(tmp_path / "_work" / "note.txt", b"x")
    (tmp_path / "_work" / ".hidden").mkdir()
    assert [p.name for p in shots.list_datasets(tmp_path / "_work")] == ["shot01", "shot02"]


def test_dataset_root_status(tmp_path):
    ds = tmp_path / "shot"
    ds.mkdir()
    assert shots.dataset_root_status(ds) == "empty"
    touch(ds / "plate_in_1001.exr")
    assert shots.dataset_root_status(ds) == "new exr"
    (ds / "plate_in_1001.exr").unlink()
    (ds / "input").mkdir()
    assert shots.dataset_root_status(ds) == "ready"
    touch(ds / "new_in_1002.exr")
    (ds / "input").rmdir()
    assert shots.dataset_root_status(ds) == "new exr"


def test_prepare_input_moves_root_exr_and_keeps_other_files(tmp_path):
    ds = tmp_path / "shot01"
    touch(ds / "plate_in_1001.exr", b"in")
    touch(ds / "plate_gt_1001.exr", b"gt")
    touch(ds / "notes.txt", b"keep")
    moved = shots.prepare_input("shot01", ds)
    assert moved == 2
    assert (ds / "input" / "plate_in_1001.exr").read_bytes() == b"in"
    assert (ds / "input" / "plate_gt_1001.exr").read_bytes() == b"gt"
    assert (ds / "notes.txt").exists()
    assert not (ds / "plate_in_1001.exr").exists()
    assert shots.prepare_input("shot01", ds) == 0


def test_prepare_input_moves_later_files_into_existing_input(tmp_path):
    ds = tmp_path / "shot01"
    touch(ds / "input" / "plate_in_1001.exr", b"old")
    touch(ds / "plate_in_1002.exr", b"new")
    assert shots.prepare_input("shot01", ds) == 1
    assert (ds / "input" / "plate_in_1002.exr").exists()


def test_prepare_input_collision_fails_without_touching_files(tmp_path):
    ds = tmp_path / "shot02"
    touch(ds / "input" / "plate_in_1001.exr", b"existing")
    touch(ds / "plate_in_1001.exr", b"root")
    touch(ds / "plate_gt_1001.exr", b"gt")
    with pytest.raises(DatasetError) as info:
        shots.prepare_input("shot02", ds)
    assert info.value.message == (
        "input/plate_in_1001.exr already exists, the file in the folder root was not moved"
    )
    assert info.value.hint == "rename or remove one of the two files, then run again"
    assert (ds / "plate_in_1001.exr").read_bytes() == b"root"
    assert (ds / "plate_gt_1001.exr").exists()
    assert (ds / "input" / "plate_in_1001.exr").read_bytes() == b"existing"


def test_pair_frames_matches_by_frame_and_prefix_is_free(tmp_path):
    files_in = [
        touch(tmp_path / "input" / "a_in_1001.exr", b"in1"),
        touch(tmp_path / "input" / "a_in_1002.exr", b"in2"),
    ]
    files_gt = [
        touch(tmp_path / "input" / "b_gt_1002.exr", b"gt2"),
        touch(tmp_path / "input" / "b_gt_1001.exr", b"gt1"),
    ]
    result = shots.pair_files("shot", files_in, files_gt)
    assert [(p.frame, p.input_path.name, p.gt_path.name) for p in result.pairs] == [
        (1001, "a_in_1001.exr", "b_gt_1001.exr"),
        (1002, "a_in_1002.exr", "b_gt_1002.exr"),
    ]
    assert result.warnings == []


def test_pair_frames_skips_unpaired_with_warning(tmp_path):
    files_in = [
        touch(tmp_path / "input" / "a_in_1001.exr", b"in1"),
        touch(tmp_path / "input" / "a_in_1002.exr", b"in2"),
    ]
    files_gt = [
        touch(tmp_path / "input" / "a_gt_1001.exr", b"gt1"),
        touch(tmp_path / "input" / "a_gt_1003.exr", b"gt3"),
    ]
    result = shots.pair_files("shot", files_in, files_gt)
    assert [p.frame for p in result.pairs] == [1001]
    assert len(result.warnings) == 2
    assert "a_in_1002.exr" in result.warnings[0]
    assert "a_gt_1003.exr" in result.warnings[1]


def test_byte_identical_duplicate_is_skipped_with_warning(tmp_path):
    files_in = [
        touch(tmp_path / "input" / "a_in_1001.exr", b"same"),
        touch(tmp_path / "input" / "b_in_1001.exr", b"same"),
    ]
    files_gt = [touch(tmp_path / "input" / "a_gt_1001.exr", b"gt")]
    result = shots.pair_files("shot", files_in, files_gt)
    assert len(result.pairs) == 1
    assert result.pairs[0].input_path.name == "a_in_1001.exr"
    assert any("b_in_1001.exr" in w and "duplicate" in w for w in result.warnings)


def test_conflicting_duplicate_is_an_error(tmp_path):
    files_in = [
        touch(tmp_path / "input" / "a_in_1001.exr", b"one"),
        touch(tmp_path / "input" / "b_in_1001.exr", b"two"),
    ]
    files_gt = [touch(tmp_path / "input" / "a_gt_1001.exr", b"gt")]
    with pytest.raises(DatasetError) as info:
        shots.pair_files("shot", files_in, files_gt)
    assert "a_in_1001.exr" in info.value.message
    assert "b_in_1001.exr" in info.value.message


def test_test_frames_are_collected_separately(tmp_path):
    files_in = [touch(tmp_path / "input" / "a_in_1001.exr", b"in")]
    files_gt = [touch(tmp_path / "input" / "a_gt_1001.exr", b"gt")]
    tests = [
        touch(tmp_path / "input" / "a_test_1010.exr", b"t10"),
        touch(tmp_path / "input" / "a_test_1005.exr", b"t5"),
    ]
    result = shots.pair_files("shot", files_in, files_gt, tests)
    assert [p.name for p in result.test_files] == ["a_test_1005.exr", "a_test_1010.exr"]


def test_parse_side_ignores_non_matching_exr(tmp_path):
    files = [
        touch(tmp_path / "a_in_1001.exr", b"in"),
        touch(tmp_path / "weird.exr", b"x"),
    ]
    side = shots.classify_files("shot", files)
    assert [p.name for p in side["in"]] == ["a_in_1001.exr"]
    assert side["gt"] == []
    assert side["test"] == []
    assert side["ignored"] == [files[1]]
