"""Dataset folders, EXR file discovery, input preparation and frame pairing."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from exocat.contract import parse_shot_filename
from exocat.errors import DatasetError


def is_exr(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".exr"


def list_exr_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted((p for p in directory.iterdir() if is_exr(p)), key=lambda p: p.name)


def is_valid_dataset_name(name: str) -> bool:
    return (
        bool(name)
        and name not in {".", ".."}
        and not name.startswith(".")
        and Path(name).name == name
    )


def list_datasets(work_dir: Path) -> list[Path]:
    if not work_dir.is_dir():
        return []
    return sorted(
        (p for p in work_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )


def dataset_root_status(dataset_dir: Path) -> str:
    if (dataset_dir / "input").is_dir():
        return "ready"
    if list_exr_files(dataset_dir):
        return "new exr"
    return "empty"


def prepare_input(dataset: str, dataset_dir: Path) -> int:
    root_files = list_exr_files(dataset_dir)
    if not root_files:
        return 0
    input_dir = dataset_dir / "input"
    for path in root_files:
        if (input_dir / path.name).exists():
            raise DatasetError(
                dataset,
                f"input/{path.name} already exists, the file in the folder root was not moved",
                hint="rename or remove one of the two files, then run again",
            )
    input_dir.mkdir(parents=True, exist_ok=True)
    for path in root_files:
        shutil.move(str(path), str(input_dir / path.name))
    return len(root_files)


def classify_files(dataset: str, files: list[Path]) -> dict[str, list[Path]]:
    side: dict[str, list[Path]] = {"in": [], "gt": [], "test": [], "ignored": []}
    for path in files:
        parsed = parse_shot_filename(path.name)
        if parsed is None:
            side["ignored"].append(path)
        else:
            side[parsed.kind].append(path)
    for key in side:
        side[key].sort(key=lambda p: p.name)
    return side


@dataclass(frozen=True)
class Pair:
    frame: int
    input_path: Path
    gt_path: Path


@dataclass
class PairingResult:
    pairs: list[Pair] = field(default_factory=list)
    test_files: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dedupe_side(
    dataset: str,
    kind: str,
    files: list[Path],
    warnings: list[str],
) -> dict[int, Path]:
    by_frame: dict[int, list[Path]] = {}
    for path in sorted(files, key=lambda p: p.name):
        parsed = parse_shot_filename(path.name)
        if parsed is None or parsed.kind != kind:
            continue
        by_frame.setdefault(parsed.frame, []).append(path)
    chosen: dict[int, Path] = {}
    for frame, paths in sorted(by_frame.items()):
        kept = paths[0]
        kept_digest: str | None = None
        for other in paths[1:]:
            if kept_digest is None:
                kept_digest = _file_digest(kept)
            if _file_digest(other) == kept_digest:
                warnings.append(
                    f"duplicate {kind} frame {frame}: {other.name} is byte-identical "
                    f"to {kept.name}, skipped"
                )
            else:
                raise DatasetError(
                    dataset,
                    f"conflicting {kind} files for frame {frame}: {kept.name} and {other.name}",
                    hint="keep one file for each frame",
                )
        chosen[frame] = kept
    return chosen


def pair_files(
    dataset: str,
    input_files: list[Path],
    gt_files: list[Path],
    test_files: list[Path] | None = None,
) -> PairingResult:
    warnings: list[str] = []
    inputs = _dedupe_side(dataset, "in", input_files, warnings)
    gts = _dedupe_side(dataset, "gt", gt_files, warnings)
    tests = _dedupe_side(dataset, "test", test_files or [], warnings)
    result = PairingResult(warnings=warnings)
    pair_frames = sorted(set(inputs) & set(gts))
    result.pairs = [
        Pair(frame=frame, input_path=inputs[frame], gt_path=gts[frame]) for frame in pair_frames
    ]
    for frame in sorted(set(inputs) - set(gts)):
        warnings.append(f"unpaired in frame {frame}: {inputs[frame].name} skipped")
    for frame in sorted(set(gts) - set(inputs)):
        warnings.append(f"unpaired gt frame {frame}: {gts[frame].name} skipped")
    result.test_files = [tests[frame] for frame in sorted(tests)]
    return result
