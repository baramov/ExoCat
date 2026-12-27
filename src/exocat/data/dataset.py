"""Dataset validation, channel resolution, normalisation and crop loading."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from exocat.config import Settings
from exocat.contract import classify_channel, parse_shot_filename
from exocat.data import exr, shots, stats
from exocat.data.cache import FrameCache
from exocat.data.shots import Pair, PairingResult
from exocat.errors import DataError, DatasetError

FrameSource = Callable[[Path], np.ndarray]


@dataclass
class DatasetScan:
    name: str
    root: Path
    input_dir: Path
    pairs: list[Pair]
    test_files: list[Path]
    channels_in: list[str]
    channels_out: list[str]
    channel_classes: dict[str, str]
    width: int
    height: int
    dtype: str
    norm_in: dict[str, float]
    norm_out: dict[str, float]
    percentiles_in: dict[str, float]
    percentiles_out: dict[str, float]
    ranges_in: dict[str, tuple[float, float]]
    ranges_out: dict[str, tuple[float, float]]
    residual: bool
    residual_map: list[int]
    warnings: list[str] = field(default_factory=list)
    moved_count: int = 0
    test_channel_indices: dict[str, list[int]] = field(default_factory=dict)
    crop_size: int = 256

    @property
    def colour_mask_in(self) -> list[bool]:
        return [self.channel_classes[name] == "colour" for name in self.channels_in]

    @property
    def colour_mask_out(self) -> list[bool]:
        return [self.channel_classes[name] == "colour" for name in self.channels_out]

    @property
    def matte_mask_out(self) -> list[bool]:
        return [self.channel_classes[name] == "matte" for name in self.channels_out]

    @property
    def matte_mask_in(self) -> list[bool]:
        return [self.channel_classes[name] == "matte" for name in self.channels_in]

    @classmethod
    def scan(
        cls,
        name: str,
        dataset_dir: Path,
        settings: Settings | None = None,
        *,
        prepare: bool = True,
        frame_source: FrameSource | None = None,
    ) -> DatasetScan:
        settings = settings or Settings()
        settings.validate()
        source_dir, moved_count = _resolve_source_dir(name, dataset_dir, prepare)
        files = shots.list_exr_files(source_dir)
        if not files:
            raise DatasetError(name, "no EXR files found")
        classify = shots.classify_files(name, files)
        pairing = shots.pair_files(name, classify["in"], classify["gt"], classify["test"])
        warnings = list(pairing.warnings)
        warnings.extend(
            f"ignored EXR file without marker: {ignored.name}" for ignored in classify["ignored"]
        )
        if not pairing.pairs:
            raise DatasetError(
                name,
                "no EXR pairs found",
                hint="each frame needs a _in_ and a _gt_ file with the same frame number",
            )
        meta = _inspect_pair_files(name, pairing, settings.crop_size)
        test_indices = _check_test_files(name, pairing.test_files, meta.channels_in)
        if not pairing.test_files:
            warnings.append("no test frames: previews disabled")
        source = frame_source or exr.read_frame
        _validate_test_frames_decode(name, pairing.test_files, test_indices, source)
        norm_in_result, norm_out_result = _compute_norms(
            name, pairing, meta.channels_in, meta.channels_out, source
        )
        warnings.extend(norm_in_result.warnings)
        warnings.extend(norm_out_result.warnings)
        channel_classes = {
            channel: classify_channel(channel, settings.channel_classes)
            for channel in meta.channels_in
            + [c for c in meta.channels_out if c not in meta.channels_in]
        }
        map_result = residual_channel_map(meta.channels_in, meta.channels_out)
        residual_map = map_result if settings.residual and map_result is not None else None
        return cls(
            name=name,
            root=dataset_dir,
            input_dir=source_dir,
            pairs=pairing.pairs,
            test_files=pairing.test_files,
            channels_in=meta.channels_in,
            channels_out=meta.channels_out,
            channel_classes=channel_classes,
            width=meta.width,
            height=meta.height,
            dtype=meta.dtype,
            norm_in=norm_in_result.norms,
            norm_out=norm_out_result.norms,
            percentiles_in=norm_in_result.percentiles,
            percentiles_out=norm_out_result.percentiles,
            ranges_in=norm_in_result.ranges,
            ranges_out=norm_out_result.ranges,
            residual=residual_map is not None,
            residual_map=residual_map or [],
            warnings=warnings,
            moved_count=moved_count,
            test_channel_indices=test_indices,
            crop_size=settings.crop_size,
        )


@dataclass
class _TrainingMeta:
    channels_in: list[str]
    channels_out: list[str]
    width: int
    height: int
    dtype: str


def _resolve_source_dir(name: str, dataset_dir: Path, prepare: bool) -> tuple[Path, int]:
    moved_count = shots.prepare_input(name, dataset_dir) if prepare else 0
    input_dir = dataset_dir / "input"
    if input_dir.is_dir():
        return input_dir, moved_count
    if prepare:
        raise DatasetError(
            name,
            "no EXR files found",
            hint="put <prefix>_in_<frame>.exr and <prefix>_gt_<frame>.exr into the dataset folder",
        )
    return dataset_dir, moved_count


def _inspect_pair_files(
    name: str,
    pairing: PairingResult,
    crop_size: int,
) -> _TrainingMeta:
    first_in = pairing.pairs[0].input_path
    first_gt = pairing.pairs[0].gt_path
    info_in = _read_info(name, first_in)
    info_gt = _read_info(name, first_gt)
    meta = _TrainingMeta(
        channels_in=list(info_in.channels),
        channels_out=list(info_gt.channels),
        width=info_in.width,
        height=info_in.height,
        dtype=info_in.dtype,
    )
    _validate_minimum_size(name, first_in, info_in, crop_size)
    _validate_minimum_size(name, first_gt, info_gt, crop_size)
    _validate_resolution(name, first_in, meta, first_gt, info_gt)
    dtypes = {info_in.dtype, info_gt.dtype}
    for pair in pairing.pairs[1:]:
        pair_types = _validate_pair(name, pair, first_in, first_gt, meta, crop_size)
        dtypes.update(pair_types)
    meta.dtype = dtypes.pop() if len(dtypes) == 1 else "mixed"
    return meta


def _validate_pair(
    name: str,
    pair: Pair,
    first_in: Path,
    first_gt: Path,
    meta: _TrainingMeta,
    crop_size: int,
) -> set[str]:
    info_in = _read_info(name, pair.input_path)
    info_gt = _read_info(name, pair.gt_path)
    if info_in.channels != meta.channels_in:
        raise _channel_error(
            name, "input", first_in, meta.channels_in, pair.input_path, info_in.channels
        )
    if info_gt.channels != meta.channels_out:
        raise _channel_error(
            name, "output", first_gt, meta.channels_out, pair.gt_path, info_gt.channels
        )
    _validate_resolution(name, first_in, meta, pair.input_path, info_in)
    _validate_resolution(name, first_in, meta, pair.gt_path, info_gt)
    _validate_minimum_size(name, pair.input_path, info_in, crop_size)
    _validate_minimum_size(name, pair.gt_path, info_gt, crop_size)
    return {info_in.dtype, info_gt.dtype}


def _check_test_files(
    name: str,
    test_files: list[Path],
    channels_in: list[str],
) -> dict[str, list[int]]:
    indices: dict[str, list[int]] = {}
    for test_path in test_files:
        info = _read_info(name, test_path)
        missing = [c for c in channels_in if c not in info.channels]
        if missing:
            raise DatasetError(
                name,
                f"test frame {test_path.name} is missing input channels: {', '.join(missing)}",
                hint="test frames must contain every input channel; extra channels are ignored",
            )
        indices[test_path.name] = [info.channels.index(c) for c in channels_in]
    return indices


def _validate_test_frames_decode(
    name: str,
    test_files: list[Path],
    indices: dict[str, list[int]],
    source: FrameSource,
) -> None:
    for test_path in test_files:
        frame = _decode(name, test_path, source)
        selected = indices[test_path.name]
        if frame.shape[2] <= max(selected):
            raise DatasetError(name, f"test frame {test_path.name} changed while scanning")


def _compute_norms(
    name: str,
    pairing: PairingResult,
    channels_in: list[str],
    channels_out: list[str],
    source: FrameSource,
) -> tuple[stats.NormResult, stats.NormResult]:
    accumulator_in = stats.NormAccumulator(channels_in)
    accumulator_out = stats.NormAccumulator(channels_out)
    for pair in pairing.pairs:
        accumulator_in.add_frame(_decode(name, pair.input_path, source))
        accumulator_out.add_frame(_decode(name, pair.gt_path, source))
    return accumulator_in.result(), accumulator_out.result()


def residual_channel_map(channels_in: list[str], channels_out: list[str]) -> list[int] | None:
    if len(channels_in) != len(channels_out) or set(channels_in) != set(channels_out):
        return None
    return [channels_in.index(channel) for channel in channels_out]


def _read_info(name: str, path: Path) -> exr.ExrInfo:
    try:
        return exr.read_info(path)
    except DataError as exc:
        raise DatasetError(name, f"{path.name}: {exc.message}") from exc


def _decode(name: str, path: Path, source: FrameSource) -> np.ndarray:
    try:
        frame = np.asarray(source(path), dtype=np.float32)
    except DataError as exc:
        raise DatasetError(name, f"{path.name}: {exc.message}") from exc
    if frame.ndim != 3:
        raise DatasetError(name, f"{path.name}: decoded frame has invalid shape {frame.shape}")
    return frame


def _channel_error(
    name: str,
    side: str,
    ref_path: Path,
    ref_channels: list[str],
    path: Path,
    channels: list[str],
) -> DatasetError:
    return DatasetError(
        name,
        f"{side} channel set differs: {ref_path.name} has {' '.join(ref_channels)}, "
        f"{path.name} has {' '.join(channels)}",
        hint="make all files on each side use the same channels",
    )


def _validate_resolution(
    name: str,
    ref_path: Path,
    meta: _TrainingMeta,
    path: Path,
    info: exr.ExrInfo,
) -> None:
    if info.width != meta.width or info.height != meta.height:
        raise DatasetError(
            name,
            f"resolution differs: {ref_path.name} is {meta.width}x{meta.height}, "
            f"{path.name} is {info.width}x{info.height}",
            hint="all frames in a dataset must have the same resolution",
        )


def _validate_minimum_size(
    name: str,
    path: Path,
    info: exr.ExrInfo,
    crop_size: int,
) -> None:
    if info.width < crop_size or info.height < crop_size:
        raise DatasetError(
            name,
            f"{path.name} is {info.width}x{info.height}, smaller than crop size {crop_size}",
            hint="reduce the crop size or use larger frames",
        )


@dataclass
class InspectEntry:
    name: str
    status: str
    pairs: int | None = None
    tests: int | None = None
    width: int | None = None
    height: int | None = None
    dtype: str | None = None
    channels_in: list[str] = field(default_factory=list)
    channels_out: list[str] = field(default_factory=list)
    norm_in: dict[str, float] = field(default_factory=dict)
    norm_out: dict[str, float] = field(default_factory=dict)
    ranges_in: dict[str, tuple[float, float]] = field(default_factory=dict)
    ranges_out: dict[str, tuple[float, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str | None = None


def _inspect_notes(scan: DatasetScan) -> list[str]:
    notes: list[str] = []
    for warning in scan.warnings:
        if warning == "no test frames: previews disabled":
            text = "no test frames, previews disabled"
        else:
            text = warning
        if text not in notes:
            notes.append(text)
    for side, norms in (("in", scan.norm_in), ("out", scan.norm_out)):
        entries = [f"{name} {value:g}" for name, value in norms.items() if value != 1.0]
        if entries:
            note = f"norm {side} " + ", ".join(entries)
            if note not in notes:
                notes.append(note)
    if len(scan.channels_out) > 6:
        note = f"{len(scan.channels_out)} output channels, full list in the log"
        if note not in notes:
            notes.append(note)
    return notes


def inspect_datasets(work_dir: Path) -> list[InspectEntry]:
    entries: list[InspectEntry] = []
    scan_settings = Settings(crop_size=1)
    for dataset_dir in shots.list_datasets(work_dir):
        name = dataset_dir.name
        status = shots.dataset_root_status(dataset_dir)
        if status == "empty":
            entries.append(InspectEntry(name=name, status="empty", notes=["empty, skipped"]))
            continue
        try:
            scan = DatasetScan.scan(name, dataset_dir, settings=scan_settings, prepare=False)
        except DatasetError as exc:
            entries.append(
                InspectEntry(name=name, status="failed", notes=[exc.message], error=exc.message)
            )
            continue
        entries.append(
            InspectEntry(
                name=name,
                status=status,
                pairs=len(scan.pairs),
                tests=len(scan.test_files),
                width=scan.width,
                height=scan.height,
                dtype=scan.dtype,
                channels_in=list(scan.channels_in),
                channels_out=list(scan.channels_out),
                norm_in=dict(scan.norm_in),
                norm_out=dict(scan.norm_out),
                ranges_in=dict(scan.ranges_in),
                ranges_out=dict(scan.ranges_out),
                notes=_inspect_notes(scan),
            )
        )
    return entries


FRAME_MEMORY_CACHE_BYTES = 256 * 1024 * 1024


class CropLoader:
    def __init__(self, dataset: DatasetScan, cache: FrameCache | None = None) -> None:
        self.dataset = dataset
        self.cache = cache
        self._memory_frames: dict[Path, np.ndarray] = {}
        self._memory_bytes = 0

    def _full_frame(self, path: Path) -> np.ndarray:
        if self.cache is not None:
            cached = self._memory_frames.get(path)
            if cached is not None:
                return cached
            frame = self.cache.get_frame(path)
            size = int(frame.nbytes)
            if size <= FRAME_MEMORY_CACHE_BYTES:
                while self._memory_frames and self._memory_bytes + size > FRAME_MEMORY_CACHE_BYTES:
                    old_path, old_frame = next(iter(self._memory_frames.items()))
                    del self._memory_frames[old_path]
                    self._memory_bytes -= int(old_frame.nbytes)
                self._memory_frames[path] = frame
                self._memory_bytes += size
            return frame
        return exr.read_frame(path)

    def _canonical_input(self, path: Path, frame: np.ndarray) -> np.ndarray:
        parsed = parse_shot_filename(path.name)
        if parsed is not None and parsed.kind == "test":
            indices = self.dataset.test_channel_indices[path.name]
            return np.ascontiguousarray(frame[:, :, indices])
        if frame.shape[2] != len(self.dataset.channels_in):
            raise DatasetError(
                self.dataset.name,
                f"input frame {path.name} has {frame.shape[2]} channels, "
                f"expected {len(self.dataset.channels_in)}",
            )
        return frame

    def _canonical_output(self, path: Path, frame: np.ndarray) -> np.ndarray:
        if frame.shape[2] != len(self.dataset.channels_out):
            raise DatasetError(
                self.dataset.name,
                f"output frame {path.name} has {frame.shape[2]} channels, "
                f"expected {len(self.dataset.channels_out)}",
            )
        return frame

    def load_pair(
        self, index: int, x: int, y: int, crop_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        pair = self.dataset.pairs[index]
        if self.cache is None:
            try:
                input_crop = exr.read_crop(
                    pair.input_path,
                    x,
                    y,
                    crop_size,
                    crop_size,
                    channels=self.dataset.channels_in,
                )
                gt_crop = exr.read_crop(
                    pair.gt_path,
                    x,
                    y,
                    crop_size,
                    crop_size,
                    channels=self.dataset.channels_out,
                )
            except DataError as exc:
                raise DatasetError(self.dataset.name, exc.message) from exc
            return input_crop, gt_crop
        input_frame = self._canonical_input(pair.input_path, self._full_frame(pair.input_path))
        gt_frame = self._canonical_output(pair.gt_path, self._full_frame(pair.gt_path))
        return (
            np.ascontiguousarray(input_frame[y : y + crop_size, x : x + crop_size, :]),
            np.ascontiguousarray(gt_frame[y : y + crop_size, x : x + crop_size, :]),
        )

    def load_test_frame(self, path: Path) -> np.ndarray:
        frame = self._full_frame(path)
        return np.ascontiguousarray(self._canonical_input(path, frame))

    def load_input_frame(self, path: Path) -> np.ndarray:
        parsed = parse_shot_filename(path.name)
        if parsed is not None and parsed.kind == "test":
            return np.ascontiguousarray(self._canonical_input(path, self._full_frame(path)))
        if parsed is not None and parsed.kind == "in":
            if self.cache is None:
                try:
                    return exr.read_frame(path, channels=self.dataset.channels_in)
                except DataError as exc:
                    raise DatasetError(self.dataset.name, exc.message) from exc
            return np.ascontiguousarray(self._canonical_input(path, self._full_frame(path)))
        raise DatasetError(self.dataset.name, f"{path.name} is not an input frame")
