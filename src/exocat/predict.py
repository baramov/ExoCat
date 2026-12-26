"""Run the exported final model of a dataset on its frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from exocat.config import Settings, newest_run_record
from exocat.contract import format_timestamp, parse_shot_filename
from exocat.data import exr
from exocat.data.dataset import CropLoader, DatasetScan
from exocat.errors import ConfigError, DatasetError, ExoCatError
from exocat.events import ErrorEvent, LogEvent
from exocat.training import checkpoint


@dataclass
class PredictResult:
    folder: Path
    files: list[Path]


def _unique_folder(output_dir: Path, base: str) -> Path:
    n = 1
    while True:
        name = f"predict_{base}" if n == 1 else f"predict_{base}_{n}"
        candidate = output_dir / name
        if not candidate.exists():
            return candidate
        n += 1


def _output_name(source: Path) -> str:
    parsed = parse_shot_filename(source.name)
    if parsed is None:
        return f"{source.stem}_out{source.suffix}"
    return f"{parsed.prefix}_out_{parsed.frame_text}.exr"


def _resolve_device(device: str | None, record_device: str) -> torch.device:
    target_device = torch.device(device or record_device or "cpu")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if target_device.type == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return target_device


def _torchscript_load(path: Path, map_location: torch.device):
    import warnings

    loader = getattr(getattr(torch, "jit", None), "load", None)
    if loader is None:
        from torch.jit._serialization import load as loader  # type: ignore[no-redef]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return loader(str(path), map_location=map_location)


def _load_scripted(final_model: Path, target_device: torch.device):
    try:
        scripted = _torchscript_load(final_model, target_device)
    except Exception as exc:
        raise ConfigError(f"cannot load exported model {final_model.name}: {exc}") from exc
    scripted.eval()
    return scripted


def _infer_frame(
    dataset: str,
    scripted: torch.nn.Module,
    loader: CropLoader,
    scan: DatasetScan,
    source: Path,
    target_device: torch.device,
    folder: Path,
) -> Path:
    input_frame = loader.load_input_frame(source)
    tensor = torch.from_numpy(np.ascontiguousarray(input_frame.transpose(2, 0, 1))).unsqueeze(0)
    tensor = tensor.to(device=target_device, dtype=torch.float32)
    with torch.no_grad():
        output = scripted(tensor)
    if output.ndim != 4 or output.shape[0] != 1:
        raise DatasetError(
            dataset, f"model returned unexpected shape {tuple(output.shape)} for {source.name}"
        )
    if output.shape[1] != len(scan.channels_out):
        raise DatasetError(
            dataset,
            f"model returned {output.shape[1]} channels, expected {len(scan.channels_out)}",
        )
    if tuple(output.shape[2:]) != input_frame.shape[:2]:
        raise DatasetError(
            dataset,
            f"model output size {tuple(output.shape[2:])} does not match input "
            f"{input_frame.shape[:2]}",
        )
    result = output[0].permute(1, 2, 0).detach().to("cpu").numpy().astype(np.float32)
    output_path = folder / _output_name(source)
    exr.write_exr(output_path, result, scan.channels_out, dtype="float")
    return output_path


def predict_dataset(dataset: str, dataset_dir: Path, *, device: str | None = None) -> PredictResult:
    output_dir = dataset_dir / "output"
    found = newest_run_record(output_dir, dataset)
    if found is None:
        raise ConfigError(
            f"no run record found for {dataset}",
            hint="train the dataset before running predict",
        )
    record, _record_path = found
    final_model = checkpoint.final_model_path(output_dir, record.suffix)
    if final_model is None:
        raise ConfigError(
            f"no exported model found for {dataset} run {record.suffix}",
            hint="finish training or resume the run to produce a .pt file",
        )
    scan_settings = Settings(
        crop_size=1,
        channel_classes=dict(record.settings.channel_classes),
        residual=record.settings.residual,
        device="cpu",
    )
    scan = DatasetScan.scan(dataset, dataset_dir, settings=scan_settings, prepare=False)
    if scan.channels_in != record.channels_in or scan.channels_out != record.channels_out:
        raise DatasetError(
            dataset,
            "dataset channels differ from the run record",
            hint="use a dataset matching the trained channel layout",
        )
    target_device = _resolve_device(device, record.device)
    scripted = _load_scripted(final_model, target_device)
    loader = CropLoader(scan)
    frames = scan.test_files if scan.test_files else [pair.input_path for pair in scan.pairs]
    folder = _unique_folder(output_dir, format_timestamp())
    files = [
        _infer_frame(dataset, scripted, loader, scan, source, target_device, folder)
        for source in frames
    ]
    return PredictResult(folder=folder, files=files)


def run_predict_cli(dataset: str, *, reporter, work_dir: Path) -> int:
    from exocat.data import shots

    dataset_dir = work_dir / dataset
    if not shots.is_valid_dataset_name(dataset) or not dataset_dir.is_dir():
        reporter(ErrorEvent(dataset=dataset, message=f"dataset {dataset!r} not found in _work"))
        return 1
    try:
        result = predict_dataset(dataset, dataset_dir)
    except ExoCatError as exc:
        reporter(ErrorEvent(dataset=dataset, message=exc.message, hint=exc.hint))
        return 1
    for path in result.files:
        reporter(LogEvent(tag="predict", message=f"{path.parent.name}/{path.name}"))
    reporter(
        LogEvent(tag="predict", message=f"{len(result.files)} frames written to {result.folder}")
    )
    return 0
