"""Full export verification gates and CLI orchestration."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from exocat.errors import ConfigError, ExoCatError, VerificationError
from exocat.events import ErrorEvent, LogEvent
from exocat.models.sizes import SIZES
from exocat.models.wrapper import ModelSpec

PARITY_TOLERANCE = 1e-4
MODEL_FILE_RE = re.compile(r"^model_epoch_(\d+)_(.+)\.pt$")


def _torchscript_load(path: Path, map_location: str | torch.device):
    loader = getattr(getattr(torch, "jit", None), "load", None)
    if loader is None:
        from torch.jit._serialization import load as loader  # type: ignore[no-redef]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return loader(str(path), map_location=map_location)


def _probe_tensor(spec: ModelSpec, height: int, width: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randn(1, spec.cin, height, width, generator=generator)


def _resource_peak_mb() -> float | None:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return None
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def _accelerator() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def _clear_device_cache(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _compare_outputs(
    eager: torch.nn.Module,
    scripted: torch.nn.Module,
    x: torch.Tensor,
    label: str,
) -> tuple[float | None, str | None]:
    try:
        with torch.no_grad():
            expected = eager(x)
            actual = scripted(x)
    except Exception as exc:
        return None, f"{label}: {type(exc).__name__}: {exc}"
    if tuple(actual.shape) != tuple(expected.shape):
        return None, f"{label} output shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    if actual.dtype != torch.float32:
        return None, f"{label} output dtype {actual.dtype} != float32"
    if not bool(torch.isfinite(actual).all()):
        return None, f"{label} output contains non-finite values"
    return float((actual - expected).abs().max().item()), None


def _parity_gate(
    scripted: torch.nn.Module,
    eager: torch.nn.Module,
    spec: ModelSpec,
    crops_path: Path,
) -> dict[str, Any]:
    data = np.load(crops_path)
    crops = data["crops"]
    full = data["full"]
    if crops.ndim != 4 or crops.shape[0] < 20:
        count = 0 if crops.ndim != 4 else int(crops.shape[0])
        return {"ok": False, "error": f"parity needs at least 20 real crops, got {count}"}
    if crops.shape[1] != spec.cin or crops.shape[2] != crops.shape[3]:
        return {"ok": False, "error": f"unexpected crop array shape {tuple(crops.shape)}"}
    max_delta_crops = 0.0
    for crop in crops:
        x = torch.from_numpy(np.ascontiguousarray(crop, dtype=np.float32)).unsqueeze(0)
        delta, error = _compare_outputs(eager, scripted, x, "crop")
        if error is not None:
            return {"ok": False, "error": error}
        max_delta_crops = max(max_delta_crops, float(delta or 0.0))
    full_x = torch.from_numpy(np.ascontiguousarray(full, dtype=np.float32)).unsqueeze(0)
    start = time.perf_counter()
    max_delta_full, error = _compare_outputs(eager, scripted, full_x, "full-frame")
    full_time = time.perf_counter() - start
    if error is not None or max_delta_full is None:
        return {"ok": False, "error": error or "full-frame comparison failed"}
    ok = max_delta_crops <= PARITY_TOLERANCE and max_delta_full <= PARITY_TOLERANCE
    return {
        "ok": ok,
        "crops": int(crops.shape[0]),
        "max_delta_crops": max_delta_crops,
        "max_delta_full": max_delta_full,
        "full_shape": [int(full.shape[1]), int(full.shape[2])],
        "full_time_s": full_time,
        "tolerance": PARITY_TOLERANCE,
    }


def _device_matrix(
    pt_path: Path,
    spec: ModelSpec,
    probe_height: int = 33,
    probe_width: int = 47,
) -> dict[str, Any]:
    x_cpu = _probe_tensor(spec, probe_height, probe_width, seed=3)
    results: dict[str, Any] = {}
    results["cpu_fp32"] = _device_case(pt_path, spec, "cpu", "fp32", x_cpu, None)
    accelerator = _accelerator()
    if accelerator is None:
        results["gpu_fp32"] = {"skipped": True, "reason": "no GPU or MPS device available"}
        results["gpu_fp16"] = {"skipped": True, "reason": "no GPU or MPS device available"}
        return results
    fp32_case, fp32_output, fp32_error = _device_case(
        pt_path, spec, accelerator, "fp32", x_cpu, None, return_output=True
    )
    results["gpu_fp32"] = fp32_case
    if fp32_error:
        results["gpu_fp16"] = {"ok": False, "error": f"fp32 reference failed: {fp32_error}"}
        return results
    fp16_case, _output, _error = _device_case(
        pt_path, spec, accelerator, "fp16", x_cpu, fp32_output, return_output=True
    )
    results["gpu_fp16"] = fp16_case
    return results


def _device_case(
    pt_path: Path,
    spec: ModelSpec,
    device: str,
    dtype_name: str,
    x_cpu: torch.Tensor,
    reference: torch.Tensor | None,
    *,
    return_output: bool = False,
):
    dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    try:
        module = _torchscript_load(pt_path, device)
        module.eval()
        if dtype == torch.float16:
            module = module.half()
        x = x_cpu.to(device=device, dtype=dtype)
        with torch.no_grad():
            output = module(x)
        expected_shape = (1, spec.cout, x_cpu.shape[2], x_cpu.shape[3])
        ok = (
            tuple(output.shape) == expected_shape
            and output.dtype == dtype
            and bool(torch.isfinite(output).all())
        )
        result: dict[str, Any] = {
            "ok": bool(ok),
            "device": device,
            "dtype": dtype_name,
            "output_dtype": str(output.dtype).replace("torch.", ""),
            "shape": list(output.shape),
        }
        if reference is not None:
            delta = float((output.float() - reference.float()).abs().max().item())
            result["max_delta_vs_fp32"] = delta
        if return_output:
            return result, output.detach(), None
        return result
    except Exception as exc:
        failure = {
            "ok": False,
            "device": device,
            "dtype": dtype_name,
            "error": f"{type(exc).__name__}: {exc}",
        }
        if return_output:
            return failure, None, str(exc)
        return failure


def _size_shapes(spec: ModelSpec) -> list[tuple[int, int]]:
    multiple = SIZES[spec.size].frame_multiple
    return [
        (37, 53),
        (multiple, multiple * 2),
        (1, 1),
        (2, 3),
        (3, 5),
        (1080, 2048),
        (2160, 3840),
    ]


def _size_gate(pt_path: Path, spec: ModelSpec) -> dict[str, Any]:
    device = _accelerator() or "cpu"
    try:
        module = _torchscript_load(pt_path, device)
        module.eval()
    except Exception as exc:
        return {"ok": False, "device": device, "error": f"{type(exc).__name__}: {exc}", "sizes": []}
    results: list[dict[str, Any]] = []
    for height, width in _size_shapes(spec):
        gc.collect()
        _clear_device_cache(device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        entry: dict[str, Any] = {"height": height, "width": width, "device": device}
        x = torch.zeros(1, spec.cin, height, width, device=device)
        start = time.perf_counter()
        try:
            with torch.no_grad():
                output = module(x)
            elapsed = time.perf_counter() - start
            entry["time_s"] = elapsed
            entry["ok"] = tuple(output.shape) == (1, spec.cout, height, width)
            if device == "cuda":
                peak = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            elif device == "mps":
                peak = float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
            else:
                peak = _resource_peak_mb()
            entry["peak_memory_mb"] = peak
            if not entry["ok"]:
                entry["error"] = f"output shape {tuple(output.shape)}"
            del output
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            del x
            gc.collect()
            _clear_device_cache(device)
        results.append(entry)
    return {"ok": all(item["ok"] for item in results), "device": device, "sizes": results}


def _contract_gate(pt_path: Path, spec: ModelSpec) -> dict[str, Any]:
    try:
        module = _torchscript_load(pt_path, "cpu")
        module.eval()
        x = torch.zeros(1, spec.cin, 64, 64)
        with torch.no_grad():
            output = module(x)
        shape_ok = tuple(output.shape) == (1, spec.cout, 64, 64)
        dtype_ok = output.dtype == torch.float32
        wrong_channels = spec.cin + 1
        rejects_wrong = False
        try:
            with torch.no_grad():
                module(torch.zeros(1, wrong_channels, 32, 32))
        except Exception:
            rejects_wrong = True
        ok = bool(shape_ok and dtype_ok and rejects_wrong)
        return {
            "ok": ok,
            "batch": 1,
            "cin": spec.cin,
            "cout": spec.cout,
            "output_shape": list(output.shape),
            "rejects_wrong_channels": rejects_wrong,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def verify_command(args: argparse.Namespace) -> int:
    from exocat.training import checkpoint

    pt_path = Path(args.pt)
    metadata_path = Path(args.metadata)
    weights_path = Path(args.weights)
    crops_path = Path(args.crops)
    for path in (pt_path, metadata_path, weights_path, crops_path):
        if not path.is_file():
            raise VerificationError(f"missing verification input: {path}")
    eager, spec, _metadata = checkpoint.load_weights_from_checkpoint(metadata_path, weights_path)
    eager.eval()
    scripted = _torchscript_load(pt_path, "cpu")
    scripted.eval()
    parity = _parity_gate(scripted, eager, spec, crops_path)
    devices = _device_matrix(pt_path, spec)
    sizes = (
        {"skipped": True, "reason": "size matrix skipped by request"}
        if args.skip_size_matrix
        else _size_gate(pt_path, spec)
    )
    contract = _contract_gate(pt_path, spec)
    devices_ok = all(item.get("ok", True) for item in devices.values() if not item.get("skipped"))
    sizes_ok = sizes.get("skipped", False) or bool(sizes.get("ok"))
    overall = bool(parity.get("ok") and devices_ok and sizes_ok and contract.get("ok"))
    result = {
        "ok": overall,
        "torch": torch.__version__,
        "model": {
            "size": spec.size,
            "cin": spec.cin,
            "cout": spec.cout,
            "residual": spec.residual,
        },
        "parity": parity,
        "devices": devices,
        "sizes": sizes,
        "contract": contract,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


def _final_checkpoint_paths(output_dir: Path, model_path: Path) -> tuple[Path, Path]:
    match = MODEL_FILE_RE.match(model_path.name)
    if match is None:
        raise VerificationError(f"cannot parse epoch and suffix from {model_path.name}")
    epoch_text, suffix = match.group(1), match.group(2)
    metadata = output_dir / f"checkpoint_epoch_{epoch_text}_{suffix}.json"
    weights = output_dir / f"checkpoint_epoch_{epoch_text}_{suffix}.safetensors"
    if not metadata.is_file() or not weights.is_file():
        raise VerificationError(
            f"checkpoint files for {model_path.name} were not found in {output_dir}"
        )
    return metadata, weights


def _collect_verify_inputs(scan, loader, crop_size: int, seed: int, count: int):
    rng = np.random.default_rng(seed)
    num_pairs = len(scan.pairs)
    crops = []
    max_x = scan.width - crop_size
    max_y = scan.height - crop_size
    for index in range(count):
        pair_index = index % num_pairs
        x = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
        y = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
        input_crop, _gt_crop = loader.load_pair(pair_index, x, y, crop_size)
        crops.append(np.ascontiguousarray(input_crop.transpose(2, 0, 1), dtype=np.float32))
    crops_array = np.stack(crops)
    frame_path = scan.test_files[0] if scan.test_files else scan.pairs[0].input_path
    full_frame = loader.load_input_frame(frame_path)
    full_array = np.ascontiguousarray(full_frame.transpose(2, 0, 1), dtype=np.float32)
    return crops_array, full_array


def _emit_parity(parity: dict[str, Any], reporter) -> None:
    if parity.get("ok"):
        reporter(
            LogEvent(
                tag="verify",
                message=(
                    f"parity {parity['crops']} crops max delta {parity['max_delta_crops']:.2e}, "
                    f"full frame {parity['full_shape'][1]}x{parity['full_shape'][0]} "
                    f"max delta {parity['max_delta_full']:.2e} ok"
                ),
            )
        )
    else:
        reporter(
            ErrorEvent(dataset="", message=f"parity gate failed: {parity.get('error', parity)}")
        )


def _emit_devices(devices: dict[str, Any], reporter) -> None:
    for name, case in devices.items():
        if case.get("skipped"):
            reporter(LogEvent(tag="verify", message=f"{name} skipped: {case.get('reason', '')}"))
        elif case.get("ok"):
            extra = ""
            if "max_delta_vs_fp32" in case:
                extra = f" delta {case['max_delta_vs_fp32']:.2e}"
            reporter(LogEvent(tag="verify", message=f"{name} {case.get('device')} ok{extra}"))
        else:
            reporter(
                ErrorEvent(
                    dataset="",
                    message=f"{name} failed: {case.get('error', case.get('output_dtype'))}",
                )
            )


def _emit_sizes(sizes: dict[str, Any], reporter) -> None:
    if sizes.get("skipped"):
        reporter(LogEvent(tag="verify", message=f"size matrix skipped: {sizes.get('reason', '')}"))
        return
    for item in sizes.get("sizes", []):
        if item.get("ok"):
            memory = item.get("peak_memory_mb")
            memory_text = f"{memory:.1f} MB" if memory is not None else "n/a"
            reporter(
                LogEvent(
                    tag="verify",
                    message=(
                        f"size {item['width']}x{item['height']} "
                        f"{item['time_s']:.3f} s {memory_text} ok"
                    ),
                )
            )
        else:
            reporter(
                ErrorEvent(
                    dataset="",
                    message=(
                        f"size {item.get('width')}x{item.get('height')} failed: {item.get('error')}"
                    ),
                )
            )


def _emit_contract(contract: dict[str, Any], reporter) -> None:
    if contract.get("ok"):
        reporter(
            LogEvent(
                tag="verify",
                message=f"contract cin {contract['cin']} cout {contract['cout']} batch 1 ok",
            )
        )
    else:
        reporter(
            ErrorEvent(
                dataset="", message=f"contract gate failed: {contract.get('error', contract)}"
            )
        )


def _emit_verify_result(result: dict[str, Any], reporter) -> None:
    _emit_parity(result.get("parity", {}), reporter)
    _emit_devices(result.get("devices", {}), reporter)
    _emit_sizes(result.get("sizes", {}), reporter)
    _emit_contract(result.get("contract", {}), reporter)
    if result.get("ok"):
        reporter(LogEvent(tag="verify", message="all gates passed"))
    else:
        reporter(ErrorEvent(dataset="", message="verification failed"))


def verify_dataset(
    dataset: str,
    dataset_dir: Path,
    *,
    skip_size_matrix: bool = False,
) -> dict[str, Any]:
    from exocat.config import newest_run_record
    from exocat.data.dataset import CropLoader, DatasetScan
    from exocat.export.torchscript import run_in_export_env
    from exocat.training import checkpoint

    output_dir = dataset_dir / "output"
    found = newest_run_record(output_dir, dataset)
    if found is None:
        raise ConfigError(
            f"no run record found for {dataset}",
            hint="train the dataset before running verify",
        )
    record, _path = found
    final_model = checkpoint.final_model_path(output_dir, record.suffix)
    if final_model is None:
        raise ConfigError(
            f"no exported model found for {dataset} run {record.suffix}",
            hint="finish training or resume the run to produce a .pt file",
        )
    metadata, weights = _final_checkpoint_paths(output_dir, final_model)
    scan = DatasetScan.scan(dataset, dataset_dir, settings=record.settings, prepare=False)
    if scan.channels_in != record.channels_in or scan.channels_out != record.channels_out:
        raise ConfigError(
            f"dataset channels differ from the run record for {dataset}",
            hint="run verify on the dataset the model was trained on",
        )
    loader = CropLoader(scan)
    crops, full = _collect_verify_inputs(
        scan, loader, record.settings.crop_size, record.settings.seed, count=20
    )
    temp_root = Path.cwd() / "_temporary"
    temp_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=str(temp_root)) as temp_dir:
            crops_path = Path(temp_dir) / "verify_crops.npz"
            np.savez(crops_path, crops=crops, full=full)
            arguments = [
                "verify",
                "--pt",
                str(final_model),
                "--metadata",
                str(metadata),
                "--weights",
                str(weights),
                "--crops",
                str(crops_path),
            ]
            if skip_size_matrix:
                arguments.append("--skip-size-matrix")
            return run_in_export_env(arguments, timeout=3600)
    finally:
        with contextlib.suppress(OSError):
            temp_root.rmdir()


def run_verify_cli(dataset: str, *, reporter, work_dir: Path) -> int:
    from exocat.data import shots

    dataset_dir = work_dir / dataset
    if not shots.is_valid_dataset_name(dataset) or not dataset_dir.is_dir():
        reporter(ErrorEvent(dataset=dataset, message=f"dataset {dataset!r} not found in _work"))
        return 1
    try:
        result = verify_dataset(dataset, dataset_dir)
    except ExoCatError as exc:
        reporter(ErrorEvent(dataset=dataset, message=exc.message, hint=exc.hint))
        return 1
    _emit_verify_result(result, reporter)
    return 0 if result.get("ok") else 1
