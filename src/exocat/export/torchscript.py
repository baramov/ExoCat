"""TorchScript export and isolated-environment orchestration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from exocat.errors import ExportError, ExternalToolError

EXPORT_PROJECT_DIR = Path("envs") / "export-torch2.7.1"


def find_tool_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / EXPORT_PROJECT_DIR / "uv.lock").is_file():
        return cwd
    for parent in Path(__file__).resolve().parents:
        if (parent / EXPORT_PROJECT_DIR / "uv.lock").is_file():
            return parent
    return cwd


def find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    root = find_tool_root()
    for candidate in (
        root / "runtime" / "uv" / "uv",
        root / "runtime" / "uv" / "uv.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def export_env_vars() -> dict[str, str]:
    root = find_tool_root()
    env = os.environ.copy()
    src = str(root / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
    export_env = root / "runtime" / "export"
    if export_env.exists():
        env["UV_PROJECT_ENVIRONMENT"] = str(export_env)
    else:
        env.pop("UV_PROJECT_ENVIRONMENT", None)
    return env


def run_in_export_env(arguments: list[str], timeout: float | None = 900) -> dict[str, Any]:
    uv = find_uv()
    if uv is None:
        raise ExternalToolError(
            "uv executable not found",
            hint="run the launcher or install uv so the export environment can be reached",
        )
    root = find_tool_root()
    project = root / EXPORT_PROJECT_DIR
    if not (project / "uv.lock").is_file():
        raise ExternalToolError(
            f"export project not found at {project}",
            hint="unpack the full release or keep envs/export-torch2.7.1 next to src/",
        )
    command = [
        uv,
        "run",
        "--project",
        str(project),
        "--frozen",
        "python",
        "-m",
        "exocat.export.torchscript",
        *arguments,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(root),
            env=export_env_vars(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ExternalToolError(f"export environment timed out after {timeout}s") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip() or (completed.stdout or "").strip()
        raise ExternalToolError(
            f"export environment failed with exit code {completed.returncode}: {detail[-2000:]}"
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise ExportError("export environment returned no result")
    try:
        return json.loads(lines[-1])
    except ValueError as exc:
        raise ExportError(f"export environment returned invalid result: {lines[-1]}") from exc


def export_checkpoint(metadata_path: Path, weights_path: Path, out_path: Path) -> dict[str, Any]:
    result = run_in_export_env(
        [
            "export",
            "--metadata",
            str(metadata_path),
            "--weights",
            str(weights_path),
            "--out",
            str(out_path),
        ]
    )
    if not result.get("ok"):
        raise ExportError(f"export check failed: {result}")
    return result


def _export_command(args: argparse.Namespace) -> int:
    import torch
    from safetensors.torch import load_file

    from exocat.models.wrapper import ModelSpec

    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    spec = ModelSpec.from_dict(metadata["model"])
    prefix = str(metadata.get("export_prefix", "model."))
    crop_size = int(metadata.get("settings", {}).get("crop_size", 256))
    tensors = load_file(args.weights, device="cpu")
    state = {key[len(prefix) :]: value for key, value in tensors.items() if key.startswith(prefix)}
    if not state:
        raise RuntimeError(f"no weights with prefix {prefix!r} found in {args.weights}")
    model = spec.build()
    model.load_state_dict(state, strict=True)
    model.eval()
    scripted = torch.jit.script(model)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(f".{out_path.stem}.{uuid.uuid4().hex}.tmp.pt")
    try:
        torch.jit.save(scripted, str(temp_path))
        loaded = torch.jit.load(str(temp_path), map_location="cpu")
        generator = torch.Generator()
        generator.manual_seed(0)
        sample = torch.randn(1, spec.cin, crop_size, crop_size, generator=generator)
        with torch.no_grad():
            expected = model(sample)
            actual = loaded(sample)
        if tuple(actual.shape) != tuple(expected.shape):
            raise RuntimeError(
                f"scripted output shape {tuple(actual.shape)} != eager {tuple(expected.shape)}"
            )
        if actual.dtype != expected.dtype:
            raise RuntimeError(f"scripted output dtype {actual.dtype} != eager {expected.dtype}")
        delta = float((actual - expected).abs().max().item())
        if not torch.isfinite(actual).all():
            raise RuntimeError("scripted output contains non-finite values")
        if delta > 1e-4:
            raise RuntimeError(f"scripted output differs from eager by {delta}")
        os.replace(temp_path, out_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    payload = {
        "ok": True,
        "max_delta": delta,
        "torch": torch.__version__,
        "size": spec.size,
        "cin": spec.cin,
        "cout": spec.cout,
        "crop": crop_size,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "out": str(out_path),
    }
    print(json.dumps(payload))
    return 0


def _verify_command(args: argparse.Namespace) -> int:
    from exocat.export.verify import verify_command

    return verify_command(args)


def _pin_command(_args: argparse.Namespace) -> int:
    import torch

    payload = {
        "ok": True,
        "torch": torch.__version__,
        "pin_ok": torch.__version__.split("+")[0] == "2.7.1",
        "mps": bool(torch.backends.mps.is_available()),
        "cuda": bool(torch.cuda.is_available()),
    }
    print(json.dumps(payload))
    return 0


def probe_export_env(timeout: float = 120) -> dict[str, Any]:
    return run_in_export_env(["pin"], timeout=timeout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="exocat.export.torchscript")
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--metadata", required=True)
    export_parser.add_argument("--weights", required=True)
    export_parser.add_argument("--out", required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--pt", required=True)
    verify_parser.add_argument("--metadata", required=True)
    verify_parser.add_argument("--weights", required=True)
    verify_parser.add_argument("--crops", required=True)
    verify_parser.add_argument("--report", required=False)
    verify_parser.add_argument("--skip-size-matrix", action="store_true")
    subparsers.add_parser("pin")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            return _export_command(args)
        if args.command == "verify":
            return _verify_command(args)
        if args.command == "pin":
            return _pin_command(args)
    except Exception as exc:  # pragma: no cover - subprocess boundary
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
