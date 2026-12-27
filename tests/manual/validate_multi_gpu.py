"""Manual multi-GPU validation helper for CUDA hosts (Linux and Windows).

Run from the repository root:
    uv run python tests/manual/validate_multi_gpu.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _create_dataset(work_dir: Path, name: str) -> Path:
    import numpy as np

    from exocat.data import exr

    dataset = work_dir / name
    dataset.mkdir(parents=True)
    inp = np.zeros((16, 16, 3), dtype=np.float32)
    inp[..., 0] = 0.2
    inp[..., 1] = 0.3
    inp[..., 2] = 0.4
    gt = np.zeros((16, 16, 4), dtype=np.float32)
    gt[..., :3] = inp * 0.8
    gt[..., 3] = 0.5
    exr.write_exr(dataset / "a_in_1001.exr", inp, ["R", "G", "B"], dtype="float")
    exr.write_exr(dataset / "a_gt_1001.exr", gt, ["R", "G", "B", "A"], dtype="float")
    exr.write_exr(dataset / "a_test_1050.exr", inp, ["R", "G", "B"], dtype="float")
    return dataset


def _parse_events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(line)
            if isinstance(value, dict):
                events.append(value)
    return events


def _validate_records(work_dir: Path, names: list[str], available: set[int]) -> bool:
    ok = True
    for name in names:
        records = sorted((work_dir / name / "output").glob(f"{name}_*.json"))
        if not records:
            ok = False
            print(f"missing run record for {name}")
            continue
        record = json.loads(records[-1].read_text(encoding="utf-8"))
        if record.get("gpu") not in available:
            ok = False
            print(f"unexpected effective gpu in {name}: {record.get('gpu')!r}")
    return ok


def _run_validation(command: list[str], root: Path, env: dict[str, str]):
    return subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true", help="keep generated validation files")
    args = parser.parse_args(argv)

    from exocat import gpu

    infos = gpu.detect_cuda_gpus()
    if len(infos) < 2:
        print(f"need at least 2 CUDA GPUs, found {len(infos)}")
        return 1
    print("detected GPUs:", [(info.index, info.name) for info in infos])

    root = ROOT / "_temporary" / f"multi_gpu_validation_{os.getpid()}"
    work_dir = root / "_work"
    if root.exists():
        shutil.rmtree(root)
    work_dir.mkdir(parents=True)
    names = ["mgpu_a", "mgpu_b", "mgpu_c"]
    for name in names:
        _create_dataset(work_dir, name)

    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(ROOT / "src") if not existing else f"{ROOT / 'src'}{os.pathsep}{existing}"
    )
    command = [
        sys.executable,
        "-m",
        "exocat.cli",
        "--json",
        "train",
        "--device",
        "cuda",
        "--epochs",
        "1",
        "--checkpoint-interval",
        "1",
        "--metrics-interval",
        "1",
        "--model-size",
        "S",
        "--batch-size",
        "1",
        "--crop-size",
        "8",
        "--no-augmentations",
        "--no-resolution-stages",
    ]
    proc = _run_validation(command, root, env)
    events = _parse_events(proc.stdout)
    started = [event for event in events if event.get("type") == "job_started"]
    finished = [event for event in events if event.get("type") == "run_finished"]
    print("job_started:", [(event["dataset"], event["gpu"]) for event in started])
    print("run_finished:", [(event["dataset"], event["status"]) for event in finished])
    if proc.returncode != 0:
        print("stderr:\n" + proc.stderr)
        print("stdout tail:\n" + "\n".join(proc.stdout.splitlines()[-20:]))
    ok = proc.returncode == 0
    ok = ok and len(started) == len(names) and len(finished) == len(names)
    ok = ok and all(event.get("status") == "done" for event in finished)
    ok = ok and len({event.get("gpu") for event in started}) >= 2
    available = {info.index for info in infos}
    ok = _validate_records(work_dir, names, available) and ok
    if not args.keep:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
