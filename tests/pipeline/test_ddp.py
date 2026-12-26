import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import load_file

from exocat.config import Settings
from exocat.data import exr
from exocat.training import checkpoint, loop

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]

DRIVER = """
import json
import sys
from pathlib import Path
from exocat.config import Settings
from exocat.training import loop

dataset, dataset_dir, settings_json, out_path = sys.argv[1:5]
settings = Settings.from_dict(json.loads(settings_json))
result = loop.train_dataset(dataset, Path(dataset_dir), settings)
Path(out_path).write_text(json.dumps({
    "status": result.status,
    "error": result.error.message if result.error else None,
    "suffix": result.run_suffix,
    "final_model": str(result.final_model) if result.final_model else None,
    "metrics": result.metrics,
}))
"""


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def make_dataset(root: Path) -> Path:
    dataset = root / "_work" / "shot"
    dataset.mkdir(parents=True)
    x = np.linspace(0.0, 0.6, 16, dtype=np.float32)
    for index in range(2):
        inp = np.empty((16, 16, 3), dtype=np.float32)
        for c in range(3):
            inp[:, :, c] = 0.2 * (1 + x[None, :] * (1 + 0.1 * c)) + 0.02 * index
        gt = np.empty((16, 16, 4), dtype=np.float32)
        for c in range(4):
            gt[:, :, c] = 0.4 * (1 + x[None, :] * (1 + 0.1 * c)) + 0.02 * index
        exr.write_exr(dataset / f"a_in_{1001 + index}.exr", inp, ["R", "G", "B"], dtype="float")
        exr.write_exr(dataset / f"a_gt_{1001 + index}.exr", gt, ["R", "G", "B", "A"], dtype="float")
    return dataset


def settings(batch_size: int) -> Settings:
    return Settings(
        epochs=1,
        checkpoint_interval=1,
        model_size="S",
        batch_size=batch_size,
        crop_size=8,
        device="cpu",
        augmentations=False,
        resolution_stages=False,
        loss_domain="linear",
    )


def test_ddp_two_cpu_ranks_matches_single_process(tmp_path):
    ddp_root = tmp_path / "ddp"
    single_root = tmp_path / "single"
    ddp_dataset = make_dataset(ddp_root)
    single_dataset = make_dataset(single_root)
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER)
    port = free_port()
    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env_base.get("PYTHONPATH", "")

    processes = []
    outputs = [tmp_path / "rank0.json", tmp_path / "rank1.json"]
    for rank in range(2):
        env = env_base.copy()
        env.update(
            {
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
                "RANK": str(rank),
                "LOCAL_RANK": str(rank),
                "WORLD_SIZE": "2",
            }
        )
        process = subprocess.Popen(
            [
                sys.executable,
                str(driver),
                "shot",
                str(ddp_dataset),
                json.dumps(settings(1).to_dict()),
                str(outputs[rank]),
            ],
            env=env,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processes.append(process)
    for process in processes:
        stdout, stderr = process.communicate(timeout=180)
        assert process.returncode == 0, stdout[-3000:] + stderr[-3000:]
    rank_results = [json.loads(path.read_text()) for path in outputs]
    assert all(result["status"] == "done" for result in rank_results), rank_results

    single = loop.train_dataset("shot", single_dataset, settings(2))
    assert single.status == "done", single.message

    ddp_raw = load_file(
        str(checkpoint.latest_checkpoint(ddp_dataset / "output", rank_results[0]["suffix"])[1])
    )
    single_raw = load_file(
        str(checkpoint.latest_checkpoint(single_dataset / "output", single.run_suffix)[1])
    )
    max_diff = 0.0
    for key, value in single_raw.items():
        if key.startswith("model."):
            diff = float((value.float() - ddp_raw[key].float()).abs().max().item())
            max_diff = max(max_diff, diff)
    assert max_diff <= 5e-3, max_diff
    ddp_psnr = rank_results[0]["metrics"]["psnr"]
    single_psnr = single.metrics["psnr"]
    assert ddp_psnr == pytest.approx(single_psnr, abs=5e-2)
