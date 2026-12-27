"""Local-only Nuke 17 parity test: .pt -> .cat -> Inference vs predict."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from exocat.config import Settings
from exocat.data import exr
from exocat.predict import predict_dataset
from exocat.training import loop

pytestmark = pytest.mark.nuke

NUKE_CANDIDATES = [
    "/Applications/Nuke17.0v4/Nuke17.0v4.app/Contents/MacOS/Nuke17.0",
    "/Applications/Nuke17.0v4/Nuke17.0v4 Non-Commercial.app/Contents/MacOS/Nuke17.0",
]
SCRIPT = Path(__file__).parent / "run_inference_parity.py"
CHANNEL_MAP = {
    "R": "rgba.red",
    "G": "rgba.green",
    "B": "rgba.blue",
    "A": "rgba.alpha",
}


def find_nuke():
    env_bin = os.environ.get("EXOCAT_NUKE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for candidate in NUKE_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def make_fixture(work_dir):
    dataset = work_dir / "_work" / "shot01"
    dataset.mkdir(parents=True)
    for index in range(2):
        height, width = 16, 16
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        inp = np.zeros((height, width, 3), dtype=np.float32)
        inp[..., 0] = (x / width) * 1.5 - 0.25 + 0.05 * index
        inp[..., 1] = (y / height) * 1.2 - 0.1
        inp[..., 2] = 0.3 + 0.4 * np.sin(x * 0.3 + y * 0.2)
        gt = np.zeros((height, width, 4), dtype=np.float32)
        gt[..., :3] = inp * 0.8 + 0.05
        gt[..., 3] = np.clip(x / width, 0.0, 1.0)
        exr.write_exr(dataset / f"plate_in_{1001 + index}.exr", inp, ["R", "G", "B"], dtype="float")
        exr.write_exr(
            dataset / f"plate_gt_{1001 + index}.exr",
            gt,
            ["R", "G", "B", "A"],
            dtype="float",
        )
    # one regular test frame and one odd-sized test frame
    for frame, height, width in ((1050, 16, 16), (1060, 13, 19)):
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        test = np.zeros((height, width, 3), dtype=np.float32)
        test[..., 0] = (x / max(width - 1, 1)) * 2.0 - 0.5
        test[..., 1] = (y / max(height - 1, 1)) * 1.5 - 0.25
        test[..., 2] = 0.2 + 0.1 * np.cos(x + y)
        exr.write_exr(dataset / f"plate_test_{frame}.exr", test, ["R", "G", "B"], dtype="float")
    settings = Settings(
        epochs=1,
        checkpoint_interval=1,
        model_size="S",
        batch_size=1,
        crop_size=8,
        device="cpu",
        augmentations=False,
        resolution_stages=False,
        loss_domain="linear",
    )
    result = loop.train_dataset("shot01", dataset, settings)
    assert result.status == "done", result.message
    return dataset


def nuke_channels(names):
    return ", ".join(CHANNEL_MAP.get(name, name) for name in names)


def run_nuke_case(nuke_bin, tmp_dir, dataset, predict_path, frame, *, gpu=False, half=False):
    input_path = dataset / "input" / f"plate_test_{frame}.exr"
    cat_path = tmp_dir / f"model_{frame}_{int(gpu)}_{int(half)}.cat"
    out_path = tmp_dir / f"nuke_{frame}_{int(gpu)}_{int(half)}.exr"
    env = os.environ.copy()
    env.update(
        {
            "EXOCAT_NUKE_PT": str(predict_path["model"]),
            "EXOCAT_NUKE_INPUT": str(input_path),
            "EXOCAT_NUKE_CAT": str(cat_path),
            "EXOCAT_NUKE_OUTPUT": str(out_path),
            "EXOCAT_NUKE_CHANNELS_IN": nuke_channels(["R", "G", "B"]),
            "EXOCAT_NUKE_CHANNELS_OUT": nuke_channels(["R", "G", "B", "A"]),
            "EXOCAT_NUKE_GPU": "1" if gpu else "0",
            "EXOCAT_NUKE_HALF": "1" if half else "0",
        }
    )
    completed = subprocess.run(
        [nuke_bin, "-t", str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-2000:]
    assert "EXOCAT_NUKE_RESULT" in completed.stdout
    assert out_path.is_file()
    return out_path, completed.stdout


def assert_parity(nuke_path, predict_path, tolerance):
    nuke_info = exr.read_info(nuke_path)
    predict_info = exr.read_info(predict_path)
    assert nuke_info.channels == predict_info.channels == ["R", "G", "B", "A"]
    assert (nuke_info.width, nuke_info.height) == (predict_info.width, predict_info.height)
    nuke_pixels = exr.read_frame(nuke_path)
    predict_pixels = exr.read_frame(predict_path)
    assert np.isfinite(nuke_pixels).all()
    delta = float(np.abs(nuke_pixels - predict_pixels).max())
    assert delta <= tolerance, f"max delta {delta}"
    return delta


def test_nuke17_inference_matches_predict(tmp_path):
    nuke_bin = find_nuke()
    if nuke_bin is None:
        pytest.skip("Nuke 17 is not installed")
    tool_root = Path(__file__).resolve().parents[1]
    temp_root = tool_root / "_temporary"
    temp_root.mkdir(exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="nuke_parity_", dir=str(temp_root)))
    try:
        dataset = make_fixture(work_dir)
        prediction = predict_dataset("shot01", dataset)
        output_dir = prediction.folder.parent
        model_files = sorted(output_dir.glob("model_epoch_*.pt"))
        assert model_files
        model_path = {"model": model_files[-1]}
        predict_by_frame = {path.name: path for path in prediction.files}
        results = {}
        for frame, tolerance in ((1050, 1e-4), (1060, 1e-4)):
            predict_path = predict_by_frame[f"plate_out_{frame}.exr"]
            nuke_path, stdout = run_nuke_case(
                nuke_bin, work_dir, dataset, model_path, frame, gpu=False, half=False
            )
            results[f"cpu_fp32_{frame}"] = assert_parity(nuke_path, predict_path, tolerance)
            assert "EXOCAT_NUKE_RESULT" in stdout
        gpu_path, gpu_stdout = run_nuke_case(
            nuke_bin, work_dir, dataset, model_path, 1050, gpu=True, half=False
        )
        results["gpu_fp32_1050"] = assert_parity(
            gpu_path, predict_by_frame["plate_out_1050.exr"], 1e-4
        )
        half_path, _half_stdout = run_nuke_case(
            nuke_bin, work_dir, dataset, model_path, 1050, gpu=True, half=True
        )
        results["gpu_fp16_1050"] = assert_parity(
            half_path, predict_by_frame["plate_out_1050.exr"], 5e-3
        )
        print("NUKE_PARITY", results)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_nuke17_residual_model_runs_and_matches_predict(tmp_path):
    nuke_bin = find_nuke()
    if nuke_bin is None:
        pytest.skip("Nuke 17 is not installed")
    tool_root = Path(__file__).resolve().parents[1]
    temp_root = tool_root / "_temporary"
    temp_root.mkdir(exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="nuke_residual_", dir=str(temp_root)))
    try:
        dataset = work_dir / "_work" / "shot01"
        dataset.mkdir(parents=True)
        for index in range(2):
            y, x = np.mgrid[0:16, 0:16].astype(np.float32)
            inp = np.zeros((16, 16, 3), dtype=np.float32)
            inp[..., 0] = (x / 16) * 1.5 - 0.25 + 0.05 * index
            inp[..., 1] = (y / 16) * 1.2 - 0.1
            inp[..., 2] = 0.3 + 0.4 * np.sin(x * 0.3 + y * 0.2)
            gt = np.clip(inp * 0.8 + 0.05, 0.0, None)
            exr.write_exr(
                dataset / f"plate_in_{1001 + index}.exr", inp, ["R", "G", "B"], dtype="float"
            )
            exr.write_exr(
                dataset / f"plate_gt_{1001 + index}.exr", gt, ["R", "G", "B"], dtype="float"
            )
        test = np.full((16, 16, 3), 0.3, dtype=np.float32)
        exr.write_exr(dataset / "plate_test_1050.exr", test, ["R", "G", "B"], dtype="float")
        settings = Settings(
            epochs=1,
            checkpoint_interval=1,
            model_size="S",
            batch_size=1,
            crop_size=8,
            device="cpu",
            augmentations=False,
            resolution_stages=False,
            loss_domain="linear",
        )
        result = loop.train_dataset("shot01", dataset, settings)
        assert result.status == "done", result.message
        prediction = predict_dataset("shot01", dataset)
        model_files = sorted(prediction.folder.parent.glob("model_epoch_*.pt"))
        assert model_files
        predict_path = prediction.files[0]
        out_path = work_dir / "nuke_residual.exr"
        cat_path = work_dir / "nuke_residual.cat"
        env = os.environ.copy()
        env.update(
            {
                "EXOCAT_NUKE_PT": str(model_files[-1]),
                "EXOCAT_NUKE_INPUT": str(dataset / "input" / "plate_test_1050.exr"),
                "EXOCAT_NUKE_CAT": str(cat_path),
                "EXOCAT_NUKE_OUTPUT": str(out_path),
                "EXOCAT_NUKE_CHANNELS_IN": nuke_channels(["R", "G", "B"]),
                "EXOCAT_NUKE_CHANNELS_OUT": nuke_channels(["R", "G", "B"]),
                "EXOCAT_NUKE_GPU": "0",
                "EXOCAT_NUKE_HALF": "0",
            }
        )
        completed = subprocess.run(
            [nuke_bin, "-t", str(SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-2000:]
        nuke_pixels = exr.read_frame(out_path)
        predict_pixels = exr.read_frame(predict_path)
        assert np.isfinite(nuke_pixels).all()
        assert float(np.abs(nuke_pixels - predict_pixels).max()) <= 1e-4
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
