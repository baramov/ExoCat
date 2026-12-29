import numpy as np
import pytest
import torch

from exocat.data import exr
from exocat.data.dataset import DatasetScan
from exocat.models.wrapper import ModelSpec
from exocat.training import metrics

pytestmark = pytest.mark.unit


def test_choose_metric_crops_is_seeded_distinct_and_in_bounds():
    a = metrics.choose_metric_crops(20, 1024, 512, 256, seed=1337, count=8)
    b = metrics.choose_metric_crops(20, 1024, 512, 256, seed=1337, count=8)
    c = metrics.choose_metric_crops(20, 1024, 512, 256, seed=2, count=8)
    assert a == b
    assert a != c
    assert len(a) == 8
    assert len({crop.frame for crop in a}) == 8
    for crop in a:
        assert 0 <= crop.x <= 1024 - 256
        assert 0 <= crop.y <= 512 - 256


def test_choose_metric_crops_uses_all_frames_when_fewer_than_eight():
    crops = metrics.choose_metric_crops(3, 64, 64, 16, seed=1, count=8)
    assert len(crops) == 3
    assert {c.frame for c in crops} == {0, 1, 2}


def test_psnr_perfect_and_known_error():
    target = np.ones((4, 4, 2), dtype=np.float32)
    perfect = metrics.psnr_db(target, target)
    assert perfect >= 100.0
    pred = target * 0.5
    mse = 0.25
    expected = -10.0 * np.log10(mse)
    assert metrics.psnr_db(pred, target) == pytest.approx(expected, rel=1e-6)


def test_baseline_output_copies_matching_channels_and_zeros_missing():
    inp = np.stack(
        [
            np.full((2, 2), 2.0, np.float32),
            np.full((2, 2), 3.0, np.float32),
            np.full((2, 2), 7.0, np.float32),
        ],
        axis=-1,
    )
    baseline = metrics.baseline_output(
        inp,
        channels_in=["R", "G", "B"],
        channels_out=["B", "G", "A"],
        norm_out={"B": 0.5, "G": 2.0, "A": 0.1},
    )
    assert baseline.shape == (2, 2, 3)
    assert np.allclose(baseline[..., 0], 7.0 * 0.5)
    assert np.allclose(baseline[..., 1], 3.0 * 2.0)
    assert np.allclose(baseline[..., 2], 0.0)


def test_quality_warning_only_warns_when_below_threshold():
    assert metrics.quality_warning(30.0, None) is None
    assert metrics.quality_warning(30.0, 25.0) is None
    warning = metrics.quality_warning(20.0, 25.0)
    assert warning is not None
    assert "20.0" in warning and "25.0" in warning


def test_metrics_csv_row_has_expected_columns(tmp_path):
    path = tmp_path / "metrics_20261226_183520.csv"
    metrics.append_metrics_row(
        path,
        {
            "epoch": 1,
            "step": 10,
            "loss": 0.5,
            "psnr": 30.0,
            "baseline_psnr": 20.0,
            "delta": 10.0,
            "l1": 0.4,
            "l2": 0.0,
            "dice": 0.1,
            "perceptual": 0.0,
            "lr": 1e-3,
            "elapsed_s": 1.2,
        },
    )
    metrics.append_metrics_row(path, {"epoch": 2, "step": 20, "psnr": 31.0})
    lines = path.read_text().strip().splitlines()
    assert lines[0].startswith("epoch,step,loss,psnr")
    assert len(lines) == 3
    assert lines[1].startswith("1,10,0.5,30.0")


def write_dataset(tmp_path):
    root = tmp_path / "_work" / "shot"
    root.mkdir(parents=True)
    for i in range(2):
        inp = np.full((16, 16, 3), 0.5 + i, dtype=np.float32)
        gt = np.full((16, 16, 3), 1.0 + i, dtype=np.float32)
        exr.write_exr(root / f"a_in_{1001 + i}.exr", inp, ["R", "G", "B"], dtype="float")
        exr.write_exr(root / f"a_gt_{1001 + i}.exr", gt, ["R", "G", "B"], dtype="float")
    return root


def test_evaluate_metrics_identity_residual_matches_baseline(tmp_path):
    from exocat.config import Settings
    from exocat.data.dataset import CropLoader
    from exocat.training.losses import LossComputer

    root = write_dataset(tmp_path)
    scan = DatasetScan.scan("shot", root, settings=Settings(crop_size=8))
    loader = CropLoader(scan)
    spec = ModelSpec(
        size="S",
        cin=3,
        cout=3,
        norm_in=[1.0, 1.0, 1.0],
        norm_out=[1.0, 1.0, 1.0],
        residual=True,
        residual_map=[0, 1, 2],
    )
    model = spec.build().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    crops = metrics.choose_metric_crops(len(scan.pairs), scan.width, scan.height, scan.crop_size, 7)
    criterion = LossComputer(domain="linear", symlog_b=0.18, matte_mask_out=[False, False, False])
    result = metrics.evaluate_metrics(
        model=model,
        dataset=scan,
        loader=loader,
        crops=crops,
        criterion=criterion,
        device=torch.device("cpu"),
    )
    assert result["psnr"] == pytest.approx(result["baseline_psnr"], abs=1e-3)
    assert result["delta"] == pytest.approx(0.0, abs=1e-3)
    assert result["loss"] > 0


def test_choose_metric_crops_empty_and_zero_size_edge():
    assert metrics.choose_metric_crops(0, 64, 64, 16, seed=1) == []
    crops = metrics.choose_metric_crops(2, 4, 4, 16, seed=1, count=2)
    assert all(crop.x == 0 and crop.y == 0 for crop in crops)


def test_metric_evaluator_empty_crops_returns_zero_metrics():
    dataset = type("Dataset", (), {"channels_out": ["R"], "norm_out": {"R": 1.0}})()
    evaluator = metrics.MetricEvaluator(
        dataset=dataset, loader=None, crops=[], device=torch.device("cpu")
    )
    assert evaluator.count == 0
    assert evaluator.x is None
    values = evaluator.evaluate(model=torch.nn.Identity(), criterion=None)
    assert values == {
        "loss": 0.0,
        "psnr": 0.0,
        "baseline_psnr": 0.0,
        "delta": 0.0,
        "l1": 0.0,
        "l2": 0.0,
        "dice": 0.0,
        "perceptual": 0.0,
    }


def test_metric_evaluator_evaluate_restores_training_mode():
    class Model:
        training = True

        def eval(self):
            self.training = False
            return self

        def train(self):
            self.training = True
            return self

        def forward_norm(self, x):
            return x

    class Criterion:
        def compute(self, pred, target):
            return torch.tensor(0.5), {
                "l1": 0.2,
                "l2": 0.0,
                "dice": 0.1,
                "perceptual": 0.0,
            }

    evaluator = metrics.MetricEvaluator.__new__(metrics.MetricEvaluator)
    evaluator.count = 1
    evaluator.x = torch.zeros(1, 1, 2, 2)
    evaluator.target_norm = torch.zeros(1, 1, 2, 2)
    evaluator.baseline_psnr = 10.0
    model = Model()
    values = evaluator.evaluate(model=model, criterion=Criterion())
    assert model.training is True
    assert values["loss"] == pytest.approx(0.5)
    assert values["baseline_psnr"] == 10.0
    assert values["delta"] == pytest.approx(values["psnr"] - 10.0)
