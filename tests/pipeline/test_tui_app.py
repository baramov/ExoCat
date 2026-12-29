import asyncio
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from exocat import gpu
from exocat.config import RunRecord, Settings, load_dataset_settings, save_dataset_settings
from exocat.data import exr
from exocat.errors import ConfigError
from exocat.events import JobStarted, ProgressEvent, RunFinished, WarningEvent
from exocat.training import loop
from exocat.ui.tui.app import Canvas, ExoCatApp

pytestmark = pytest.mark.pipeline


def make_workdir():
    Path("_temporary").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="exocat_tui_", dir="_temporary"))
    (root / "_work").mkdir(parents=True)
    return root


def create_dataset(root, name="shot01"):
    dataset = root / "_work" / name
    dataset.mkdir(parents=True)
    x = np.linspace(0.0, 0.5, 16, dtype=np.float32)
    inp = np.empty((16, 16, 3), dtype=np.float32)
    for c in range(3):
        inp[:, :, c] = 0.2 * (1 + x[None, :] * (1 + 0.1 * c))
    gt = np.empty((16, 16, 4), dtype=np.float32)
    for c in range(4):
        gt[:, :, c] = 0.4 * (1 + x[None, :] * (1 + 0.1 * c))
    exr.write_exr(dataset / "shot_in_1001.exr", inp, ["R", "G", "B"], dtype="float")
    exr.write_exr(dataset / "shot_gt_1001.exr", gt, ["R", "G", "B", "A"], dtype="float")
    exr.write_exr(
        dataset / "shot_test_1050.exr",
        np.full((16, 16, 3), 0.3, dtype=np.float32),
        ["R", "G", "B"],
        dtype="float",
    )
    return dataset


def fast_settings(epochs=1):
    return Settings(
        epochs=epochs,
        checkpoint_interval=1,
        model_size="S",
        batch_size=1,
        crop_size=8,
        device="cpu",
        augmentations=False,
        resolution_stages=False,
        loss_domain="linear",
    )


def write_prefill_record(dataset, settings):
    output = dataset / "output"
    output.mkdir(parents=True, exist_ok=True)
    record = RunRecord.create(
        dataset=dataset.name,
        suffix="20260101_000000",
        settings=settings,
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B", "A"],
        norm_in={"R": 1.0, "G": 1.0, "B": 1.0},
        norm_out={"R": 1.0, "G": 1.0, "B": 1.0, "A": 1.0},
        versions={"exocat": "1.0.0"},
        device="cpu",
        view_transform="symlog_srgb",
    )
    record.status = "stopped"
    record.save(output / f"{dataset.name}_20260101_000000.json")


def write_prefill_checkpoint(dataset, epoch=1, suffix="20260101_000000"):
    output = dataset / "output"
    output.mkdir(parents=True, exist_ok=True)
    stem = f"checkpoint_epoch_{epoch:05d}_{suffix}"
    (output / f"{stem}.json").write_text(json.dumps({"epoch": epoch}), encoding="utf-8")
    (output / f"{stem}.safetensors").write_bytes(b"")


def write_final_model(dataset, epoch=1, suffix="20260101_000000"):
    output = dataset / "output"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"model_epoch_{epoch:05d}_{suffix}.pt").write_bytes(b"")


async def wait_for_screen(app, pilot, name, timeout=20.0):
    loops = int(timeout / 0.1)
    for _ in range(loops):
        if type(app.screen).__name__ == name:
            return
        await pilot.pause(0.1)
    raise AssertionError(f"screen never became {name}, current {type(app.screen).__name__}")


async def wait_for_text(app, pilot, needle, timeout=10.0):
    loops = int(timeout / 0.1)
    for _ in range(loops):
        lines = app.screen.query_one(Canvas).plain_lines
        if any(needle in line for line in lines):
            return
        await pilot.pause(0.1)
    raise AssertionError(f"screen never showed {needle!r}")


async def open_menu(app, pilot, index):
    await pilot.pause(0.05)
    app.state.start_selected = index
    await pilot.pause(0.05)
    await pilot.press("enter")
    await pilot.pause(0.2)


def test_tui_main_menu_navigation_and_inert_keys():
    async def scenario():
        root = make_workdir()
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "StartScreen"
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("▸ Inspect" in line for line in lines)
            assert any("Train" in line for line in lines)
            assert any("Resume" in line for line in lines)
            assert not any("Help" in line for line in lines)
            assert not any(line.strip().startswith("/") for line in lines)
            assert "q quit" in lines[-3]
            await pilot.press("slash", "question_mark", "ctrl+p")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "StartScreen"
            assert not any(">" in line and "command" in line for line in lines)
            await pilot.press("down")
            await pilot.pause(0.1)
            assert app.state.start_selected == 1
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "SetupScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("up")
            await pilot.pause(0.1)
            assert app.state.start_selected == 0
            await pilot.press("enter")
            await wait_for_screen(app, pilot, "InspectScreen", timeout=3.0)
            assert app.state.inspect is not None
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_error_screen_shows_exit_hints():
    async def scenario():
        root = make_workdir()
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            app.command_predict("missing")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "ErrorScreen"
            lines = app.screen.query_one(Canvas).plain_lines
            assert "exocat ─ ✗ missing" in lines[0]
            assert any("not found" in line for line in lines)
            assert "esc back" in lines[-1] and "q quit" in lines[-1]
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_start_menu_and_dataset_picker_validation():
    async def scenario():
        root = make_workdir()
        shot01 = create_dataset(root, "shot01")
        write_prefill_record(shot01, fast_settings(epochs=1))
        write_prefill_checkpoint(shot01, 1)
        shot02 = create_dataset(root, "shot02")
        write_prefill_record(shot02, fast_settings(epochs=1))
        create_dataset(root, "shot03")
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("▸ Inspect" in line for line in lines)
            assert any("Train" in line and "set up and start training" in line for line in lines)
            await pilot.press("down", "down")
            await pilot.pause(0.1)
            assert app.state.start_selected == 2
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            picker = app.state.dataset_picker
            assert picker is not None and picker.mode == "resume"
            assert [entry.name for entry in picker.entries] == ["shot01", "shot02", "shot03"]
            assert [entry.available for entry in picker.entries] == [True, False, False]
            assert picker.entries[1].reason == "no checkpoint"
            assert picker.entries[2].reason == "no run record"
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("no checkpoint" in line for line in lines)
            assert any("no run record" in line for line in lines)
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            assert [entry.selected for entry in picker.entries] == [True, False, False]
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            assert [entry.selected for entry in picker.entries] == [False, False, False]
            await pilot.press("space")
            await pilot.pause(0.1)
            assert [entry.selected for entry in picker.entries] == [True, False, False]
            await pilot.press("down", "space")
            await pilot.pause(0.1)
            assert [entry.selected for entry in picker.entries] == [True, False, False]
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "ResumeScreen"
            assert app.state.resume is not None
            assert app.state.resume.new_epochs == 2
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_previews_menu_picker_lists_reasons_and_opens_selected():
    async def scenario():
        root = make_workdir()
        shot01 = create_dataset(root, "shot01")
        write_prefill_record(shot01, fast_settings(epochs=1))
        preview_dir = shot01 / "output" / "previews_20260101_000000"
        preview_dir.mkdir(parents=True)
        (preview_dir / "shot01_test_1050.png").write_bytes(b"png")
        shot02 = create_dataset(root, "shot02")
        write_prefill_record(shot02, fast_settings(epochs=1))
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 6)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            picker = app.state.dataset_picker
            assert picker is not None and picker.mode == "previews"
            assert picker.multi is False
            assert [entry.available for entry in picker.entries] == [True, False]
            assert picker.entries[1].reason == "no previews"
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "PREVIEWS" in lines and "no previews" in lines
            assert "space toggle" not in lines and "q quit" in lines
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "PreviewsScreen"
            assert app.state.previews is not None
            assert app.state.previews.dataset == "shot01"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            await pilot.press("down")
            await pilot.pause(0.1)
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_previews_scrolls_to_keep_selection_visible():
    async def scenario():
        root = make_workdir()
        shot01 = create_dataset(root, "shot01")
        write_prefill_record(shot01, fast_settings(epochs=1))
        suffix = "20260101_000000"
        preview_dir = shot01 / "output" / f"previews_{suffix}"
        sheets_dir = shot01 / "output" / f"contact_sheets_{suffix}"
        preview_dir.mkdir(parents=True)
        sheets_dir.mkdir(parents=True)
        (preview_dir / "shot01_test_1050.png").write_bytes(b"png")
        for index in range(40):
            (sheets_dir / f"epoch_{index + 1:05d}.png").write_bytes(b"png")
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 6)
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "PreviewsScreen"
            lines = app.screen.query_one(Canvas).plain_lines
            assert len(lines) <= 24
            assert any("▸ shot01_test_1050.png" in line for line in lines)
            for _ in range(30):
                await pilot.press("down")
            await pilot.pause(0.1)
            lines = app.screen.query_one(Canvas).plain_lines
            assert len(lines) <= 24
            assert any("▸" in line and "epoch_" in line for line in lines)
            assert "of 43" in lines[0]
            for _ in range(30):
                await pilot.press("up")
            await pilot.pause(0.1)
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("▸ shot01_test_1050.png" in line for line in lines)
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_log_screen_scrolls_long_output():
    async def scenario():
        from exocat.events import WarningEvent
        from exocat.ui.tui.screens import LogScreen

        root = make_workdir()
        create_dataset(root, "shot01")
        app = ExoCatApp(work_dir=root / "_work")
        events = [
            WarningEvent(dataset="shot01", message=f"message {index:02d}") for index in range(40)
        ]
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            app.state.log_screen_state = ("PREDICT", "shot01", events)
            app.push_canvas(LogScreen())
            await pilot.pause(0.1)
            lines = app.screen.query_one(Canvas).plain_lines
            assert len(lines) <= 24
            assert "message 39" in "\n".join(lines)
            assert "↑↓ scroll" in lines[-1]
            await pilot.press("up")
            await pilot.pause(0.1)
            lines = app.screen.query_one(Canvas).plain_lines
            assert "message 39" not in "\n".join(lines)
            assert "message 38" in "\n".join(lines)
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_multi_resume_picker_params_and_local_worker(monkeypatch):
    async def scenario():
        root = make_workdir()
        for name in ("shot01", "shot02"):
            dataset = create_dataset(root, name)
            write_prefill_record(dataset, fast_settings(epochs=1))
            write_prefill_checkpoint(dataset, 1)
        captured = {}

        def fake_resume(dataset, dataset_dir, **kwargs):
            captured[dataset] = kwargs
            return loop.TrainResult(
                dataset=dataset,
                status="done",
                epochs_completed=kwargs.get("epochs") or 2,
            )

        monkeypatch.setattr("exocat.ui.tui.workers.loop.resume_dataset", fake_resume)
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await pilot.press("down", "down", "enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "ResumeScreen"
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "RESUME · 2 datasets" in lines
            assert "from run record" in lines
            assert "shot01, shot02" in lines
            await pilot.press("9")
            await pilot.pause(0.1)
            assert app.state.resume is not None
            assert app.state.resume.epochs_override == 9
            await pilot.press("enter")
            await wait_for_screen(app, pilot, "DoneScreen", timeout=10.0)
            await pilot.pause(0.1)
            assert set(captured) == {"shot01", "shot02"}
            assert captured["shot01"]["epochs"] == 9
            assert captured["shot02"]["epochs"] == 9
            assert captured["shot01"]["checkpoint_interval"] == 1
            assert app.state.done is not None
            assert [row.dataset for row in app.state.done.rows] == ["shot01", "shot02"]
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_resume_picker_uses_scheduler_on_multi_gpu(monkeypatch):
    async def scenario():
        root = make_workdir()
        for name in ("shot01", "shot02"):
            dataset = create_dataset(root, name)
            write_prefill_record(dataset, fast_settings(epochs=1))
            write_prefill_checkpoint(dataset, 1)
        captured = {}

        def fake_scheduled(jobs, enabled_gpus, *, emit, stop_event, process_registry=None):
            captured["jobs"] = list(jobs)
            captured["enabled"] = enabled_gpus
            return [loop.TrainResult(dataset=job.dataset, status="done") for job in jobs]

        monkeypatch.setattr("exocat.ui.tui.workers.run_scheduled_jobs", fake_scheduled)
        app = ExoCatApp(work_dir=root / "_work")
        app.state.gpu_infos = [
            gpu.GpuInfo(0, "GPU A", 24.0),
            gpu.GpuInfo(1, "GPU B", 24.0),
        ]
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 2)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            picker = app.state.dataset_picker
            assert picker is not None
            assert not any(entry.selected for entry in picker.entries if entry.available)
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            assert all(entry.selected for entry in picker.entries if entry.available)
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "ResumeScreen"
            await pilot.press("enter")
            await wait_for_screen(app, pilot, "DoneScreen", timeout=10.0)
            await pilot.pause(0.1)
            jobs = captured["jobs"]
            assert [job.dataset for job in jobs] == ["shot01", "shot02"]
            assert all(job.mode == "resume" for job in jobs)
            assert [job.resume_epochs for job in jobs] == [2, 2]
            assert [job.resume_interval for job in jobs] == [1, 1]
            assert captured["enabled"] == [0, 1]
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_predict_and_verify_pickers_share_operation_log(monkeypatch):
    async def scenario():
        root = make_workdir()
        for name in ("shot01", "shot02"):
            dataset = create_dataset(root, name)
            write_prefill_record(dataset, fast_settings(epochs=1))
            write_final_model(dataset, 1)
        shot03 = create_dataset(root, "shot03")
        write_prefill_record(shot03, fast_settings(epochs=1))

        def fake_predict(dataset, dataset_dir, **kwargs):
            folder = dataset_dir / "output" / "predict_test"
            return SimpleNamespace(
                folder=folder,
                files=[folder / f"{dataset}_out_1050.exr"],
            )

        def fake_verify(dataset, dataset_dir, **kwargs):
            return {}

        def fake_emit(result, callback):
            callback(WarningEvent(dataset="", message="all gates passed"))

        monkeypatch.setattr("exocat.ui.tui.workers.predict_dataset", fake_predict)
        monkeypatch.setattr("exocat.ui.tui.workers.verify_dataset", fake_verify)
        monkeypatch.setattr("exocat.ui.tui.workers._emit_verify_result", fake_emit)
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await pilot.press("down", "down", "down", "enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            picker = app.state.dataset_picker
            assert picker is not None and picker.mode == "predict"
            assert picker.entries[2].available is False
            assert picker.entries[2].reason == "no final model"
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "LogScreen"
            await wait_for_text(app, pilot, "shot02: start")
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "PREDICT" in lines and "2 datasets" in lines
            assert "shot01: start" in lines and "shot02: start" in lines
            assert "predict_test/shot01_out_1050.exr" in lines
            assert "predict_test/shot02_out_1050.exr" in lines
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("down", "enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            picker = app.state.dataset_picker
            assert picker is not None and picker.mode == "verify"
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "LogScreen"
            await wait_for_text(app, pilot, "shot02: all gates passed")
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "VERIFY" in lines and "2 datasets" in lines
            assert "shot01: all gates passed" in lines
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_perceptual_toggle_requires_vgg_weights():
    async def scenario():
        root = make_workdir()
        create_dataset(root, "shot01")
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            rows = app.state.setup_rows
            assert rows[0].perceptual_available is False
            await pilot.press("tab", "right", "right")
            await pilot.pause(0.1)
            assert app.state.setup_field == 3
            await pilot.press("left")
            await pilot.pause(0.1)
            assert app.state.setup_field == 1
            vgg_dir = root / "vgg"
            vgg_dir.mkdir()
            (vgg_dir / "vgg16-397923af.pth").write_bytes(b"")
            await pilot.press("right")
            await pilot.pause(0.1)
            assert app.state.setup_field == 2
            assert rows[0].perceptual_available is True
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.perceptual_loss is True
            saved = load_dataset_settings(root / "_work" / "shot01")
            assert saved is not None and saved.perceptual_loss is True
            assert saved.perceptual_weights == ""
            (vgg_dir / "vgg16-397923af.pth").unlink()
            await pilot.press("left")
            await pilot.pause(0.1)
            assert rows[0].settings.perceptual_loss is False
            assert rows[0].perceptual_available is False
            assert app.state.setup_field == 1
            assert load_dataset_settings(root / "_work" / "shot01").perceptual_loss is False
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_setup_edit_copy_and_persistence():
    async def scenario():
        root = make_workdir()
        create_dataset(root, "shot01")
        create_dataset(root, "shot02")
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            assert type(app.screen).__name__ == "SetupScreen"
            rows = app.state.setup_rows
            assert [row.name for row in rows] == ["shot01", "shot02"]
            assert rows[0].pairs == 1 and rows[0].tests == 1
            await pilot.press("down")
            await pilot.pause(0.1)
            assert app.state.setup_selected == 1
            assert app.state.setup_form_focus is False
            await pilot.press("up")
            await pilot.pause(0.1)
            assert app.state.setup_selected == 0
            await pilot.press("tab")
            assert app.state.setup_form_focus is True
            await pilot.pause(0.1)
            assert any("[500]" in line for line in app.screen.query_one(Canvas).plain_lines)
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.epochs == 501
            assert rows[0].edited is True
            assert load_dataset_settings(root / "_work" / "shot01").epochs == 501
            await pilot.press("down")
            await pilot.pause(0.1)
            assert app.state.setup_form_focus is True
            assert app.state.setup_selected == 1
            await pilot.press("up")
            await pilot.pause(0.1)
            assert app.state.setup_selected == 0
            await pilot.press("ctrl+a")
            await pilot.pause(0.1)
            assert rows[1].settings != rows[0].settings
            await pilot.press("ctrl+d")
            await pilot.pause(0.1)
            assert rows[1].settings == rows[0].settings
            assert rows[1].edited is True
            assert load_dataset_settings(root / "_work" / "shot02").epochs == 501
            await pilot.press("1")
            await pilot.press("2")
            await pilot.pause(0.1)
            assert rows[0].settings.epochs == 12
            await pilot.press("backspace", "backspace", "3")
            await pilot.pause(0.1)
            assert rows[0].settings.epochs == 3
            await pilot.press("right")
            await pilot.pause(0.1)
            assert app.state.setup_field == 1
            await pilot.press("left")
            await pilot.press("-")
            await pilot.pause(0.1)
            assert rows[0].settings.epochs == 2
            await pilot.press("down")
            await pilot.pause(0.1)
            assert app.state.setup_selected == 1
            saved = load_dataset_settings(root / "_work" / "shot01")
            assert saved is not None and saved.epochs == 2
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0
        reopened = ExoCatApp(work_dir=root / "_work")
        async with reopened.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(reopened, pilot, 1)
            restored = reopened.state.setup_rows
            assert restored[0].settings.epochs == 2
            assert restored[1].settings.epochs == 501
            assert restored[0].edited is True
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert reopened.return_code == 0

    asyncio.run(scenario())


def test_tui_training_done_and_resume_screen():
    async def scenario():
        root = make_workdir()
        dataset = create_dataset(root, "shot01")
        settings = fast_settings(epochs=1)
        write_prefill_record(dataset, settings)
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            assert type(app.screen).__name__ == "SetupScreen"
            row = app.state.setup_rows[0]
            assert row.settings.model_size == "S"
            assert row.settings.crop_size == 8
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "TrainingScreen"
            await wait_for_screen(app, pilot, "DoneScreen", timeout=30.0)
            await pilot.pause(0.1)
            assert app.state.done is not None
            assert app.state.done.rows[0].status == "done"
            assert app.state.done.rows[0].psnr is not None
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("DONE" in line for line in lines)
            assert any("✓" in line for line in lines)
            records = list((dataset / "output").glob("shot01_*.json"))
            final_models = list((dataset / "output").glob("model_epoch_00001_*.pt"))
            assert final_models
            metrics_files = list((dataset / "output").glob("metrics_*.csv"))
            last_row = metrics_files[0].read_text().strip().splitlines()[-1].split(",")
            assert app.state.done.rows[0].psnr == pytest.approx(float(last_row[3]), abs=1e-2)
            app.state.gpu_infos = [
                gpu.GpuInfo(0, "GPU A", 24.0),
                gpu.GpuInfo(1, "GPU B", 24.0),
            ]
            await pilot.press("ctrl+r")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "ResumeScreen"
            resume_lines = app.screen.query_one(Canvas).plain_lines
            assert any("RESUME" in line for line in resume_lines)
            assert any("locked by the run record:" in line for line in resume_lines)
            assert any("gpu" in line for line in resume_lines)
            await pilot.press("down", "down", "right")
            await pilot.pause(0.1)
            assert app.state.resume is not None
            assert app.state.resume.field_index == 2
            assert app.state.resume.new_gpu == 0
            assert any(
                "gpu               [0]" in line for line in app.screen.query_one(Canvas).plain_lines
            )
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "DoneScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await open_menu(app, pilot, 6)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            picker = app.state.dataset_picker
            assert picker is not None and picker.mode == "previews"
            assert picker.entries[0].available is True
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "PreviewsScreen"
            preview_lines = app.screen.query_one(Canvas).plain_lines
            assert any("PREVIEWS" in line for line in preview_lines)
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "DatasetPickerScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0
        assert records and records[0].is_file()

    asyncio.run(scenario())


def test_tui_soft_stop_saves_checkpoint_and_shows_done():
    async def scenario():
        root = make_workdir()
        dataset = create_dataset(root, "shot01")
        write_prefill_record(dataset, fast_settings(epochs=50))
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "TrainingScreen"
            app.command_stop()
            await wait_for_screen(app, pilot, "DoneScreen", timeout=30.0)
            await pilot.pause(0.1)
            assert app.state.last_results
            assert app.state.last_results[0].status == "stopped"
            assert list((dataset / "output").glob("model_epoch_*.pt"))
            assert any(row.note == "stopped" for row in app.state.done.rows)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_ctrl_c_ignored_when_idle_and_stops_training_without_exit():
    async def scenario():
        root = make_workdir()
        dataset = create_dataset(root, "shot01")
        write_prefill_record(dataset, fast_settings(epochs=50))
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("ctrl+c")
            await pilot.pause(0.2)
            assert app.is_running
            assert type(app.screen).__name__ == "StartScreen"
            await open_menu(app, pilot, 1)
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "TrainingScreen"
            await pilot.press("ctrl+c")
            await wait_for_screen(app, pilot, "DoneScreen", timeout=30.0)
            await pilot.pause(0.1)
            assert app.is_running
            assert app.state.last_results
            assert app.state.last_results[0].status == "stopped"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_inspect_screen_ignores_unused_keys_and_returns_to_menu():
    async def scenario():
        root = make_workdir()
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 0)
            await wait_for_screen(app, pilot, "InspectScreen", timeout=3.0)
            await pilot.press(*list("/train"))
            await pilot.pause(0.1)
            lines = app.screen.query_one(Canvas).plain_lines
            assert not any(line.startswith("│ >") for line in lines)
            assert "esc back" in lines[-1] and "q quit" in lines[-1]
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "InspectScreen"
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_setup_digit_entry_and_crop_size_steps():
    async def scenario():
        root = make_workdir()
        create_dataset(root, "shot01")
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            rows = app.state.setup_rows
            await pilot.press("tab")
            await pilot.press("1", "0")
            await pilot.pause(0.1)
            assert rows[0].settings.epochs == 10
            for _ in range(2):
                await pilot.press("right")
            assert app.state.setup_field == 3
            await pilot.press("2", "5")
            await pilot.pause(0.1)
            assert rows[0].settings.checkpoint_interval == 25
            for _ in range(3):
                await pilot.press("right")
            assert app.state.setup_field == 6
            assert rows[0].settings.crop_size == 256
            await pilot.press("space")
            assert rows[0].settings.crop_size == 512
            await pilot.press("space")
            assert rows[0].settings.crop_size == 1024
            await pilot.press("space")
            assert rows[0].settings.crop_size == 1024
            await pilot.press("-")
            assert rows[0].settings.crop_size == 512
            await pilot.press("-")
            assert rows[0].settings.crop_size == 256
            await pilot.press("9")
            await pilot.pause(0.1)
            assert rows[0].settings.crop_size == 256
            saved = load_dataset_settings(root / "_work" / "shot01")
            assert saved is not None
            assert saved.epochs == 10 and saved.checkpoint_interval == 25
            assert saved.crop_size == 256
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_setup_gpu_field_persists_and_cycles_detected_gpus():
    async def scenario():
        root = make_workdir()
        create_dataset(root, "shot01")
        app = ExoCatApp(work_dir=root / "_work")
        app.state.gpu_infos = [
            gpu.GpuInfo(0, "GPU A", 24.0),
            gpu.GpuInfo(1, "GPU B", 24.0),
        ]
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            rows = app.state.setup_rows
            await pilot.press("tab", "left")
            await pilot.pause(0.1)
            assert app.state.setup_field == 14
            assert rows[0].settings.gpu == "auto"
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.gpu == 0
            assert load_dataset_settings(root / "_work" / "shot01").gpu == 0
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.gpu == 1
            assert load_dataset_settings(root / "_work" / "shot01").gpu == 1
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.gpu == "auto"
            await pilot.press("space")
            await pilot.pause(0.1)
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "gpu               [0]" in lines
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_setup_device_cycles_only_available_and_normalizes_unavailable(monkeypatch):
    async def scenario():
        root = make_workdir()
        dataset = create_dataset(root, "shot01")
        save_dataset_settings(dataset, Settings(device="cuda"))
        monkeypatch.setattr("exocat.training.auto.available_devices", lambda: ["auto", "cpu"])
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            rows = app.state.setup_rows
            assert rows[0].settings.device == "auto"
            saved = load_dataset_settings(root / "_work" / "shot01")
            assert saved is not None and saved.device == "auto"
            await pilot.press("tab")
            for _ in range(12):
                await pilot.press("right")
            await pilot.pause(0.1)
            assert app.state.setup_field == 13
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "device            [auto]" in lines
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.device == "cpu"
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "device            [cpu]" in lines
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.device == "auto"
            await pilot.press("space")
            await pilot.pause(0.1)
            assert rows[0].settings.device == "cpu"
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_setup_single_gpu_locks_gpu_to_auto_and_skips_field():
    async def scenario():
        root = make_workdir()
        create_dataset(root, "shot01")
        app = ExoCatApp(work_dir=root / "_work")
        app.state.gpu_infos = [gpu.GpuInfo(0, "GPU A", 24.0)]
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            rows = app.state.setup_rows
            assert rows[0].gpu_selectable is False
            assert rows[0].settings.gpu == "auto"
            await pilot.press("tab", "left")
            await pilot.pause(0.1)
            assert app.state.setup_field == 13
            await pilot.press("right")
            await pilot.pause(0.1)
            assert app.state.setup_field == 0
            lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "gpu               auto" in lines
            assert "gpu               [auto]" not in lines
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_selectgpu_screen_empty_single_and_saves_toggle():
    async def scenario():
        root = make_workdir()
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 5)
            assert type(app.screen).__name__ == "GpuSelectScreen"
            lines = app.screen.query_one(Canvas).plain_lines
            assert lines[0].startswith("╭─ exocat ─ SELECT GPU · 0 of 0 enabled ")
            assert any("no CUDA GPUs detected — selection unavailable" in line for line in lines)
            assert "esc back · q quit" in lines[-1]
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

        app = ExoCatApp(work_dir=root / "_work")
        app.state.gpu_infos = [
            gpu.GpuInfo(0, "GPU A", 24.0),
            gpu.GpuInfo(1, "GPU B", 48.0),
        ]
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 5)
            assert type(app.screen).__name__ == "GpuSelectScreen"
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("SELECT GPU" in line and "2 of 2 enabled" in line for line in lines)
            assert any("GPU 1" in line and "48 GB" in line for line in lines)
            await pilot.press("space")
            await pilot.pause(0.1)
            assert app.state.gpu_select is not None
            assert [entry.enabled for entry in app.state.gpu_select.entries] == [False, True]
            await pilot.press("down", "space")
            await pilot.pause(0.1)
            assert [entry.enabled for entry in app.state.gpu_select.entries] == [False, True]
            await pilot.press("escape")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "StartScreen"
            assert gpu.load_enabled_gpus(root / "_work", [0, 1]) == [1]
            await open_menu(app, pilot, 5)
            assert type(app.screen).__name__ == "GpuSelectScreen"
            assert [entry.enabled for entry in app.state.gpu_select.entries] == [False, True]
            await pilot.press("space")
            await pilot.pause(0.1)
            assert [entry.enabled for entry in app.state.gpu_select.entries] == [True, True]
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "StartScreen"
            assert gpu.load_enabled_gpus(root / "_work", [0, 1]) == [0, 1]
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

        app = ExoCatApp(work_dir=root / "_work")
        app.state.gpu_infos = [gpu.GpuInfo(0, "GPU A", 24.0)]
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 5)
            assert type(app.screen).__name__ == "GpuSelectScreen"
            lines = app.screen.query_one(Canvas).plain_lines
            assert any("SELECT GPU" in line and "1 of 1 enabled" in line for line in lines)
            await pilot.press("space")
            await pilot.pause(0.1)
            assert app.state.gpu_select is not None
            assert [entry.enabled for entry in app.state.gpu_select.entries] == [True]
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "StartScreen"
            assert gpu.load_enabled_gpus(root / "_work", [0]) == [0]
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_tui_multi_gpu_scheduled_events_render_and_done_aggregates(monkeypatch):
    async def scenario():
        root = make_workdir()
        for name in ("shot01", "shot02", "shot03"):
            create_dataset(root, name)
        app = ExoCatApp(work_dir=root / "_work")
        app.state.gpu_infos = [
            gpu.GpuInfo(0, "GPU A", 24.0),
            gpu.GpuInfo(1, "GPU B", 48.0),
        ]
        progress_ready = threading.Event()
        release = threading.Event()
        captured = {}

        def fake_run_scheduled(jobs, enabled_gpus, *, emit, stop_event, process_registry=None):
            captured["jobs"] = [job.dataset for job in jobs]
            captured["enabled"] = enabled_gpus
            emit(JobStarted(dataset="shot01", gpu=0))
            emit(JobStarted(dataset="shot02", gpu=1))
            emit(
                ProgressEvent(
                    dataset="shot01",
                    epoch=5,
                    total_epochs=10,
                    step=5,
                    total_steps=10,
                    loss=0.2,
                    psnr=30.0,
                    baseline_psnr=20.0,
                    delta=10.0,
                    speed=2.0,
                    eta=30.0,
                    batch=1,
                    crop=8,
                    gpu=0,
                )
            )
            emit(
                ProgressEvent(
                    dataset="shot02",
                    epoch=3,
                    total_epochs=10,
                    step=3,
                    total_steps=10,
                    loss=0.3,
                    gpu=1,
                )
            )
            progress_ready.set()
            assert release.wait(timeout=10.0)
            emit(
                RunFinished(
                    dataset="shot01",
                    status="done",
                    epochs_completed=10,
                    elapsed=1.0,
                    psnr=31.0,
                    baseline_psnr=20.0,
                    delta=11.0,
                    gpu=0,
                )
            )
            emit(RunFinished(dataset="shot02", status="failed", reason="boom", gpu=1))
            emit(WarningEvent(dataset="shot03", message="not started (stopped)"))
            emit(
                RunFinished(
                    dataset="shot03",
                    status="skipped",
                    reason="not started (stopped)",
                )
            )
            return [
                loop.TrainResult(
                    dataset="shot01",
                    status="done",
                    epochs_completed=10,
                    elapsed=1.0,
                    metrics={"psnr": 31.0, "baseline_psnr": 20.0, "delta": 11.0},
                ),
                loop.TrainResult(
                    dataset="shot02",
                    status="failed",
                    error=ConfigError("boom"),
                    message="boom",
                ),
                loop.TrainResult(
                    dataset="shot03",
                    status="skipped",
                    message="not started (stopped)",
                ),
            ]

        monkeypatch.setattr(
            "exocat.ui.tui.workers.run_scheduled_jobs",
            fake_run_scheduled,
        )
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert type(app.screen).__name__ == "TrainingScreen"
            for _ in range(100):
                if progress_ready.is_set():
                    break
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            lines = app.screen.query_one(Canvas).plain_lines
            text = "\n".join(lines)
            assert captured["jobs"] == ["shot01", "shot02", "shot03"]
            assert captured["enabled"] == [0, 1]
            assert "GPU 0" in text and "GPU 1" in text
            assert "shot01" in text and "shot02" in text
            assert "ACTIVE" in text and "QUEUE" in text
            assert "scan      " not in text
            release.set()
            await wait_for_screen(app, pilot, "DoneScreen", timeout=5.0)
            await pilot.pause(0.1)
            rows = app.state.done.rows
            assert [row.dataset for row in rows] == ["shot01", "shot02", "shot03"]
            assert [row.status for row in rows] == ["done", "failed", "skipped"]
            assert rows[1].note == "boom"
            assert rows[2].note == "skipped: not started (stopped)"
            done_lines = "\n".join(app.screen.query_one(Canvas).plain_lines)
            assert "1 done" in done_lines and "1 failed" in done_lines and "1 skipped" in done_lines
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0

    asyncio.run(scenario())


def test_setup_settings_persist_and_ctrl_r_resets_selected():
    async def scenario():
        root = make_workdir()
        create_dataset(root, "shot01")
        create_dataset(root, "shot02")
        app = ExoCatApp(work_dir=root / "_work")
        async with app.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(app, pilot, 1)
            await pilot.press("tab", "1", "0")
            await pilot.pause(0.1)
            assert app.state.setup_rows[0].settings.epochs == 10
            assert load_dataset_settings(root / "_work" / "shot01").epochs == 10
            await pilot.press("ctrl+d")
            await pilot.pause(0.1)
            assert load_dataset_settings(root / "_work" / "shot02").epochs == 10
            await pilot.press("down")
            await pilot.pause(0.1)
            assert app.state.setup_selected == 1
            await pilot.press("ctrl+r")
            await pilot.pause(0.1)
            assert app.state.setup_rows[1].settings == Settings()
            assert app.state.setup_rows[1].edited is False
            assert load_dataset_settings(root / "_work" / "shot02") == Settings()
            assert load_dataset_settings(root / "_work" / "shot01").epochs == 10
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert type(app.screen).__name__ == "StartScreen"
            await pilot.press("q")
            await pilot.pause(0.1)
        assert app.return_code == 0
        reopened = ExoCatApp(work_dir=root / "_work")
        async with reopened.run_test(size=(92, 24)) as pilot:
            await pilot.pause(0.2)
            await open_menu(reopened, pilot, 1)
            rows = reopened.state.setup_rows
            assert rows[0].settings.epochs == 10
            assert rows[0].edited is True
            assert rows[1].settings == Settings()
            assert rows[1].edited is False
            lines = reopened.screen.query_one(Canvas).plain_lines
            assert any("*" in line and "shot01" in line for line in lines)
            await pilot.press("ctrl+r")
            await pilot.pause(0.1)
            assert rows[0].settings == Settings()
            assert rows[0].edited is False
            assert load_dataset_settings(root / "_work" / "shot01") == Settings()
            await pilot.press("escape")
            await pilot.pause(0.1)
            await pilot.press("q")
            await pilot.pause(0.1)
        assert reopened.return_code == 0

    asyncio.run(scenario())
