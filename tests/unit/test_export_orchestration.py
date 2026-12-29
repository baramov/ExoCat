"""Unit tests for export orchestration, verification gates and event emission.

Seams: subprocess boundary of torchscript.run_in_export_env, pure gate helpers in verify, and
reporter event emission. The real TorchScript export runs in tests/pipeline/test_export.py inside
the isolated torch 2.7.1 environment.
"""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from exocat.errors import ConfigError, ExportError, ExternalToolError, VerificationError
from exocat.events import ErrorEvent, LogEvent
from exocat.export import torchscript, verify
from exocat.models.wrapper import ModelSpec

pytestmark = pytest.mark.unit


def make_export_root(tmp_path: Path) -> Path:
    (tmp_path / "envs" / "export-torch2.7.1").mkdir(parents=True)
    (tmp_path / "envs" / "export-torch2.7.1" / "uv.lock").write_text("version = 1\n")
    return tmp_path


def spec_s() -> ModelSpec:
    return ModelSpec("S", 3, 3, [1.0] * 3, [1.0] * 3, False, [])


class FakeModule:
    def __init__(self, output_fn):
        self.output_fn = output_fn
        self.halved = False
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def half(self):
        self.halved = True
        return self

    def __call__(self, x):
        return self.output_fn(x)


def test_find_tool_root_prefers_cwd_and_falls_back_to_repository(tmp_path, monkeypatch):
    make_export_root(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert torchscript.find_tool_root() == tmp_path.resolve()
    monkeypatch.chdir(Path("/"))
    assert torchscript.find_tool_root() == Path(__file__).resolve().parents[2]


def test_find_uv_prefers_path_and_falls_back_to_runtime_binary(tmp_path, monkeypatch):
    make_export_root(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torchscript.shutil, "which", lambda name: "/usr/bin/uv")
    assert torchscript.find_uv() == "/usr/bin/uv"
    monkeypatch.setattr(torchscript.shutil, "which", lambda name: None)
    assert torchscript.find_uv() is None
    binary = tmp_path / "runtime" / "uv" / "uv"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    assert torchscript.find_uv() == str(binary)
    binary.unlink()
    windows_binary = tmp_path / "runtime" / "uv" / "uv.exe"
    windows_binary.write_text("")
    assert torchscript.find_uv() == str(windows_binary)


def test_export_env_vars_adds_src_and_optional_runtime_export(tmp_path, monkeypatch):
    make_export_root(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/old/env")
    env = torchscript.export_env_vars()
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert "UV_PROJECT_ENVIRONMENT" not in env
    monkeypatch.setenv("PYTHONPATH", "/existing")
    export_dir = tmp_path / "runtime" / "export"
    export_dir.mkdir(parents=True)
    env = torchscript.export_env_vars()
    assert env["PYTHONPATH"] == f"{tmp_path / 'src'}{__import__('os').pathsep}/existing"
    assert env["UV_PROJECT_ENVIRONMENT"] == str(export_dir)


def test_run_in_export_env_requires_uv_and_export_project(tmp_path, monkeypatch):
    monkeypatch.setattr(torchscript, "find_uv", lambda: None)
    with pytest.raises(ExternalToolError, match="uv executable not found"):
        torchscript.run_in_export_env(["pin"])
    monkeypatch.setattr(torchscript, "find_uv", lambda: "/usr/bin/uv")
    monkeypatch.setattr(torchscript, "find_tool_root", lambda: tmp_path)
    with pytest.raises(ExternalToolError, match="export project not found"):
        torchscript.run_in_export_env(["pin"])


def test_run_in_export_env_runs_uv_and_parses_last_json_line(tmp_path, monkeypatch):
    root = make_export_root(tmp_path)
    monkeypatch.setattr(torchscript, "find_uv", lambda: "/usr/bin/uv")
    monkeypatch.setattr(torchscript, "find_tool_root", lambda: root)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout='log line\n{"ok": true, "n": 2}\n', stderr="")

    monkeypatch.setattr(torchscript.subprocess, "run", fake_run)
    result = torchscript.run_in_export_env(["export", "--out", "x.pt"], timeout=12)
    assert result == {"ok": True, "n": 2}
    command = captured["command"]
    assert command[:8] == [
        "/usr/bin/uv",
        "run",
        "--project",
        str(root / "envs" / "export-torch2.7.1"),
        "--frozen",
        "python",
        "-m",
        "exocat.export.torchscript",
    ]
    assert command[8:] == ["export", "--out", "x.pt"]
    assert captured["kwargs"]["timeout"] == 12
    assert captured["kwargs"]["cwd"] == str(root)
    assert str(root / "src") in captured["kwargs"]["env"]["PYTHONPATH"]


@pytest.mark.parametrize(
    ("completed", "error_type", "message"),
    [
        (
            SimpleNamespace(returncode=3, stdout="", stderr="broken tool\n"),
            ExternalToolError,
            "exit code 3: broken tool",
        ),
        (SimpleNamespace(returncode=0, stdout="", stderr=""), ExportError, "no result"),
        (
            SimpleNamespace(returncode=0, stdout="not json\n", stderr=""),
            ExportError,
            "invalid result: not json",
        ),
    ],
)
def test_run_in_export_env_reports_subprocess_failures(
    tmp_path, monkeypatch, completed, error_type, message
):
    root = make_export_root(tmp_path)
    monkeypatch.setattr(torchscript, "find_uv", lambda: "/usr/bin/uv")
    monkeypatch.setattr(torchscript, "find_tool_root", lambda: root)
    monkeypatch.setattr(torchscript.subprocess, "run", lambda *a, **k: completed)
    with pytest.raises(error_type, match=message):
        torchscript.run_in_export_env(["pin"])


def test_run_in_export_env_reports_timeout(tmp_path, monkeypatch):
    root = make_export_root(tmp_path)
    monkeypatch.setattr(torchscript, "find_uv", lambda: "/usr/bin/uv")
    monkeypatch.setattr(torchscript, "find_tool_root", lambda: root)

    def timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(["uv"], 5)

    monkeypatch.setattr(torchscript.subprocess, "run", timeout)
    with pytest.raises(ExternalToolError, match="timed out after 5s"):
        torchscript.run_in_export_env(["pin"], timeout=5)


def test_export_checkpoint_requires_ok_result(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        torchscript,
        "run_in_export_env",
        lambda arguments: captured.update(arguments=arguments) or {"ok": True, "size": "S"},
    )
    result = torchscript.export_checkpoint(Path("meta.json"), Path("w.safetensors"), Path("out.pt"))
    assert result == {"ok": True, "size": "S"}
    assert captured["arguments"][0] == "export"
    assert "meta.json" in captured["arguments"]
    monkeypatch.setattr(torchscript, "run_in_export_env", lambda arguments: {"ok": False})
    with pytest.raises(ExportError, match="export check failed"):
        torchscript.export_checkpoint(Path("meta.json"), Path("w.safetensors"), Path("out.pt"))


def test_probe_export_env_runs_pin_with_timeout(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        torchscript,
        "run_in_export_env",
        lambda arguments, timeout=None: (
            captured.update(arguments=arguments, timeout=timeout) or {"ok": True}
        ),
    )
    assert torchscript.probe_export_env(timeout=7) == {"ok": True}
    assert captured == {"arguments": ["pin"], "timeout": 7}


def test_main_pin_command_prints_json_payload(capsys):
    assert torchscript.main(["pin"]) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["ok"] is True
    assert payload["pin_ok"] is (torch.__version__.split("+")[0] == "2.7.1")
    assert isinstance(payload["mps"], bool)
    assert isinstance(payload["cuda"], bool)


def test_main_routes_verify_and_captures_errors(monkeypatch, capsys):
    captured = {}

    def fake_verify(args):
        captured["args"] = args
        return 4

    monkeypatch.setattr("exocat.export.verify.verify_command", fake_verify)
    code = torchscript.main(
        [
            "verify",
            "--pt",
            "m.pt",
            "--metadata",
            "m.json",
            "--weights",
            "w.safetensors",
            "--crops",
            "c.npz",
            "--skip-size-matrix",
        ]
    )
    assert code == 4
    assert captured["args"].pt == "m.pt"
    assert captured["args"].skip_size_matrix is True

    def fail(args):
        raise RuntimeError("export failed")

    monkeypatch.setattr("exocat.export.verify.verify_command", fail)
    code = torchscript.main(
        ["verify", "--pt", "p", "--metadata", "m", "--weights", "w", "--crops", "c"]
    )
    assert code == 1
    error_payload = json.loads(capsys.readouterr().err.strip())
    assert error_payload == {"ok": False, "error": "export failed"}


def write_checkpoint_files(tmp_path: Path, prefix: str = "model.", spec: ModelSpec | None = None):
    spec = spec or spec_s()
    model = spec.build().eval()
    state = {
        f"{prefix}{key}": value.detach().contiguous() for key, value in model.state_dict().items()
    }
    weights = tmp_path / "checkpoint.safetensors"
    save_file(state, str(weights))
    metadata = tmp_path / "checkpoint.json"
    metadata.write_text(
        json.dumps(
            {
                "model": spec.to_dict(),
                "settings": {"crop_size": 8},
                "export_prefix": prefix,
            }
        )
    )
    return metadata, weights


def install_fake_torch_jit(monkeypatch, loaded_fn=None):
    created = {}

    def fake_script(model):
        created["model"] = model
        return model

    def fake_save(_model, path):
        Path(path).write_bytes(b"fake-torchscript")

    def fake_load(_path, map_location="cpu"):
        if loaded_fn is not None:
            return loaded_fn(created["model"])
        return created["model"]

    monkeypatch.setattr(torch.jit, "script", fake_script, raising=False)
    monkeypatch.setattr(torch.jit, "save", fake_save, raising=False)
    monkeypatch.setattr(torch.jit, "load", fake_load, raising=False)
    return created


def test_export_command_scripts_saves_loads_and_reports_payload(tmp_path, monkeypatch, capsys):
    metadata, weights = write_checkpoint_files(tmp_path)
    install_fake_torch_jit(monkeypatch)
    out = tmp_path / "out" / "model.pt"
    code = torchscript.main(
        ["export", "--metadata", str(metadata), "--weights", str(weights), "--out", str(out)]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["ok"] is True
    assert payload["size"] == "S"
    assert payload["cin"] == 3 and payload["cout"] == 3
    assert payload["crop"] == 8
    assert payload["max_delta"] <= 1e-6
    assert out.read_bytes() == b"fake-torchscript"
    assert not list(out.parent.glob("*.tmp.*"))


def test_export_command_rejects_missing_weight_prefix(tmp_path, monkeypatch, capsys):
    metadata, weights = write_checkpoint_files(tmp_path)
    data = json.loads(metadata.read_text())
    data["export_prefix"] = "other."
    metadata.write_text(json.dumps(data))
    install_fake_torch_jit(monkeypatch)
    out = tmp_path / "model.pt"
    code = torchscript.main(
        ["export", "--metadata", str(metadata), "--weights", str(weights), "--out", str(out)]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().err.strip())
    assert "no weights with prefix 'other.'" in payload["error"]
    assert not out.exists()


@pytest.mark.parametrize(
    ("loaded_factory", "message"),
    [
        (lambda model: FakeModule(lambda x: x[:, :1]), "output shape"),
        (lambda model: FakeModule(lambda x: model(x).double()), "output dtype"),
        (lambda model: FakeModule(lambda x: model(x) + 10.0), "differs from eager"),
        (lambda model: FakeModule(lambda x: torch.full_like(model(x), float("nan"))), "non-finite"),
    ],
)
def test_export_command_rejects_bad_scripted_outputs(
    tmp_path, monkeypatch, capsys, loaded_factory, message
):
    metadata, weights = write_checkpoint_files(tmp_path)
    install_fake_torch_jit(monkeypatch, loaded_factory)
    out = tmp_path / "model.pt"
    code = torchscript.main(
        ["export", "--metadata", str(metadata), "--weights", str(weights), "--out", str(out)]
    )
    assert code == 1
    assert message in json.loads(capsys.readouterr().err.strip())["error"]
    assert not out.exists()


def test_verify_resource_and_device_helpers(monkeypatch):
    assert verify._resource_peak_mb() is not None
    assert verify._resource_peak_mb() > 0
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert verify._accelerator() == "cuda"
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"), raising=False)
    verify._clear_device_cache("cuda")
    assert calls == ["cuda"]
    verify._clear_device_cache("mps")
    assert calls == ["cuda", "mps"]
    verify._clear_device_cache("cpu")
    assert calls == ["cuda", "mps"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert verify._accelerator() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert verify._accelerator() is None


def test_probe_tensor_is_seeded_and_has_expected_shape():
    spec = spec_s()
    first = verify._probe_tensor(spec, 5, 7, seed=1)
    second = verify._probe_tensor(spec, 5, 7, seed=1)
    other = verify._probe_tensor(spec, 5, 7, seed=2)
    assert tuple(first.shape) == (1, 3, 5, 7)
    assert first.dtype == torch.float32
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def write_crops(tmp_path: Path, crops=None, full=None) -> Path:
    path = tmp_path / "crops.npz"
    spec = spec_s()
    crops = np.zeros((20, spec.cin, 8, 8), dtype=np.float32) if crops is None else crops
    full = np.zeros((spec.cin, 8, 8), dtype=np.float32) if full is None else full
    np.savez(path, crops=crops, full=full)
    return path


def test_parity_gate_passes_for_matching_modules(tmp_path):
    spec = spec_s()
    identity = torch.nn.Identity()
    result = verify._parity_gate(identity, identity, spec, write_crops(tmp_path))
    assert result["ok"] is True
    assert result["crops"] == 20
    assert result["max_delta_crops"] == 0.0
    assert result["max_delta_full"] == 0.0
    assert result["full_shape"] == [8, 8]
    assert result["tolerance"] == verify.PARITY_TOLERANCE


@pytest.mark.parametrize(
    ("crops", "full", "message"),
    [
        (np.zeros((19, 3, 8, 8), dtype=np.float32), None, "at least 20 real crops, got 19"),
        (np.zeros((20, 3, 8), dtype=np.float32), None, "at least 20 real crops, got 0"),
        (np.zeros((20, 2, 8, 8), dtype=np.float32), None, "unexpected crop array shape"),
        (np.zeros((20, 3, 8, 6), dtype=np.float32), None, "unexpected crop array shape"),
    ],
)
def test_parity_gate_rejects_bad_crop_arrays(tmp_path, crops, full, message):
    result = verify._parity_gate(
        torch.nn.Identity(), torch.nn.Identity(), spec_s(), write_crops(tmp_path, crops, full)
    )
    assert result["ok"] is False
    assert message in result["error"]


@pytest.mark.parametrize(
    ("loaded", "label", "message"),
    [
        (FakeModule(lambda x: x[:, :1]), "crop", "output shape"),
        (FakeModule(lambda x: x.double()), "crop", "dtype"),
        (FakeModule(lambda x: torch.full_like(x, float("nan"))), "crop", "non-finite"),
    ],
)
def test_parity_gate_reports_compare_failures(tmp_path, loaded, label, message):
    result = verify._parity_gate(loaded, torch.nn.Identity(), spec_s(), write_crops(tmp_path))
    assert result["ok"] is False
    assert label in result["error"]
    assert message in result["error"]


def test_parity_gate_reports_exception_and_full_frame_failure(tmp_path):
    class Raising:
        def __call__(self, x):
            raise RuntimeError("bad forward")

    result = verify._parity_gate(Raising(), torch.nn.Identity(), spec_s(), write_crops(tmp_path))
    assert result["ok"] is False
    assert "crop: RuntimeError: bad forward" in result["error"]

    class FullFails:
        def __init__(self):
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            if self.calls > 20:
                raise RuntimeError("full failed")
            return x

    result = verify._parity_gate(FullFails(), torch.nn.Identity(), spec_s(), write_crops(tmp_path))
    assert result["ok"] is False
    assert "full-frame: RuntimeError: full failed" in result["error"]


def test_device_case_checks_output_dtype_reference_and_failures(monkeypatch):
    spec = spec_s()
    x_cpu = torch.zeros(1, 3, 4, 5)

    def output_fn(x):
        return torch.zeros(1, spec.cout, x.shape[2], x.shape[3], dtype=x.dtype)

    module = FakeModule(output_fn)
    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: module)
    result = verify._device_case(Path("m.pt"), spec, "cpu", "fp32", x_cpu, None)
    assert result["ok"] is True
    assert result["output_dtype"] == "float32"
    assert result["shape"] == [1, 3, 4, 5]
    assert "max_delta_vs_fp32" not in result
    assert module.eval_called

    reference = torch.ones(1, 3, 4, 5)
    result, output, error = verify._device_case(
        Path("m.pt"), spec, "cpu", "fp16", x_cpu, reference, return_output=True
    )
    assert result["ok"] is True
    assert result["output_dtype"] == "float16"
    assert result["max_delta_vs_fp32"] == pytest.approx(1.0)
    assert output.dtype == torch.float16
    assert error is None
    assert module.halved

    bad_module = FakeModule(lambda x: torch.zeros(1, 1, x.shape[2], x.shape[3], dtype=x.dtype))
    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: bad_module)
    failure = verify._device_case(Path("m.pt"), spec, "cpu", "fp32", x_cpu, None)
    assert failure["ok"] is False
    assert failure["shape"] == [1, 1, 4, 5]

    def broken_load(path, device):
        raise RuntimeError("cannot load")

    monkeypatch.setattr(verify, "_torchscript_load", broken_load)
    failure, output, error = verify._device_case(
        Path("m.pt"), spec, "cpu", "fp32", x_cpu, None, return_output=True
    )
    assert failure["ok"] is False
    assert output is None
    assert error == "cannot load"


def test_device_matrix_skips_accelerator_and_reports_errors(monkeypatch):
    spec = spec_s()
    calls = []

    def fake_case(pt_path, spec_arg, device, dtype_name, x_cpu, reference, **kwargs):
        calls.append((device, dtype_name, reference is not None, kwargs.get("return_output")))
        if device == "cpu":
            return {"ok": True}
        if dtype_name == "fp32":
            return {"ok": True}, torch.zeros(1, spec_arg.cout, 4, 5), None
        return {"ok": True}, None, None

    monkeypatch.setattr(verify, "_device_case", fake_case)
    monkeypatch.setattr(verify, "_accelerator", lambda: None)
    result = verify._device_matrix(Path("m.pt"), spec)
    assert result["cpu_fp32"] == {"ok": True}
    assert result["gpu_fp32"] == {"skipped": True, "reason": "no GPU or MPS device available"}
    assert result["gpu_fp16"] == {"skipped": True, "reason": "no GPU or MPS device available"}
    assert calls == [("cpu", "fp32", False, None)]

    calls.clear()
    monkeypatch.setattr(verify, "_accelerator", lambda: "mps")
    result = verify._device_matrix(Path("m.pt"), spec)
    assert result["gpu_fp32"]["ok"] is True
    assert result["gpu_fp16"]["ok"] is True
    assert calls[0][:3] == ("cpu", "fp32", False)
    assert calls[1] == ("mps", "fp32", False, True)
    assert calls[2] == ("mps", "fp16", True, True)

    calls.clear()

    def fp32_fails(pt_path, spec_arg, device, dtype_name, x_cpu, reference, **kwargs):
        if device == "cpu":
            return {"ok": True}
        return {"ok": False, "error": "boom"}, None, "boom"

    monkeypatch.setattr(verify, "_device_case", fp32_fails)
    result = verify._device_matrix(Path("m.pt"), spec)
    assert result["gpu_fp16"] == {"ok": False, "error": "fp32 reference failed: boom"}


def test_size_gate_runs_shapes_and_handles_failures(monkeypatch):
    spec = spec_s()
    monkeypatch.setattr(verify, "_accelerator", lambda: None)
    monkeypatch.setattr(verify, "_size_shapes", lambda _spec: [(4, 5), (8, 8)])
    module = FakeModule(lambda x: x)
    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: module)
    result = verify._size_gate(Path("m.pt"), spec)
    assert result["ok"] is True
    assert result["device"] == "cpu"
    assert [(item["height"], item["width"]) for item in result["sizes"]] == [(4, 5), (8, 8)]
    assert all(item["peak_memory_mb"] is not None for item in result["sizes"])

    monkeypatch.setattr(
        verify, "_torchscript_load", lambda path, device: FakeModule(lambda x: x[:, :1])
    )
    failed = verify._size_gate(Path("m.pt"), spec)
    assert failed["ok"] is False
    assert all("output shape" in item["error"] for item in failed["sizes"])

    def raise_forward(x):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: FakeModule(raise_forward))
    errored = verify._size_gate(Path("m.pt"), spec)
    assert errored["ok"] is False
    assert "RuntimeError: forward failed" in errored["sizes"][0]["error"]

    def broken_load(path, device):
        raise RuntimeError("load failed")

    monkeypatch.setattr(verify, "_torchscript_load", broken_load)
    load_failure = verify._size_gate(Path("m.pt"), spec)
    assert load_failure["ok"] is False
    assert load_failure["sizes"] == []
    assert "RuntimeError: load failed" in load_failure["error"]


def test_size_gate_reports_mps_peak_memory(monkeypatch):
    spec = spec_s()
    monkeypatch.setattr(verify, "_accelerator", lambda: "mps")
    monkeypatch.setattr(verify, "_size_shapes", lambda _spec: [(4, 5)])
    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: FakeModule(lambda x: x))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "empty_cache", lambda: None, raising=False)
    monkeypatch.setattr(
        torch.mps, "driver_allocated_memory", lambda: 256 * 1024 * 1024, raising=False
    )
    result = verify._size_gate(Path("m.pt"), spec)
    assert result["ok"] is True
    assert result["sizes"][0]["peak_memory_mb"] == pytest.approx(256.0)


def test_contract_gate_checks_shape_dtype_and_channel_rejection(monkeypatch):
    spec = spec_s()

    class Strict:
        def eval(self):
            return self

        def __call__(self, x):
            if x.shape[1] != spec.cin:
                raise ValueError("channel mismatch")
            return torch.zeros(1, spec.cout, x.shape[2], x.shape[3])

    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: Strict())
    result = verify._contract_gate(Path("m.pt"), spec)
    assert result["ok"] is True
    assert result["rejects_wrong_channels"] is True
    assert result["output_shape"] == [1, 3, 64, 64]

    class Lenient:
        def eval(self):
            return self

        def __call__(self, x):
            return torch.zeros(1, spec.cout, x.shape[2], x.shape[3])

    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: Lenient())
    result = verify._contract_gate(Path("m.pt"), spec)
    assert result["ok"] is False
    assert result["rejects_wrong_channels"] is False

    def broken(path, device):
        raise RuntimeError("load failed")

    monkeypatch.setattr(verify, "_torchscript_load", broken)
    result = verify._contract_gate(Path("m.pt"), spec)
    assert result["ok"] is False
    assert "RuntimeError: load failed" in result["error"]


def collect_events():
    events = []
    return events, events.append


def test_verify_emitters_format_success_skip_and_failure_events():
    events, reporter = collect_events()
    verify._emit_parity(
        {
            "ok": True,
            "crops": 20,
            "max_delta_crops": 1e-6,
            "full_shape": [16, 16],
            "max_delta_full": 2e-6,
        },
        reporter,
    )
    verify._emit_parity({"ok": False, "error": "bad parity"}, reporter)
    verify._emit_devices(
        {
            "cpu_fp32": {"ok": True, "device": "cpu"},
            "gpu_fp16": {
                "ok": True,
                "device": "mps",
                "max_delta_vs_fp32": 1e-3,
            },
            "gpu_fp32": {"skipped": True, "reason": "none"},
            "contract": {"ok": False, "error": "bad device"},
        },
        reporter,
    )
    verify._emit_sizes({"skipped": True, "reason": "by request"}, reporter)
    verify._emit_sizes(
        {
            "sizes": [
                {"ok": True, "width": 8, "height": 4, "time_s": 0.5, "peak_memory_mb": 12.34},
                {"ok": True, "width": 8, "height": 4, "time_s": 0.5, "peak_memory_mb": None},
                {"ok": False, "width": 8, "height": 4, "error": "oom"},
            ]
        },
        reporter,
    )
    verify._emit_contract({"ok": True, "cin": 3, "cout": 4}, reporter)
    verify._emit_contract({"ok": False, "error": "bad contract"}, reporter)
    assert all(isinstance(event, (LogEvent, ErrorEvent)) for event in events)
    messages = [event.message for event in events]
    assert any("parity 20 crops max delta 1.00e-06" in message for message in messages)
    assert any("parity gate failed: bad parity" in message for message in messages)
    assert any("cpu_fp32 cpu ok" in message for message in messages)
    assert any("gpu_fp16 mps ok delta 1.00e-03" in message for message in messages)
    assert any("gpu_fp32 skipped: none" in message for message in messages)
    assert any("contract failed: bad device" in message for message in messages)
    assert any("size matrix skipped: by request" in message for message in messages)
    assert any("size 8x4 0.500 s 12.3 MB ok" in message for message in messages)
    assert any("size 8x4 0.500 s n/a ok" in message for message in messages)
    assert any("size 8x4 failed: oom" in message for message in messages)
    assert any("contract cin 3 cout 4 batch 1 ok" in message for message in messages)
    assert any("contract gate failed: bad contract" in message for message in messages)


def test_emit_verify_result_reports_overall_pass_or_failure():
    events, reporter = collect_events()
    result = {
        "ok": True,
        "parity": {
            "ok": True,
            "crops": 20,
            "max_delta_crops": 0.0,
            "full_shape": [8, 8],
            "max_delta_full": 0.0,
        },
        "devices": {"cpu_fp32": {"ok": True, "device": "cpu"}},
        "sizes": {"skipped": True, "reason": "by request"},
        "contract": {"ok": True, "cin": 3, "cout": 3},
    }
    verify._emit_verify_result(result, reporter)
    assert isinstance(events[-1], LogEvent)
    assert events[-1].message == "all gates passed"
    events.clear()
    verify._emit_verify_result({**result, "ok": False}, reporter)
    assert isinstance(events[-1], ErrorEvent)
    assert events[-1].message == "verification failed"


def test_final_checkpoint_paths_resolves_and_validates(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    model = output / "model_epoch_00012_run_01.pt"
    model.write_bytes(b"pt")
    metadata = output / "checkpoint_epoch_00012_run_01.json"
    weights = output / "checkpoint_epoch_00012_run_01.safetensors"
    with pytest.raises(VerificationError, match="cannot parse epoch and suffix"):
        verify._final_checkpoint_paths(output, output / "model.pt")
    with pytest.raises(VerificationError, match="were not found"):
        verify._final_checkpoint_paths(output, model)
    metadata.write_text("{}")
    weights.write_bytes(b"w")
    assert verify._final_checkpoint_paths(output, model) == (metadata, weights)


def test_collect_verify_inputs_samples_deterministic_crops_and_full_frame():
    pair = SimpleNamespace(input_path=Path("input_a_in_0001.exr"))
    scan = SimpleNamespace(
        pairs=[pair, SimpleNamespace(input_path=Path("input_b_in_0001.exr"))],
        width=40,
        height=30,
        test_files=[Path("test_a_test_0001.exr")],
    )
    calls = []

    class Loader:
        def load_pair(self, pair_index, x, y, crop_size):
            calls.append((pair_index, x, y, crop_size))
            return np.full((crop_size, crop_size, 3), float(pair_index), np.float32), None

        def load_input_frame(self, path):
            calls.append(("full", path))
            return np.full((30, 40, 3), 0.5, np.float32)

    crops, full = verify._collect_verify_inputs(scan, Loader(), crop_size=10, seed=7, count=5)
    assert crops.shape == (5, 3, 10, 10)
    assert crops.dtype == np.float32
    assert full.shape == (3, 30, 40)
    assert [call[0] for call in calls[:5]] == [0, 1, 0, 1, 0]
    assert calls[-1] == ("full", Path("test_a_test_0001.exr"))

    again, _ = verify._collect_verify_inputs(scan, Loader(), crop_size=10, seed=7, count=5)
    assert np.array_equal(crops, again)
    no_tests = SimpleNamespace(pairs=[pair], width=10, height=10, test_files=[])
    calls.clear()
    verify._collect_verify_inputs(no_tests, Loader(), crop_size=10, seed=1, count=1)
    assert calls[0] == (0, 0, 0, 10)
    assert calls[-1] == ("full", pair.input_path)


def test_verify_command_writes_report_and_skips_size_matrix(tmp_path, monkeypatch, capsys):
    pt_path = tmp_path / "model.pt"
    metadata = tmp_path / "checkpoint.json"
    weights = tmp_path / "checkpoint.safetensors"
    crops = tmp_path / "crops.npz"
    for path in (pt_path, metadata, weights, crops):
        path.write_bytes(b"x")
    spec = spec_s()
    eager = torch.nn.Identity()
    scripted = torch.nn.Identity()
    monkeypatch.setattr(
        "exocat.training.checkpoint.load_weights_from_checkpoint",
        lambda metadata_path, weights_path: (eager, spec, {}),
    )
    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: scripted)
    monkeypatch.setattr(verify, "_parity_gate", lambda s, e, sp, c: {"ok": True})
    monkeypatch.setattr(
        verify,
        "_device_matrix",
        lambda path, sp: {"cpu_fp32": {"ok": True}, "gpu_fp32": {"skipped": True}},
    )
    monkeypatch.setattr(
        verify, "_size_gate", lambda path, sp: {"ok": True, "errors": [], "sizes": []}
    )
    monkeypatch.setattr(verify, "_contract_gate", lambda path, sp: {"ok": True})
    report = tmp_path / "report.json"
    args = SimpleNamespace(
        pt=str(pt_path),
        metadata=str(metadata),
        weights=str(weights),
        crops=str(crops),
        report=str(report),
        skip_size_matrix=True,
    )
    assert verify.verify_command(args) == 0
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["ok"] is True
    assert printed["model"] == {"size": "S", "cin": 3, "cout": 3, "residual": False}
    assert printed["sizes"] == {"skipped": True, "reason": "size matrix skipped by request"}
    assert json.loads(report.read_text()) == printed

    missing = SimpleNamespace(
        pt=str(tmp_path / "missing.pt"),
        metadata=str(metadata),
        weights=str(weights),
        crops=str(crops),
        report=None,
        skip_size_matrix=True,
    )
    with pytest.raises(VerificationError, match="missing verification input"):
        verify.verify_command(missing)


def test_verify_command_runs_size_gate_and_reports_overall_failure(tmp_path, monkeypatch, capsys):
    pt_path = tmp_path / "model.pt"
    metadata = tmp_path / "checkpoint.json"
    weights = tmp_path / "checkpoint.safetensors"
    crops = tmp_path / "crops.npz"
    for path in (pt_path, metadata, weights, crops):
        path.write_bytes(b"x")
    spec = spec_s()
    monkeypatch.setattr(
        "exocat.training.checkpoint.load_weights_from_checkpoint",
        lambda metadata_path, weights_path: (torch.nn.Identity(), spec, {}),
    )
    monkeypatch.setattr(verify, "_torchscript_load", lambda path, device: torch.nn.Identity())
    monkeypatch.setattr(verify, "_parity_gate", lambda s, e, sp, c: {"ok": True})
    monkeypatch.setattr(
        verify,
        "_device_matrix",
        lambda path, sp: {"cpu_fp32": {"ok": True}, "gpu_fp32": {"skipped": True}},
    )
    monkeypatch.setattr(verify, "_size_gate", lambda path, sp: {"ok": False, "sizes": []})
    monkeypatch.setattr(verify, "_contract_gate", lambda path, sp: {"ok": True})
    args = SimpleNamespace(
        pt=str(pt_path),
        metadata=str(metadata),
        weights=str(weights),
        crops=str(crops),
        report=None,
        skip_size_matrix=False,
    )
    assert verify.verify_command(args) == 0
    printed = json.loads(capsys.readouterr().out.strip())
    assert printed["ok"] is False


def test_verify_dataset_requires_model_and_matching_channels(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "shot01"
    output = dataset_dir / "output"
    output.mkdir(parents=True)
    settings = SimpleNamespace(crop_size=8, seed=1)
    record = SimpleNamespace(
        suffix="run_01",
        settings=settings,
        channels_in=["R", "G", "B"],
        channels_out=["R", "G", "B"],
    )
    monkeypatch.setattr(
        "exocat.config.newest_run_record",
        lambda output_dir, name: (record, output_dir / "run.json"),
    )
    monkeypatch.setattr(
        "exocat.training.checkpoint.final_model_path", lambda output_dir, suffix: None
    )
    with pytest.raises(ConfigError, match="no exported model found"):
        verify.verify_dataset("shot01", dataset_dir)

    model = output / "model_epoch_00001_run_01.pt"
    model.write_bytes(b"pt")
    (output / "checkpoint_epoch_00001_run_01.json").write_text("{}")
    (output / "checkpoint_epoch_00001_run_01.safetensors").write_bytes(b"w")
    monkeypatch.setattr(
        "exocat.training.checkpoint.final_model_path", lambda output_dir, suffix: model
    )
    scan = SimpleNamespace(channels_in=["R", "G", "B"], channels_out=["A"])
    monkeypatch.setattr("exocat.data.dataset.DatasetScan.scan", lambda *a, **k: scan)
    with pytest.raises(ConfigError, match="dataset channels differ"):
        verify.verify_dataset("shot01", dataset_dir)


def test_run_verify_cli_reports_missing_dataset_and_exceptions(tmp_path, monkeypatch):
    events, reporter = collect_events()
    assert verify.run_verify_cli("../bad", reporter=reporter, work_dir=tmp_path) == 1
    assert isinstance(events[-1], ErrorEvent)
    assert "not found in _work" in events[-1].message

    events.clear()
    assert verify.run_verify_cli("missing", reporter=reporter, work_dir=tmp_path) == 1
    assert isinstance(events[-1], ErrorEvent)

    dataset_dir = tmp_path / "shot01"
    dataset_dir.mkdir()
    events.clear()

    def raise_config(dataset, path):
        raise ConfigError("broken", hint="fix it")

    monkeypatch.setattr(verify, "verify_dataset", raise_config)
    assert verify.run_verify_cli("shot01", reporter=reporter, work_dir=tmp_path) == 1
    assert events[-1].message == "broken"
    assert events[-1].hint == "fix it"

    events.clear()
    monkeypatch.setattr(
        verify,
        "verify_dataset",
        lambda dataset, path: {
            "ok": False,
            "parity": {"ok": False, "error": "bad"},
            "devices": {},
            "sizes": {"skipped": True, "reason": "by request"},
            "contract": {"ok": True, "cin": 3, "cout": 3},
        },
    )
    assert verify.run_verify_cli("shot01", reporter=reporter, work_dir=tmp_path) == 1
    assert any(
        isinstance(event, ErrorEvent) and event.message == "verification failed" for event in events
    )

    events.clear()
    monkeypatch.setattr(
        verify,
        "verify_dataset",
        lambda dataset, path: {
            "ok": True,
            "parity": {
                "ok": True,
                "crops": 20,
                "max_delta_crops": 0.0,
                "full_shape": [8, 8],
                "max_delta_full": 0.0,
            },
            "devices": {},
            "sizes": {"skipped": True, "reason": "by request"},
            "contract": {"ok": True, "cin": 3, "cout": 3},
        },
    )
    assert verify.run_verify_cli("shot01", reporter=reporter, work_dir=tmp_path) == 0
    assert events[-1].message == "all gates passed"
