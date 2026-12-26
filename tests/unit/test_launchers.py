import os
import stat
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def make_fake_uv(fake_root: Path) -> None:
    script = """#!/bin/sh
{
  printf 'CMD|%s|%s|%s|%s|%s|%s' "$(pwd)" "${UV_PROJECT_ENVIRONMENT:-}" "${UV_CACHE_DIR:-}" "${UV_PYTHON_INSTALL_DIR:-}" "${UV_PYTHON_PREFERENCE:-}" "$*"
  printf '\\n'
} >> "$FAKE_UV_LOG"
exit "${FAKE_UV_EXIT:-0}"
"""
    write_executable(fake_root / "runtime" / "uv" / "uv", script)


def make_fake_uname(fake_root: Path, os_name: str, arch: str) -> Path:
    bindir = fake_root / "fakebin"
    script = f"""#!/bin/sh
case "$1" in
  -s) echo "{os_name}" ;;
  -m) echo "{arch}" ;;
  *) echo "{os_name}" ;;
esac
"""
    write_executable(bindir / "uname", script)
    return bindir


def copy_launcher(tmp_path: Path, name: str, *, with_uv: bool = True) -> tuple[Path, Path]:
    launcher = tmp_path / name
    launcher.write_text((ROOT / name).read_text())
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    if with_uv:
        make_fake_uv(tmp_path)
    (tmp_path / "envs" / "export-torch2.7.1").mkdir(parents=True, exist_ok=True)
    return launcher, tmp_path / "log.txt"


def parse_log(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split("|", 1)
        head = fields[0].split("|")
        if len(head) < 6:
            parts = fields[0].split("|")
            rows.append(parts)
        else:
            rows.append(parts)
    return rows


@pytest.mark.parametrize(
    ("name", "os_name", "arch"),
    [
        ("run-macos.command", "Darwin", "arm64"),
        ("run-linux.sh", "Linux", "x86_64"),
    ],
)
def test_posix_launcher_setup_sync_and_environment(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    bindir = make_fake_uname(tmp_path, os_name, arch)
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    env["FAKE_UV_LOG"] = str(log)
    completed = subprocess.run(
        ["/bin/sh", str(launcher), "--setup"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "exocat environment ready" in completed.stdout
    assert (tmp_path / "_work").is_dir()
    lines = log.read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith(f"CMD|{tmp_path}|")
    assert "|python install 3.13 --no-bin --no-registry" in lines[0]
    assert lines[1].startswith(f"CMD|{tmp_path}")
    assert "|sync --frozen --no-dev" in lines[1]
    assert f"|{tmp_path / 'runtime' / 'main'}|" in lines[1]
    assert f"|{tmp_path / 'runtime' / 'cache'}|" in lines[1]
    assert f"|{tmp_path / 'runtime' / 'python'}|" in lines[1]
    assert lines[2].startswith(f"CMD|{tmp_path / 'envs' / 'export-torch2.7.1'}")
    assert f"|{tmp_path / 'runtime' / 'export'}|" in lines[2]
    assert "|sync --frozen --no-dev" in lines[2]


@pytest.mark.parametrize(
    ("name", "os_name", "arch"),
    [
        ("run-macos.command", "Darwin", "arm64"),
        ("run-linux.sh", "Linux", "x86_64"),
    ],
)
def test_posix_launcher_passes_arguments_and_offline(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    bindir = make_fake_uname(tmp_path, os_name, arch)
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    env["FAKE_UV_LOG"] = str(log)
    completed = subprocess.run(
        ["/bin/sh", str(launcher), "--offline", "train", "--only", "shot01"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = log.read_text().splitlines()
    assert all("--offline" in line for line in lines)
    last = lines[-1]
    assert "|run --no-sync --offline --project " in last
    assert last.endswith("exocat train --only shot01")
    assert f"|{tmp_path / 'runtime' / 'main'}|" in last


@pytest.mark.parametrize(
    ("name", "os_name", "arch"),
    [
        ("run-macos.command", "Darwin", "arm64"),
        ("run-linux.sh", "Linux", "x86_64"),
    ],
)
def test_posix_launcher_check(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    (tmp_path / "_work").mkdir()
    bindir = make_fake_uname(tmp_path, os_name, arch)
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    env["FAKE_UV_LOG"] = str(log)
    completed = subprocess.run(
        ["/bin/sh", str(launcher), "--check"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "exocat environment ok" in completed.stdout
    text = log.read_text()
    assert text.count("sync --check --frozen --no-dev") == 2
    assert "import exocat, torch, OpenImageIO" in text
    assert "torch.__version__" in text


def test_launcher_offline_missing_uv_fails_clearly(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command", with_uv=False)
    bindir = make_fake_uname(tmp_path, "Darwin", "arm64")
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    completed = subprocess.run(
        ["/bin/sh", str(launcher), "--offline", "--setup"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "offline mode: uv is not installed in runtime/uv" in completed.stderr
    assert not (tmp_path / "runtime" / "uv" / "uv").exists()


def test_launcher_check_missing_uv_fails(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command", with_uv=False)
    bindir = make_fake_uname(tmp_path, "Darwin", "arm64")
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    completed = subprocess.run(
        ["/bin/sh", str(launcher), "--check"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "check failed: uv is not installed" in completed.stderr


def test_macos_launcher_rejects_intel(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    bindir = make_fake_uname(tmp_path, "Darwin", "x86_64")
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    completed = subprocess.run(
        ["/bin/sh", str(launcher), "--setup"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "Apple Silicon" in completed.stderr
    assert not log.exists()


def test_windows_launcher_contains_required_steps_and_no_nuke_references():
    text = (ROOT / "run-windows.bat").read_text()
    for token in (
        "uv.exe",
        "python install 3.13 --no-bin --no-registry",
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "UV_PROJECT_ENVIRONMENT",
        "--setup",
        "--check",
        "--offline",
        "envs\\export-torch2.7.1",
        "exocat",
    ):
        assert token in text
    assert "nuke" not in text.lower()


def test_launchers_are_executable_and_have_no_nuke_references():
    for name in ("run-macos.command", "run-linux.sh"):
        path = ROOT / name
        assert os.access(path, os.X_OK), name
        assert "nuke" not in path.read_text().lower()
    bat = (ROOT / "run-windows.bat").read_text()
    assert "nuke" not in bat.lower()


def test_gitignore_covers_runtime_and_service_folders():
    lines = (ROOT / ".gitignore").read_text().splitlines()
    assert "runtime/" in lines
    assert "_*/" in lines
