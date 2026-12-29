import os
import pty
import re
import select
import stat
import subprocess
import time
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
POSIX_LAUNCHERS = [
    ("run-macos.command", "Darwin", "arm64"),
    ("run-linux.sh", "Linux", "x86_64"),
]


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
case " $* " in
  *" sync --check "*) [ -f "$FAKE_UV_STATE" ] || exit 1 ;;
  " python install "*) : > "$FAKE_UV_STATE" ;;
  *" sync --frozen "*) : > "$FAKE_UV_STATE" ;;
esac
exit "${FAKE_UV_EXIT:-0}"
"""
    write_executable(fake_root / "runtime" / "uv" / "uv", script)


def make_fake_binaries(fake_root: Path, os_name: str, arch: str) -> Path:
    bindir = fake_root / "fakebin"
    uname = f"""#!/bin/sh
case "$1" in
  -s) echo "{os_name}" ;;
  -m) echo "{arch}" ;;
  *) echo "{os_name}" ;;
esac
"""
    write_executable(bindir / "uname", uname)
    df = """#!/bin/sh
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "fake 100000000 0 ${FAKE_DF_AVAIL_KB:-100000000} 1% /"
"""
    write_executable(bindir / "df", df)
    return bindir


def copy_launcher(tmp_path: Path, name: str, *, with_uv: bool = True) -> tuple[Path, Path]:
    launcher = tmp_path / name
    launcher.write_text((ROOT / name).read_text())
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    if with_uv:
        make_fake_uv(tmp_path)
    (tmp_path / "envs" / "export-torch2.7.1").mkdir(parents=True, exist_ok=True)
    return launcher, tmp_path / "log.txt"


def launcher_env(
    tmp_path: Path, os_name: str, arch: str, *, avail_kb: int = 100_000_000
) -> dict[str, str]:
    bindir = make_fake_binaries(tmp_path, os_name, arch)
    env = os.environ.copy()
    env["PATH"] = f"{bindir}:{env['PATH']}"
    env["FAKE_UV_LOG"] = str(tmp_path / "log.txt")
    env["FAKE_UV_STATE"] = str(tmp_path / "uv-installed")
    env["FAKE_DF_AVAIL_KB"] = str(avail_kb)
    return env


def mark_installed(tmp_path: Path) -> None:
    (tmp_path / "uv-installed").write_text("ok")


def run_launcher(
    launcher: Path, args: list[str], env: dict[str, str], input_text: str | None = None
):
    return subprocess.run(
        ["/bin/sh", str(launcher), *args],
        cwd=launcher.parent,
        env=env,
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )


def read_pty(master: int, timeout: float) -> bytes:
    ready, _, _ = select.select([master], [], [], timeout)
    if not ready:
        return b""
    try:
        return os.read(master, 4096)
    except OSError:
        return b""


def drain_pty(master: int) -> bytes:
    chunks = []
    while chunk := read_pty(master, 0):
        chunks.append(chunk)
    return b"".join(chunks)


def run_interactive(
    launcher: Path,
    args: list[str],
    env: dict[str, str],
    keys: bytes | None,
    *,
    marker: bytes = b"Install now? [Y/N] ",
    timeout: float = 15.0,
):
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        ["/bin/sh", str(launcher), *args],
        cwd=launcher.parent,
        env=env,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
        start_new_session=True,
    )
    os.close(slave)
    output = b""
    sent = keys is None
    deadline = time.time() + timeout
    try:
        while proc.poll() is None:
            if time.time() > deadline:
                proc.kill()
                proc.wait()
                raise AssertionError(f"launcher timed out; output so far: {output!r}")
            chunk = read_pty(master, 0.05)
            if not chunk:
                continue
            output += chunk
            if not sent and marker in output:
                time.sleep(0.15)
                os.write(master, keys)
                sent = True
        output += drain_pty(master)
    finally:
        os.close(master)
    return proc.returncode, output.decode(errors="replace")


def log_lines(log: Path) -> list[str]:
    return log.read_text().splitlines()


@pytest.mark.parametrize(("name", "os_name", "arch"), POSIX_LAUNCHERS)
def test_posix_launcher_setup_installs_checks_and_cleans_cache(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    env = launcher_env(tmp_path, os_name, arch)
    completed = run_launcher(launcher, ["--setup"], env)
    assert completed.returncode == 0, completed.stderr
    assert "exocat environment ready" in completed.stdout
    assert "Install now?" not in completed.stdout
    assert (tmp_path / "_work").is_dir()
    lines = log_lines(log)
    assert len(lines) == 9
    assert "|sync --check --frozen --no-dev" in lines[0]
    assert lines[1].startswith(f"CMD|{tmp_path}|")
    assert "|python install 3.13 --no-bin --no-registry" in lines[1]
    assert lines[2].startswith(f"CMD|{tmp_path}")
    assert "|sync --frozen --no-dev" in lines[2]
    assert f"|{tmp_path / 'runtime' / 'main'}|" in lines[2]
    assert f"|{tmp_path / 'runtime' / 'cache'}|" in lines[2]
    assert f"|{tmp_path / 'runtime' / 'python'}|" in lines[2]
    assert lines[3].startswith(f"CMD|{tmp_path / 'envs' / 'export-torch2.7.1'}")
    assert f"|{tmp_path / 'runtime' / 'export'}|" in lines[3]
    assert "|sync --frozen --no-dev" in lines[3]
    assert "|sync --check --frozen --no-dev" in lines[4]
    assert "|sync --check --frozen --no-dev" in lines[5]
    assert "import exocat, torch, OpenImageIO" in lines[6]
    assert "torch.__version__" in lines[7]
    assert lines[8].endswith("|cache clean")


@pytest.mark.parametrize(("name", "os_name", "arch"), POSIX_LAUNCHERS)
def test_posix_launcher_ready_environment_skips_install_and_prompt(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    mark_installed(tmp_path)
    env = launcher_env(tmp_path, os_name, arch)
    completed = run_launcher(launcher, ["train", "--only", "shot01"], env)
    assert completed.returncode == 0, completed.stderr
    assert "Install now?" not in completed.stdout
    assert "will be installed" not in completed.stdout
    assert (tmp_path / "_work").is_dir()
    lines = log_lines(log)
    assert len(lines) == 5
    assert lines[0].count("sync --check --frozen --no-dev") == 1
    assert lines[1].count("sync --check --frozen --no-dev") == 1
    assert "import exocat, torch, OpenImageIO" in lines[2]
    assert "torch.__version__" in lines[3]
    assert lines[4].startswith(f"CMD|{tmp_path}|{tmp_path / 'runtime' / 'main'}|")
    assert "|run --no-sync --project " in lines[4]
    assert lines[4].endswith("exocat train --only shot01")
    text = log.read_text()
    assert "python install" not in text
    assert "sync --frozen --no-dev" not in text.replace("sync --check --frozen --no-dev", "")
    assert "cache clean" not in text


@pytest.mark.parametrize(("name", "os_name", "arch"), POSIX_LAUNCHERS)
def test_posix_launcher_passes_arguments_and_offline(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    mark_installed(tmp_path)
    env = launcher_env(tmp_path, os_name, arch)
    completed = run_launcher(launcher, ["--offline", "train", "--only", "shot01"], env)
    assert completed.returncode == 0, completed.stderr
    lines = log_lines(log)
    assert all("--offline" in line for line in lines)
    last = lines[-1]
    assert "|run --no-sync --offline --project " in last
    assert last.endswith("exocat train --only shot01")
    assert f"|{tmp_path / 'runtime' / 'main'}|" in last


@pytest.mark.parametrize(("name", "os_name", "arch"), POSIX_LAUNCHERS)
def test_posix_launcher_check(tmp_path, name, os_name, arch):
    launcher, log = copy_launcher(tmp_path, name)
    mark_installed(tmp_path)
    (tmp_path / "_work").mkdir()
    env = launcher_env(tmp_path, os_name, arch)
    completed = run_launcher(launcher, ["--check"], env)
    assert completed.returncode == 0, completed.stderr
    assert "exocat environment ok" in completed.stdout
    text = log.read_text()
    assert text.count("sync --check --frozen --no-dev") == 2
    assert "import exocat, torch, OpenImageIO" in text
    assert "torch.__version__" in text


def test_launcher_offline_missing_uv_fails_clearly(tmp_path):
    launcher, _ = copy_launcher(tmp_path, "run-macos.command", with_uv=False)
    env = launcher_env(tmp_path, "Darwin", "arm64")
    completed = run_launcher(launcher, ["--offline", "--setup"], env)
    assert completed.returncode == 1
    assert "offline mode: uv is not installed in runtime/uv" in completed.stderr
    assert not (tmp_path / "runtime" / "uv" / "uv").exists()


def test_launcher_check_missing_uv_fails(tmp_path):
    launcher, _ = copy_launcher(tmp_path, "run-macos.command", with_uv=False)
    env = launcher_env(tmp_path, "Darwin", "arm64")
    completed = run_launcher(launcher, ["--check"], env)
    assert completed.returncode == 1
    assert "check failed: uv is not installed" in completed.stderr


def test_macos_launcher_rejects_intel(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "x86_64")
    completed = run_launcher(launcher, ["--setup"], env)
    assert completed.returncode == 1
    assert "Apple Silicon" in completed.stderr
    assert not log.exists()


def test_posix_launcher_non_interactive_requires_consent_flag(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "arm64")
    completed = run_launcher(launcher, [], env, input_text="y\n")
    assert completed.returncode == 1
    assert "ExoCat runtime environment is not installed." in completed.stderr
    assert "--setup" in completed.stderr
    assert "--yes" in completed.stderr
    assert "Install now?" not in completed.stdout
    text = log.read_text()
    assert "python install" not in text
    assert "cache clean" not in text


def test_posix_launcher_yes_installs_without_prompt(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "arm64")
    completed = run_launcher(launcher, ["--yes", "train"], env)
    assert completed.returncode == 0, completed.stderr
    assert "Install now?" not in completed.stdout
    text = log.read_text()
    assert "|python install 3.13 --no-bin --no-registry" in text
    assert text.count("|sync --frozen --no-dev") == 2
    assert "|cache clean" in text
    assert log_lines(log)[-1].endswith("exocat train")
    assert (tmp_path / "_work").is_dir()


@pytest.mark.parametrize("keys", [b"n", b"N", b"\xd1\x82"])
def test_posix_interactive_cancel_does_not_install(tmp_path, keys):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "arm64")
    code, output = run_interactive(launcher, [], env, keys)
    assert code == 0
    assert "ExoCat runtime environment will be installed or repaired." in output
    assert "Download:         at most ~0.4 GB" in output
    assert "Disk space:       ~3 GB" in output
    assert "Free space:       ~" in output
    assert "Installation cancelled. ExoCat was not started." in output
    assert "--setup" in output
    text = log.read_text()
    assert "python install" not in text
    assert "cache clean" not in text
    assert not (tmp_path / "_work").exists()


@pytest.mark.parametrize("keys", [b"y", b"Y", b"\xd0\xbd", b"\r"])
def test_posix_interactive_accept_installs_and_launches(tmp_path, keys):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "arm64")
    code, output = run_interactive(launcher, [], env, keys)
    assert code == 0, output
    assert "Install now? [Y/N]" in output
    text = log.read_text()
    assert "|python install 3.13 --no-bin --no-registry" in text
    assert "|cache clean" in text
    assert log_lines(log)[-1].endswith("exocat")
    assert (tmp_path / "_work").is_dir()


def test_posix_interactive_ignores_other_keys_until_decision(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "arm64")
    code, output = run_interactive(launcher, [], env, b"xqy")
    assert code == 0, output
    assert "|cache clean" in log.read_text()


def test_posix_first_run_wording_without_runtime(tmp_path):
    launcher, _ = copy_launcher(tmp_path, "run-macos.command", with_uv=False)
    env = launcher_env(tmp_path, "Darwin", "arm64")
    code, output = run_interactive(launcher, [], env, b"n")
    assert code == 0
    assert "ExoCat runtime environment will be installed." in output
    assert "will be installed or repaired" not in output
    assert "Download:         ~0.4 GB" in output
    assert "Installation cancelled" in output
    assert not (tmp_path / "runtime").exists()


def test_posix_interactive_insufficient_space_refuses_before_prompt(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-macos.command")
    env = launcher_env(tmp_path, "Darwin", "arm64", avail_kb=1048576)
    code, output = run_interactive(launcher, [], env, None)
    assert code == 1
    assert "Install now?" not in output
    assert "Not enough free disk space for the ExoCat runtime environment." in output
    assert "Required:         ~3 GB" in output
    assert "Free space:       ~1.0 GB" in output
    assert "python install" not in log.read_text()


@pytest.mark.parametrize("flag", ["--setup", "--yes"])
def test_posix_flags_refuse_when_space_is_insufficient(tmp_path, flag):
    launcher, log = copy_launcher(tmp_path, "run-linux.sh")
    env = launcher_env(tmp_path, "Linux", "x86_64", avail_kb=5 * 1024 * 1024)
    completed = run_launcher(launcher, [flag], env)
    assert completed.returncode == 1
    assert "Not enough free disk space" in completed.stderr
    assert "Required:         ~25 GB" in completed.stderr
    assert "Free space:       ~5.0 GB" in completed.stderr
    assert "python install" not in log.read_text()


def test_posix_linux_arm64_uses_arm64_size_constants(tmp_path):
    launcher, log = copy_launcher(tmp_path, "run-linux.sh")
    env = launcher_env(tmp_path, "Linux", "aarch64")
    code, output = run_interactive(launcher, [], env, b"n")
    assert code == 0
    assert "Download:         at most ~3.6 GB" in output
    assert "Disk space:       ~15 GB" in output
    assert "cache clean" not in log.read_text()


def _wheel_matches(url: str, platform: str) -> bool:
    name = url.rsplit("/", 1)[-1]
    if name.endswith("-none-any.whl"):
        return True
    if platform == "mac-arm64":
        return "macosx" in name and ("arm64" in name or "universal2" in name)
    if platform == "linux-x64":
        return "manylinux" in name and "x86_64" in name
    if platform == "linux-arm64":
        return "manylinux" in name and "aarch64" in name
    if platform == "win-x64":
        return "win_amd64" in name
    return False


def lock_download_bytes(platform: str) -> int:
    total = 0
    for lock in (ROOT / "uv.lock", ROOT / "envs" / "export-torch2.7.1" / "uv.lock"):
        data = tomllib.loads(lock.read_text())
        for package in data["package"]:
            wheels = [w for w in package.get("wheels", []) if "size" in w]
            picked = next((w for w in wheels if _wheel_matches(w["url"], platform)), None)
            if picked is not None:
                total += picked["size"]
    return total


def expected_download_mb(platform: str) -> int:
    overhead = 70_000_000
    step = 100_000_000
    raw = lock_download_bytes(platform) + overhead
    return ((raw + step - 1) // step) * 100


def parse_int_constants(text: str, name: str) -> list[int]:
    return [int(value) for value in re.findall(rf"^\s*{name}=(\d+)\s*$", text, flags=re.MULTILINE)]


@pytest.mark.parametrize(
    ("name", "platforms"),
    [
        ("run-macos.command", ["mac-arm64"]),
        ("run-linux.sh", ["linux-x64", "linux-arm64"]),
    ],
)
def test_launcher_size_constants_match_lock_files(name, platforms):
    text = (ROOT / name).read_text()
    downloads = parse_int_constants(text, "DOWNLOAD_SIZE_MB")
    disks = parse_int_constants(text, "DISK_SPACE_GB")
    expected_downloads = [expected_download_mb(platform) for platform in platforms]
    assert sorted(downloads) == sorted(expected_downloads)
    assert len(disks) == len(downloads)
    for download_mb, disk_gb in zip(expected_downloads, disks, strict=True):
        assert disk_gb * 1000 >= download_mb
        assert disk_gb >= 2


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
        "--yes",
        "cache clean",
        "ReadKey",
        "IsInputRedirected",
        "Not enough free disk space",
        "will be installed",
        "download cache",
        "DOWNLOAD_SIZE_MB=600",
        "DISK_SPACE_GB=4",
        "envs\\export-torch2.7.1",
        "exocat",
    ):
        assert token in text
    assert "nuke" not in text.lower()


def test_windows_launcher_size_constants_match_lock_files():
    text = (ROOT / "run-windows.bat").read_text()
    download = int(re.search(r'set "DOWNLOAD_SIZE_MB=(\d+)"', text).group(1))
    assert download == expected_download_mb("win-x64")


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
