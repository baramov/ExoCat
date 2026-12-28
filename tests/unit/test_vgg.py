from pathlib import Path

import pytest

from exocat import vgg
from exocat.config import Settings

pytestmark = pytest.mark.unit


def test_default_weights_path_is_only_the_vgg_folder(tmp_path):
    assert vgg.default_weights_path(tmp_path) == Path(tmp_path / "vgg" / "vgg16-397923af.pth")


def test_default_weights_path_uses_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert vgg.default_weights_path() == tmp_path / "vgg" / "vgg16-397923af.pth"


def test_weights_available_checks_shipped_vgg_folder_only(tmp_path):
    settings = Settings(perceptual_loss=True)
    assert not vgg.weights_available(settings, tmp_path)
    (tmp_path / "vgg16-397923af.pth").write_bytes(b"")
    assert not vgg.weights_available(settings, tmp_path)
    (tmp_path / "vgg").mkdir()
    (tmp_path / "vgg" / "vgg16-397923af.pth").write_bytes(b"")
    assert vgg.weights_available(settings, tmp_path)


def test_explicit_path_overrides_vgg_folder(tmp_path):
    explicit = tmp_path / "custom.pth"
    explicit.write_bytes(b"")
    settings = Settings(perceptual_loss=True, perceptual_weights=str(explicit))
    assert vgg.resolve_weights_path(settings, tmp_path) == explicit
    assert vgg.weights_available(settings, tmp_path)


def test_perceptual_fallback_disables_loss_and_reports_expected_folder(tmp_path):
    settings = Settings(perceptual_loss=True)
    effective, warning = vgg.apply_perceptual_fallback(settings, tmp_path)
    assert effective.perceptual_loss is False
    assert warning is not None
    assert str(tmp_path / "vgg") in warning
    assert "vgg16-397923af.pth" in warning


def test_perceptual_fallback_keeps_loss_when_weights_exist(tmp_path):
    (tmp_path / "vgg").mkdir()
    (tmp_path / "vgg" / "vgg16-397923af.pth").write_bytes(b"")
    settings = Settings(perceptual_loss=True)
    effective, warning = vgg.apply_perceptual_fallback(settings, tmp_path)
    assert effective == settings
    assert warning is None


def test_perceptual_fallback_is_noop_when_disabled(tmp_path):
    settings = Settings(perceptual_loss=False)
    effective, warning = vgg.apply_perceptual_fallback(settings, tmp_path)
    assert effective == settings
    assert warning is None
