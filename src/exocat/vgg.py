"""VGG16 perceptual-loss weights discovery in the shipped vgg folder."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from exocat.config import Settings

VGG_DIRNAME = "vgg"
VGG_WEIGHTS_FILENAME = "vgg16-397923af.pth"


def default_weights_path(root: Path | None = None) -> Path:
    base = Path.cwd() if root is None else root
    return base / VGG_DIRNAME / VGG_WEIGHTS_FILENAME


def resolve_weights_path(settings: Settings, root: Path | None = None) -> Path:
    if settings.perceptual_weights:
        return Path(settings.perceptual_weights)
    return default_weights_path(root)


def weights_available(settings: Settings, root: Path | None = None) -> bool:
    return resolve_weights_path(settings, root).is_file()


def apply_perceptual_fallback(
    settings: Settings, root: Path | None = None
) -> tuple[Settings, str | None]:
    if not settings.perceptual_loss:
        return settings, None
    path = resolve_weights_path(settings, root)
    if path.is_file():
        return settings, None
    expected = default_weights_path(root)
    message = (
        f"perceptual loss disabled: weights not found at {path}; "
        f"put {VGG_WEIGHTS_FILENAME} into {expected.parent}"
    )
    return replace(settings, perceptual_loss=False), message
