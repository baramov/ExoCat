"""Training losses: domain transforms, soft-Dice matte loss and perceptual loss."""

from __future__ import annotations

import collections
import math
import pickle
import zipfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from exocat.errors import ConfigError
from exocat.vgg import VGG_DIRNAME, VGG_WEIGHTS_FILENAME

L1_WEIGHT = 1.0
L2_WEIGHT = 0.0
PERCEPTUAL_WEIGHT = 0.1
PERCEPTUAL_LAYER_IDS = (3, 8, 15, 22)
VGG16_SOURCE = "https://download.pytorch.org/models/vgg16-397923af.pth"

FIXED_VIEW_B = 0.18
_FIXED_VIEW_SCALE = math.log1p(4.0 / FIXED_VIEW_B)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def symlog_torch(x: torch.Tensor, b: float) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x) / b)


def domain_transform(x: torch.Tensor, domain: str, b: float) -> torch.Tensor:
    if domain == "symlog":
        return symlog_torch(x, b)
    return x


def srgb_oetf(linear: torch.Tensor) -> torch.Tensor:
    clamped = torch.clamp(linear, 0.0, 1.0)
    low = 12.92 * clamped
    high = 1.055 * torch.pow(clamped.clamp(min=1e-8), 1.0 / 2.4) - 0.055
    return torch.where(clamped <= 0.0031308, low, high)


def view_transform_torch(x: torch.Tensor) -> torch.Tensor:
    mapped = symlog_torch(x, FIXED_VIEW_B) / _FIXED_VIEW_SCALE
    return srgb_oetf(mapped)


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    reduce_dims = (0, 2, 3)
    numerator = 2.0 * (pred * target).sum(dim=reduce_dims) + eps
    denominator = (pred * pred).sum(dim=reduce_dims) + (target * target).sum(dim=reduce_dims) + eps
    dice = numerator / denominator
    return 1.0 - dice.mean()


class _VGGFeatures(nn.Module):
    def __init__(self, features: nn.Module) -> None:
        super().__init__()
        children = list(features.children())
        self.slice1 = nn.Sequential(*children[:4])
        self.slice2 = nn.Sequential(*children[4:9])
        self.slice3 = nn.Sequential(*children[9:16])
        self.slice4 = nn.Sequential(*children[16:23])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        return (h1, h2, h3, h4)


_LEGACY_SAFE_GLOBALS: dict[tuple[str, str], Any] = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor"): torch._utils._rebuild_tensor,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
}


class _RestrictedLegacyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        allowed = _LEGACY_SAFE_GLOBALS.get((module, name))
        if allowed is None:
            raise pickle.UnpicklingError(f"unsupported object in weights file: {module}.{name}")
        return allowed


class _RestrictedLegacyPickle:
    Unpickler = _RestrictedLegacyUnpickler
    load = staticmethod(pickle.load)


def _load_weights_payload(weights_path: str) -> Any:
    # The official torchvision VGG16 file uses the pre-1.6 pickle format, which
    # weights_only=True rejects; a restricted unpickler keeps legacy loading safe.
    if zipfile.is_zipfile(weights_path):
        return torch.load(weights_path, map_location="cpu", weights_only=True)
    return torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False,
        pickle_module=_RestrictedLegacyPickle,
        encoding="utf-8",
    )


def load_vgg16_features(weights_path: str) -> nn.Module:
    if not weights_path or not Path(weights_path).is_file():
        raise ConfigError(
            f"VGG16 weights file not found: {weights_path!r}",
            hint=(
                f"put {VGG_WEIGHTS_FILENAME} into the {VGG_DIRNAME} folder in the program folder; "
                "automatic download is disabled"
            ),
        )
    try:
        import torchvision
    except ImportError as exc:  # pragma: no cover - torchvision is a project dependency
        raise ConfigError("torchvision is required for perceptual loss") from exc
    try:
        payload = _load_weights_payload(weights_path)
    except Exception as exc:
        raise ConfigError(f"cannot load VGG16 weights from {weights_path}: {exc}") from exc
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise ConfigError(f"VGG16 weights file {weights_path} does not contain a state dict")
    clean = {
        (key[7:] if key.startswith("module.") else key): value for key, value in payload.items()
    }
    features_state = {
        key[len("features.") :]: value
        for key, value in clean.items()
        if key.startswith("features.")
    }
    if not features_state:
        features_state = clean
    if "0.weight" not in features_state or "0.bias" not in features_state:
        raise ConfigError(f"VGG16 weights file {weights_path} has no features.0 weights")
    if tuple(features_state["0.weight"].shape) != (64, 3, 3, 3):
        raise ConfigError(f"VGG16 weights file {weights_path} has unexpected conv1_1 shape")
    model = torchvision.models.vgg16(weights=None)
    model.features.load_state_dict(features_state, strict=False)
    return _VGGFeatures(model.features)


class PerceptualLoss(nn.Module):
    def __init__(
        self,
        weights_path: str,
        device: str | torch.device,
        features: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.features = features if features is not None else load_vgg16_features(weights_path)
        self.features = self.features.to(device).eval()
        for parameter in self.features.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

    @staticmethod
    def _to_three(x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        if channels == 0:
            raise ValueError("perceptual loss needs at least one colour channel")
        if channels >= 3:
            return x[:, :3]
        repeats = (3 + channels - 1) // channels
        return x.repeat(1, repeats, 1, 1)[:, :3]

    def forward(self, pred_colour: torch.Tensor, target_colour: torch.Tensor) -> torch.Tensor:
        pred_rgb = self._to_three(pred_colour)
        target_rgb = self._to_three(target_colour)
        pred_view = view_transform_torch(pred_rgb)
        target_view = view_transform_torch(target_rgb)
        pred_norm = (pred_view - self.mean) / self.std
        target_norm = (target_view - self.mean) / self.std
        pred_features = self.features(pred_norm)
        target_features = self.features(target_norm)
        if isinstance(pred_features, torch.Tensor):
            pred_features = (pred_features,)
            target_features = (target_features,)
        total = pred_features[0].new_zeros(())
        for pred_feature, target_feature in zip(pred_features, target_features, strict=True):
            total = total + F.l1_loss(pred_feature, target_feature)
        return total / float(len(pred_features))


class LossComputer:
    def __init__(
        self,
        *,
        domain: str = "symlog",
        symlog_b: float = 0.18,
        matte_mask_out: list[bool],
        colour_mask_out: list[bool] | None = None,
        perceptual: PerceptualLoss | None = None,
    ) -> None:
        self.domain = domain
        self.symlog_b = symlog_b
        self.matte_mask = torch.tensor(matte_mask_out, dtype=torch.bool)
        self.matte_indices = [i for i, flag in enumerate(matte_mask_out) if flag]
        if colour_mask_out is None:
            colour_mask_out = [not flag for flag in matte_mask_out]
        self.colour_indices = [i for i, flag in enumerate(colour_mask_out) if flag]
        self.perceptual = perceptual

    def _domain_pair(
        self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.matte_indices:
            return (
                domain_transform(pred_norm, self.domain, self.symlog_b),
                domain_transform(target_norm, self.domain, self.symlog_b),
            )
        matte = self.matte_mask.to(pred_norm.device).view(1, -1, 1, 1)
        pred_domain = torch.where(
            matte, pred_norm, domain_transform(pred_norm, self.domain, self.symlog_b)
        )
        target_domain = torch.where(
            matte, target_norm, domain_transform(target_norm, self.domain, self.symlog_b)
        )
        return pred_domain, target_domain

    def _dice(self, pred_norm: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
        if not self.matte_indices:
            return pred_norm.new_zeros(())
        indices = torch.tensor(self.matte_indices, device=pred_norm.device)
        return soft_dice_loss(
            torch.index_select(pred_norm, 1, indices),
            torch.index_select(target_norm, 1, indices),
        )

    def _perceptual(
        self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    ) -> torch.Tensor | None:
        if self.perceptual is None:
            return None
        index_tensor = torch.tensor(self.colour_indices, device=pred_norm.device)
        pred_colour = torch.index_select(pred_norm, 1, index_tensor)
        target_colour = torch.index_select(target_norm, 1, index_tensor)
        return self.perceptual(pred_colour, target_colour)

    def compute_loss(self, pred_norm: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
        pred_domain, target_domain = self._domain_pair(pred_norm, target_norm)
        diff = pred_domain - target_domain
        total = L1_WEIGHT * diff.abs().mean()
        if L2_WEIGHT:
            total = total + L2_WEIGHT * (diff * diff).mean()
        if self.matte_indices:
            total = total + self._dice(pred_norm, target_norm)
        perceptual_value = self._perceptual(pred_norm, target_norm)
        if perceptual_value is not None:
            total = total + PERCEPTUAL_WEIGHT * perceptual_value
        return total

    def compute(
        self, pred_norm: torch.Tensor, target_norm: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_domain, target_domain = self._domain_pair(pred_norm, target_norm)
        diff = pred_domain - target_domain
        l1 = diff.abs().mean()
        l2 = (diff * diff).mean()
        dice = self._dice(pred_norm, target_norm)
        total = L1_WEIGHT * l1 + L2_WEIGHT * l2 + dice
        parts = {
            "l1": float(l1.detach().item()),
            "l2": float(l2.detach().item()),
            "dice": float(dice.detach().item()),
            "perceptual": 0.0,
        }
        perceptual_value = self._perceptual(pred_norm, target_norm)
        if perceptual_value is not None:
            total = total + PERCEPTUAL_WEIGHT * perceptual_value
            parts["perceptual"] = float(perceptual_value.detach().item())
        return total, parts
