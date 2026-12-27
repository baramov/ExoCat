"""TorchScript-ready inference wrapper: normalisation, padding, U-Net, residual."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from exocat.models.sizes import SIZES
from exocat.models.unet import UNetL, UNetM, UNetS


class ExoCatModelS(nn.Module):
    def __init__(
        self,
        cin: int,
        cout: int,
        norm_in: list[float],
        norm_out: list[float],
        residual: bool,
        residual_map: list[int],
    ) -> None:
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.frame_multiple = SIZES["S"].frame_multiple
        self.depth = SIZES["S"].levels
        self.residual = 1 if residual else 0
        self.register_buffer(
            "norm_in", torch.tensor(norm_in, dtype=torch.float32).view(1, cin, 1, 1)
        )
        self.register_buffer(
            "norm_out", torch.tensor(norm_out, dtype=torch.float32).view(1, cout, 1, 1)
        )
        mapping = residual_map if residual_map else list(range(cout))
        self.register_buffer("residual_map", torch.tensor(mapping, dtype=torch.int64))
        self.unet = UNetS(cin, cout)

    def forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("ExoCat expects a 4D NCHW tensor")
        if x.shape[1] != self.cin:
            raise ValueError("ExoCat input channel count mismatch")
        height = x.shape[2]
        width = x.shape[3]
        multiple = self.frame_multiple
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        normalised = x * self.norm_in
        padded = F.pad(normalised, (0, pad_w, 0, pad_h), mode="replicate")
        y = self.unet(padded)
        y = y[:, :, :height, :width]
        if self.residual == 1:
            indices = self.residual_map.to(torch.long)
            y = y + torch.index_select(normalised, 1, indices)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.forward_norm(x)
        y = y / self.norm_out
        return y.to(x.dtype)


class ExoCatModelM(nn.Module):
    def __init__(
        self,
        cin: int,
        cout: int,
        norm_in: list[float],
        norm_out: list[float],
        residual: bool,
        residual_map: list[int],
    ) -> None:
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.frame_multiple = SIZES["M"].frame_multiple
        self.depth = SIZES["M"].levels
        self.residual = 1 if residual else 0
        self.register_buffer(
            "norm_in", torch.tensor(norm_in, dtype=torch.float32).view(1, cin, 1, 1)
        )
        self.register_buffer(
            "norm_out", torch.tensor(norm_out, dtype=torch.float32).view(1, cout, 1, 1)
        )
        mapping = residual_map if residual_map else list(range(cout))
        self.register_buffer("residual_map", torch.tensor(mapping, dtype=torch.int64))
        self.unet = UNetM(cin, cout)

    def forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("ExoCat expects a 4D NCHW tensor")
        if x.shape[1] != self.cin:
            raise ValueError("ExoCat input channel count mismatch")
        height = x.shape[2]
        width = x.shape[3]
        multiple = self.frame_multiple
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        normalised = x * self.norm_in
        padded = F.pad(normalised, (0, pad_w, 0, pad_h), mode="replicate")
        y = self.unet(padded)
        y = y[:, :, :height, :width]
        if self.residual == 1:
            indices = self.residual_map.to(torch.long)
            y = y + torch.index_select(normalised, 1, indices)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.forward_norm(x)
        y = y / self.norm_out
        return y.to(x.dtype)


class ExoCatModelL(nn.Module):
    def __init__(
        self,
        cin: int,
        cout: int,
        norm_in: list[float],
        norm_out: list[float],
        residual: bool,
        residual_map: list[int],
    ) -> None:
        super().__init__()
        self.cin = cin
        self.cout = cout
        self.frame_multiple = SIZES["L"].frame_multiple
        self.depth = SIZES["L"].levels
        self.residual = 1 if residual else 0
        self.register_buffer(
            "norm_in", torch.tensor(norm_in, dtype=torch.float32).view(1, cin, 1, 1)
        )
        self.register_buffer(
            "norm_out", torch.tensor(norm_out, dtype=torch.float32).view(1, cout, 1, 1)
        )
        mapping = residual_map if residual_map else list(range(cout))
        self.register_buffer("residual_map", torch.tensor(mapping, dtype=torch.int64))
        self.unet = UNetL(cin, cout)

    def forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("ExoCat expects a 4D NCHW tensor")
        if x.shape[1] != self.cin:
            raise ValueError("ExoCat input channel count mismatch")
        height = x.shape[2]
        width = x.shape[3]
        multiple = self.frame_multiple
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        normalised = x * self.norm_in
        padded = F.pad(normalised, (0, pad_w, 0, pad_h), mode="replicate")
        y = self.unet(padded)
        y = y[:, :, :height, :width]
        if self.residual == 1:
            indices = self.residual_map.to(torch.long)
            y = y + torch.index_select(normalised, 1, indices)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.forward_norm(x)
        y = y / self.norm_out
        return y.to(x.dtype)


_MODEL_CLASSES = {"S": ExoCatModelS, "M": ExoCatModelM, "L": ExoCatModelL}


@dataclass(frozen=True)
class ModelSpec:
    size: str
    cin: int
    cout: int
    norm_in: list[float]
    norm_out: list[float]
    residual: bool
    residual_map: list[int]

    def validate(self) -> None:
        if self.size not in SIZES:
            raise ValueError(f"unknown model size {self.size}")
        if len(self.norm_in) != self.cin:
            raise ValueError("norm_in length does not match cin")
        if len(self.norm_out) != self.cout:
            raise ValueError("norm_out length does not match cout")
        if self.residual and len(self.residual_map) != self.cout:
            raise ValueError("residual_map length does not match cout")
        if any(index < 0 or index >= self.cin for index in self.residual_map):
            raise ValueError("residual_map contains an out-of-range channel index")

    def build(self) -> nn.Module:
        self.validate()
        cls = _MODEL_CLASSES[self.size]
        return cls(
            self.cin,
            self.cout,
            list(self.norm_in),
            list(self.norm_out),
            self.residual,
            list(self.residual_map),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "cin": self.cin,
            "cout": self.cout,
            "norm_in": list(self.norm_in),
            "norm_out": list(self.norm_out),
            "residual": self.residual,
            "residual_map": list(self.residual_map),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSpec:
        spec = cls(
            size=str(data["size"]),
            cin=int(data["cin"]),
            cout=int(data["cout"]),
            norm_in=[float(v) for v in data["norm_in"]],
            norm_out=[float(v) for v in data["norm_out"]],
            residual=bool(data["residual"]),
            residual_map=[int(v) for v in data.get("residual_map", [])],
        )
        spec.validate()
        return spec


def create_model(spec: ModelSpec) -> nn.Module:
    return spec.build()
