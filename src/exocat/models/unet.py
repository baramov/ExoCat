"""TorchScript-friendly U-Net variants with explicit level attributes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from exocat.models.blocks import ConvBlock
from exocat.models.sizes import channels_for_size


class UNetS(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        c0, c1, c2, c3 = channels_for_size("S")
        self.enc0 = ConvBlock(in_channels, c0)
        self.enc1 = ConvBlock(c0, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up0 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)
        self.dec0 = ConvBlock(c1 + c0, c0)
        self.head = nn.Conv2d(c0, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2, 2))
        e2 = self.enc2(F.max_pool2d(e1, 2, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2, 2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], 1))
        return self.head(d0)


class UNetM(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = channels_for_size("M")
        self.enc0 = ConvBlock(in_channels, c0)
        self.enc1 = ConvBlock(c0, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up0 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = ConvBlock(c4 + c3, c3)
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)
        self.dec0 = ConvBlock(c1 + c0, c0)
        self.head = nn.Conv2d(c0, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2, 2))
        e2 = self.enc2(F.max_pool2d(e1, 2, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2, 2))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], 1))
        return self.head(d0)


class UNetL(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        c0, c1, c2, c3, c4, c5 = channels_for_size("L")
        self.enc0 = ConvBlock(in_channels, c0)
        self.enc1 = ConvBlock(c0, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)
        self.enc5 = ConvBlock(c4, c5)
        self.up4 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up0 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec4 = ConvBlock(c5 + c4, c4)
        self.dec3 = ConvBlock(c4 + c3, c3)
        self.dec2 = ConvBlock(c3 + c2, c2)
        self.dec1 = ConvBlock(c2 + c1, c1)
        self.dec0 = ConvBlock(c1 + c0, c0)
        self.head = nn.Conv2d(c0, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2, 2))
        e2 = self.enc2(F.max_pool2d(e1, 2, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2, 2))
        e5 = self.enc5(F.max_pool2d(e4, 2, 2))
        d4 = self.dec4(torch.cat([self.up4(e5), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], 1))
        return self.head(d0)
