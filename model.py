"""Multichannel 1D U-Net with a waveform head and an R-peak heatmap head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two Conv1d-BN-ReLU layers with optional dropout."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet1D(nn.Module):
    """Encoder-decoder 1D U-Net for fetal ECG extraction.

    Input  : (B, in_channels, T)
             abdominal mixture channels, plus an optional maternal reference.
    Output :
      waveform (B, out_channels, T)  -- clean fetal ECG, one channel per abdomen lead
      heatmap  (B, 1, T)             -- sigmoid R-peak probability map
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int = 32,
        depth: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        self.downsample_factor = 2 ** depth

        chs = [base_channels * (2 ** i) for i in range(depth)]
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = in_channels
        for ch in chs:
            self.encoders.append(ConvBlock(prev, ch, kernel_size=kernel_size, dropout=dropout))
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))
            prev = ch

        self.bottleneck = ConvBlock(prev, prev * 2, kernel_size=kernel_size, dropout=dropout)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev = prev * 2
        for ch in reversed(chs):
            self.upconvs.append(nn.ConvTranspose1d(prev, ch, kernel_size=2, stride=2))
            self.decoders.append(ConvBlock(ch * 2, ch, kernel_size=kernel_size, dropout=dropout))
            prev = ch

        self.wave_head = nn.Conv1d(chs[0], out_channels, kernel_size=1)
        self.heat_head = nn.Sequential(
            nn.Conv1d(chs[0], 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _pad_time(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        t = x.shape[-1]
        multiple = self.downsample_factor
        if t % multiple == 0:
            return x, 0
        pad = multiple - (t % multiple)
        return F.pad(x, (0, pad)), pad

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, pad = self._pad_time(x)
        skips = []
        h = x
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h)
        h = self.bottleneck(h)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            h = up(h)
            # Guard against off-by-one length mismatches after pooling/upsampling.
            if h.shape[-1] != skip.shape[-1]:
                h = F.interpolate(h, size=skip.shape[-1], mode="linear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            h = dec(h)
        wave = self.wave_head(h)
        heat = self.heat_head(h)
        if pad:
            wave = wave[..., :-pad]
            heat = heat[..., :-pad]
        return wave, heat


def build_model_from_config(cfg: dict) -> UNet1D:
    return UNet1D(
        in_channels=int(cfg["in_channels"]),
        out_channels=int(cfg["out_channels"]),
        base_channels=int(cfg.get("base_channels", 32)),
        depth=int(cfg.get("depth", 4)),
        kernel_size=int(cfg.get("kernel_size", 3)),
        dropout=float(cfg.get("dropout", 0.0)),
    )
