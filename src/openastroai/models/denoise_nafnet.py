"""32-bit linear Asinh-domain FiLM-conditioned NAFNet for astronomical image denoising."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import (
    LayerNorm2d,
    SimpleGate,
    asinh_stretch,
    asinh_unstretch,
    normalize_cond_scalar,
)


class FiLMNAFBlock(nn.Module):
    """NAFBlock modulated by continuous conditioning vector via FiLM scale & shift."""

    def __init__(
        self,
        channels: int,
        cond_dim: int = 64,
        dw_expand: int = 2,
        ffn_expand: int = 2,
    ) -> None:
        super().__init__()
        dw_ch = channels * dw_expand
        ffn_ch = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)
        self.film1 = nn.Linear(cond_dim, channels * 2)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, padding=0, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, padding=0, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, padding=0, bias=True)

        self.norm2 = LayerNorm2d(channels)
        self.film2 = nn.Linear(cond_dim, channels * 2)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, padding=0, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, padding=0, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _apply_film(self, x: torch.Tensor, cond: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
        gb = proj(cond)
        scale, shift = gb.chunk(2, dim=1)
        return x * (1.0 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self._apply_film(self.norm1(x), cond, self.film1)
        h = self.sg(self.conv2(self.conv1(h)))
        h = h * self.sca(h)
        h = self.conv3(h)
        y = x + h * self.beta

        h2 = self._apply_film(self.norm2(y), cond, self.film2)
        h2 = self.conv5(self.sg(self.conv4(h2)))
        return y + h2 * self.gamma


@dataclass(frozen=True)
class AstroDenoiseConfig:
    """Configuration for :class:`AstroDenoiseNAFNet`."""

    in_channels: int = 1
    width: int = 40
    enc_blk_nums: tuple[int, ...] = (2, 2, 4)
    middle_blk_num: int = 6
    dec_blk_nums: tuple[int, ...] = (2, 2, 2)
    cond_dim: int = 64
    cond_in_dim: int = 2
    asinh_scale: float = 0.05
    preset: str = "base"

    @classmethod
    def from_preset(
        cls,
        preset: str = "base",
        *,
        in_channels: int = 1,
        asinh_scale: float = 0.05,
        cond_in_dim: int = 2,
    ) -> "AstroDenoiseConfig":
        if preset == "base":
            return cls(
                in_channels=in_channels,
                width=40,
                enc_blk_nums=(2, 2, 4),
                middle_blk_num=6,
                dec_blk_nums=(2, 2, 2),
                cond_dim=64,
                cond_in_dim=cond_in_dim,
                asinh_scale=asinh_scale,
                preset="base",
            )
        if preset == "tiny":
            return cls(
                in_channels=in_channels,
                width=16,
                enc_blk_nums=(1, 1, 1),
                middle_blk_num=1,
                dec_blk_nums=(1, 1, 1),
                cond_dim=32,
                cond_in_dim=cond_in_dim,
                asinh_scale=asinh_scale,
                preset="tiny",
            )
        raise ValueError(f"Unknown AstroDenoiseConfig preset {preset!r}; expected 'base' or 'tiny'")


class AstroDenoiseNAFNet(nn.Module):
    """32-bit linear Asinh-domain FiLM-NAFNet denoiser with continuous strength/detail control."""

    def __init__(self, config: AstroDenoiseConfig | None = None, *, preset: str | None = None) -> None:
        super().__init__()
        if config is not None:
            self.config = config
        elif preset is not None:
            self.config = AstroDenoiseConfig.from_preset(preset)
        else:
            self.config = AstroDenoiseConfig.from_preset("base")

        cfg = self.config
        if len(cfg.enc_blk_nums) != len(cfg.dec_blk_nums):
            raise ValueError("enc_blk_nums and dec_blk_nums must have matching length")

        self.asinh_scale = float(cfg.asinh_scale)
        self.cond_in_dim = int(cfg.cond_in_dim)
        if self.cond_in_dim not in (2, 3):
            raise ValueError(f"cond_in_dim must be 2 or 3, got {self.cond_in_dim}")
        self.pad_multiple = 2 ** (len(cfg.enc_blk_nums) + 1)  # PixelUnshuffle(2) + N downsamples

        self.cond_mlp = nn.Sequential(
            nn.Linear(self.cond_in_dim, cfg.cond_dim),
            nn.SiLU(),
            nn.Linear(cfg.cond_dim, cfg.cond_dim),
        )

        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)
        self.intro = nn.Conv2d(cfg.in_channels * 4, cfg.width, kernel_size=3, padding=1, bias=True)
        self.ending = nn.Conv2d(cfg.width, cfg.in_channels * 4, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = cfg.width
        for num in cfg.enc_blk_nums:
            self.encoders.append(nn.ModuleList([FiLMNAFBlock(chan, cfg.cond_dim) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2, bias=True))
            chan *= 2

        self.middle_blks = nn.ModuleList(
            [FiLMNAFBlock(chan, cfg.cond_dim) for _ in range(cfg.middle_blk_num)]
        )

        for num in cfg.dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.ModuleList([FiLMNAFBlock(chan, cfg.cond_dim) for _ in range(num)]))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _run_unet(self, y_in: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.intro(self.unshuffle(y_in))
        encs: list[torch.Tensor] = []

        for enc_blocks, down in zip(self.encoders, self.downs):
            for blk in enc_blocks:
                x = blk(x, cond)
            encs.append(x)
            x = down(x)

        for blk in self.middle_blks:
            x = blk(x, cond)

        for dec_blocks, up, enc_skip in zip(self.decoders, self.ups, reversed(encs)):
            x = up(x)
            x = x + enc_skip
            for blk in dec_blocks:
                x = blk(x, cond)

        return self.shuffle(self.ending(x))

    def forward_tensor(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        """Trace-friendly forward taking ``x`` ``(B, C, H, W)`` and ``cond_vec`` ``(B, 2|3)``."""
        _, _, h, w = x.shape
        mod = self.pad_multiple
        pad_h = (mod - h % mod) % mod
        pad_w = (mod - w % mod) % mod

        if torch.is_autocast_enabled():
            with torch.amp.autocast(x.device.type, enabled=False):
                y_in = asinh_stretch(x.float(), self.asinh_scale)
        else:
            y_in = asinh_stretch(x, self.asinh_scale)

        y_pad = F.pad(y_in, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else y_in
        cond_emb = self.cond_mlp(cond_vec)
        noise_hat = self._run_unet(y_pad, cond_emb)
        alpha = torch.clamp(cond_vec[:, 0], 0.0, 1.0).view(-1, 1, 1, 1)
        if pad_h > 0 or pad_w > 0:
            noise_hat = noise_hat[:, :, :h, :w]

        if torch.is_autocast_enabled():
            with torch.amp.autocast(x.device.type, enabled=False):
                y_out = y_in.float() - alpha.float() * noise_hat.float()
                return asinh_unstretch(y_out, self.asinh_scale)
        y_out = y_in - alpha * noise_hat
        return asinh_unstretch(y_out, self.asinh_scale)

    def forward(
        self,
        x: torch.Tensor,
        denoise_strength: float | torch.Tensor = 1.0,
        detail_preserve: float | torch.Tensor = 0.5,
        structured_denoise: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        """Denoise 32-bit linear tensor ``x`` with continuous strength and detail controls."""
        b = x.shape[0]
        a = normalize_cond_scalar(denoise_strength, b, x.device, x.dtype)
        d = normalize_cond_scalar(detail_preserve, b, x.device, x.dtype)
        if self.cond_in_dim >= 3:
            s = normalize_cond_scalar(structured_denoise, b, x.device, x.dtype)
            cond_vec = torch.stack([a, d, s], dim=1)
        else:
            cond_vec = torch.stack([a, d], dim=1)
        return self.forward_tensor(x, cond_vec)
