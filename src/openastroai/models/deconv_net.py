"""32-bit linear Asinh-domain 3-way FiLM-conditioned NAFNet for spatially adaptive PSF deconvolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .denoise_nafnet import LayerNorm2d, SimpleGate, asinh_stretch, asinh_unstretch


class LocalFiLMNAFBlock(nn.Module):
    """Translation-equivariant FiLM NAFBlock using local 3x3 average channel attention."""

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
        self.conv2 = nn.Conv2d(
            dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True, padding_mode="reflect"
        )
        self.sg = SimpleGate()
        # Local 3x3 average pooling guarantees strict tile translation equivariance (zero seam drift)
        self.sca = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1, count_include_pad=False),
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
class AstroDeconvConfig:
    """Configuration for :class:`AstroDeconvNAFNet`."""

    in_channels: int = 1
    width: int = 40
    enc_blk_nums: tuple[int, ...] = (2, 2, 4)
    middle_blk_num: int = 6
    dec_blk_nums: tuple[int, ...] = (2, 2, 2)
    cond_dim: int = 64
    asinh_scale: float = 0.05
    psf_prior_channels: int = 0
    preset: str = "base"

    @classmethod
    def from_preset(
        cls,
        preset: str = "base",
        *,
        in_channels: int = 1,
        asinh_scale: float = 0.05,
        psf_prior_channels: int = 0,
    ) -> "AstroDeconvConfig":
        if preset == "base":
            return cls(
                in_channels=in_channels,
                width=40,
                enc_blk_nums=(2, 2, 4),
                middle_blk_num=6,
                dec_blk_nums=(2, 2, 2),
                cond_dim=64,
                asinh_scale=asinh_scale,
                psf_prior_channels=psf_prior_channels,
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
                asinh_scale=asinh_scale,
                psf_prior_channels=psf_prior_channels,
                preset="tiny",
            )
        raise ValueError(f"Unknown AstroDeconvConfig preset {preset!r}; expected 'base' or 'tiny'")


class AstroDeconvNAFNet(nn.Module):
    """Spatially adaptive Asinh-domain deconvolution with 3 decoupled continuous controls."""

    def __init__(self, config: AstroDeconvConfig | None = None, *, preset: str | None = None) -> None:
        super().__init__()
        if config is not None:
            self.config = config
        elif preset is not None:
            self.config = AstroDeconvConfig.from_preset(preset)
        else:
            self.config = AstroDeconvConfig.from_preset("base")

        cfg = self.config
        if len(cfg.enc_blk_nums) != len(cfg.dec_blk_nums):
            raise ValueError("enc_blk_nums and dec_blk_nums must have matching length")

        self.asinh_scale = float(cfg.asinh_scale)
        self.pad_multiple = 2 ** (len(cfg.enc_blk_nums) + 1)

        self.cond_mlp = nn.Sequential(
            nn.Linear(3, cfg.cond_dim),
            nn.SiLU(),
            nn.Linear(cfg.cond_dim, cfg.cond_dim),
        )

        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)
        self.intro = nn.Conv2d(
            cfg.in_channels * 4, cfg.width, kernel_size=3, padding=1, bias=True, padding_mode="reflect"
        )
        self.psf_prior_channels = int(cfg.psf_prior_channels)
        if self.psf_prior_channels > 0:
            self.psf_proj: nn.Conv2d | None = nn.Conv2d(
                self.psf_prior_channels * 4, cfg.width, kernel_size=3, padding=1, bias=True, padding_mode="reflect"
            )
            # Zero-init guarantees exact Step-0 warm-start equivalence with blind v1.4 weights
            nn.init.zeros_(self.psf_proj.weight)
            nn.init.zeros_(self.psf_proj.bias)
        else:
            self.psf_proj = None
        self.ending = nn.Conv2d(
            cfg.width, cfg.in_channels * 4, kernel_size=3, padding=1, bias=True, padding_mode="reflect"
        )

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        chan = cfg.width
        for num in cfg.enc_blk_nums:
            self.encoders.append(nn.ModuleList([LocalFiLMNAFBlock(chan, cfg.cond_dim) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2, bias=True))
            chan *= 2

        self.middle_blks = nn.ModuleList(
            [LocalFiLMNAFBlock(chan, cfg.cond_dim) for _ in range(cfg.middle_blk_num)]
        )

        for num in cfg.dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.ModuleList([LocalFiLMNAFBlock(chan, cfg.cond_dim) for _ in range(num)]))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _run_unet(
        self,
        y_in: torch.Tensor,
        cond: torch.Tensor,
        psf_pad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.intro(self.unshuffle(y_in))
        if self.psf_proj is not None and psf_pad is not None:
            x = x + self.psf_proj(self.unshuffle(psf_pad))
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

    def forward_tensor(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        psf_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Trace-friendly forward taking ``x`` ``(B, C, H, W)``, ``cond_vec`` ``(B, 3)``, and optional ``psf_map``."""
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
        psf_pad = None
        if self.psf_proj is not None and psf_map is not None:
            psf_in = psf_map.to(dtype=y_pad.dtype, device=y_pad.device)
            psf_pad = F.pad(psf_in, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h > 0 or pad_w > 0) else psf_in
        cond_emb = self.cond_mlp(cond_vec)
        delta = self._run_unet(y_pad, cond_emb, psf_pad)
        if pad_h > 0 or pad_w > 0:
            delta = delta[:, :, :h, :w]

        alpha = torch.clamp(cond_vec[:, 0], 0.0, 1.0).view(-1, 1, 1, 1)
        if torch.is_autocast_enabled():
            with torch.amp.autocast(x.device.type, enabled=False):
                y_out = y_in.float() + alpha.float() * delta.float()
                return asinh_unstretch(y_out, self.asinh_scale)
        y_out = y_in + alpha * delta
        return asinh_unstretch(y_out, self.asinh_scale)

    def _normalize_cond(
        self,
        val: float | torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            t = val.to(device=device, dtype=dtype).reshape(-1)
            if t.numel() == 1:
                t = t.expand(batch_size)
            return torch.clamp(t, 0.0, 1.0)
        return torch.full((batch_size,), float(val), device=device, dtype=dtype).clamp_(0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        *,
        correct_only: bool = False,
        correct_strength: float | torch.Tensor = 1.0,
        sharpen_stars: float | torch.Tensor = 0.75,
        sharpen_nonstellar: float | torch.Tensor = 0.5,
        psf_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deconvolve ``x`` with decoupled aberration correction, stellar, and non-stellar sharpening."""
        b = x.shape[0]
        c_val = self._normalize_cond(correct_strength, b, x.device, x.dtype)
        if correct_only:
            s_star = torch.zeros((b,), device=x.device, dtype=x.dtype)
            s_non = torch.zeros((b,), device=x.device, dtype=x.dtype)
        else:
            s_star = self._normalize_cond(sharpen_stars, b, x.device, x.dtype)
            s_non = self._normalize_cond(sharpen_nonstellar, b, x.device, x.dtype)
        cond_vec = torch.stack([c_val, s_star, s_non], dim=1)
        return self.forward_tensor(x, cond_vec, psf_map=psf_map)
