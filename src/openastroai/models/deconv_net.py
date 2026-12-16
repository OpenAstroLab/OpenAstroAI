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


class CorrectOnlyAdapter(nn.Module):
    """Dedicated local-equivariant aberration-correction adapter gated strictly to Correct-Only mode.

    Consumes ``[y_in, y_base, psf_map]`` (all translation-equivariant with reflect padding and
    local pooling) and predicts an Asinh residual strictly multiplied by
    ``co_gate = clamp(1 - 2 * max(sharpen_stars, sharpen_nonstellar), 0, 1)``.
    Therefore standard sharpening modes (``max(s_star, s_non) >= 0.5``) remain bit-for-bit
    identical to frozen v2.1 weights!
    """

    def __init__(self, in_channels: int = 3, psf_channels: int = 3, width: int = 32) -> None:
        super().__init__()
        self.psf_channels = int(psf_channels)
        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)
        in_ch = (in_channels * 2 + psf_channels) * 4
        self.intro = nn.Conv2d(in_ch, width, kernel_size=3, padding=1, padding_mode="reflect", bias=True)

        def _blk(c: int) -> nn.Sequential:
            return nn.Sequential(
                LayerNorm2d(c),
                nn.Conv2d(c, c * 2, kernel_size=1, bias=True),
                nn.Conv2d(c * 2, c * 2, kernel_size=3, padding=1, groups=c * 2, padding_mode="reflect", bias=True),
                SimpleGate(),
                nn.Conv2d(c, c, kernel_size=1, bias=True),
            )

        self.enc0 = nn.ModuleList([_blk(width), _blk(width)])
        self.down0 = nn.Conv2d(width, width * 2, kernel_size=2, stride=2, bias=True)
        self.enc1 = nn.ModuleList([_blk(width * 2), _blk(width * 2)])
        self.down1 = nn.Conv2d(width * 2, width * 4, kernel_size=2, stride=2, bias=True)
        self.enc2 = nn.ModuleList([_blk(width * 4), _blk(width * 4)])
        self.down2 = nn.Conv2d(width * 4, width * 4, kernel_size=2, stride=2, bias=True)

        bc = width * 4
        self.mid = nn.ModuleList([_blk(bc), _blk(bc), _blk(bc)])

        self.up2 = nn.Sequential(nn.Conv2d(bc, bc * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec2 = nn.ModuleList([_blk(bc), _blk(bc)])
        self.up1 = nn.Sequential(nn.Conv2d(bc, width * 2 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec1 = nn.ModuleList([_blk(width * 2), _blk(width * 2)])
        self.up0 = nn.Sequential(nn.Conv2d(width * 2, width * 4, 1, bias=False), nn.PixelShuffle(2))
        self.dec0 = nn.ModuleList([_blk(width), _blk(width)])

        self.ending = nn.Conv2d(width, in_channels * 4, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.zeros_(self.ending.weight)
        nn.init.zeros_(self.ending.bias)

    def forward(self, y_pad: torch.Tensor, y_base_pad: torch.Tensor, psf_pad: torch.Tensor | None) -> torch.Tensor:
        if self.psf_channels > 0:
            if psf_pad is None:
                psf_pad = torch.zeros(
                    (y_pad.shape[0], self.psf_channels, y_pad.shape[2], y_pad.shape[3]),
                    device=y_pad.device,
                    dtype=y_pad.dtype,
                )
            inp = torch.cat([y_pad, y_base_pad, psf_pad], dim=1)
        else:
            inp = torch.cat([y_pad, y_base_pad], dim=1)
        x = self.intro(self.unshuffle(inp))
        for b in self.enc0:
            x = x + b(x)
        e0 = x
        x = self.down0(e0)
        for b in self.enc1:
            x = x + b(x)
        e1 = x
        x = self.down1(e1)
        for b in self.enc2:
            x = x + b(x)
        e2 = x
        x = self.down2(e2)
        for b in self.mid:
            x = x + b(x)
        x = self.up2(x) + e2
        for b in self.dec2:
            x = x + b(x)
        x = self.up1(x) + e1
        for b in self.dec1:
            x = x + b(x)
        x = self.up0(x) + e0
        for b in self.dec0:
            x = x + b(x)
        return self.shuffle(self.ending(x))


class SpatialPSFFiLM(nn.Module):
    """Zero-initialized spatially varying FiLM injector driven by downsampled local PSF maps."""

    def __init__(self, psf_channels: int, feat_channels: int, cond_dim: int) -> None:
        super().__init__()
        mid = max(16, min(64, feat_channels // 4))
        self.psf_enc = nn.Sequential(
            nn.Conv2d(psf_channels, mid, kernel_size=1, bias=True),
            nn.SiLU(),
        )
        self.cond_gate = nn.Linear(cond_dim, mid)
        self.to_film = nn.Conv2d(mid, feat_channels * 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)

    def forward(self, x: torch.Tensor, psf_scaled: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.psf_enc(psf_scaled) + self.cond_gate(cond).unsqueeze(-1).unsqueeze(-1)
        gb = self.to_film(F.silu(h))
        scale, shift = gb.chunk(2, dim=1)
        return x * (1.0 + scale) + shift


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
    psf_multiscale: bool = False
    correct_only_adapter: bool = False
    preset: str = "base"

    @classmethod
    def from_preset(
        cls,
        preset: str = "base",
        *,
        in_channels: int = 1,
        asinh_scale: float = 0.05,
        psf_prior_channels: int = 0,
        psf_multiscale: bool = False,
        correct_only_adapter: bool = False,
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
                psf_multiscale=psf_multiscale,
                correct_only_adapter=correct_only_adapter,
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
                psf_multiscale=psf_multiscale,
                correct_only_adapter=correct_only_adapter,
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
        self.psf_multiscale = bool(cfg.psf_multiscale and self.psf_prior_channels > 0)
        if self.psf_multiscale:
            self.middle_psf_film: SpatialPSFFiLM | None = SpatialPSFFiLM(
                self.psf_prior_channels, chan, cfg.cond_dim
            )
            self.dec_psf_films: nn.ModuleList | None = nn.ModuleList()
        else:
            self.middle_psf_film = None
            self.dec_psf_films = None

        for num in cfg.dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.ModuleList([LocalFiLMNAFBlock(chan, cfg.cond_dim) for _ in range(num)]))
            if self.dec_psf_films is not None:
                self.dec_psf_films.append(SpatialPSFFiLM(self.psf_prior_channels, chan, cfg.cond_dim))

        self.correct_only_adapter: CorrectOnlyAdapter | None = (
            CorrectOnlyAdapter(
                in_channels=cfg.in_channels,
                psf_channels=self.psf_prior_channels,
                width=(16 if cfg.preset == "tiny" else 32),
            )
            if cfg.correct_only_adapter
            else None
        )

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

        if self.middle_psf_film is not None and psf_pad is not None:
            psf_mid = F.avg_pool2d(psf_pad, kernel_size=self.pad_multiple, stride=self.pad_multiple)
            x = self.middle_psf_film(x, psf_mid, cond)

        for blk in self.middle_blks:
            x = blk(x, cond)

        dec_scale = self.pad_multiple // 2
        for idx_dec, (dec_blocks, up, enc_skip) in enumerate(zip(self.decoders, self.ups, reversed(encs))):
            x = up(x)
            x = x + enc_skip
            if self.dec_psf_films is not None and psf_pad is not None:
                psf_dec = F.avg_pool2d(psf_pad, kernel_size=dec_scale, stride=dec_scale)
                x = self.dec_psf_films[idx_dec](x, psf_dec, cond)
            for blk in dec_blocks:
                x = blk(x, cond)
            dec_scale //= 2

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
        alpha = torch.clamp(cond_vec[:, 0], 0.0, 1.0).view(-1, 1, 1, 1)
        if self.correct_only_adapter is not None:
            max_sharp = torch.maximum(cond_vec[:, 1], cond_vec[:, 2])
            co_gate = torch.clamp(1.0 - 2.0 * max_sharp, 0.0, 1.0).view(-1, 1, 1, 1)
            y_base_pad = y_pad + alpha * delta
            co_delta = self.correct_only_adapter(y_pad, y_base_pad, psf_pad)
            delta = delta + co_gate * co_delta
        if pad_h > 0 or pad_w > 0:
            delta = delta[:, :, :h, :w]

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
