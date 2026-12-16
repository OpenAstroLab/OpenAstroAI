"""Dual-branch reversible star/nebula separation network (StarSep)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .denoise_nafnet import LayerNorm2d, SimpleGate, asinh_stretch, asinh_unstretch


class NAFBlock(nn.Module):
    """Unconditional NAFBlock for shared encoder and dual-branch StarSep decoders."""

    def __init__(self, channels: int, dw_expand: int = 2, ffn_expand: int = 2) -> None:
        super().__init__()
        dw_ch = channels * dw_expand
        ffn_ch = channels * ffn_expand

        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_ch, kernel_size=1, padding=0, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, padding=0, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, channels, kernel_size=1, padding=0, bias=True)

        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_ch, kernel_size=1, padding=0, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, channels, kernel_size=1, padding=0, bias=True)

        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.sg(self.conv2(self.conv1(self.norm1(x))))
        h = h * self.sca(h)
        y = x + self.conv3(h) * self.beta
        h2 = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + h2 * self.gamma


class MultiScaleContextBridge(nn.Module):
    """Translation-equivariant bottleneck context bridge for wide star halos (r>=50px) & long spikes.

    Operates at 1/16 spatial scale with stride-1 dilated depthwise convolutions and wide
    average-pooling branches (112px-240px receptive span). The final projection is zero-initialized
    so warm-starting from v2.1 weights is bit-exact at Step 0.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 4 != 0:
            raise ValueError(f"MultiScaleContextBridge requires channels divisible by 4, got {channels}")
        q = channels // 4
        self.norm = LayerNorm2d(channels)
        self.b_d3 = nn.Sequential(
            nn.Conv2d(channels, q, kernel_size=1, bias=True),
            nn.Conv2d(q, q, kernel_size=3, padding=3, dilation=3, groups=q, bias=True),
        )
        self.b_d6 = nn.Sequential(
            nn.Conv2d(channels, q, kernel_size=1, bias=True),
            nn.Conv2d(q, q, kernel_size=3, padding=6, dilation=6, groups=q, bias=True),
        )
        self.b_p9 = nn.Sequential(
            nn.AvgPool2d(kernel_size=9, stride=1, padding=4, count_include_pad=False),
            nn.Conv2d(channels, q, kernel_size=1, bias=True),
        )
        self.b_p15 = nn.Sequential(
            nn.AvgPool2d(kernel_size=15, stride=1, padding=7, count_include_pad=False),
            nn.Conv2d(channels, q, kernel_size=1, bias=True),
        )
        self.gate_in = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.sg = SimpleGate()
        self.fuse = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        cat = torch.cat([self.b_d3(h), self.b_d6(h), self.b_p9(h), self.b_p15(h)], dim=1)
        gated = self.sg(self.gate_in(cat))
        return x + self.fuse(gated)


@dataclass(frozen=True)
class AstroStarSepConfig:
    """Configuration for :class:`AstroStarSepNet`."""

    in_channels: int = 1
    width: int = 40
    enc_blk_nums: tuple[int, ...] = (2, 2, 4)
    middle_blk_num: int = 6
    dec_starless_blk_nums: tuple[int, ...] = (2, 2, 2)
    dec_mask_blk_nums: tuple[int, ...] = (1, 1, 2)
    asinh_scale: float = 0.05
    context_bridge: bool = False
    preset: str = "base"

    @classmethod
    def from_preset(
        cls,
        preset: str = "base",
        *,
        in_channels: int = 1,
        asinh_scale: float = 0.05,
        context_bridge: bool = False,
    ) -> "AstroStarSepConfig":
        if preset == "base":
            return cls(
                in_channels=in_channels,
                width=40,
                enc_blk_nums=(2, 2, 4),
                middle_blk_num=6,
                dec_starless_blk_nums=(2, 2, 2),
                dec_mask_blk_nums=(1, 1, 2),
                asinh_scale=asinh_scale,
                context_bridge=context_bridge,
                preset="base",
            )
        if preset == "tiny":
            return cls(
                in_channels=in_channels,
                width=16,
                enc_blk_nums=(1, 1, 1),
                middle_blk_num=1,
                dec_starless_blk_nums=(1, 1, 1),
                dec_mask_blk_nums=(1, 1, 1),
                asinh_scale=asinh_scale,
                context_bridge=context_bridge,
                preset="tiny",
            )
        raise ValueError(f"Unknown AstroStarSepConfig preset {preset!r}; expected 'base' or 'tiny'")


class _DecoderBranch(nn.Module):
    """Multi-scale NAFNet decoder consuming encoder skip features."""

    def __init__(self, bottleneck_chan: int, out_channels: int, blk_nums: tuple[int, ...]) -> None:
        super().__init__()
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        chan = bottleneck_chan
        for num in blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan //= 2
            self.decoders.append(nn.ModuleList([NAFBlock(chan) for _ in range(num)]))
        self.ending = nn.Conv2d(chan, out_channels * 4, kernel_size=3, padding=1, bias=True)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor, encs: list[torch.Tensor]) -> torch.Tensor:
        for dec_blocks, up, enc_skip in zip(self.decoders, self.ups, reversed(encs)):
            x = up(x) + enc_skip
            for blk in dec_blocks:
                x = blk(x)
        return self.shuffle(self.ending(x))


class AstroStarSepNet(nn.Module):
    """Dual-branch reversible star/nebula separator with exact ``starless + stars == input``."""

    def __init__(self, config: AstroStarSepConfig | None = None, *, preset: str | None = None) -> None:
        super().__init__()
        if config is not None:
            self.config = config
        elif preset is not None:
            self.config = AstroStarSepConfig.from_preset(preset)
        else:
            self.config = AstroStarSepConfig.from_preset("base")

        cfg = self.config
        n_stages = len(cfg.enc_blk_nums)
        if len(cfg.dec_starless_blk_nums) != n_stages or len(cfg.dec_mask_blk_nums) != n_stages:
            raise ValueError("Decoder block lists must match enc_blk_nums length")

        self.asinh_scale = float(cfg.asinh_scale)
        self.pad_multiple = 2 ** (n_stages + 1)

        self.unshuffle = nn.PixelUnshuffle(2)
        self.intro = nn.Conv2d(cfg.in_channels * 4, cfg.width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = cfg.width
        for num in cfg.enc_blk_nums:
            self.encoders.append(nn.ModuleList([NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2, bias=True))
            chan *= 2

        self.middle_blks = nn.ModuleList([NAFBlock(chan) for _ in range(cfg.middle_blk_num)])
        self.context_bridge: MultiScaleContextBridge | None = (
            MultiScaleContextBridge(chan) if cfg.context_bridge else None
        )
        self.dec_starless = _DecoderBranch(chan, cfg.in_channels, cfg.dec_starless_blk_nums)
        self.dec_mask = _DecoderBranch(chan, 1, cfg.dec_mask_blk_nums)
        nn.init.constant_(self.dec_mask.ending.bias, -1.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _encode_and_decode(self, y_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.intro(self.unshuffle(y_pad))
        encs: list[torch.Tensor] = []
        for enc_blocks, down in zip(self.encoders, self.downs):
            for blk in enc_blocks:
                x = blk(x)
            encs.append(x)
            x = down(x)
        for blk in self.middle_blks:
            x = blk(x)
        if self.context_bridge is not None:
            x = self.context_bridge(x)

        delta_starless = self.dec_starless(x, encs)
        mask_logits = self.dec_mask(x, encs)
        return delta_starless, mask_logits

    def _forward_core(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        delta_starless, mask_logits = self._encode_and_decode(y_pad)
        if pad_h > 0 or pad_w > 0:
            delta_starless = delta_starless[:, :, :h, :w]
            mask_logits = mask_logits[:, :, :h, :w]

        if torch.is_autocast_enabled():
            with torch.amp.autocast(x.device.type, enabled=False):
                x_f = x.float()
                y_cand = y_in.float() + delta_starless.float()
                x_cand = asinh_unstretch(y_cand, self.asinh_scale)
                m_logits = mask_logits.float()
                star_mask = torch.sigmoid(m_logits)
                starless = (1.0 - star_mask) * x_f + star_mask * x_cand
                stars = x_f - starless
                return starless, stars, star_mask, m_logits, x_cand

        y_cand = y_in + delta_starless
        x_cand = asinh_unstretch(y_cand, self.asinh_scale)
        star_mask = torch.sigmoid(mask_logits)
        starless = (1.0 - star_mask) * x + star_mask * x_cand
        stars = x - starless
        return starless, stars, star_mask, mask_logits, x_cand

    def forward_starless(self, x: torch.Tensor) -> torch.Tensor:
        """Trace-friendly single-output forward returning ``starless`` (``stars = x - starless``)."""
        starless, _, _, _, _ = self._forward_core(x)
        return starless

    def forward(self, x: torch.Tensor, *, return_aux: bool = False) -> dict[str, torch.Tensor]:
        """Separate ``x`` into strictly reversible ``starless`` and ``stars`` layers."""
        starless, stars, star_mask, mask_logits, x_cand = self._forward_core(x)
        out = {"starless": starless, "stars": stars}
        if return_aux:
            out["star_mask"] = star_mask
            out["mask_logits"] = mask_logits
            out["x_cand"] = x_cand
        return out
