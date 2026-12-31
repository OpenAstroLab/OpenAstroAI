"""Shared neural building blocks and HDR Asinh transforms for OpenAstroAI models."""

from __future__ import annotations

from dataclasses import fields
import math
from typing import Any, Mapping, TypeVar

import torch
import torch.nn as nn

_CfgT = TypeVar("_CfgT")
_RETIRED_CONFIG_FLAGS = frozenset({"psf_multiscale", "structured_adapter", "structured_bridge"})
_TUPLE_CONFIG_KEYS = frozenset({"enc_blk_nums", "dec_blk_nums", "dec_starless_blk_nums", "dec_mask_blk_nums"})


def config_from_dict(cfg_cls: type[_CfgT], raw_cfg: Mapping[str, Any]) -> _CfgT:
    """Instantiate a model config dataclass from a checkpoint dict, safely ignoring retired False flags."""
    valid_names = {f.name for f in fields(cfg_cls)}  # type: ignore[arg-type]
    cleaned: dict[str, Any] = {}
    for k, v in raw_cfg.items():
        if k in valid_names:
            if k in _TUPLE_CONFIG_KEYS and not isinstance(v, tuple):
                cleaned[k] = tuple(v)
            else:
                cleaned[k] = v
        elif k in _RETIRED_CONFIG_FLAGS:
            if bool(v):
                raise ValueError(
                    f"Checkpoint requires retired experimental feature {k}=True which was removed in v3.0.1 cleanup."
                )
        else:
            cleaned[k] = v  # let dataclass raise TypeError for genuinely unknown keys
    return cfg_cls(**cleaned)


def asinh_stretch(x: torch.Tensor, scale: float = 0.05) -> torch.Tensor:
    """Invertible smooth HDR stretch mapping 32-bit linear flux to compression domain.

    Uses a scale-factored exact identity so intermediate squares stay in ``[0, 2]``
    and never overflow FP16 on bright stars (safe up to ``|x| <= 65504`` in CoreML FP16
    versus ``|x| < 12.8`` for the naive ``(x/scale)^2`` form).
    """
    s = float(scale)
    sgn = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    abs_x = x * sgn
    a = torch.clamp(abs_x, min=s)
    t = abs_x / a
    r = s / a
    mag = torch.log(a) - math.log(s) + torch.log(t + torch.sqrt(t * t + r * r))
    return sgn * mag


def asinh_unstretch(y: torch.Tensor, scale: float = 0.05) -> torch.Tensor:
    """Exact inverse of :func:`asinh_stretch` using CoreML-FP16-safe shifted ``exp`` bounds.

    Absorbing ``log(0.5 * scale)`` into the exponent keeps ``exp`` below ``FP16_MAX``
    up to ``|y| <= 13.5`` (linear flux up to ~18,200 at ``scale=0.05``).
    """
    log_half_scale = math.log(0.5 * float(scale))
    yc = torch.clamp(y, -13.5, 13.5)
    return torch.exp(yc + log_half_scale) - torch.exp(-yc + log_half_scale)


class LayerNorm2d(nn.Module):
    """Channel-wise 2D LayerNorm implemented with pure arithmetic for CoreML/ONNX parity."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        norm = diff * torch.rsqrt(var + self.eps)
        return norm * self.weight + self.bias


class SimpleGate(nn.Module):
    """NAFNet nonlinear activation-free gated linear unit along channel dimension."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


def normalize_cond_scalar(
    val: float | torch.Tensor,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize a scalar or 1D tensor conditioning control into shape ``(batch_size,)`` in ``[0, 1]``."""
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype).reshape(-1)
        if t.numel() == 1:
            t = t.expand(batch_size)
        return torch.clamp(t, 0.0, 1.0)
    return torch.full((batch_size,), float(val), device=device, dtype=dtype).clamp_(0.0, 1.0)


__all__ = [
    "LayerNorm2d",
    "SimpleGate",
    "asinh_stretch",
    "asinh_unstretch",
    "config_from_dict",
    "normalize_cond_scalar",
]
