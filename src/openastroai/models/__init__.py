"""Model architectures for Denoise (Phase 1), StarSep (Phase 2), and Deconv (Phase 3)."""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from .blocks import LayerNorm2d, SimpleGate, asinh_stretch, asinh_unstretch
from .deconv_net import AstroDeconvConfig, AstroDeconvNAFNet
from .denoise_nafnet import AstroDenoiseConfig, AstroDenoiseNAFNet
from .starsep_net import AstroStarSepConfig, AstroStarSepNet


def warm_start_state_dict(
    src_state_dict: Mapping[str, torch.Tensor],
    target_model: nn.Module,
) -> dict[str, torch.Tensor]:
    """Warm-start an upgraded v3.0 architecture from a v2.x checkpoint with exact Step-0 parity.

    Handles:
    - Exact-shape parameters (copied verbatim).
    - Newly added zero-initialized modules (kept at their zero-initialized values).
    - Denoise ``cond_mlp.0.weight`` expansion ``(cond_dim, 2) -> (cond_dim, 3)`` (new column zeroed).
    - Mono-to-RGB input/output PixelUnshuffle/PixelShuffle channel inflation.
    """
    target_sd = target_model.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    for key, tgt in target_sd.items():
        src = src_state_dict.get(key)
        if src is None:
            loaded[key] = tgt.clone()
            continue
        if src.shape == tgt.shape:
            loaded[key] = src.to(dtype=tgt.dtype).clone()
            continue
        # Expanded conditioning input projection (e.g., cond_mlp.0.weight: (D, 2) -> (D, 3))
        if (
            src.ndim == 2
            and tgt.ndim == 2
            and src.shape[0] == tgt.shape[0]
            and tgt.shape[1] > src.shape[1]
        ):
            expanded = torch.zeros_like(tgt)
            expanded[:, : src.shape[1]] = src.to(dtype=tgt.dtype)
            loaded[key] = expanded
            continue
        # PixelUnshuffle(2) input conv: (out, 4 * 1, k, k) -> (out, 4 * 3, k, k) scaled by 1/3
        if src.ndim == 4 and tgt.ndim == 4 and src.shape[0] == tgt.shape[0] and tgt.shape[1] == 3 * src.shape[1]:
            loaded[key] = src.repeat(1, 3, 1, 1).to(dtype=tgt.dtype) / 3.0
            continue
        # PixelShuffle(2) output conv weight: (4 * 1, in, k, k) -> (4 * 3, in, k, k)
        if src.ndim == 4 and tgt.ndim == 4 and src.shape[1] == tgt.shape[1] and tgt.shape[0] == 3 * src.shape[0]:
            loaded[key] = src.repeat(3, 1, 1, 1).to(dtype=tgt.dtype)
            continue
        # PixelShuffle(2) output conv bias: (4 * 1,) -> (4 * 3,)
        if src.ndim == 1 and tgt.ndim == 1 and tgt.shape[0] == 3 * src.shape[0]:
            loaded[key] = src.repeat(3).to(dtype=tgt.dtype)
            continue
        raise ValueError(f"Cannot warm-start parameter {key!r} from shape {tuple(src.shape)} to {tuple(tgt.shape)}")
    return loaded


def inflate_mono_to_rgb_state_dict(
    mono_state_dict: Mapping[str, torch.Tensor],
    target_model: nn.Module,
) -> dict[str, torch.Tensor]:
    """Warm-start a 3-channel RGB model from a 1-channel mono checkpoint with exact Step-0 parity on gray inputs."""
    return warm_start_state_dict(mono_state_dict, target_model)


__all__ = [
    "AstroDeconvConfig",
    "AstroDeconvNAFNet",
    "AstroDenoiseConfig",
    "AstroDenoiseNAFNet",
    "AstroStarSepConfig",
    "AstroStarSepNet",
    "asinh_stretch",
    "asinh_unstretch",
    "inflate_mono_to_rgb_state_dict",
    "warm_start_state_dict",
]
