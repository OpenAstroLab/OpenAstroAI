"""Unit tests for OpenAstroAI v2.2 hard-case physics generators and loss hooks."""

from __future__ import annotations

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.losses import StarSepCompositeLoss
from openastroai.models import AstroStarSepConfig, AstroStarSepNet
from openastroai.optics import apply_long_diffraction_spikes


def test_apply_long_diffraction_spikes_extends_beyond_core() -> None:
    canvas = np.zeros((1, 160, 160), dtype=np.float32)
    canvas[0, 80, 80] = 12.0
    out = apply_long_diffraction_spikes(
        canvas,
        spike_strength=0.45,
        spike_length_px=60.0,
        angle_rad=0.0,
        n_vanes=4,
        flux_threshold=1.5,
        xp=np,
        dtype="float32",
    )
    assert out.shape == canvas.shape
    # Long spikes must deposit positive flux well beyond 33x33 PSF radius (e.g., r = 35 px)
    assert float(out[0, 80, 80 + 35]) > 1e-4
    assert float(out[0, 80 + 35, 80]) > 1e-4
    # Off-axis diagonal far from 0/90 deg vanes stays ~0
    assert float(out[0, 80 + 35, 80 + 35]) < 1e-6


def test_v22_generators_and_artifact_loss_backward() -> None:
    # 1. Denoise v2.2 structured noise (walking + banding + low-freq mottle)
    gen_m = OnlineAstroPairGenerator(AstroDegradationConfig(image_size=128, channels=1, backend="numpy", seed=221))
    b_den = gen_m.generate_batch(4, return_noiseless=True, v22_augment=True)
    assert b_den["degraded"].shape == (4, 1, 128, 128)
    assert torch.isfinite(b_den["degraded"]).all()

    # 2. StarSep Mono & RGB v2.2 extreme bright-star artifact mask + artifact loss backward
    for ch in (1, 3):
        gen_s = OnlineAstroPairGenerator(AstroDegradationConfig(image_size=128, channels=ch, backend="numpy", seed=222 + ch))
        b_sep = gen_s.generate_starsep_batch(6, v22_augment=True)
        assert "gt_artifact_mask" in b_sep
        assert b_sep["gt_artifact_mask"].shape == (6, 1, 128, 128)
        assert float(b_sep["gt_artifact_mask"].sum().item()) > 0.0

        model = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=ch))
        crit = StarSepCompositeLoss(w_artifact=2.5, w_rgb_color=(0.8 if ch == 3 else 0.0))
        pred = model(b_sep["input"][:2], return_aux=True)
        loss, parts = crit(
            pred,
            b_sep["target_starless"][:2],
            b_sep["target_stars"][:2],
            b_sep["gt_star_mask"][:2],
            b_sep["gt_galaxy_core_mask"][:2],
            gt_artifact_mask=b_sep["gt_artifact_mask"][:2],
        )
        assert torch.isfinite(loss)
        assert "loss_artifact" in parts
        loss.backward()

    # 3. Deconv RGB v2.2 boosts Correct-Only sampling and exposes has_adc
    gen_d = OnlineAstroPairGenerator(AstroDegradationConfig(image_size=128, channels=3, backend="numpy", seed=229))
    b_dec = gen_d.generate_deconv_batch(20, v22_augment=True)
    assert "has_adc" in b_dec and b_dec["has_adc"].shape == (20,)
    co_count = int(((b_dec["cond_vec"][:, 0] > 0.5) & (b_dec["cond_vec"][:, 1] < 0.05) & (b_dec["cond_vec"][:, 2] < 0.05)).sum())
    assert co_count >= 3, f"Expected boosted Correct-Only samples in v22_augment, got {co_count}/20"
