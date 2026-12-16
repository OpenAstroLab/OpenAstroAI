"""Targeted unit tests for OpenAstroAI v1.1 improvements (Issues #1, #2, #3)."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.io import detect_input_domain, estimate_sky_stats
from openastroai.losses import DeconvCompositeLoss, DenoiseCompositeLoss, StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)
from openastroai.runtime import AstroModelRunner


def test_detect_input_domain_clean_vs_stretched_quantized_and_low_snr() -> None:
    rng = np.random.default_rng(7)
    # 1. Clean 32-bit linear astronomical frame (sky + 20 resolved pinpoint stars)
    clean = np.full((128, 128), 0.05, dtype=np.float32) + rng.normal(0.0, 0.002, (128, 128)).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    for sy in range(16, 112, 24):
        for sx in range(16, 112, 24):
            clean += 2.2 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.1 ** 2))
    res_clean = detect_input_domain(clean)
    assert not res_clean.is_likely_stretched
    assert not res_clean.is_quantized_8bit
    assert res_clean.dynamic_snr > 50.0
    assert res_clean.warnings == ()

    # 2. 8-bit quantized survey plate
    q8 = np.clip(np.round(rng.uniform(20, 220, size=(128, 128))), 0, 255).astype(np.float32)
    res_q8 = detect_input_domain(q8)
    assert res_q8.is_quantized_8bit
    assert any("8-bit quantized" in w for w in res_q8.warnings)

    # 3. Pre-stretched non-linear frame (median too close to peak)
    stretched = rng.normal(0.45, 0.02, size=(128, 128)).astype(np.float32)
    stretched[20, 20] = 1.0
    res_stretch = detect_input_domain(stretched)
    assert res_stretch.is_likely_stretched
    assert res_stretch.median_to_peak_ratio >= 0.25
    assert any("pre-stretched/non-linear" in w for w in res_stretch.warnings)

    # 4. Low dynamic SNR dark corner
    low_snr = (0.025 + rng.normal(0.0, 0.008, size=(128, 128))).astype(np.float32)
    low_snr[64, 64] = 0.06
    res_low = detect_input_domain(low_snr)
    assert res_low.dynamic_snr < 12.0
    assert any("Low dynamic SNR" in w for w in res_low.warnings)


def test_deconv_runner_low_snr_ceiling_guardrail(tmp_path: Path) -> None:
    cfg = AstroDeconvConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05)
    model = AstroDeconvNAFNet(cfg).eval()
    # Bias final head upward so an unguarded pass would overshoot low-SNR input dramatically
    with torch.no_grad():
        model.ending.bias.fill_(2.5)
    ckpt_path = tmp_path / "tiny_deconv_spike.pt"
    torch.save({"config": cfg.__dict__, "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(11)
    dark_corner = np.clip(0.025 + rng.normal(0.0, 0.008, size=(128, 128)), 0.008, 0.09).astype(np.float32)
    dark_corner[48, 48] = 0.085
    bg, sig = estimate_sky_stats(dark_corner)

    runner = AstroModelRunner(task="deconv", model_path=ckpt_path, backend="pytorch")
    unguarded = runner.run_array(
        dark_corner,
        cond=(1.0, 0.85, 0.65),
        tile_size=128,
        overlap=32,
        guard_margin=16,
        normalize="none",
        warn_domain=False,
    )
    assert isinstance(unguarded, np.ndarray)
    assert float(unguarded.max()) > 2.0 * float(dark_corner.max())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        guarded = runner.run_array(
            dark_corner,
            cond=(1.0, 0.85, 0.65),
            tile_size=128,
            overlap=32,
            guard_margin=16,
            normalize="auto",
            warn_domain=True,
        )
    assert isinstance(guarded, np.ndarray)
    assert runner.last_domain_check is not None
    assert runner.last_domain_check.dynamic_snr < 12.0
    assert any("Low dynamic SNR" in str(w.message) for w in caught)

    hi_cap = float(dark_corner.max()) + 0.25 * max(float(dark_corner.max()) - bg, 0.0)
    lo_cap = float(dark_corner.min()) - 3.0 * sig
    assert float(guarded.max()) <= hi_cap + 1e-5
    assert float(guarded.min()) >= lo_cap - 1e-5


def test_v11_augment_generators_no_canvas_aliasing() -> None:
    cfg = AstroDegradationConfig(
        image_size=128,
        channels=1,
        psf_mode="analytic",
        n_stars_per_image=48,
        n_galaxies_per_image=4,
        n_wavelengths=1,
        enable_halos=False,
        enable_correlated_noise=True,
        backend="numpy",
        dtype="float32",
        seed=42,
    )
    gen = OnlineAstroPairGenerator(cfg)

    b_den = gen.generate_batch(4, v11_augment=True)
    assert b_den["clean"].shape == (4, 1, 128, 128)
    assert torch.isfinite(b_den["degraded"]).all()

    b_dec = gen.generate_deconv_batch(4, v11_augment=True)
    assert b_dec["target"].shape == (4, 1, 128, 128)
    assert b_dec["cond_vec"].shape == (4, 3)
    assert torch.isfinite(b_dec["input"]).all()

    gen_v10 = OnlineAstroPairGenerator(AstroDegradationConfig(**{**cfg.__dict__, "seed": 77}))
    gen_v11 = OnlineAstroPairGenerator(AstroDegradationConfig(**{**cfg.__dict__, "seed": 77}))
    b_sep_v10 = gen_v10.generate_starsep_batch(8, v11_augment=False)
    b_sep_v11 = gen_v11.generate_starsep_batch(8, v11_augment=True)

    assert torch.isfinite(b_sep_v11["input"]).all()
    assert torch.isfinite(b_sep_v11["target_starless"]).all()
    # Regression check: v11_augment must not alias self._canvas_cache and wipe base/dense stars
    assert float(b_sep_v11["gt_star_mask"].mean()) > float(b_sep_v10["gt_star_mask"].mean())
    assert float(b_sep_v11["target_stars"].mean()) > float(b_sep_v10["target_stars"].mean())


def test_v11_loss_terms_finite_and_differentiable() -> None:
    x = torch.rand(2, 1, 64, 64, dtype=torch.float32) * 0.5 + 0.05

    # 1. Denoise w_pinpoint
    den_model = AstroDenoiseNAFNet(AstroDenoiseConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05))
    den_loss_fn = DenoiseCompositeLoss(asinh_scale=0.05, w_pinpoint=0.40)
    pred_den = den_model(x, denoise_strength=1.0, detail_preserve=0.65)
    loss_den, parts_den = den_loss_fn(pred_den, x * 1.1, torch.full((2,), 0.65))
    assert np.isfinite(parts_den["loss_pinpoint"]) and parts_den["loss_pinpoint"] > 0.0
    loss_den.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in den_model.parameters())

    # 2. StarSep w_bright_complete
    sep_model = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05))
    sep_loss_fn = StarSepCompositeLoss(asinh_scale=0.05, w_bright_complete=0.8)
    out_sep = sep_model(x, return_aux=True)
    m_star = torch.zeros_like(x)
    m_star[:, :, 16:48, 16:48] = 1.0
    loss_sep, parts_sep = sep_loss_fn(out_sep, x * 0.5, x * 0.8, m_star, torch.zeros_like(x))
    assert np.isfinite(parts_sep["loss_bright_complete"]) and parts_sep["loss_bright_complete"] > 0.0
    loss_sep.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in sep_model.parameters())

    # 3. Deconv w_low_snr_quiet
    dec_model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05))
    dec_loss_fn = DeconvCompositeLoss(asinh_scale=0.05, w_low_snr_quiet=2.0)
    cond = torch.tensor([[1.0, 0.85, 0.65], [1.0, 0.85, 0.65]], dtype=torch.float32)
    pred_dec = dec_model.forward_tensor(x, cond)
    loss_dec, parts_dec = dec_loss_fn(
        pred_dec,
        x * 0.9,
        torch.zeros_like(x),
        torch.zeros_like(x),
    )
    assert np.isfinite(parts_dec["loss_low_snr_quiet"]) and parts_dec["loss_low_snr_quiet"] >= 0.0
    loss_dec.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dec_model.parameters())
