"""Unit tests for v1.4.0 Deconv flux conservation loss, HDR/pedestal generator, and PSF estimator."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.io import PSFEstimate, estimate_image_psf
from openastroai.losses import DeconvCompositeLoss


def test_deconv_flux_conserve_and_peak_guard_loss():
    loss_fn = DeconvCompositeLoss(w_flux_conserve=2.0, w_peak_guard=1.0)
    b, h, w = 1, 64, 64
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    star = 0.08 * torch.exp(-0.5 * (((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (1.5 ** 2)))
    # Elevated pedestal matching normalize_linear_astro (0.05)
    target = (0.05 + star).view(b, 1, h, w).float()
    star_mask = (star > 0.005).view(b, 1, h, w).float()
    gal_mask = torch.zeros_like(star_mask)

    # Exact match gives near-zero flux conservation & peak guard losses
    _, logs_exact = loss_fn(target, target, star_mask, gal_mask)
    assert logs_exact["loss_flux_conserve"] < 1e-6
    assert logs_exact["loss_peak_guard"] < 1e-6

    # Uniform pedestal shift cancels in background-subtracted loss_flux_conserve
    pred_shifted = target + 0.03
    _, logs_shift = loss_fn(pred_shifted, target, star_mask, gal_mask)
    assert logs_shift["loss_flux_conserve"] < 1e-4

    # 2x inflated faint star flux triggers both loss_flux_conserve and loss_peak_guard with clean gradients
    pred_inflated = (0.05 + 2.0 * star).view(b, 1, h, w).float().detach().clone().requires_grad_(True)
    loss_inf, logs_inf = loss_fn(pred_inflated, target, star_mask, gal_mask)
    assert logs_inf["loss_flux_conserve"] > 0.5
    assert logs_inf["loss_peak_guard"] > 0.15
    loss_inf.backward()
    assert pred_inflated.grad is not None and torch.isfinite(pred_inflated.grad).all()
    assert float(pred_inflated.grad.abs().sum()) > 0.0


def test_deconv_v14_generator_pedestal_and_hdr_coverage():
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=128,
            channels=1,
            psf_mode="wave_optics",
            n_stars_per_image=32,
            n_galaxies_per_image=4,
            backend="numpy",
            dtype="float32",
            seed=140,
        )
    )
    batch = gen.generate_deconv_batch(8, snr_range=(8.0, 40.0), v11_augment=True)
    assert batch["input"].shape == (8, 1, 128, 128)
    assert batch["target"].shape == (8, 1, 128, 128)
    assert torch.isfinite(batch["input"]).all()
    assert torch.isfinite(batch["target"]).all()
    # Randomized pedestal should span above the old fixed 0.02 pedestal
    meds = [float(torch.median(batch["target"][i])) for i in range(8)]
    assert max(meds) > 0.045
    assert (max(meds) - min(meds)) > 0.015


def test_estimate_image_psf_round_and_elliptical_stars():
    rng = np.random.default_rng(1400)
    h, w = 256, 256
    img = rng.normal(1000.0, 4.0, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    # Inject 25 round Gaussian stars with exact FWHM = 3.2 px (sigma = 3.2 / 2.35482)
    sigma_true = 3.2 / 2.354820045
    for r_idx in range(5):
        for c_idx in range(5):
            cy = 28.0 + r_idx * 48.0
            cx = 28.0 + c_idx * 48.0
            amp = float(rng.uniform(120.0, 400.0))
            img += (amp * np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) / (sigma_true ** 2)))).astype(np.float32)

    est = estimate_image_psf(img)
    assert isinstance(est, PSFEstimate)
    assert est.n_stars_used >= 15
    assert est.median_fwhm_px == pytest.approx(3.2, abs=0.25)
    assert est.median_ellipticity < 0.08

    # Elliptical stars (sig_x = 2.0, sig_y = 1.0 -> e1 = (4-1)/(4+1) = 0.6)
    img_ell = rng.normal(500.0, 2.0, (h, w)).astype(np.float32)
    for r_idx in range(4):
        for c_idx in range(4):
            cy = 36.0 + r_idx * 56.0
            cx = 36.0 + c_idx * 56.0
            img_ell += (200.0 * np.exp(-0.5 * (((xx - cx) / 2.0) ** 2 + ((yy - cy) / 1.0) ** 2))).astype(np.float32)
    est_ell = estimate_image_psf(img_ell)
    assert est_ell.n_stars_used >= 10
    assert est_ell.median_ellipticity > 0.35

    # Empty / all-NaN image returns zero safely
    est_nan = estimate_image_psf(np.full((64, 64), np.nan, dtype=np.float32))
    assert est_nan.n_stars_used == 0 and est_nan.median_fwhm_px == 0.0
