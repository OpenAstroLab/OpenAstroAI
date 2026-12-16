"""Unit tests for aperture photometry evaluation and MultiscaleTGV baseline."""

from __future__ import annotations

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import (
    compute_psnr_db,
    generate_photometry_benchmark_batch,
    measure_aperture_fluxes,
    multiscale_tgv_denoise,
)


def test_aperture_fluxes_recover_noiseless_stars() -> None:
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.full((h, w), 0.05, dtype=np.float64)
    coords = np.array([[32.2, 40.7], [88.4, 92.1], [45.0, 96.0]], dtype=np.float64)
    true_fluxes = np.array([2.5, 6.0, 11.5], dtype=np.float64)

    sigma = 1.2
    for (cy, cx), flux in zip(coords, true_fluxes):
        g = np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / (sigma * sigma))
        g /= np.sum(g)
        img += flux * g

    measured = measure_aperture_fluxes(img, coords, r_ap=5.5, r_in=7.5, r_out=11.0)
    rel_err = np.abs(measured - true_fluxes) / true_fluxes
    assert float(np.max(rel_err)) < 0.005


def test_multiscale_tgv_improves_psnr() -> None:
    rng = np.random.default_rng(12)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    clean = 0.04 + 0.15 * np.exp(-((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (2.0 * 18.0**2))
    clean += 2.0 * np.exp(-((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (2.0 * 1.5**2))
    noisy = clean + rng.normal(0.0, 0.035, size=clean.shape).astype(np.float32)

    clean_t = torch.from_numpy(clean)[None, None, :, :]
    noisy_t = torch.from_numpy(noisy)[None, None, :, :]
    tgv_t = multiscale_tgv_denoise(noisy_t, n_iters=40)

    psnr_noisy = compute_psnr_db(noisy_t, clean_t, asinh_scale=0.05)
    psnr_tgv = compute_psnr_db(tgv_t, clean_t, asinh_scale=0.05)
    assert psnr_tgv > psnr_noisy + 2.0


def test_generate_photometry_benchmark_batch() -> None:
    cfg = AstroDegradationConfig(image_size=256, psf_mode="wave_optics", backend="numpy", seed=5)
    gen = OnlineAstroPairGenerator(cfg)
    batch = generate_photometry_benchmark_batch(gen, batch_size=2, n_probe=12, seed=101)
    assert batch["degraded"].shape == (2, 1, 256, 256)
    assert batch["noiseless_truth"].shape == (2, 1, 256, 256)
    assert batch["star_coords"].shape == (2, 12, 2)
    assert torch.isfinite(batch["degraded"]).all()
    assert torch.isfinite(batch["noiseless_truth"]).all()
