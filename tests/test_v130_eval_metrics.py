"""Unit tests for v1.3.0 real-FITS star injection, local annular dark-hole, and RGB star-color metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openastroai.eval import (
    evaluate_real_fits_injection,
    inject_synthetic_stars,
    measure_aperture_fluxes,
    measure_local_annular_bg_bias,
    measure_rgb_star_color_preservation,
)


def _make_gaussian_star_grid(h: int, w: int, coords: list[tuple[float, float]], amp: float = 5.0, sigma: float = 1.5) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w), dtype=np.float64)
    for cy, cx in coords:
        img += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma))
    return img


def test_measure_local_annular_bg_bias_detects_craters_and_halos() -> None:
    rng = np.random.default_rng(1301)
    sky_sigma = 0.01
    gt = (0.25 + rng.normal(0.0, sky_sigma, size=(128, 128))).astype(np.float64)
    coords = np.array([[40.0, 40.0], [88.0, 88.0]], dtype=np.float64)

    # 1. Clean identical background -> zero bias
    clean_res = measure_local_annular_bg_bias(gt, gt, coords, fwhm_px=3.0, sky_sigma=sky_sigma)
    assert clean_res["n_measured"] == 2
    assert clean_res["median_abs_local_bias_sigma"] == 0.0
    assert clean_res["neg_crater_frac_gt_1sigma"] == 0.0
    assert clean_res["pos_halo_frac_gt_1sigma"] == 0.0

    # 2. Punched annular dark craters (-0.04 ADU = -4.0 sigma)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    sl_crater = gt.copy()
    sl_halo = gt.copy()
    for cy, cx in coords:
        rr = np.hypot(yy - cy, xx - cx)
        mask = rr <= 8.0
        sl_crater[mask] -= 4.0 * sky_sigma
        sl_halo[mask] += 4.0 * sky_sigma

    crater_res = measure_local_annular_bg_bias(sl_crater, gt, coords, fwhm_px=3.0, sky_sigma=sky_sigma)
    assert crater_res["median_signed_local_bias_sigma"] < -2.5
    assert crater_res["neg_crater_frac_gt_1sigma"] == 1.0
    assert crater_res["pos_halo_frac_gt_1sigma"] == 0.0

    halo_res = measure_local_annular_bg_bias(sl_halo, gt, coords, fwhm_px=3.0, sky_sigma=sky_sigma)
    assert halo_res["median_signed_local_bias_sigma"] > 2.5
    assert halo_res["pos_halo_frac_gt_1sigma"] == 1.0
    assert halo_res["neg_crater_frac_gt_1sigma"] == 0.0


def test_measure_rgb_star_color_preservation_mag_and_centroid_drift() -> None:
    rng = np.random.default_rng(1302)
    coords_list = [(32.25, 32.5), (96.0, 96.0)]
    coords = np.array(coords_list, dtype=np.float64)
    bg = rng.normal(0.05, 0.002, size=(3, 128, 128)).astype(np.float64)
    stars = _make_gaussian_star_grid(128, 128, coords_list, amp=2.0, sigma=1.6)
    rgb_gt = bg + stars[None, :, :]

    # 1. Exact identity
    res_id = measure_rgb_star_color_preservation(rgb_gt, rgb_gt, coords)
    assert res_id["n_rgb_stars"] == 2
    assert res_id["median_abs_color_err_mag"] == 0.0
    assert res_id["median_interchannel_centroid_drift_px"] == 0.0

    # 2. Attenuate R channel star excess by 0.90 -> -2.5 * log10(0.90) ~= 0.1144 mag
    rgb_att = rgb_gt.copy()
    rgb_att[0] = bg[0] + 0.90 * stars
    res_att = measure_rgb_star_color_preservation(rgb_att, rgb_gt, coords)
    expected_mag = abs(-2.5 * math.log10(0.90))
    assert res_att["median_abs_color_err_mag"] == pytest.approx(expected_mag, abs=5e-3)
    assert res_att["median_interchannel_centroid_drift_px"] == pytest.approx(0.0, abs=1e-3)

    # 3. Shift R channel star center by +0.25 px in X
    shifted_coords = [(y, x + 0.25) for y, x in coords_list]
    rgb_shift = rgb_gt.copy()
    rgb_shift[0] = bg[0] + _make_gaussian_star_grid(128, 128, shifted_coords, amp=2.0, sigma=1.6)
    res_shift = measure_rgb_star_color_preservation(rgb_shift, rgb_gt, coords)
    assert res_shift["median_interchannel_centroid_drift_px"] == pytest.approx(0.25, abs=0.03)


def test_inject_synthetic_stars_and_evaluate_real_fits_injection() -> None:
    rng = np.random.default_rng(1303)
    frame_a = rng.normal(1000.0, 10.0, size=(160, 160)).astype(np.float32)
    frame_b = rng.normal(0.05, 0.004, size=(160, 160)).astype(np.float32)

    inj, star_layer, coords, true_fluxes, fwhms = inject_synthetic_stars(
        frame_a,
        n_stars=12,
        fwhm_range=(2.5, 3.8),
        snr_range=(30.0, 120.0),
        seed=1304,
    )
    assert inj.shape == frame_a.shape and inj.dtype == np.float32
    assert star_layer.shape == frame_a.shape
    assert len(coords) == 12
    assert np.all((fwhms >= 2.5) & (fwhms <= 3.8))
    measured_clean = measure_aperture_fluxes(star_layer, coords, r_ap=5.5, r_in=7.5, r_out=11.0)
    np.testing.assert_allclose(measured_clean, true_fluxes, rtol=1e-4)

    class _MockPipeline:
        def denoise(self, arr, **_kwargs):
            return np.asarray(arr, dtype=np.float32)

        def deconv(self, arr, **_kwargs):
            return np.asarray(arr, dtype=np.float32)

        def starsep(self, arr, **_kwargs):
            arr_f = np.asarray(arr, dtype=np.float32)
            bg = float(np.median(arr_f))
            sig = max(float(np.std(arr_f[arr_f < np.percentile(arr_f, 70)])), 1e-6)
            excess = np.where(arr_f > np.float32(bg + 2.2 * sig), arr_f - np.float32(bg), np.float32(0.0))
            starless = arr_f - excess
            return {"starless": starless, "stars": excess}

    report = evaluate_real_fits_injection(
        _MockPipeline(),
        {"a": frame_a, "b": frame_b},
        n_stars_per_frame=8,
        seed=1305,
    )
    assert report["n_frames"] == 2
    assert report["n_total_injected_stars"] == 16
    summary = report["summary"]
    assert summary["denoise_signed_flux_bias_pct"] == pytest.approx(0.0, abs=1e-4)
    assert summary["denoise_centroid_drift_px"] == pytest.approx(0.0, abs=1e-4)
    assert summary["starsep_max_rel_reversible_residual"] == 0.0
    assert summary["starsep_injected_recall_pct"] >= 90.0
    assert summary["starsep_median_abs_local_bias_sigma"] < 0.2
