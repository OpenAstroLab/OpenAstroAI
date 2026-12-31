"""Photometry, PSF estimation, real-FITS injection, RGB metrics, and validation report tests."""

from __future__ import annotations

import json
import math
import numpy as np
import pytest
import torch
from openastroai.cli import main as cli_main
from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import (
    compute_psnr_db,
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    evaluate_real_fits_injection,
    generate_photometry_benchmark_batch,
    generate_scientific_report,
    inject_synthetic_stars,
    measure_aperture_fluxes,
    measure_local_annular_bg_bias,
    measure_rgb_star_color_preservation,
    multiscale_tgv_denoise,
)
from openastroai.export import build_release_manifest, export_onnx
from openastroai.io import (
    PSFEstimate,
    PSFFieldEstimate,
    estimate_image_psf,
    estimate_psf_field,
    read_fits,
    write_fits,
)
from openastroai.losses import DeconvCompositeLoss, StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    asinh_stretch,
    asinh_unstretch,
    inflate_mono_to_rgb_state_dict,
)
from openastroai.runtime import AstroModelRunner, AstroPipeline
from pathlib import Path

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


def test_estimate_psf_field_recovers_spatial_gradient():
    rng = np.random.default_rng(200)
    h, w = 256, 256
    img = rng.normal(500.0, 2.0, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    # Left half: sharp round stars (FWHM ~ 2.4 px); right half: wider elliptical stars (FWHM ~ 4.4 px, e1 > 0)
    for r_i in range(5):
        for c_i in range(5):
            cy = 28.0 + r_i * 48.0
            cx = 28.0 + c_i * 48.0
            frac_x = cx / float(w)
            sig_x = (2.2 + 2.4 * frac_x) / 2.354820045
            sig_y = (2.2 + 0.6 * frac_x) / 2.354820045
            img += (250.0 * np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2))).astype(np.float32)

    field = estimate_psf_field(img)
    assert isinstance(field, PSFFieldEstimate)
    assert field.psf_map.shape == (3, h, w) and field.psf_map.dtype == np.float32
    assert field.n_stars_used >= 18
    # Right side FWHM prior should exceed left side FWHM prior
    left_f = float(np.mean(field.psf_map[0, :, :64]))
    right_f = float(np.mean(field.psf_map[0, :, -64:]))
    assert right_f > left_f + 0.08
    # Right side e1 should be significantly positive (sig_x > sig_y)
    assert float(np.mean(field.psf_map[1, :, -64:])) > 0.15


def test_rgb_survivor_bias_reporting_and_extended_scientific_gates(tmp_path: Path):
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    gt = np.zeros((3, 64, 64), dtype=np.float32)
    coords = np.array([[20.0, 20.0], [44.0, 44.0]], dtype=np.float64)
    for cy, cx in coords:
        star = 200.0 * np.exp(-0.5 * (((yy - cy) / 1.2) ** 2 + ((xx - cx) / 1.2) ** 2))
        gt[0] += star * 1.2
        gt[1] += star * 1.0
        gt[2] += star * 0.8

    # Drop one star in output to verify survivor-bias tracking
    out = gt.copy()
    out[:, 36:, 36:] = 0.0
    res = measure_rgb_star_color_preservation(out, gt, coords, min_snr=5.0)
    assert res["n_eligible_stars"] == 2
    assert res["n_rgb_stars"] == 1
    assert res["rgb_star_recovery_pct"] == 50.0

    # Verify generate_scientific_report picks up real_injection and rgb_benchmark gates
    (tmp_path / "real_injection_validation.json").write_text(
        json.dumps(
            {
                "injection": {
                    "summary": {
                        "denoise_signed_flux_bias_pct": -0.30,
                        "starsep_injected_recall_pct": 91.5,
                        "starsep_neg_crater_frac_gt_1sigma": 0.02,
                        "deconv_signed_flux_bias_pct": 0.24,
                        "deconv_centroid_drift_px": 0.061,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "rgb_benchmark.json").write_text(
        json.dumps(
            {
                "m51_true_zrg_no_adc": {
                    "deconv_mono_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.01955,
                        "median_interchannel_centroid_drift_px": 0.03867,
                    },
                    "starsep_mono_indep": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 39,
                        "rgb_star_recovery_pct": 97.5,
                        "median_abs_color_err_mag": 0.09467,
                        "mean_neg_crater_gt_1s": 0.0,
                    },
                    "deconv_rgb_psf_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.02929,
                        "median_interchannel_centroid_drift_px": 0.01088,
                    },
                    "starsep_rgb_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.07397,
                        "mean_neg_crater_gt_1s": 0.0,
                        "median_interchannel_centroid_drift_px": 0.04666,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    rep = generate_scientific_report(tmp_path)
    assert rep["n_checks"] == 18
    assert rep["all_passed"] is True


def test_report_rejects_zero_recovery_missing_crater_and_strict_missing_suites(tmp_path: Path):
    # Counterexample 1: zero-star recovery with 0.0 reported error MUST FAIL
    (tmp_path / "rgb_benchmark.json").write_text(
        json.dumps(
            {
                "m51_true_zrg_no_adc": {
                    "starsep_rgb_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 0,
                        "rgb_star_recovery_pct": 0.0,
                        "median_abs_color_err_mag": 0.0,
                        "median_interchannel_centroid_drift_px": 0.0,
                        "mean_neg_crater_gt_1s": 0.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_zero = generate_scientific_report(tmp_path)
    assert rep_zero["all_passed"] is False
    assert all(not c["passed"] for c in rep_zero["checks"])

    # Counterexample 2: full recovery but missing crater key MUST NOT default to 0.0 PASS
    (tmp_path / "rgb_benchmark.json").write_text(
        json.dumps(
            {
                "m51_true_zrg_no_adc": {
                    "starsep_rgb_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.07,
                        "median_interchannel_centroid_drift_px": 0.04,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_missing_crater = generate_scientific_report(tmp_path)
    assert rep_missing_crater["all_passed"] is False
    crater_checks = [c for c in rep_missing_crater["checks"] if c["metric"] == "m51_mean_neg_crater_gt_1s"]
    assert len(crater_checks) == 1 and crater_checks[0]["passed"] is False and crater_checks[0]["value"] == "MISSING"

    # Counterexample 3: require_all_suites=True rejects incomplete directory
    rep_strict = generate_scientific_report(tmp_path, require_all_suites=True)
    assert rep_strict["all_passed"] is False
    assert any(c["metric"].startswith("report_present:") and not c["passed"] for c in rep_strict["checks"])


def test_deconv_eval_passes_psf_map_and_hdr_onnx_sweep(tmp_path: Path):
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=64,
            channels=1,
            psf_mode="analytic",
            n_stars_per_image=12,
            n_galaxies_per_image=2,
            backend="numpy",
            dtype="float32",
            seed=211,
        )
    )
    seen_psf: list[tuple[int, ...]] = []

    def _fn_3arg(x: torch.Tensor, cond: torch.Tensor, psf_map: torch.Tensor | None = None) -> torch.Tensor:
        if psf_map is not None:
            seen_psf.append(tuple(psf_map.shape))
        return x

    evaluate_deconv_suite(_fn_3arg, gen, n_batches=1, batch_size=1, seed=6000)
    evaluate_corner_coma_stress_test(_fn_3arg, gen, n_batches=1, batch_size=1, seed=7000)
    assert len(seen_psf) >= 4
    assert all(s == (1, 3, 64, 64) for s in seen_psf)

    # Exported ONNX model stays 100% finite across bright-star HDR sweep up to 65504
    cfg = AstroDeconvConfig.from_preset("tiny", in_channels=1, psf_prior_channels=3)
    pt_path = tmp_path / "dec_hdr.pt"
    onnx_path = tmp_path / "dec_hdr.onnx"
    torch.save({"config": cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(cfg).eval().state_dict()}, pt_path)
    export_onnx("deconv", pt_path, onnx_path, tile_size=64, verify=True)

    runner = AstroModelRunner("deconv", onnx_path, backend="onnx", device="cpu")
    tile = np.full((1, 1, 64, 64), 0.05, dtype=np.float32)
    for idx, amp in enumerate((12.8, 100.0, 1000.0, 10000.0, 18000.0, 20000.0, 65504.0)):
        tile[0, 0, 8 + idx * 7, 32] = amp
    out = runner.run_tile(tile, cond=(1.0, 0.85, 0.65), psf_map=np.zeros((1, 3, 64, 64), dtype=np.float32))
    assert np.isfinite(out).all()
