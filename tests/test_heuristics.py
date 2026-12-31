"""Unit tests for zero-PyTorch Heuristic Learning prototypes (bright-star polar cleanup, Sparse GP PSF, noise diagnostics)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

from openastroai.heuristics import (
    BrightStarResidualConfig,
    diagnose_structured_noise,
    estimate_psf_field_sparse_gp,
    extract_isolated_star_morphologies,
    subtract_bright_star_residuals,
)
from openastroai.io import detect_input_domain, estimate_psf_field
from openastroai.runtime import _star_residual


def test_heuristics_has_zero_torch_dependency() -> None:
    import ast
    from pathlib import Path

    h_dir = Path(__file__).resolve().parents[1] / "src" / "openastroai" / "heuristics"
    py_files = sorted(h_dir.glob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("torch", "cv2")), f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("torch", "cv2")), f"{path.name} imports from {node.module}"

    # Real isolated subprocess test with BOTH torch and cv2 hard-blocked at import time
    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.') or fullname == 'cv2' or fullname.startswith('cv2.'):\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import openastroai\n"
        "from openastroai.heuristics import (\n"
        "    BrightStarResidualConfig, subtract_bright_star_residuals,\n"
        "    extract_isolated_star_morphologies, estimate_psf_field_sparse_gp,\n"
        "    diagnose_structured_noise,\n"
        ")\n"
        "assert 'torch' not in sys.modules and 'cv2' not in sys.modules\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK" in proc.stdout


def test_bright_star_polar_and_symmetric_spike_subtraction_and_nebula_preservation() -> None:
    rng = np.random.default_rng(3101)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Background sky + one-sided bright nebula cloud (must NOT be subtracted!)
    sky = rng.normal(0.05, 0.004, size=(h, w)).astype(np.float32)
    nebula = 0.20 * np.exp(-0.5 * (((yy - 100.0) / 28.0) ** 2 + ((xx - 195.0) / 22.0) ** 2)).astype(np.float32)
    bg_true = sky + nebula

    # Inject a bright saturated star at (128, 128) with:
    # - core (already removed cleanly into stars_nn)
    # - eccentric r=16 px & r=56 px reflection rings (remaining in starless_nn)
    # - 4-vane rotated (25 deg) long diffraction spikes (remaining in starless_nn)
    cy, cx = 128.0, 128.0
    dy, dx = yy - cy, xx - cx
    rr = np.sqrt(dx * dx + dy * dy)
    core = np.minimum(8.0 * np.exp(-0.5 * (rr / 2.6) ** 2), 3.5).astype(np.float32)

    rr_ecc = np.sqrt((dx - 2.0) ** 2 + (dy + 1.5) ** 2)
    ring16 = (0.08 * np.exp(-0.5 * ((rr_ecc - 16.0) / 2.6) ** 2)).astype(np.float32)
    ring56 = (0.04 * np.exp(-0.5 * ((rr_ecc - 56.0) / 5.5) ** 2)).astype(np.float32)

    ang = math.radians(25.0)
    u1 = dx * math.cos(ang) + dy * math.sin(ang)
    v1 = -dx * math.sin(ang) + dy * math.cos(ang)
    u2 = -dx * math.sin(ang) + dy * math.cos(ang)
    v2 = dx * math.cos(ang) + dy * math.sin(ang)
    sp1 = 0.24 * np.exp(-0.5 * (v1 / 0.9) ** 2) * np.exp(-np.abs(u1) / 42.0) * (np.abs(u1) <= 85.0)
    sp2 = 0.24 * np.exp(-0.5 * (v2 / 0.9) ** 2) * np.exp(-np.abs(u2) / 42.0) * (np.abs(u2) <= 85.0)
    spikes = ((sp1 + sp2) * (rr >= 5.0)).astype(np.float32)

    img = bg_true + core + ring16 + ring56 + spikes
    # Simulate StarSep-Mono v3.0 output where core was removed cleanly but rings & spikes remain
    starless_nn = bg_true + ring16 + ring56 + spikes

    res = subtract_bright_star_residuals(img, starless_nn, config=BrightStarResidualConfig(enabled=True))
    assert res.n_bright_anchors == 1
    assert res.n_halos_subtracted == 1
    assert res.n_spikes_subtracted == 1

    # Check ring56, ring16, and spike tips are strongly reduced
    m_r56 = np.abs(rr_ecc - 56.0) <= 4.0
    m_r16 = np.abs(rr_ecc - 16.0) <= 2.5
    m_sp = ((np.abs(v1) <= 1.2) & (np.abs(u1) >= 25.0) & (np.abs(u1) <= 78.0)) | (
        (np.abs(v2) <= 1.2) & (np.abs(u2) >= 25.0) & (np.abs(u2) <= 78.0)
    )
    resid = np.abs(res.starless - bg_true)
    assert float(np.median(resid[m_r56] / np.maximum(ring56[m_r56], 1e-6))) < 0.30
    assert float(np.median(resid[m_r16] / np.maximum(ring16[m_r16], 1e-6))) < 0.30
    assert float(np.median(resid[m_sp] / np.maximum(spikes[m_sp], 1e-6))) < 0.25

    # One-sided bright nebula cloud far from ring/spikes must remain intact
    m_neb = (nebula > 0.10) & (~m_r56) & (~m_r16) & (~m_sp)
    assert float(np.median(np.abs(res.starless[m_neb] - bg_true[m_neb]))) < 0.005

    # Exact float32 reversibility after _star_residual
    sl_copy = res.starless.copy()
    stars_out = _star_residual(img, sl_copy)
    np.testing.assert_array_equal(sl_copy + stars_out, img)
    assert res.subtraction_mask.shape == img.shape and res.subtraction_mask.dtype == bool
    assert bool(np.any(res.subtraction_mask[m_r56]))

    # P0 regression: enabled=False must be an exact no-op even on direct calls (protects concentric planetary nebulae)
    res_off = subtract_bright_star_residuals(img, starless_nn, config=BrightStarResidualConfig(enabled=False))
    np.testing.assert_array_equal(res_off.starless, starless_nn)
    assert float(np.max(np.abs(res_off.residual_removed))) == 0.0
    assert not bool(np.any(res_off.subtraction_mask))

    # P2 regression: max_bright_stars=0 and max_spike_rays=0 strictly honor zero cap; NaN input stays finite-safe
    res_zero = subtract_bright_star_residuals(
        img, starless_nn, config=BrightStarResidualConfig(enabled=True, max_bright_stars=0)
    )
    assert res_zero.n_bright_anchors == 0
    res_no_sp = subtract_bright_star_residuals(
        img, starless_nn, config=BrightStarResidualConfig(enabled=True, max_spike_rays=0)
    )
    assert res_no_sp.n_spikes_subtracted == 0
    img_nan = img.copy()
    img_nan[10, 10] = np.nan
    res_nan = subtract_bright_star_residuals(img_nan, starless_nn, config=BrightStarResidualConfig(enabled=True))
    assert np.isfinite(res_nan.residual_removed).all() and res_nan.residual_removed[10, 10] == 0.0


def test_sparse_gp_psf_field_rejects_galaxies_recovers_coma_and_tracks_uncertainty() -> None:
    rng = np.random.default_rng(3102)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = rng.normal(0.05, 0.003, size=(h, w))

    # True spatially varying PSF field: strong 4th-order corner coma + tilt (e1, e2, FWHM)
    # Leave top-left quadrant starless to test uncertainty & non-explosive corner extrapolation!
    def _true_psf_params(py: float, px: float) -> tuple[float, float, float]:
        ny = (py / (h - 1)) * 2.0 - 1.0
        nx = (px / (w - 1)) * 2.0 - 1.0
        r2 = nx * nx + ny * ny
        fwhm = 2.4 + 2.4 * (r2 ** 1.5) + 0.5 * nx
        e1 = np.clip(0.32 * (nx * nx - ny * ny), -0.70, 0.70)
        e2 = np.clip(0.64 * (nx * ny), -0.70, 0.70)
        return float(fwhm), float(e1), float(e2)

    # Plant 45 isolated stars across 3 quadrants (top-left deliberately empty)
    for _ in range(55):
        cy = float(rng.uniform(24, h - 24))
        cx = float(rng.uniform(24, w - 24))
        if cy < h * 0.45 and cx < w * 0.45:
            continue
        fwhm, e1, e2 = _true_psf_params(cy, cx)
        ell = math.hypot(e1, e2)
        ang = 0.5 * math.atan2(e2, e1)
        sig = fwhm / 2.354820045
        sig_a = sig * math.sqrt(1.0 + ell)
        sig_b = sig * math.sqrt(max(1.0 - ell, 0.12))
        y0, y1 = max(0, int(cy) - 18), min(h, int(cy) + 19)
        x0, x1 = max(0, int(cx) - 18), min(w, int(cx) + 19)
        dy = yy[y0:y1, x0:x1] - cy
        dx = xx[y0:y1, x0:x1] - cx
        u = math.cos(ang) * dx + math.sin(ang) * dy
        v = -math.sin(ang) * dx + math.cos(ang) * dy
        amp = float(rng.uniform(0.35, 1.2))
        img[y0:y1, x0:x1] += amp * np.exp(-0.5 * ((u / sig_a) ** 2 + (v / sig_b) ** 2))

    # Plant 6 extended elliptical galaxy interlopers (wide exponential/Sérsic wings)
    for gx, gy in [(120, 380), (260, 260), (350, 140), (400, 300), (200, 420), (310, 400)]:
        dy = yy[gy - 22 : gy + 23, gx - 22 : gx + 23] - gy
        dx = xx[gy - 22 : gy + 23, gx - 22 : gx + 23] - gx
        r_e = np.sqrt((dx / 6.5) ** 2 + (dy / 2.2) ** 2)
        img[gy - 22 : gy + 23, gx - 22 : gx + 23] += 0.30 * np.exp(-r_e)

    stars = extract_isolated_star_morphologies(img, snr_threshold=10.0)
    assert len(stars) >= 20

    est_gp = estimate_psf_field(img.astype(np.float32), method="sparse_gp")
    assert est_gp.method == "sparse_gp"
    assert est_gp.psf_map.shape == (3, h, w)
    assert est_gp.psf_std_map is not None and est_gp.psf_std_map.shape == (3, h, w)
    assert est_gp.gp_lengthscale is not None
    # Unobserved top-left corner must have higher posterior uncertainty than populated bottom-right corner
    std_empty = float(np.mean(est_gp.psf_std_map[0, :64, :64]))
    std_pop = float(np.mean(est_gp.psf_std_map[0, -96:, -96:]))
    assert std_empty > std_pop
    # Observed bottom-right corner (e2 > 0, fwhm elevated) must recover sign and magnitude accurately
    f_br = float(est_gp.psf_map[0, -40, -40]) * 8.0
    e2_br = float(est_gp.psf_map[2, -40, -40])
    assert f_br > 4.0 and e2_br > 0.25
    # Joint ellipticity norm must stay strictly < 1.0 everywhere
    assert float(np.max(np.hypot(est_gp.psf_map[1], est_gp.psf_map[2]))) <= 0.8501

    # P0 regression: exact sig_w_used adaptive-window deconvolution vs frozen-model sigma_w=4.5 encoding contract
    yy1, xx1 = np.mgrid[0:64, 0:64].astype(np.float64)
    sig0 = 6.0 / 2.354820045
    sa, sb = sig0 * math.sqrt(1.60), sig0 * math.sqrt(0.40)
    star_ideal = (0.05 + 2.0 * np.exp(-0.5 * (((xx1 - 32.0) / sa) ** 2 + ((yy1 - 32.0) / sb) ** 2))).astype(np.float32)
    star_ideal += rng.normal(0.0, 1e-4, size=star_ideal.shape).astype(np.float32)
    m_phys = extract_isolated_star_morphologies(star_ideal, snr_threshold=10.0, psf_encoding="physical")
    m_mod = extract_isolated_star_morphologies(star_ideal, snr_threshold=10.0, psf_encoding="model")
    assert len(m_phys) == 1 and len(m_mod) == 1
    assert abs(m_phys[0].fwhm_px - 6.0) < 0.15
    assert abs(m_phys[0].e1 - 0.60) < 0.03
    # Frozen Deconv model sigma_w=4.5 weighted ellipticity for (FWHM=6, e=0.6) is ~0.498
    assert abs(m_mod[0].e1 - 0.498) < 0.02

    # P1 regression: few-star fallback reports fallback method & consistent corner_ellipticity (not raw star ell)
    two_stars = rng.normal(0.05, 0.001, size=(128, 128)).astype(np.float64)
    y2, x2 = np.mgrid[0:128, 0:128].astype(np.float64)
    s2 = 3.5 / 2.354820045
    sa2, sb2 = s2 * math.sqrt(1.6), s2 * math.sqrt(0.4)
    two_stars += 1.5 * np.exp(-0.5 * (((x2 - 40.0) / sa2) ** 2 + ((y2 - 64.0) / sb2) ** 2))
    two_stars += 1.5 * np.exp(-0.5 * (((x2 - 88.0) / sb2) ** 2 + ((y2 - 64.0) / sa2) ** 2))
    est_few = estimate_psf_field(two_stars.astype(np.float32), method="sparse_gp")
    assert est_few.method == "sparse_gp_fallback_const"
    assert est_few.corner_ellipticity < 0.05

    # P1 regression: all-NaN RGB channel must not poison estimate_psf_field or detect_input_domain
    rgb_nan = np.stack([img.astype(np.float32), np.full_like(img, np.nan, dtype=np.float32), img.astype(np.float32)], axis=0)
    est_rgb = estimate_psf_field(rgb_nan, method="sparse_gp", return_std=False)
    assert est_rgb.n_stars_used >= 20 and est_rgb.psf_std_map is None
    dom_rgb = detect_input_domain(rgb_nan, check_structured_noise=True)
    assert dom_rgb.dynamic_snr > 0.0


def test_structured_noise_diagnostician_sensitivity_and_white_specificity() -> None:
    rng = np.random.default_rng(3103)
    h, w = 512, 512
    base_white = rng.normal(0.05, 0.01, size=(h, w)).astype(np.float32)

    # 1) Pure white noise -> zero false alarms
    d_white = diagnose_structured_noise(base_white)
    assert d_white.detected_modes == ()
    assert d_white.row_banding_ratio < 2.2
    assert d_white.mottle_excess_ratio < 1.35

    # 2) Mild 1-px correlated drizzle noise + single localized bright galaxy -> zero false alarms
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    drizzle = 0.6 * base_white + 0.4 * gaussian_filter(base_white, sigma=0.7)
    drizzle += (0.8 * np.exp(-0.5 * (((yy - 256.0) / 14.0) ** 2 + ((xx - 256.0) / 60.0) ** 2))).astype(np.float32)
    d_driz = diagnose_structured_noise(drizzle)
    assert "row_banding" not in d_driz.detected_modes
    assert "walking" not in d_driz.detected_modes
    assert "mottle" not in d_driz.detected_modes

    # 3) Horizontal row banding (1.0 sigma) -> detected cleanly
    rb = rng.normal(0.0, 0.01, size=(h, 1)).astype(np.float32)
    d_band = diagnose_structured_noise(base_white + rb)
    assert "row_banding" in d_band.detected_modes
    assert d_band.row_banding_ratio > 8.0

    # 4) Diagonal walking noise at 45 deg (1.2 sigma) -> detected with accurate angle
    raw_w = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    walk = sum(np.roll(np.roll(raw_w, k, axis=0), k, axis=1) for k in range(11))
    walk = (walk - np.mean(walk)) / np.std(walk) * 0.012
    d_walk = diagnose_structured_noise(base_white + walk)
    assert "walking" in d_walk.detected_modes
    assert d_walk.walking_angle_deg is not None
    # 45 deg walking noise (circular distance mod 180)
    ang_err = min(abs(d_walk.walking_angle_deg - 45.0), 180.0 - abs(d_walk.walking_angle_deg - 45.0))
    assert ang_err <= 15.0

    # 5) Low-frequency mottle (sigma=5 px, 1.2 sigma) -> detected cleanly & wired into detect_input_domain
    mot = gaussian_filter(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), sigma=5.0)
    mot = (mot - np.mean(mot)) / np.std(mot) * 0.012
    dom = detect_input_domain(base_white + mot, check_structured_noise=True)
    assert dom.structured_noise is not None
    assert "mottle" in dom.structured_noise.detected_modes

    # 6) P0 regression: exact discrete DoG kernel normalization matches direct 2D impulse norm
    from openastroai.heuristics.noise_diagnostics import _discrete_dog_white_std

    imp2d = np.zeros((129, 129), dtype=np.float64)
    imp2d[64, 64] = 1.0
    k_ref = gaussian_filter(imp2d, sigma=1.5, mode="constant") - gaussian_filter(imp2d, sigma=4.0, mode="constant")
    k_mot = gaussian_filter(imp2d, sigma=4.0, mode="constant") - gaussian_filter(imp2d, sigma=14.0, mode="constant")
    assert abs(_discrete_dog_white_std(1.5, 4.0) - float(np.linalg.norm(k_ref))) < 1e-12
    assert abs(_discrete_dog_white_std(4.0, 14.0) - float(np.linalg.norm(k_mot))) < 1e-12

    # 7) P0 regression: small images (32x32) never duplicate blocks or trigger false walking alarms (0/128)
    fp_small = 0
    for s in range(128):
        small_w = np.random.default_rng(7000 + s).normal(0.05, 0.01, size=(32, 32)).astype(np.float32)
        ds = diagnose_structured_noise(small_w)
        if ds.detected_modes:
            fp_small += 1
        assert ds.status == "insufficient_blocks"
    assert fp_small == 0

    # 8) P1 regression: single-channel RGB walking noise is detected per channel without cross-channel dilution
    rgb_walk = np.stack(
        [
            rng.normal(0.05, 0.01, size=(h, w)).astype(np.float32),
            rng.normal(0.05, 0.01, size=(h, w)).astype(np.float32),
            (base_white + walk).astype(np.float32),
        ],
        axis=0,
    )
    d_rgb_w = diagnose_structured_noise(rgb_walk)
    assert "walking" in d_rgb_w.detected_modes
    assert d_rgb_w.walking_angle_deg is not None


def test_runtime_opt_in_hooks_for_bright_star_cleanup_and_sparse_gp(tmp_path) -> None:
    from dataclasses import asdict
    import torch
    from openastroai.models import (
        AstroDeconvConfig,
        AstroDeconvNAFNet,
        AstroStarSepConfig,
        AstroStarSepNet,
    )
    from openastroai.runtime import AstroModelRunner

    # 1) StarSep runner with opt-in bright_star_cleanup=True preserves exact float32 reversibility
    sep_cfg = AstroStarSepConfig(
        in_channels=1,
        width=8,
        enc_blk_nums=(1, 1),
        middle_blk_num=1,
        dec_starless_blk_nums=(1, 1),
        dec_mask_blk_nums=(1, 1),
    )
    sep_model = AstroStarSepNet(sep_cfg)
    sep_ckpt = tmp_path / "starsep_tiny.pt"
    torch.save({"model_state_dict": sep_model.state_dict(), "config": asdict(sep_cfg)}, sep_ckpt)
    sep_runner = AstroModelRunner(task="starsep", model_path=sep_ckpt, backend="pytorch", device="cpu")
    rng = np.random.default_rng(3104)
    img = rng.normal(100.0, 2.0, size=(160, 160)).astype(np.float32)
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
    for cy in (30, 80, 130):
        for cx in (30, 80, 130):
            img += (160.0 * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / (1.35 ** 2))).astype(np.float32)
    out = sep_runner.run_array(
        img,
        normalize="auto",
        bright_star_cleanup=True,
        check_structured_noise=True,
        tile_size=128,
        overlap=16,
    )
    assert isinstance(out, dict)
    assert sep_runner.last_bright_star_cleanup is not None
    assert sep_runner.last_domain_check is not None and sep_runner.last_domain_check.structured_noise is not None
    np.testing.assert_array_equal(out["starless"] + out["stars"], img)

    # 2) Deconv+PSF runner with opt-in psf_method="sparse_gp" records sparse_gp PSF estimate without 60MP std RAM bloat
    dec_cfg = AstroDeconvConfig(
        in_channels=1,
        width=8,
        enc_blk_nums=(1, 1),
        middle_blk_num=1,
        dec_blk_nums=(1, 1),
        psf_prior_channels=3,
    )
    dec_model = AstroDeconvNAFNet(dec_cfg)
    dec_ckpt = tmp_path / "deconv_tiny.pt"
    torch.save({"model_state_dict": dec_model.state_dict(), "config": asdict(dec_cfg)}, dec_ckpt)
    dec_runner = AstroModelRunner(task="deconv", model_path=dec_ckpt, backend="pytorch", device="cpu")
    out_dec = dec_runner.run_array(img, normalize="auto", psf_method="sparse_gp", tile_size=128, overlap=16)
    assert isinstance(out_dec, np.ndarray) and out_dec.shape == img.shape
    assert dec_runner.last_psf_field is not None
    assert dec_runner.last_psf_field.method == "sparse_gp"
    assert dec_runner.last_psf_field.psf_std_map is None
