"""Photometric linearity, PSNR, and isolated star calibration benchmarks."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch

from openastroai.data.generator import _scatter_add, _to_torch
from openastroai.models.denoise_nafnet import asinh_stretch

from .baselines import multiscale_tgv_denoise


def compute_psnr_db(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    asinh_scale: float | None = 0.05,
) -> float:
    """Compute mean batch PSNR (dB) either in Asinh domain or 32-bit linear flux domain."""
    p = pred.float()
    t = target.float().to(p.device)
    if asinh_scale is not None:
        p = asinh_stretch(p, asinh_scale)
        t = asinh_stretch(t, asinh_scale)
    mse = ((p - t) ** 2).mean(dim=(-3, -2, -1)).clamp_min(1e-12)
    peak = (t.amax(dim=(-3, -2, -1)) - t.amin(dim=(-3, -2, -1))).clamp_min(1e-3)
    psnr = 20.0 * torch.log10(peak) - 10.0 * torch.log10(mse)
    return float(psnr.mean().item())


def measure_aperture_fluxes(
    image_2d: Any,
    coords_yx: Any,
    *,
    r_ap: float = 5.5,
    r_in: float = 7.5,
    r_out: float = 11.0,
) -> np.ndarray:
    """Measure local sky-subtracted circular aperture fluxes at ``coords_yx`` ``(N, 2)``."""
    img = np.asarray(
        image_2d.detach().cpu().numpy() if isinstance(image_2d, torch.Tensor) else image_2d,
        dtype=np.float64,
    )
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {img.shape}")
    coords = np.asarray(coords_yx, dtype=np.float64)
    h, w = img.shape
    pad = int(math.ceil(r_out)) + 1
    fluxes = np.empty(len(coords), dtype=np.float64)

    for idx, (cy, cx) in enumerate(coords):
        iy = int(round(cy))
        ix = int(round(cx))
        y0 = max(0, iy - pad)
        y1 = min(h, iy + pad + 1)
        x0 = max(0, ix - pad)
        x1 = min(w, ix + pad + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        patch = img[y0:y1, x0:x1]

        ap_mask = rr <= r_ap
        ann_mask = (rr >= r_in) & (rr <= r_out)
        sky = float(np.median(patch[ann_mask])) if np.any(ann_mask) else 0.0
        fluxes[idx] = float(np.sum(patch[ap_mask] - sky))

    return fluxes


def generate_photometry_benchmark_batch(
    generator: Any,
    *,
    batch_size: int = 8,
    n_probe: int = 24,
    seed: int = 1000,
) -> dict[str, Any]:
    """Generate held-out wave-optics scenes with isolated calibration stars of known flux."""
    xp = generator.xp
    dt = generator.dt
    cfg = generator.config
    h = w = int(cfg.image_size)

    rng_np = np.random.default_rng(seed)
    p_xp, p_np = generator._sample_params_xp(batch_size, None)

    # Jittered isolated grid positions (4x6 = 24) keeping >= 32 px margin and spacing
    cols = 6
    rows = max(1, (n_probe + cols - 1) // cols)
    gy = np.linspace(36.0, h - 36.0, rows)
    gx = np.linspace(36.0, w - 36.0, cols)
    grid_y, grid_x = np.meshgrid(gy, gx, indexing="ij")
    base_coords = np.stack([grid_y.ravel(), grid_x.ravel()], axis=1)[:n_probe]

    coords_np = np.empty((batch_size, n_probe, 2), dtype=np.float64)
    flux_np = rng_np.uniform(0.6, 12.0, size=(batch_size, n_probe)).astype(np.float64)
    for b in range(batch_size):
        coords_np[b] = base_coords + rng_np.uniform(-4.0, 4.0, size=(n_probe, 2))

    # Render nebula/dust + ObsCU galaxies + isolated probe stars (with subpixel scatter)
    canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
    batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]

    cy_xp = xp.asarray(coords_np[:, :, 0], dtype=dt)
    cx_xp = xp.asarray(coords_np[:, :, 1], dtype=dt)
    fl_xp = xp.asarray(flux_np, dtype=dt)

    ix = xp.floor(cx_xp).astype(xp.int64)
    iy = xp.floor(cy_xp).astype(xp.int64)
    fx = cx_xp - ix.astype(dt)
    fy = cy_xp - iy.astype(dt)
    base_idx = batch_offsets + iy * w + ix
    _scatter_add(xp, canvas_flat, base_idx.ravel(), (fl_xp * (1.0 - fx) * (1.0 - fy)).ravel())
    _scatter_add(xp, canvas_flat, (base_idx + 1).ravel(), (fl_xp * fx * (1.0 - fy)).ravel())
    _scatter_add(xp, canvas_flat, (base_idx + w).ravel(), (fl_xp * (1.0 - fx) * fy).ravel())
    _scatter_add(xp, canvas_flat, (base_idx + w + 1).ravel(), (fl_xp * fx * fy).ravel())

    probe_field = canvas_flat.reshape(batch_size, h, w)
    nebula, transmission = generator._render_nebula_and_dust(batch_size)
    # Apply dust transmission to nebula only so injected probe star true flux stays exact
    clean_2d = probe_field + nebula * transmission + dt(cfg.sky_pedestal)

    if generator.wave_optics is not None:
        corner_psfs = generator.wave_optics.generate_corner_psfs(batch_size, p_xp, generator.rng)
    else:
        corner_psfs = generator._build_corner_psfs(batch_size, p_xp)

    noiseless_2d = generator._convolve_spatially_varying(clean_2d, corner_psfs)
    degraded_2d = generator._apply_sensor_noise(noiseless_2d, p_xp)

    return {
        "degraded": _to_torch(degraded_2d[:, None, :, :], xp),
        "noiseless_truth": _to_torch(noiseless_2d[:, None, :, :], xp),
        "star_coords": coords_np,
        "star_fluxes_injected": flux_np,
        "params": p_np,
    }


@torch.no_grad()
def evaluate_denoise_suite(
    denoise_fn: Callable[[torch.Tensor], torch.Tensor],
    generator: Any,
    *,
    n_batches: int = 4,
    batch_size: int = 8,
    seed: int = 1000,
    asinh_scale: float = 0.05,
) -> dict[str, float]:
    """Compare ``denoise_fn`` against ``MultiscaleTGV`` on PSNR and isolated star photometry."""
    model_asinh_psnrs: list[float] = []
    tgv_asinh_psnrs: list[float] = []
    model_lin_psnrs: list[float] = []
    tgv_lin_psnrs: list[float] = []
    noisy_asinh_psnrs: list[float] = []

    flux_pred_all: list[np.ndarray] = []
    flux_tgv_all: list[np.ndarray] = []
    flux_noisy_all: list[np.ndarray] = []
    flux_truth_all: list[np.ndarray] = []
    snr_all: list[np.ndarray] = []

    for b_idx in range(n_batches):
        batch = generate_photometry_benchmark_batch(
            generator,
            batch_size=batch_size,
            seed=seed + b_idx * 17,
        )
        noisy = batch["degraded"]
        truth = batch["noiseless_truth"]

        pred = denoise_fn(noisy)
        tgv = multiscale_tgv_denoise(noisy, asinh_scale=asinh_scale)

        noisy_asinh_psnrs.append(compute_psnr_db(noisy, truth, asinh_scale=asinh_scale))
        model_asinh_psnrs.append(compute_psnr_db(pred, truth, asinh_scale=asinh_scale))
        tgv_asinh_psnrs.append(compute_psnr_db(tgv, truth, asinh_scale=asinh_scale))
        model_lin_psnrs.append(compute_psnr_db(pred, truth, asinh_scale=None))
        tgv_lin_psnrs.append(compute_psnr_db(tgv, truth, asinh_scale=None))

        pred_np = pred[:, 0].detach().cpu().numpy()
        tgv_np = tgv[:, 0].detach().cpu().numpy()
        noisy_np = noisy[:, 0].detach().cpu().numpy()
        truth_np = truth[:, 0].detach().cpu().numpy()
        coords = batch["star_coords"]
        snr_batch = batch["params"]["snr_db"]

        for i in range(batch_size):
            f_p = measure_aperture_fluxes(pred_np[i], coords[i])
            f_g = measure_aperture_fluxes(tgv_np[i], coords[i])
            f_n = measure_aperture_fluxes(noisy_np[i], coords[i])
            f_t = measure_aperture_fluxes(truth_np[i], coords[i])
            valid = f_t > 0.1
            flux_pred_all.append(f_p[valid])
            flux_tgv_all.append(f_g[valid])
            flux_noisy_all.append(f_n[valid])
            flux_truth_all.append(f_t[valid])
            snr_all.append(np.full(int(np.sum(valid)), float(snr_batch[i]), dtype=np.float64))

    fp = np.concatenate(flux_pred_all)
    fg = np.concatenate(flux_tgv_all)
    fn = np.concatenate(flux_noisy_all)
    ft = np.concatenate(flux_truth_all)
    snrs = np.concatenate(snr_all)

    def _phot_stats(f_est: np.ndarray, f_ref: np.ndarray) -> tuple[float, float, float]:
        rel = (f_est - f_ref) / f_ref
        ss_res = float(np.sum((f_est - f_ref) ** 2))
        ss_tot = float(np.sum((f_ref - np.mean(f_ref)) ** 2))
        r2_val = 1.0 - ss_res / max(ss_tot, 1e-12)
        return float(np.median(np.abs(rel)) * 100.0), float(np.median(rel) * 100.0), r2_val

    med_abs, med_signed, r2 = _phot_stats(fp, ft)
    _, tgv_signed, _ = _phot_stats(fg, ft)

    cal_mask = snrs >= 20.0
    if np.any(cal_mask):
        cal_abs, cal_signed, cal_r2 = _phot_stats(fp[cal_mask], ft[cal_mask])
        _, cal_tgv_signed, _ = _phot_stats(fg[cal_mask], ft[cal_mask])
        cal_noisy_abs, _, _ = _phot_stats(fn[cal_mask], ft[cal_mask])
    else:
        cal_abs = cal_signed = cal_r2 = cal_tgv_signed = cal_noisy_abs = float("nan")

    m_asinh = float(np.mean(model_asinh_psnrs))
    t_asinh = float(np.mean(tgv_asinh_psnrs))
    m_lin = float(np.mean(model_lin_psnrs))
    t_lin = float(np.mean(tgv_lin_psnrs))

    return {
        "n_scenes": int(n_batches * batch_size),
        "n_stars": int(len(ft)),
        "noisy_psnr_asinh_db": round(float(np.mean(noisy_asinh_psnrs)), 3),
        "model_psnr_asinh_db": round(m_asinh, 3),
        "tgv_psnr_asinh_db": round(t_asinh, 3),
        "psnr_gain_asinh_db": round(m_asinh - t_asinh, 3),
        "model_psnr_linear_db": round(m_lin, 3),
        "tgv_psnr_linear_db": round(t_lin, 3),
        "psnr_gain_linear_db": round(m_lin - t_lin, 3),
        "median_abs_phot_bias_pct": round(med_abs, 4),
        "median_signed_phot_bias_pct": round(med_signed, 4),
        "tgv_median_signed_phot_bias_pct": round(tgv_signed, 4),
        "phot_r2": round(r2, 6),
        "cal_n_stars": int(np.sum(cal_mask)),
        "cal_median_signed_phot_bias_pct": round(cal_signed, 4),
        "cal_tgv_signed_phot_bias_pct": round(cal_tgv_signed, 4),
        "cal_median_abs_phot_err_pct": round(cal_abs, 4),
        "cal_noisy_abs_phot_err_pct": round(cal_noisy_abs, 4),
        "cal_phot_r2": round(cal_r2, 6),
    }
