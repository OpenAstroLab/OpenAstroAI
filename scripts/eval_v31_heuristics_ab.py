#!/usr/bin/env python3
"""Reproducible standalone A/B & 2x2 ablation benchmark for OpenAstroAI v3.1 Heuristic Learning prototypes.

Archived separately from frozen v3.0.1 release reports (``reports/``) so the 81/81 baseline gate
and experimental v3.1 heuristic evaluations stay cleanly decoupled. Records exact model SHA256s,
seeds, crops, trigger rates, 2x2 PSF ablation (extractor x interpolator), model-vs-physical PSF
encoding contract, fixed-original-PSF differential photometry, and noise diagnostic ROC.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import (
    evaluate_corner_coma_stress_test,
    inject_synthetic_stars,
    measure_local_annular_bg_bias,
    measure_object_shape,
    measure_rgb_star_color_preservation,
)
from openastroai.eval.real_injection import _measure_centroids_and_fluxes
from openastroai.heuristics import (
    diagnose_structured_noise,
    estimate_psf_field_sparse_gp,
    extract_isolated_star_morphologies,
)
from openastroai.heuristics.psf_sparse_gp import _clip_ellipticity_joint, _fit_vfe_sparse_gp_1d
from openastroai.io import estimate_psf_field, estimate_sky_stats, read_fits
from openastroai.runtime import AstroPipeline

REAL_ORDER = (
    "m13_dss2r.fits",
    "m42_dss2r.fits",
    "m51_dss2r.fits",
    "m51_ls_dr10_r.fits",
    "m74_ls_dr10_r.fits",
    "ngc4565_ls_dr10_r.fits",
)


def _load_2d(path: Path) -> np.ndarray:
    arr = read_fits(path).data.squeeze().astype(np.float32)
    return np.ascontiguousarray(np.nan_to_num(arr, nan=float(np.nanmedian(arr))), dtype=np.float32)


def _fit_poly2_on_points(
    xs_n: np.ndarray, ys_n: np.ndarray, f_arr: np.ndarray, e1_arr: np.ndarray, e2_arr: np.ndarray, h: int, w: int
) -> np.ndarray:
    """Fit regularized 2nd-order polynomial (identical math to normalize.py poly2) on arbitrary star points."""
    if xs_n.size < 6:
        f_m = np.full((h, w), np.clip(float(np.median(f_arr)) if f_arr.size else 0.0, 0.8, 12.0), dtype=np.float32)
        e1_m = np.full((h, w), np.clip(float(np.median(e1_arr)) if e1_arr.size else 0.0, -0.85, 0.85), dtype=np.float32)
        e2_m = np.full((h, w), np.clip(float(np.median(e2_arr)) if e2_arr.size else 0.0, -0.85, 0.85), dtype=np.float32)
        return np.stack([np.clip(f_m / 8.0, 0.0, 1.5), e1_m, e2_m], axis=0)
    design = np.stack([np.ones_like(xs_n), xs_n, ys_n, xs_n * xs_n, xs_n * ys_n, ys_n * ys_n], axis=1)
    reg = np.diag([0.0, 0.05, 0.05, 0.15, 0.15, 0.15])
    ata = design.T @ design + reg
    cf = np.linalg.solve(ata, design.T @ f_arr)
    ce1 = np.linalg.solve(ata, design.T @ e1_arr)
    ce2 = np.linalg.solve(ata, design.T @ e2_arr)
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    f_map = np.clip(cf[0] + cf[1] * gx + cf[2] * gy + cf[3] * gx * gx + cf[4] * gx * gy + cf[5] * gy * gy, 0.8, 12.0)
    e1_r = ce1[0] + ce1[1] * gx + ce1[2] * gy + ce1[3] * gx * gx + ce1[4] * gx * gy + ce1[5] * gy * gy
    e2_r = ce2[0] + ce2[1] * gx + ce2[2] * gy + ce2[3] * gx * gx + ce2[4] * gx * gy + ce2[5] * gy * gy
    e1_m, e2_m = _clip_ellipticity_joint(e1_r, e2_r, max_ell=0.85)
    return np.stack([np.clip(f_map / 8.0, 0.0, 1.5).astype(np.float32), e1_m, e2_m], axis=0)


def _extract_old_poly2_stars(img: np.ndarray, *, snr_threshold: float = 10.0, stamp_radius: int = 8) -> tuple[np.ndarray, ...]:
    """Replicate legacy poly2 star extractor moments so we can run clean 2x2 ablation (old vs new x poly2 vs GP)."""
    from scipy.ndimage import zoom as _unused  # noqa: F401

    clean = img.astype(np.float64)
    h, w = clean.shape
    r = int(stamp_radius)
    bg, sigma = estimate_sky_stats(clean)
    local_max = maximum_filter(clean, size=2 * r + 1, mode="nearest")
    peak_floor = bg + snr_threshold * sigma
    sat_ceil = float(np.percentile(clean, 99.98))
    cand = (clean == local_max) & (clean >= peak_floor) & (clean <= max(sat_ceil, peak_floor * 2.0))
    cand[:r, :] = cand[-r:, :] = cand[:, :r] = cand[:, -r:] = False
    ys, xs = np.nonzero(cand)
    order = np.argsort(clean[ys, xs])[::-1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    rr2 = xx * xx + yy * yy
    ann = (rr2 >= (r - 1.5) ** 2) & (rr2 <= (r + 0.5) ** 2)
    sig_w = 4.5
    sig_w2 = sig_w * sig_w
    w_g = np.exp(-0.5 * rr2 / sig_w2)
    xs_n, ys_n, fs, e1s, e2s, snrs = [], [], [], [], [], []
    for idx in order[:256]:
        cy, cx = int(ys[idx]), int(xs[idx])
        patch = clean[cy - r : cy + r + 1, cx - r : cx + r + 1]
        loc_bg = float(np.median(patch[ann]))
        sub = patch - loc_bg
        pk = float(sub[r, r])
        if pk < snr_threshold * sigma:
            continue
        wt = sub * w_g
        ws = float(np.sum(wt))
        if ws <= 1e-12:
            continue
        mx = float(np.sum(wt * xx) / ws)
        my = float(np.sum(wt * yy) / ws)
        if abs(mx) > 2.0 or abs(my) > 2.0:
            continue
        dx, dy = xx - mx, yy - my
        ixx = float(np.sum(wt * dx * dx) / ws)
        iyy = float(np.sum(wt * dy * dy) / ws)
        ixy = float(np.sum(wt * dx * dy) / ws)
        denom = ixx + iyy
        if ixx <= 0 or iyy <= 0 or denom <= 1e-9 or 0.5 * denom >= 0.92 * sig_w2:
            continue
        var_true = (0.5 * denom * sig_w2) / max(sig_w2 - 0.5 * denom, 1e-6)
        fwhm = 2.354820045 * math.sqrt(max(var_true, 1e-6))
        if not (0.8 <= fwhm <= 15.0):
            continue
        xs_n.append(((cx + mx) / max(w - 1, 1)) * 2.0 - 1.0)
        ys_n.append(((cy + my) / max(h - 1, 1)) * 2.0 - 1.0)
        fs.append(fwhm)
        e1s.append(float(np.clip((ixx - iyy) / denom, -0.85, 0.85)))
        e2s.append(float(np.clip((2.0 * ixy) / denom, -0.85, 0.85)))
        snrs.append(pk / max(sigma, 1e-9))
        if len(fs) >= 128:
            break
    return tuple(np.asarray(v, dtype=np.float64) for v in (xs_n, ys_n, fs, e1s, e2s, snrs))


def _fit_gp_on_points(
    xs_n: np.ndarray, ys_n: np.ndarray, f_arr: np.ndarray, e1_arr: np.ndarray, e2_arr: np.ndarray, snr_arr: np.ndarray, h: int, w: int
) -> np.ndarray:
    from scipy.ndimage import zoom

    if xs_n.size < 6:
        return _fit_poly2_on_points(xs_n, ys_n, f_arr, e1_arr, e2_arr, h, w)
    xy = np.stack([xs_n, ys_n], axis=1)
    z1 = np.linspace(-1.0, 1.0, 5)
    zy, zx = np.meshgrid(z1, z1, indexing="ij")
    ind_z = np.stack([zx.ravel(), zy.ravel()], axis=1)
    gs = 49
    g1 = np.linspace(-1.0, 1.0, gs)
    gy, gx = np.meshgrid(g1, g1, indexing="ij")
    grid_xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
    fm, _, _ = _fit_vfe_sparse_gp_1d(xy, f_arr, snr_arr, ind_z, grid_xy, snr_noise_scale=2.0, min_noise_std=0.12)
    e1m, _, _ = _fit_vfe_sparse_gp_1d(xy, e1_arr, snr_arr, ind_z, grid_xy, snr_noise_scale=0.6, min_noise_std=0.025)
    e2m, _, _ = _fit_vfe_sparse_gp_1d(xy, e2_arr, snr_arr, ind_z, grid_xy, snr_noise_scale=0.6, min_noise_std=0.025)
    f_map = np.clip(zoom(fm.reshape(gs, gs), (h / gs, w / gs), order=1), 0.8, 12.0)
    e1_u = zoom(e1m.reshape(gs, gs), (h / gs, w / gs), order=1)
    e2_u = zoom(e2m.reshape(gs, gs), (h / gs, w / gs), order=1)
    e1_c, e2_c = _clip_ellipticity_joint(e1_u, e2_u, max_ell=0.85)
    return np.stack([np.clip(f_map / 8.0, 0.0, 1.5).astype(np.float32), e1_c, e2_c], axis=0)


def _build_psf_scene(regime: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ny_g = (yy / (h - 1)) * 2.0 - 1.0
    nx_g = (xx / (w - 1)) * 2.0 - 1.0
    r2_g = nx_g * nx_g + ny_g * ny_g
    if regime == "standard_quad":
        fwhm_gt = 2.4 + 0.9 * r2_g + 0.25 * nx_g - 0.15 * ny_g
        e1_gt = np.clip(0.18 * (nx_g * nx_g - ny_g * ny_g) + 0.05 * nx_g, -0.75, 0.75)
        e2_gt = np.clip(0.30 * (nx_g * ny_g) - 0.04 * ny_g, -0.75, 0.75)
    elif regime == "extreme_coma_4th":
        fwhm_gt = np.clip(2.3 + 1.8 * (r2_g ** 2) + 0.4 * nx_g, 1.5, 7.8)
        e1_gt = np.clip(0.35 * (nx_g * nx_g - ny_g * ny_g) * (0.5 + 0.5 * r2_g), -0.75, 0.75)
        e2_gt = np.clip(0.68 * (nx_g * ny_g) * (0.5 + 0.5 * r2_g), -0.75, 0.75)
    elif regime == "missing_corner_extrap":
        fwhm_gt = np.clip(2.5 + 1.4 * r2_g + 0.35 * nx_g, 1.5, 7.5)
        e1_gt = np.clip(0.28 * (nx_g * nx_g - ny_g * ny_g), -0.75, 0.75)
        e2_gt = np.clip(0.55 * (nx_g * ny_g), -0.75, 0.75)
    else:  # galaxy_cluttered_cluster
        fwhm_gt = np.clip(2.6 + 1.2 * r2_g - 0.2 * ny_g, 1.5, 7.5)
        e1_gt = np.clip(0.24 * (nx_g * nx_g - ny_g * ny_g) + 0.08 * ny_g, -0.75, 0.75)
        e2_gt = np.clip(0.42 * (nx_g * ny_g), -0.75, 0.75)
    gt_map = np.stack([fwhm_gt / 8.0, e1_gt, e2_gt], axis=0).astype(np.float32)
    img = rng.normal(0.05, 0.003, size=(h, w))
    n_stars = 65 if regime != "galaxy_cluttered_cluster" else 55
    for _ in range(n_stars):
        cy, cx = float(rng.uniform(22, h - 22)), float(rng.uniform(22, w - 22))
        if regime == "missing_corner_extrap" and cy < h * 0.45 and cx < w * 0.45:
            continue
        iy, ix = int(round(cy)), int(round(cx))
        fwhm, e1, e2 = float(fwhm_gt[iy, ix]), float(e1_gt[iy, ix]), float(e2_gt[iy, ix])
        ell = min(math.hypot(e1, e2), 0.85)
        ang = 0.5 * math.atan2(e2, e1)
        sig = fwhm / 2.354820045
        sa, sb = sig * math.sqrt(1.0 + ell), sig * math.sqrt(max(1.0 - ell, 0.12))
        y0, y1, x0, x1 = max(0, iy - 18), min(h, iy + 19), max(0, ix - 18), min(w, ix + 19)
        dy, dx = yy[y0:y1, x0:x1] - cy, xx[y0:y1, x0:x1] - cx
        u = math.cos(ang) * dx + math.sin(ang) * dy
        v = -math.sin(ang) * dx + math.cos(ang) * dy
        img[y0:y1, x0:x1] += float(rng.uniform(0.25, 1.2)) * np.exp(-0.5 * ((u / sa) ** 2 + (v / sb) ** 2))
    if regime == "galaxy_cluttered_cluster":
        for _ in range(18):
            gy, gx = float(rng.uniform(35, h - 35)), float(rng.uniform(35, w - 35))
            ga, gb, gang = float(rng.uniform(4.5, 9.5)), float(rng.uniform(1.6, 4.0)), float(rng.uniform(0.0, math.pi))
            y0, y1, x0, x1 = max(0, int(gy) - 24), min(h, int(gy) + 25), max(0, int(gx) - 24), min(w, int(gx) + 25)
            dy, dx = yy[y0:y1, x0:x1] - gy, xx[y0:y1, x0:x1] - gx
            u = math.cos(gang) * dx + math.sin(gang) * dy
            v = -math.sin(gang) * dx + math.cos(gang) * dy
            img[y0:y1, x0:x1] += float(rng.uniform(0.18, 0.55)) * np.exp(-np.sqrt((u / ga) ** 2 + (v / gb) ** 2))
        for _ in range(30):
            cy, cx = float(rng.normal(256.0, 14.0)), float(rng.normal(256.0, 14.0))
            iy, ix = int(np.clip(round(cy), 16, h - 17)), int(np.clip(round(cx), 16, w - 17))
            sig = float(fwhm_gt[iy, ix]) / 2.354820045
            rr2 = (yy[iy - 12 : iy + 13, ix - 12 : ix + 13] - cy) ** 2 + (xx[iy - 12 : iy + 13, ix - 12 : ix + 13] - cx) ** 2
            img[iy - 12 : iy + 13, ix - 12 : ix + 13] += float(rng.uniform(0.3, 1.0)) * np.exp(-0.5 * rr2 / (sig * sig))
    return img.astype(np.float32), gt_map


def run_2x2_psf_ablation() -> dict[str, Any]:
    """2x2 factorial ablation: {old_extractor, morph_extractor} x {poly2, sparse_gp} on synthetic GT."""
    print("\n=== STAGE 2A: 2x2 PSF Ablation (Extractor x Interpolator) ===", flush=True)
    out: dict[str, Any] = {}
    for reg in ("standard_quad", "extreme_coma_4th", "missing_corner_extrap", "galaxy_cluttered_cluster"):
        arms = ("old_poly2", "old_gp", "morph_poly2", "morph_gp")
        acc: dict[str, dict[str, list[float]]] = {a: {"fwhm": [], "ce": []} for a in arms}
        for s_off in range(3):
            img, gt = _build_psf_scene(reg, seed=5200 + s_off * 31)
            h, w = img.shape
            cm = np.zeros((h, w), dtype=bool)
            cm[:128, :128] = cm[:128, -128:] = cm[-128:, :128] = cm[-128:, -128:] = True

            ox, oy, of, oe1, oe2, osnr = _extract_old_poly2_stars(img)
            stars_m = extract_isolated_star_morphologies(img, psf_encoding="physical")
            mx = np.array([s.nx for s in stars_m], dtype=np.float64)
            my = np.array([s.ny for s in stars_m], dtype=np.float64)
            mf = np.array([s.fwhm_px for s in stars_m], dtype=np.float64)
            me1 = np.array([s.e1 for s in stars_m], dtype=np.float64)
            me2 = np.array([s.e2 for s in stars_m], dtype=np.float64)
            msnr = np.array([s.snr_peak for s in stars_m], dtype=np.float64)

            maps = {
                "old_poly2": _fit_poly2_on_points(ox, oy, of, oe1, oe2, h, w),
                "old_gp": _fit_gp_on_points(ox, oy, of, oe1, oe2, osnr, h, w),
                "morph_poly2": _fit_poly2_on_points(mx, my, mf, me1, me2, h, w),
                "morph_gp": _fit_gp_on_points(mx, my, mf, me1, me2, msnr, h, w),
            }
            for a, pm in maps.items():
                acc[a]["fwhm"].append(float(np.mean(np.abs(pm[0] - gt[0]) * 8.0)))
                acc[a]["ce"].append(float(np.mean(0.5 * (np.abs(pm[1][cm] - gt[1][cm]) + np.abs(pm[2][cm] - gt[2][cm])))))
        out[reg] = {
            a: {"fwhm_mae_px": round(float(np.mean(acc[a]["fwhm"])), 4), "corner_e_mae": round(float(np.mean(acc[a]["ce"])), 4)}
            for a in arms
        }
        r = out[reg]
        print(
            f"  [{reg:24s}] old+p2({r['old_poly2']['fwhm_mae_px']}/{r['old_poly2']['corner_e_mae']}) | "
            f"old+gp({r['old_gp']['fwhm_mae_px']}/{r['old_gp']['corner_e_mae']}) | "
            f"morph+p2({r['morph_poly2']['fwhm_mae_px']}/{r['morph_poly2']['corner_e_mae']}) | "
            f"morph+gp({r['morph_gp']['fwhm_mae_px']}/{r['morph_gp']['corner_e_mae']})",
            flush=True,
        )
    return out


def run_stage1_bright_star(pipe: AstroPipeline, frames: dict[str, np.ndarray]) -> dict[str, Any]:
    print("\n=== STAGE 1: Bright-Star Polar + 180-deg Symmetric Cleanup ===", flush=True)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    centers = [(130, 140), (145, 370), (365, 155), (370, 360)]
    extreme: dict[str, Any] = {}
    for label, use_c in (("v30_baseline", False), ("v31_heuristic", True)):
        c_l, s_l, r16_l, r56_l = [], [], [], []
        per_f = {}
        for name, bg_raw in frames.items():
            y0, x0 = max(0, (bg_raw.shape[0] - h) // 2), max(0, (bg_raw.shape[1] - w) // 2)
            bg = bg_raw[y0 : y0 + h, x0 : x0 + w].copy()
            sky, sig = estimate_sky_stats(bg)
            scale = max(float(np.percentile(bg - sky, 99.5)), sig / 0.015, 1e-6)
            inj = np.zeros((h, w), dtype=np.float32)
            mc = np.zeros((h, w), dtype=bool)
            ms = np.zeros((h, w), dtype=bool)
            m16 = np.zeros((h, w), dtype=bool)
            m56 = np.zeros((h, w), dtype=bool)
            for cy, cx in centers:
                dy, dx = yy - float(cy), xx - float(cx)
                rr = np.sqrt(dx * dx + dy * dy)
                core = np.minimum(8.0 * scale * np.exp(-0.5 * (rr / 2.6) ** 2), 3.5 * scale)
                sp = (
                    0.28 * scale * np.exp(-0.5 * (dy / 0.9) ** 2) * np.exp(-np.abs(dx) / 42.0) * (np.abs(dx) <= 85.0)
                    + 0.28 * scale * np.exp(-0.5 * (dx / 0.9) ** 2) * np.exp(-np.abs(dy) / 42.0) * (np.abs(dy) <= 85.0)
                ) * (rr >= 4.0)
                rre = np.sqrt((dx - 2.0) ** 2 + (dy + 1.5) ** 2)
                r16 = 0.08 * scale * np.exp(-0.5 * ((rre - 16.0) / 2.6) ** 2)
                r56 = 0.04 * scale * np.exp(-0.5 * ((rre - 56.0) / 5.5) ** 2)
                inj += (core + sp + r16 + r56).astype(np.float32)
                mc |= rr <= 5.0
                ms |= ((np.abs(dy) <= 1.5) & (np.abs(dx) >= 25.0) & (np.abs(dx) <= 80.0)) | (
                    (np.abs(dx) <= 1.5) & (np.abs(dy) >= 25.0) & (np.abs(dy) <= 80.0)
                )
                m16 |= np.abs(rre - 16.0) <= 2.5
                m56 |= np.abs(rre - 56.0) <= 4.5
            sl_bg = np.asarray(pipe.starsep(bg, normalize="auto", bright_star_cleanup=use_c)["starless"], dtype=np.float32)
            out_i = pipe.starsep(bg + inj, normalize="auto", bright_star_cleanup=use_c)
            sl_i, st_i = np.asarray(out_i["starless"], dtype=np.float32), np.asarray(out_i["stars"], dtype=np.float32)
            resid = np.abs(sl_i - sl_bg)
            cv = float(np.median(resid[mc] / np.maximum(inj[mc], 1e-6)) * 100.0)
            sv = float(np.median(resid[ms] / np.maximum(inj[ms], 1e-6)) * 100.0)
            r16v = float(np.median(resid[m16] / np.maximum(inj[m16], 1e-6)) * 100.0)
            r56v = float(np.median(resid[m56] / np.maximum(inj[m56], 1e-6)) * 100.0)
            c_l.append(cv); s_l.append(sv); r16_l.append(r16v); r56_l.append(r56v)
            bs = pipe.get_runner("starsep").last_bright_star_cleanup
            per_f[name] = {
                "core_pct": round(cv, 2), "spike_pct": round(sv, 2), "ring16_pct": round(r16v, 2), "ring56_pct": round(r56v, 2),
                "rev_err": float(np.max(np.abs((sl_i + st_i) - (bg + inj)))),
                "n_anchors": bs.n_bright_anchors if bs else 0,
                "n_halos": bs.n_halos_subtracted if bs else 0,
                "n_spikes": bs.n_spikes_subtracted if bs else 0,
            }
        extreme[label] = {
            "core_pct": round(float(np.median(c_l)), 2),
            "spike_pct": round(float(np.median(s_l)), 2),
            "ring16_pct": round(float(np.median(r16_l)), 2),
            "ring56_pct": round(float(np.median(r56_l)), 2),
            "per_frame": per_f,
        }
        print(f"  [1A {label}] core={extreme[label]['core_pct']}% spike={extreme[label]['spike_pct']}% r16={extreme[label]['ring16_pct']}% r56={extreme[label]['ring56_pct']}%", flush=True)

    # 1B: 6-frame real injection + outer 16px & 56px annulus bias checks (Codex P1)
    inj_ab: dict[str, Any] = {}
    for label, use_c in (("v30_baseline", False), ("v31_heuristic", True)):
        recalls, cr_in, cr_16, cr_56 = [], [], [], []
        for f_idx, (name, raw) in enumerate(sorted(frames.items())):
            _, sig = estimate_sky_stats(raw)
            inj, _, coords, true_fluxes, fwhms = inject_synthetic_stars(
                raw, n_stars=40, fwhm_range=(2.4, 4.0), snr_range=(40.0, 180.0), seed=1300 + f_idx * 97
            )
            o_o = pipe.starsep(raw, normalize="auto", bright_star_cleanup=use_c)
            o_i = pipe.starsep(inj, normalize="auto", bright_star_cleanup=use_c)
            sl_o, st_o = np.asarray(o_o["starless"], dtype=np.float32), np.asarray(o_o["stars"], dtype=np.float32)
            sl_i, st_i = np.asarray(o_i["starless"], dtype=np.float32), np.asarray(o_i["stars"], dtype=np.float32)
            f_sep, _ = _measure_centroids_and_fluxes((st_i - st_o).astype(np.float64), coords, r_ap=5.5, r_in=7.5, r_out=11.0)
            valid = true_fluxes > 1e-12
            recalls.extend((f_sep[valid] >= 0.70 * true_fluxes[valid]).tolist())
            cr_in.append(float(measure_local_annular_bg_bias(sl_i, sl_o, coords, fwhm_px=fwhms, sky_sigma=float(sig))["neg_crater_frac_gt_1sigma"]))
            # Outer ring16 (12..20 px) & ring56 (48..64 px) bias checks around injected stars
            diff = (sl_i - sl_o).astype(np.float64) / max(float(sig), 1e-8)
            hh, ww = diff.shape
            yy_f, xx_f = np.mgrid[0:hh, 0:ww]
            b16, b56 = [], []
            for cy, cx in coords:
                rr = np.sqrt((yy_f - float(cy)) ** 2 + (xx_f - float(cx)) ** 2)
                m16_c = (rr >= 12.0) & (rr <= 20.0)
                m56_c = (rr >= 48.0) & (rr <= 64.0)
                if np.any(m16_c):
                    b16.append(float(np.median(diff[m16_c])))
                if np.any(m56_c):
                    b56.append(float(np.median(diff[m56_c])))
            cr_16.append(float(np.mean(np.array(b16) < -1.0)))
            cr_56.append(float(np.mean(np.array(b56) < -1.0)))
        inj_ab[label] = {
            "recall_pct": round(float(np.mean(recalls)) * 100.0, 2),
            "neg_crater_inner_gt_1s": round(float(np.mean(cr_in)), 4),
            "neg_crater_r16_gt_1s": round(float(np.mean(cr_16)), 4),
            "neg_crater_r56_gt_1s": round(float(np.mean(cr_56)), 4),
        }
        print(f"  [1B {label}] recall={inj_ab[label]['recall_pct']}% crater(in/r16/r56)={inj_ab[label]['neg_crater_inner_gt_1s']}/{inj_ab[label]['neg_crater_r16_gt_1s']}/{inj_ab[label]['neg_crater_r56_gt_1s']}", flush=True)

    # 1C: Untouched original 6 frames audit
    orig_audit = {}
    for name, raw in sorted(frames.items()):
        sky, sig = estimate_sky_stats(raw)
        sl0 = np.asarray(pipe.starsep(raw, normalize="auto", bright_star_cleanup=False)["starless"], dtype=np.float32)
        sl1 = np.asarray(pipe.starsep(raw, normalize="auto", bright_star_cleanup=True)["starless"], dtype=np.float32)
        bs = pipe.get_runner("starsep").last_bright_star_cleanup
        diff = np.abs(sl1 - sl0) / max(float(sig), 1e-6)
        ext = (sl0 - sky) > (5.0 * sig)
        orig_audit[name] = {
            "anchors": bs.n_bright_anchors if bs else 0,
            "halos": bs.n_halos_subtracted if bs else 0,
            "spikes": bs.n_spikes_subtracted if bs else 0,
            "frac_px_chg_gt_0p5s": round(float(np.mean(diff > 0.5)), 5),
            "ext_p99_sigma": round(float(np.percentile(diff[ext], 99.0)), 4) if np.any(ext) else 0.0,
        }
        print(f"  [1C orig {name:18s}] anc/h/sp={orig_audit[name]['anchors']}/{orig_audit[name]['halos']}/{orig_audit[name]['spikes']} chg={orig_audit[name]['frac_px_chg_gt_0p5s']*100:.3f}% ext_p99={orig_audit[name]['ext_p99_sigma']}s", flush=True)

    return {"extreme_artifacts_ab": extreme, "real_injection_ab": inj_ab, "original_6frame_audit": orig_audit}


def run_stage2_downstream(pipe: AstroPipeline, frames: dict[str, np.ndarray], rgb_dir: Path) -> dict[str, Any]:
    print("\n=== STAGE 2B-2D: Downstream Deconv (Model vs Physical Encoding & Fixed-Orig-PSF) ===", flush=True)
    # 2B: Corner-coma stress comparing oracle vs poly2 vs sparse_gp(model) vs sparse_gp(physical)
    gen_coma = OnlineAstroPairGenerator(
        AstroDegradationConfig(image_size=512, channels=3, psf_mode="wave_optics", n_stars_per_image=60, n_galaxies_per_image=0, backend="numpy", dtype="float32", seed=7000)
    )
    coma: dict[str, Any] = {}
    for task_key, policy in (("deconv", "mono"), ("deconv_rgb", "native")):
        t_res = {}
        for label, mode, enc in (
            ("oracle_gt", "oracle", "model"),
            ("blind_poly2", "poly2", "model"),
            ("blind_gp_model", "sparse_gp", "model"),
            ("blind_gp_physical", "sparse_gp", "physical"),
        ):
            def _eval_fn(x_in: torch.Tensor, cond_in: torch.Tensor, psf_in: torch.Tensor | None = None) -> torch.Tensor:
                outs = []
                for i in range(x_in.shape[0]):
                    arr = x_in[i].cpu().numpy().astype(np.float32)
                    cv = tuple(float(v) for v in cond_in[i].cpu().numpy().tolist())
                    pa = psf_in[i].cpu().numpy().astype(np.float32) if (mode == "oracle" and psf_in is not None) else None
                    out = pipe.deconv(
                        arr, correct_strength=cv[0], sharpen_stars=cv[1], sharpen_nonstellar=cv[2],
                        normalize="none", psf_map=pa, psf_method="poly2" if mode == "oracle" else mode,
                        psf_encoding=enc, rgb_model_policy=policy,
                    )
                    outs.append(torch.from_numpy(np.asarray(out, dtype=np.float32)))
                return torch.stack(outs, dim=0)

            t_res[label] = evaluate_corner_coma_stress_test(_eval_fn, gen_coma, n_batches=1, batch_size=2, seed=7000)
        coma[task_key] = t_res
        print(
            f"  [2B {task_key:10s}] oracle({t_res['oracle_gt']['corner_ell_correct_only_median']}/{t_res['oracle_gt']['corner_ell_deconv_median']}) | "
            f"poly2({t_res['blind_poly2']['corner_ell_correct_only_median']}/{t_res['blind_poly2']['corner_ell_deconv_median']}) | "
            f"gp_mod({t_res['blind_gp_model']['corner_ell_correct_only_median']}/{t_res['blind_gp_model']['corner_ell_deconv_median']}) | "
            f"gp_phys({t_res['blind_gp_physical']['corner_ell_correct_only_median']}/{t_res['blind_gp_physical']['corner_ell_deconv_median']})",
            flush=True,
        )

    # 2C: Fixed-Original-PSF Differential Photometry on 6 real FITS frames (eliminates injected-star PSF confounding!)
    fixed_psf_ab: dict[str, Any] = {}
    for label, meth, enc in (("poly2", "poly2", "model"), ("sparse_gp_model", "sparse_gp", "model"), ("sparse_gp_phys", "sparse_gp", "physical")):
        shrinks, ratios, drifts = [], [], []
        per_f = {}
        for f_idx, (name, orig) in enumerate(sorted(frames.items())):
            inj, star_layer, coords, true_fluxes, _ = inject_synthetic_stars(
                orig, n_stars=40, fwhm_range=(2.4, 4.0), snr_range=(40.0, 180.0), seed=1300 + f_idx * 97
            )
            _, true_c = _measure_centroids_and_fluxes(star_layer.astype(np.float64), coords, r_ap=5.5, r_in=7.5, r_out=11.0)
            # Estimate PSF ONCE on original un-injected frame -> pass fixed psf_map to BOTH orig and inj
            from openastroai.io import normalize_linear_astro

            orig_n, _ = normalize_linear_astro(orig[None, ...])
            psf_est = estimate_psf_field(orig_n, method=meth, psf_encoding=enc, return_std=False)
            dec_o = np.asarray(pipe.deconv(orig, normalize="auto", psf_map=psf_est.psf_map), dtype=np.float32)
            dec_i = np.asarray(pipe.deconv(inj, normalize="auto", psf_map=psf_est.psf_map), dtype=np.float32)
            dec_diff = (dec_i - dec_o).astype(np.float64)
            f_d, c_d = _measure_centroids_and_fluxes(dec_diff, coords, r_ap=5.5, r_in=7.5, r_out=11.0)
            valid = true_fluxes > 1e-12
            r_l = (f_d[valid] / true_fluxes[valid]).tolist()
            d_l = np.hypot(c_d[:, 0] - true_c[:, 0], c_d[:, 1] - true_c[:, 1]).tolist()
            s_l = []
            st_f64 = star_layer.astype(np.float64)
            for cy, cx in coords:
                si = measure_object_shape(st_f64, float(cy), float(cx))
                so = measure_object_shape(dec_diff, float(cy), float(cx))
                if si["fwhm_px"] > 0.5 and so["fwhm_px"] > 0.5:
                    s_l.append(((si["fwhm_px"] - so["fwhm_px"]) / si["fwhm_px"]) * 100.0)
            shrinks.extend(s_l); ratios.extend(r_l); drifts.extend(d_l)
            per_f[name] = {
                "psf_method_actual": psf_est.method,
                "orig_psf_stars": psf_est.n_stars_used,
                "shrink_pct": round(float(np.median(s_l)), 2) if s_l else 0.0,
                "flux_bias_pct": round(float(np.median(np.array(r_l) - 1.0)) * 100.0, 3),
                "drift_px": round(float(np.median(d_l)), 4),
            }
        r_arr = np.asarray(ratios, dtype=np.float64)
        fixed_psf_ab[label] = {
            "fwhm_shrinkage_pct": round(float(np.median(shrinks)), 2),
            "signed_flux_bias_pct": round(float(np.median(r_arr - 1.0)) * 100.0, 3),
            "centroid_drift_px": round(float(np.median(drifts)), 4),
            "per_frame": per_f,
        }
        print(f"  [2C fixed-orig-PSF {label:16s}] shrink={fixed_psf_ab[label]['fwhm_shrinkage_pct']}% bias={fixed_psf_ab[label]['signed_flux_bias_pct']}% drift={fixed_psf_ab[label]['centroid_drift_px']}px", flush=True)

    return {"corner_coma_ab": coma, "fixed_orig_psf_real_deconv_ab": fixed_psf_ab}


def run_stage3_noise(frames: dict[str, np.ndarray]) -> dict[str, Any]:
    print("\n=== STAGE 3: Structured Noise Diagnostician (Discrete DoG + Small-Patch Safe) ===", flush=True)
    raw_audit = {}
    for name, raw in sorted(frames.items()):
        d = diagnose_structured_noise(raw)
        raw_audit[name] = {
            "row": d.row_banding_ratio, "col": d.col_banding_ratio, "walk": d.walking_anisotropy,
            "mottle": d.mottle_excess_ratio, "clean_sky": d.has_clean_sky_blocks, "status": d.status,
            "modes": list(d.detected_modes), "ms": d.elapsed_ms,
        }
        print(f"  [3A raw {name:18s}] row={d.row_banding_ratio} col={d.col_banding_ratio} walk={d.walking_anisotropy} mot={d.mottle_excess_ratio} sky={d.has_clean_sky_blocks} modes={d.detected_modes}", flush=True)

    modes = ("white", "row_banding", "col_banding", "walking_45", "walking_120", "mottle_s5")
    roc: dict[str, Any] = {}
    for amp_s in (0.5, 1.0, 1.5):
        ak = f"{amp_s:.1f}sigma"
        roc[ak] = {}
        for mode in modes:
            hits, fp_any, clean_hits = [], [], []
            for f_idx, (name, raw) in enumerate(sorted(frames.items())):
                h, w = min(512, raw.shape[0]), min(512, raw.shape[1])
                bg = raw[:h, :w].astype(np.float32)
                _, sig = estimate_sky_stats(bg)
                amp = max(float(sig) * amp_s, 1e-5)
                rng = np.random.default_rng(33000 + f_idx * 100 + int(amp_s * 10))
                wn = rng.standard_normal((h, w)).astype(np.float32)
                if mode == "white":
                    pert = wn / max(float(np.std(wn)), 1e-12) * amp
                    target = None
                elif mode == "row_banding":
                    rb = rng.standard_normal((h, 1)).astype(np.float32)
                    pert = np.broadcast_to(rb - np.mean(rb), (h, w)) / max(float(np.std(rb)), 1e-12) * amp
                    target = "row_banding"
                elif mode == "col_banding":
                    cb = rng.standard_normal((1, w)).astype(np.float32)
                    pert = np.broadcast_to(cb - np.mean(cb), (h, w)) / max(float(np.std(cb)), 1e-12) * amp
                    target = "col_banding"
                elif mode == "walking_45":
                    wk = sum(np.roll(np.roll(wn, k, axis=0), k, axis=1) for k in range(11))
                    pert = (wk - np.mean(wk)) / max(float(np.std(wk)), 1e-12) * amp
                    target = "walking"
                elif mode == "walking_120":
                    wk = np.zeros_like(wn)
                    for k in range(11):
                        wk += np.roll(np.roll(wn, int(round(k * math.sin(math.radians(120.0)))), axis=0), int(round(k * math.cos(math.radians(120.0)))), axis=1)
                    pert = (wk - np.mean(wk)) / max(float(np.std(wk)), 1e-12) * amp
                    target = "walking"
                else:
                    mt = gaussian_filter(wn, sigma=5.0)
                    pert = (mt - np.mean(mt)) / max(float(np.std(mt)), 1e-12) * amp
                    target = "mottle"
                d = diagnose_structured_noise(bg + pert)
                if target is None:
                    fp_any.append(len(d.detected_modes) > 0)
                else:
                    hits.append(target in d.detected_modes)
                    if mode == "mottle_s5" and raw_audit[name]["clean_sky"]:
                        clean_hits.append(target in d.detected_modes)
            if mode == "white":
                roc[ak][mode] = {"fpr_pct": round(float(np.mean(fp_any)) * 100.0, 1)}
            elif mode == "mottle_s5":
                roc[ak][mode] = {
                    "all6_recall_pct": round(float(np.mean(hits)) * 100.0, 1),
                    "clean_sky4_recall_pct": round(float(np.mean(clean_hits)) * 100.0, 1) if clean_hits else 0.0,
                }
            else:
                roc[ak][mode] = {"recall_pct": round(float(np.mean(hits)) * 100.0, 1)}
        print(f"  [3B {ak}] {roc[ak]}", flush=True)
    return {"raw_6frame_audit": raw_audit, "perturbation_roc": roc}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone A/B & 2x2 ablation benchmark for v3.1 heuristics.")
    parser.add_argument("--models-dir", default="checkpoints", type=str)
    parser.add_argument("--backend", default="coreml", choices=("auto", "pytorch", "onnx", "coreml"))
    parser.add_argument("--real-fits-dir", default="data/real_fits", type=str)
    parser.add_argument("--rgb-dir", default="data/real_fits_rgb", type=str)
    parser.add_argument("--report", default="reports/v31_heuristics_ab.json", type=str)
    args = parser.parse_args()

    real_dir = Path(args.real_fits_dir)
    frames = {Path(fn).stem: _load_2d(real_dir / fn) for fn in REAL_ORDER if (real_dir / fn).exists()}
    pipe = AstroPipeline(models_dir=args.models_dir, backend=args.backend)

    out = {
        "benchmark": "openastroai_v31_heuristics_ab",
        "backend": args.backend,
        "bg_frames": sorted(frames),
        "model_sha256": {t: pipe.get_runner(t).model_sha256[:12] for t in sorted(pipe.available_tasks())},
        "stage1_bright_star": run_stage1_bright_star(pipe, frames),
        "stage2_psf_2x2_ablation": run_2x2_psf_ablation(),
        "stage2_downstream_deconv": run_stage2_downstream(pipe, frames, Path(args.rgb_dir)),
        "stage3_structured_noise": run_stage3_noise(frames),
    }
    rep = Path(args.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved standalone v3.1 heuristic A/B report to {rep}", flush=True)


if __name__ == "__main__":
    main()
