"""Scientific Phase 3 Deconv evaluation: corner coma correction, FWHM shrinkage, false stars, and ObsCU ellipticity."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import numpy as np
import torch

from openastroai.data.generator import _xp_rng

from .photometry import compute_psnr_db, measure_aperture_fluxes


def _sum_aperture_fluxes(image_2d: np.ndarray, coords_yx: np.ndarray, r_ap: float) -> np.ndarray:
    if len(coords_yx) == 0:
        return np.empty((0,), dtype=np.float64)
    r_ceil = int(np.ceil(r_ap)) + 1
    r2 = float(r_ap * r_ap)
    fluxes = np.zeros((len(coords_yx),), dtype=np.float64)
    h_loc, w_loc = image_2d.shape
    for k, (cy, cx) in enumerate(coords_yx):
        y0 = max(0, int(np.floor(cy)) - r_ceil)
        y1 = min(h_loc, int(np.ceil(cy)) + r_ceil + 1)
        x0 = max(0, int(np.floor(cx)) - r_ceil)
        x1 = min(w_loc, int(np.ceil(cx)) + r_ceil + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r2
        fluxes[k] = float(np.sum(image_2d[y0:y1, x0:x1][mask], dtype=np.float64))
    return fluxes


def measure_object_shape(
    image_2d: Any,
    cy: float,
    cx: float,
    *,
    r_box: int = 9,
    r_in: float = 6.0,
    sigma_w: float = 3.0,
    subtract_annulus: bool = True,
    core_frac: float = 0.0,
) -> dict[str, float]:
    """Measure Gaussian-windowed ``(e1, e2, ellipticity)`` and de-windowed ``fwhm_px`` with 2-pass plane sky fit."""
    img = np.asarray(
        image_2d.detach().cpu().numpy() if isinstance(image_2d, torch.Tensor) else image_2d,
        dtype=np.float64,
    )
    h, w = img.shape
    iy = int(round(cy))
    ix = int(round(cx))
    y0 = max(0, iy - r_box)
    y1 = min(h, iy + r_box + 1)
    x0 = max(0, ix - r_box)
    x1 = min(w, ix + r_box + 1)
    patch = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)

    if subtract_annulus:
        rr = np.hypot(yy - cy, xx - cx)
        ann = rr >= r_in
        if int(np.sum(ann)) >= 6:
            dx_a = xx[ann] - cx
            dy_a = yy[ann] - cy
            mat = np.stack([np.ones_like(dx_a), dx_a, dy_a], axis=1)
            vals = patch[ann]
            coef, *_ = np.linalg.lstsq(mat, vals, rcond=None)
            res = vals - mat @ coef
            keep = res <= float(np.percentile(res, 70.0)) + 1e-6
            if int(np.sum(keep)) >= 6:
                coef, *_ = np.linalg.lstsq(mat[keep], vals[keep], rcond=None)
            plane = coef[0] + coef[1] * (xx - cx) + coef[2] * (yy - cy)
            p = np.maximum(patch - plane, 0.0)
        else:
            p = np.maximum(patch - float(np.median(patch)), 0.0)
    else:
        p = np.maximum(patch, 0.0)

    pk_raw = float(np.max(p)) if p.size else 0.0
    if core_frac > 0.0 and pk_raw > 0.0:
        p = np.maximum(p - float(core_frac) * pk_raw, 0.0)

    mx = float(cx)
    my = float(cy)
    inv_2sig2 = 0.5 / max(sigma_w * sigma_w, 1e-6)
    for _ in range(5):
        wt = p * np.exp(-inv_2sig2 * ((xx - mx) ** 2 + (yy - my) ** 2))
        s = float(np.sum(wt))
        if s <= 1e-12:
            break
        mx = float(np.sum(wt * xx) / s)
        my = float(np.sum(wt * yy) / s)

    wt = p * np.exp(-inv_2sig2 * ((xx - mx) ** 2 + (yy - my) ** 2))
    s = max(float(np.sum(wt)), 1e-12)
    dx = xx - mx
    dy = yy - my
    ixx = float(np.sum(wt * dx * dx) / s)
    iyy = float(np.sum(wt * dy * dy) / s)
    ixy = float(np.sum(wt * dx * dy) / s)

    denom = max(ixx + iyy, 1e-12)
    e1 = (ixx - iyy) / denom
    e2 = (2.0 * ixy) / denom
    ell = float(math.hypot(e1, e2))

    sig_obs2 = 0.5 * denom
    sig_w2 = sigma_w * sigma_w
    var_true = (sig_obs2 * sig_w2) / max(sig_w2 - sig_obs2, 0.05 * sig_w2)
    fwhm_px = 2.354820045 * math.sqrt(max(var_true, 1e-8))
    return {
        "e1": float(e1),
        "e2": float(e2),
        "ellipticity": ell,
        "fwhm_px": float(fwhm_px),
        "total_weight": float(s),
        "peak_val": pk_raw,
    }


def _find_false_star_count(
    pred_2d: np.ndarray,
    neb_2d: np.ndarray,
    star_coords: np.ndarray,
    gal_coords: np.ndarray,
) -> int:
    """Count 3x3 local peaks > max(6*MAD, 0.06) away from stars, galaxies, and nebula knots."""
    h, w = pred_2d.shape
    if h < 24 or w < 24:
        return 0
    med = float(np.median(pred_2d))
    mad = float(np.median(np.abs(pred_2d - med)))
    sigma = max(1.4826 * mad, 1e-5)
    thresh = max(6.0 * sigma, 0.06)

    core = pred_2d[1:-1, 1:-1]
    is_max = np.ones_like(core, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neigh = pred_2d[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
            is_max &= core > neigh

    ys_rel, xs_rel = np.where(is_max & ((core - med) >= thresh))
    ys = ys_rel + 1
    xs = xs_rel + 1

    count = 0
    for py, px in zip(ys.tolist(), xs.tolist()):
        if not (10 <= py < h - 10 and 10 <= px < w - 10):
            continue
        if len(star_coords) > 0 and float(np.min(np.hypot(star_coords[:, 0] - py, star_coords[:, 1] - px))) < 5.5:
            continue
        if len(gal_coords) > 0 and float(np.min(np.hypot(gal_coords[:, 0] - py, gal_coords[:, 1] - px))) < 12.0:
            continue
        patch_p = pred_2d[py - 7 : py + 8, px - 7 : px + 8]
        if float(pred_2d[py, px] - np.median(patch_p)) < thresh:
            continue
        patch_n = neb_2d[py - 7 : py + 8, px - 7 : px + 8]
        if float(neb_2d[py, px] - np.median(patch_n)) >= 5.0 * sigma:
            continue
        count += 1
    return count


def _call_deconv(
    deconv_fn: Callable[..., torch.Tensor],
    inp: torch.Tensor,
    cond: torch.Tensor,
    psf_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invoke ``deconv_fn`` with optional ``psf_map`` when the callable accepts 3 inputs."""
    if psf_map is not None:
        sig = inspect.signature(deconv_fn)
        params = list(sig.parameters.values())
        accepts_psf = (
            len(params) >= 3
            or "psf_map" in sig.parameters
            or any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
        )
        if accepts_psf:
            return deconv_fn(inp, cond, psf_map).float()
    return deconv_fn(inp, cond).float()


@torch.no_grad()
def evaluate_deconv_suite(
    deconv_fn: Callable[..., torch.Tensor],
    generator: Any,
    *,
    n_batches: int = 8,
    batch_size: int = 8,
    seed: int = 6000,
    asinh_scale: float = 0.05,
) -> dict[str, float]:
    """Evaluate FWHM shrinkage, false-star rate, ObsCU WL galaxy ellipticity R, and slider decoupling."""
    generator._param_seed_counter = int(seed)
    generator.rng = _xp_rng(generator.xp, int(seed))

    psnrs: list[float] = []
    fwhm_in_list: list[float] = []
    fwhm_out_list: list[float] = []
    ell_in_list: list[float] = []
    ell_out_list: list[float] = []
    flux_rel_list: list[float] = []

    n_det_stars = 0
    n_false_stars = 0

    # 1. Nebular & crowded-star deconvolution suite
    for _ in range(n_batches):
        batch = generator.generate_deconv_batch(
            batch_size,
            snr_range=(18.0, 40.0),
            cond_override=(1.0, 1.0, 1.0),
            nebula_scale=1.0,
        )
        inp = batch["input"]
        tgt = batch["target"]
        cond = batch["cond_vec"]
        pred = _call_deconv(deconv_fn, inp, cond, batch.get("psf_map"))
        psnrs.append(compute_psnr_db(pred, tgt, asinh_scale=asinh_scale))

        inp_np = inp[:, 0].detach().cpu().numpy()
        pred_np = pred[:, 0].detach().cpu().numpy()
        tgt_np = tgt[:, 0].detach().cpu().numpy()
        neb_np = batch["nebula_clean"][:, 0].detach().cpu().numpy()
        snr_arr = batch["params"]["snr_db"]

        for i in range(batch_size):
            sc = batch["star_coords"][i]
            gc = batch["galaxy_coords"][i]
            h_img, w_img = inp_np[i].shape
            sig_rms = max(float(np.std(inp_np[i])), 1e-5)
            pix_noise = sig_rms * (10.0 ** (-float(snr_arr[i]) / 20.0))

            if len(sc) > 0:
                f_in = measure_aperture_fluxes(inp_np[i], sc, r_ap=5.5, r_in=7.5, r_out=11.0)
                f_pr = measure_aperture_fluxes(pred_np[i], sc, r_ap=5.5, r_in=7.5, r_out=11.0)
                f_tg = measure_aperture_fluxes(tgt_np[i], sc, r_ap=5.5, r_in=7.5, r_out=11.0)
                for k, (sy, sx) in enumerate(sc):
                    iy, ix = int(round(sy)), int(round(sx))
                    if not (16 <= iy < h_img - 16 and 16 <= ix < w_img - 16):
                        continue
                    dists = np.hypot(sc[:, 0] - sy, sc[:, 1] - sx)
                    dists[k] = 1e9
                    if float(np.min(dists)) < 16.0:
                        continue
                    if len(gc) > 0 and float(np.min(np.hypot(gc[:, 0] - sy, gc[:, 1] - sx))) < 20.0:
                        continue
                    pk = float(np.max(tgt_np[i, iy - 3 : iy + 4, ix - 3 : ix + 4]))
                    if pk < max(10.0 * pix_noise, 0.25) or f_in[k] <= 0.45 or f_tg[k] <= 0.45:
                        continue
                    s_in = measure_object_shape(
                        inp_np[i], sy, sx, r_box=9, r_in=6.0, sigma_w=3.0, core_frac=0.15
                    )
                    s_out = measure_object_shape(
                        pred_np[i], sy, sx, r_box=9, r_in=6.0, sigma_w=3.0, core_frac=0.15
                    )
                    if s_in["total_weight"] > 0.05 and s_out["total_weight"] > 0.05:
                        fwhm_in_list.append(s_in["fwhm_px"])
                        fwhm_out_list.append(s_out["fwhm_px"])
                        ell_in_list.append(s_in["ellipticity"])
                        ell_out_list.append(s_out["ellipticity"])
                        flux_rel_list.append(float((f_pr[k] - f_tg[k]) / f_tg[k]))
                        n_det_stars += 1

            n_false_stars += _find_false_star_count(pred_np[i], neb_np[i], sc, gc)

    # 2. Extragalactic ObsCU weak-lensing ellipticity suite
    gal_e1_t: list[float] = []
    gal_e2_t: list[float] = []
    gal_e1_p: list[float] = []
    gal_e2_p: list[float] = []
    gal_e1_in: list[float] = []
    gal_e2_in: list[float] = []

    cfg = generator.config
    n_wl_batches = max(2, n_batches // 2)
    for _ in range(n_wl_batches):
        wl_batch = generator.generate_deconv_batch(
            batch_size,
            snr_range=(22.0, 40.0),
            n_stars_override=min(60, int(cfg.n_stars_per_image)),
            n_galaxies_override=min(20, int(cfg.n_galaxies_per_image)),
            cond_override=(1.0, 1.0, 1.0),
            nebula_scale=0.02,
        )
        wl_inp = wl_batch["input"]
        wl_pred = _call_deconv(deconv_fn, wl_inp, wl_batch["cond_vec"], wl_batch.get("psf_map"))
        wl_in_np = wl_inp[:, 0].detach().cpu().numpy()
        wl_pr_np = wl_pred[:, 0].detach().cpu().numpy()
        wl_gal_np = wl_batch["galaxies_clean"][:, 0].detach().cpu().numpy()

        for i in range(batch_size):
            sc = wl_batch["star_coords"][i]
            gc = wl_batch["galaxy_coords"][i]
            h_img, w_img = wl_in_np[i].shape
            if len(gc) == 0:
                continue
            for k, (gy, gx) in enumerate(gc):
                iy, ix = int(round(gy)), int(round(gx))
                if not (24 <= iy < h_img - 24 and 24 <= ix < w_img - 24):
                    continue
                if len(sc) > 0 and float(np.min(np.hypot(sc[:, 0] - gy, sc[:, 1] - gx))) < 24.0:
                    continue
                d_gal = np.hypot(gc[:, 0] - gy, gc[:, 1] - gx)
                d_gal[k] = 1e9
                if float(np.min(d_gal)) < 32.0:
                    continue
                sh_t = measure_object_shape(
                    wl_gal_np[i], gy, gx, r_box=20, r_in=16.5, sigma_w=4.5, subtract_annulus=False
                )
                if sh_t["peak_val"] <= 0.08:
                    continue
                sh_in = measure_object_shape(
                    wl_in_np[i], gy, gx, r_box=20, r_in=16.5, sigma_w=4.5, subtract_annulus=True
                )
                sh_pr = measure_object_shape(
                    wl_pr_np[i], gy, gx, r_box=20, r_in=16.5, sigma_w=4.5, subtract_annulus=True
                )
                gal_e1_t.append(sh_t["e1"])
                gal_e2_t.append(sh_t["e2"])
                gal_e1_in.append(sh_in["e1"])
                gal_e2_in.append(sh_in["e2"])
                gal_e1_p.append(sh_pr["e1"])
                gal_e2_p.append(sh_pr["e2"])

    f_in_arr = np.asarray(fwhm_in_list, dtype=np.float64)
    f_out_arr = np.asarray(fwhm_out_list, dtype=np.float64)
    fwhm_in_med = float(np.median(f_in_arr)) if len(f_in_arr) else 0.0
    fwhm_out_med = float(np.median(f_out_arr)) if len(f_out_arr) else 0.0
    shrink_pct = (
        float(np.median((f_in_arr - f_out_arr) / np.maximum(f_in_arr, 1e-6)) * 100.0)
        if len(f_in_arr)
        else 0.0
    )

    vec_t = np.asarray(gal_e1_t + gal_e2_t, dtype=np.float64)
    vec_p = np.asarray(gal_e1_p + gal_e2_p, dtype=np.float64)
    vec_in = np.asarray(gal_e1_in + gal_e2_in, dtype=np.float64)
    gal_r = float(np.corrcoef(vec_t, vec_p)[0, 1]) if len(vec_t) > 2 else 0.0
    gal_r_in = float(np.corrcoef(vec_t, vec_in)[0, 1]) if len(vec_t) > 2 else 0.0
    gal_rmse = float(np.sqrt(np.mean((vec_t - vec_p) ** 2))) if len(vec_t) else 0.0

    # 3. Decoupling check on 1 batch: Correct Only (1,0,0) vs Sharpen Stars (1,1,0)
    dec_batch = generator.generate_deconv_batch(
        batch_size, snr_range=(20.0, 38.0), cond_override=(1.0, 0.0, 0.0), nebula_scale=1.0
    )
    dec_inp = dec_batch["input"]
    pred_co = _call_deconv(
        deconv_fn,
        dec_inp,
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).expand(batch_size, -1),
        dec_batch.get("psf_map"),
    )
    pred_ss = _call_deconv(
        deconv_fn,
        dec_inp,
        torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32).expand(batch_size, -1),
        dec_batch.get("psf_map"),
    )
    co_shrinks: list[float] = []
    ss_shrinks: list[float] = []
    dec_in_np = dec_inp[:, 0].detach().cpu().numpy()
    co_np = pred_co[:, 0].detach().cpu().numpy()
    ss_np = pred_ss[:, 0].detach().cpu().numpy()
    for i in range(batch_size):
        sc = dec_batch["star_coords"][i]
        gc = dec_batch["galaxy_coords"][i]
        h_img, w_img = dec_in_np[i].shape
        for k, (sy, sx) in enumerate(sc):
            iy, ix = int(round(sy)), int(round(sx))
            if not (16 <= iy < h_img - 16 and 16 <= ix < w_img - 16):
                continue
            dists = np.hypot(sc[:, 0] - sy, sc[:, 1] - sx)
            dists[k] = 1e9
            if float(np.min(dists)) < 16.0:
                continue
            if len(gc) > 0 and float(np.min(np.hypot(gc[:, 0] - sy, gc[:, 1] - sx))) < 20.0:
                continue
            s0 = measure_object_shape(dec_in_np[i], sy, sx, r_box=9, r_in=6.0, sigma_w=3.0, core_frac=0.15)
            s_co = measure_object_shape(co_np[i], sy, sx, r_box=9, r_in=6.0, sigma_w=3.0, core_frac=0.15)
            s_ss = measure_object_shape(ss_np[i], sy, sx, r_box=9, r_in=6.0, sigma_w=3.0, core_frac=0.15)
            if s0["peak_val"] > 0.25 and s0["total_weight"] > 0.1:
                co_shrinks.append((s0["fwhm_px"] - s_co["fwhm_px"]) / max(s0["fwhm_px"], 1e-6) * 100.0)
                ss_shrinks.append((s0["fwhm_px"] - s_ss["fwhm_px"]) / max(s0["fwhm_px"], 1e-6) * 100.0)

    return {
        "n_scenes": int(n_batches * batch_size),
        "n_isolated_stars": int(n_det_stars),
        "n_isolated_galaxies": int(len(gal_e1_t)),
        "fwhm_in_median_px": round(fwhm_in_med, 4),
        "fwhm_out_median_px": round(fwhm_out_med, 4),
        "fwhm_shrinkage_pct": round(shrink_pct, 3),
        "star_ell_in_median": round(float(np.median(ell_in_list)) if ell_in_list else 0.0, 4),
        "star_ell_out_median": round(float(np.median(ell_out_list)) if ell_out_list else 0.0, 4),
        "n_false_stars": int(n_false_stars),
        "false_star_rate_pct": round(100.0 * n_false_stars / max(n_det_stars, 1), 4),
        "galaxy_ellipticity_pearson_r": round(gal_r, 5),
        "galaxy_ellipticity_input_r": round(gal_r_in, 5),
        "galaxy_ellipticity_rmse": round(gal_rmse, 5),
        "median_signed_phot_bias_pct": round(
            float(np.median(flux_rel_list) * 100.0) if flux_rel_list else 0.0, 4
        ),
        "median_abs_phot_err_pct": round(
            float(np.median(np.abs(flux_rel_list)) * 100.0) if flux_rel_list else 0.0, 4
        ),
        "deconv_psnr_asinh_db": round(float(np.mean(psnrs)), 3),
        "correct_only_fwhm_shrink_pct": round(float(np.median(co_shrinks)) if co_shrinks else 0.0, 3),
        "sharpen_stars_fwhm_shrink_pct": round(float(np.median(ss_shrinks)) if ss_shrinks else 0.0, 3),
    }


@torch.no_grad()
def evaluate_corner_coma_stress_test(
    deconv_fn: Callable[..., torch.Tensor],
    generator: Any,
    *,
    n_batches: int = 2,
    batch_size: int = 8,
    seed: int = 7000,
) -> dict[str, float]:
    """Verify extreme corner coma stars (``e_in ~ 0.55+``) collapse to ``< 0.15`` ellipticity."""
    generator._param_seed_counter = int(seed)
    generator.rng = _xp_rng(generator.xp, int(seed))

    ell_in: list[float] = []
    ell_co: list[float] = []
    ell_dc: list[float] = []
    fwhm_shrink: list[float] = []

    for _ in range(n_batches):
        batch = generator.generate_deconv_batch(
            batch_size,
            snr_range=(20.0, 38.0),
            force_extreme_corners=True,
            nebula_scale=0.25,
        )
        inp = batch["input"]
        cond_co = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).expand(batch_size, -1)
        cond_dc = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32).expand(batch_size, -1)
        pred_co = _call_deconv(deconv_fn, inp, cond_co, batch.get("psf_map"))
        pred_dc = _call_deconv(deconv_fn, inp, cond_dc, batch.get("psf_map"))

        inp_np = inp[:, 0].detach().cpu().numpy()
        co_np = pred_co[:, 0].detach().cpu().numpy()
        dc_np = pred_dc[:, 0].detach().cpu().numpy()
        tgt_np = batch["target"][:, 0].detach().cpu().numpy()

        h_img, w_img = inp_np.shape[1:]
        corner_margin = min(115, max(28, int(0.22 * h_img)))

        for i in range(batch_size):
            sc = batch["star_coords"][i]
            gc = batch["galaxy_coords"][i]
            if len(sc) == 0:
                continue
            for k, (sy, sx) in enumerate(sc):
                iy, ix = int(round(sy)), int(round(sx))
                if not (16 <= iy < h_img - 16 and 16 <= ix < w_img - 16):
                    continue
                if min(iy, h_img - 1 - iy) >= corner_margin or min(ix, w_img - 1 - ix) >= corner_margin:
                    continue
                dists = np.hypot(sc[:, 0] - sy, sc[:, 1] - sx)
                dists[k] = 1e9
                if float(np.min(dists)) < 16.0:
                    continue
                if len(gc) > 0 and float(np.min(np.hypot(gc[:, 0] - sy, gc[:, 1] - sx))) < 20.0:
                    continue
                if float(np.max(tgt_np[i, iy - 3 : iy + 4, ix - 3 : ix + 4])) < 0.25:
                    continue
                s_in = measure_object_shape(
                    inp_np[i], sy, sx, r_box=11, r_in=7.5, sigma_w=3.8, core_frac=0.15
                )
                s_co = measure_object_shape(
                    co_np[i], sy, sx, r_box=11, r_in=7.5, sigma_w=3.8, core_frac=0.15
                )
                s_dc = measure_object_shape(
                    dc_np[i], sy, sx, r_box=11, r_in=7.5, sigma_w=3.8, core_frac=0.15
                )
                if s_in["total_weight"] > 0.2:
                    ell_in.append(s_in["ellipticity"])
                    ell_co.append(s_co["ellipticity"])
                    ell_dc.append(s_dc["ellipticity"])
                    fwhm_shrink.append(
                        (s_in["fwhm_px"] - s_dc["fwhm_px"]) / max(s_in["fwhm_px"], 1e-6) * 100.0
                    )

    return {
        "n_corner_stars": int(len(ell_in)),
        "corner_ell_in_median": round(float(np.median(ell_in)) if ell_in else 0.0, 4),
        "corner_ell_correct_only_median": round(float(np.median(ell_co)) if ell_co else 0.0, 4),
        "corner_ell_deconv_median": round(float(np.median(ell_dc)) if ell_dc else 0.0, 4),
        "corner_fwhm_shrink_pct": round(float(np.median(fwhm_shrink)) if fwhm_shrink else 0.0, 3),
    }


@torch.no_grad()
def evaluate_deconv_low_snr_stress_test(
    deconv_fn: Callable[..., torch.Tensor],
    generator: Any,
    *,
    n_batches: int = 4,
    batch_size: int = 4,
    seed: int = 7500,
) -> dict[str, float]:
    """Stress test Deconv on low-SNR star-poor dark corners for zero hallucinated speckles."""
    generator._param_seed_counter = int(seed)
    generator.rng = _xp_rng(generator.xp, int(seed))

    peak_ratios: list[float] = []
    false_speckles_per_scene: list[int] = []
    sky_grad_ratios: list[float] = []

    for _ in range(n_batches):
        batch = generator.generate_deconv_batch(
            batch_size,
            snr_range=(5.0, 9.0),
            nebula_scale=0.04,
            n_stars_override=3,
            n_galaxies_override=0,
            cond_override=(1.0, 0.85, 0.65),
            v11_augment=True,
        )
        inp = batch["input"]
        tgt = batch["target"]
        cond = batch["cond_vec"]
        star_m = batch["star_mask"][:, 0].detach().cpu().numpy() > 0.5
        pred = _call_deconv(deconv_fn, inp, cond, batch.get("psf_map"))

        inp_np = inp[:, 0].detach().cpu().numpy()
        pred_np = pred[:, 0].detach().cpu().numpy()
        tgt_np = tgt[:, 0].detach().cpu().numpy()

        for i in range(batch_size):
            sky = ~star_m[i]
            bg_in = float(np.median(inp_np[i][sky]))
            sig_in = max(1.4826 * float(np.median(np.abs(inp_np[i][sky] - bg_in))), 1e-6)
            p_max_in = max(float(np.max(inp_np[i])), 1e-6)
            p_max_out = float(np.max(pred_np[i]))
            peak_ratios.append(p_max_out / p_max_in)

            spurious = sky & ((pred_np[i] - tgt_np[i]) > 6.0 * sig_in)
            false_speckles_per_scene.append(int(np.sum(spurious)))

            gx_in = np.diff(inp_np[i], axis=-1)
            gy_in = np.diff(inp_np[i], axis=-2)
            gx_out = np.diff(pred_np[i], axis=-1)
            gy_out = np.diff(pred_np[i], axis=-2)
            g_in = float(np.sqrt(np.mean(gx_in ** 2) + np.mean(gy_in ** 2)))
            g_out = float(np.sqrt(np.mean(gx_out ** 2) + np.mean(gy_out ** 2)))
            sky_grad_ratios.append(g_out / max(g_in, 1e-8))

    return {
        "n_low_snr_scenes": int(n_batches * batch_size),
        "low_snr_max_peak_ratio": round(float(np.max(peak_ratios)) if peak_ratios else 1.0, 4),
        "low_snr_median_peak_ratio": round(float(np.median(peak_ratios)) if peak_ratios else 1.0, 4),
        "low_snr_false_speckles_mean": round(
            float(np.mean(false_speckles_per_scene)) if false_speckles_per_scene else 0.0, 2
        ),
        "low_snr_sky_grad_ratio": round(float(np.median(sky_grad_ratios)) if sky_grad_ratios else 1.0, 4),
    }
