"""Scientific Phase 2 StarSep evaluation: faint-star recall, galaxy-core protection, and 60MP tiling."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch

from openastroai.data.generator import _xp_rng
from openastroai.export.tiling import TiledStarSeparator

from .photometry import compute_psnr_db, measure_aperture_fluxes


@torch.no_grad()
def evaluate_starsep_suite(
    sep_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    generator: Any,
    *,
    n_batches: int = 8,
    batch_size: int = 8,
    seed: int = 4000,
    asinh_scale: float = 0.05,
) -> dict[str, float]:
    """Evaluate faint-star recall, ``ObsCU`` galaxy-core false-removal, and reversibility."""
    generator._param_seed_counter = int(seed)
    generator.rng = _xp_rng(generator.xp, int(seed))
    max_rev_residual = 0.0
    starless_psnrs: list[float] = []
    stars_psnrs: list[float] = []

    det_recalls: list[bool] = []
    det_fluxes: list[float] = []
    gal_false_removed: list[bool] = []
    gal_loss_pcts: list[float] = []

    yy_loc, xx_loc = np.mgrid[-8:9, -8:9].astype(np.float64)
    plane_basis = np.stack([np.ones_like(xx_loc).ravel(), xx_loc.ravel(), yy_loc.ravel()], axis=1)
    plane_pinv = np.linalg.pinv(plane_basis)

    for b_idx in range(n_batches):
        batch = generator.generate_starsep_batch(
            batch_size,
            snr_range=(15.0, 40.0),
        )
        inp = batch["input"]
        t_sl = batch["target_starless"]
        t_st = batch["target_stars"]
        gal_nl = batch["galaxies_noiseless"]

        out = sep_fn(inp)
        p_sl = out["starless"].float()
        p_st = out["stars"].float()

        rev = float((p_sl + p_st - inp.float()).abs().max().item())
        max_rev_residual = max(max_rev_residual, rev)

        starless_psnrs.append(compute_psnr_db(p_sl, t_sl, asinh_scale=asinh_scale))
        stars_psnrs.append(compute_psnr_db(p_st, t_st, asinh_scale=asinh_scale))

        inp_np = inp[:, 0].detach().cpu().numpy()
        p_st_np = p_st[:, 0].detach().cpu().numpy()
        t_st_np = t_st[:, 0].detach().cpu().numpy()
        t_sl_np = t_sl[:, 0].detach().cpu().numpy()
        gal_np = gal_nl[:, 0].detach().cpu().numpy()
        star_coords = batch["star_coords"]
        gal_coords = batch["galaxy_coords"]
        snr_db = batch["params"]["snr_db"]

        for i in range(batch_size):
            sig_rms = max(float(np.std(inp_np[i])), 1e-5)
            pix_noise = sig_rms * (10.0 ** (-float(snr_db[i]) / 20.0))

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

            # 1. Detectable star & faint-star recall (direct zero-background aperture sum)
            sc = star_coords[i]
            h_img, w_img = t_st_np[i].shape
            f_true_st = _sum_aperture_fluxes(t_st_np[i], sc, r_ap=5.0)
            f_pred_st = _sum_aperture_fluxes(p_st_np[i], sc, r_ap=5.0)

            for idx_s, (sy, sx) in enumerate(sc):
                iy, ix = int(round(sy)), int(round(sx))
                if not (10 <= iy < h_img - 10 and 10 <= ix < w_img - 10):
                    continue
                patch = t_sl_np[i, iy - 8 : iy + 9, ix - 8 : ix + 9].astype(np.float64).ravel()
                plane_fit = plane_basis @ (plane_pinv @ patch)
                local_sigma = max(pix_noise, float(np.std(patch - plane_fit)))
                peak_val = float(np.max(t_st_np[i, iy - 3 : iy + 4, ix - 3 : ix + 4]))
                if peak_val >= 5.0 * local_sigma and f_true_st[idx_s] > 0.05:
                    recalled = (f_pred_st[idx_s] / f_true_st[idx_s]) >= 0.50
                    det_recalls.append(bool(recalled))
                    det_fluxes.append(float(f_true_st[idx_s]))

            # 2. Unambiguous ObsCU galaxy core false-removal rate (no foreground star within 10 px)
            gc = gal_coords[i]
            if len(gc) > 0:
                f_gal_true = _sum_aperture_fluxes(gal_np[i], gc, r_ap=4.5)
                f_gal_leaked = _sum_aperture_fluxes(p_st_np[i], gc, r_ap=4.5)
                for idx_g, (gy, gx) in enumerate(gc):
                    if len(sc) > 0:
                        d_min = float(np.min(np.hypot(sc[:, 0] - gy, sc[:, 1] - gx)))
                        if d_min < 10.0:
                            continue
                    if f_gal_true[idx_g] > 0.25:
                        loss_frac = float(f_gal_leaked[idx_g] / f_gal_true[idx_g])
                        gal_loss_pcts.append(loss_frac * 100.0)
                        gal_false_removed.append(loss_frac > 0.10)

    det_arr = np.asarray(det_recalls, dtype=bool)
    flux_arr = np.asarray(det_fluxes, dtype=np.float64)
    if len(det_arr) > 0:
        q35 = float(np.percentile(flux_arr, 35.0))
        faint_mask = flux_arr <= q35
        star_recall = float(np.mean(det_arr) * 100.0)
        faint_recall = float(np.mean(det_arr[faint_mask]) * 100.0) if np.any(faint_mask) else star_recall
    else:
        star_recall = 0.0
        faint_recall = 0.0

    gal_false_pct = float(np.mean(gal_false_removed) * 100.0) if gal_false_removed else 0.0
    gal_med_loss = float(np.median(gal_loss_pcts)) if gal_loss_pcts else 0.0

    return {
        "n_scenes": int(n_batches * batch_size),
        "n_detectable_stars": int(len(det_arr)),
        "n_isolated_galaxies": int(len(gal_false_removed)),
        "star_recall_pct": round(star_recall, 3),
        "faint_star_recall_pct": round(faint_recall, 3),
        "galaxy_core_false_removal_pct": round(gal_false_pct, 3),
        "median_galaxy_core_loss_pct": round(gal_med_loss, 4),
        "max_reversible_residual": float(f"{max_rev_residual:.3e}"),
        "starless_psnr_asinh_db": round(float(np.mean(starless_psnrs)), 3),
        "stars_psnr_asinh_db": round(float(np.mean(stars_psnrs)), 3),
    }


def benchmark_60mp_seamless_tiling(
    tile_fn: Callable[[np.ndarray], np.ndarray],
    *,
    width: int = 9576,
    height: int = 6388,
    tile_size: int = 512,
    overlap: int = 96,
    batch_size: int = 8,
    seed: int = 5000,
) -> dict[str, Any]:
    """Run 60MP (9576x6388) ``TiledStarSeparator`` and verify seam consistency & reversibility."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height:16, 0:width:16].astype(np.float32)
    coarse_neb = 0.08 * (1.0 + 0.5 * np.sin(2.0 * np.pi * xx / 2400.0) * np.cos(2.0 * np.pi * yy / 1800.0))
    # Tile smooth nebula + random stars + Gaussian noise onto full 60MP frame
    img = np.full((1, 1, height, width), 0.03, dtype=np.float32)
    img[0, 0] += np.repeat(np.repeat(coarse_neb, 16, axis=0), 16, axis=1)[:height, :width]

    n_stars = 4000
    sy = rng.integers(16, height - 16, size=n_stars)
    sx = rng.integers(16, width - 16, size=n_stars)
    fl = 0.1 * (rng.uniform(0.02, 1.0, size=n_stars) ** -1.1)
    fl = np.minimum(fl, 8.0).astype(np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w_pix = 0.25 if (dy == 0 and dx == 0) else (0.125 if abs(dy) + abs(dx) == 1 else 0.0625)
            img[0, 0, sy + dy, sx + dx] += fl * w_pix
    img += rng.normal(0.0, 0.005, size=img.shape).astype(np.float32)

    separator = TiledStarSeparator(tile_fn, tile_size=tile_size, overlap=overlap, batch_size=batch_size)
    t0 = time.perf_counter()
    out = separator.run_separate(img)
    elapsed = time.perf_counter() - t0

    starless = out["starless"]
    stars = out["stars"]
    rev_err = float(np.max(np.abs(starless + stars - img)))

    # Measure seam consistency on 24 interior overlap midpoints against centered 512x512 un-stitched reference
    ys = separator._tile_starts(height)
    xs = separator._tile_starts(width)
    half_t = tile_size // 2
    seam_errs: list[float] = []
    seam_maxs: list[float] = []

    seam_points: list[tuple[int, int]] = []
    for y0 in ys[1:-1]:
        y_mid = y0 + overlap // 2
        for x0 in xs[1:-1]:
            x_mid = x0 + overlap // 2
            if half_t <= y_mid < height - half_t and half_t <= x_mid < width - half_t:
                seam_points.append((y_mid, x_mid))
    seam_points = seam_points[:24]

    if seam_points:
        ref_crops = np.concatenate(
            [
                np.ascontiguousarray(img[:, :, ym - half_t : ym + half_t, xm - half_t : xm + half_t])
                for ym, xm in seam_points
            ],
            axis=0,
        )
        ref_out = np.asarray(tile_fn(ref_crops), dtype=np.float32)
        for idx, (ym, xm) in enumerate(seam_points):
            patch_tiled = starless[0, 0, ym - 32 : ym + 32, xm - 32 : xm + 32]
            patch_ref = ref_out[idx, 0, half_t - 32 : half_t + 32, half_t - 32 : half_t + 32]
            diff = np.abs(patch_tiled - patch_ref)
            seam_errs.append(float(np.mean(diff)))
            seam_maxs.append(float(np.max(diff)))

    return {
        "resolution": f"{width}x{height}",
        "megapixels": round((width * height) / 1e6, 2),
        "tile_size": tile_size,
        "overlap": overlap,
        "n_tiles": len(ys) * len(xs),
        "elapsed_sec": round(elapsed, 3),
        "max_reversible_residual": float(f"{rev_err:.3e}"),
        "n_seam_probes": len(seam_points),
        "seam_mean_abs_err": float(f"{(np.mean(seam_errs) if seam_errs else 0.0):.3e}"),
        "seam_median_abs_err": float(f"{(np.median(seam_errs) if seam_errs else 0.0):.3e}"),
        "seam_max_abs_err": float(f"{(np.max(seam_maxs) if seam_maxs else 0.0):.3e}"),
    }


@torch.no_grad()
def evaluate_starsep_dense_halo_stress_test(
    sep_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    generator: Any,
    *,
    n_batches: int = 4,
    batch_size: int = 4,
    seed: int = 4500,
) -> dict[str, float]:
    """Stress test StarSep on dense Milky Way starfields and bright-star halos."""
    generator._param_seed_counter = int(seed)
    generator.rng = _xp_rng(generator.xp, int(seed))

    p999_ins: list[float] = []
    p999_outs: list[float] = []
    bright_removals: list[float] = []
    star_l1_residuals: list[float] = []
    dark_hole_pcts: list[float] = []
    undershoot_p999s: list[float] = []
    neg_starless_pcts: list[float] = []

    for _ in range(n_batches):
        batch = generator.generate_starsep_batch(
            batch_size,
            snr_range=(12.0, 35.0),
            v11_augment=True,
        )
        inp = batch["input"]
        t_sl = batch["target_starless"]
        t_st = batch["target_stars"]
        gal_nl = batch["galaxies_noiseless"]

        out = sep_fn(inp)
        p_sl = out["starless"].float()

        inp_np = inp[:, 0].detach().cpu().numpy()
        p_sl_np = p_sl[:, 0].detach().cpu().numpy()
        t_sl_np = t_sl[:, 0].detach().cpu().numpy()
        t_st_np = t_st[:, 0].detach().cpu().numpy()
        gal_np = gal_nl[:, 0].detach().cpu().numpy()

        for i in range(batch_size):
            p999_in = float(np.percentile(inp_np[i], 99.9))
            p999_out = float(np.percentile(p_sl_np[i], 99.9))
            p999_ins.append(p999_in)
            p999_outs.append(p999_out)

            bright_mask = (t_st_np[i] > 0.25) & (gal_np[i] < 0.02)
            if np.any(bright_mask):
                res_err = np.abs(p_sl_np[i][bright_mask] - t_sl_np[i][bright_mask])
                ref_mag = np.maximum(t_st_np[i][bright_mask], 1e-4)
                removed_frac = 1.0 - float(np.median(res_err / ref_mag))
                bright_removals.append(removed_frac * 100.0)
                star_l1_residuals.append(float(np.mean(res_err)))

            star_pix = t_st_np[i] > 0.05
            if np.any(star_pix):
                under = np.maximum(t_sl_np[i][star_pix] - p_sl_np[i][star_pix], 0.0)
                dark_hole_pcts.append(float(np.mean((t_sl_np[i][star_pix] - p_sl_np[i][star_pix]) > 0.025)) * 100.0)
                undershoot_p999s.append(float(np.percentile(under, 99.9)))
            nonneg_ref = t_sl_np[i] >= 0.0
            if np.any(nonneg_ref):
                neg_starless_pcts.append(float(np.mean(p_sl_np[i][nonneg_ref] < 0.0)) * 100.0)

    mean_p999_in = float(np.mean(p999_ins)) if p999_ins else 0.0
    mean_p999_out = float(np.mean(p999_outs)) if p999_outs else 0.0
    drop_pct = ((mean_p999_in - mean_p999_out) / max(mean_p999_in, 1e-6)) * 100.0
    return {
        "n_dense_scenes": int(n_batches * batch_size),
        "dense_p999_in": round(mean_p999_in, 4),
        "dense_p999_starless": round(mean_p999_out, 4),
        "dense_p999_drop_pct": round(drop_pct, 2),
        "dense_bright_halo_removal_pct": round(float(np.median(bright_removals)) if bright_removals else 0.0, 2),
        "dense_bright_residual_l1": round(float(np.mean(star_l1_residuals)) if star_l1_residuals else 0.0, 5),
        "dense_dark_hole_pct": round(float(np.mean(dark_hole_pcts)) if dark_hole_pcts else 0.0, 3),
        "dense_p999_undershoot": round(float(np.mean(undershoot_p999s)) if undershoot_p999s else 0.0, 5),
        "dense_neg_starless_pct": round(float(np.mean(neg_starless_pcts)) if neg_starless_pcts else 0.0, 4),
    }
