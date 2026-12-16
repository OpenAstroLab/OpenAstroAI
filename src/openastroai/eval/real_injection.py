"""Real-sky observatory FITS star-injection recovery, local dark-hole, and RGB star-color metrics."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from openastroai.io import estimate_sky_stats

from .deconv import measure_object_shape
from .photometry import measure_aperture_fluxes


def _as_float64_2d(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"Expected 2D array for {name}, got shape {out.shape}")
    return out


def _as_float64_rgb(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 3 or out.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) array for {name}, got shape {out.shape}")
    return out


def _measure_centroids_and_fluxes(
    image_2d: np.ndarray,
    coords_yx: np.ndarray,
    *,
    r_ap: float = 5.0,
    r_in: float = 7.5,
    r_out: float = 11.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure local sky-subtracted aperture fluxes and flux-weighted centroids."""
    n = len(coords_yx)
    fluxes = np.empty((n,), dtype=np.float64)
    centroids = np.empty((n, 2), dtype=np.float64)
    h, w = image_2d.shape
    pad = int(math.ceil(r_out)) + 1

    for idx, (cy, cx) in enumerate(coords_yx):
        iy = int(round(float(cy)))
        ix = int(round(float(cx)))
        y0 = max(0, iy - pad)
        y1 = min(h, iy + pad + 1)
        x0 = max(0, ix - pad)
        x1 = min(w, ix + pad + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.sqrt((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)
        patch = image_2d[y0:y1, x0:x1]

        ann_mask = (rr >= r_in) & (rr <= r_out) & np.isfinite(patch)
        sky = float(np.median(patch[ann_mask])) if np.any(ann_mask) else 0.0

        ap_mask = (rr <= r_ap) & np.isfinite(patch)
        if not np.any(ap_mask):
            fluxes[idx] = 0.0
            centroids[idx] = (float(cy), float(cx))
            continue

        excess = patch[ap_mask] - sky
        flux = float(np.sum(excess))
        fluxes[idx] = flux

        weights = np.maximum(excess, 0.0)
        wsum = float(np.sum(weights))
        if wsum > 1e-12:
            c_y = float(np.sum(yy[ap_mask] * weights) / wsum)
            c_x = float(np.sum(xx[ap_mask] * weights) / wsum)
            centroids[idx] = (c_y, c_x)
        else:
            centroids[idx] = (float(cy), float(cx))

    return fluxes, centroids


def measure_local_annular_bg_bias(
    starless: Any,
    gt_starless: Any,
    star_coords: Any,
    *,
    fwhm_px: float | Sequence[float] | np.ndarray = 3.0,
    sky_sigma: float | None = None,
    r_in_scale: float = 0.8,
    r_out_scale: float = 2.8,
) -> dict[str, float | int]:
    """Measure normalized local annular dark-hole / halo residual bias around star coordinates.

    Computes ``d_local = median((starless - gt_starless)[annulus]) / max(sky_sigma, 1e-8)``
    where ``annulus`` spans ``[max(2.0, r_in_scale * fwhm), max(6.0, r_out_scale * fwhm)]``.
    Negative values indicate over-subtraction craters; positive values indicate unremoved halos.
    """
    sl = _as_float64_2d(starless, "starless")
    gt = _as_float64_2d(gt_starless, "gt_starless")
    if sl.shape != gt.shape:
        raise ValueError(f"Shape mismatch between starless {sl.shape} and gt_starless {gt.shape}")

    coords = np.asarray(star_coords, dtype=np.float64)
    if coords.size == 0:
        return {
            "n_measured": 0,
            "median_abs_local_bias_sigma": 0.0,
            "p95_abs_local_bias_sigma": 0.0,
            "median_signed_local_bias_sigma": 0.0,
            "neg_crater_frac_gt_1sigma": 0.0,
            "pos_halo_frac_gt_1sigma": 0.0,
        }
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected star_coords shape (N, 2), got {coords.shape}")

    if np.ndim(fwhm_px) == 0:
        fwhms = np.full((len(coords),), float(fwhm_px), dtype=np.float64)
    else:
        fwhms = np.asarray(fwhm_px, dtype=np.float64)
        if fwhms.shape != (len(coords),):
            raise ValueError(f"Expected fwhm_px shape ({len(coords)},), got {fwhms.shape}")

    if sky_sigma is None:
        _, sigma = estimate_sky_stats(gt)
    else:
        sigma = float(sky_sigma)
    denom = max(sigma, 1e-8)

    diff = sl - gt
    h, w = diff.shape
    biases: list[float] = []
    for (cy, cx), fwhm in zip(coords, fwhms):
        r_in = max(2.0, float(r_in_scale) * max(float(fwhm), 1.0))
        r_out = max(6.0, float(r_out_scale) * max(float(fwhm), 1.0))
        if r_out <= r_in:
            r_out = r_in + 2.0
        pad = int(math.ceil(r_out)) + 1
        iy, ix = int(round(float(cy))), int(round(float(cx)))
        y0, y1 = max(0, iy - pad), min(h, iy + pad + 1)
        x0, x1 = max(0, ix - pad), min(w, ix + pad + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.sqrt((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)
        patch = diff[y0:y1, x0:x1]
        ann = (rr >= r_in) & (rr <= r_out) & np.isfinite(patch)
        if int(np.sum(ann)) < 8:
            continue
        biases.append(float(np.median(patch[ann])) / denom)

    if not biases:
        return {
            "n_measured": 0,
            "median_abs_local_bias_sigma": 0.0,
            "p95_abs_local_bias_sigma": 0.0,
            "median_signed_local_bias_sigma": 0.0,
            "neg_crater_frac_gt_1sigma": 0.0,
            "pos_halo_frac_gt_1sigma": 0.0,
        }

    arr_b = np.asarray(biases, dtype=np.float64)
    abs_b = np.abs(arr_b)
    return {
        "n_measured": int(arr_b.size),
        "median_abs_local_bias_sigma": round(float(np.median(abs_b)), 4),
        "p95_abs_local_bias_sigma": round(float(np.percentile(abs_b, 95.0)), 4),
        "median_signed_local_bias_sigma": round(float(np.median(arr_b)), 4),
        "neg_crater_frac_gt_1sigma": round(float(np.mean(arr_b < -1.0)), 4),
        "pos_halo_frac_gt_1sigma": round(float(np.mean(arr_b > 1.0)), 4),
    }


def measure_rgb_star_color_preservation(
    rgb_out: Any,
    rgb_gt: Any,
    star_coords: Any,
    *,
    r_ap: float = 5.0,
    r_in: float = 7.5,
    r_out: float = 11.0,
    min_snr: float = 30.0,
) -> dict[str, float | int]:
    """Measure photometric RGB color shifts (mag) and inter-channel centroid drift (px)."""
    out = _as_float64_rgb(rgb_out, "rgb_out")
    gt = _as_float64_rgb(rgb_gt, "rgb_gt")
    if out.shape != gt.shape:
        raise ValueError(f"Shape mismatch between rgb_out {out.shape} and rgb_gt {gt.shape}")

    coords = np.asarray(star_coords, dtype=np.float64)
    if coords.size == 0:
        return {
            "n_eligible_stars": 0,
            "n_rgb_stars": 0,
            "rgb_star_recovery_pct": 0.0,
            "median_abs_color_err_mag": 0.0,
            "p95_abs_color_err_mag": 0.0,
            "median_interchannel_centroid_drift_px": 0.0,
            "p95_interchannel_centroid_drift_px": 0.0,
        }
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"Expected star_coords shape (N, 2), got {coords.shape}")

    ap_noise_factor = math.sqrt(math.pi * float(r_ap) * float(r_ap))
    f_gt = np.empty((3, len(coords)), dtype=np.float64)
    f_out = np.empty((3, len(coords)), dtype=np.float64)
    c_gt = np.empty((3, len(coords), 2), dtype=np.float64)
    c_out = np.empty((3, len(coords), 2), dtype=np.float64)
    sigmas = np.empty((3,), dtype=np.float64)

    for ch in range(3):
        _, sig_c = estimate_sky_stats(gt[ch])
        sigmas[ch] = max(float(sig_c), 1e-8)
        f_gt[ch], c_gt[ch] = _measure_centroids_and_fluxes(gt[ch], coords, r_ap=r_ap, r_in=r_in, r_out=r_out)
        f_out[ch], c_out[ch] = _measure_centroids_and_fluxes(out[ch], coords, r_ap=r_ap, r_in=r_in, r_out=r_out)

    snr_thresh = float(min_snr) * sigmas[:, None] * ap_noise_factor
    gt_eligible = np.all(f_gt > snr_thresh, axis=0)
    n_eligible = int(np.sum(gt_eligible))
    valid = gt_eligible & np.all(f_out > 1e-12, axis=0)
    if not np.any(valid):
        return {
            "n_eligible_stars": n_eligible,
            "n_rgb_stars": 0,
            "rgb_star_recovery_pct": 0.0,
            "median_abs_color_err_mag": 0.0,
            "p95_abs_color_err_mag": 0.0,
            "median_interchannel_centroid_drift_px": 0.0,
            "p95_interchannel_centroid_drift_px": 0.0,
        }

    fg = f_gt[:, valid]
    fo = f_out[:, valid]
    d_rg = -2.5 * np.log10((fo[0] / fo[1]) / (fg[0] / fg[1]))
    d_gb = -2.5 * np.log10((fo[1] / fo[2]) / (fg[1] / fg[2]))
    abs_color_errs = np.maximum(np.abs(d_rg), np.abs(d_gb))

    cg = c_gt[:, valid, :]
    co = c_out[:, valid, :]
    diff_rg = (co[0] - co[1]) - (cg[0] - cg[1])
    diff_gb = (co[1] - co[2]) - (cg[1] - cg[2])
    drift_rg = np.hypot(diff_rg[:, 0], diff_rg[:, 1])
    drift_gb = np.hypot(diff_gb[:, 0], diff_gb[:, 1])
    drifts = np.maximum(drift_rg, drift_gb)

    n_valid = int(np.sum(valid))
    recovery_pct = round(100.0 * n_valid / max(n_eligible, 1), 2)
    return {
        "n_eligible_stars": n_eligible,
        "n_rgb_stars": n_valid,
        "rgb_star_recovery_pct": recovery_pct,
        "median_abs_color_err_mag": round(float(np.median(abs_color_errs)), 5),
        "p95_abs_color_err_mag": round(float(np.percentile(abs_color_errs, 95.0)), 5),
        "median_interchannel_centroid_drift_px": round(float(np.median(drifts)), 5),
        "p95_interchannel_centroid_drift_px": round(float(np.percentile(drifts, 95.0)), 5),
    }


def _moffat_stamp(dy: float, dx: float, fwhm: float, beta: float, half: int = 16) -> np.ndarray:
    alpha = max(float(fwhm), 0.5) / (2.0 * math.sqrt((2.0 ** (1.0 / float(beta))) - 1.0))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    r2 = (yy - dy) ** 2 + (xx - dx) ** 2
    psf = (1.0 + r2 / (alpha * alpha)) ** (-float(beta))
    return psf / max(float(np.sum(psf)), 1e-12)


def inject_synthetic_stars(
    image_2d: Any,
    *,
    n_stars: int = 60,
    fwhm_range: tuple[float, float] = (2.2, 4.5),
    snr_range: tuple[float, float] = (20.0, 200.0),
    beta_moffat: float = 3.5,
    border_px: int = 20,
    min_sep_px: float = 18.0,
    seed: int = 1300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Inject deterministic Moffat PSF calibration stars onto a real 2D linear FITS frame."""
    img = _as_float64_2d(image_2d, "image_2d").astype(np.float32, copy=False)
    h, w = img.shape
    if h <= 2 * border_px or w <= 2 * border_px:
        raise ValueError(f"Frame {img.shape} is too small for border_px={border_px}")

    _, sky_sigma = estimate_sky_stats(img)
    sig = max(float(sky_sigma), 1e-6)
    ap_sigma = sig * math.sqrt(math.pi * (5.5 ** 2))

    rng = np.random.default_rng(int(seed))
    min_sep2 = float(min_sep_px * min_sep_px)
    coords: list[tuple[float, float]] = []
    max_attempts = max(int(n_stars) * 40, 400)
    for _ in range(max_attempts):
        if len(coords) >= int(n_stars):
            break
        cy = float(rng.uniform(border_px, h - border_px))
        cx = float(rng.uniform(border_px, w - border_px))
        if all((cy - py) ** 2 + (cx - px) ** 2 >= min_sep2 for py, px in coords):
            coords.append((cy, cx))

    if not coords:
        raise RuntimeError(f"Could not place any injected stars inside frame {img.shape}")

    coords_arr = np.asarray(coords, dtype=np.float64)
    n_placed = len(coords_arr)
    fwhms = rng.uniform(float(fwhm_range[0]), float(fwhm_range[1]), size=(n_placed,))
    snrs = np.exp(rng.uniform(math.log(max(float(snr_range[0]), 1.0)), math.log(max(float(snr_range[1]), 1.1)), size=(n_placed,)))

    star_layer = np.zeros((h, w), dtype=np.float64)
    half = 16
    for idx in range(n_placed):
        cy, cx = float(coords_arr[idx, 0]), float(coords_arr[idx, 1])
        iy, ix = int(round(cy)), int(round(cx))
        dy, dx = cy - iy, cx - ix
        stamp = _moffat_stamp(dy, dx, float(fwhms[idx]), beta_moffat, half=half)
        # Calibrate amplitude so sky-subtracted aperture sum inside r_ap=5.5 matches target SNR * ap_sigma
        ap_unit = float(measure_aperture_fluxes(stamp, [(half + dy, half + dx)], r_ap=5.5, r_in=7.5, r_out=11.0)[0])
        scale_flux = (float(snrs[idx]) * ap_sigma) / max(ap_unit, 1e-6)

        y0, y1 = max(0, iy - half), min(h, iy + half + 1)
        x0, x1 = max(0, ix - half), min(w, ix + half + 1)
        sy0, sy1 = y0 - (iy - half), (2 * half + 1) - ((iy + half + 1) - y1)
        sx0, sx1 = x0 - (ix - half), (2 * half + 1) - ((ix + half + 1) - x1)
        star_layer[y0:y1, x0:x1] += stamp[sy0:sy1, sx0:sx1] * scale_flux

    star_layer_f32 = star_layer.astype(np.float32)
    injected_img = (img + star_layer_f32).astype(np.float32)
    true_fluxes = measure_aperture_fluxes(star_layer_f32, coords_arr, r_ap=5.5, r_in=7.5, r_out=11.0)
    return injected_img, star_layer_f32, coords_arr, true_fluxes, fwhms


def evaluate_real_fits_injection(
    pipe: Any,
    frames: Mapping[str, Any],
    *,
    n_stars_per_frame: int = 40,
    fwhm_range: tuple[float, float] = (2.2, 4.5),
    snr_range: tuple[float, float] = (20.0, 200.0),
    seed: int = 1300,
) -> dict[str, Any]:
    """Run differential injected-star photometry, Deconv FWHM/centroid, and StarSep local dark-hole evaluation."""
    if not frames:
        raise ValueError("frames mapping must contain at least one 2D image")

    per_frame: dict[str, Any] = {}
    all_den_ratios: list[float] = []
    all_den_drifts: list[float] = []
    all_sep_recalls: list[bool] = []
    all_sep_local_abs: list[float] = []
    all_sep_local_signed: list[float] = []
    all_sep_craters: list[float] = []
    all_sep_halos: list[float] = []
    all_sep_rel_res: list[float] = []
    all_dec_shrinks: list[float] = []
    all_dec_ratios: list[float] = []
    all_dec_drifts: list[float] = []

    for frame_idx, (name, raw) in enumerate(sorted(frames.items())):
        orig = _as_float64_2d(raw, f"frames[{name!r}]").astype(np.float32, copy=False)
        _, sky_sigma = estimate_sky_stats(orig)
        inj, star_layer, coords, true_fluxes, fwhms = inject_synthetic_stars(
            orig,
            n_stars=n_stars_per_frame,
            fwhm_range=fwhm_range,
            snr_range=snr_range,
            seed=int(seed) + frame_idx * 97,
        )
        _, true_centroids = _measure_centroids_and_fluxes(star_layer.astype(np.float64), coords, r_ap=5.5, r_in=7.5, r_out=11.0)

        den_orig = np.asarray(pipe.denoise(orig, normalize="auto"), dtype=np.float32)
        den_inj = np.asarray(pipe.denoise(inj, normalize="auto"), dtype=np.float32)
        den_diff = (den_inj - den_orig).astype(np.float64)

        f_den, c_den = _measure_centroids_and_fluxes(den_diff, coords, r_ap=5.5, r_in=7.5, r_out=11.0)
        valid_flux = true_fluxes > 1e-12
        den_ratios = f_den[valid_flux] / true_fluxes[valid_flux]
        den_drifts = np.hypot(c_den[:, 0] - true_centroids[:, 0], c_den[:, 1] - true_centroids[:, 1])

        sep_orig = pipe.starsep(orig, normalize="auto")
        sep_inj = pipe.starsep(inj, normalize="auto")
        sl_orig = np.asarray(sep_orig["starless"], dtype=np.float32)
        st_orig = np.asarray(sep_orig["stars"], dtype=np.float32)
        sl_inj = np.asarray(sep_inj["starless"], dtype=np.float32)
        st_inj = np.asarray(sep_inj["stars"], dtype=np.float32)
        st_diff = (st_inj - st_orig).astype(np.float64)

        f_sep, _ = _measure_centroids_and_fluxes(st_diff, coords, r_ap=5.5, r_in=7.5, r_out=11.0)
        sep_recalls = (f_sep[valid_flux] >= 0.70 * true_fluxes[valid_flux]).tolist()
        local_stats = measure_local_annular_bg_bias(
            sl_inj,
            sl_orig,
            coords,
            fwhm_px=fwhms,
            sky_sigma=float(sky_sigma),
        )
        dyn_range = max(float(np.max(inj) - np.min(inj)), 1e-6)
        rev_err = float(np.max(np.abs((sl_inj + st_inj) - inj)))
        rel_rev_err = rev_err / dyn_range

        dec_orig = np.asarray(pipe.deconv(orig, normalize="auto"), dtype=np.float32)
        dec_inj = np.asarray(pipe.deconv(inj, normalize="auto"), dtype=np.float32)
        dec_diff = (dec_inj - dec_orig).astype(np.float64)

        f_dec, c_dec = _measure_centroids_and_fluxes(dec_diff, coords, r_ap=5.5, r_in=7.5, r_out=11.0)
        dec_ratios = f_dec[valid_flux] / true_fluxes[valid_flux]
        dec_drifts = np.hypot(c_dec[:, 0] - true_centroids[:, 0], c_dec[:, 1] - true_centroids[:, 1])

        fwhm_shrinks: list[float] = []
        star_f64 = star_layer.astype(np.float64)
        for cy, cx in coords:
            sh_in = measure_object_shape(star_f64, float(cy), float(cx))
            sh_out = measure_object_shape(dec_diff, float(cy), float(cx))
            if sh_in["fwhm_px"] > 0.5 and sh_out["fwhm_px"] > 0.5:
                fwhm_shrinks.append(((sh_in["fwhm_px"] - sh_out["fwhm_px"]) / sh_in["fwhm_px"]) * 100.0)

        all_den_ratios.extend(den_ratios.tolist())
        all_den_drifts.extend(den_drifts.tolist())
        all_sep_recalls.extend(sep_recalls)
        if int(local_stats["n_measured"]) > 0:
            all_sep_local_abs.append(float(local_stats["median_abs_local_bias_sigma"]))
            all_sep_local_signed.append(float(local_stats["median_signed_local_bias_sigma"]))
            all_sep_craters.append(float(local_stats["neg_crater_frac_gt_1sigma"]))
            all_sep_halos.append(float(local_stats["pos_halo_frac_gt_1sigma"]))
        all_sep_rel_res.append(rel_rev_err)
        all_dec_shrinks.extend(fwhm_shrinks)
        all_dec_ratios.extend(dec_ratios.tolist())
        all_dec_drifts.extend(dec_drifts.tolist())

        per_frame[name] = {
            "n_injected": int(len(coords)),
            "sky_sigma_adu": round(float(sky_sigma), 5),
            "denoise_signed_flux_bias_pct": round(float(np.median(den_ratios - 1.0)) * 100.0, 3),
            "denoise_abs_rel_flux_err_pct": round(float(np.median(np.abs(den_ratios - 1.0))) * 100.0, 3),
            "denoise_centroid_drift_px": round(float(np.median(den_drifts)), 4),
            "starsep_injected_recall_pct": round(float(np.mean(sep_recalls)) * 100.0, 2),
            "starsep_rel_reversible_residual": float(f"{rel_rev_err:.3e}"),
            "starsep_local_annular_bias": local_stats,
            "deconv_fwhm_shrinkage_pct": round(float(np.median(fwhm_shrinks)) if fwhm_shrinks else 0.0, 2),
            "deconv_signed_flux_bias_pct": round(float(np.median(dec_ratios - 1.0)) * 100.0, 3),
            "deconv_centroid_drift_px": round(float(np.median(dec_drifts)), 4),
        }

    dr_arr = np.asarray(all_den_ratios, dtype=np.float64)
    dc_arr = np.asarray(all_dec_ratios, dtype=np.float64)
    return {
        "n_frames": len(per_frame),
        "n_total_injected_stars": int(len(all_den_ratios)),
        "summary": {
            "denoise_signed_flux_bias_pct": round(float(np.median(dr_arr - 1.0)) * 100.0, 3) if dr_arr.size else 0.0,
            "denoise_abs_rel_flux_err_pct": round(float(np.median(np.abs(dr_arr - 1.0))) * 100.0, 3) if dr_arr.size else 0.0,
            "denoise_centroid_drift_px": round(float(np.median(all_den_drifts)), 4) if all_den_drifts else 0.0,
            "starsep_injected_recall_pct": round(float(np.mean(all_sep_recalls)) * 100.0, 2) if all_sep_recalls else 0.0,
            "starsep_median_abs_local_bias_sigma": round(float(np.median(all_sep_local_abs)), 4) if all_sep_local_abs else 0.0,
            "starsep_median_signed_local_bias_sigma": round(float(np.median(all_sep_local_signed)), 4) if all_sep_local_signed else 0.0,
            "starsep_neg_crater_frac_gt_1sigma": round(float(np.mean(all_sep_craters)), 4) if all_sep_craters else 0.0,
            "starsep_pos_halo_frac_gt_1sigma": round(float(np.mean(all_sep_halos)), 4) if all_sep_halos else 0.0,
            "starsep_max_rel_reversible_residual": float(f"{max(all_sep_rel_res) if all_sep_rel_res else 0.0:.3e}"),
            "deconv_fwhm_shrinkage_pct": round(float(np.median(all_dec_shrinks)) if all_dec_shrinks else 0.0, 2),
            "deconv_signed_flux_bias_pct": round(float(np.median(dc_arr - 1.0)) * 100.0, 3) if dc_arr.size else 0.0,
            "deconv_centroid_drift_px": round(float(np.median(all_dec_drifts)), 4) if all_dec_drifts else 0.0,
        },
        "per_frame": per_frame,
    }
