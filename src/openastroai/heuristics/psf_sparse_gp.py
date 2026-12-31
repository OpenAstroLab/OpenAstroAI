"""Explicit isolated-star morphological filter + tiny fixed-grid Sparse GP 2D PSF field estimator."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import maximum_filter, zoom

from openastroai.io.normalize import PSFFieldEstimate, estimate_sky_stats


@dataclass(frozen=True)
class StarMorphology:
    """Explicit physical morphological features of a single isolated stellar candidate."""

    y: float
    x: float
    ny: float
    nx: float
    snr_peak: float
    fwhm_px: float
    e1: float
    e2: float
    hfd_over_fwhm: float
    kurtosis_r: float
    neighbor_ratio: float
    coma_skew: float


def extract_isolated_star_morphologies(
    image_2d: np.ndarray,
    *,
    snr_threshold: float = 10.0,
    max_stars: int = 128,
    stamp_radius: int = 12,
    psf_encoding: str = "physical",
    model_sigma_w: float = 4.5,
) -> list[StarMorphology]:
    """Detect candidate peaks and compute adaptive-window morphological features separating stars from galaxies/blends.

    Args:
        psf_encoding: ``"physical"`` returns full 2x2 deconvolved Gaussian-equivalent ``(fwhm_px, e1, e2)``.
            ``"model"`` projects the deconvolved covariance onto the exact ``sigma_w=4.5`` Gaussian-windowed
            conditioning contract used to train frozen ``Deconv-Mono+PSF v2.1`` / ``Deconv-RGB+PSF v3.0``
            (matching ``openastroai.data.scene_ops.compute_corner_psf_moments``).
    """
    enc = psf_encoding.lower()
    if enc not in ("physical", "model"):
        raise ValueError(f"Unsupported psf_encoding {psf_encoding!r}; expected 'physical' or 'model'")
    h, w = image_2d.shape
    r = max(8, int(stamp_radius))
    if h < 2 * r + 3 or w < 2 * r + 3:
        return []

    bg, sigma = estimate_sky_stats(image_2d)
    if sigma <= 0.0:
        return []

    det_r = max(5, r // 2)
    local_max = maximum_filter(image_2d, size=2 * det_r + 1, mode="nearest")
    peak_floor = bg + float(snr_threshold) * sigma
    # Only reject truly clipped flat-top plateaus (ADC/FITS saturation), not bright unsaturated stars
    img_max = float(np.max(image_2d))
    n_at_ceil = int(np.sum(image_2d >= bg + 0.995 * max(img_max - bg, 0.0)))
    has_clip_ceiling = n_at_ceil >= 6 and (img_max - bg) > 50.0 * sigma
    cand_mask = (image_2d == local_max) & (image_2d >= peak_floor)
    if has_clip_ceiling:
        cand_mask &= image_2d < (bg + 0.99 * (img_max - bg))
    cand_mask[:r, :] = False
    cand_mask[-r:, :] = False
    cand_mask[:, :r] = False
    cand_mask[:, -r:] = False

    ys, xs = np.nonzero(cand_mask)
    if ys.size == 0:
        return []

    order = np.argsort(image_2d[ys, xs])[::-1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    rr2 = xx * xx + yy * yy
    rr = np.sqrt(rr2)
    ann_mask = (rr >= float(r - 2)) & (rr <= float(r))
    core_mask = rr <= float(r - 2)
    nbr_mask = (rr >= 4.0) & (rr <= float(r - 1.5))

    raw_stars: list[StarMorphology] = []
    for idx in order[: max(int(max_stars) * 4, 256)]:
        cy, cx = int(ys[idx]), int(xs[idx])
        patch = image_2d[cy - r : cy + r + 1, cx - r : cx + r + 1]
        ann_vals = patch[ann_mask]
        loc_bg = float(np.median(ann_vals))
        loc_sig = max(1.4826 * float(np.median(np.abs(ann_vals - loc_bg))), sigma * 0.5, 1e-9)
        sub = patch - loc_bg
        peak_val = float(sub[r, r])
        snr_peak = peak_val / loc_sig
        if snr_peak < float(snr_threshold):
            continue

        # Reject cosmic rays (1-px), flat-top saturated cores, and huge saturated blobs
        n_half = int(np.sum(sub[core_mask] >= 0.5 * peak_val))
        if n_half < 2 or n_half > int(0.50 * np.sum(core_mask)):
            continue
        core3 = sub[r - 1 : r + 2, r - 1 : r + 2]
        if int(np.sum(core3 >= 0.985 * peak_val)) >= 4:
            continue

        # Neighbor isolation check: detect secondary peaks in [4, r-1.5]
        sub_lmax = maximum_filter(sub, size=3, mode="nearest")
        sec_peaks = sub[(sub == sub_lmax) & nbr_mask]
        nbr_ratio = float(np.max(sec_peaks) / peak_val) if sec_peaks.size > 0 else 0.0
        if nbr_ratio > 0.35:
            continue

        # Adaptive Gaussian-window moment estimation (3 iterations handles FWHM 1.0..10.5 px without truncation)
        sig_w = 3.5
        sig_w_used = sig_w
        mx = my = 0.0
        ixx = iyy = ixy = 0.0
        var_true = 1.0
        wt = None
        w_sum = 0.0
        valid_iter = True
        for _ in range(3):
            sig_w_used = sig_w
            dx0 = xx - mx
            dy0 = yy - my
            w_g = np.exp(-0.5 * (dx0 * dx0 + dy0 * dy0) / (sig_w_used * sig_w_used))
            wt = sub * w_g
            w_sum = float(np.sum(wt))
            if w_sum <= 1e-12:
                valid_iter = False
                break
            mx_new = float(np.sum(wt * xx) / w_sum)
            my_new = float(np.sum(wt * yy) / w_sum)
            if abs(mx_new) > 2.5 or abs(my_new) > 2.5:
                valid_iter = False
                break
            mx, my = mx_new, my_new
            dx = xx - mx
            dy = yy - my
            ixx = float(np.sum(wt * dx * dx) / w_sum)
            iyy = float(np.sum(wt * dy * dy) / w_sum)
            ixy = float(np.sum(wt * dx * dy) / w_sum)
            if ixx <= 0.0 or iyy <= 0.0:
                valid_iter = False
                break
            var_obs = 0.5 * (ixx + iyy)
            sig_w2 = sig_w_used * sig_w_used
            if var_obs >= 0.94 * sig_w2:
                sig_w = min(7.0, sig_w_used * 1.45)
                var_true = max(var_obs * 1.5, 1e-4)
            else:
                var_true = (var_obs * sig_w2) / max(sig_w2 - var_obs, 0.06 * sig_w2)
                sig_w = float(np.clip(1.65 * math.sqrt(max(var_true, 1e-4)), 2.2, 6.8))

        if not valid_iter or wt is None or w_sum <= 1e-12:
            continue
        denom = ixx + iyy
        if denom <= 1e-9:
            continue
        # Exact 2x2 Gaussian-window covariance deconvolution using sig_w_used (the window that produced ixx/iyy/ixy)
        cov_obs = np.array([[ixx, ixy], [ixy, iyy]], dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov_obs)
        if eigvals[0] <= 1e-9 or eigvals[1] <= 1e-9:
            continue
        sig_w2 = sig_w_used * sig_w_used
        eig_true = (eigvals * sig_w2) / np.maximum(sig_w2 - eigvals, 0.06 * sig_w2)
        cov_true = (eigvecs * eig_true[None, :]) @ eigvecs.T
        ixx_t, iyy_t, ixy_t = float(cov_true[0, 0]), float(cov_true[1, 1]), float(cov_true[0, 1])
        denom_t = ixx_t + iyy_t
        if denom_t <= 1e-9:
            continue
        fwhm_phys = float(2.354820045 * math.sqrt(max(0.5 * denom_t, 1e-6)))
        if not (0.8 <= fwhm_phys <= 13.5):
            continue

        if enc == "model":
            # Project physical Sigma_true onto the frozen Deconv sigma_w=4.5 weighted-moment contract
            mw2 = float(model_sigma_w) * float(model_sigma_w)
            eig_m = (eig_true * mw2) / (eig_true + mw2)
            cov_m = (eigvecs * eig_m[None, :]) @ eigvecs.T
            ixx_m, iyy_m, ixy_m = float(cov_m[0, 0]), float(cov_m[1, 1]), float(cov_m[0, 1])
            denom_m = max(ixx_m + iyy_m, 1e-9)
            e1_raw = (ixx_m - iyy_m) / denom_m
            e2_raw = (2.0 * ixy_m) / denom_m
            sig_m2 = 0.5 * denom_m
            var_m_deconv = (sig_m2 * mw2) / max(mw2 - sig_m2, 0.05 * mw2)
            fwhm = float(2.354820045 * math.sqrt(max(var_m_deconv, 1e-6)))
        else:
            e1_raw = (ixx_t - iyy_t) / denom_t
            e2_raw = (2.0 * ixy_t) / denom_t
            fwhm = fwhm_phys

        # Jointly enforce physical ellipticity norm sqrt(e1^2 + e2^2) <= 0.85 < 1.0
        ell_raw = math.hypot(e1_raw, e2_raw)
        if ell_raw > 0.85:
            scale_e = 0.85 / ell_raw
            e1, e2 = float(e1_raw * scale_e), float(e2_raw * scale_e)
        else:
            e1, e2 = float(e1_raw), float(e2_raw)

        # Shape-invariant morphological discriminators (separate stars from extended galaxies & saturated flat-tops)
        dx = xx - mx
        dy = yy - my
        r_c = np.sqrt(dx * dx + dy * dy)
        ap_lim = min(float(r - 2), max(5.0, 2.2 * fwhm))
        ap_m = (r_c <= ap_lim) & (sub > 0.0)
        if int(np.sum(ap_m)) < 4:
            continue
        r_ap = r_c[ap_m]
        v_ap = sub[ap_m]
        ord_r = np.argsort(r_ap)
        cdf = np.cumsum(v_ap[ord_r])
        tot_f = float(cdf[-1])
        if tot_f <= 1e-12:
            continue
        hfr_idx = int(np.searchsorted(cdf, 0.5 * tot_f))
        hfd = 2.0 * float(r_ap[ord_r[min(hfr_idx, ord_r.size - 1)]])
        hfd_over_fwhm = hfd / max(fwhm, 0.5)

        r2_c = dx * dx + dy * dy
        m4 = float(np.sum(wt * r2_c * r2_c) / w_sum)
        kurtosis_r = m4 / max(denom * denom, 1e-9)

        # Normalized 3rd-moment coma asymmetry proxy
        m30 = float(np.sum(wt * dx * r2_c) / w_sum)
        m03 = float(np.sum(wt * dy * r2_c) / w_sum)
        coma_skew = math.hypot(m30, m03) / max((0.5 * denom) ** 1.5, 1e-6)

        if not (0.50 <= hfd_over_fwhm <= 1.85):
            continue
        if not (1.15 <= kurtosis_r <= 4.20):
            continue

        raw_stars.append(
            StarMorphology(
                y=float(cy) + my,
                x=float(cx) + mx,
                ny=((float(cy) + my) / max(float(h - 1), 1.0)) * 2.0 - 1.0,
                nx=((float(cx) + mx) / max(float(w - 1), 1.0)) * 2.0 - 1.0,
                snr_peak=float(snr_peak),
                fwhm_px=fwhm,
                e1=e1,
                e2=e2,
                hfd_over_fwhm=float(hfd_over_fwhm),
                kurtosis_r=float(kurtosis_r),
                neighbor_ratio=float(nbr_ratio),
                coma_skew=float(coma_skew),
            )
        )
        if len(raw_stars) >= int(max_stars) * 2:
            break

    if len(raw_stars) < 10:
        return raw_stars[: int(max_stars)]

    # Robust morphological stellar-locus gate in shape-invariant (hfd/fwhm, kurtosis) space
    # (preserves true high-FWHM corner coma stars while rejecting extended galaxies)
    hf = np.array([s.hfd_over_fwhm for s in raw_stars], dtype=np.float64)
    ku = np.array([s.kurtosis_r for s in raw_stars], dtype=np.float64)
    fw = np.array([s.fwhm_px for s in raw_stars], dtype=np.float64)

    med_hf = float(np.median(hf))
    mad_hf = max(1.4826 * float(np.median(np.abs(hf - med_hf))), 0.12)
    med_ku = float(np.median(ku))
    mad_ku = max(1.4826 * float(np.median(np.abs(ku - med_ku))), 0.25)
    med_fw = float(np.median(fw))
    mad_fw = max(1.4826 * float(np.median(np.abs(fw - med_fw))), 0.60)

    z_morph = np.hypot((hf - med_hf) / mad_hf, (ku - med_ku) / mad_ku)
    keep = (z_morph <= 3.5) & (np.abs(fw - med_fw) <= 4.5 * mad_fw)
    filtered = [s for s, ok in zip(raw_stars, keep) if ok]
    if len(filtered) < 6:
        filtered = raw_stars
    return filtered[: int(max_stars)]


def _matern32_kernel(a: np.ndarray, b: np.ndarray, lengthscale: float, variance: float) -> np.ndarray:
    """Isotropic Matérn-3/2 covariance matrix ``(len(a), len(b))``."""
    diff = a[:, None, :] - b[None, :, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    scaled = (math.sqrt(3.0) / max(float(lengthscale), 1e-4)) * dist
    return float(variance) * (1.0 + scaled) * np.exp(-scaled)


def _quad_basis(xy: np.ndarray) -> np.ndarray:
    """2nd-order optical polynomial basis ``[1, x, y, x^2, x*y, y^2]`` on normalized ``[-1, 1]^2``."""
    x = xy[:, 0]
    y = xy[:, 1]
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)


def _fit_vfe_sparse_gp_1d(
    xy: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    inducing_z: np.ndarray,
    grid_xy: np.ndarray,
    *,
    snr_noise_scale: float,
    min_noise_std: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit semi-parametric quadratic-mean + heteroscedastic Matérn-3/2 VFE Sparse GP (Universal Kriging).

    Combines a regularized 2nd-order polynomial mean function (capturing global radial telescope
    field curvature cleanly even into star-poor corners) with a 25-inducing-point Matérn-3/2 GP
    residual (capturing 4th-order coma, tilt, and local aberrations) plus combined epistemic mean
    and GP posterior predictive standard deviation.
    """
    n = xy.shape[0]
    m = inducing_z.shape[0]
    eye_m = np.eye(m, dtype=np.float64)

    # Step 1: Heteroscedastic ridge-regularized quadratic optical trend m(x, y) = h(x, y)^T beta
    h_obs = _quad_basis(xy)  # (N, 6)
    h_grid = _quad_basis(grid_xy)  # (G, 6)
    obs_var0 = min_noise_std * min_noise_std + (snr_noise_scale / np.maximum(snr, 5.0)) ** 2
    inv_obs0 = 1.0 / obs_var0
    # Normalize weights to median=1 so ridge regularization is invariant to noise scale
    w_norm = inv_obs0 / max(float(np.median(inv_obs0)), 1e-12)
    reg_beta = np.diag([1e-5, 0.05, 0.05, 0.20, 0.20, 0.20])
    # Fit on median-centered target so intercept ridge never biases global pedestal
    med0 = float(np.median(y))
    y_shift = y - med0
    htwh = (h_obs * w_norm[:, None]).T @ h_obs + reg_beta
    beta = np.linalg.solve(htwh, (h_obs * w_norm[:, None]).T @ y_shift)
    mean_obs = med0 + h_obs @ beta
    mean_grid = med0 + h_grid @ beta

    # Residual around quadratic optical trend
    yc = y - mean_obs
    res_var_emp = float(np.var(yc))
    emp_var = max(res_var_emp, min_noise_std * min_noise_std * 2.0)

    # Epistemic variance of the quadratic trend (higher in unobserved/extrapolated corners!)
    cov_beta = max(res_var_emp, min_noise_std * min_noise_std) * np.linalg.inv(htwh)
    mean_var_grid = np.maximum(0.0, np.sum((h_grid @ cov_beta) * h_grid, axis=1))

    best_elbo = -float("inf")
    best_alpha: np.ndarray | None = None
    best_lm: np.ndarray | None = None
    best_la: np.ndarray | None = None
    best_ell = 1.1
    best_sig_f2 = emp_var

    # Tiny 3x3 Type-II ML grid allowing near-zero residual amplitude when field is purely quadratic
    for ell in (0.65, 1.05, 1.65):
        k_mm_unit = _matern32_kernel(inducing_z, inducing_z, ell, 1.0)
        k_mn_unit = _matern32_kernel(inducing_z, xy, ell, 1.0)
        try:
            lm_unit = np.linalg.cholesky(k_mm_unit + 1e-5 * eye_m)
        except np.linalg.LinAlgError:
            continue
        v_unit = np.linalg.solve(lm_unit, k_mn_unit)  # (M, N)
        q_diag_unit = np.sum(v_unit * v_unit, axis=0)
        trace_gap_unit = np.maximum(0.0, 1.0 - q_diag_unit)

        for sig_frac in (0.04, 0.35, 0.85):
            sig_f2 = max(emp_var * sig_frac, 1e-8)
            base_noise2 = max(emp_var * (1.0 - sig_frac), min_noise_std * min_noise_std)
            lam = base_noise2 + (snr_noise_scale / np.maximum(snr, 5.0)) ** 2
            inv_lam = 1.0 / lam

            sf = math.sqrt(sig_f2)
            v_mat = sf * v_unit
            # A = I_M + V * diag(1/lam) * V^T
            a_mat = eye_m + (v_mat * inv_lam[None, :]) @ v_mat.T
            try:
                la = np.linalg.cholesky(a_mat + 1e-7 * eye_m)
            except np.linalg.LinAlgError:
                continue

            v_inv_y = v_mat @ (inv_lam * yc)
            b_vec = np.linalg.solve(la, v_inv_y)

            logdet = float(np.sum(np.log(lam))) + 2.0 * float(np.sum(np.log(np.diag(la))))
            quad = float(np.sum(yc * yc * inv_lam)) - float(np.dot(b_vec, b_vec))
            tr_term = float(np.sum((sig_f2 * trace_gap_unit) * inv_lam))
            elbo = -0.5 * (logdet + quad + tr_term + n * math.log(2.0 * math.pi))

            if elbo > best_elbo:
                best_elbo = elbo
                best_ell = ell
                best_sig_f2 = sig_f2
                best_lm = sf * lm_unit
                best_la = la
                tmp = np.linalg.solve(la.T, b_vec)
                best_alpha = np.linalg.solve(best_lm.T, tmp)

    if best_alpha is None or best_lm is None or best_la is None:
        return mean_grid, np.sqrt(mean_var_grid + emp_var), 1.1

    k_gm = _matern32_kernel(grid_xy, inducing_z, best_ell, best_sig_f2)
    pred_mean = mean_grid + k_gm @ best_alpha
    w_star = np.linalg.solve(best_lm, k_gm.T)  # (M, G)
    u_star = np.linalg.solve(best_la, w_star)  # (M, G)
    gp_var = np.maximum(0.0, best_sig_f2 - np.sum(w_star * w_star, axis=0) + np.sum(u_star * u_star, axis=0))
    return pred_mean, np.sqrt(mean_var_grid + gp_var), best_ell


def _clip_ellipticity_joint(e1: np.ndarray, e2: np.ndarray, max_ell: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
    """Jointly clamp ``(e1, e2)`` so ``hypot(e1, e2) <= max_ell < 1.0`` everywhere."""
    norm = np.hypot(e1, e2)
    scale = np.where(norm > max_ell, max_ell / np.maximum(norm, 1e-12), 1.0)
    return (e1 * scale).astype(np.float32), (e2 * scale).astype(np.float32)


def estimate_psf_field_sparse_gp(
    image: np.ndarray,
    *,
    snr_threshold: float = 10.0,
    max_stars: int = 128,
    stamp_radius: int = 12,
    fwhm_norm_scale: float = 8.0,
    n_inducing_grid: int = 5,
    eval_grid_size: int = 49,
    psf_encoding: str = "physical",
    return_std: bool = True,
) -> PSFFieldEstimate:
    """Estimate a spatially varying ``(3, H, W)`` PSF prior map using morphological star filtering + tiny Sparse GP."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3:
        # Ignore completely non-finite channels so one empty/NaN plane cannot poison RGB mean
        active = [arr[c] for c in range(arr.shape[0]) if np.isfinite(arr[c]).any()]
        if not active:
            h, w = arr.shape[1], arr.shape[2]
            return PSFFieldEstimate(
                psf_map=np.zeros((3, h, w), dtype=np.float32),
                median_fwhm_px=0.0,
                median_ellipticity=0.0,
                corner_ellipticity=0.0,
                n_stars_used=0,
                method="sparse_gp_fallback_zero",
            )
        # Fill per-channel NaNs before averaging across active channels
        filled_ch = [
            np.where(np.isfinite(ch), ch, float(np.nanmedian(ch))) if not np.isfinite(ch).all() else ch
            for ch in active
        ]
        arr = filled_ch[0] if len(filled_ch) == 1 else np.mean(filled_ch, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or (C, H, W) image, got shape {arr.shape}")

    h, w = arr.shape
    zero_map = np.zeros((3, h, w), dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return PSFFieldEstimate(
            psf_map=zero_map,
            median_fwhm_px=0.0,
            median_ellipticity=0.0,
            corner_ellipticity=0.0,
            n_stars_used=0,
            method="sparse_gp_fallback_zero",
        )
    clean = np.where(finite, arr, float(np.median(arr[finite])))
    stars = extract_isolated_star_morphologies(
        clean,
        snr_threshold=snr_threshold,
        max_stars=max_stars,
        stamp_radius=stamp_radius,
        psf_encoding=psf_encoding,
    )
    if not stars:
        return PSFFieldEstimate(
            psf_map=zero_map,
            median_fwhm_px=0.0,
            median_ellipticity=0.0,
            corner_ellipticity=0.0,
            n_stars_used=0,
            method="sparse_gp_fallback_zero",
        )

    f_arr = np.array([s.fwhm_px for s in stars], dtype=np.float64)
    e1_arr = np.array([s.e1 for s in stars], dtype=np.float64)
    e2_arr = np.array([s.e2 for s in stars], dtype=np.float64)
    snr_arr = np.array([s.snr_peak for s in stars], dtype=np.float64)
    skew_arr = np.array([s.coma_skew for s in stars], dtype=np.float64)
    med_f = float(np.median(f_arr))
    med_e1 = float(np.median(e1_arr))
    med_e2 = float(np.median(e2_arr))
    med_ell = float(np.median(np.hypot(e1_arr, e2_arr)))
    med_skew = float(np.median(skew_arr))

    if len(stars) < 6:
        f_map = np.full((h, w), np.clip(med_f, 0.8, 12.0), dtype=np.float32)
        e1_c_val, e2_c_val = _clip_ellipticity_joint(
            np.array([med_e1], dtype=np.float64), np.array([med_e2], dtype=np.float64)
        )
        e1_map = np.full((h, w), float(e1_c_val[0]), dtype=np.float32)
        e2_map = np.full((h, w), float(e2_c_val[0]), dtype=np.float32)
        psf_map = np.stack([np.clip(f_map / float(fwhm_norm_scale), 0.0, 1.5), e1_map, e2_map], axis=0)
        const_corner_ell = float(math.hypot(float(e1_c_val[0]), float(e2_c_val[0])))
        return PSFFieldEstimate(
            psf_map=psf_map.astype(np.float32),
            median_fwhm_px=round(med_f, 4),
            median_ellipticity=round(med_ell, 4),
            corner_ellipticity=round(const_corner_ell, 4),
            n_stars_used=len(stars),
            method="sparse_gp_fallback_const",
            median_coma_skew=round(med_skew, 4),
        )

    xy = np.stack([[s.nx, s.ny] for s in stars], axis=0).astype(np.float64)
    g_ind = max(3, int(n_inducing_grid))
    z_1d = np.linspace(-1.0, 1.0, g_ind, dtype=np.float64)
    zy, zx = np.meshgrid(z_1d, z_1d, indexing="ij")
    inducing_z = np.stack([zx.ravel(), zy.ravel()], axis=1)

    gs = max(17, min(int(eval_grid_size), min(h, w)))
    g_1d = np.linspace(-1.0, 1.0, gs, dtype=np.float64)
    gy, gx = np.meshgrid(g_1d, g_1d, indexing="ij")
    grid_xy = np.stack([gx.ravel(), gy.ravel()], axis=1)

    f_mean_g, f_std_g, ell_f = _fit_vfe_sparse_gp_1d(
        xy, f_arr, snr_arr, inducing_z, grid_xy, snr_noise_scale=2.0, min_noise_std=0.12
    )
    e1_mean_g, e1_std_g, ell_e1 = _fit_vfe_sparse_gp_1d(
        xy, e1_arr, snr_arr, inducing_z, grid_xy, snr_noise_scale=0.6, min_noise_std=0.025
    )
    e2_mean_g, e2_std_g, ell_e2 = _fit_vfe_sparse_gp_1d(
        xy, e2_arr, snr_arr, inducing_z, grid_xy, snr_noise_scale=0.6, min_noise_std=0.025
    )

    def _upsample(vec: np.ndarray, lo: float, hi: float) -> np.ndarray:
        coarse = vec.reshape(gs, gs)
        if (gs, gs) == (h, w):
            up = coarse
        else:
            up = zoom(coarse, (h / float(gs), w / float(gs)), order=1)
        return np.clip(up, lo, hi).astype(np.float32)

    f_map = _upsample(f_mean_g, 0.8, 12.0)
    e1_raw_map = _upsample(e1_mean_g, -1.0, 1.0)
    e2_raw_map = _upsample(e2_mean_g, -1.0, 1.0)
    e1_map, e2_map = _clip_ellipticity_joint(e1_raw_map, e2_raw_map, max_ell=0.85)
    psf_map = np.stack(
        [np.clip(f_map / float(fwhm_norm_scale), 0.0, 1.5).astype(np.float32), e1_map, e2_map],
        axis=0,
    )
    std_map: np.ndarray | None = None
    if return_std:
        std_map = np.stack(
            [
                _upsample(f_std_g / float(fwhm_norm_scale), 0.0, 1.5),
                _upsample(e1_std_g, 0.0, 1.0),
                _upsample(e2_std_g, 0.0, 1.0),
            ],
            axis=0,
        )
    corners_e = [
        float(np.hypot(e1_map[0, 0], e2_map[0, 0])),
        float(np.hypot(e1_map[0, -1], e2_map[0, -1])),
        float(np.hypot(e1_map[-1, 0], e2_map[-1, 0])),
        float(np.hypot(e1_map[-1, -1], e2_map[-1, -1])),
    ]
    return PSFFieldEstimate(
        psf_map=psf_map,
        median_fwhm_px=round(med_f, 4),
        median_ellipticity=round(med_ell, 4),
        corner_ellipticity=round(float(np.median(corners_e)), 4),
        n_stars_used=len(stars),
        method="sparse_gp",
        psf_std_map=std_map,
        median_coma_skew=round(med_skew, 4),
        gp_lengthscale=round(float(np.median([ell_f, ell_e1, ell_e2])), 3),
    )
