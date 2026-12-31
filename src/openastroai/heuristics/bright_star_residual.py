"""Pure NumPy/SciPy polar radial profile + 180-deg symmetric residual subtraction for bright-star StarSep."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter, median_filter

from openastroai.io.normalize import estimate_sky_stats


@dataclass(frozen=True)
class BrightStarResidualConfig:
    """Configuration for experimental zero-NN bright-star halo/ring and long diffraction-spike cleanup.

    Note:
        Concentric optical filter reflection rings and circularly symmetric astrophysical shells
        (e.g., planetary nebulae or circumstellar rings centered on a bright central star) are
        geometrically indistinguishable in single-frame morphology. Keep this module opt-in and
        inspect ``BrightStarResidualResult.subtraction_mask`` on nebulous fields.
    """

    enabled: bool = False
    bright_peak_thresh: float = 2.0
    min_peak_snr: float = 40.0
    max_bright_stars: int = 32
    min_anchor_separation_px: int = 16
    max_core_starless_bump_ratio: float = 0.165
    halo_r_min: int = 8
    halo_r_max: int = 76
    outer_bg_width_px: int = 12
    eccentric_search_px: int = 6
    min_sector_agreement: int = 6
    max_octant_iqr_ratio: float = 1.35
    ring_snr_thresh: float = 1.5
    halo_quantile_pct: float = 35.0
    spike_r_min: int = 10
    spike_r_max: int = 92
    spike_half_width_px: int = 3
    spike_snr_thresh: float = 3.2
    max_spike_rays: int = 6
    n_theta: int = 360


@dataclass(frozen=True)
class BrightStarResidualResult:
    """Output and diagnostics from :func:`subtract_bright_star_residuals`."""

    starless: np.ndarray
    residual_removed: np.ndarray
    subtraction_mask: np.ndarray
    n_bright_anchors: int
    n_halos_subtracted: int
    n_spikes_subtracted: int
    anchor_centers_yx: tuple[tuple[float, float], ...]
    elapsed_ms: float


def _fit_robust_plane(patch: np.ndarray, ann_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a trimmed linear background plane on outer annulus pixels and return ``(plane, local_sigma)``."""
    h, w = patch.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    vals = patch[ann_mask]
    if vals.size < 12:
        med = float(np.median(patch))
        sig = max(1.4826 * float(np.median(np.abs(patch - med))), 1e-7)
        return np.full((h, w), med, dtype=np.float64), sig

    lo, hi = np.percentile(vals, [10.0, 75.0])
    keep = ann_mask & (patch >= lo) & (patch <= hi)
    if int(np.sum(keep)) < 12:
        keep = ann_mask

    y_k = yy[keep] - 0.5 * (h - 1)
    x_k = xx[keep] - 0.5 * (w - 1)
    v_k = patch[keep].astype(np.float64)
    design = np.stack([np.ones_like(x_k), x_k, y_k], axis=1)
    reg = np.diag([0.0, 1e-3, 1e-3])
    coef = np.linalg.solve(design.T @ design + reg, design.T @ v_k)

    yc = yy - 0.5 * (h - 1)
    xc = xx - 0.5 * (w - 1)
    plane = coef[0] + coef[1] * xc + coef[2] * yc
    resid = patch[keep] - plane[keep]
    sig = max(1.4826 * float(np.median(np.abs(resid - float(np.median(resid))))), 1e-7)
    return plane, sig


def _detect_bright_anchors(
    stars_2d: np.ndarray,
    image_2d: np.ndarray,
    starless_2d: np.ndarray,
    sky_sig: float,
    cfg: BrightStarResidualConfig,
) -> list[tuple[float, float]]:
    """Detect isolated bright/saturated star cores from ``stars_nn = image - starless_nn``."""
    if int(cfg.max_bright_stars) <= 0:
        return []
    h, w = stars_2d.shape
    sky_bg, _ = estimate_sky_stats(starless_2d)
    p995 = float(np.percentile(image_2d - sky_bg, 99.5))
    # Combine relative dynamic-range floor with explicit SNR floor so min_peak_snr remains active on low-contrast skies
    peak_floor = max(float(cfg.bright_peak_thresh) * max(p995, 1e-6), float(cfg.min_peak_snr) * sky_sig)

    sep = max(9, int(cfg.min_anchor_separation_px))
    win = sep if (sep % 2 == 1) else (sep + 1)
    local_max = maximum_filter(stars_2d, size=win, mode="nearest")
    cand = (stars_2d == local_max) & (stars_2d >= peak_floor)
    margin = 6
    if h <= 2 * margin or w <= 2 * margin:
        return []
    cand[:margin, :] = False
    cand[-margin:, :] = False
    cand[:, :margin] = False
    cand[:, -margin:] = False

    ys, xs = np.nonzero(cand)
    if ys.size == 0:
        return []

    order = np.argsort(stars_2d[ys, xs])[::-1]
    anchors: list[tuple[float, float]] = []
    min_sep2 = float(sep * sep)
    r_c = 6
    yy_c, xx_c = np.mgrid[-r_c : r_c + 1, -r_c : r_c + 1].astype(np.float64)
    rr_c = np.sqrt(xx_c * xx_c + yy_c * yy_c)
    ann_c = (rr_c >= 4.5) & (rr_c <= 6.2)

    for idx in order:
        iy, ix = int(ys[idx]), int(xs[idx])
        if any((iy - ay) ** 2 + (ix - ax) ** 2 < min_sep2 for ay, ax in anchors):
            continue
        if iy < r_c or iy >= h - r_c or ix < r_c or ix >= w - r_c:
            continue
        # Step 1: Recenter flat-top saturated cores onto the plateau centroid before core checks
        sub0 = stars_2d[iy - r_c : iy + r_c + 1, ix - r_c : ix + r_c + 1].astype(np.float64)
        peak_val = float(sub0[r_c, r_c])
        plateau = sub0 >= (0.85 * peak_val)
        if int(np.sum(plateau)) >= 2:
            cy_init = float(iy) + float(np.mean(yy_c[plateau]))
            cx_init = float(ix) + float(np.mean(xx_c[plateau]))
            iy, ix = int(round(cy_init)), int(round(cx_init))
            if iy < r_c or iy >= h - r_c or ix < r_c or ix >= w - r_c:
                continue
            if any((iy - ay) ** 2 + (ix - ax) ** 2 < min_sep2 for ay, ax in anchors):
                continue

        # Step 2: Iterative flux-weighted centroiding (3 passes) for sub-0.05 px anchor precision
        cy, cx = float(iy), float(ix)
        sub = stars_2d[iy - r_c : iy + r_c + 1, ix - r_c : ix + r_c + 1].astype(np.float64)
        # Compact core verification: bright star core rises sharply above outer annulus in stars_nn
        stars_peak = float(np.max(sub[rr_c <= 2.5]))
        if stars_peak <= 1.2 * float(np.median(sub[ann_c])) + 5.0 * sky_sig:
            continue
        # Reject compact galaxy nuclei / HII knots that StarSep intentionally kept in starless_nn
        sl_sub = starless_2d[iy - r_c : iy + r_c + 1, ix - r_c : ix + r_c + 1].astype(np.float64)
        sl_core_peak = float(np.max(sl_sub[rr_c <= 2.5]))
        sl_center_bump = sl_core_peak - float(np.median(sl_sub[ann_c]))
        if sl_center_bump > float(cfg.max_core_starless_bump_ratio) * max(stars_peak, 1e-6):
            continue
        if (sl_core_peak - sky_bg) > 0.35 * max(stars_peak, 1e-6):
            continue
        for _ in range(3):
            cy_i, cx_i = int(round(cy)), int(round(cx))
            if cy_i < r_c or cy_i >= h - r_c or cx_i < r_c or cx_i >= w - r_c:
                break
            win_sub = stars_2d[cy_i - r_c : cy_i + r_c + 1, cx_i - r_c : cx_i + r_c + 1].astype(np.float64)
            floor_v = float(np.percentile(win_sub[ann_c], 50.0))
            weights = np.maximum(win_sub - floor_v, 0.0) * (rr_c <= 4.5)
            wsum = float(np.sum(weights))
            if wsum <= 1e-12:
                break
            cy = float(cy_i) + float(np.sum(weights * yy_c) / wsum)
            cx = float(cx_i) + float(np.sum(weights * xx_c) / wsum)
        anchors.append((cy, cx))
        if len(anchors) >= int(cfg.max_bright_stars):
            break
    return anchors


def _sample_polar(
    patch: np.ndarray,
    cy: float,
    cx: float,
    r_vals: np.ndarray,
    thetas: np.ndarray,
) -> np.ndarray:
    """Sample ``patch`` in polar coordinates ``(len(r_vals), len(thetas))`` via bilinear interpolation."""
    py = cy + r_vals[:, None] * np.sin(thetas)[None, :]
    px = cx + r_vals[:, None] * np.cos(thetas)[None, :]
    return map_coordinates(patch, [py, px], order=1, mode="nearest").astype(np.float64, copy=False)


def _isotonic_nonincreasing(y: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators (PAVA) L2-optimal non-increasing regression in O(N)."""
    n = y.size
    if n <= 1:
        return y.copy()
    # Store blocks as [sum_val, count]
    blocks: list[list[float]] = []
    for val in y:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) < (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s_val, cnt in blocks:
        c_int = int(cnt)
        out[pos : pos + c_int] = s_val / cnt
        pos += c_int
    return out


def _extract_symmetric_spikes(
    diff_patch: np.ndarray,
    cy: float,
    cx: float,
    loc_sig: float,
    cfg: BrightStarResidualConfig,
) -> tuple[np.ndarray, int]:
    """Detect and reconstruct 180-deg point-symmetric long diffraction spikes directly in rotated ray coords."""
    if int(cfg.max_spike_rays) <= 0:
        return np.zeros_like(diff_patch, dtype=np.float64), 0
    h, w = diff_patch.shape
    r_min = max(5, int(cfg.spike_r_min))
    r_max = min(int(cfg.spike_r_max), int(min(cy, h - 1 - cy, cx, w - 1 - cx)) - 2)
    if r_max <= r_min + 6:
        return np.zeros_like(diff_patch, dtype=np.float64), 0

    n_th = max(360, int(cfg.n_theta))
    if n_th % 2 == 1:
        n_th += 1
    half_th = n_th // 2
    thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False, dtype=np.float64)
    r_vals = np.arange(r_min, r_max + 1, 1.0, dtype=np.float64)

    polar = _sample_polar(diff_patch, cy, cx, r_vals, thetas)
    az_win = max(11, int(round(n_th * 18.0 / 360.0)) | 1)
    polar_hp = polar - median_filter(polar, size=(1, az_win), mode="wrap")
    sym = np.maximum(0.0, np.minimum(polar_hp[:, :half_th], polar_hp[:, half_th:]))

    # Integrate symmetric signal across radius to obtain 1D angular spike spectrum E(theta) in [0, pi)
    ang_spec = np.mean(sym, axis=0)
    med_e = float(np.median(ang_spec))
    mad_e = 1.4826 * float(np.median(np.abs(ang_spec - med_e)))
    noise_floor = max(mad_e, 0.15 * loc_sig / math.sqrt(max(float(r_vals.size), 1.0)))
    thresh_e = med_e + float(cfg.spike_snr_thresh) * noise_floor
    min_abs_e = 0.25 * loc_sig

    # Find sharp local angular peaks separated by at least 12 degrees
    sep_bins = max(3, int(round(half_th * 12.0 / 180.0)))
    peak_bins: list[tuple[float, int]] = []
    for k in range(half_th):
        v = float(ang_spec[k])
        if v <= max(thresh_e, min_abs_e):
            continue
        prev_v = float(ang_spec[(k - 1) % half_th])
        next_v = float(ang_spec[(k + 1) % half_th])
        if v >= prev_v and v >= next_v:
            peak_bins.append((v, k))

    if not peak_bins:
        return np.zeros_like(diff_patch, dtype=np.float64), 0

    peak_bins.sort(reverse=True)
    chosen_angles: list[float] = []
    chosen_bins: list[int] = []
    for _, k in peak_bins:
        if any(min((k - c) % half_th, (c - k) % half_th) < sep_bins for c in chosen_bins):
            continue
        y_m = float(ang_spec[(k - 1) % half_th])
        y_0 = float(ang_spec[k])
        y_p = float(ang_spec[(k + 1) % half_th])
        denom = y_m - 2.0 * y_0 + y_p
        delta = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
        theta_ref = ((float(k) + delta) % float(half_th)) * (math.pi / float(half_th))
        chosen_bins.append(k)
        chosen_angles.append(theta_ref)
        if len(chosen_angles) >= int(cfg.max_spike_rays):
            break

    if not chosen_angles:
        return np.zeros_like(diff_patch, dtype=np.float64), 0

    v_hw = max(2, int(cfg.spike_half_width_px))
    v_grid = np.arange(-float(v_hw), float(v_hw) + 0.01, 0.5, dtype=np.float64)
    v_bg_offsets = np.array([-float(v_hw + 3), -float(v_hw + 2), float(v_hw + 2), float(v_hw + 3)], dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy = yy - cy
    dx = xx - cx

    def _sample_pair(theta_rad: float, v_off: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        ct, st = math.cos(theta_rad), math.sin(theta_rad)
        v_s = v_grid + v_off
        v_bg = v_bg_offsets + v_off

        def _side(sign: float) -> np.ndarray:
            u_s = sign * r_vals[:, None]
            py = cy + u_s * st + v_s[None, :] * ct
            px = cx + u_s * ct - v_s[None, :] * st
            strip = map_coordinates(diff_patch, [py, px], order=3, mode="nearest")
            bg_py = cy + u_s * st + v_bg[None, :] * ct
            bg_px = cx + u_s * ct - v_bg[None, :] * st
            bg_vals = map_coordinates(diff_patch, [bg_py, bg_px], order=1, mode="nearest")
            return strip - np.median(bg_vals, axis=1, keepdims=True)

        return _side(+1.0), _side(-1.0)

    spike_model = np.zeros((h, w), dtype=np.float64)
    n_rays_used = 0
    for theta0 in chosen_angles:
        # Joint sub-0.1 deg angle & sub-pixel perpendicular offset (v0) refinement from +u and -u rays
        s_pos0, s_neg0 = _sample_pair(theta0, 0.0)
        p_pos = np.maximum(0.0, s_pos0)
        p_neg = np.maximum(0.0, s_neg0)
        e_pos = np.sum(p_pos, axis=1)
        e_neg = np.sum(p_neg, axis=1)
        valid_r = (e_pos > (2.5 * loc_sig)) & (e_neg > (2.5 * loc_sig))
        theta = theta0
        v0 = 0.0
        if int(np.sum(valid_r)) >= 6:
            vp = np.sum(p_pos[valid_r] * v_grid[None, :], axis=1) / np.maximum(e_pos[valid_r], 1e-12)
            vn = np.sum(p_neg[valid_r] * v_grid[None, :], axis=1) / np.maximum(e_neg[valid_r], 1e-12)
            r_v = r_vals[valid_r]
            w_v = np.minimum(e_pos[valid_r], e_neg[valid_r])
            v0_est = float(np.sum(w_v * 0.5 * (vp + vn)) / max(float(np.sum(w_v)), 1e-12))
            dth_est = float(np.sum(w_v * r_v * 0.5 * (vp - vn) / np.maximum(r_v, 1.0)) / max(float(np.sum(w_v * r_v)), 1e-12))
            if abs(v0_est) <= 1.5:
                v0 = v0_est
            if abs(dth_est) < math.radians(2.5):
                theta = (theta0 + dth_est) % math.pi

        s_pos, s_neg = _sample_pair(theta, v0)
        # Strict 180-deg point-symmetric pairing around the refined spike axis (v - v0 = 0):
        # (u, v') pairs with (-u, -v'), preserving asymmetric vane cross-sections while rejecting 1-sided nebulae.
        pair_sym = np.maximum(0.0, np.minimum(s_pos, s_neg[:, ::-1]))
        if float(np.max(pair_sym)) < 1.2 * loc_sig:
            continue

        # Separable diffraction spike fit: cross-section profile g(v) x PAVA non-increasing radial envelope A(r)
        prof_v = np.maximum(0.0, np.sum(pair_sym, axis=0))
        pv_max = float(np.max(prof_v))
        if pv_max <= 1e-12:
            continue
        g_v = prof_v / pv_max
        g_norm2 = max(float(np.sum(g_v * g_v)), 1e-12)
        amp_raw = np.sum(pair_sym * g_v[None, :], axis=1) / g_norm2
        # Smooth out 1-px noise dips before monotonic non-increasing PAVA regression
        if amp_raw.size >= 5:
            amp_med = median_filter(amp_raw, size=5, mode="nearest")
            amp_iso = _isotonic_nonincreasing(amp_med)
        else:
            amp_iso = _isotonic_nonincreasing(amp_raw)
        amp_iso = np.maximum(0.0, amp_iso)
        if float(np.max(amp_iso)) < 1.2 * loc_sig:
            continue

        pair_smooth = amp_iso[:, None] * g_v[None, :]
        # Soft outer taper (3 px) so spike tip blends smoothly into sky
        t_len = min(4, r_vals.size // 4)
        if t_len > 0:
            ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(1, t_len + 1) / (t_len + 1)))
            pair_smooth[-t_len:, :] *= ramp[::-1, None]

        ct, st = math.cos(theta), math.sin(theta)
        u_map = dx * ct + dy * st
        v_map = (-dx * st + dy * ct) - v0
        abs_u = np.abs(u_map)
        # Re-apply exact 180-deg point inversion: (-u, -v') uses the same profile coordinate as (+u, +v')
        v_eff = np.where(u_map >= 0.0, v_map, -v_map)
        in_ray = (abs_u >= float(r_min)) & (abs_u <= float(r_max)) & (np.abs(v_eff) <= float(v_hw))
        if not np.any(in_ray):
            continue
        r_idx = abs_u[in_ray] - float(r_min)
        v_idx = (v_eff[in_ray] + float(v_hw)) * 2.0
        ray_vals = map_coordinates(pair_smooth, [r_idx, v_idx], order=3, mode="constant", cval=0.0)
        ray_canvas = np.zeros((h, w), dtype=np.float64)
        ray_canvas[in_ray] = np.maximum(0.0, ray_vals)
        spike_model = np.maximum(spike_model, ray_canvas)
        n_rays_used += 1

    return spike_model, n_rays_used


def _refine_eccentric_ring_center(
    diff_patch: np.ndarray,
    cy: float,
    cx: float,
    r_min: int,
    r_max: int,
    ecc_max: int,
) -> tuple[float, float]:
    """Coarse-to-fine search maximizing azimuthally-coherent ring radial energy for eccentric filter rings."""
    if ecc_max <= 0:
        return cy, cx
    h, w = diff_patch.shape
    thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False, dtype=np.float64)
    r_vals = np.arange(float(r_min), float(r_max + 9), 1.0, dtype=np.float64)
    n_inner = r_max - r_min + 1

    def _score(yc: float, xc: float) -> float:
        if yc < r_max + 2 or yc > h - 3 - r_max or xc < r_max + 2 or xc > w - 3 - r_max:
            return -1.0
        pol = _sample_polar(diff_patch, yc, xc, r_vals, thetas)
        q25 = np.percentile(pol, 25.0, axis=1)
        base = float(np.median(q25[n_inner:]))
        excess = np.maximum(0.0, q25[:n_inner] - base)
        return float(np.sum(excess * excess))

    zero_score = _score(cy, cx)
    if zero_score <= 0.0:
        return cy, cx

    best_score = zero_score
    best_y, best_x = cy, cx
    step = max(2, ecc_max // 2)
    coarse_offs = list(range(-ecc_max, ecc_max + 1, step))
    if 0 not in coarse_offs:
        coarse_offs.append(0)
    for dy_o in coarse_offs:
        for dx_o in coarse_offs:
            sc = _score(cy + dy_o, cx + dx_o)
            if sc > best_score:
                best_score = sc
                best_y, best_x = cy + dy_o, cx + dx_o

    # 1-px local refinement around coarse winner
    c_y, c_x = best_y, best_x
    for dy_o in (-2, -1, 0, 1, 2):
        for dx_o in (-2, -1, 0, 1, 2):
            ty, tx = c_y + dy_o, c_x + dx_o
            if abs(ty - cy) > ecc_max or abs(tx - cx) > ecc_max:
                continue
            sc = _score(ty, tx)
            if sc > best_score:
                best_score = sc
                best_y, best_x = ty, tx

    # Only adopt eccentric shift if radial coherence meaningfully improves over star center
    if best_score < 1.05 * zero_score:
        return cy, cx
    return best_y, best_x


def _extract_polar_halo_ring(
    diff_patch: np.ndarray,
    cy: float,
    cx: float,
    loc_sig: float,
    cfg: BrightStarResidualConfig,
) -> tuple[np.ndarray, bool]:
    """Extract azimuthally-complete radial halo / eccentric reflection ring profile."""
    h, w = diff_patch.shape
    outer_w = max(8, int(cfg.outer_bg_width_px))
    max_r_allowed = int(min(cy, h - 1 - cy, cx, w - 1 - cx)) - outer_w - 2
    r_min = max(4, int(cfg.halo_r_min))
    r_max = min(int(cfg.halo_r_max), max_r_allowed)
    if r_max <= r_min + 6:
        return np.zeros_like(diff_patch, dtype=np.float64), False

    ecc_lim = min(int(cfg.eccentric_search_px), max(0, max_r_allowed - r_max + outer_w // 2))
    cy_r, cx_r = _refine_eccentric_ring_center(diff_patch, cy, cx, r_min, r_max, ecc_lim)

    n_theta = 184  # 8 octants x 23 samples each
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    r_vals = np.arange(float(r_min), float(r_max + outer_w + 1), 1.0, dtype=np.float64)
    n_inner = r_max - r_min + 1

    polar = _sample_polar(diff_patch, cy_r, cx_r, r_vals, thetas)
    # Reshape into 8 equal angular octants -> (n_r, 8, 23)
    octants = polar.reshape(r_vals.size, 8, n_theta // 8)
    oct_med = np.median(octants, axis=2)  # (n_r, 8)

    # Per-octant outer baseline subtraction removes directional nebula wedges cleanly
    outer_slice = oct_med[n_inner:, :]
    oct_base = np.median(outer_slice, axis=0, keepdims=True)
    oct_corr = oct_med[:n_inner, :] - oct_base

    # Empirical octant radial noise (guards against correlated real-nebula fluctuations)
    outer_resid = outer_slice - oct_base
    emp_oct_sig = 1.4826 * float(np.median(np.abs(outer_resid)))
    r_inner = r_vals[:n_inner]
    theo_oct_sig = loc_sig * 1.25 / np.sqrt(np.maximum(1.0, 0.785 * r_inner))
    eff_sig = np.maximum(theo_oct_sig, 0.85 * emp_oct_sig)

    # Smooth galaxy-disk / globular-cluster dome baseline anchored at starless core r in [3, 7.5]
    # Because StarSep already removed the star core, elevated flux at r in [3, 7.5] directly
    # measures the underlying galaxy/cluster/nebula dome. Asymmetric lower-envelope quadratic fit
    # removes smooth domes (M74, NGC4565, M13) while leaving localized reflection rings (r=16, 56) intact!
    yy_p, xx_p = np.mgrid[0:h, 0:w].astype(np.float64)
    rr_p = np.sqrt((yy_p - cy_r) ** 2 + (xx_p - cx_r) ** 2)
    inner_core_mask = (rr_p >= 3.0) & (rr_p <= 7.5)
    base_in = float(np.median(diff_patch[inner_core_mask])) if np.any(inner_core_mask) else 0.0
    dome_amp = base_in - float(np.median(oct_base))
    if dome_amp > 1.5 * loc_sig:
        q_med_r = np.median(oct_corr, axis=1)
        r_span = max(float(r_max) - 5.0, 1.0)
        u_in = (r_inner - 5.0) / r_span
        # Anchor endpoints strongly at r=5 (dome_amp) and outer annulus (0.0)
        u_fit = np.concatenate([[0.0], u_in, [1.0, 1.05]])
        y_fit = np.concatenate([[dome_amp], q_med_r, [0.0, 0.0]])
        w_fit = np.ones_like(u_fit)
        w_fit[0] = 6.0
        w_fit[-2:] = 4.0
        design_all = np.stack([np.ones_like(u_fit), u_fit, u_fit * u_fit], axis=1)
        coef_d = np.array([dome_amp, -dome_amp, 0.0], dtype=np.float64)
        for _ in range(4):
            wd = design_all * w_fit[:, None]
            coef_d = np.linalg.solve(wd.T @ design_all + np.diag([1e-4, 1e-3, 1e-2]), wd.T @ y_fit)
            pred = design_all @ coef_d
            res_d = y_fit - pred
            # Clip positive bumps (reflection rings!) so continuum snaps to true galaxy/cluster troughs
            keep_d = res_d <= (1.2 * np.concatenate([[loc_sig], eff_sig, [loc_sig, loc_sig]]))
            w_fit = np.where(keep_d, 1.0, 0.05)
            w_fit[0] = 6.0
            w_fit[-2:] = 4.0
        dome_curve = coef_d[0] + coef_d[1] * u_in + coef_d[2] * (u_in * u_in)
        dome_curve = np.clip(_isotonic_nonincreasing(dome_curve), 0.0, max(dome_amp * 1.15, 0.0))
        oct_corr = oct_corr - dome_curve[:, None]

    # Azimuthal completeness + octant uniformity gate (rejects asymmetric spiral arms & dust lanes)
    q25_oct, q50_oct, q75_oct = np.percentile(oct_corr, [25.0, 50.0, 75.0], axis=1)
    iqr_uniform = (q75_oct - q25_oct) <= (float(cfg.max_octant_iqr_ratio) * np.maximum(q50_oct, 2.0 * eff_sig))
    agree = np.sum(oct_corr > (float(cfg.ring_snr_thresh) * eff_sig[:, None]), axis=1)
    # Require >= 2 contiguous radial bins passing to reject single-pixel noise coincidences
    raw_pass = (agree >= int(cfg.min_sector_agreement)) & iqr_uniform
    if not np.any(raw_pass):
        return np.zeros_like(diff_patch, dtype=np.float64), False

    # Dilate passing ring zones slightly (2 px) so smooth Gaussian ring wings are cleanly included
    gate = raw_pass.copy()
    if gate.size >= 3:
        # Remove isolated 1-px blips
        isolated = gate & ~np.roll(gate, 1) & ~np.roll(gate, -1)
        isolated[0] = gate[0] and not gate[1]
        isolated[-1] = gate[-1] and not gate[-2]
        gate[isolated] = False
    if not np.any(gate):
        return np.zeros_like(diff_patch, dtype=np.float64), False

    # Softly expand gate wings by 4 px so smooth ring skirts taper naturally to zero
    gate_f = gaussian_filter1d(gate.astype(np.float64), sigma=2.0, mode="constant")
    wing_weight = np.clip(gate_f / 0.25, 0.0, 1.0)

    # Conservative lower-quantile across octants (immune to 2-3 nebula-contaminated octants)
    prof_raw = np.maximum(0.0, np.percentile(oct_corr, float(cfg.halo_quantile_pct), axis=1))
    prof = gaussian_filter1d(prof_raw * wing_weight, sigma=1.0, mode="nearest")
    prof = np.maximum(0.0, prof)

    # Smooth boundary tapers at r_min and r_max
    t_len = min(4, n_inner // 4)
    if t_len > 0:
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(1, t_len + 1) / (t_len + 1)))
        prof[:t_len] *= ramp
        prof[-t_len:] *= ramp[::-1]

    if float(np.max(prof)) < 0.3 * loc_sig:
        return np.zeros_like(diff_patch, dtype=np.float64), False

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    rr = np.sqrt((yy - cy_r) ** 2 + (xx - cx_r) ** 2)
    halo_map = np.interp(rr.ravel(), r_inner, prof, left=0.0, right=0.0).reshape(h, w)
    return halo_map, True


def _process_single_channel(
    image_2d: np.ndarray,
    starless_2d: np.ndarray,
    anchors: list[tuple[float, float]],
    sky_sig: float,
    cfg: BrightStarResidualConfig,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    h, w = starless_2d.shape
    sl_f64 = starless_2d.astype(np.float64, copy=False)
    is_nonneg_frame = float(np.percentile(image_2d, 0.1)) >= 0.0
    total_removed = np.zeros((h, w), dtype=np.float64)

    r_patch = max(
        int(cfg.halo_r_max) + int(cfg.eccentric_search_px) + int(cfg.outer_bg_width_px) + 4,
        int(cfg.spike_r_max) + 6,
    )
    n_halos = 0
    n_spikes = 0

    for cy, cx in anchors:
        iy, ix = int(round(cy)), int(round(cx))
        y0, y1 = max(0, iy - r_patch), min(h, iy + r_patch + 1)
        x0, x1 = max(0, ix - r_patch), min(w, ix + r_patch + 1)
        if (y1 - y0) < 32 or (x1 - x0) < 32:
            continue

        patch = sl_f64[y0:y1, x0:x1]
        lcy, lcx = cy - float(y0), cx - float(x0)
        py_g, px_g = np.mgrid[0 : (y1 - y0), 0 : (x1 - x0)].astype(np.float64)
        rr_p = np.sqrt((py_g - lcy) ** 2 + (px_g - lcx) ** 2)
        ann_in = float(min(cfg.halo_r_max + 2, max(16, min(y1 - y0, x1 - x0) // 2 - 10)))
        ann_out = float(min(ann_in + cfg.outer_bg_width_px, max(ann_in + 4.0, min(y1 - y0, x1 - x0) // 2 - 1)))
        ann_mask = (rr_p >= ann_in) & (rr_p <= ann_out)

        plane, loc_sig = _fit_robust_plane(patch, ann_mask)
        loc_sig = max(loc_sig, 0.5 * sky_sig)
        diff = patch - plane

        # 1) 180-deg point-symmetric long diffraction spikes (centered on star core)
        spike_map, n_rays = _extract_symmetric_spikes(diff, lcy, lcx, loc_sig, cfg)
        if n_rays > 0:
            n_spikes += 1

        # 2) Azimuthally-complete eccentric polar radial halo / reflection ring
        halo_map, halo_hit = _extract_polar_halo_ring(diff - spike_map, lcy, lcx, loc_sig, cfg)
        if halo_hit:
            n_halos += 1

        if n_rays == 0 and not halo_hit:
            continue

        delta_raw = spike_map + halo_map
        # Anti-crater floor clamp: never subtract below local continuum/sky plane
        local_floor = plane - 0.5 * loc_sig
        if is_nonneg_frame:
            local_floor = np.maximum(local_floor, 0.0)
        max_allow = np.maximum(0.0, patch - local_floor)
        delta_safe = np.minimum(delta_raw, max_allow)
        total_removed[y0:y1, x0:x1] = np.maximum(total_removed[y0:y1, x0:x1], delta_safe)

    cleaned = (sl_f64 - total_removed).astype(np.float32)
    return cleaned, total_removed.astype(np.float32), n_halos, n_spikes


def subtract_bright_star_residuals(
    image: np.ndarray,
    starless_nn: np.ndarray,
    *,
    sky_sigma: float | np.ndarray | None = None,
    config: BrightStarResidualConfig | None = None,
) -> BrightStarResidualResult:
    """Subtract bright-star eccentric wide halos and 180-deg symmetric spikes from StarSep output.

    Pure NumPy/SciPy (zero PyTorch / zero CoreML latency). Callers should compute
    ``stars = _star_residual(image, result.starless)`` afterwards to maintain exact
    float32 photometric reversibility ``starless + stars == image``.

    Warning:
        Circularly symmetric astrophysical shells (e.g., planetary nebulae) centered on a bright
        star can be indistinguishable from optical reflection rings. Keep this opt-in and review
        ``result.subtraction_mask`` on nebulous targets.
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else BrightStarResidualConfig(enabled=True)
    img_arr = np.asarray(image, dtype=np.float32)
    sl_arr = np.asarray(starless_nn, dtype=np.float32)
    if img_arr.shape != sl_arr.shape:
        raise ValueError(f"Shape mismatch: image {img_arr.shape} vs starless_nn {sl_arr.shape}")

    if not cfg.enabled:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return BrightStarResidualResult(
            starless=sl_arr.copy(),
            residual_removed=np.zeros_like(sl_arr, dtype=np.float32),
            subtraction_mask=np.zeros(sl_arr.shape, dtype=bool),
            n_bright_anchors=0,
            n_halos_subtracted=0,
            n_spikes_subtracted=0,
            anchor_centers_yx=(),
            elapsed_ms=elapsed_ms,
        )

    was_2d = img_arr.ndim == 2
    img_chw = img_arr[None, ...] if was_2d else img_arr
    sl_chw = sl_arr[None, ...] if was_2d else sl_arr
    if img_chw.ndim != 3:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) array, got {img_arr.shape}")

    # Sanitize non-finite pixels so direct calls with NaN/Inf never poison percentiles or planes
    finite_both = np.isfinite(img_chw) & np.isfinite(sl_chw)
    if not finite_both.all():
        img_work = img_chw.copy()
        sl_work = sl_chw.copy()
        for ch in range(img_chw.shape[0]):
            valid = finite_both[ch]
            if valid.any():
                med_i = float(np.median(img_chw[ch][valid]))
                med_s = float(np.median(sl_chw[ch][valid]))
                img_work[ch][~valid] = med_i
                sl_work[ch][~valid] = med_s
            else:
                img_work[ch][:] = 0.0
                sl_work[ch][:] = 0.0
    else:
        img_work = img_chw
        sl_work = sl_chw

    c = img_work.shape[0]
    if sky_sigma is None:
        sigmas = np.array([max(estimate_sky_stats(sl_work[i])[1], 1e-7) for i in range(c)], dtype=np.float64)
    elif np.ndim(sky_sigma) == 0:
        sigmas = np.full((c,), max(float(sky_sigma), 1e-7), dtype=np.float64)
    else:
        sigmas = np.maximum(np.asarray(sky_sigma, dtype=np.float64).reshape(c), 1e-7)

    # Detect shared bright-star anchors on active channels only
    active_chs = [i for i in range(c) if finite_both[i].any()]
    if not active_chs:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return BrightStarResidualResult(
            starless=sl_arr.copy(),
            residual_removed=np.zeros_like(sl_arr, dtype=np.float32),
            subtraction_mask=np.zeros(sl_arr.shape, dtype=bool),
            n_bright_anchors=0,
            n_halos_subtracted=0,
            n_spikes_subtracted=0,
            anchor_centers_yx=(),
            elapsed_ms=elapsed_ms,
        )

    img_lum = img_work[active_chs[0]] if len(active_chs) == 1 else np.mean(img_work[active_chs], axis=0)
    sl_lum = sl_work[active_chs[0]] if len(active_chs) == 1 else np.mean(sl_work[active_chs], axis=0)
    stars_lum = img_lum - sl_lum
    anchors = _detect_bright_anchors(stars_lum, img_lum, sl_lum, float(np.median(sigmas[active_chs])), cfg)

    if not anchors:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        zeros = np.zeros_like(sl_arr, dtype=np.float32)
        return BrightStarResidualResult(
            starless=sl_arr.copy(),
            residual_removed=zeros,
            subtraction_mask=np.zeros(sl_arr.shape, dtype=bool),
            n_bright_anchors=0,
            n_halos_subtracted=0,
            n_spikes_subtracted=0,
            anchor_centers_yx=(),
            elapsed_ms=elapsed_ms,
        )

    out_chw = sl_chw.copy()
    rem_chw = np.zeros_like(sl_chw, dtype=np.float32)
    mask_chw = np.zeros(sl_chw.shape, dtype=bool)
    tot_halos = 0
    tot_spikes = 0
    for ch in active_chs:
        cl, rm, nh, ns = _process_single_channel(img_work[ch], sl_work[ch], anchors, float(sigmas[ch]), cfg)
        if not finite_both[ch].all():
            rm = np.where(finite_both[ch], rm, 0.0).astype(np.float32)
            cl = np.where(finite_both[ch], cl, sl_chw[ch]).astype(np.float32)
        out_chw[ch] = cl
        rem_chw[ch] = rm
        mask_chw[ch] = np.abs(rm) > (0.5 * float(sigmas[ch]))
        tot_halos += nh
        tot_spikes += ns

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BrightStarResidualResult(
        starless=out_chw[0] if was_2d else out_chw,
        residual_removed=rem_chw[0] if was_2d else rem_chw,
        subtraction_mask=mask_chw[0] if was_2d else mask_chw,
        n_bright_anchors=len(anchors),
        n_halos_subtracted=tot_halos,
        n_spikes_subtracted=tot_spikes,
        anchor_centers_yx=tuple((round(y, 2), round(x, 2)) for y, x in anchors),
        elapsed_ms=elapsed_ms,
    )
