"""Zero-NN stationary spectral & multi-scale variance diagnostician for CMOS structured noise."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d, median_filter

from openastroai.io.normalize import _clipped_stats


@dataclass(frozen=True)
class StructuredNoiseDiagnostics:
    """Explicit statistical diagnostics for CMOS row/col banding, diagonal walking noise, and low-freq mottle."""

    row_banding_ratio: float
    col_banding_ratio: float
    walking_anisotropy: float
    walking_angle_deg: float | None
    walking_block_agreement: float
    mottle_excess_ratio: float
    has_clean_sky_blocks: bool
    n_dark_blocks_used: int
    detected_modes: tuple[str, ...]
    warnings: tuple[str, ...]
    elapsed_ms: float
    status: str = "ok"


def _detrend_and_mask_block(block: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Star-mask >3-sigma outliers and subtract a linear sky plane; returns ``(clean, sky_sig, mask_frac)``."""
    h, w = block.shape
    finite = np.isfinite(block)
    if not np.any(finite):
        return np.zeros((h, w), dtype=np.float64), 0.0, 1.0
    med0, sig0 = _clipped_stats(block[finite])
    if sig0 <= 1e-12:
        return np.zeros((h, w), dtype=np.float64), 0.0, 1.0

    # Replace >3-sigma stars/cosmic rays with local median
    outlier = (~finite) | (np.abs(block - med0) > 3.0 * sig0)
    mask_frac = float(np.mean(outlier))
    clean = np.where(outlier, med0, block).astype(np.float64)

    # Remove smooth linear light-pollution / nebula gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yn = yy - 0.5 * (h - 1)
    xn = xx - 0.5 * (w - 1)
    keep = ~outlier
    if int(np.sum(keep)) >= 16:
        design = np.stack([np.ones(int(np.sum(keep))), xn[keep], yn[keep]], axis=1)
        coef = np.linalg.lstsq(design, clean[keep], rcond=None)[0]
        plane = coef[0] + coef[1] * xn + coef[2] * yn
        clean = clean - plane
        clean[outlier] = 0.0
    else:
        clean = clean - med0

    valid_vals = clean[keep]
    sig_final = 1.4826 * float(np.median(np.abs(valid_vals - float(np.median(valid_vals))))) if valid_vals.size > 0 else sig0
    return clean, max(sig_final, 1e-12), mask_frac


def _discrete_dog_white_std(s1: float, s2: float) -> float:
    """Exact discrete 2D DoG kernel L2 norm via separable 1D Gaussian impulses:

    ``||g1⊗g1 - g2⊗g2||_2^2 = ||g1||_2^4 + ||g2||_2^4 - 2 * <g1, g2>^2``.
    """
    half = int(math.ceil(4.5 * max(s1, s2)))
    imp = np.zeros((2 * half + 1,), dtype=np.float64)
    imp[half] = 1.0
    g1 = gaussian_filter1d(imp, sigma=float(s1), mode="constant")
    g2 = gaussian_filter1d(imp, sigma=float(s2), mode="constant")
    e1 = float(np.dot(g1, g1))
    e2 = float(np.dot(g2, g2))
    cross = float(np.dot(g1, g2))
    var2d = max(e1 * e1 + e2 * e2 - 2.0 * cross * cross, 1e-18)
    return math.sqrt(var2d)


def _bandpass_mottle_metric(ch: np.ndarray) -> tuple[float, bool]:
    """Compute source-masked, lower-tail symmetric DoG bandpass mottle ratio on quietest 20% blocks.

    Returns ``(mottle_ratio, has_clean_sky_blocks)``. Uses exact discrete 2D DoG white-noise kernel
    energy (immune to 1-px drizzle and faint positive sources) and flags ``has_clean_sky_blocks=False``
    when an extended galaxy fills most of the cutout so spiral arms are not misclassified as CMOS mottle.
    """
    h, w = ch.shape
    if h < 128 or w < 128:
        return 1.0, False
    finite = np.isfinite(ch)
    if not np.any(finite):
        return 1.0, False
    med_g = float(np.nanmedian(ch))
    img = np.where(finite, ch, med_g).astype(np.float64, copy=False)

    sig_hp = max(1.4826 * float(np.median(np.abs(np.diff(img, axis=1)))) / math.sqrt(2.0), 1e-9)
    bs = min(64, max(32, min(h, w) // 4))
    smooth14 = gaussian_filter(img, sigma=14.0)
    src = binary_dilation((img - smooth14) > (3.0 * sig_hp), iterations=3)
    work = np.where(src, smooth14, img)
    bp_mot = gaussian_filter(work, sigma=4.0) - gaussian_filter(work, sigma=14.0)
    bp_ref = gaussian_filter(work, sigma=1.5) - gaussian_filter(work, sigma=4.0)

    # Local total noise (includes both white and sigma~5 mottle, excludes large-scale galaxy >24px)
    res24 = work - gaussian_filter(work, sigma=24.0)
    valid_bg = ~src
    if np.any(valid_bg):
        v_r24 = res24[valid_bg]
        sig_loc = max(1.4826 * float(np.median(np.abs(v_r24 - float(np.median(v_r24))))), sig_hp * 0.5, 1e-9)
    else:
        sig_loc = sig_hp

    bmeds = [
        float(np.median(img[y0 : y0 + bs, x0 : x0 + bs]))
        for y0 in range(0, h - bs + 1, bs)
        for x0 in range(0, w - bs + 1, bs)
    ]
    if len(bmeds) < 4:
        return 1.0, False
    p10, p35 = np.percentile(bmeds, [10.0, 35.0])
    # Require >=35% of image blocks to lie on a flat sky pedestal (rejects cutouts filled by a galaxy even under added white noise)
    has_clean_sky = float((p35 - p10) / sig_loc) < 1.25

    theo_scale = _discrete_dog_white_std(1.5, 4.0) / _discrete_dog_white_std(4.0, 14.0)
    ratios: list[float] = []
    for y0 in range(0, h - bs + 1, bs):
        for x0 in range(0, w - bs + 1, bs):
            m = ~src[y0 : y0 + bs, x0 : x0 + bs]
            if float(np.mean(m)) < 0.45:
                continue
            bm = bp_mot[y0 : y0 + bs, x0 : x0 + bs][m]
            br = bp_ref[y0 : y0 + bs, x0 : x0 + bs][m]
            med_m = float(np.median(bm))
            # Lower-tail & upper-tail minimum rejects positive faint stars/galaxy wings
            sig_m = min(
                med_m - float(np.percentile(bm, 15.865)),
                float(np.percentile(bm, 84.135)) - med_m,
            )
            sig_r = 0.5 * (float(np.percentile(br, 84.135)) - float(np.percentile(br, 15.865)))
            if sig_r > 1e-12:
                ratios.append(float((sig_m / sig_r) * theo_scale))

    if len(ratios) < 4:
        return 1.0, False
    return float(np.percentile(ratios, 20.0)), has_clean_sky


def _analyze_2d_channel(
    ch: np.ndarray,
    *,
    grid_size: int,
    block_size: int,
    n_angle_bins: int = 18,
) -> dict[str, float | int | bool | None]:
    h, w = ch.shape
    # Require at least 2x2 non-overlapping 32x32 blocks (i.e. >= 64x64) so small images never duplicate the same block
    if h < 64 or w < 64:
        return {
            "row_ratio": 1.0,
            "col_ratio": 1.0,
            "walk_aniso": 1.0,
            "walk_angle": None,
            "walk_agree": 0.0,
            "mottle_ratio": 1.0,
            "has_clean_sky": False,
            "n_blocks": 0,
        }
    b_eff = min(int(block_size), h // 2, w // 2)
    b_eff = max(32, (b_eff // 8) * 8)
    n_y = min(int(grid_size), h // b_eff)
    n_x = min(int(grid_size), w // b_eff)
    if n_y < 2 or n_x < 2:
        return {
            "row_ratio": 1.0,
            "col_ratio": 1.0,
            "walk_aniso": 1.0,
            "walk_angle": None,
            "walk_agree": 0.0,
            "mottle_ratio": 1.0,
            "has_clean_sky": False,
            "n_blocks": 0,
        }

    # Distinct non-overlapping block grid (never repeats identical coordinates on small images)
    ys = np.unique(np.linspace(0, h - b_eff, n_y, dtype=int))
    xs = np.unique(np.linspace(0, w - b_eff, n_x, dtype=int))
    if ys.size * xs.size < 4:
        return {
            "row_ratio": 1.0,
            "col_ratio": 1.0,
            "walk_aniso": 1.0,
            "walk_angle": None,
            "walk_agree": 0.0,
            "mottle_ratio": 1.0,
            "has_clean_sky": False,
            "n_blocks": 0,
        }

    candidates: list[tuple[float, np.ndarray]] = []
    for y0 in ys:
        for x0 in xs:
            blk = ch[y0 : y0 + b_eff, x0 : x0 + b_eff]
            if np.mean(np.isfinite(blk)) < 0.8:
                continue
            candidates.append((float(np.nanmedian(blk)), blk))

    if not candidates:
        return {
            "row_ratio": 1.0,
            "col_ratio": 1.0,
            "walk_aniso": 1.0,
            "walk_angle": None,
            "walk_agree": 0.0,
            "mottle_ratio": 1.0,
            "has_clean_sky": False,
            "n_blocks": 0,
        }

    # Keep the darkest 50% (at least 4) blocks to avoid bright galaxy cores & nebula centers
    candidates.sort(key=lambda item: item[0])
    n_keep = max(min(4, len(candidates)), len(candidates) // 2)
    dark_blocks = [blk for _, blk in candidates[:n_keep]]

    # Precompute 2D Hann window and Fourier orientation wedges
    win1d = np.hanning(b_eff)
    win2d = np.outer(win1d, win1d)
    ky = np.fft.fftfreq(b_eff)[:, None]
    kx = np.fft.rfftfreq(b_eff)[None, :]
    kr = np.sqrt(kx * kx + ky * ky)
    # Exclude DC, high-freq Nyquist corners, and strictly horizontal/vertical axes (banding axes)
    axis_cut = 1.5 / float(b_eff)
    ann_fft = (kr >= 0.06) & (kr <= 0.38) & (np.abs(ky) > axis_cut) & (np.abs(kx) > axis_cut)
    ang = np.mod(np.arctan2(ky, kx), math.pi)
    bin_idx = np.floor(ang / math.pi * n_angle_bins).astype(int) % n_angle_bins
    wedge_masks = [ann_fft & (bin_idx == i) for i in range(n_angle_bins)]

    row_ratios: list[float] = []
    col_ratios: list[float] = []
    block_wedges: list[np.ndarray] = []
    block_peaks: list[int] = []

    hp_k = min(15, (b_eff // 4) | 1)
    hp_att = 1.0 - 1.0 / max(float(hp_k), 3.0)

    for blk in dark_blocks:
        clean, sig, mask_frac = _detrend_and_mask_block(blk)
        if sig <= 1e-12 or mask_frac > 0.30:
            continue
        n_eff = max(8.0, float(b_eff) * (1.0 - mask_frac))

        # 1) Row / column high-pass banding F-ratio vs theoretical white-noise median variance
        r_prof = np.median(clean, axis=1)
        r_hp = r_prof - median_filter(r_prof, size=hp_k, mode="reflect")
        c_prof = np.median(clean, axis=0)
        c_hp = c_prof - median_filter(c_prof, size=hp_k, mode="reflect")
        theo_var = hp_att * (0.5 * math.pi) * (sig * sig) / n_eff
        row_ratios.append(float(np.var(r_hp) / max(theo_var, 1e-18)))
        col_ratios.append(float(np.var(c_hp) / max(theo_var, 1e-18)))

        # 2) 2D FFT angular wedge spectrum for diagonal walking noise
        spec = np.abs(np.fft.rfft2(clean * win2d)) ** 2
        wedges = np.array(
            [float(np.mean(spec[m])) if np.any(m) else 0.0 for m in wedge_masks],
            dtype=np.float64,
        )
        w_med = float(np.median(wedges))
        if w_med > 1e-18:
            block_wedges.append(wedges / w_med)
            block_peaks.append(int(np.argmax(wedges)))

    mot_r, has_clean_sky = _bandpass_mottle_metric(ch)

    if len(row_ratios) < 4:
        return {
            "row_ratio": 1.0,
            "col_ratio": 1.0,
            "walk_aniso": 1.0,
            "walk_angle": None,
            "walk_agree": 0.0,
            "mottle_ratio": mot_r,
            "has_clean_sky": False,
            "n_blocks": len(row_ratios),
        }

    row_r = float(np.median(row_ratios))
    col_r = float(np.median(col_ratios))

    walk_aniso = 1.0
    walk_angle: float | None = None
    walk_agree = 0.0
    if block_wedges:
        mean_w = np.mean(np.stack(block_wedges, axis=0), axis=0)
        med_w = max(float(np.median(mean_w)), 1e-12)
        best_bin = int(np.argmax(mean_w))
        walk_aniso = float(mean_w[best_bin] / med_w)
        # Circular agreement across dark blocks within +-1 bin (+-15 deg)
        n_agree = sum(
            1 for pb in block_peaks if min((pb - best_bin) % n_angle_bins, (best_bin - pb) % n_angle_bins) <= 1
        )
        walk_agree = float(n_agree) / float(len(block_peaks))
        # Spatial streak orientation is perpendicular to the Fourier power ridge
        fft_deg = (best_bin + 0.5) * (180.0 / float(n_angle_bins))
        walk_angle = round((fft_deg + 90.0) % 180.0, 1)

    return {
        "row_ratio": row_r,
        "col_ratio": col_r,
        "walk_aniso": walk_aniso,
        "walk_angle": walk_angle,
        "walk_agree": walk_agree,
        "mottle_ratio": mot_r,
        "has_clean_sky": has_clean_sky,
        "n_blocks": len(row_ratios),
    }


def diagnose_structured_noise(
    image: np.ndarray,
    *,
    grid_size: int = 8,
    block_size: int = 96,
    banding_ratio_thresh: float = 3.2,
    walking_aniso_thresh: float = 2.1,
    walking_agree_thresh: float = 0.45,
    mottle_ratio_thresh: float = 1.72,
) -> StructuredNoiseDiagnostics:
    """Diagnose stationary CMOS row/col banding, diagonal walking noise, and low-frequency sky mottle.

    Pure NumPy/SciPy (zero neural inference), using star-masked & plane-detrended distinct sky blocks
    with per-channel gating so nebulae, small patches, or single-channel anomalies are never conflated.
    """
    t0 = time.perf_counter()
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        channels = [arr]
    elif arr.ndim == 3:
        channels = [arr[c] for c in range(arr.shape[0]) if np.isfinite(arr[c]).any()]
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    if not channels:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return StructuredNoiseDiagnostics(
            row_banding_ratio=1.0,
            col_banding_ratio=1.0,
            walking_anisotropy=1.0,
            walking_angle_deg=None,
            walking_block_agreement=0.0,
            mottle_excess_ratio=1.0,
            has_clean_sky_blocks=False,
            n_dark_blocks_used=0,
            detected_modes=(),
            warnings=(),
            elapsed_ms=elapsed_ms,
            status="insufficient_blocks",
        )

    ch_res = [_analyze_2d_channel(ch, grid_size=grid_size, block_size=block_size) for ch in channels]
    valid_ch = [r for r in ch_res if int(r["n_blocks"]) >= 4]
    if not valid_ch:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return StructuredNoiseDiagnostics(
            row_banding_ratio=1.0,
            col_banding_ratio=1.0,
            walking_anisotropy=1.0,
            walking_angle_deg=None,
            walking_block_agreement=0.0,
            mottle_excess_ratio=1.0,
            has_clean_sky_blocks=False,
            n_dark_blocks_used=int(max(int(r["n_blocks"]) for r in ch_res)),
            detected_modes=(),
            warnings=(),
            elapsed_ms=elapsed_ms,
            status="insufficient_blocks",
        )

    # Evaluate each structured-noise mode PER CHANNEL first so channel A & B never mix evidence
    row_r = max(float(r["row_ratio"]) for r in valid_ch)
    col_r = max(float(r["col_ratio"]) for r in valid_ch)
    n_blk = int(max(int(r["n_blocks"]) for r in valid_ch))

    walk_passing = [
        r
        for r in valid_ch
        if float(r["walk_aniso"]) >= float(walking_aniso_thresh)
        and float(r["walk_agree"]) >= float(walking_agree_thresh)
    ]
    if walk_passing:
        best_walk = max(walk_passing, key=lambda r: float(r["walk_aniso"]))
        walk_aniso = float(best_walk["walk_aniso"])
        walk_agree = float(best_walk["walk_agree"])
        walk_angle = best_walk["walk_angle"] if isinstance(best_walk["walk_angle"], float) else None
    else:
        best_walk = max(valid_ch, key=lambda r: float(r["walk_aniso"]) * float(r["walk_agree"]))
        walk_aniso = float(best_walk["walk_aniso"])
        walk_agree = float(best_walk["walk_agree"])
        walk_angle = None

    clean_sky_chs = [r for r in valid_ch if bool(r["has_clean_sky"])]
    has_clean_sky = bool(clean_sky_chs)
    if clean_sky_chs:
        mot_r = max(float(r["mottle_ratio"]) for r in clean_sky_chs)
    else:
        mot_r = max(float(r["mottle_ratio"]) for r in valid_ch)

    modes: list[str] = []
    warns: list[str] = []
    if row_r >= float(banding_ratio_thresh):
        modes.append("row_banding")
        warns.append(
            f"Detected stationary horizontal CMOS row banding (empirical F-ratio={row_r:.1f} >= {banding_ratio_thresh:.1f}); "
            "photometric Denoise v2.1 preserves low-frequency bands—consider pre-calibration or dedicated banding reduction."
        )
    if col_r >= float(banding_ratio_thresh):
        modes.append("col_banding")
        warns.append(
            f"Detected stationary vertical CMOS column banding (empirical F-ratio={col_r:.1f} >= {banding_ratio_thresh:.1f})."
        )
    if walk_passing:
        modes.append("walking")
        warns.append(
            f"Detected stationary diagonal walking noise (anisotropy={walk_aniso:.2f}, angle={walk_angle} deg, "
            f"block_agreement={walk_agree:.0%}); enable dithering during capture."
        )
    if clean_sky_chs and mot_r >= float(mottle_ratio_thresh):
        modes.append("mottle")
        warns.append(
            f"Detected low-frequency sky/chroma mottle excess (discrete DoG ratio={mot_r:.2f} >= {mottle_ratio_thresh:.2f})."
        )

    status = "ok" if has_clean_sky else "no_clean_sky_blocks"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return StructuredNoiseDiagnostics(
        row_banding_ratio=round(row_r, 3),
        col_banding_ratio=round(col_r, 3),
        walking_anisotropy=round(walk_aniso, 3),
        walking_angle_deg=walk_angle,
        walking_block_agreement=round(walk_agree, 3),
        mottle_excess_ratio=round(mot_r, 3),
        has_clean_sky_blocks=has_clean_sky,
        n_dark_blocks_used=n_blk,
        detected_modes=tuple(modes),
        warnings=tuple(warns),
        elapsed_ms=elapsed_ms,
        status=status,
    )
