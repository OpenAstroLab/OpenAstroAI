"""Invertible real-sky linear auto-normalization and dependency-free PNG preview writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Any, Sequence
import zlib

import numpy as np


@dataclass(frozen=True)
class DomainCheckResult:
    """Heuristic check indicating whether input data matches unstretched 16/32-bit linear FITS flux."""

    is_likely_stretched: bool
    is_quantized_8bit: bool
    median_to_peak_ratio: float
    dynamic_snr: float
    unique_value_count: int
    warnings: tuple[str, ...] = ()
    structured_noise: Any = None


@dataclass(frozen=True)
class LinearNormParams:
    """Exact affine normalization parameters mapping real linear ADU <-> model training scale."""

    background: np.ndarray
    scale: np.ndarray
    target_pedestal: float = 0.05
    sky_sigma_in: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    dynamic_snr: np.ndarray = field(default_factory=lambda: np.full(1, 100.0, dtype=np.float64))


@dataclass(frozen=True)
class PSFEstimate:
    """Empirical stellar PSF summary measured directly from isolated unsaturated stars."""

    median_fwhm_px: float
    median_ellipticity: float
    n_stars_used: int
    p25_fwhm_px: float = 0.0
    p75_fwhm_px: float = 0.0


@dataclass(frozen=True)
class PSFFieldEstimate:
    """Spatially varying 2D PSF prior map ``(3, H, W)`` encoding ``(fwhm_px/8, e1, e2)``."""

    psf_map: np.ndarray
    median_fwhm_px: float
    median_ellipticity: float
    corner_ellipticity: float
    n_stars_used: int
    method: str = "poly2"
    psf_std_map: np.ndarray | None = None
    median_coma_skew: float = 0.0
    gp_lengthscale: float | None = None


def _clipped_stats(arr: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0) -> tuple[float, float]:
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, 0.0

    for _ in range(max(1, int(n_iter))):
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma = 1.4826 * mad
        if sigma <= 0.0:
            break
        keep = np.abs(vals - med) <= float(sigma_clip) * sigma
        if not np.any(keep) or int(np.sum(keep)) == vals.size:
            break
        vals = vals[keep]

    bg = float(np.median(vals))
    sigma_final = 1.4826 * float(np.median(np.abs(vals - bg)))
    if sigma_final <= 0.0:
        sigma_final = float(np.std(vals))
    return bg, sigma_final


def estimate_sky_stats(
    channel_2d: np.ndarray,
    *,
    n_iter: int = 3,
    sigma_clip: float = 3.0,
    grid_size: int = 8,
) -> tuple[float, float]:
    """Estimate dark-sky median and ``1.4826 * MAD`` sigma, resisting extended bright cores."""
    arr = np.asarray(channel_2d, dtype=np.float64)
    if arr.ndim == 2 and grid_size > 1 and min(arr.shape) >= 128:
        h, w = arr.shape
        bh = max(16, h // int(grid_size))
        bw = max(16, w // int(grid_size))
        meds: list[float] = []
        sigs: list[float] = []
        for y in range(0, h - bh + 1, bh):
            for x in range(0, w - bw + 1, bw):
                tile = arr[y : y + bh, x : x + bw]
                if not np.any(np.isfinite(tile)):
                    continue
                m, s = _clipped_stats(tile, n_iter=n_iter, sigma_clip=sigma_clip)
                meds.append(m)
                sigs.append(s)
        if meds:
            order = np.argsort(meds)
            k = max(1, len(order) // 4)
            low_meds = [meds[i] for i in order[:k]]
            low_sigs = [sigs[i] for i in order[:k]]
            sig_med = float(np.median(low_sigs))
            if sig_med > 0.0:
                return float(np.median(low_meds)), sig_med

    return _clipped_stats(arr, n_iter=n_iter, sigma_clip=sigma_clip)


def detect_input_domain(image: np.ndarray, *, check_structured_noise: bool = False) -> DomainCheckResult:
    """Diagnose whether an astro array looks pre-stretched, 8-bit quantized, low-SNR, or has CMOS structured noise."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        frame = arr
    elif arr.ndim == 3:
        active_chs = [arr[c] for c in range(arr.shape[0]) if np.isfinite(arr[c]).any()]
        if not active_chs:
            frame = arr[0]
        elif len(active_chs) == 1:
            frame = active_chs[0]
        else:
            filled_chs = [
                np.where(np.isfinite(ch), ch, float(np.nanmedian(ch))) if not np.isfinite(ch).all() else ch
                for ch in active_chs
            ]
            frame = np.mean(filled_chs, axis=0)
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    finite_mask = np.isfinite(frame)
    finite_vals = frame[finite_mask]
    if finite_vals.size == 0:
        return DomainCheckResult(
            is_likely_stretched=False,
            is_quantized_8bit=False,
            median_to_peak_ratio=0.0,
            dynamic_snr=0.0,
            unique_value_count=0,
            warnings=("Input contains no finite pixels.",),
        )

    bg, sig = estimate_sky_stats(frame)
    p01, p50, p995, p999 = np.percentile(finite_vals, [1.0, 50.0, 99.5, 99.9])
    dynamic_snr = float(max(float(p995) - bg, 0.0) / max(sig, 1e-9))
    span = max(float(p999) - float(p01), 1e-6)
    median_to_peak_ratio = float((float(p50) - float(p01)) / span)
    bg_frac = float((bg - float(p01)) / span)

    stride = max(1, finite_vals.size // 65536)
    sample = finite_vals[::stride][:65536]
    unique_count = int(np.unique(sample).size)
    is_quantized_8bit = bool(finite_vals.size >= 4096 and unique_count <= 256)
    # For Gaussian sky, (p50-p01)/(p999-p01) is about 2.33/(3.09+2.33)
    # at *any* pedestal. Require an 8-sigma signal as well as a lifted median.
    # A lone highlight is invisible to p995 and p999, so also check the actual
    # peak on bright, unit-range frames (but not dark sky or arbitrary ADU).
    unit_range = p01 >= -0.05 and p999 <= 1.05
    lifted = median_to_peak_ratio > 0.15 or (unit_range and bg_frac > 0.12)
    peak = float(np.max(finite_vals))
    bright_highlight = unit_range and p50 >= 0.12 and bg + 8.0 * max(sig, 1e-9) <= peak <= 1.05
    is_likely_stretched = bool(lifted and (dynamic_snr >= 8.0 or bright_highlight))

    warn_list: list[str] = []
    if is_quantized_8bit:
        warn_list.append(
            f"Input appears 8-bit quantized ({unique_count} unique levels in sample); OpenAstroAI expects 16/32-bit linear flux."
        )
    if is_likely_stretched:
        warn_list.append(
            f"Input appears pre-stretched/non-linear (median_to_peak={median_to_peak_ratio:.3f}, bg_frac={bg_frac:.3f}); "
            "results degrade vs unstretched linear FITS."
        )
    if dynamic_snr < 12.0:
        warn_list.append(
            f"Low dynamic SNR detected ({dynamic_snr:.1f} < 12.0); applying conservative noise and sharpening guardrails."
        )

    struct_diag: Any = None
    if check_structured_noise:
        from openastroai.heuristics.noise_diagnostics import diagnose_structured_noise

        struct_diag = diagnose_structured_noise(arr)
        warn_list.extend(struct_diag.warnings)

    return DomainCheckResult(
        is_likely_stretched=is_likely_stretched,
        is_quantized_8bit=is_quantized_8bit,
        median_to_peak_ratio=round(median_to_peak_ratio, 6),
        dynamic_snr=round(dynamic_snr, 3),
        unique_value_count=unique_count,
        warnings=tuple(warn_list),
        structured_noise=struct_diag,
    )


def _fill_nonfinite(arr_chw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return finite channel data and the original validity mask without mutating the input."""
    finite = np.isfinite(arr_chw)
    if finite.all():
        return arr_chw, finite
    filled = arr_chw.copy()
    for channel, valid in zip(filled, finite):
        if not valid.all():
            channel[~valid] = np.median(channel[valid].astype(np.float64, copy=False)) if valid.any() else 0.0
    return filled, finite


def normalize_linear_astro(
    image: np.ndarray,
    *,
    target_pedestal: float = 0.05,
    target_p995: float = 1.0,
    max_sky_sigma: float = 0.015,
    linked_scale: bool = False,
) -> tuple[np.ndarray, LinearNormParams]:
    """Map an arbitrary-unit linear ``(H, W)`` or ``(C, H, W)`` astro array into OpenAstroAI training units.

    When ``linked_scale=True`` on a multi-channel image, each channel still has its own sky
    background subtracted, while all channels share a single common scale factor
    ``max_c(scale_c)`` so relative R:G:B stellar flux ratios are preserved without clipping.
    """
    arr = np.asarray(image, dtype=np.float64)
    was_2d = arr.ndim == 2
    if was_2d:
        arr_chw = arr[None, ...]
    elif arr.ndim == 3:
        arr_chw = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    arr_chw, _ = _fill_nonfinite(arr_chw)
    c, h, w = arr_chw.shape
    out = np.empty((c, h, w), dtype=np.float32)
    bgs = np.empty((c,), dtype=np.float64)
    scales = np.empty((c,), dtype=np.float64)
    sigmas = np.empty((c,), dtype=np.float64)
    dyn_snrs = np.empty((c,), dtype=np.float64)

    for idx in range(c):
        ch_clean = arr_chw[idx]
        bg, sigma = estimate_sky_stats(ch_clean)
        p995 = float(np.percentile(ch_clean - bg, 99.5))
        sc = max(p995 / float(target_p995), sigma / float(max_sky_sigma), 1e-6)

        bgs[idx] = bg
        scales[idx] = sc
        sigmas[idx] = sigma
        dyn_snrs[idx] = max(p995, 0.0) / max(sigma, 1e-9)

    if linked_scale and c > 1:
        scales[:] = float(np.max(scales))

    for idx in range(c):
        out[idx] = ((arr_chw[idx] - bgs[idx]) / scales[idx] + float(target_pedestal)).astype(np.float32)

    params = LinearNormParams(
        background=bgs,
        scale=scales,
        target_pedestal=float(target_pedestal),
        sky_sigma_in=sigmas,
        dynamic_snr=dyn_snrs,
    )
    return (out[0] if was_2d else out), params


def denormalize_linear_astro(image: np.ndarray, params: LinearNormParams) -> np.ndarray:
    """Exact inverse of :func:`normalize_linear_astro` restoring native linear ADU units."""
    arr = np.asarray(image, dtype=np.float64)
    was_2d = arr.ndim == 2
    if was_2d:
        arr_chw = arr[None, ...]
    elif arr.ndim == 3:
        arr_chw = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    if arr_chw.shape[0] != params.background.shape[0]:
        raise ValueError(
            f"Channel mismatch: image has {arr_chw.shape[0]} channels, params has {params.background.shape[0]}"
        )

    c = arr_chw.shape[0]
    out = np.empty_like(arr_chw, dtype=np.float32)
    ped = float(params.target_pedestal)
    for idx in range(c):
        out[idx] = ((arr_chw[idx] - ped) * params.scale[idx] + params.background[idx]).astype(np.float32)
    return out[0] if was_2d else out


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


def _write_grayscale_png(path: Path, gray_u8: np.ndarray) -> Path:
    h, w = gray_u8.shape
    rows = b"".join(b"\x00" + gray_u8[y].tobytes() for y in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat = zlib.compress(rows, level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)
    return path


def save_asinh_preview_png(
    path: str | Path,
    panels: Sequence[np.ndarray],
    *,
    stretch_scale: float = 0.12,
    gap: int = 8,
    zero_bg_panels: Sequence[int] = (),
) -> Path:
    """Render side-by-side 2D panels to an 8-bit grayscale PNG using shared reference Asinh stretch."""
    if not panels:
        raise ValueError("Expected at least one panel to render")

    norm_panels: list[np.ndarray] = []
    for p in panels:
        arr = np.asarray(p, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else np.mean(arr, axis=0)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D or (C, H, W) panel, got shape {arr.shape}")
        finite = np.isfinite(arr)
        if not np.all(finite):
            fill_v = float(np.median(arr[finite])) if np.any(finite) else 0.0
            arr = np.where(finite, arr, fill_v)
        norm_panels.append(arr)

    ref = norm_panels[0]
    ref_bg, ref_sigma = estimate_sky_stats(ref)
    hi_995 = float(np.percentile(ref - ref_bg, 99.5))
    hi_9995 = float(np.percentile(ref - ref_bg, 99.95))
    soft = max(float(stretch_scale) * hi_995, 2.0 * ref_sigma, 1e-6)
    ceil_val = max(hi_9995, hi_995 * 1.5, soft * 2.0)
    max_asinh = float(np.arcsinh(ceil_val / soft))

    h, w = ref.shape
    gap_px = max(0, int(gap))
    total_w = sum(p.shape[1] for p in norm_panels) + gap_px * (len(norm_panels) - 1)
    canvas = np.full((h, total_w), 24, dtype=np.uint8)

    zero_set = set(int(i) for i in zero_bg_panels)
    x_cursor = 0
    for idx, panel in enumerate(norm_panels):
        if panel.shape != (h, w):
            raise ValueError(f"All panels must have identical shape {(h, w)}, got {panel.shape} at index {idx}")
        bg_i = 0.0 if idx in zero_set else ref_bg
        shifted = np.maximum(panel - bg_i, 0.0)
        stretched = np.arcsinh(shifted / soft) / max(max_asinh, 1e-8)
        u8 = np.clip(np.round(stretched * 255.0), 0.0, 255.0).astype(np.uint8)
        canvas[:, x_cursor : x_cursor + w] = u8
        x_cursor += w + gap_px

    return _write_grayscale_png(Path(path), canvas)


def estimate_image_psf(
    image: np.ndarray,
    *,
    snr_threshold: float = 10.0,
    max_stars: int = 64,
    stamp_radius: int = 8,
) -> PSFEstimate:
    """Estimate empirical stellar FWHM (px) and ellipticity from isolated stars in a linear astro image.

    Zero-torch NumPy/SciPy implementation suitable for runtime diagnostics and UI readouts.
    """
    from scipy.ndimage import maximum_filter

    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or (C, H, W) image, got shape {arr.shape}")

    finite = np.isfinite(arr)
    if not np.any(finite):
        return PSFEstimate(median_fwhm_px=0.0, median_ellipticity=0.0, n_stars_used=0)
    fill_val = float(np.median(arr[finite]))
    clean = np.where(finite, arr, fill_val)
    h, w = clean.shape
    r = max(4, int(stamp_radius))
    if h < 2 * r + 3 or w < 2 * r + 3:
        return PSFEstimate(median_fwhm_px=0.0, median_ellipticity=0.0, n_stars_used=0)

    bg, sigma = estimate_sky_stats(clean)
    if sigma <= 0.0:
        return PSFEstimate(median_fwhm_px=0.0, median_ellipticity=0.0, n_stars_used=0)

    # Detect local peaks well above local background and away from borders / saturation
    local_max = maximum_filter(clean, size=2 * r + 1, mode="nearest")
    peak_floor = bg + float(snr_threshold) * sigma
    sat_ceil = float(np.percentile(clean, 99.98))
    cand_mask = (clean == local_max) & (clean >= peak_floor) & (clean <= max(sat_ceil, peak_floor * 2.0))
    cand_mask[:r, :] = False
    cand_mask[-r:, :] = False
    cand_mask[:, :r] = False
    cand_mask[:, -r:] = False

    ys, xs = np.nonzero(cand_mask)
    if ys.size == 0:
        return PSFEstimate(median_fwhm_px=0.0, median_ellipticity=0.0, n_stars_used=0)

    order = np.argsort(clean[ys, xs])[::-1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    rr2 = xx * xx + yy * yy
    ann_mask = (rr2 >= float((r - 2) ** 2)) & (rr2 <= float(r * r))
    core_mask = rr2 <= float((r - 2) ** 2)
    sig_w = max(2.5, 0.45 * float(r))
    w_gauss = np.exp(-0.5 * rr2 / (sig_w * sig_w))

    fwhms: list[float] = []
    ells: list[float] = []
    for idx in order[: max(int(max_stars) * 3, 96)]:
        cy, cx = int(ys[idx]), int(xs[idx])
        patch = clean[cy - r : cy + r + 1, cx - r : cx + r + 1]
        loc_bg = float(np.median(patch[ann_mask]))
        sub = patch - loc_bg
        peak_val = float(sub[r, r])
        if peak_val < float(snr_threshold) * sigma:
            continue
        # Reject cosmic rays (single-pixel spikes) and flat-topped saturated cores
        n_half = int(np.sum(sub[core_mask] >= 0.5 * peak_val))
        if n_half < 2 or n_half > int(0.45 * np.sum(core_mask)):
            continue
        wt = sub * w_gauss
        w_sum = float(np.sum(wt))
        if w_sum <= 1e-12:
            continue
        mx = float(np.sum(wt * xx) / w_sum)
        my = float(np.sum(wt * yy) / w_sum)
        if abs(mx) > 2.0 or abs(my) > 2.0:
            continue
        dx = xx - mx
        dy = yy - my
        ixx = float(np.sum(wt * dx * dx) / w_sum)
        iyy = float(np.sum(wt * dy * dy) / w_sum)
        ixy = float(np.sum(wt * dx * dy) / w_sum)
        if ixx <= 0.0 or iyy <= 0.0:
            continue
        denom = ixx + iyy
        if denom <= 1e-9:
            continue
        # Correct for Gaussian window bias: 1/var_obs = 1/var_true + 1/sig_w^2
        var_obs = 0.5 * denom
        sig_w2 = sig_w * sig_w
        if var_obs >= 0.92 * sig_w2:
            continue
        var_true = (var_obs * sig_w2) / max(sig_w2 - var_obs, 1e-6)
        fwhm = float(2.354820045 * np.sqrt(max(var_true, 1e-6)))
        if not (0.8 <= fwhm <= 15.0):
            continue
        e1 = (ixx - iyy) / denom
        e2 = (2.0 * ixy) / denom
        ell = float(np.hypot(e1, e2))
        fwhms.append(fwhm)
        ells.append(ell)
        if len(fwhms) >= int(max_stars):
            break

    if not fwhms:
        return PSFEstimate(median_fwhm_px=0.0, median_ellipticity=0.0, n_stars_used=0)
    f_arr = np.asarray(fwhms, dtype=np.float64)
    e_arr = np.asarray(ells, dtype=np.float64)
    return PSFEstimate(
        median_fwhm_px=round(float(np.median(f_arr)), 4),
        median_ellipticity=round(float(np.median(e_arr)), 4),
        n_stars_used=int(f_arr.size),
        p25_fwhm_px=round(float(np.percentile(f_arr, 25.0)), 4),
        p75_fwhm_px=round(float(np.percentile(f_arr, 75.0)), 4),
    )


def estimate_psf_field(
    image: np.ndarray,
    *,
    snr_threshold: float = 10.0,
    max_stars: int = 128,
    stamp_radius: int | None = None,
    fwhm_norm_scale: float = 8.0,
    method: str = "poly2",
    n_inducing_grid: int = 5,
    psf_encoding: str = "physical",
    return_std: bool = True,
) -> PSFFieldEstimate:
    """Estimate a smooth spatially varying ``(3, H, W)`` PSF prior map ``[fwhm/8, e1, e2]``.

    Supports ``method="poly2"`` (regularized 2nd-order polynomial, default; ``stamp_radius=8``) and
    ``method="sparse_gp"`` (morphological isolated-star filter + fixed-grid heteroscedastic
    Matérn-3/2 VFE Sparse GP with optional posterior uncertainty; ``stamp_radius=12``).
    Zero-torch NumPy/SciPy implementation.
    """
    method_norm = method.lower()
    if method_norm == "sparse_gp":
        from openastroai.heuristics.psf_sparse_gp import estimate_psf_field_sparse_gp

        return estimate_psf_field_sparse_gp(
            image,
            snr_threshold=snr_threshold,
            max_stars=max_stars,
            stamp_radius=12 if stamp_radius is None else int(stamp_radius),
            fwhm_norm_scale=fwhm_norm_scale,
            n_inducing_grid=n_inducing_grid,
            psf_encoding=psf_encoding,
            return_std=return_std,
        )
    if method_norm != "poly2":
        raise ValueError(f"Unsupported psf field method {method!r}; expected 'poly2' or 'sparse_gp'")
    from scipy.ndimage import maximum_filter

    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3:
        active_chs = [arr[c] for c in range(arr.shape[0]) if np.isfinite(arr[c]).any()]
        if not active_chs:
            h, w = arr.shape[1], arr.shape[2]
            return PSFFieldEstimate(
                psf_map=np.zeros((3, h, w), dtype=np.float32),
                median_fwhm_px=0.0,
                median_ellipticity=0.0,
                corner_ellipticity=0.0,
                n_stars_used=0,
            )
        filled_chs = [
            np.where(np.isfinite(ch), ch, float(np.nanmedian(ch))) if not np.isfinite(ch).all() else ch
            for ch in active_chs
        ]
        arr = filled_chs[0] if len(filled_chs) == 1 else np.mean(filled_chs, axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or (C, H, W) image, got shape {arr.shape}")

    h, w = arr.shape
    zero_map = np.zeros((3, h, w), dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return PSFFieldEstimate(psf_map=zero_map, median_fwhm_px=0.0, median_ellipticity=0.0, corner_ellipticity=0.0, n_stars_used=0)
    clean = np.where(finite, arr, float(np.median(arr[finite])))
    r = max(4, 8 if stamp_radius is None else int(stamp_radius))
    if h < 2 * r + 3 or w < 2 * r + 3:
        return PSFFieldEstimate(psf_map=zero_map, median_fwhm_px=0.0, median_ellipticity=0.0, corner_ellipticity=0.0, n_stars_used=0)

    bg, sigma = estimate_sky_stats(clean)
    if sigma <= 0.0:
        return PSFFieldEstimate(psf_map=zero_map, median_fwhm_px=0.0, median_ellipticity=0.0, corner_ellipticity=0.0, n_stars_used=0)

    local_max = maximum_filter(clean, size=2 * r + 1, mode="nearest")
    peak_floor = bg + float(snr_threshold) * sigma
    sat_ceil = float(np.percentile(clean, 99.98))
    cand_mask = (clean == local_max) & (clean >= peak_floor) & (clean <= max(sat_ceil, peak_floor * 2.0))
    cand_mask[:r, :] = False
    cand_mask[-r:, :] = False
    cand_mask[:, :r] = False
    cand_mask[:, -r:] = False

    ys, xs = np.nonzero(cand_mask)
    if ys.size == 0:
        return PSFFieldEstimate(psf_map=zero_map, median_fwhm_px=0.0, median_ellipticity=0.0, corner_ellipticity=0.0, n_stars_used=0)

    order = np.argsort(clean[ys, xs])[::-1]
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    rr2 = xx * xx + yy * yy
    ann_mask = (rr2 >= float((r - 2) ** 2)) & (rr2 <= float(r * r))
    core_mask = rr2 <= float((r - 2) ** 2)
    sig_w = max(2.5, 0.45 * float(r))
    w_gauss = np.exp(-0.5 * rr2 / (sig_w * sig_w))

    pts_y: list[float] = []
    pts_x: list[float] = []
    fwhms: list[float] = []
    e1s: list[float] = []
    e2s: list[float] = []
    for idx in order[: max(int(max_stars) * 3, 192)]:
        cy, cx = int(ys[idx]), int(xs[idx])
        patch = clean[cy - r : cy + r + 1, cx - r : cx + r + 1]
        loc_bg = float(np.median(patch[ann_mask]))
        sub = patch - loc_bg
        peak_val = float(sub[r, r])
        if peak_val < float(snr_threshold) * sigma:
            continue
        n_half = int(np.sum(sub[core_mask] >= 0.5 * peak_val))
        if n_half < 2 or n_half > int(0.45 * np.sum(core_mask)):
            continue
        wt = sub * w_gauss
        w_sum = float(np.sum(wt))
        if w_sum <= 1e-12:
            continue
        mx = float(np.sum(wt * xx) / w_sum)
        my = float(np.sum(wt * yy) / w_sum)
        if abs(mx) > 2.0 or abs(my) > 2.0:
            continue
        dx = xx - mx
        dy = yy - my
        ixx = float(np.sum(wt * dx * dx) / w_sum)
        iyy = float(np.sum(wt * dy * dy) / w_sum)
        ixy = float(np.sum(wt * dx * dy) / w_sum)
        if ixx <= 0.0 or iyy <= 0.0:
            continue
        denom = ixx + iyy
        var_obs = 0.5 * denom
        sig_w2 = sig_w * sig_w
        if var_obs >= 0.92 * sig_w2:
            continue
        var_true = (var_obs * sig_w2) / max(sig_w2 - var_obs, 1e-6)
        fwhm = float(2.354820045 * np.sqrt(max(var_true, 1e-6)))
        if not (0.8 <= fwhm <= 15.0):
            continue
        pts_y.append((cy / max(float(h - 1), 1.0)) * 2.0 - 1.0)
        pts_x.append((cx / max(float(w - 1), 1.0)) * 2.0 - 1.0)
        fwhms.append(fwhm)
        e1s.append(float((ixx - iyy) / denom))
        e2s.append(float((2.0 * ixy) / denom))
        if len(fwhms) >= int(max_stars):
            break

    if not fwhms:
        return PSFFieldEstimate(psf_map=zero_map, median_fwhm_px=0.0, median_ellipticity=0.0, corner_ellipticity=0.0, n_stars_used=0)

    f_arr = np.asarray(fwhms, dtype=np.float64)
    e1_arr = np.asarray(e1s, dtype=np.float64)
    e2_arr = np.asarray(e2s, dtype=np.float64)
    med_f = float(np.median(f_arr))
    med_e1 = float(np.median(e1_arr))
    med_e2 = float(np.median(e2_arr))
    med_ell = float(np.median(np.hypot(e1_arr, e2_arr)))

    # Build smooth 2D field map on (H, W)
    ny = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    nx = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    if len(fwhms) >= 10:
        px = np.asarray(pts_x, dtype=np.float64)
        py = np.asarray(pts_y, dtype=np.float64)
        # Reject extreme 3-MAD FWHM outliers before polynomial surface fit
        mad_f = max(1.4826 * float(np.median(np.abs(f_arr - med_f))), 0.35)
        keep = np.abs(f_arr - med_f) <= 3.0 * mad_f
        if int(np.sum(keep)) >= 8:
            px, py = px[keep], py[keep]
            f_fit, e1_fit, e2_fit = f_arr[keep], e1_arr[keep], e2_arr[keep]
        else:
            f_fit, e1_fit, e2_fit = f_arr, e1_arr, e2_arr

        # Ridge-regularized 2nd-order polynomial: [1, x, y, x^2, xy, y^2]
        design = np.stack([np.ones_like(px), px, py, px * px, px * py, py * py], axis=1)
        reg = np.diag([0.0, 0.5, 0.5, 1.0, 1.0, 1.0])
        ata = design.T @ design + reg
        def _fit_surface(vals: np.ndarray, lo: float, hi: float) -> np.ndarray:
            coef = np.linalg.solve(ata, design.T @ vals)
            surf = (
                coef[0]
                + coef[1] * nx
                + coef[2] * ny
                + coef[3] * (nx * nx)
                + coef[4] * (nx * ny)
                + coef[5] * (ny * ny)
            )
            return np.clip(surf, lo, hi).astype(np.float32)

        f_map = _fit_surface(f_fit, 0.8, 12.0)
        e1_map = _fit_surface(e1_fit, -0.85, 0.85)
        e2_map = _fit_surface(e2_fit, -0.85, 0.85)
    else:
        f_map = np.full((h, w), med_f, dtype=np.float32)
        e1_map = np.full((h, w), np.clip(med_e1, -0.85, 0.85), dtype=np.float32)
        e2_map = np.full((h, w), np.clip(med_e2, -0.85, 0.85), dtype=np.float32)

    psf_map = np.stack(
        [
            np.clip(f_map / float(fwhm_norm_scale), 0.0, 1.5).astype(np.float32),
            e1_map,
            e2_map,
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
        n_stars_used=int(f_arr.size),
    )
