"""Bright-star internal filter reflection halos (pure NumPy/CuPy)."""

from __future__ import annotations

import math
from typing import Any

from obscu._common import resolve_dtype, to_backend


def apply_bright_star_halos(
    point_sources: Any,
    halo_strength: Any,
    halo_radius_px: Any,
    *,
    flux_threshold: float = 2.5,
    eccentric_shift_yx: Any = None,
    secondary_ring_strength: float = 0.0,
    xp: Any,
    dtype: str = "float32",
) -> Any:
    """Add soft annular/eccentric filter reflection halos around bright saturated/high-flux stars.

    Faint stars and galaxies below ``flux_threshold`` remain completely unperturbed.
    """
    dt = resolve_dtype(dtype, xp)
    strength = to_backend(halo_strength, xp, dtype=dt)
    if strength.ndim == 0:
        strength = strength[None]
    if float(xp.max(strength)) <= 0.0:
        return point_sources

    bright = xp.maximum(point_sources - dt(flux_threshold), dt(0.0))

    b, h, w = point_sources.shape
    radius = to_backend(halo_radius_px, xp, dtype=dt)
    if radius.ndim == 0:
        radius = xp.full((b,), radius, dtype=dt)

    r0 = xp.maximum(radius[:, None, None], dt(3.0))
    if eccentric_shift_yx is not None:
        shift_arr = to_backend(eccentric_shift_yx, xp, dtype=dt)
        if shift_arr.ndim == 1:
            shift_arr = xp.broadcast_to(shift_arr[None, :], (b, 2))
        shift_y = shift_arr[:, 0:1, None]
        shift_x = shift_arr[:, 1:2, None]
        max_shift = float(xp.max(xp.abs(shift_arr)))
    else:
        shift_y = dt(0.0)
        shift_x = dt(0.0)
        max_shift = 0.0

    sec_str = max(float(secondary_ring_strength), 0.0)
    max_r = float(xp.max(r0))
    reach = max(2.5 * max_r, (2.35 * max_r if sec_str > 0.0 else 1.8 * max_r) + max_shift)
    pad = max(8, int(math.ceil(reach)))
    h_pad = h + 2 * pad
    w_pad = w + 2 * pad

    # Compute unshifted radial distance grid on zero-padded linear-convolution canvas
    ky = xp.fft.fftfreq(h_pad).astype(dt) * dt(h_pad)
    kx = xp.fft.fftfreq(w_pad).astype(dt) * dt(w_pad)
    yy, xx = xp.meshgrid(ky, kx, indexing="ij")
    yy_b = yy[None, :, :]
    xx_b = xx[None, :, :]
    rr = xp.sqrt(xx_b * xx_b + yy_b * yy_b)  # (1, H_pad, W_pad)

    # Off-axis shifted radius for filter-coating reflection rings (real off-axis halos are eccentric)
    dy_e = yy_b - shift_y
    dx_e = xx_b - shift_x
    rr_ecc = xp.sqrt(dx_e * dx_e + dy_e * dy_e)

    # Soft disc + brighter outer reflection ring characteristic of narrowband/OIII filters
    soft_disc = xp.exp(-dt(0.5) * (rr / (dt(0.65) * r0)) ** 4)
    outer_ring = dt(0.6) * xp.exp(-dt(0.5) * ((rr_ecc - r0) / xp.maximum(dt(0.18) * r0, dt(1.2))) ** 2)
    kernel = soft_disc + outer_ring
    if sec_str > 0.0:
        r2 = dt(1.85) * r0
        sec_ring = dt(sec_str) * xp.exp(-dt(0.5) * ((rr_ecc - r2) / xp.maximum(dt(0.16) * r0, dt(1.2))) ** 2)
        kernel = kernel + sec_ring
    kernel = kernel / xp.maximum(xp.sum(kernel, axis=(-2, -1), keepdims=True), dt(1e-12))

    bright_pad = xp.pad(bright, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    halo_pad = xp.fft.irfft2(
        xp.fft.rfft2(bright_pad, axes=(-2, -1)) * xp.fft.rfft2(kernel, axes=(-2, -1)),
        s=(h_pad, w_pad),
        axes=(-2, -1),
    )
    halo = halo_pad[:, pad : pad + h, pad : pad + w]
    return point_sources + strength[:, None, None] * xp.maximum(halo, dt(0.0))
