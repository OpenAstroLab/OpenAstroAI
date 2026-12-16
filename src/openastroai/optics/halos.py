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
    surface_brightness_mode: bool = False,
    xp: Any,
    dtype: str = "float32",
) -> Any:
    """Add soft annular/eccentric filter reflection halos around bright saturated/high-flux stars.

    Faint stars and galaxies below ``flux_threshold`` remain completely unperturbed.
    When ``surface_brightness_mode=True``, the halo kernel is peak-normalized so wide
    reflection rings (``r=40..70 px``) preserve realistic visible surface brightness rather
    than being diluted by ``1 / (pi * r^2)``.
    """
    dt = resolve_dtype(dtype, xp)
    strength = to_backend(halo_strength, xp, dtype=dt)
    if strength.ndim == 0:
        strength = strength[None]
    if float(xp.max(strength)) <= 0.0:
        return point_sources

    bright = xp.maximum(point_sources - dt(flux_threshold), dt(0.0))
    if surface_brightness_mode:
        bright = xp.minimum(bright / dt(4.0), dt(1.5))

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
    pad = min(max(h, w), max(8, int(math.ceil(reach))))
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
    if surface_brightness_mode:
        outer_ring = dt(1.0) * xp.exp(-dt(0.5) * ((rr_ecc - r0) / xp.maximum(dt(0.11) * r0, dt(2.2))) ** 2)
        # Wide rings (r0 >= 32 px) in real OIII/narrowband optics are thin shells with little inner disc fill
        disc_gate = xp.where(r0 >= dt(32.0), dt(0.05), dt(0.20))
        kernel = disc_gate * soft_disc + outer_ring
        if sec_str > 0.0:
            r2 = dt(1.85) * r0
            sec_ring = dt(sec_str) * xp.exp(-dt(0.5) * ((rr_ecc - r2) / xp.maximum(dt(0.11) * r0, dt(2.2))) ** 2)
            kernel = kernel + sec_ring
        kernel = kernel / xp.maximum(xp.max(kernel, axis=(-2, -1), keepdims=True), dt(1e-12))
    else:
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


def apply_long_diffraction_spikes(
    point_sources: Any,
    spike_strength: Any,
    spike_length_px: Any,
    *,
    angle_rad: Any = 0.0,
    n_vanes: int = 4,
    flux_threshold: float = 1.5,
    spike_width_px: float = 0.9,
    surface_brightness_mode: bool = False,
    xp: Any,
    dtype: str = "float32",
) -> Any:
    """Add long Newtonian/RC spider diffraction spikes (40-160 px) around bright stars.

    Unlike small 33x33 PSF kernels, this linear-convolution operator renders full-span
    diffraction spikes that extend across large fractions of a 256/512 tile.
    """
    dt = resolve_dtype(dtype, xp)
    strength = to_backend(spike_strength, xp, dtype=dt)
    if strength.ndim == 0:
        strength = strength[None]
    if float(xp.max(strength)) <= 0.0:
        return point_sources

    bright = xp.maximum(point_sources - dt(flux_threshold), dt(0.0))
    if surface_brightness_mode:
        bright = xp.minimum(bright / dt(4.0), dt(1.5))
    b, h, w = point_sources.shape
    length = to_backend(spike_length_px, xp, dtype=dt)
    if length.ndim == 0:
        length = xp.full((b,), length, dtype=dt)
    ang0 = to_backend(angle_rad, xp, dtype=dt)
    if ang0.ndim == 0:
        ang0 = xp.full((b,), ang0, dtype=dt)

    len_b = xp.maximum(length[:, None, None], dt(16.0))
    max_len = float(xp.max(len_b))
    pad = min(max(h, w), max(16, int(math.ceil(max_len))))
    h_pad = h + 2 * pad
    w_pad = w + 2 * pad

    ky = xp.fft.fftfreq(h_pad).astype(dt) * dt(h_pad)
    kx = xp.fft.fftfreq(w_pad).astype(dt) * dt(w_pad)
    yy, xx = xp.meshgrid(ky, kx, indexing="ij")
    yy_b = yy[None, :, :]
    xx_b = xx[None, :, :]
    rr = xp.sqrt(xx_b * xx_b + yy_b * yy_b)

    n_axes = max(2, int(n_vanes) // 2)
    w_sig = dt(max(float(spike_width_px), 0.5))
    kernel = xp.zeros((b, h_pad, w_pad), dtype=dt)
    for k_idx in range(n_axes):
        theta = ang0[:, None, None] + dt(math.pi * k_idx / float(n_axes))
        ct_a = xp.cos(theta)
        st_a = xp.sin(theta)
        along = xp.abs(xx_b * ct_a + yy_b * st_a)
        perp = xp.abs(-xx_b * st_a + yy_b * ct_a)
        # Power-law / exponential falloff along vane with thin transverse profile
        transverse = xp.exp(-dt(0.5) * (perp / w_sig) ** 2)
        radial_decay = xp.exp(-along / (dt(0.45) * len_b)) * (along <= len_b).astype(dt)
        # Exclude the central 2 px core so core flux stays anchored to the PSF
        outer_gate = (rr >= dt(2.0)).astype(dt)
        kernel = kernel + transverse * radial_decay * outer_gate

    if surface_brightness_mode:
        kernel = kernel / xp.maximum(xp.max(kernel, axis=(-2, -1), keepdims=True), dt(1e-12))
    else:
        kernel = kernel / xp.maximum(xp.sum(kernel, axis=(-2, -1), keepdims=True), dt(1e-12))
    bright_pad = xp.pad(bright, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    spike_pad = xp.fft.irfft2(
        xp.fft.rfft2(bright_pad, axes=(-2, -1)) * xp.fft.rfft2(kernel, axes=(-2, -1)),
        s=(h_pad, w_pad),
        axes=(-2, -1),
    )
    spikes = spike_pad[:, pad : pad + h, pad : pad + w]
    return point_sources + strength[:, None, None] * xp.maximum(spikes, dt(0.0))
