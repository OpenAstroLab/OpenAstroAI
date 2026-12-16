"""Noll-indexed Zernike wavefront basis and field-dependent aberration mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from obscu._common import resolve_dtype, to_backend

from .pupil import get_optics_xp


@dataclass(frozen=True)
class FieldAberrationParams:
    """Physical wavefront aberration parameters across a 2D telescope focal plane."""

    defocus_waves: float = 0.0
    field_curvature_waves: float = 0.0
    tilt_x_waves: float = 0.0
    tilt_y_waves: float = 0.0
    astig_field_waves: float = 0.0
    coma_field_waves: float = 0.0
    trefoil_waves: float = 0.0
    spherical_waves: float = 0.0


class ZernikeBasis:
    """Orthonormal Noll Zernike modes ``Z_4..Z_11`` on the unit pupil disk."""

    MODE_NAMES: tuple[str, ...] = (
        "Z4_defocus",
        "Z5_astig_oblique",
        "Z6_astig_vert",
        "Z7_coma_y",
        "Z8_coma_x",
        "Z9_trefoil_y",
        "Z10_trefoil_x",
        "Z11_spherical",
    )

    def __init__(
        self,
        grid_size: int = 64,
        oversampling: float = 2.5,
        *,
        backend: str = "auto",
        dtype: str = "float32",
    ) -> None:
        self.grid_size = int(grid_size)
        self.oversampling = float(oversampling)
        self.xp = get_optics_xp(backend)
        self.dt = resolve_dtype(dtype, self.xp)
        xp = self.xp
        dt = self.dt

        r_px = dt(self.grid_size / (2.0 * self.oversampling))
        offs = xp.arange(self.grid_size, dtype=dt) - dt(0.5 * (self.grid_size - 1))
        yy, xx = xp.meshgrid(offs, offs, indexing="ij")
        x_norm = xx / r_px
        y_norm = yy / r_px
        rho = xp.sqrt(x_norm * x_norm + y_norm * y_norm)
        theta = xp.arctan2(y_norm, x_norm)
        disk = rho <= dt(1.0)
        rho_c = xp.where(disk, rho, dt(0.0))

        rho2 = rho_c * rho_c
        rho3 = rho2 * rho_c
        rho4 = rho2 * rho2

        z4 = dt(math.sqrt(3.0)) * (dt(2.0) * rho2 - dt(1.0))
        z5 = dt(math.sqrt(6.0)) * rho2 * xp.sin(dt(2.0) * theta)
        z6 = dt(math.sqrt(6.0)) * rho2 * xp.cos(dt(2.0) * theta)
        z7 = dt(math.sqrt(8.0)) * (dt(3.0) * rho3 - dt(2.0) * rho_c) * xp.sin(theta)
        z8 = dt(math.sqrt(8.0)) * (dt(3.0) * rho3 - dt(2.0) * rho_c) * xp.cos(theta)
        z9 = dt(math.sqrt(8.0)) * rho3 * xp.sin(dt(3.0) * theta)
        z10 = dt(math.sqrt(8.0)) * rho3 * xp.cos(dt(3.0) * theta)
        z11 = dt(math.sqrt(5.0)) * (dt(6.0) * rho4 - dt(6.0) * rho2 + dt(1.0))

        basis = xp.stack([z4, z5, z6, z7, z8, z9, z10, z11], axis=0)
        self.disk_mask = disk
        self.basis = xp.where(disk[None, :, :], basis, dt(0.0)).astype(dt, copy=False)
        self.x_norm = xp.where(disk, x_norm, dt(0.0)).astype(dt, copy=False)
        self.y_norm = xp.where(disk, y_norm, dt(0.0)).astype(dt, copy=False)
        self.z4 = self.basis[0]

    def evaluate_wavefront(self, coeffs: Any) -> Any:
        """Evaluate wavefront error in waves for coeffs of shape ``(..., 8)``."""
        xp = self.xp
        c_xp = to_backend(coeffs, xp, dtype=self.dt)
        if c_xp.shape[-1] != 8:
            raise ValueError(f"Expected trailing Zernike dim 8 (Z4..Z11), got {c_xp.shape}")
        return xp.tensordot(c_xp, self.basis, axes=([-1], [0]))


def compute_field_zernike_coeffs(
    params: Mapping[str, Any],
    corner_xy: tuple[Any, Any],
    optical_center_xy: tuple[Any, Any],
    *,
    xp: Any,
    dtype: Any,
) -> Any:
    """Map optical parameters to ``(B, 4, 8)`` Zernike coefficients at the 4 field corners."""
    dt = resolve_dtype(dtype, xp)
    cx, cy = corner_xy
    oc_x, oc_y = optical_center_xy

    # Relative field vectors (B, 4) normalized to corner distance ~ 1
    dx = (cx[None, :] - oc_x).astype(dt, copy=False)
    dy = (cy[None, :] - oc_y).astype(dt, copy=False)
    r2 = (dx * dx + dy * dy) * dt(0.5)
    r = xp.sqrt(r2)
    phi = xp.arctan2(dy, dx)

    def _p(name: str, default: float = 0.0) -> Any:
        val = params.get(name, default)
        arr = to_backend(val, xp, dtype=dt)
        if arr.ndim == 0:
            return arr[None, None]
        if arr.ndim == 1:
            return arr[:, None]
        return arr

    c4 = _p("defocus_waves") + _p("field_curvature_waves") * r2 + _p("tilt_x_waves") * dx + _p("tilt_y_waves") * dy
    astig = _p("astig_field_waves") * r2
    c5 = astig * xp.sin(dt(2.0) * phi)
    c6 = astig * xp.cos(dt(2.0) * phi)

    coma = _p("coma_field_waves") * r
    c7 = coma * xp.sin(phi)
    c8 = coma * xp.cos(phi)

    tref = _p("trefoil_waves")
    c9 = tref * xp.sin(dt(3.0) * phi)
    c10 = tref * xp.cos(dt(3.0) * phi)
    c11 = xp.broadcast_to(_p("spherical_waves"), c4.shape)

    return xp.stack([c4, c5, c6, c7, c8, c9, c10, c11], axis=-1).astype(dt, copy=False)
