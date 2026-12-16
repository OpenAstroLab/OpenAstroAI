"""Telescope aperture, central obstruction, spider-vane spikes, and cat's-eye vignetting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from obscu._common import get_array_module, resolve_dtype, to_backend


def get_optics_xp(backend: str = "auto"):
    """Resolve ``'auto'`` to ``cupy`` when a CUDA device is available, else ``numpy``."""
    norm = backend.lower()
    if norm in ("numpy", "cpu"):
        return get_array_module("numpy")
    if norm in ("cupy", "gpu"):
        return get_array_module("cupy")
    if norm != "auto":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'cupy'")
    try:
        import cupy as cp

        if int(cp.cuda.runtime.getDeviceCount()) > 0:
            return cp
    except Exception:  # noqa: BLE001
        pass
    return get_array_module("numpy")


@dataclass(frozen=True)
class PupilConfig:
    """Physical pupil geometry for circular/obstructed/spidered telescope apertures."""

    grid_size: int = 64
    oversampling: float = 2.5
    obstruction_ratio: float = 0.0
    n_vanes: int = 0
    vane_width_frac: float = 0.03
    vane_angle_rad: float = 0.0
    vane_curvature: float = 0.0
    curved_cable_frac: float = 0.0
    vignette_shift_x: float = 0.0
    vignette_shift_y: float = 0.0


def build_pupil_amplitude(
    config: PupilConfig | None = None,
    *,
    grid_size: int | None = None,
    oversampling: float | None = None,
    obstruction_ratio: Any = None,
    n_vanes: Any = None,
    vane_width_frac: Any = None,
    vane_angle_rad: Any = None,
    vane_curvature: Any = None,
    curved_cable_frac: Any = None,
    vignette_shift_x: Any = None,
    vignette_shift_y: Any = None,
    backend: str = "auto",
    dtype: str = "float32",
) -> Any:
    """Build single ``(G, G)`` or batched ``(..., G, G)`` anti-aliased pupil amplitude masks."""
    cfg = config or PupilConfig()
    g = int(cfg.grid_size if grid_size is None else grid_size)
    q = float(cfg.oversampling if oversampling is None else oversampling)
    if g < 16 or q <= 1.0:
        raise ValueError(f"Expected grid_size >= 16 and oversampling > 1.0, got ({g}, {q})")

    xp = get_optics_xp(backend)
    dt = resolve_dtype(dtype, xp)

    r_px = dt(g / (2.0 * q))
    offs = (xp.arange(g, dtype=dt) - dt(0.5 * (g - 1)))
    yy, xx = xp.meshgrid(offs, offs, indexing="ij")
    x_norm = xx / r_px
    y_norm = yy / r_px
    r_pix = xp.sqrt(xx * xx + yy * yy)

    def _expand(val: Any, default_val: float, target_dtype: Any = dt) -> tuple[Any, tuple[int, ...]]:
        arr = xp.asarray(default_val if val is None else to_backend(val, xp, dtype=target_dtype), dtype=target_dtype)
        if arr.ndim == 0:
            return arr, ()
        return arr[..., None, None], arr.shape

    obs_val = cfg.obstruction_ratio if obstruction_ratio is None else obstruction_ratio
    vanes_val = cfg.n_vanes if n_vanes is None else n_vanes
    vw_val = cfg.vane_width_frac if vane_width_frac is None else vane_width_frac
    va_val = cfg.vane_angle_rad if vane_angle_rad is None else vane_angle_rad
    vc_val = cfg.vane_curvature if vane_curvature is None else vane_curvature
    cc_val = cfg.curved_cable_frac if curved_cable_frac is None else curved_cable_frac
    vx_val = cfg.vignette_shift_x if vignette_shift_x is None else vignette_shift_x
    vy_val = cfg.vignette_shift_y if vignette_shift_y is None else vignette_shift_y

    obs, s0 = _expand(obs_val, cfg.obstruction_ratio)
    nv, s1 = _expand(vanes_val, float(cfg.n_vanes))
    vw, s2 = _expand(vw_val, cfg.vane_width_frac)
    va, s3 = _expand(va_val, cfg.vane_angle_rad)
    vc, s6 = _expand(vc_val, cfg.vane_curvature)
    cc, s7 = _expand(cc_val, cfg.curved_cable_frac)
    vx, s4 = _expand(vx_val, cfg.vignette_shift_x)
    vy, s5 = _expand(vy_val, cfg.vignette_shift_y)

    # Outer aperture rim with 1-px anti-aliasing
    outer = xp.clip(r_px - r_pix + dt(0.5), dt(0.0), dt(1.0))

    # Cat's-eye off-axis secondary vignetting aperture
    r_vig_pix = xp.sqrt((x_norm - vx) ** 2 + (y_norm - vy) ** 2) * r_px
    vig = xp.clip(r_px - r_vig_pix + dt(0.5), dt(0.0), dt(1.0))
    amp = xp.minimum(outer, vig)

    # Central secondary obstruction
    r_obs_pix = obs * r_px
    inner = xp.where(obs > dt(0.0), xp.clip(r_pix - r_obs_pix + dt(0.5), dt(0.0), dt(1.0)), dt(1.0))
    amp = amp * inner

    # Spider vanes (supports 0, 3, or 4 straight/curved vanes uniformly in batched GPU mode)
    half_w_pix = dt(0.5) * vw * r_px
    cos_a = xp.cos(va)
    sin_a = xp.sin(va)
    r_norm_sq = x_norm * x_norm + y_norm * y_norm
    curve_shift = vc * r_px * r_norm_sq

    # 4-vane cross: two orthogonal lines (optionally curved by vane_curvature * r^2)
    d1 = xp.abs((-sin_a * xx + cos_a * yy) - curve_shift)
    d2 = xp.abs((cos_a * xx + sin_a * yy) - curve_shift)
    m4_1 = xp.clip(d1 - half_w_pix + dt(0.5), dt(0.0), dt(1.0))
    m4_2 = xp.clip(d2 - half_w_pix + dt(0.5), dt(0.0), dt(1.0))
    mask_4 = xp.minimum(m4_1, m4_2)

    # 3-vane Y-spider: three radial rays separated by 120 deg (optionally curved)
    mask_3 = xp.ones_like(mask_4)
    for k_ray in range(3):
        ang_k = va + dt(k_ray * 2.0943951023931953)
        ck = xp.cos(ang_k)
        sk = xp.sin(ang_k)
        along = ck * xx + sk * yy
        perp = xp.abs((-sk * xx + ck * yy) - curve_shift)
        ray_gap = xp.where(along >= dt(-0.5), xp.clip(perp - half_w_pix + dt(0.5), dt(0.0), dt(1.0)), dt(1.0))
        mask_3 = xp.minimum(mask_3, ray_gap)

    vane_mask = xp.where(
        xp.abs(nv - dt(4.0)) < dt(0.5),
        mask_4,
        xp.where(xp.abs(nv - dt(3.0)) < dt(0.5), mask_3, dt(1.0)),
    )
    amp = amp * vane_mask

    # Optional RASA / HyperStar asymmetric curved camera cable routing across one quadrant
    cable_along = cos_a * xx + sin_a * yy
    cable_perp = -sin_a * xx + cos_a * yy
    cable_arc = dt(0.35) * r_px * xp.sin(dt(3.14159265) * xp.clip(cable_along / xp.maximum(r_px, dt(1.0)), dt(0.0), dt(1.0)))
    cable_half_w = dt(0.5) * xp.maximum(cc, dt(0.0)) * r_px
    cable_dist = xp.abs(cable_perp - cable_arc)
    cable_mask = xp.where(
        (cc > dt(0.0)) & (cable_along >= dt(0.0)),
        xp.clip(cable_dist - cable_half_w + dt(0.5), dt(0.0), dt(1.0)),
        dt(1.0),
    )
    amp = amp * cable_mask

    # Ensure concrete broadcast shape when all inputs were scalar
    batch_shapes = [s for s in (s0, s1, s2, s3, s4, s5, s6, s7) if len(s) > 0]
    if not batch_shapes:
        return amp.astype(dt, copy=False).reshape(g, g)
    return amp.astype(dt, copy=False)
