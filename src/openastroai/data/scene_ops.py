"""Low-level array, optical convolution, PSF-moment, chromatic, and sensor-noise primitives."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch

from obscu._common import backend_name, to_backend, to_numpy


def resolve_compute_backend(backend: str) -> str:
    """Resolve ``'auto'`` to ``'cupy'`` when a CUDA device is available, else ``'numpy'``."""
    norm = backend.lower()
    if norm in ("numpy", "cpu"):
        return "numpy"
    if norm in ("cupy", "gpu"):
        return "cupy"
    if norm != "auto":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'cupy'")
    try:
        import cupy as cp

        if int(cp.cuda.runtime.getDeviceCount()) > 0:
            return "cupy"
    except Exception:  # noqa: BLE001
        pass
    return "numpy"


def xp_rng(xp: Any, seed: int) -> Any:
    if hasattr(xp.random, "default_rng"):
        return xp.random.default_rng(seed)
    return xp.random.RandomState(seed)


def scatter_add(xp: Any, target_flat: Any, indices: Any, values: Any) -> None:
    xp.add.at(target_flat, indices, values)


def to_torch(arr: Any, xp: Any) -> torch.Tensor:
    """Convert CuPy (zero-copy via DLPack) or NumPy array into a contiguous PyTorch Tensor."""
    if backend_name(xp) == "cupy":
        if not arr.flags.c_contiguous:
            arr = xp.ascontiguousarray(arr)
        return torch.from_dlpack(arr)
    return torch.from_numpy(np.ascontiguousarray(arr))


def expand_channels_to_torch(arr: Any, channels: int, xp: Any) -> torch.Tensor:
    """Expand ``(B, H, W)`` to ``(B, C, H, W)`` and wrap as a PyTorch tensor."""
    out = arr[:, None, :, :] if channels == 1 else xp.repeat(arr[:, None, :, :], channels, axis=1)
    return to_torch(out, xp)


def measure_psf_metrics(psf_2d: Any) -> dict[str, float]:
    """Measure second-moment FWHM (px) and ellipticity ``e = sqrt(e1^2 + e2^2)`` of a 2D PSF."""
    k = np.asarray(to_numpy(psf_2d), dtype=np.float64)
    k = np.maximum(k, 0.0)
    total = float(np.sum(k))
    if total <= 0.0:
        return {"fwhm_px": 0.0, "ellipticity": 0.0, "e1": 0.0, "e2": 0.0}
    w = k / total
    ny, nx = w.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    mx = float(np.sum(w * xx))
    my = float(np.sum(w * yy))
    dx = xx - mx
    dy = yy - my
    ixx = float(np.sum(w * dx * dx))
    iyy = float(np.sum(w * dy * dy))
    ixy = float(np.sum(w * dx * dy))

    denom = max(ixx + iyy, 1e-12)
    e1 = (ixx - iyy) / denom
    e2 = (2.0 * ixy) / denom
    ell = float(math.hypot(e1, e2))
    sigma_eq = math.sqrt(0.5 * denom)
    fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_eq

    peak = float(np.max(w))
    hm_area = float(np.sum(w >= 0.5 * peak)) if peak > 0.0 else 0.0
    fwhm_hm = 2.0 * math.sqrt(hm_area / math.pi)
    rr = np.sqrt(dx * dx + dy * dy).ravel()
    order = np.argsort(rr)
    cdf = np.cumsum(w.ravel()[order])
    hfr_idx = int(np.searchsorted(cdf, 0.5))
    hfd = 2.0 * float(rr[order[min(hfr_idx, len(rr) - 1)]])
    return {
        "fwhm_px": float(fwhm),
        "fwhm_hm_px": float(fwhm_hm),
        "hfd_px": float(hfd),
        "ellipticity": ell,
        "e1": float(e1),
        "e2": float(e2),
    }


def measure_snr_db(clean_or_noiseless: Any, noisy: Any) -> float:
    """Measure empirical SNR in dB between noiseless signal and noisy observation."""
    ref = np.asarray(
        clean_or_noiseless.detach().cpu().numpy()
        if isinstance(clean_or_noiseless, torch.Tensor)
        else to_numpy(clean_or_noiseless),
        dtype=np.float64,
    )
    obs = np.asarray(
        noisy.detach().cpu().numpy()
        if isinstance(noisy, torch.Tensor)
        else to_numpy(noisy),
        dtype=np.float64,
    )
    sig_power = float(np.mean((ref - np.mean(ref)) ** 2))
    noise_power = float(np.mean((obs - ref) ** 2))
    return float(10.0 * np.log10(max(sig_power, 1e-24) / max(noise_power, 1e-24)))


def apply_chromatic_defocus_2d(img_bhw: Any, alpha_b: Any, xp: Any, dt: Any) -> Any:
    """Apply gentle separable 3-tap blur simulating mild per-band chromatic defocus (alpha in [0, 0.14])."""
    a = xp.clip(alpha_b, dt(0.0), dt(0.14))[:, None, None]
    w_c = dt(1.0) - dt(2.0) * a
    px = xp.pad(img_bhw, ((0, 0), (0, 0), (1, 1)), mode="edge")
    h_out = a * px[:, :, :-2] + w_c * px[:, :, 1:-1] + a * px[:, :, 2:]
    py = xp.pad(h_out, ((0, 0), (1, 1), (0, 0)), mode="edge")
    return a * py[:, :-2, :] + w_c * py[:, 1:-1, :] + a * py[:, 2:, :]


def shift_subpixel_2d(img_bhw: Any, dy_b: Any, dx_b: Any, xp: Any, dt: Any) -> Any:
    """Apply smooth sub-pixel shift ``(|dy|, |dx| <= 0.8 px)`` via bilinear interpolation on ``xp``."""
    sy = xp.clip(dy_b, dt(-0.8), dt(0.8))[:, None, None]
    sx = xp.clip(dx_b, dt(-0.8), dt(0.8))[:, None, None]
    padded = xp.pad(img_bhw, ((0, 0), (1, 1), (1, 1)), mode="edge")
    h, w = img_bhw.shape[-2], img_bhw.shape[-1]
    c00 = padded[:, 1 : h + 1, 1 : w + 1]
    cy_n = xp.where(sy >= dt(0.0), padded[:, 0:h, 1 : w + 1], padded[:, 2 : h + 2, 1 : w + 1])
    cx_n = xp.where(sx >= dt(0.0), padded[:, 1 : h + 1, 0:w], padded[:, 1 : h + 1, 2 : w + 2])
    ay = xp.abs(sy)
    ax = xp.abs(sx)
    return (
        (dt(1.0) - ay) * (dt(1.0) - ax) * c00
        + ay * (dt(1.0) - ax) * cy_n
        + (dt(1.0) - ay) * ax * cx_n
        + ay * ax * dt(0.5) * (cy_n + cx_n)
    ).astype(dt, copy=False)


def apply_rgb_channel_chromatic_aberration(
    img_bhw: Any,
    ch: int,
    adc_dy: Any,
    adc_dx: Any,
    defocus_on: bool,
    defocus_r: Any,
    defocus_b: Any,
    xp: Any,
    dt: Any,
) -> Any:
    """Apply opposite-sign R/B lateral ADC shift and optional chromatic defocus."""
    if ch == 0:
        out = shift_subpixel_2d(img_bhw, adc_dy, adc_dx, xp, dt)
        return apply_chromatic_defocus_2d(out, defocus_r, xp, dt) if defocus_on else out
    if ch == 2:
        out = shift_subpixel_2d(img_bhw, -adc_dy, -adc_dx, xp, dt)
        return apply_chromatic_defocus_2d(out, defocus_b, xp, dt) if defocus_on else out
    return img_bhw


def sample_rgb_channel_regime(
    rng: np.random.Generator,
    batch_size: int,
    xp: Any,
    dt: Any,
    *,
    ped_indep_range: tuple[float, float] = (0.02, 0.11),
) -> tuple[Any, Any]:
    """Sample realistic linked-normalized (65%) vs independent-normalized (35%) RGB pedestals & channel gains."""
    is_linked = rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.65
    ped_np = np.empty((batch_size, 3, 1, 1), dtype=np.float32)
    gain_np = np.ones((batch_size, 3, 1, 1), dtype=np.float32)
    for i in range(batch_size):
        if is_linked[i]:
            ped_np[i, :, 0, 0] = float(rng.uniform(0.035, 0.065))
            g_vals = np.array([1.0, float(rng.uniform(0.35, 1.0)), float(rng.uniform(0.20, 0.85))], dtype=np.float32)
            rng.shuffle(g_vals)
            gain_np[i, :, 0, 0] = g_vals
        else:
            ped_np[i, :, 0, 0] = rng.uniform(ped_indep_range[0], ped_indep_range[1], size=(3,)).astype(np.float32)
            gain_np[i, :, 0, 0] = rng.uniform(0.75, 1.15, size=(3,)).astype(np.float32)
    return to_backend(ped_np, xp, dtype=dt), to_backend(gain_np, xp, dtype=dt)


def compute_corner_psf_moments(
    corner_psfs: Any,
    psf_kx: Any,
    psf_ky: Any,
    xp: Any,
    dt: Any,
    *,
    sigma_w: float = 4.5,
) -> tuple[Any, Any, Any]:
    """Compute Gaussian-windowed ``(fwhm_c, e1_c, e2_c)`` moments of ``(B, 4, K, K)`` corner PSFs."""
    kx = psf_kx[:, :, 0]
    ky = psf_ky[:, :, 0]
    sig_w2 = dt(sigma_w * sigma_w)
    w_gauss = xp.exp(-dt(0.5 / (sigma_w * sigma_w)) * (kx * kx + ky * ky))
    pw = corner_psfs * w_gauss
    pw_sum = xp.maximum(xp.sum(pw, axis=(-2, -1), keepdims=True), dt(1e-12))
    cx = xp.sum(pw * kx, axis=(-2, -1), keepdims=True) / pw_sum
    cy = xp.sum(pw * ky, axis=(-2, -1), keepdims=True) / pw_sum
    dx = kx - cx
    dy = ky - cy
    ixx = xp.sum(pw * dx * dx, axis=(-2, -1)) / pw_sum[:, :, 0, 0]
    iyy = xp.sum(pw * dy * dy, axis=(-2, -1)) / pw_sum[:, :, 0, 0]
    ixy = xp.sum(pw * dx * dy, axis=(-2, -1)) / pw_sum[:, :, 0, 0]
    denom = xp.maximum(ixx + iyy, dt(1e-9))
    e1_c = xp.clip((ixx - iyy) / denom, dt(-0.85), dt(0.85))
    e2_c = xp.clip((dt(2.0) * ixy) / denom, dt(-0.85), dt(0.85))
    sig_obs2 = dt(0.5) * denom
    var_true = (sig_obs2 * sig_w2) / xp.maximum(sig_w2 - sig_obs2, dt(0.05) * sig_w2)
    fwhm_c = dt(2.354820045) * xp.sqrt(xp.maximum(var_true, dt(1e-6)))
    return fwhm_c, e1_c, e2_c


def get_corner_weights(cache: dict[tuple[int, int], Any], h: int, w: int, xp: Any, dt: Any) -> Any:
    """Return cached bilinear 4-corner blend weights ``(4, H, W)``."""
    weights = cache.get((h, w))
    if weights is None:
        y = xp.linspace(0.0, 1.0, h, dtype=dt)[:, None]
        x = xp.linspace(0.0, 1.0, w, dtype=dt)[None, :]
        weights = xp.stack([(1 - y) * (1 - x), (1 - y) * x, y * (1 - x), y * x])
        cache[h, w] = weights
    return weights


def fft_convolve(
    layers: Any,
    kernels: Any,
    pad_mode: str,
    buf_cache: dict[tuple[int, ...], Any],
    xp: Any,
    dt: Any,
) -> Any:
    """Convolve a batch via padded FFT, summing optional corner layers before the inverse FFT."""
    if pad_mode not in ("zero", "edge", "reflect"):
        raise ValueError(f"Unsupported pad_mode {pad_mode!r}")
    h, w = layers.shape[-2:]
    r = kernels.shape[-1] // 2
    padded_hw = (h + 2 * r, w + 2 * r)
    widths = ((0, 0),) * (layers.ndim - 2) + ((r, r), (r, r))
    padded = xp.pad(layers, widths, mode="constant" if pad_mode == "zero" else pad_mode)

    shape = (*kernels.shape[:-2], *padded_hw)
    key = (*shape, r)
    buf = buf_cache.get(key)
    if buf is None:
        buf = xp.zeros(shape, dtype=dt)
        buf_cache[key] = buf
    n = r + 1
    buf[..., :n, :n] = kernels[..., r:, r:]
    if r:
        buf[..., :n, -r:] = kernels[..., r:, :r]
        buf[..., -r:, :n] = kernels[..., :r, r:]
        buf[..., -r:, -r:] = kernels[..., :r, :r]

    spectrum = xp.fft.rfft2(padded, axes=(-2, -1))
    spectrum *= xp.fft.rfft2(buf, axes=(-2, -1))
    if layers.ndim == 4:
        spectrum = xp.sum(spectrum, axis=1)
    out = xp.fft.irfft2(spectrum, s=padded_hw, axes=(-2, -1))
    return out[..., r : r + h, r : r + w].astype(dt, copy=False)


def build_analytic_corner_psfs(
    batch_size: int,
    p: Mapping[str, Any],
    corner_xy: tuple[Any, Any],
    psf_kx: Any,
    psf_ky: Any,
    streak_t: Any,
    streak_w: Any,
    rng: Any,
    xp: Any,
    dt: Any,
) -> Any:
    """Synthesize analytic 4-corner elliptical + coma + guide-streak ``(B, 4, K, K)`` PSFs."""
    fwhm = p["fwhm_px"][:, None, None, None, None]
    ell = xp.clip(p["ellipticity"], dt(0.0), dt(0.85))[:, None, None, None, None]
    angle = p["psf_angle_rad"][:, None, None, None, None]
    coma = p["coma_strength"][:, None, None, None, None]
    g_len = p["guide_len_px"][:, None, None, None, None]
    g_ang = p["guide_angle_rad"][:, None, None, None, None]

    oc_x = rng.uniform(-0.35, 0.35, size=(batch_size, 1)).astype(dt, copy=False)
    oc_y = rng.uniform(-0.35, 0.35, size=(batch_size, 1)).astype(dt, copy=False)
    cx, cy = corner_xy
    dx_c = cx[None, :] - oc_x
    dy_c = cy[None, :] - oc_y
    r_c = xp.sqrt(dx_c * dx_c + dy_c * dy_c)[:, :, None, None, None]
    phi_coma = xp.arctan2(dy_c, dx_c)[:, :, None, None, None]

    sigma = fwhm / dt(2.354820045)
    sig_a = sigma * xp.sqrt(dt(1.0) + ell)
    sig_b = sigma * xp.sqrt(xp.maximum(dt(1.0) - ell, dt(0.08)))

    sx_off = g_len * streak_t * xp.cos(g_ang)
    sy_off = g_len * streak_t * xp.sin(g_ang)
    x_s = psf_kx - sx_off
    y_s = psf_ky - sy_off

    cos_a = xp.cos(angle)
    sin_a = xp.sin(angle)
    u = cos_a * x_s + sin_a * y_s
    v = -sin_a * x_s + cos_a * y_s

    core = xp.exp(-dt(0.5) * ((u / sig_a) ** 2 + (v / sig_b) ** 2))
    coma_shift = dt(0.85) * sigma * coma * r_c
    xc = x_s - coma_shift * xp.cos(phi_coma)
    yc = y_s - coma_shift * xp.sin(phi_coma)
    sig_c = sigma * (dt(1.35) + dt(0.45) * coma * r_c)
    coma_lobe = xp.exp(-dt(0.5) * (xc * xc + yc * yc) / (sig_c * sig_c))
    coma_weight = dt(0.25) * coma * r_c

    psf = xp.sum((core + coma_weight * coma_lobe) * streak_w, axis=2)
    return psf / xp.maximum(xp.sum(psf, axis=(-2, -1), keepdims=True), dt(1e-12))


def build_radial_coma_corner_psfs(
    batch_size: int,
    fwhm_np: np.ndarray,
    ell_np: np.ndarray,
    coma_np: np.ndarray,
    corner_xy: tuple[Any, Any],
    psf_kx: Any,
    psf_ky: Any,
    rng: Any,
    xp: Any,
    dt: Any,
    *,
    coherent_tilt: bool = False,
) -> Any:
    """Synthesize 4-corner off-axis coma + astigmatism ``(B, 4, K, K)`` PSFs."""
    fwhm = to_backend(fwhm_np, xp, dtype=dt)[:, None, None, None]
    ell = xp.clip(to_backend(ell_np, xp, dtype=dt), dt(0.0), dt(0.84))[:, None, None, None]
    coma = to_backend(coma_np, xp, dtype=dt)[:, None, None, None]

    oc_x = rng.uniform(-0.22, 0.22, size=(batch_size, 1)).astype(dt, copy=False)
    oc_y = rng.uniform(-0.22, 0.22, size=(batch_size, 1)).astype(dt, copy=False)
    cx, cy = corner_xy
    dx_c = cx[None, :] - oc_x
    dy_c = cy[None, :] - oc_y
    phi = xp.arctan2(dy_c, dx_c)[:, :, None, None]
    if coherent_tilt:
        tilt_ang = rng.uniform(0.0, float(np.pi), size=(batch_size, 1, 1, 1)).astype(dt, copy=False)
        theta = tilt_ang + dt(0.15) * xp.sin(phi)
        r_c = xp.ones((batch_size, 4, 1, 1), dtype=dt)
    else:
        theta = phi
        r_c = xp.sqrt(dx_c * dx_c + dy_c * dy_c)[:, :, None, None] / dt(1.41421356)

    sigma = fwhm / dt(2.354820045)
    sig_a = sigma * xp.sqrt(dt(1.0) + ell * r_c)
    sig_b = sigma * xp.sqrt(xp.maximum(dt(1.0) - ell * r_c, dt(0.10)))

    kx = psf_kx[:, :, 0]
    ky = psf_ky[:, :, 0]
    ca = xp.cos(theta)
    sa = xp.sin(theta)
    u = ca * kx + sa * ky
    v = -sa * kx + ca * ky

    core = xp.exp(-dt(0.5) * ((u / sig_a) ** 2 + (v / sig_b) ** 2))
    u_c = u - dt(0.90) * sigma * coma * r_c
    flare = xp.exp(-dt(0.5) * ((u_c / (dt(1.45) * sigma)) ** 2 + (v / (dt(0.65) * sigma)) ** 2))
    psf = core + (dt(0.40) * coma * r_c) * flare
    return psf / xp.maximum(xp.sum(psf, axis=(-2, -1), keepdims=True), dt(1e-12))


def inject_curved_vane_and_rasa_params(
    p_np: dict[str, np.ndarray],
    p_xp: dict[str, Any],
    rng: np.random.Generator,
    batch_size: int,
    xp: Any,
    dt: Any,
    *,
    gate_mask: np.ndarray | None = None,
    rasa_prob: float = 0.15,
    rasa_cable_hi: float = 0.10,
    set_rasa_obstruction: bool = False,
) -> None:
    """Inject curved spider vanes and RASA/HyperStar curved cable routing into optics parameter dicts."""
    base_mask = np.ones((batch_size,), dtype=bool) if gate_mask is None else gate_mask
    curved_sel = base_mask & (rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.20)
    if np.any(curved_sel):
        vc_np = np.where(curved_sel, rng.uniform(-0.22, 0.22, size=(batch_size,)), 0.0).astype(np.float32)
        p_np["vane_curvature"] = vc_np
        p_xp["vane_curvature"] = to_backend(vc_np, xp, dtype=dt)
    rasa_sel = base_mask & (rng.uniform(0.0, 1.0, size=(batch_size,)) < rasa_prob)
    if np.any(rasa_sel):
        cc_np = np.where(rasa_sel, rng.uniform(0.04, rasa_cable_hi, size=(batch_size,)), 0.0).astype(np.float32)
        p_np["curved_cable_frac"] = cc_np
        p_xp["curved_cable_frac"] = to_backend(cc_np, xp, dtype=dt)
        if set_rasa_obstruction:
            if "vane_choice" in p_np:
                p_np["vane_choice"] = np.where(rasa_sel, 0.2, p_np["vane_choice"])
                p_xp["vane_choice"] = to_backend(p_np["vane_choice"], xp, dtype=dt)
            if "obstruction_ratio" in p_np:
                p_np["obstruction_ratio"] = np.where(
                    rasa_sel,
                    np.maximum(p_np["obstruction_ratio"], 0.36),
                    p_np["obstruction_ratio"],
                )
                p_xp["obstruction_ratio"] = to_backend(p_np["obstruction_ratio"], xp, dtype=dt)


def apply_sensor_noise(
    noiseless: Any,
    p: Mapping[str, Any],
    rng: Any,
    xp: Any,
    dt: Any,
    *,
    enable_correlated_noise: bool = True,
    sig_rms_override: Any | None = None,
    v22_structured_noise: bool = False,
    structured_mask: np.ndarray | None = None,
    structured_seed: int = 0,
) -> Any:
    """Apply calibrated Poisson shot, correlated read, banding, and optional CMOS structured noise."""
    b, h, w = noiseless.shape
    snr_db = p["snr_db"][:, None, None]
    read_frac = p["read_noise_frac"][:, None, None]
    band_frac = p["banding_frac"][:, None, None]

    sig_rms = (
        xp.maximum(sig_rms_override, dt(1e-5))
        if sig_rms_override is not None
        else xp.maximum(xp.std(noiseless, axis=(-2, -1), keepdims=True), dt(1e-5))
    )
    target_noise_std = sig_rms * (dt(10.0) ** (-snr_db / dt(20.0)))

    shot_frac = xp.sqrt(xp.maximum(dt(1.0) - read_frac * read_frac - band_frac * band_frac, dt(0.1)))
    norm_denom = xp.sqrt(shot_frac * shot_frac + read_frac * read_frac + band_frac * band_frac)
    shot_std = target_noise_std * (shot_frac / norm_denom)
    read_std = target_noise_std * (read_frac / norm_denom)
    band_std = target_noise_std * (band_frac / norm_denom)

    pos_sig = xp.maximum(noiseless, dt(1e-6))
    mu_source = xp.minimum(pos_sig, dt(2.0)) if sig_rms_override is not None else pos_sig
    mu_sig = xp.maximum(xp.mean(mu_source, axis=(-2, -1), keepdims=True), dt(1e-5))
    gain = mu_sig / xp.maximum(shot_std * shot_std, dt(1e-12))
    lam = pos_sig * gain
    use_exact = lam < dt(500.0)
    gauss_shot = xp.sqrt(lam) * rng.standard_normal((b, h, w)).astype(dt, copy=False)
    exact_lam = xp.where(use_exact, lam, dt(0.0))
    exact_shot = rng.poisson(exact_lam).astype(dt, copy=False) - exact_lam
    shot_noise = xp.where(use_exact, exact_shot, gauss_shot) / gain

    read_noise = read_std * rng.standard_normal((b, h, w)).astype(dt, copy=False)
    if enable_correlated_noise and "corr_noise_strength" in p:
        corr_w = xp.clip(p["corr_noise_strength"], dt(0.0), dt(0.95))[:, None, None]
        rn_y = dt(0.25) * xp.roll(read_noise, -1, axis=-2) + dt(0.5) * read_noise + dt(0.25) * xp.roll(read_noise, 1, axis=-2)
        rn_corr = dt(0.25) * xp.roll(rn_y, -1, axis=-1) + dt(0.5) * rn_y + dt(0.25) * xp.roll(rn_y, 1, axis=-1)
        rn_mix = (dt(1.0) - corr_w) * read_noise + corr_w * rn_corr
        rn_std_now = xp.maximum(xp.std(rn_mix, axis=(-2, -1), keepdims=True), dt(1e-12))
        read_noise = rn_mix * (read_std / rn_std_now)

    row_banding = band_std * rng.standard_normal((b, h, 1)).astype(dt, copy=False)
    noisy = noiseless + shot_noise + read_noise + row_banding

    if not v22_structured_noise:
        return noisy

    s_rng = np.random.default_rng(structured_seed)
    allow = (
        np.asarray(structured_mask, dtype=bool).reshape(b)
        if structured_mask is not None
        else np.ones((b,), dtype=bool)
    )
    if not bool(np.any(allow)):
        return noisy

    p_walk = 0.65 if structured_mask is not None else 0.45
    p_band = 0.65 if structured_mask is not None else 0.40
    p_mot = 0.75 if structured_mask is not None else 0.50
    walk_sel = (allow & (s_rng.uniform(0.0, 1.0, size=(b,)) < p_walk)).astype(np.float32)
    col_sel = (allow & (s_rng.uniform(0.0, 1.0, size=(b,)) < p_band)).astype(np.float32)
    mot_sel = (allow & (s_rng.uniform(0.0, 1.0, size=(b,)) < p_mot)).astype(np.float32)
    if structured_mask is not None:
        none_hit = allow & ((walk_sel + col_sel + mot_sel) < 0.5)
        mot_sel = np.where(none_hit, 1.0, mot_sel).astype(np.float32)

    if float(np.max(walk_sel)) > 0.0:
        walk_amp = to_backend((walk_sel * s_rng.uniform(0.50, 1.40, size=(b,))).astype(np.float32)[:, None, None], xp, dtype=dt)
        base_w = rng.standard_normal((b, h, w)).astype(dt, copy=False)
        n_taps = int(s_rng.integers(7, 15))
        ang = float(s_rng.uniform(0.0, math.pi))
        dy_step, dx_step = math.sin(ang), math.cos(ang)
        streak = xp.zeros_like(base_w)
        for k_tap in range(n_taps):
            streak = streak + xp.roll(xp.roll(base_w, int(round(k_tap * dy_step)), axis=-2), int(round(k_tap * dx_step)), axis=-1)
        streak = streak - xp.mean(streak, axis=(-2, -1), keepdims=True)
        streak_std = xp.maximum(xp.std(streak, axis=(-2, -1), keepdims=True), dt(1e-12))
        noisy = noisy + (streak / streak_std) * (target_noise_std * walk_amp)

    if float(np.max(col_sel)) > 0.0:
        col_amp = to_backend((col_sel * s_rng.uniform(0.50, 1.40, size=(b,))).astype(np.float32)[:, None, None], xp, dtype=dt)
        col_b = rng.standard_normal((b, 1, w)).astype(dt, copy=False)
        col_b = col_b - xp.mean(col_b, axis=-1, keepdims=True)
        row_b2 = rng.standard_normal((b, h, 1)).astype(dt, copy=False)
        row_b2 = row_b2 - xp.mean(row_b2, axis=-2, keepdims=True)
        fpn = dt(0.7) * col_b + dt(0.7) * row_b2
        fpn_std = xp.maximum(xp.std(fpn, axis=(-2, -1), keepdims=True), dt(1e-12))
        noisy = noisy + (fpn / fpn_std) * (target_noise_std * col_amp)

    if float(np.max(mot_sel)) > 0.0:
        mot_amp = to_backend((mot_sel * s_rng.uniform(0.60, 1.60, size=(b,))).astype(np.float32)[:, None, None], xp, dtype=dt)
        sig_mot = to_backend(s_rng.uniform(2.5, 6.5, size=(b,)).astype(np.float32)[:, None, None], xp, dtype=dt)
        ky = xp.fft.fftfreq(h).astype(dt)[:, None]
        kx = xp.fft.rfftfreq(w).astype(dt)[None, :]
        g_filt = xp.exp(-dt(2.0 * math.pi * math.pi) * (sig_mot * sig_mot) * (kx * kx + ky * ky)[None, :, :])
        white_m = rng.standard_normal((b, h, w)).astype(dt, copy=False)
        mottle = xp.fft.irfft2(xp.fft.rfft2(white_m, axes=(-2, -1)) * g_filt, s=(h, w), axes=(-2, -1)).astype(dt, copy=False)
        mottle = mottle - xp.mean(mottle, axis=(-2, -1), keepdims=True)
        mot_std = xp.maximum(xp.std(mottle, axis=(-2, -1), keepdims=True), dt(1e-12))
        noisy = noisy + (mottle / mot_std) * (target_noise_std * mot_amp)

    return noisy
