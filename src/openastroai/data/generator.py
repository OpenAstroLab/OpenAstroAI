"""Online GPU/CPU astrophotography pair generator with CuPy -> DLPack -> PyTorch support."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch

from obscu._common import backend_name, get_array_module, resolve_dtype, to_backend, to_numpy

from openastroai.optics import (
    WaveOpticsPSFConfig,
    WaveOpticsPSFGenerator,
    apply_bright_star_halos,
    apply_long_diffraction_spikes,
)

from .clean_sources import ScientificPatchBank
from .galaxies import ObsCUGalaxyBank
from .priors import sample_degradation_params, sample_optics_params


def _resolve_compute_backend(backend: str) -> str:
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


def _xp_rng(xp: Any, seed: int) -> Any:
    if hasattr(xp.random, "default_rng"):
        return xp.random.default_rng(seed)
    return xp.random.RandomState(seed)


def _scatter_add(xp: Any, target_flat: Any, indices: Any, values: Any) -> None:
    xp.add.at(target_flat, indices, values)


def _to_torch(arr: Any, xp: Any) -> torch.Tensor:
    """Convert CuPy (zero-copy via DLPack) or NumPy array into a contiguous PyTorch Tensor."""
    if backend_name(xp) == "cupy":
        if not arr.flags.c_contiguous:
            arr = xp.ascontiguousarray(arr)
        return torch.from_dlpack(arr)
    arr_np = np.ascontiguousarray(arr)
    return torch.from_numpy(arr_np)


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

    # Half-maximum contour equivalent diameter & Half-Flux Diameter (HFD)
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


@dataclass(frozen=True)
class AstroDegradationConfig:
    """Configuration for online astrophotography pair synthesis."""

    image_size: int = 512
    channels: int = 1
    n_stars_per_image: int = 240
    n_galaxies_per_image: int = 14
    psf_kernel_size: int = 33
    streak_taps: int = 5
    psf_mode: str = "wave_optics"
    pupil_grid_size: int = 64
    pupil_oversampling: float = 1.6
    n_wavelengths: int = 3
    enable_halos: bool = False
    enable_correlated_noise: bool = True
    clean_patch_dir: str | None = None
    clean_patch_mix_prob: float = 0.5
    backend: str = "auto"
    dtype: str = "float32"
    seed: int = 42
    nebula_strength: float = 0.28
    dust_strength: float = 0.25
    galaxy_flux_scale: float = 0.85
    sky_pedestal: float = 0.02
    base_photon_gain: float = 1500.0


class OnlineAstroPairGenerator:
    """Vectorized GPU/CPU online generator of ``(clean, degraded)`` astrophotography pairs."""

    def __init__(
        self,
        config: AstroDegradationConfig | None = None,
        *,
        patch_bank: ScientificPatchBank | None = None,
    ) -> None:
        self.config = config or AstroDegradationConfig()
        cfg = self.config
        if cfg.psf_kernel_size % 2 == 0 or cfg.psf_kernel_size < 7:
            raise ValueError(f"psf_kernel_size must be odd >= 7, got {cfg.psf_kernel_size}")
        if cfg.channels not in (1, 3):
            raise ValueError(f"channels must be 1 or 3, got {cfg.channels}")
        if cfg.psf_mode not in ("wave_optics", "analytic"):
            raise ValueError(f"psf_mode must be 'wave_optics' or 'analytic', got {cfg.psf_mode!r}")

        self.resolved_backend = _resolve_compute_backend(cfg.backend)
        self.xp = get_array_module(self.resolved_backend)
        self.dt = resolve_dtype(cfg.dtype, self.xp)
        self.c_dt = self.xp.complex64 if self.dt == self.xp.float32 else self.xp.complex128
        self.rng = _xp_rng(self.xp, cfg.seed)
        self._param_seed_counter = int(cfg.seed)
        self._psf_buf_cache: dict[tuple[int, ...], Any] = {}
        self._corner_weights: dict[tuple[int, int], Any] = {}
        self._canvas_cache: dict[int, Any] = {}
        self._gal_canvas_cache: dict[int, Any] = {}

        self.wave_optics = (
            WaveOpticsPSFGenerator(
                WaveOpticsPSFConfig(
                    grid_size=cfg.pupil_grid_size,
                    kernel_size=cfg.psf_kernel_size,
                    oversampling=cfg.pupil_oversampling,
                    n_wavelengths=cfg.n_wavelengths,
                    backend=self.resolved_backend,
                    dtype=cfg.dtype,
                )
            )
            if cfg.psf_mode == "wave_optics"
            else None
        )
        if patch_bank is not None:
            self.patch_bank: ScientificPatchBank | None = patch_bank
        elif cfg.clean_patch_dir is not None:
            self.patch_bank = ScientificPatchBank.from_directory(
                cfg.clean_patch_dir,
                preserve_channels=(cfg.channels == 3),
            )
        else:
            self.patch_bank = None

        xp = self.xp
        dt = self.dt
        h = w = int(cfg.image_size)
        k = int(cfg.psf_kernel_size)
        r = k // 2

        # Precompute 2D frequency power-law filter for procedural nebula & dust (1, H, W)
        ky = xp.fft.fftfreq(h).astype(dt)[:, None]
        kx = xp.fft.fftfreq(w).astype(dt)[None, :]
        k_rad = xp.sqrt(kx * kx + ky * ky)
        neb_filter = xp.where(k_rad > 0, (xp.maximum(k_rad, dt(1.0 / max(h, w))) ** dt(-1.65)), dt(0.0))
        neb_filter = neb_filter / xp.maximum(xp.sqrt(xp.mean(neb_filter * neb_filter)), dt(1e-6))
        self._neb_filter = neb_filter[None, :, :]  # (1, H, W)

        # Precompute PSF local grid (1, 1, 1, K, K) and 5-tap Gauss-Legendre streak offsets
        offs = xp.arange(-r, r + 1, dtype=dt)
        ky_grid, kx_grid = xp.meshgrid(offs, offs, indexing="ij")
        self._psf_ky = ky_grid[None, None, None, :, :]
        self._psf_kx = kx_grid[None, None, None, :, :]

        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(cfg.streak_taps)
        self._streak_t = to_backend(0.5 * gl_nodes, xp, dtype=dt).reshape(1, 1, cfg.streak_taps, 1, 1)
        self._streak_w = to_backend(0.5 * gl_weights, xp, dtype=dt).reshape(1, 1, cfg.streak_taps, 1, 1)

        # Corner unit coordinates (4,) for radial coma direction
        self._corner_xy = (
            to_backend([-1.0, 1.0, -1.0, 1.0], xp, dtype=dt),
            to_backend([-1.0, -1.0, 1.0, 1.0], xp, dtype=dt),
        )

        # Build ObsCU mock galaxy truth stamp bank on target backend
        self.galaxy_bank = ObsCUGalaxyBank.build(
            n_bank=64,
            stamp_size=17,
            seed=cfg.seed,
            backend=self.resolved_backend,
            dtype=cfg.dtype,
        )
        sg = self.galaxy_bank.stamp_size
        half_g = sg // 2
        gy, gx = xp.meshgrid(
            xp.arange(-half_g, half_g + 1, dtype=xp.int64),
            xp.arange(-half_g, half_g + 1, dtype=xp.int64),
            indexing="ij",
        )
        self._gal_dy = gy.ravel()
        self._gal_dx = gx.ravel()

        sep_stamp = min(49, max(17, (int(cfg.image_size) - 12) | 1))
        self.starsep_galaxy_bank = ObsCUGalaxyBank.build(
            n_bank=64,
            stamp_size=sep_stamp,
            seed=cfg.seed + 100,
            backend=self.resolved_backend,
            dtype=cfg.dtype,
            resolved_mode=True,
        )
        half_sep = sep_stamp // 2
        gy_sep, gx_sep = xp.meshgrid(
            xp.arange(-half_sep, half_sep + 1, dtype=xp.int64),
            xp.arange(-half_sep, half_sep + 1, dtype=xp.int64),
            indexing="ij",
        )
        self._sep_gal_dy = gy_sep.ravel()
        self._sep_gal_dx = gx_sep.ravel()

    def _sample_params_xp(
        self,
        batch_size: int,
        params: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        xp = self.xp
        dt = self.dt
        if params is None:
            self._param_seed_counter += 1
            if self.config.psf_mode == "wave_optics":
                raw_np = sample_optics_params(batch_size, seed=self._param_seed_counter, method="lhs")
            else:
                raw_np = sample_degradation_params(batch_size, seed=self._param_seed_counter, method="lhs")
        else:
            raw_np = {
                k: np.broadcast_to(np.asarray(to_numpy(v), dtype=np.float64), (batch_size,)).copy()
                for k, v in params.items()
            }
        xp_dict = {k: to_backend(v, xp, dtype=dt) for k, v in raw_np.items()}
        return xp_dict, raw_np

    def _render_rgb_stars_layer(
        self,
        batch_size: int,
        n_stars: int,
        *,
        raw_base: float = 0.45,
        soft_knee: float = 28.0,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        """Render 3-channel ``(B, 3, H, W)`` stars with realistic OBAFGKM Planck & SHO RGB colors."""
        xp = self.xp
        dt = self.dt
        h = w = int(self.config.image_size)
        if n_stars <= 0:
            return (
                xp.zeros((batch_size, 3, h, w), dtype=dt),
                np.empty((batch_size, 0, 2), dtype=np.float64),
                np.empty((batch_size, 0), dtype=np.float64),
            )

        sx = self.rng.uniform(4.0, float(w - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        sy = self.rng.uniform(4.0, float(h - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        u_lum = self.rng.uniform(0.015, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
        raw_flux = dt(raw_base) * (u_lum ** dt(-1.25))
        flux = dt(soft_knee) * xp.tanh(raw_flux / dt(soft_knee))

        # Planck blackbody star color locus (hot blue O/B -> solar G -> deep red K/M) + 45% extreme/SHO colors
        t_col = self.rng.uniform(0.0, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
        r_bb = dt(0.40) + dt(1.25) * t_col
        g_bb = dt(0.85) + dt(0.30) * (dt(1.0) - xp.abs(dt(2.0) * t_col - dt(1.0)))
        b_bb = dt(1.65) - dt(1.30) * t_col
        sho_mask = self.rng.uniform(0.0, 1.0, size=(batch_size, n_stars)) < dt(0.45)
        r_w = xp.where(sho_mask, self.rng.uniform(0.30, 1.80, size=(batch_size, n_stars)).astype(dt), r_bb)
        g_w = xp.where(sho_mask, self.rng.uniform(0.30, 1.80, size=(batch_size, n_stars)).astype(dt), g_bb)
        b_w = xp.where(sho_mask, self.rng.uniform(0.30, 1.80, size=(batch_size, n_stars)).astype(dt), b_bb)
        col_weights = (r_w, g_w, b_w)

        ix = xp.floor(sx).astype(xp.int64)
        iy = xp.floor(sy).astype(xp.int64)
        fx = sx - ix.astype(dt)
        fy = sy - iy.astype(dt)
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]
        base_idx = batch_offsets + iy * w + ix

        ch_layers = []
        for cw in col_weights:
            cf = flux * cw
            flat = xp.zeros((batch_size * h * w,), dtype=dt)
            _scatter_add(xp, flat, base_idx.ravel(), (cf * (dt(1.0) - fx) * (dt(1.0) - fy)).ravel())
            _scatter_add(xp, flat, (base_idx + 1).ravel(), (cf * fx * (dt(1.0) - fy)).ravel())
            _scatter_add(xp, flat, (base_idx + w).ravel(), (cf * (dt(1.0) - fx) * fy).ravel())
            _scatter_add(xp, flat, (base_idx + w + 1).ravel(), (cf * fx * fy).ravel())
            ch_layers.append(flat.reshape(batch_size, h, w))

        stars_rgb = xp.stack(ch_layers, axis=1)
        coords_np = np.stack([to_numpy(sy), to_numpy(sx)], axis=-1).astype(np.float64)
        flux_np = to_numpy(flux).astype(np.float64)
        return stars_rgb, coords_np, flux_np

    def _sample_bg_struct(
        self,
        nebula: Any,
        batch_size: int,
        *,
        gate_mask: Any | None = None,
    ) -> tuple[Any, Any | None]:
        """Mix optional clean real-sky patches into ``nebula``, preserving 3-band RGB color when present."""
        xp = self.xp
        dt = self.dt
        cfg = self.config
        if self.patch_bank is None:
            return nebula, None
        self._param_seed_counter += 1
        patches = self.patch_bank.sample_batch(
            batch_size,
            cfg.image_size,
            seed=self._param_seed_counter,
            xp=xp,
            dtype=cfg.dtype,
        )
        use_patch = self.rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < dt(cfg.clean_patch_mix_prob)
        if gate_mask is not None:
            use_patch = use_patch & gate_mask
        if patches.ndim == 4:
            neb_rgb = xp.stack([nebula, nebula, nebula], axis=1)
            bg_rgb = xp.where(use_patch[:, None, :, :], patches * dt(cfg.nebula_strength * 1.6), neb_rgb)
            return xp.mean(bg_rgb, axis=1), bg_rgb
        return xp.where(use_patch, patches * dt(cfg.nebula_strength * 1.6), nebula), None

    def _apply_chromatic_defocus_2d(self, img_bhw: Any, alpha_b: Any) -> Any:
        """Apply gentle separable 3-tap blur simulating mild per-band chromatic defocus (alpha in [0, 0.14])."""
        xp = self.xp
        dt = self.dt
        a = xp.clip(alpha_b, dt(0.0), dt(0.14))[:, None, None]
        w_c = dt(1.0) - dt(2.0) * a
        px = xp.pad(img_bhw, ((0, 0), (0, 0), (1, 1)), mode="edge")
        h_out = a * px[:, :, :-2] + w_c * px[:, :, 1:-1] + a * px[:, :, 2:]
        py = xp.pad(h_out, ((0, 0), (1, 1), (0, 0)), mode="edge")
        return a * py[:, :-2, :] + w_c * py[:, 1:-1, :] + a * py[:, 2:, :]

    def _sample_rgb_channel_regime(
        self,
        rng: np.random.Generator,
        batch_size: int,
        *,
        ped_indep_range: tuple[float, float] = (0.02, 0.11),
    ) -> tuple[Any, Any]:
        """Sample realistic linked-normalized (65%) vs independent-normalized (35%) RGB pedestals & channel gains."""
        xp = self.xp
        dt = self.dt
        is_linked = rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.65
        ped_np = np.empty((batch_size, 3, 1, 1), dtype=np.float32)
        gain_np = np.ones((batch_size, 3, 1, 1), dtype=np.float32)
        for i in range(batch_size):
            if is_linked[i]:
                shared_ped = float(rng.uniform(0.035, 0.065))
                ped_np[i, :, 0, 0] = shared_ped
                g_vals = np.array([1.0, float(rng.uniform(0.35, 1.0)), float(rng.uniform(0.20, 0.85))], dtype=np.float32)
                rng.shuffle(g_vals)
                gain_np[i, :, 0, 0] = g_vals
            else:
                ped_np[i, :, 0, 0] = rng.uniform(ped_indep_range[0], ped_indep_range[1], size=(3,)).astype(np.float32)
                gain_np[i, :, 0, 0] = rng.uniform(0.75, 1.15, size=(3,)).astype(np.float32)
        return to_backend(ped_np, xp, dtype=dt), to_backend(gain_np, xp, dtype=dt)

    def _shift_subpixel_2d(self, img_bhw: Any, dy_b: Any, dx_b: Any) -> Any:
        """Apply smooth sub-pixel shift ``(|dy|, |dx| <= 0.8 px)`` via bilinear interpolation on ``xp``."""
        xp = self.xp
        dt = self.dt
        # Split into 4-neighbor bilinear weights (works for |shift| < 1 px with zero boundary wrap)
        sy = xp.clip(dy_b, dt(-0.8), dt(0.8))[:, None, None]
        sx = xp.clip(dx_b, dt(-0.8), dt(0.8))[:, None, None]
        padded = xp.pad(img_bhw, ((0, 0), (1, 1), (1, 1)), mode="edge")
        h, w = img_bhw.shape[-2], img_bhw.shape[-1]
        c00 = padded[:, 1 : h + 1, 1 : w + 1]
        cy_n = xp.where(sy >= dt(0.0), padded[:, 0:h, 1 : w + 1], padded[:, 2 : h + 2, 1 : w + 1])
        cx_n = xp.where(sx >= dt(0.0), padded[:, 1 : h + 1, 0:w], padded[:, 1 : h + 1, 2 : w + 2])
        ay = xp.abs(sy)
        ax = xp.abs(sx)
        return ((dt(1.0) - ay) * (dt(1.0) - ax) * c00 + ay * (dt(1.0) - ax) * cy_n + (dt(1.0) - ay) * ax * cx_n + ay * ax * dt(0.5) * (cy_n + cx_n)).astype(dt, copy=False)

    def _build_psf_prior_map(
        self,
        corner_psfs: Any,
        h: int,
        w: int,
        *,
        add_noise: bool = True,
    ) -> Any:
        """Compute smooth 2D ``(B, 3, H, W)`` spatial PSF prior map ``[fwhm_px/8, e1, e2]``."""
        xp = self.xp
        dt = self.dt
        b = int(corner_psfs.shape[0])
        k2 = self._psf_kx[:, :, 0] ** 2 + self._psf_ky[:, :, 0] ** 2
        w_gauss = xp.exp(-dt(0.5 / (4.5 * 4.5)) * k2)
        pw = corner_psfs * w_gauss
        pw_sum = xp.maximum(xp.sum(pw, axis=(-2, -1), keepdims=True), dt(1e-12))
        cx = xp.sum(pw * self._psf_kx[:, :, 0], axis=(-2, -1), keepdims=True) / pw_sum
        cy = xp.sum(pw * self._psf_ky[:, :, 0], axis=(-2, -1), keepdims=True) / pw_sum
        dx = self._psf_kx[:, :, 0] - cx
        dy = self._psf_ky[:, :, 0] - cy
        ixx = xp.sum(pw * dx * dx, axis=(-2, -1)) / pw_sum[:, :, 0, 0]
        iyy = xp.sum(pw * dy * dy, axis=(-2, -1)) / pw_sum[:, :, 0, 0]
        ixy = xp.sum(pw * dx * dy, axis=(-2, -1)) / pw_sum[:, :, 0, 0]
        denom = xp.maximum(ixx + iyy, dt(1e-9))
        e1_c = xp.clip((ixx - iyy) / denom, dt(-0.85), dt(0.85))
        e2_c = xp.clip((dt(2.0) * ixy) / denom, dt(-0.85), dt(0.85))
        sig_obs2 = dt(0.5) * denom
        sig_w2 = dt(4.5 * 4.5)
        var_true = (sig_obs2 * sig_w2) / xp.maximum(sig_w2 - sig_obs2, dt(0.05) * sig_w2)
        fwhm_c = xp.clip(dt(2.354820045) * xp.sqrt(xp.maximum(var_true, dt(1e-6))), dt(0.8), dt(12.0))

        if add_noise:
            fwhm_c = xp.clip(fwhm_c * (dt(1.0) + dt(0.04) * self.rng.standard_normal((b, 4)).astype(dt)), dt(0.8), dt(12.0))
            e1_c = xp.clip(e1_c + dt(0.025) * self.rng.standard_normal((b, 4)).astype(dt), dt(-0.85), dt(0.85))
            e2_c = xp.clip(e2_c + dt(0.025) * self.rng.standard_normal((b, 4)).astype(dt), dt(-0.85), dt(0.85))

        weights = self._corner_weights.get((h, w))
        if weights is None:
            y_g = xp.linspace(0.0, 1.0, h, dtype=dt)[:, None]
            x_g = xp.linspace(0.0, 1.0, w, dtype=dt)[None, :]
            weights = xp.stack([(1 - y_g) * (1 - x_g), (1 - y_g) * x_g, y_g * (1 - x_g), y_g * x_g])
            self._corner_weights[h, w] = weights
        cw = weights[None, :, :, :]  # (1, 4, H, W)
        f_map = xp.sum((fwhm_c / dt(8.0))[:, :, None, None] * cw, axis=1)
        e1_map = xp.sum(e1_c[:, :, None, None] * cw, axis=1)
        e2_map = xp.sum(e2_c[:, :, None, None] * cw, axis=1)
        return xp.stack([xp.clip(f_map, dt(0.0), dt(1.5)), e1_map, e2_map], axis=1).astype(dt, copy=False)

    def _render_stars_layer(
        self,
        batch_size: int,
        n_stars: int,
        *,
        canvas_cache: dict[int, Any] | None = None,
        raw_base: float = 0.08,
        soft_knee: float = 18.0,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        h = w = int(cfg.image_size)
        cache = self._canvas_cache if canvas_cache is None else canvas_cache

        canvas_flat = cache.get(batch_size)
        if canvas_flat is None:
            canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
            cache[batch_size] = canvas_flat
        else:
            canvas_flat.fill(dt(0.0))
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]

        if n_stars <= 0:
            return (
                canvas_flat.reshape(batch_size, h, w),
                np.empty((batch_size, 0, 2), dtype=np.float64),
                np.empty((batch_size, 0), dtype=np.float64),
            )

        sx = self.rng.uniform(4.0, float(w - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        sy = self.rng.uniform(4.0, float(h - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        u_lum = self.rng.uniform(0.015, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
        raw_flux = dt(raw_base) * (u_lum ** dt(-1.25))
        flux = dt(soft_knee) * xp.tanh(raw_flux / dt(soft_knee))

        ix = xp.floor(sx).astype(xp.int64)
        iy = xp.floor(sy).astype(xp.int64)
        fx = sx - ix.astype(dt)
        fy = sy - iy.astype(dt)

        base_idx = batch_offsets + iy * w + ix
        _scatter_add(xp, canvas_flat, base_idx.ravel(), (flux * (1.0 - fx) * (1.0 - fy)).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + 1).ravel(), (flux * fx * (1.0 - fy)).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + w).ravel(), (flux * (1.0 - fx) * fy).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + w + 1).ravel(), (flux * fx * fy).ravel())

        coords_np = np.stack([to_numpy(sy), to_numpy(sx)], axis=-1).astype(np.float64)
        flux_np = np.asarray(to_numpy(flux), dtype=np.float64)
        return canvas_flat.reshape(batch_size, h, w), coords_np, flux_np

    def _render_galaxies_layer(
        self,
        batch_size: int,
        n_gal: int,
        *,
        canvas_cache: dict[int, Any] | None = None,
        bank: ObsCUGalaxyBank | None = None,
        gal_dy: Any | None = None,
        gal_dx: Any | None = None,
    ) -> tuple[Any, np.ndarray]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        cache = self._gal_canvas_cache if canvas_cache is None else canvas_cache
        h = w = int(cfg.image_size)
        gal_bank = self.galaxy_bank if bank is None else bank
        dy = self._gal_dy if gal_dy is None else gal_dy
        dx = self._gal_dx if gal_dx is None else gal_dx

        canvas_flat = cache.get(batch_size)
        if canvas_flat is None:
            canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
            cache[batch_size] = canvas_flat
        else:
            canvas_flat.fill(dt(0.0))
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]

        if n_gal <= 0:
            return canvas_flat.reshape(batch_size, h, w), np.empty((batch_size, 0, 2), dtype=np.float64)

        sg = gal_bank.stamp_size
        half_g = sg // 2
        n_bank = int(gal_bank.stamps.shape[0])

        bank_idx = self.rng.integers(0, n_bank, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        gx = self.rng.integers(half_g + 4, w - half_g - 4, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        gy = self.rng.integers(half_g + 4, h - half_g - 4, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        scale = (
            self.rng.uniform(0.5, 1.8, size=(batch_size, n_gal)).astype(dt, copy=False)
            * dt(cfg.galaxy_flux_scale)
        )

        stamps = gal_bank.stamps[bank_idx].reshape(batch_size, n_gal, sg * sg)
        stamps = stamps * scale[:, :, None]
        pix_idx = (
            batch_offsets[:, :, None]
            + (gy[:, :, None] + dy[None, None, :]) * w
            + (gx[:, :, None] + dx[None, None, :])
        )
        _scatter_add(xp, canvas_flat, pix_idx.ravel(), stamps.ravel())
        coords_np = np.stack([to_numpy(gy), to_numpy(gx)], axis=-1).astype(np.float64)
        return canvas_flat.reshape(batch_size, h, w), coords_np

    def _render_stars_and_galaxies(self, batch_size: int) -> Any:
        cfg = self.config
        stars_2d, _, _ = self._render_stars_layer(batch_size, int(cfg.n_stars_per_image))
        gal_2d, _ = self._render_galaxies_layer(batch_size, int(cfg.n_galaxies_per_image))
        return stars_2d + gal_2d

    def _render_nebula_and_dust(self, batch_size: int) -> tuple[Any, Any]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        h = w = int(cfg.image_size)

        # Single complex IFFT yields two independent 2D fractional Brownian fields (real=nebula, imag=dust)
        re_n = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False)
        im_n = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False)
        spec = xp.empty((batch_size, h, w), dtype=self.c_dt)
        spec.real = re_n * self._neb_filter
        spec.imag = im_n * self._neb_filter
        spatial = xp.fft.ifft2(spec)

        neb_raw = spatial.real
        dust_raw = spatial.imag

        neb_std = xp.maximum(xp.std(neb_raw, axis=(-2, -1), keepdims=True), dt(1e-6))
        neb = xp.maximum(neb_raw / neb_std + dt(0.35), dt(0.0)) * dt(cfg.nebula_strength)

        dust_std = xp.maximum(xp.std(dust_raw, axis=(-2, -1), keepdims=True), dt(1e-6))
        dust_tau = xp.maximum(dust_raw / dust_std - dt(0.25), dt(0.0)) * dt(cfg.dust_strength)
        transmission = xp.exp(-dust_tau)
        return neb, transmission

    def _build_corner_psfs(self, batch_size: int, p: Mapping[str, Any]) -> Any:
        xp = self.xp
        dt = self.dt

        # p[*] has shape (B,)
        fwhm = p["fwhm_px"][:, None, None, None, None]
        ell = xp.clip(p["ellipticity"], dt(0.0), dt(0.85))[:, None, None, None, None]
        angle = p["psf_angle_rad"][:, None, None, None, None]
        coma = p["coma_strength"][:, None, None, None, None]
        g_len = p["guide_len_px"][:, None, None, None, None]
        g_ang = p["guide_angle_rad"][:, None, None, None, None]

        # Randomized optical center per image in [-0.35, 0.35]
        oc_x = self.rng.uniform(-0.35, 0.35, size=(batch_size, 1)).astype(dt, copy=False)
        oc_y = self.rng.uniform(-0.35, 0.35, size=(batch_size, 1)).astype(dt, copy=False)
        cx, cy = self._corner_xy
        dx_c = cx[None, :] - oc_x  # (B, 4)
        dy_c = cy[None, :] - oc_y
        r_c = xp.sqrt(dx_c * dx_c + dy_c * dy_c)[:, :, None, None, None]
        phi_coma = xp.arctan2(dy_c, dx_c)[:, :, None, None, None]

        sigma = fwhm / dt(2.354820045)
        sig_a = sigma * xp.sqrt(dt(1.0) + ell)
        sig_b = sigma * xp.sqrt(xp.maximum(dt(1.0) - ell, dt(0.08)))

        # Streak quadrature coordinates (B, 4, T, K, K)
        sx_off = g_len * self._streak_t * xp.cos(g_ang)
        sy_off = g_len * self._streak_t * xp.sin(g_ang)
        x_s = self._psf_kx - sx_off
        y_s = self._psf_ky - sy_off

        cos_a = xp.cos(angle)
        sin_a = xp.sin(angle)
        u = cos_a * x_s + sin_a * y_s
        v = -sin_a * x_s + cos_a * y_s

        core = xp.exp(-dt(0.5) * ((u / sig_a) ** 2 + (v / sig_b) ** 2))

        # Radial coma flare shifted outward along phi_coma
        coma_shift = dt(0.85) * sigma * coma * r_c
        xc = x_s - coma_shift * xp.cos(phi_coma)
        yc = y_s - coma_shift * xp.sin(phi_coma)
        sig_c = sigma * (dt(1.35) + dt(0.45) * coma * r_c)
        coma_lobe = xp.exp(-dt(0.5) * (xc * xc + yc * yc) / (sig_c * sig_c))
        coma_weight = dt(0.25) * coma * r_c

        psf_taps = core + coma_weight * coma_lobe
        psf = xp.sum(psf_taps * self._streak_w, axis=2)  # (B, 4, K, K)
        psf = psf / xp.maximum(xp.sum(psf, axis=(-2, -1), keepdims=True), dt(1e-12))
        return psf

    def _convolve_spatially_varying(self, clean: Any, corner_psfs: Any, *, pad_mode: str = "zero") -> Any:
        xp = self.xp
        h, w = clean.shape[-2:]
        # Blend at source coordinates. Extend the weighted layers together so
        # padding never moves the four reference points inside the detector.
        weights = self._corner_weights.get((h, w))
        if weights is None:
            y = xp.linspace(0.0, 1.0, h, dtype=self.dt)[:, None]
            x = xp.linspace(0.0, 1.0, w, dtype=self.dt)[None, :]
            weights = xp.stack([(1 - y) * (1 - x), (1 - y) * x, y * (1 - x), y * x])
            self._corner_weights[h, w] = weights
        return self._fft_convolve(clean[:, None] * weights, corner_psfs, pad_mode)

    def _convolve_isotropic(self, clean: Any, kernels_bkk: Any, *, pad_mode: str = "zero") -> Any:
        return self._fft_convolve(clean, kernels_bkk, pad_mode)

    def _fft_convolve(self, layers: Any, kernels: Any, pad_mode: str) -> Any:
        """Convolve a batch, summing optional corner layers before the inverse FFT."""
        if pad_mode not in ("zero", "edge", "reflect"):
            raise ValueError(f"Unsupported pad_mode {pad_mode!r}")
        xp = self.xp
        h, w = layers.shape[-2:]
        r = kernels.shape[-1] // 2
        padded_hw = (h + 2 * r, w + 2 * r)
        widths = ((0, 0),) * (layers.ndim - 2) + ((r, r), (r, r))
        padded = xp.pad(layers, widths, mode="constant" if pad_mode == "zero" else pad_mode)

        # Place the PSF center at FFT origin. Only the kernel footprint changes
        # between calls with the same shape and radius.
        shape = (*kernels.shape[:-2], *padded_hw)
        key = (*shape, r)
        buf = self._psf_buf_cache.get(key)
        if buf is None:
            buf = xp.zeros(shape, dtype=self.dt)
            self._psf_buf_cache[key] = buf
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
        return out[..., r : r + h, r : r + w].astype(self.dt, copy=False)

    def _apply_sensor_noise(
        self,
        noiseless: Any,
        p: Mapping[str, Any],
        *,
        sig_rms_override: Any | None = None,
        v22_structured_noise: bool = False,
        structured_mask: np.ndarray | None = None,
    ) -> Any:
        xp = self.xp
        dt = self.dt
        b, h, w = noiseless.shape

        snr_db = p["snr_db"][:, None, None]
        read_frac = p["read_noise_frac"][:, None, None]
        band_frac = p["banding_frac"][:, None, None]

        if sig_rms_override is not None:
            sig_rms = xp.maximum(sig_rms_override, dt(1e-5))
        else:
            sig_rms = xp.maximum(xp.std(noiseless, axis=(-2, -1), keepdims=True), dt(1e-5))
        target_noise_std = sig_rms * (dt(10.0) ** (-snr_db / dt(20.0)))

        shot_frac = xp.sqrt(xp.maximum(dt(1.0) - read_frac * read_frac - band_frac * band_frac, dt(0.1)))
        norm_denom = xp.sqrt(shot_frac * shot_frac + read_frac * read_frac + band_frac * band_frac)
        shot_std = target_noise_std * (shot_frac / norm_denom)
        read_std = target_noise_std * (read_frac / norm_denom)
        band_std = target_noise_std * (band_frac / norm_denom)

        # Calibrated Poisson shot noise (exact Poisson for low-photon counts, CLT normal for large lambda)
        pos_sig = xp.maximum(noiseless, dt(1e-6))
        mu_source = xp.minimum(pos_sig, dt(2.0)) if sig_rms_override is not None else pos_sig
        mu_sig = xp.maximum(xp.mean(mu_source, axis=(-2, -1), keepdims=True), dt(1e-5))
        gain = mu_sig / xp.maximum(shot_std * shot_std, dt(1e-12))
        lam = pos_sig * gain
        use_exact = lam < dt(500.0)
        gauss_shot = xp.sqrt(lam) * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
        # Zero-rate placeholders keep the Poisson sampler away from bright
        # cores without a host synchronization or a variable-size GPU gather.
        exact_lam = xp.where(use_exact, lam, dt(0.0))
        exact_shot = self.rng.poisson(exact_lam).astype(dt, copy=False) - exact_lam
        shot_noise = xp.where(use_exact, exact_shot, gauss_shot) / gain

        read_noise = read_std * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
        if self.config.enable_correlated_noise and "corr_noise_strength" in p:
            corr_w = xp.clip(p["corr_noise_strength"], dt(0.0), dt(0.95))[:, None, None]
            # Separable 3-tap drizzle/interpolation correlation kernel along Y and X
            rn_y = dt(0.25) * xp.roll(read_noise, -1, axis=-2) + dt(0.5) * read_noise + dt(0.25) * xp.roll(read_noise, 1, axis=-2)
            rn_corr = dt(0.25) * xp.roll(rn_y, -1, axis=-1) + dt(0.5) * rn_y + dt(0.25) * xp.roll(rn_y, 1, axis=-1)
            rn_mix = (dt(1.0) - corr_w) * read_noise + corr_w * rn_corr
            rn_std_now = xp.maximum(xp.std(rn_mix, axis=(-2, -1), keepdims=True), dt(1e-12))
            read_noise = rn_mix * (read_std / rn_std_now)

        row_banding = band_std * self.rng.standard_normal((b, h, 1)).astype(dt, copy=False)
        noisy = noiseless + shot_noise + read_noise + row_banding

        if v22_structured_noise:
            # v2.2/v3.0 CMOS structured noise: diagonal walking noise, col/row banding, and low-freq mottle
            s_rng = np.random.default_rng(self._param_seed_counter + 22101)
            self._param_seed_counter += 1
            allow = (
                np.asarray(structured_mask, dtype=bool).reshape(b)
                if structured_mask is not None
                else np.ones((b,), dtype=bool)
            )
            if bool(np.any(allow)):
                # 1) Diagonal walking noise (un-dithered sub-frame drift streaks)
                p_walk = 0.65 if structured_mask is not None else 0.45
                walk_sel = (allow & (s_rng.uniform(0.0, 1.0, size=(b,)) < p_walk)).astype(np.float32)
                # 2) Column + extra row fixed-pattern banding
                p_band = 0.65 if structured_mask is not None else 0.40
                col_sel = (allow & (s_rng.uniform(0.0, 1.0, size=(b,)) < p_band)).astype(np.float32)
                # 3) Multi-scale low-frequency sky/chroma mottle (sigma = 2.5..6.5 px)
                p_mot = 0.75 if structured_mask is not None else 0.50
                mot_sel = (allow & (s_rng.uniform(0.0, 1.0, size=(b,)) < p_mot)).astype(np.float32)
                if structured_mask is not None:
                    # Guarantee every enabled structured frame carries at least one structured artifact
                    none_hit = allow & ((walk_sel + col_sel + mot_sel) < 0.5)
                    mot_sel = np.where(none_hit, 1.0, mot_sel).astype(np.float32)

                if float(np.max(walk_sel)) > 0.0:
                    walk_amp = to_backend(
                        (walk_sel * s_rng.uniform(0.50, 1.40, size=(b,))).astype(np.float32)[:, None, None],
                        xp,
                        dtype=dt,
                    )
                    base_w = self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
                    n_taps = int(s_rng.integers(7, 15))
                    ang = float(s_rng.uniform(0.0, math.pi))
                    dy_step = math.sin(ang)
                    dx_step = math.cos(ang)
                    streak = xp.zeros_like(base_w)
                    for k_tap in range(n_taps):
                        sy_i = int(round(k_tap * dy_step))
                        sx_i = int(round(k_tap * dx_step))
                        streak = streak + xp.roll(xp.roll(base_w, sy_i, axis=-2), sx_i, axis=-1)
                    streak = streak - xp.mean(streak, axis=(-2, -1), keepdims=True)
                    streak_std = xp.maximum(xp.std(streak, axis=(-2, -1), keepdims=True), dt(1e-12))
                    noisy = noisy + (streak / streak_std) * (target_noise_std * walk_amp)

                if float(np.max(col_sel)) > 0.0:
                    col_amp = to_backend(
                        (col_sel * s_rng.uniform(0.50, 1.40, size=(b,))).astype(np.float32)[:, None, None],
                        xp,
                        dtype=dt,
                    )
                    col_b = self.rng.standard_normal((b, 1, w)).astype(dt, copy=False)
                    col_b = col_b - xp.mean(col_b, axis=-1, keepdims=True)
                    row_b2 = self.rng.standard_normal((b, h, 1)).astype(dt, copy=False)
                    row_b2 = row_b2 - xp.mean(row_b2, axis=-2, keepdims=True)
                    fpn = dt(0.7) * col_b + dt(0.7) * row_b2
                    fpn_std = xp.maximum(xp.std(fpn, axis=(-2, -1), keepdims=True), dt(1e-12))
                    noisy = noisy + (fpn / fpn_std) * (target_noise_std * col_amp)

                if float(np.max(mot_sel)) > 0.0:
                    mot_amp = to_backend(
                        (mot_sel * s_rng.uniform(0.60, 1.60, size=(b,))).astype(np.float32)[:, None, None],
                        xp,
                        dtype=dt,
                    )
                    sig_mot = to_backend(
                        s_rng.uniform(2.5, 6.5, size=(b,)).astype(np.float32)[:, None, None],
                        xp,
                        dtype=dt,
                    )
                    ky = xp.fft.fftfreq(h).astype(dt)[:, None]
                    kx = xp.fft.rfftfreq(w).astype(dt)[None, :]
                    k2 = (kx * kx + ky * ky)[None, :, :]
                    g_filt = xp.exp(-dt(2.0 * math.pi * math.pi) * (sig_mot * sig_mot) * k2)
                    white_m = self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
                    mottle = xp.fft.irfft2(xp.fft.rfft2(white_m, axes=(-2, -1)) * g_filt, s=(h, w), axes=(-2, -1)).astype(dt, copy=False)
                    mottle = mottle - xp.mean(mottle, axis=(-2, -1), keepdims=True)
                    mot_std = xp.maximum(xp.std(mottle, axis=(-2, -1), keepdims=True), dt(1e-12))
                    noisy = noisy + (mottle / mot_std) * (target_noise_std * mot_amp)

        return noisy

    def generate_batch(
        self,
        batch_size: int,
        *,
        params: Mapping[str, Any] | None = None,
        return_psf: bool = False,
        return_noiseless: bool = False,
        v11_augment: bool = False,
        v22_augment: bool = False,
        structured_prob: float | None = None,
    ) -> dict[str, Any]:
        """Generate a batch of ``(clean, degraded)`` PyTorch tensors on GPU (via DLPack) or CPU."""
        if v22_augment:
            v11_augment = True
        xp = self.xp
        dt = self.dt
        cfg = self.config

        p_xp, p_np = self._sample_params_xp(batch_size, params)
        v11_rng = np.random.default_rng(self._param_seed_counter + 3101) if v11_augment else None
        v11_pinpoint_np = (
            (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.40) if v11_rng is not None else None
        )
        if v11_pinpoint_np is not None and "seeing_fwhm_px" in p_np:
            sharp_seeing = v11_rng.uniform(0.95, 2.0, size=(batch_size,))  # type: ignore[union-attr]
            p_np["seeing_fwhm_px"] = np.where(v11_pinpoint_np, sharp_seeing, p_np["seeing_fwhm_px"])
            p_xp["seeing_fwhm_px"] = to_backend(p_np["seeing_fwhm_px"], xp, dtype=dt)

        point_sources = self._render_stars_and_galaxies(batch_size)
        if v11_pinpoint_np is not None:
            # Add faint sharp pinpoint stars so high-detail denoising preserves 1-2px stellar cores
            stars_pin, _, _ = self._render_stars_layer(
                batch_size,
                max(32, int(cfg.n_stars_per_image // 2)),
                raw_base=0.14,
                soft_knee=4.0,
            )
            pin_mask = to_backend(v11_pinpoint_np.astype(np.float32)[:, None, None], xp, dtype=dt)
            point_sources = point_sources + stars_pin * pin_mask

        if cfg.enable_halos and "halo_strength" in p_xp:
            point_sources = apply_bright_star_halos(
                point_sources,
                p_xp["halo_strength"],
                p_xp.get("halo_radius_px", dt(16.0)),
                xp=xp,
                dtype=cfg.dtype,
            )

        nebula, transmission = self._render_nebula_and_dust(batch_size)
        if v11_pinpoint_np is not None:
            dust_boost_np = np.where(
                v11_pinpoint_np,
                v11_rng.uniform(1.15, 1.85, size=(batch_size,)),  # type: ignore[union-attr]
                1.0,
            ).astype(np.float32)
            dust_boost_xp = to_backend(dust_boost_np[:, None, None], xp, dtype=dt)
            transmission = transmission ** dust_boost_xp

        bg_struct, _ = self._sample_bg_struct(nebula, batch_size)

        clean_2d = (point_sources + bg_struct) * transmission + dt(cfg.sky_pedestal)

        if self.wave_optics is not None:
            corner_psfs = self.wave_optics.generate_corner_psfs(batch_size, p_xp, self.rng)
        else:
            corner_psfs = self._build_corner_psfs(batch_size, p_xp)
        noiseless_2d = self._convolve_spatially_varying(clean_2d, corner_psfs, pad_mode="edge")
        # Boundary extension and cropping can change the integrated light.
        # Match exposures for the paired frames, leaving individual PSFs alone.
        flux_in = xp.sum(clean_2d, axis=(-2, -1), keepdims=True)
        flux_out = xp.sum(noiseless_2d, axis=(-2, -1), keepdims=True)
        noiseless_2d *= flux_in / xp.maximum(flux_out, dt(1e-12))
        struct_mask_np: np.ndarray | None = None
        if v22_augment and structured_prob is not None:
            sp_rng = np.random.default_rng(self._param_seed_counter + 22199)
            self._param_seed_counter += 1
            struct_mask_np = sp_rng.uniform(0.0, 1.0, size=(batch_size,)) < float(structured_prob)
        degraded_2d = self._apply_sensor_noise(
            noiseless_2d,
            p_xp,
            v22_structured_noise=v22_augment,
            structured_mask=struct_mask_np,
        )

        if cfg.channels == 1:
            clean_out = clean_2d[:, None, :, :]
            degraded_out = degraded_2d[:, None, :, :]
            noiseless_out = noiseless_2d[:, None, :, :]
        else:
            clean_out = xp.repeat(clean_2d[:, None, :, :], cfg.channels, axis=1)
            degraded_out = xp.repeat(degraded_2d[:, None, :, :], cfg.channels, axis=1)
            noiseless_out = xp.repeat(noiseless_2d[:, None, :, :], cfg.channels, axis=1)

        result: dict[str, Any] = {
            "clean": _to_torch(clean_out, xp),
            "degraded": _to_torch(degraded_out, xp),
            "params": p_np,
        }
        if struct_mask_np is not None:
            result["has_structured"] = torch.from_numpy(struct_mask_np.astype(bool))
        if return_psf:
            result["psf_kernels"] = corner_psfs
        if return_noiseless:
            result["degraded_noiseless"] = _to_torch(noiseless_out, xp)
        return result

    def generate_starsep_batch(
        self,
        batch_size: int,
        *,
        params: Mapping[str, Any] | None = None,
        snr_range: tuple[float, float] = (12.0, 40.0),
        n_stars_override: int | None = None,
        n_galaxies_override: int | None = None,
        v11_augment: bool = False,
        v22_augment: bool = False,
    ) -> dict[str, Any]:
        """Generate reversible ``(input, starless, stars)`` pairs with ``ObsCU`` galaxy cores."""
        if v22_augment:
            v11_augment = True
        xp = self.xp
        dt = self.dt
        cfg = self.config

        p_xp, p_np = self._sample_params_xp(batch_size, params)
        v11_rng = np.random.default_rng(self._param_seed_counter + 4101) if v11_augment else None
        v11_hard_np = (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.50) if v11_rng is not None else None
        if params is None:
            snr_lo, snr_hi = float(snr_range[0]), float(snr_range[1])
            u_snr = (p_np["snr_db"] - 3.0) / 37.0
            snr_mapped = snr_lo + np.clip(u_snr, 0.0, 1.0) * (snr_hi - snr_lo)
            p_np["snr_db"] = snr_mapped
            p_xp["snr_db"] = to_backend(snr_mapped, xp, dtype=dt)
            if "seeing_fwhm_px" in p_np:
                seeing_base = np.clip(1.2 + (p_np["seeing_fwhm_px"] - 1.2) * ((3.0 - 1.2) / 5.0), 1.2, 3.0)
                if v11_hard_np is not None:
                    seeing_hard = v11_rng.uniform(0.85, 4.5, size=(batch_size,))  # type: ignore[union-attr]
                    seeing_mapped = np.where(v11_hard_np, seeing_hard, seeing_base)
                else:
                    seeing_mapped = seeing_base
                p_np["seeing_fwhm_px"] = seeing_mapped
                p_xp["seeing_fwhm_px"] = to_backend(seeing_mapped, xp, dtype=dt)
            for key in (
                "defocus_waves",
                "field_curvature_waves",
                "tilt_x_waves",
                "tilt_y_waves",
                "astig_field_waves",
                "coma_field_waves",
                "trefoil_waves",
                "spherical_waves",
                "chrom_defocus_waves",
            ):
                if key in p_np:
                    p_np[key] = p_np[key] * 0.40
                    p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
            for key in ("guide_drift_px", "guide_pe_amp_px", "guide_jitter_px", "adc_shift_px"):
                if key in p_np:
                    p_np[key] = p_np[key] * 0.30
                    p_xp[key] = to_backend(p_np[key], xp, dtype=dt)

        n_stars = int(cfg.n_stars_per_image if n_stars_override is None else n_stars_override)
        n_gal = int(cfg.n_galaxies_per_image if n_galaxies_override is None else n_galaxies_override)

        stars_clean, star_coords, star_fluxes = self._render_stars_layer(
            batch_size, n_stars, raw_base=0.45, soft_knee=28.0
        )
        is_elevated_ped_np = None
        contrast_xp = None
        v22_mono_art_delta = None
        v22_mono_art_sel = np.zeros((batch_size,), dtype=bool)
        if v11_rng is not None and v11_hard_np is not None:
            stars_clean = stars_clean.copy()
            area_scale = (cfg.image_size * cfg.image_size) / (256.0 * 256.0)
            n_dense = max(n_stars, int(round(float(v11_rng.integers(200, 451)) * area_scale)))
            dense_stars, _, _ = self._render_stars_layer(
                batch_size, n_dense, canvas_cache={}, raw_base=0.55, soft_knee=30.0
            )
            bright_stars, _, _ = self._render_stars_layer(
                batch_size, 3, canvas_cache={}, raw_base=3.0, soft_knee=18.0
            )
            hard_mask_xp = to_backend(v11_hard_np.astype(np.float32)[:, None, None], xp, dtype=dt)
            dense_sel_np = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.60)
            dense_mask_xp = to_backend(dense_sel_np.astype(np.float32)[:, None, None], xp, dtype=dt)
            stars_clean = xp.where(dense_mask_xp > dt(0.5), dense_stars, stars_clean) + bright_stars * hard_mask_xp

            halo_str_xp = to_backend(v11_rng.uniform(0.03, 0.16, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            halo_rad_xp = to_backend(v11_rng.uniform(7.0, 20.0, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            ecc_shift = (
                float(v11_rng.uniform(-4.5, 4.5)),
                float(v11_rng.uniform(-4.5, 4.5)),
            ) if float(v11_rng.uniform(0.0, 1.0)) < 0.50 else (0.0, 0.0)
            sec_ring_str = float(v11_rng.uniform(0.10, 0.40)) if float(v11_rng.uniform(0.0, 1.0)) < 0.45 else 0.0
            stars_with_halos = apply_bright_star_halos(
                stars_clean,
                halo_str_xp,
                halo_rad_xp,
                flux_threshold=1.2,
                eccentric_shift_yx=ecc_shift,
                secondary_ring_strength=sec_ring_str,
                xp=xp,
                dtype=cfg.dtype,
            )
            halo_sel_np = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.30)
            halo_mask_xp = to_backend(halo_sel_np.astype(np.float32)[:, None, None], xp, dtype=dt)
            stars_clean = xp.where(halo_mask_xp > dt(0.5), stars_with_halos, stars_clean)

            v22_mono_art_delta = None
            v22_mono_art_sel = np.zeros((batch_size,), dtype=bool)
            if v22_augment:
                v22_rng = np.random.default_rng(self._param_seed_counter + 22401)
                self._param_seed_counter += 1
                # Extra dense globular-cluster fields on 25% of frames
                glob_sel = v22_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25
                if np.any(glob_sel):
                    n_glob = max(n_stars, int(round(float(v22_rng.integers(300, 520)) * area_scale)))
                    glob_stars, _, _ = self._render_stars_layer(
                        batch_size, n_glob, canvas_cache={}, raw_base=0.50, soft_knee=30.0
                    )
                    glob_m = to_backend(glob_sel.astype(np.float32)[:, None, None], xp, dtype=dt)
                    stars_clean = xp.where(glob_m > dt(0.5), glob_stars, stars_clean)
                # Explicit bright-star wide reflection rings (r=14..68 px) & long cross/hex spikes (38..115 px)
                # Using surface_brightness_mode=True so wide rings & long spike tips have realistic visible flux
                art_sel = v22_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.45
                v22_mono_art_sel = art_sel
                if np.any(art_sel):
                    super_bright, _, _ = self._render_stars_layer(
                        batch_size, int(v22_rng.integers(1, 4)), canvas_cache={}, raw_base=6.0, soft_knee=36.0
                    )
                    art_m = to_backend(art_sel.astype(np.float32)[:, None, None], xp, dtype=dt)
                    stars_before_art = stars_clean + super_bright * art_m
                    r_wide = to_backend(v22_rng.uniform(14.0, 68.0, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
                    s_wide = to_backend(
                        (art_sel * v22_rng.uniform(0.03, 0.14, size=(batch_size,))).astype(np.float32), xp, dtype=dt
                    )
                    ecc_v22 = (
                        float(v22_rng.uniform(-6.0, 6.0)),
                        float(v22_rng.uniform(-6.0, 6.0)),
                    )
                    stars_art = apply_bright_star_halos(
                        stars_before_art,
                        s_wide,
                        r_wide,
                        flux_threshold=2.0,
                        eccentric_shift_yx=ecc_v22,
                        secondary_ring_strength=float(v22_rng.uniform(0.25, 0.60)),
                        surface_brightness_mode=True,
                        xp=xp,
                        dtype=cfg.dtype,
                    )
                    spike_sel = art_sel & (v22_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.85)
                    if np.any(spike_sel):
                        sp_len = to_backend(v22_rng.uniform(42.0, 115.0, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
                        sp_str = to_backend(
                            (spike_sel * v22_rng.uniform(0.10, 0.42, size=(batch_size,))).astype(np.float32), xp, dtype=dt
                        )
                        sp_ang = to_backend(v22_rng.uniform(0.0, math.pi, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
                        stars_art = apply_long_diffraction_spikes(
                            stars_art,
                            sp_str,
                            sp_len,
                            angle_rad=sp_ang,
                            n_vanes=(6 if float(v22_rng.uniform(0.0, 1.0)) < 0.25 else 4),
                            flux_threshold=2.0,
                            surface_brightness_mode=True,
                            xp=xp,
                            dtype=cfg.dtype,
                        )
                    v22_mono_art_delta = xp.maximum(stars_art - stars_before_art, dt(0.0))
                    stars_clean = xp.where(art_m > dt(0.5), stars_art, stars_clean)

            # Inject curved spider vanes and RASA/HyperStar curved cable routing on a subset of hard frames
            curved_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.20)
            if np.any(curved_sel):
                vc_np = np.where(curved_sel, v11_rng.uniform(-0.22, 0.22, size=(batch_size,)), 0.0).astype(np.float32)
                p_np["vane_curvature"] = vc_np
                p_xp["vane_curvature"] = to_backend(vc_np, xp, dtype=dt)
            rasa_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.15)
            if np.any(rasa_sel):
                cc_np = np.where(rasa_sel, v11_rng.uniform(0.04, 0.10, size=(batch_size,)), 0.0).astype(np.float32)
                p_np["curved_cable_frac"] = cc_np
                p_xp["curved_cable_frac"] = to_backend(cc_np, xp, dtype=dt)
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

            low_c_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25)
            contrast_np = np.where(
                low_c_sel,
                v11_rng.uniform(0.45, 0.90, size=(batch_size,)),
                1.0,
            ).astype(np.float32)[:, None, None]
            contrast_xp = to_backend(contrast_np, xp, dtype=dt)
            stars_clean = stars_clean * contrast_xp
            is_elevated_ped_np = (v11_rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < 0.15) | low_c_sel[:, None, None]
        elif cfg.enable_halos and "halo_strength" in p_xp:
            stars_clean = apply_bright_star_halos(
                stars_clean,
                p_xp["halo_strength"],
                p_xp.get("halo_radius_px", dt(16.0)),
                xp=xp,
                dtype=cfg.dtype,
            )

        gal_clean, gal_coords = self._render_galaxies_layer(
            batch_size,
            n_gal,
            bank=self.starsep_galaxy_bank,
            gal_dy=self._sep_gal_dy,
            gal_dx=self._sep_gal_dx,
        )
        nebula, transmission = self._render_nebula_and_dust(batch_size)
        bg_struct, bg_struct_rgb = self._sample_bg_struct(nebula, batch_size)
        if contrast_xp is not None:
            bg_struct = bg_struct * contrast_xp
            if bg_struct_rgb is not None:
                bg_struct_rgb = bg_struct_rgb * contrast_xp[:, None, :, :]
        mw_floor_xp = dt(0.0)
        if v11_rng is not None and v11_hard_np is not None:
            mw_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.65)
            if np.any(mw_sel):
                h_i = w_i = int(cfg.image_size)
                yy_c, xx_c = np.mgrid[0:h_i, 0:w_i].astype(np.float32)
                ny = (yy_c / max(float(h_i - 1), 1.0)) * 2.0 - 1.0
                nx = (xx_c / max(float(w_i - 1), 1.0)) * 2.0 - 1.0
                mw_cloud_np = np.zeros((batch_size, h_i, w_i), dtype=np.float32)
                for idx_b in range(batch_size):
                    if not mw_sel[idx_b]:
                        continue
                    cy0 = float(v11_rng.uniform(-0.45, 0.45))  # type: ignore[union-attr]
                    cx0 = float(v11_rng.uniform(-0.45, 0.45))  # type: ignore[union-attr]
                    sy0 = float(v11_rng.uniform(0.45, 0.95))  # type: ignore[union-attr]
                    sx0 = float(v11_rng.uniform(0.45, 0.95))  # type: ignore[union-attr]
                    amp_c = float(v11_rng.uniform(0.08, 0.36))  # type: ignore[union-attr]
                    cloud = np.exp(-0.5 * (((ny - cy0) / sy0) ** 2 + ((nx - cx0) / sx0) ** 2))
                    grad_c = float(v11_rng.uniform(-0.04, 0.04)) * nx + float(v11_rng.uniform(-0.04, 0.04)) * ny  # type: ignore[union-attr]
                    mw_cloud_np[idx_b] = np.clip(amp_c * (0.35 + 0.65 * cloud) + grad_c, 0.06, 0.36)
                mw_floor_xp = to_backend(mw_cloud_np, xp, dtype=dt)

        if self.wave_optics is not None:
            corner_psfs = self.wave_optics.generate_corner_psfs(batch_size, p_xp, self.rng)
        else:
            corner_psfs = self._build_corner_psfs(batch_size, p_xp)

        if is_elevated_ped_np is not None:
            ped_b_np = np.where(
                is_elevated_ped_np,
                v11_rng.uniform(0.08, 0.22, size=(batch_size, 1, 1)),  # type: ignore[union-attr]
                cfg.sky_pedestal,
            ).astype(np.float32)
            ped_xp = to_backend(ped_b_np, xp, dtype=dt)
        else:
            ped_xp = dt(cfg.sky_pedestal)

        if cfg.channels == 3:
            # True physical 3-channel RGB star separation with Planck/SHO star colors & independent channel noise
            stars_rgb, star_coords, star_fluxes = self._render_rgb_stars_layer(
                batch_size, n_stars, raw_base=0.45, soft_knee=28.0
            )
            if v11_rng is not None and v11_hard_np is not None:
                area_scale = (cfg.image_size * cfg.image_size) / (256.0 * 256.0)
                n_dense = max(n_stars, int(round(float(v11_rng.integers(180, 400)) * area_scale)))
                dense_rgb, _, _ = self._render_rgb_stars_layer(batch_size, n_dense, raw_base=0.55, soft_knee=30.0)
                bright_rgb, _, _ = self._render_rgb_stars_layer(batch_size, 3, raw_base=3.0, soft_knee=18.0)
                hard_m4 = to_backend(v11_hard_np.astype(np.float32)[:, None, None, None], xp, dtype=dt)
                dense_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.55)
                dense_m4 = to_backend(dense_sel.astype(np.float32)[:, None, None, None], xp, dtype=dt)
                stars_rgb = xp.where(dense_m4 > dt(0.5), dense_rgb, stars_rgb) + bright_rgb * hard_m4

            # Linked-scale vs independent RGB pedestal & dynamic-range regime + faint/medium star HDR mix
            tint_rng = np.random.default_rng(self._param_seed_counter + 13101)
            if v11_augment:
                faint_sel = tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.40
                if np.any(faint_sel):
                    faint_s4 = np.where(faint_sel, tint_rng.uniform(0.15, 0.55, size=(batch_size,)), 1.0).astype(np.float32)[
                        :, None, None, None
                    ]
                    stars_rgb = stars_rgb * to_backend(faint_s4, xp, dtype=dt)

            neb_tint = to_backend(
                tint_rng.uniform(0.82, 1.18, size=(batch_size, 3, 1, 1)).astype(np.float32)
                if bg_struct_rgb is not None
                else tint_rng.uniform(0.50, 1.50, size=(batch_size, 3, 1, 1)).astype(np.float32),
                xp,
                dtype=dt,
            )
            gal_tint = to_backend(tint_rng.uniform(0.65, 1.35, size=(batch_size, 3, 1, 1)).astype(np.float32), xp, dtype=dt)
            ped_rgb, ch_gain = self._sample_rgb_channel_regime(tint_rng, batch_size, ped_indep_range=(0.02, 0.11))
            adc_on = (tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.50).astype(np.float32)
            adc_dy = to_backend(adc_on * tint_rng.uniform(-0.25, 0.25, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            adc_dx = to_backend(adc_on * tint_rng.uniform(-0.25, 0.25, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            defocus_on = bool(v11_augment and tint_rng.uniform(0.0, 1.0) < 0.35)
            defocus_r = to_backend(tint_rng.uniform(0.0, 0.08, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            defocus_b = to_backend(tint_rng.uniform(0.0, 0.10, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            halo_rgb_on = bool(v11_augment and tint_rng.uniform(0.0, 1.0) < 0.25)
            v22_rgb_art_sel = None
            v22_rgb_r_wide = None
            v22_rgb_s_wide = None
            v22_rgb_ecc = (0.0, 0.0)
            v22_rgb_sec_ring = 0.0
            v22_rgb_sp_len = None
            v22_rgb_sp_str = None
            v22_rgb_sp_ang = None
            v22_rgb_sp_vanes = 4
            if v22_augment:
                v22_rgb_rng = np.random.default_rng(self._param_seed_counter + 22501)
                self._param_seed_counter += 1
                v22_rgb_art_sel = v22_rgb_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.45
                if np.any(v22_rgb_art_sel):
                    super_rgb, _, _ = self._render_rgb_stars_layer(
                        batch_size, int(v22_rgb_rng.integers(1, 4)), raw_base=6.0, soft_knee=36.0
                    )
                    art_m4 = to_backend(v22_rgb_art_sel.astype(np.float32)[:, None, None, None], xp, dtype=dt)
                    stars_rgb = stars_rgb + super_rgb * art_m4
                    v22_rgb_r_wide = v22_rgb_rng.uniform(14.0, 68.0, size=(batch_size,)).astype(np.float32)
                    v22_rgb_s_wide = (v22_rgb_art_sel * v22_rgb_rng.uniform(0.03, 0.14, size=(batch_size,))).astype(np.float32)
                    v22_rgb_ecc = (float(v22_rgb_rng.uniform(-6.0, 6.0)), float(v22_rgb_rng.uniform(-6.0, 6.0)))
                    v22_rgb_sec_ring = float(v22_rgb_rng.uniform(0.25, 0.60))
                    sp_sel_rgb = v22_rgb_art_sel & (v22_rgb_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.85)
                    v22_rgb_sp_len = v22_rgb_rng.uniform(42.0, 115.0, size=(batch_size,)).astype(np.float32)
                    v22_rgb_sp_str = (sp_sel_rgb * v22_rgb_rng.uniform(0.10, 0.42, size=(batch_size,))).astype(np.float32)
                    v22_rgb_sp_ang = v22_rgb_rng.uniform(0.0, math.pi, size=(batch_size,)).astype(np.float32)
                    v22_rgb_sp_vanes = 6 if float(v22_rgb_rng.uniform(0.0, 1.0)) < 0.25 else 4

            stars_ch, gal_ch, sl_ch, noisy_ch, art_ch = [], [], [], [], []
            for ch in range(3):
                g_c = ch_gain[:, ch]
                st_pre = stars_rgb[:, ch] * g_c * transmission
                st_pre_base = st_pre
                if v22_augment and v22_rgb_art_sel is not None and np.any(v22_rgb_art_sel):
                    # Apply calibrated surface-brightness rings & spikes pre-PSF (matches Mono)
                    r_ch = to_backend(v22_rgb_r_wide * float(0.95 + 0.05 * ch), xp, dtype=dt)
                    s_ch = to_backend(v22_rgb_s_wide, xp, dtype=dt)
                    st_pre = apply_bright_star_halos(
                        st_pre,
                        s_ch,
                        r_ch,
                        flux_threshold=2.0,
                        eccentric_shift_yx=v22_rgb_ecc,
                        secondary_ring_strength=v22_rgb_sec_ring,
                        surface_brightness_mode=True,
                        xp=xp,
                        dtype=cfg.dtype,
                    )
                    if float(np.max(v22_rgb_sp_str)) > 0.0:
                        st_pre = apply_long_diffraction_spikes(
                            st_pre,
                            to_backend(v22_rgb_sp_str, xp, dtype=dt),
                            to_backend(v22_rgb_sp_len, xp, dtype=dt),
                            angle_rad=to_backend(v22_rgb_sp_ang, xp, dtype=dt),
                            n_vanes=v22_rgb_sp_vanes,
                            flux_threshold=2.0,
                            surface_brightness_mode=True,
                            xp=xp,
                            dtype=cfg.dtype,
                        )
                st_c = self._convolve_spatially_varying(st_pre, corner_psfs)
                if not (v22_augment and v22_rgb_art_sel is not None and np.any(v22_rgb_art_sel)) and halo_rgb_on:
                    st_c_base = st_c
                    st_c = apply_bright_star_halos(
                        st_c,
                        halo_strength=float(tint_rng.uniform(0.08, 0.28)),
                        halo_radius_px=float(tint_rng.uniform(10.0, 22.0)),
                        flux_threshold=1.5,
                        xp=xp,
                        dtype=cfg.dtype,
                    )
                    art_ch.append(xp.maximum(st_c - st_c_base, dt(0.0)))
                else:
                    art_delta_c = self._convolve_spatially_varying(xp.maximum(st_pre - st_pre_base, dt(0.0)), corner_psfs)
                    art_ch.append(art_delta_c)
                if ch == 0:
                    st_c = self._shift_subpixel_2d(st_c, adc_dy, adc_dx)
                    if defocus_on:
                        st_c = self._apply_chromatic_defocus_2d(st_c, defocus_r)
                elif ch == 2:
                    st_c = self._shift_subpixel_2d(st_c, -adc_dy, -adc_dx)
                    if defocus_on:
                        st_c = self._apply_chromatic_defocus_2d(st_c, defocus_b)
                ga_c = self._convolve_spatially_varying(gal_clean * gal_tint[:, ch] * g_c * transmission, corner_psfs)
                bg_c = bg_struct_rgb[:, ch] if bg_struct_rgb is not None else bg_struct
                nb_c = self._convolve_spatially_varying(
                    bg_c * neb_tint[:, ch] * g_c * transmission + ped_rgb[:, ch] + mw_floor_xp * neb_tint[:, ch] * g_c,
                    corner_psfs,
                    pad_mode="edge",
                )
                sl_c = ga_c + nb_c
                tot_c = st_c + sl_c
                sig_c = xp.maximum(xp.std(xp.minimum(tot_c, dt(1.5)), axis=(-2, -1), keepdims=True), dt(1e-5))
                n_c = self._apply_sensor_noise(tot_c, p_xp, sig_rms_override=(sig_c if v11_augment else None))
                stars_ch.append(st_c)
                gal_ch.append(ga_c)
                sl_ch.append(sl_c)
                noisy_ch.append(n_c)

            target_stars_rgb = xp.stack(stars_ch, axis=1)
            galaxies_conv_rgb = xp.stack(gal_ch, axis=1)
            starless_conv_rgb = xp.stack(sl_ch, axis=1)
            total_noisy_rgb = xp.stack(noisy_ch, axis=1)
            target_starless_rgb = total_noisy_rgb - target_stars_rgb
            if v22_augment:
                sat_rgb = tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.30
                if np.any(sat_rgb):
                    clip_rgb = np.where(sat_rgb, tint_rng.uniform(0.90, 1.60, size=(batch_size,)), 1e6).astype(np.float32)[
                        :, None, None, None
                    ]
                    clip_rgb_xp = to_backend(clip_rgb, xp, dtype=dt)
                    total_noisy_rgb = xp.minimum(total_noisy_rgb, clip_rgb_xp)
                    target_starless_rgb = xp.minimum(target_starless_rgb, total_noisy_rgb)
                    target_stars_rgb = total_noisy_rgb - target_starless_rgb

            sig_rgb = xp.maximum(xp.std(xp.minimum(total_noisy_rgb, dt(1.5)), axis=(-2, -1), keepdims=True), dt(1e-5))
            noise_est_rgb = sig_rgb * (dt(10.0) ** (-p_xp["snr_db"][:, None, None, None] / dt(20.0)))
            gt_star_mask_rgb = (xp.max(target_stars_rgb, axis=1, keepdims=True) > xp.maximum(dt(0.002), xp.mean(noise_est_rgb, axis=1, keepdims=True))).astype(dt)
            gt_gal_mask_rgb = (xp.max(galaxies_conv_rgb, axis=1, keepdims=True) > dt(0.004)).astype(dt)
            art_stack_rgb = xp.stack(art_ch, axis=1)
            gt_art_mask_rgb = (xp.max(art_stack_rgb, axis=1, keepdims=True) > dt(0.0015)).astype(dt)

            return {
                "input": _to_torch(total_noisy_rgb, xp),
                "target_starless": _to_torch(target_starless_rgb, xp),
                "target_stars": _to_torch(target_stars_rgb, xp),
                "starless_noiseless": _to_torch(starless_conv_rgb, xp),
                "galaxies_noiseless": _to_torch(galaxies_conv_rgb, xp),
                "gt_star_mask": _to_torch(gt_star_mask_rgb, xp),
                "gt_galaxy_core_mask": _to_torch(gt_gal_mask_rgb, xp),
                "gt_artifact_mask": _to_torch(gt_art_mask_rgb, xp),
                "has_v22_art": torch.from_numpy(
                    (v22_rgb_art_sel.astype(bool)) if v22_rgb_art_sel is not None else np.zeros((batch_size,), dtype=bool)
                ),
                "star_coords": star_coords,
                "star_fluxes": star_fluxes,
                "galaxy_coords": gal_coords,
                "has_adc": torch.from_numpy((adc_on > 0.5)),
                "params": p_np,
            }

        stars_conv = self._convolve_spatially_varying(stars_clean * transmission, corner_psfs)
        galaxies_conv = self._convolve_spatially_varying(gal_clean * transmission, corner_psfs)
        neb_conv = self._convolve_spatially_varying(
            bg_struct * transmission + ped_xp + mw_floor_xp, corner_psfs, pad_mode="edge"
        )

        starless_conv = galaxies_conv + neb_conv
        total_conv = stars_conv + starless_conv
        if v11_augment:
            sig_rms_ref = xp.maximum(xp.std(xp.minimum(total_conv, dt(1.5)), axis=(-2, -1), keepdims=True), dt(1e-5))
        else:
            sig_rms_ref = xp.maximum(xp.std(total_conv, axis=(-2, -1), keepdims=True), dt(1e-5))
        total_noisy = self._apply_sensor_noise(
            total_conv,
            p_xp,
            sig_rms_override=(sig_rms_ref if v11_augment else None),
        )
        target_stars = stars_conv
        target_starless = total_noisy - target_stars
        if v11_rng is not None and v11_hard_np is not None:
            sat_sel_np = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25)
            if np.any(sat_sel_np):
                clip_lvls = np.where(
                    sat_sel_np,
                    v11_rng.uniform(0.85, 1.35, size=(batch_size,)),
                    1e6,
                ).astype(np.float32)[:, None, None]
                clip_xp = to_backend(clip_lvls, xp, dtype=dt)
                total_noisy = xp.minimum(total_noisy, clip_xp)
                target_starless = xp.minimum(target_starless, total_noisy)
                target_stars = total_noisy - target_starless

        noise_est = sig_rms_ref * (dt(10.0) ** (-p_xp["snr_db"][:, None, None] / dt(20.0)))
        gt_star_mask = (target_stars > xp.maximum(dt(0.002), dt(1.0) * noise_est)).astype(dt)
        gt_galaxy_core_mask = (galaxies_conv > dt(0.004)).astype(dt)
        if v22_augment and v22_mono_art_delta is not None:
            art_conv = self._convolve_spatially_varying(v22_mono_art_delta * transmission, corner_psfs)
            gt_artifact_mask = (art_conv > dt(0.0015)).astype(dt)
        else:
            gt_artifact_mask = xp.zeros_like(gt_star_mask)

        def _expand_c(arr: Any) -> torch.Tensor:
            out = arr[:, None, :, :] if cfg.channels == 1 else xp.repeat(arr[:, None, :, :], cfg.channels, axis=1)
            return _to_torch(out, xp)

        return {
            "input": _expand_c(total_noisy),
            "target_starless": _expand_c(target_starless),
            "target_stars": _expand_c(target_stars),
            "starless_noiseless": _expand_c(starless_conv),
            "galaxies_noiseless": _expand_c(galaxies_conv),
            "gt_star_mask": _to_torch(gt_star_mask[:, None, :, :], xp),
            "gt_galaxy_core_mask": _to_torch(gt_galaxy_core_mask[:, None, :, :], xp),
            "gt_artifact_mask": _to_torch(gt_artifact_mask[:, None, :, :], xp),
            "has_v22_art": torch.from_numpy(v22_mono_art_sel.astype(bool)),
            "star_coords": star_coords,
            "star_fluxes": star_fluxes,
            "galaxy_coords": gal_coords,
            "params": p_np,
        }

    def _build_isotropic_gaussian_psfs(self, fwhm_px: Any) -> Any:
        xp = self.xp
        dt = self.dt
        fwhm = xp.maximum(to_backend(fwhm_px, xp, dtype=dt).reshape(-1, 1, 1), dt(0.5))
        sigma = fwhm / dt(2.354820045)
        kx = self._psf_kx[0, 0]
        ky = self._psf_ky[0, 0]
        psf = xp.exp(-dt(0.5) * (kx * kx + ky * ky) / (sigma * sigma))
        return psf / xp.maximum(xp.sum(psf, axis=(-2, -1), keepdims=True), dt(1e-12))

    def _build_radial_coma_corner_psfs(
        self,
        batch_size: int,
        fwhm_np: np.ndarray,
        ell_np: np.ndarray,
        coma_np: np.ndarray,
        *,
        coherent_tilt: bool = False,
    ) -> Any:
        """Synthesize 4-corner off-axis coma + astigmatism ``(B, 4, K, K)`` PSFs."""
        xp = self.xp
        dt = self.dt
        fwhm = to_backend(fwhm_np, xp, dtype=dt)[:, None, None, None]
        ell = xp.clip(to_backend(ell_np, xp, dtype=dt), dt(0.0), dt(0.84))[:, None, None, None]
        coma = to_backend(coma_np, xp, dtype=dt)[:, None, None, None]

        oc_x = self.rng.uniform(-0.22, 0.22, size=(batch_size, 1)).astype(dt, copy=False)
        oc_y = self.rng.uniform(-0.22, 0.22, size=(batch_size, 1)).astype(dt, copy=False)
        cx, cy = self._corner_xy
        dx_c = cx[None, :] - oc_x  # (B, 4)
        dy_c = cy[None, :] - oc_y
        phi = xp.arctan2(dy_c, dx_c)[:, :, None, None]
        if coherent_tilt:
            tilt_ang = self.rng.uniform(0.0, float(np.pi), size=(batch_size, 1, 1, 1)).astype(dt, copy=False)
            theta = tilt_ang + dt(0.15) * xp.sin(phi)
            r_c = xp.ones((batch_size, 4, 1, 1), dtype=dt)
        else:
            theta = phi
            r_c = xp.sqrt(dx_c * dx_c + dy_c * dy_c)[:, :, None, None] / dt(1.41421356)

        sigma = fwhm / dt(2.354820045)
        sig_a = sigma * xp.sqrt(dt(1.0) + ell * r_c)
        sig_b = sigma * xp.sqrt(xp.maximum(dt(1.0) - ell * r_c, dt(0.10)))

        kx = self._psf_kx[:, :, 0]  # (1, 1, K, K)
        ky = self._psf_ky[:, :, 0]
        ca = xp.cos(theta)
        sa = xp.sin(theta)
        u = ca * kx + sa * ky
        v = -sa * kx + ca * ky

        core = xp.exp(-dt(0.5) * ((u / sig_a) ** 2 + (v / sig_b) ** 2))
        u_c = u - dt(0.90) * sigma * coma * r_c
        flare = xp.exp(
            -dt(0.5) * ((u_c / (dt(1.45) * sigma)) ** 2 + (v / (dt(0.65) * sigma)) ** 2)
        )
        psf = core + (dt(0.40) * coma * r_c) * flare
        return psf / xp.maximum(xp.sum(psf, axis=(-2, -1), keepdims=True), dt(1e-12))

    def generate_deconv_batch(
        self,
        batch_size: int,
        *,
        params: Mapping[str, Any] | None = None,
        snr_range: tuple[float, float] = (15.0, 40.0),
        n_stars_override: int | None = None,
        n_galaxies_override: int | None = None,
        cond_override: tuple[float, float, float] | np.ndarray | torch.Tensor | None = None,
        analytic_mix_prob: float = 0.5,
        force_extreme_corners: bool = False,
        nebula_scale: float | None = None,
        v11_augment: bool = False,
        v22_augment: bool = False,
    ) -> dict[str, Any]:
        """Generate spatially varying aberrated ``(input, target, cond_vec)`` Phase 3 deconvolution pairs."""
        if v22_augment:
            v11_augment = True
            analytic_mix_prob = max(float(analytic_mix_prob), 0.65)
        xp = self.xp
        dt = self.dt
        cfg = self.config

        p_xp, p_np = self._sample_params_xp(batch_size, params)
        v11_rng = np.random.default_rng(self._param_seed_counter + 6101) if v11_augment else None
        is_low_snr_neg_np = (
            (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25)
            if (v11_rng is not None and not force_extreme_corners)
            else None
        )
        if params is None:
            eff_snr_range = (5.0, 40.0) if (v11_augment and snr_range == (15.0, 40.0)) else snr_range
            snr_lo, snr_hi = float(eff_snr_range[0]), float(eff_snr_range[1])
            u_snr = (p_np["snr_db"] - 3.0) / 37.0
            snr_mapped = snr_lo + np.clip(u_snr, 0.0, 1.0) * (snr_hi - snr_lo)
            if is_low_snr_neg_np is not None:
                neg_snr = v11_rng.uniform(4.0, 11.0, size=(batch_size,))  # type: ignore[union-attr]
                snr_mapped = np.where(is_low_snr_neg_np, neg_snr, snr_mapped)
                if "corr_noise_strength" in p_np:
                    p_np["corr_noise_strength"] = np.where(
                        is_low_snr_neg_np,
                        v11_rng.uniform(0.45, 0.90, size=(batch_size,)),  # type: ignore[union-attr]
                        p_np["corr_noise_strength"],
                    )
                    p_xp["corr_noise_strength"] = to_backend(p_np["corr_noise_strength"], xp, dtype=dt)
            p_np["snr_db"] = snr_mapped
            p_xp["snr_db"] = to_backend(snr_mapped, xp, dtype=dt)

            if self.wave_optics is not None and not force_extreme_corners:
                if "seeing_fwhm_px" in p_np:
                    p_np["seeing_fwhm_px"] = np.clip(1.0 + (p_np["seeing_fwhm_px"] - 1.2) * (2.0 / 5.0), 1.0, 3.0)
                    p_xp["seeing_fwhm_px"] = to_backend(p_np["seeing_fwhm_px"], xp, dtype=dt)
                for key in ("defocus_waves", "field_curvature_waves"):
                    if key in p_np:
                        p_np[key] = p_np[key] * 0.60
                        p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
                for key in ("astig_field_waves", "coma_field_waves"):
                    if key in p_np:
                        p_np[key] = np.clip(p_np[key] * 1.4, 0.10, 0.55)
                        p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
                if v11_rng is not None:
                    curved_sel = v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.20
                    if np.any(curved_sel):
                        vc_np = np.where(curved_sel, v11_rng.uniform(-0.22, 0.22, size=(batch_size,)), 0.0).astype(np.float32)
                        p_np["vane_curvature"] = vc_np
                        p_xp["vane_curvature"] = to_backend(vc_np, xp, dtype=dt)
                    rasa_sel = v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.12
                    if np.any(rasa_sel):
                        cc_np = np.where(rasa_sel, v11_rng.uniform(0.04, 0.09, size=(batch_size,)), 0.0).astype(np.float32)
                        p_np["curved_cable_frac"] = cc_np
                        p_xp["curved_cable_frac"] = to_backend(cc_np, xp, dtype=dt)

        if force_extreme_corners:
            rng_ext = np.random.default_rng(self._param_seed_counter + 5000)
            fwhm_ext = rng_ext.uniform(3.6, 5.2, size=batch_size)
            ell_ext = rng_ext.uniform(0.68, 0.78, size=batch_size)
            coma_ext = rng_ext.uniform(0.55, 0.90, size=batch_size)
            corner_psfs = self._build_radial_coma_corner_psfs(
                batch_size, fwhm_ext, ell_ext, coma_ext, coherent_tilt=True
            )
        elif self.wave_optics is not None:
            psfs_wave = self.wave_optics.generate_corner_psfs(batch_size, p_xp, self.rng)
            if analytic_mix_prob > 0.0:
                self._param_seed_counter += 1
                rng_mix = np.random.default_rng(self._param_seed_counter + 7000)
                fwhm_mix = rng_mix.uniform(3.2, 5.8, size=batch_size)
                ell_mix = rng_mix.uniform(0.35 if v22_augment else 0.30, 0.82 if v22_augment else (0.80 if v11_augment else 0.78), size=batch_size)
                coma_mix = rng_mix.uniform(0.25 if v22_augment else 0.20, 1.20 if v22_augment else (1.15 if v11_augment else 0.95), size=batch_size)
                psfs_radial = self._build_radial_coma_corner_psfs(
                    batch_size, fwhm_mix, ell_mix, coma_mix, coherent_tilt=False
                )
                psfs_tilt = self._build_radial_coma_corner_psfs(
                    batch_size,
                    fwhm_mix,
                    np.clip(ell_mix + 0.08, 0.40 if v22_augment else 0.35, 0.82 if v22_augment else (0.80 if v11_augment else 0.78)),
                    coma_mix,
                    coherent_tilt=True,
                )
                u_mix = to_backend(rng_mix.uniform(0.0, 1.0, size=(batch_size, 1, 1, 1)), xp, dtype=dt)
                half_ana = dt(0.4 * analytic_mix_prob if v22_augment else 0.5 * analytic_mix_prob)
                corner_psfs = xp.where(
                    u_mix < half_ana,
                    psfs_radial,
                    xp.where(u_mix < dt(analytic_mix_prob), psfs_tilt, psfs_wave),
                )
            else:
                corner_psfs = psfs_wave
        else:
            self._param_seed_counter += 1
            rng_a = np.random.default_rng(self._param_seed_counter + 7500)
            fwhm_a = rng_a.uniform(3.2, 5.8, size=batch_size)
            ell_a = rng_a.uniform(0.25, 0.78, size=batch_size)
            coma_a = rng_a.uniform(0.20, 0.95, size=batch_size)
            corner_psfs = self._build_radial_coma_corner_psfs(
                batch_size, fwhm_a, ell_a, coma_a, coherent_tilt=False
            )

        # Measure per-sample nominal isotropic reference FWHM from corner PSFs (sigma_w=4.5)
        k2 = self._psf_kx[:, :, 0] ** 2 + self._psf_ky[:, :, 0] ** 2
        w_gauss = xp.exp(-dt(0.5 / (4.5 * 4.5)) * k2)
        pw = corner_psfs * w_gauss
        pw_sum = xp.maximum(xp.sum(pw, axis=(-2, -1), keepdims=True), dt(1e-12))
        cx = xp.sum(pw * self._psf_kx[:, :, 0], axis=(-2, -1), keepdims=True) / pw_sum
        cy = xp.sum(pw * self._psf_ky[:, :, 0], axis=(-2, -1), keepdims=True) / pw_sum
        dx = self._psf_kx[:, :, 0] - cx
        dy = self._psf_ky[:, :, 0] - cy
        r2_w = xp.sum(pw * (dx * dx + dy * dy), axis=(-2, -1)) / pw_sum[:, :, 0, 0]
        sig_obs2 = dt(0.5) * r2_w
        sig_w2 = dt(4.5 * 4.5)
        var_true = (sig_obs2 * sig_w2) / xp.maximum(sig_w2 - sig_obs2, dt(0.05) * sig_w2)
        fwhm_corners = dt(2.354820045) * xp.sqrt(xp.maximum(var_true, dt(1e-6)))
        fwhm_lo = dt(1.85) if (v11_augment and not force_extreme_corners) else dt(2.8)
        fwhm_iso = xp.clip(xp.mean(fwhm_corners, axis=1), fwhm_lo, dt(5.6))
        fwhm_sharp_star = xp.clip(dt(0.45) * fwhm_iso, dt(1.25 if v11_augment else 1.35), dt(2.05))

        # Build 3-way slider conditioning (correct_strength, sharpen_stars, sharpen_nonstellar)
        if cond_override is not None:
            if isinstance(cond_override, torch.Tensor):
                cond_np = cond_override.detach().cpu().numpy().astype(np.float32)
            else:
                cond_np = np.asarray(cond_override, dtype=np.float32)
            if cond_np.ndim == 1:
                cond_np = np.broadcast_to(cond_np[None, :], (batch_size, 3)).copy()
        else:
            cond_rng = np.random.default_rng(self._param_seed_counter + 9001)
            cond_np = np.empty((batch_size, 3), dtype=np.float32)
            p_co = 0.35 if v22_augment else 0.10
            p_star_only = 0.48 if v22_augment else 0.25
            p_non_only = 0.58 if v22_augment else 0.40
            p_full = 0.85 if v22_augment else 0.75
            for idx_b in range(batch_size):
                u_mode = float(cond_rng.uniform(0.0, 1.0))
                if u_mode < p_co:
                    cond_np[idx_b] = (1.0, 0.0, 0.0)
                elif u_mode < p_star_only:
                    cond_np[idx_b] = (1.0, float(cond_rng.uniform(0.4, 1.0)), 0.0)
                elif u_mode < p_non_only:
                    cond_np[idx_b] = (1.0, 0.0, float(cond_rng.uniform(0.4, 1.0)))
                elif u_mode < p_full:
                    cond_np[idx_b] = (
                        1.0,
                        float(cond_rng.uniform(0.6, 1.0)),
                        float(cond_rng.uniform(0.6, 1.0)),
                    )
                else:
                    cond_np[idx_b] = (
                        float(cond_rng.uniform(0.0, 1.0)),
                        float(cond_rng.uniform(0.0, 1.0)),
                        float(cond_rng.uniform(0.0, 1.0)),
                    )

        c_xp = to_backend(cond_np[:, 0], xp, dtype=dt)
        s_star_xp = to_backend(cond_np[:, 1], xp, dtype=dt)
        s_non_xp = to_backend(cond_np[:, 2], xp, dtype=dt)

        n_stars = int(cfg.n_stars_per_image if n_stars_override is None else n_stars_override)
        n_gal = int(cfg.n_galaxies_per_image if n_galaxies_override is None else n_galaxies_override)

        stars_clean, star_coords, star_fluxes = self._render_stars_layer(
            batch_size, n_stars, raw_base=0.45, soft_knee=28.0
        )
        if v11_rng is not None and not force_extreme_corners:
            # Include faint-star high-dynamic-range scenes (normalized peak ~0.02..0.40) matching
            # bright-galaxy linear FITS frames (e.g. NGC4565) where normalization compresses faint stars
            hdr_sel = v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.35
            if np.any(hdr_sel):
                hdr_scale = np.where(
                    hdr_sel,
                    v11_rng.uniform(0.08, 0.35, size=(batch_size,)),
                    1.0,
                ).astype(np.float32)[:, None, None]
                stars_clean = stars_clean * to_backend(hdr_scale, xp, dtype=dt)
        gal_clean, gal_coords = self._render_galaxies_layer(
            batch_size,
            n_gal,
            bank=self.starsep_galaxy_bank,
            gal_dy=self._sep_gal_dy,
            gal_dx=self._sep_gal_dx,
        )
        nebula, transmission = self._render_nebula_and_dust(batch_size)
        bg_struct_rgb: Any | None = None
        if nebula_scale is None:
            neb_rng = np.random.default_rng(self._param_seed_counter + 11001)
            neb_w_np = np.where(neb_rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < 0.35, 0.02, 1.0).astype(
                np.float32
            )
            neb_w_xp = to_backend(neb_w_np, xp, dtype=dt)
            is_wl_mask = neb_w_xp < dt(0.1)
            bg_struct, bg_struct_rgb = self._sample_bg_struct(nebula, batch_size, gate_mask=(~is_wl_mask))
            bg_struct = bg_struct * neb_w_xp
            if bg_struct_rgb is not None:
                bg_struct_rgb = bg_struct_rgb * neb_w_xp[:, None, :, :]
            transmission_eff = xp.where(is_wl_mask, dt(0.90) + dt(0.10) * transmission, transmission)
        else:
            neb_w = float(nebula_scale)
            is_wl_flag = neb_w < 0.1
            if not is_wl_flag:
                bg_struct, bg_struct_rgb = self._sample_bg_struct(nebula, batch_size)
            else:
                bg_struct = nebula
            bg_struct = bg_struct * dt(neb_w)
            if bg_struct_rgb is not None:
                bg_struct_rgb = bg_struct_rgb * dt(neb_w)
            transmission_eff = (dt(0.90) + dt(0.10) * transmission) if is_wl_flag else transmission

        stars_t = stars_clean * transmission_eff
        gal_t = gal_clean * transmission_eff
        if v11_rng is not None and not force_extreme_corners:
            ped_deconv_np = v11_rng.uniform(0.015, 0.11, size=(batch_size, 1, 1)).astype(np.float32)
            ped_deconv_xp = to_backend(ped_deconv_np, xp, dtype=dt)
        else:
            ped_deconv_xp = dt(cfg.sky_pedestal)
        neb_t = bg_struct * transmission_eff + ped_deconv_xp

        if is_low_snr_neg_np is not None and bool(np.any(is_low_snr_neg_np)):
            faint_stars, _, _ = self._render_stars_layer(
                batch_size, 4, raw_base=0.12, soft_knee=3.0
            )
            neg_mask_xp = to_backend(is_low_snr_neg_np.astype(np.float32)[:, None, None], xp, dtype=dt)
            stars_t = xp.where(neg_mask_xp > dt(0.5), faint_stars * transmission_eff, stars_t)
            gal_t = xp.where(neg_mask_xp > dt(0.5), dt(0.0), gal_t)
            neb_t = xp.where(
                neg_mask_xp > dt(0.5),
                nebula * dt(0.04) * transmission_eff + dt(cfg.sky_pedestal),
                neb_t,
            )

        nonstellar_clean = gal_t + neb_t

        psf_map = self._build_psf_prior_map(
            corner_psfs, int(cfg.image_size), int(cfg.image_size), add_noise=bool(v11_augment)
        )

        if cfg.channels == 3:
            # True physical 3-channel RGB deconvolution with Planck/SHO star colors + lateral ADC correction
            stars_rgb, star_coords, star_fluxes = self._render_rgb_stars_layer(
                batch_size, n_stars, raw_base=0.45, soft_knee=28.0
            )
            if v11_rng is not None and not force_extreme_corners:
                hdr_sel = v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.35
                if np.any(hdr_sel):
                    hdr_s4 = np.where(hdr_sel, v11_rng.uniform(0.08, 0.35, size=(batch_size,)), 1.0).astype(np.float32)[:, None, None, None]
                    stars_rgb = stars_rgb * to_backend(hdr_s4, xp, dtype=dt)

            tint_rng = np.random.default_rng(self._param_seed_counter + 15101)
            neb_tint = to_backend(
                tint_rng.uniform(0.85, 1.15, size=(batch_size, 3, 1, 1)).astype(np.float32)
                if bg_struct_rgb is not None
                else tint_rng.uniform(0.55, 1.45, size=(batch_size, 3, 1, 1)).astype(np.float32),
                xp,
                dtype=dt,
            )
            gal_tint = to_backend(tint_rng.uniform(0.70, 1.30, size=(batch_size, 3, 1, 1)).astype(np.float32), xp, dtype=dt)
            ped_rgb, ch_gain = self._sample_rgb_channel_regime(tint_rng, batch_size, ped_indep_range=(0.015, 0.11))
            # 50% well-registered RGB (adc=0) + 50% sub-pixel lateral ADC; target always has zero chromatic shift
            adc_on = (tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.50).astype(np.float32)
            adc_dy = to_backend(adc_on * tint_rng.uniform(-0.35, 0.35, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            adc_dx = to_backend(adc_on * tint_rng.uniform(-0.35, 0.35, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            defocus_on = bool(v11_augment and tint_rng.uniform(0.0, 1.0) < 0.40)
            defocus_r = to_backend(tint_rng.uniform(0.0, 0.08, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            defocus_b = to_backend(tint_rng.uniform(0.0, 0.10, size=(batch_size,)).astype(np.float32), xp, dtype=dt)

            fwhm_star = (dt(1.0) - s_star_xp) * fwhm_iso + s_star_xp * fwhm_sharp_star
            iso_star_psf = self._build_isotropic_gaussian_psfs(fwhm_star)
            iso_non_psf = self._build_isotropic_gaussian_psfs(fwhm_iso)
            s_non_3d = s_non_xp[:, None, None]
            c_3d = c_xp[:, None, None]

            in_ch, tgt_ch, nl_ch, st_tgt_ch, gal_ch, neb_ch = [], [], [], [], [], []
            for ch in range(3):
                g_c = ch_gain[:, ch]
                st_c = stars_rgb[:, ch] * g_c * transmission_eff
                ga_c = gal_clean * gal_tint[:, ch] * g_c * transmission_eff
                bg_c = bg_struct_rgb[:, ch] if bg_struct_rgb is not None else bg_struct
                nb_c = bg_c * neb_tint[:, ch] * g_c * transmission_eff + ped_rgb[:, ch]
                non_c = ga_c + nb_c
                deg_nl = self._convolve_spatially_varying(st_c + non_c, corner_psfs, pad_mode="edge")
                if ch == 0:
                    deg_nl = self._shift_subpixel_2d(deg_nl, adc_dy, adc_dx)
                    if defocus_on:
                        deg_nl = self._apply_chromatic_defocus_2d(deg_nl, defocus_r)
                elif ch == 2:
                    deg_nl = self._shift_subpixel_2d(deg_nl, -adc_dy, -adc_dx)
                    if defocus_on:
                        deg_nl = self._apply_chromatic_defocus_2d(deg_nl, defocus_b)
                deg_noisy = self._apply_sensor_noise(deg_nl, p_xp)

                st_tgt = self._convolve_isotropic(st_c, iso_star_psf)
                non_iso = self._convolve_isotropic(non_c, iso_non_psf, pad_mode="edge")
                non_tgt = (dt(1.0) - s_non_3d) * non_iso + s_non_3d * non_c
                dec_full = st_tgt + non_tgt
                tgt_c = (dt(1.0) - c_3d) * deg_nl + c_3d * dec_full

                in_ch.append(deg_noisy)
                tgt_ch.append(tgt_c)
                nl_ch.append(deg_nl)
                st_tgt_ch.append(st_tgt)
                gal_ch.append(ga_c)
                neb_ch.append(nb_c)

            in_rgb = xp.stack(in_ch, axis=1)
            tgt_rgb = xp.stack(tgt_ch, axis=1)
            st_tgt_rgb = xp.stack(st_tgt_ch, axis=1)
            gal_rgb = xp.stack(gal_ch, axis=1)
            star_thresh = dt(0.0025) if v11_augment else dt(0.008)
            star_mask_rgb = (xp.max(st_tgt_rgb, axis=1, keepdims=True) > star_thresh).astype(dt)
            gal_mask_rgb = (xp.max(gal_rgb, axis=1, keepdims=True) > dt(0.004)).astype(dt)

            return {
                "input": _to_torch(in_rgb, xp),
                "target": _to_torch(tgt_rgb, xp),
                "cond_vec": torch.from_numpy(cond_np),
                "psf_map": _to_torch(psf_map, xp),
                "degraded_noiseless": _to_torch(xp.stack(nl_ch, axis=1), xp),
                "stars_target": _to_torch(st_tgt_rgb, xp),
                "galaxies_clean": _to_torch(gal_rgb, xp),
                "nebula_clean": _to_torch(xp.stack(neb_ch, axis=1), xp),
                "star_mask": _to_torch(star_mask_rgb, xp),
                "gal_mask": _to_torch(gal_mask_rgb, xp),
                "star_coords": star_coords,
                "star_fluxes": star_fluxes,
                "galaxy_coords": gal_coords,
                "has_adc": torch.from_numpy((adc_on > 0.5)),
                "params": p_np,
            }

        degraded_nl = self._convolve_spatially_varying(stars_t + nonstellar_clean, corner_psfs, pad_mode="edge")
        degraded_noisy = self._apply_sensor_noise(degraded_nl, p_xp)
        if is_low_snr_neg_np is not None and bool(np.any(is_low_snr_neg_np)):
            # Mild quantization / compression-like step perturbation strictly on dark-corner negative inputs
            q_step = dt(1.0 / 255.0)
            quant_noisy = xp.round(xp.maximum(degraded_noisy, dt(0.0)) / q_step) * q_step
            use_q = (
                is_low_snr_neg_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.5)  # type: ignore[union-attr]
            )
            use_q_xp = to_backend(use_q.astype(np.float32)[:, None, None], xp, dtype=dt)
            degraded_noisy = xp.where(use_q_xp > dt(0.5), quant_noisy, degraded_noisy)

        fwhm_star = (dt(1.0) - s_star_xp) * fwhm_iso + s_star_xp * fwhm_sharp_star
        stars_target = self._convolve_isotropic(stars_t, self._build_isotropic_gaussian_psfs(fwhm_star))
        nonstellar_iso = self._convolve_isotropic(
            nonstellar_clean, self._build_isotropic_gaussian_psfs(fwhm_iso), pad_mode="edge"
        )
        s_non_3d = s_non_xp[:, None, None]
        nonstellar_target = (dt(1.0) - s_non_3d) * nonstellar_iso + s_non_3d * nonstellar_clean
        deconv_full = stars_target + nonstellar_target
        c_3d = c_xp[:, None, None]
        target = (dt(1.0) - c_3d) * degraded_nl + c_3d * deconv_full

        star_thresh = dt(0.0025) if v11_augment else dt(0.008)
        star_mask = (stars_target > star_thresh).astype(dt)
        gal_mask = (gal_t > dt(0.004)).astype(dt)

        def _expand_c(arr: Any) -> torch.Tensor:
            out = arr[:, None, :, :] if cfg.channels == 1 else xp.repeat(arr[:, None, :, :], cfg.channels, axis=1)
            return _to_torch(out, xp)

        return {
            "input": _expand_c(degraded_noisy),
            "target": _expand_c(target),
            "cond_vec": torch.from_numpy(cond_np),
            "psf_map": _to_torch(psf_map, xp),
            "degraded_noiseless": _expand_c(degraded_nl),
            "stars_target": _expand_c(stars_target),
            "galaxies_clean": _expand_c(gal_t),
            "nebula_clean": _expand_c(neb_t),
            "star_mask": _to_torch(star_mask[:, None, :, :], xp),
            "gal_mask": _to_torch(gal_mask[:, None, :, :], xp),
            "star_coords": star_coords,
            "star_fluxes": star_fluxes,
            "galaxy_coords": gal_coords,
            "params": p_np,
        }
