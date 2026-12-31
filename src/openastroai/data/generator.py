"""Online GPU/CPU astrophotography pair generator with CuPy -> DLPack -> PyTorch support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from obscu._common import get_array_module, resolve_dtype, to_backend, to_numpy

from openastroai.optics import (
    WaveOpticsPSFConfig,
    WaveOpticsPSFGenerator,
    apply_bright_star_halos,
)

from .clean_sources import ScientificPatchBank
from .galaxies import ObsCUGalaxyBank
from .priors import sample_degradation_params, sample_optics_params
from .scene_ops import (
    apply_chromatic_defocus_2d,
    apply_sensor_noise,
    build_analytic_corner_psfs,
    build_radial_coma_corner_psfs,
    compute_corner_psf_moments,
    expand_channels_to_torch,
    fft_convolve,
    get_corner_weights,
    measure_psf_metrics,
    measure_snr_db,
    resolve_compute_backend as _resolve_compute_backend,
    sample_rgb_channel_regime,
    scatter_add as _scatter_add,
    shift_subpixel_2d,
    to_torch as _to_torch,
    xp_rng as _xp_rng,
)
from .task_batches import (
    generate_deconv_batch as _generate_deconv_batch,
    generate_starsep_batch as _generate_starsep_batch,
)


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

        xp, dt = self.xp, self.dt
        h = w = int(cfg.image_size)
        r = int(cfg.psf_kernel_size) // 2

        ky = xp.fft.fftfreq(h).astype(dt)[:, None]
        kx = xp.fft.fftfreq(w).astype(dt)[None, :]
        k_rad = xp.sqrt(kx * kx + ky * ky)
        neb_filter = xp.where(k_rad > 0, (xp.maximum(k_rad, dt(1.0 / max(h, w))) ** dt(-1.65)), dt(0.0))
        neb_filter = neb_filter / xp.maximum(xp.sqrt(xp.mean(neb_filter * neb_filter)), dt(1e-6))
        self._neb_filter = neb_filter[None, :, :]

        offs = xp.arange(-r, r + 1, dtype=dt)
        ky_grid, kx_grid = xp.meshgrid(offs, offs, indexing="ij")
        self._psf_ky = ky_grid[None, None, None, :, :]
        self._psf_kx = kx_grid[None, None, None, :, :]

        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(cfg.streak_taps)
        self._streak_t = to_backend(0.5 * gl_nodes, xp, dtype=dt).reshape(1, 1, cfg.streak_taps, 1, 1)
        self._streak_w = to_backend(0.5 * gl_weights, xp, dtype=dt).reshape(1, 1, cfg.streak_taps, 1, 1)

        self._corner_xy = (
            to_backend([-1.0, 1.0, -1.0, 1.0], xp, dtype=dt),
            to_backend([-1.0, -1.0, 1.0, 1.0], xp, dtype=dt),
        )

        self.galaxy_bank = ObsCUGalaxyBank.build(
            n_bank=64, stamp_size=17, seed=cfg.seed, backend=self.resolved_backend, dtype=cfg.dtype
        )
        self._gal_dy, self._gal_dx = self._make_stamp_offsets(self.galaxy_bank.stamp_size)

        sep_stamp = min(49, max(17, (int(cfg.image_size) - 12) | 1))
        self.starsep_galaxy_bank = ObsCUGalaxyBank.build(
            n_bank=64, stamp_size=sep_stamp, seed=cfg.seed + 100,
            backend=self.resolved_backend, dtype=cfg.dtype, resolved_mode=True,
        )
        self._sep_gal_dy, self._sep_gal_dx = self._make_stamp_offsets(sep_stamp)

    def _make_stamp_offsets(self, stamp_size: int) -> tuple[Any, Any]:
        half = stamp_size // 2
        gy, gx = self.xp.meshgrid(
            self.xp.arange(-half, half + 1, dtype=self.xp.int64),
            self.xp.arange(-half, half + 1, dtype=self.xp.int64),
            indexing="ij",
        )
        return gy.ravel(), gx.ravel()

    def _sample_params_xp(
        self,
        batch_size: int,
        params: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if params is None:
            self._param_seed_counter += 1
            raw_np = (
                sample_optics_params(batch_size, seed=self._param_seed_counter, method="lhs")
                if self.config.psf_mode == "wave_optics"
                else sample_degradation_params(batch_size, seed=self._param_seed_counter, method="lhs")
            )
        else:
            raw_np = {
                k: np.broadcast_to(np.asarray(to_numpy(v), dtype=np.float64), (batch_size,)).copy()
                for k, v in params.items()
            }
        xp_dict = {k: to_backend(v, self.xp, dtype=self.dt) for k, v in raw_np.items()}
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
        xp, dt = self.xp, self.dt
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
        flux = dt(soft_knee) * xp.tanh((dt(raw_base) * (u_lum ** dt(-1.25))) / dt(soft_knee))

        t_col = self.rng.uniform(0.0, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
        r_bb = dt(0.40) + dt(1.25) * t_col
        g_bb = dt(0.85) + dt(0.30) * (dt(1.0) - xp.abs(dt(2.0) * t_col - dt(1.0)))
        b_bb = dt(1.65) - dt(1.30) * t_col
        sho_mask = self.rng.uniform(0.0, 1.0, size=(batch_size, n_stars)) < dt(0.45)
        col_weights = (
            xp.where(sho_mask, self.rng.uniform(0.30, 1.80, size=(batch_size, n_stars)).astype(dt), r_bb),
            xp.where(sho_mask, self.rng.uniform(0.30, 1.80, size=(batch_size, n_stars)).astype(dt), g_bb),
            xp.where(sho_mask, self.rng.uniform(0.30, 1.80, size=(batch_size, n_stars)).astype(dt), b_bb),
        )

        ix = xp.floor(sx).astype(xp.int64)
        iy = xp.floor(sy).astype(xp.int64)
        fx, fy = sx - ix.astype(dt), sy - iy.astype(dt)
        base_idx = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None] + iy * w + ix

        ch_layers = []
        for cw in col_weights:
            cf = flux * cw
            flat = xp.zeros((batch_size * h * w,), dtype=dt)
            _scatter_add(xp, flat, base_idx.ravel(), (cf * (dt(1.0) - fx) * (dt(1.0) - fy)).ravel())
            _scatter_add(xp, flat, (base_idx + 1).ravel(), (cf * fx * (dt(1.0) - fy)).ravel())
            _scatter_add(xp, flat, (base_idx + w).ravel(), (cf * (dt(1.0) - fx) * fy).ravel())
            _scatter_add(xp, flat, (base_idx + w + 1).ravel(), (cf * fx * fy).ravel())
            ch_layers.append(flat.reshape(batch_size, h, w))

        coords_np = np.stack([to_numpy(sy), to_numpy(sx)], axis=-1).astype(np.float64)
        return xp.stack(ch_layers, axis=1), coords_np, to_numpy(flux).astype(np.float64)

    def _sample_bg_struct(
        self,
        nebula: Any,
        batch_size: int,
        *,
        gate_mask: Any | None = None,
    ) -> tuple[Any, Any | None]:
        """Mix optional clean real-sky patches into ``nebula``, preserving 3-band RGB color when present."""
        xp, dt, cfg = self.xp, self.dt, self.config
        if self.patch_bank is None:
            return nebula, None
        self._param_seed_counter += 1
        patches = self.patch_bank.sample_batch(
            batch_size, cfg.image_size, seed=self._param_seed_counter, xp=xp, dtype=cfg.dtype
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
        return apply_chromatic_defocus_2d(img_bhw, alpha_b, self.xp, self.dt)

    def _sample_rgb_channel_regime(
        self,
        rng: np.random.Generator,
        batch_size: int,
        *,
        ped_indep_range: tuple[float, float] = (0.02, 0.11),
    ) -> tuple[Any, Any]:
        return sample_rgb_channel_regime(rng, batch_size, self.xp, self.dt, ped_indep_range=ped_indep_range)

    def _shift_subpixel_2d(self, img_bhw: Any, dy_b: Any, dx_b: Any) -> Any:
        return shift_subpixel_2d(img_bhw, dy_b, dx_b, self.xp, self.dt)

    def _build_psf_prior_map(self, corner_psfs: Any, h: int, w: int, *, add_noise: bool = True) -> Any:
        """Compute smooth 2D ``(B, 3, H, W)`` spatial PSF prior map ``[fwhm_px/8, e1, e2]``."""
        xp, dt = self.xp, self.dt
        b = int(corner_psfs.shape[0])
        fwhm_c, e1_c, e2_c = compute_corner_psf_moments(corner_psfs, self._psf_kx, self._psf_ky, xp, dt)
        fwhm_c = xp.clip(fwhm_c, dt(0.8), dt(12.0))
        if add_noise:
            fwhm_c = xp.clip(fwhm_c * (dt(1.0) + dt(0.04) * self.rng.standard_normal((b, 4)).astype(dt)), dt(0.8), dt(12.0))
            e1_c = xp.clip(e1_c + dt(0.025) * self.rng.standard_normal((b, 4)).astype(dt), dt(-0.85), dt(0.85))
            e2_c = xp.clip(e2_c + dt(0.025) * self.rng.standard_normal((b, 4)).astype(dt), dt(-0.85), dt(0.85))

        cw = get_corner_weights(self._corner_weights, h, w, xp, dt)[None, :, :, :]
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
        xp, dt = self.xp, self.dt
        h = w = int(self.config.image_size)
        cache = self._canvas_cache if canvas_cache is None else canvas_cache
        canvas_flat = cache.get(batch_size)
        if canvas_flat is None:
            canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
            cache[batch_size] = canvas_flat
        else:
            canvas_flat.fill(dt(0.0))

        if n_stars <= 0:
            return (
                canvas_flat.reshape(batch_size, h, w),
                np.empty((batch_size, 0, 2), dtype=np.float64),
                np.empty((batch_size, 0), dtype=np.float64),
            )

        sx = self.rng.uniform(4.0, float(w - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        sy = self.rng.uniform(4.0, float(h - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        u_lum = self.rng.uniform(0.015, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
        flux = dt(soft_knee) * xp.tanh((dt(raw_base) * (u_lum ** dt(-1.25))) / dt(soft_knee))

        ix = xp.floor(sx).astype(xp.int64)
        iy = xp.floor(sy).astype(xp.int64)
        fx, fy = sx - ix.astype(dt), sy - iy.astype(dt)
        base_idx = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None] + iy * w + ix
        _scatter_add(xp, canvas_flat, base_idx.ravel(), (flux * (1.0 - fx) * (1.0 - fy)).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + 1).ravel(), (flux * fx * (1.0 - fy)).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + w).ravel(), (flux * (1.0 - fx) * fy).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + w + 1).ravel(), (flux * fx * fy).ravel())

        coords_np = np.stack([to_numpy(sy), to_numpy(sx)], axis=-1).astype(np.float64)
        return canvas_flat.reshape(batch_size, h, w), coords_np, np.asarray(to_numpy(flux), dtype=np.float64)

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
        xp, dt, cfg = self.xp, self.dt, self.config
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

        if n_gal <= 0:
            return canvas_flat.reshape(batch_size, h, w), np.empty((batch_size, 0, 2), dtype=np.float64)

        sg = gal_bank.stamp_size
        half_g = sg // 2
        bank_idx = self.rng.integers(0, int(gal_bank.stamps.shape[0]), size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        gx = self.rng.integers(half_g + 4, w - half_g - 4, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        gy = self.rng.integers(half_g + 4, h - half_g - 4, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        scale = self.rng.uniform(0.5, 1.8, size=(batch_size, n_gal)).astype(dt, copy=False) * dt(cfg.galaxy_flux_scale)

        stamps = gal_bank.stamps[bank_idx].reshape(batch_size, n_gal, sg * sg) * scale[:, :, None]
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]
        pix_idx = batch_offsets[:, :, None] + (gy[:, :, None] + dy[None, None, :]) * w + (gx[:, :, None] + dx[None, None, :])
        _scatter_add(xp, canvas_flat, pix_idx.ravel(), stamps.ravel())
        coords_np = np.stack([to_numpy(gy), to_numpy(gx)], axis=-1).astype(np.float64)
        return canvas_flat.reshape(batch_size, h, w), coords_np

    def _render_stars_and_galaxies(self, batch_size: int) -> Any:
        stars_2d, _, _ = self._render_stars_layer(batch_size, int(self.config.n_stars_per_image))
        gal_2d, _ = self._render_galaxies_layer(batch_size, int(self.config.n_galaxies_per_image))
        return stars_2d + gal_2d

    def _render_nebula_and_dust(self, batch_size: int) -> tuple[Any, Any]:
        xp, dt, cfg = self.xp, self.dt, self.config
        h = w = int(cfg.image_size)
        spec = xp.empty((batch_size, h, w), dtype=self.c_dt)
        spec.real = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False) * self._neb_filter
        spec.imag = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False) * self._neb_filter
        spatial = xp.fft.ifft2(spec)
        neb_raw, dust_raw = spatial.real, spatial.imag

        neb_std = xp.maximum(xp.std(neb_raw, axis=(-2, -1), keepdims=True), dt(1e-6))
        neb = xp.maximum(neb_raw / neb_std + dt(0.35), dt(0.0)) * dt(cfg.nebula_strength)
        dust_std = xp.maximum(xp.std(dust_raw, axis=(-2, -1), keepdims=True), dt(1e-6))
        transmission = xp.exp(-xp.maximum(dust_raw / dust_std - dt(0.25), dt(0.0)) * dt(cfg.dust_strength))
        return neb, transmission

    def _build_corner_psfs(self, batch_size: int, p: Mapping[str, Any]) -> Any:
        return build_analytic_corner_psfs(
            batch_size, p, self._corner_xy, self._psf_kx, self._psf_ky,
            self._streak_t, self._streak_w, self.rng, self.xp, self.dt,
        )

    def _build_isotropic_gaussian_psfs(self, fwhm_px: Any) -> Any:
        xp, dt = self.xp, self.dt
        fwhm = xp.maximum(to_backend(fwhm_px, xp, dtype=dt).reshape(-1, 1, 1), dt(0.5))
        sigma = fwhm / dt(2.354820045)
        kx, ky = self._psf_kx[0, 0], self._psf_ky[0, 0]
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
        return build_radial_coma_corner_psfs(
            batch_size, fwhm_np, ell_np, coma_np, self._corner_xy,
            self._psf_kx, self._psf_ky, self.rng, self.xp, self.dt, coherent_tilt=coherent_tilt,
        )

    def _fft_convolve(self, layers: Any, kernels: Any, pad_mode: str) -> Any:
        return fft_convolve(layers, kernels, pad_mode, self._psf_buf_cache, self.xp, self.dt)

    def _convolve_spatially_varying(self, clean: Any, corner_psfs: Any, *, pad_mode: str = "zero") -> Any:
        h, w = clean.shape[-2:]
        weights = get_corner_weights(self._corner_weights, h, w, self.xp, self.dt)
        return self._fft_convolve(clean[:, None] * weights, corner_psfs, pad_mode)

    def _convolve_isotropic(self, clean: Any, kernels_bkk: Any, *, pad_mode: str = "zero") -> Any:
        return self._fft_convolve(clean, kernels_bkk, pad_mode)

    def _apply_sensor_noise(
        self,
        noiseless: Any,
        p: Mapping[str, Any],
        *,
        sig_rms_override: Any | None = None,
        v22_structured_noise: bool = False,
        structured_mask: np.ndarray | None = None,
    ) -> Any:
        seed = self._param_seed_counter + 22101
        if v22_structured_noise:
            self._param_seed_counter += 1
        return apply_sensor_noise(
            noiseless, p, self.rng, self.xp, self.dt,
            enable_correlated_noise=self.config.enable_correlated_noise,
            sig_rms_override=sig_rms_override,
            v22_structured_noise=v22_structured_noise,
            structured_mask=structured_mask,
            structured_seed=seed,
        )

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
        xp, dt, cfg = self.xp, self.dt, self.config

        p_xp, p_np = self._sample_params_xp(batch_size, params)
        v11_rng = np.random.default_rng(self._param_seed_counter + 3101) if v11_augment else None
        v11_pinpoint_np = (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.40) if v11_rng is not None else None
        if v11_pinpoint_np is not None and "seeing_fwhm_px" in p_np:
            p_np["seeing_fwhm_px"] = np.where(
                v11_pinpoint_np, v11_rng.uniform(0.95, 2.0, size=(batch_size,)), p_np["seeing_fwhm_px"]  # type: ignore[union-attr]
            )
            p_xp["seeing_fwhm_px"] = to_backend(p_np["seeing_fwhm_px"], xp, dtype=dt)

        point_sources = self._render_stars_and_galaxies(batch_size)
        if v11_pinpoint_np is not None:
            stars_pin, _, _ = self._render_stars_layer(
                batch_size, max(32, int(cfg.n_stars_per_image // 2)), raw_base=0.14, soft_knee=4.0
            )
            point_sources = point_sources + stars_pin * to_backend(v11_pinpoint_np.astype(np.float32)[:, None, None], xp, dtype=dt)

        if cfg.enable_halos and "halo_strength" in p_xp:
            point_sources = apply_bright_star_halos(
                point_sources, p_xp["halo_strength"], p_xp.get("halo_radius_px", dt(16.0)), xp=xp, dtype=cfg.dtype
            )

        nebula, transmission = self._render_nebula_and_dust(batch_size)
        if v11_pinpoint_np is not None:
            dust_boost_np = np.where(v11_pinpoint_np, v11_rng.uniform(1.15, 1.85, size=(batch_size,)), 1.0).astype(np.float32)  # type: ignore[union-attr]
            transmission = transmission ** to_backend(dust_boost_np[:, None, None], xp, dtype=dt)

        bg_struct, _ = self._sample_bg_struct(nebula, batch_size)
        clean_2d = (point_sources + bg_struct) * transmission + dt(cfg.sky_pedestal)

        corner_psfs = (
            self.wave_optics.generate_corner_psfs(batch_size, p_xp, self.rng)
            if self.wave_optics is not None
            else self._build_corner_psfs(batch_size, p_xp)
        )
        noiseless_2d = self._convolve_spatially_varying(clean_2d, corner_psfs, pad_mode="edge")
        noiseless_2d *= xp.sum(clean_2d, axis=(-2, -1), keepdims=True) / xp.maximum(
            xp.sum(noiseless_2d, axis=(-2, -1), keepdims=True), dt(1e-12)
        )

        struct_mask_np: np.ndarray | None = None
        if v22_augment and structured_prob is not None:
            sp_rng = np.random.default_rng(self._param_seed_counter + 22199)
            self._param_seed_counter += 1
            struct_mask_np = sp_rng.uniform(0.0, 1.0, size=(batch_size,)) < float(structured_prob)
        degraded_2d = self._apply_sensor_noise(
            noiseless_2d, p_xp, v22_structured_noise=v22_augment, structured_mask=struct_mask_np
        )

        result: dict[str, Any] = {
            "clean": expand_channels_to_torch(clean_2d, cfg.channels, xp),
            "degraded": expand_channels_to_torch(degraded_2d, cfg.channels, xp),
            "params": p_np,
        }
        if struct_mask_np is not None:
            result["has_structured"] = torch.from_numpy(struct_mask_np.astype(bool))
        if return_psf:
            result["psf_kernels"] = corner_psfs
        if return_noiseless:
            result["degraded_noiseless"] = expand_channels_to_torch(noiseless_2d, cfg.channels, xp)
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
        return _generate_starsep_batch(
            self,
            batch_size,
            params=params,
            snr_range=snr_range,
            n_stars_override=n_stars_override,
            n_galaxies_override=n_galaxies_override,
            v11_augment=v11_augment,
            v22_augment=v22_augment,
        )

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
        return _generate_deconv_batch(
            self,
            batch_size,
            params=params,
            snr_range=snr_range,
            n_stars_override=n_stars_override,
            n_galaxies_override=n_galaxies_override,
            cond_override=cond_override,
            analytic_mix_prob=analytic_mix_prob,
            force_extreme_corners=force_extreme_corners,
            nebula_scale=nebula_scale,
            v11_augment=v11_augment,
            v22_augment=v22_augment,
        )


__all__ = [
    "AstroDegradationConfig",
    "OnlineAstroPairGenerator",
    "measure_psf_metrics",
    "measure_snr_db",
]
