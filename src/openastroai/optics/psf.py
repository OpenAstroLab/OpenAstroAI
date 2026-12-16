"""GPU wave-optics PSF engine: pupil diffraction, polychromatic dispersion, Kolmogorov OTF, and 2D guiding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from obscu._common import resolve_dtype, to_backend

from .pupil import build_pupil_amplitude, get_optics_xp
from .zernike import ZernikeBasis, compute_field_zernike_coeffs


@dataclass(frozen=True)
class WaveOpticsPSFConfig:
    """Configuration for GPU Fourier-optics PSF synthesis."""

    grid_size: int = 64
    kernel_size: int = 33
    oversampling: float = 2.5
    n_wavelengths: int = 3
    guiding_samples: int = 7
    backend: str = "auto"
    dtype: str = "float32"


class WaveOpticsPSFGenerator:
    """Batched GPU/CPU Fourier-optics PSF generator (zero PyTorch dependency)."""

    def __init__(self, config: WaveOpticsPSFConfig | None = None) -> None:
        self.config = config or WaveOpticsPSFConfig()
        cfg = self.config
        if cfg.kernel_size % 2 == 0 or cfg.kernel_size > cfg.grid_size:
            raise ValueError(
                f"kernel_size ({cfg.kernel_size}) must be odd and <= grid_size ({cfg.grid_size})"
            )
        self.xp = get_optics_xp(cfg.backend)
        self.dt = resolve_dtype(cfg.dtype, self.xp)
        xp = self.xp
        dt = self.dt

        self.zernike = ZernikeBasis(
            cfg.grid_size,
            cfg.oversampling,
            backend=cfg.backend,
            dtype=cfg.dtype,
        )

        # rfft2 spatial frequency grid in cycles/pixel for (G, G // 2 + 1)
        uy = xp.fft.fftfreq(cfg.grid_size).astype(dt)[:, None]
        ux = xp.fft.rfftfreq(cfg.grid_size).astype(dt)[None, :]
        self._uy = uy
        self._ux = ux
        self._u_mag = xp.sqrt(ux * ux + uy * uy)

        # Broadband wavelength weights & relative lambda shifts
        if cfg.n_wavelengths == 1:
            lams = np.array([1.0], dtype=np.float64)
            wts = np.array([1.0], dtype=np.float64)
        elif cfg.n_wavelengths == 3:
            lams = np.array([0.90, 1.00, 1.12], dtype=np.float64)
            wts = np.array([0.25, 0.50, 0.25], dtype=np.float64)
        else:
            lams = np.linspace(0.88, 1.14, cfg.n_wavelengths, dtype=np.float64)
            wts = np.exp(-0.5 * ((lams - 1.0) / 0.12) ** 2)
            wts /= np.sum(wts)
        self._lam_rel = to_backend(lams, xp, dtype=dt)
        self._lam_weights = to_backend(wts, xp, dtype=dt)

        # Precompute 4-corner unit field coordinates
        self._corner_xy = (
            to_backend([-1.0, 1.0, -1.0, 1.0], xp, dtype=dt),
            to_backend([-1.0, -1.0, 1.0, 1.0], xp, dtype=dt),
        )

    def compute_monochromatic_psf(
        self,
        pupil_amp: Any,
        wavefront_waves: Any,
        *,
        crop_to_kernel: bool = False,
        return_parseval: bool = False,
    ) -> Any:
        """Compute diffraction PSF ``|fft2(A * exp(i 2pi W))|^2`` for exact physics checks."""
        xp = self.xp
        dt = self.dt
        amp = to_backend(pupil_amp, xp, dtype=dt)
        wf = to_backend(wavefront_waves, xp, dtype=dt)
        c_dt = xp.complex64 if dt == xp.float32 else xp.complex128
        two_pi = dt(2.0 * np.pi)
        phase = two_pi * wf
        complex_pupil = xp.empty(amp.shape, dtype=c_dt)
        complex_pupil.real = amp * xp.cos(phase)
        complex_pupil.imag = amp * xp.sin(phase)
        field = xp.fft.fft2(complex_pupil, axes=(-2, -1))
        intensity_raw = field.real * field.real + field.imag * field.imag
        centered = xp.fft.fftshift(intensity_raw, axes=(-2, -1))

        if crop_to_kernel:
            g = self.config.grid_size
            r = self.config.kernel_size // 2
            c = g // 2
            centered = centered[..., c - r : c + r + 1, c - r : c + r + 1]

        psf = centered / xp.maximum(xp.sum(centered, axis=(-2, -1), keepdims=True), dt(1e-12))
        if not return_parseval:
            return psf

        pupil_energy = xp.sum(amp * amp, axis=(-2, -1))
        focal_energy = xp.sum(intensity_raw, axis=(-2, -1)) / dt(self.config.grid_size ** 2)
        return {
            "psf": psf,
            "pupil_energy": pupil_energy,
            "focal_energy": focal_energy,
        }

    def compute_kolmogorov_otf(self, seeing_fwhm_px: Any) -> Any:
        """Long-exposure Kolmogorov atmospheric OTF ``exp(-3.44 (u / f0)^(5/3))``."""
        xp = self.xp
        dt = self.dt
        fwhm = to_backend(seeing_fwhm_px, xp, dtype=dt)
        if fwhm.ndim == 1:
            fwhm = fwhm[:, None, None, None]
        elif fwhm.ndim == 2:
            fwhm = fwhm[:, :, None, None]

        # theta_fwhm = 0.976 * lambda / r0  =>  lambda * u / r0 = fwhm_px * u_px / 0.976
        arg = (fwhm * self._u_mag[None, None, :, :]) / dt(0.976)
        otf = xp.exp(-dt(3.44) * (arg ** dt(5.0 / 3.0)))
        return xp.where(fwhm > dt(1e-3), otf, dt(1.0))

    def compute_guiding_otf(
        self,
        guide_drift_px: Any,
        guide_angle_rad: Any,
        guide_pe_amp_px: Any,
        guide_jitter_px: Any,
        rng: Any,
    ) -> Any:
        """2D mount guiding OTF combining linear drift, periodic error, and wind jitter."""
        xp = self.xp
        dt = self.dt
        m = self.config.guiding_samples
        drift = to_backend(guide_drift_px, xp, dtype=dt)[:, None]
        ang = to_backend(guide_angle_rad, xp, dtype=dt)[:, None]
        pe_amp = to_backend(guide_pe_amp_px, xp, dtype=dt)[:, None]
        jitter = to_backend(guide_jitter_px, xp, dtype=dt)[:, None]

        b = int(drift.shape[0])
        t = xp.linspace(dt(-0.5), dt(0.5), m, dtype=dt)[None, :]  # (1, M)
        ca = xp.cos(ang)
        sa = xp.sin(ang)

        # Longitudinal drift + sinusoidal worm periodic error + random wind jitter
        s_long = drift * t + jitter * rng.standard_normal((b, m)).astype(dt, copy=False)
        s_perp = pe_amp * xp.sin(dt(2.0 * np.pi) * t) + jitter * rng.standard_normal((b, m)).astype(dt, copy=False)

        dx = (ca * s_long - sa * s_perp)[:, None, None, :]  # (B, 1, 1, M)
        dy = (sa * s_long + ca * s_perp)[:, None, None, :]  # (B, 1, 1, M)

        phase = -dt(2.0 * np.pi) * (
            self._ux[None, :, :, None] * dx + self._uy[None, :, :, None] * dy
        )  # (B, G, G//2+1, M)
        c_dt = xp.complex64 if dt == xp.float32 else xp.complex128
        otf = xp.empty((b, 1, self.config.grid_size, self.config.grid_size // 2 + 1), dtype=c_dt)
        otf.real = xp.mean(xp.cos(phase), axis=-1)[:, None, :, :]
        otf.imag = xp.mean(xp.sin(phase), axis=-1)[:, None, :, :]
        return otf

    def generate_corner_psfs(
        self,
        batch_size: int,
        params: Mapping[str, Any],
        rng: Any,
    ) -> Any:
        """Synthesize ``(B, 4, kernel_size, kernel_size)`` normalized physical PSFs."""
        xp = self.xp
        dt = self.dt
        cfg = self.config
        g = cfg.grid_size
        k = cfg.kernel_size
        r = k // 2
        c = g // 2

        def _p(name: str, default: float = 0.0) -> Any:
            val = params.get(name, default)
            arr = to_backend(val, xp, dtype=dt)
            if arr.ndim == 0:
                return xp.full((batch_size,), arr, dtype=dt)
            return arr

        # Optical axis randomization within [-0.30, 0.30]
        oc_x = rng.uniform(-0.30, 0.30, size=(batch_size, 1)).astype(dt, copy=False)
        oc_y = rng.uniform(-0.30, 0.30, size=(batch_size, 1)).astype(dt, copy=False)
        cx, cy = self._corner_xy

        # Map vane_choice in [0, 3) -> {0, 3, 4} vanes
        vane_choice = _p("vane_choice", 0.0)
        n_vanes = xp.where(
            vane_choice < dt(1.0),
            dt(0.0),
            xp.where(vane_choice < dt(2.0), dt(3.0), dt(4.0)),
        )[:, None]

        # Off-axis cat's-eye vignetting proportional to field offset
        vig_scale = _p("vignette_strength", 0.10)[:, None]
        vig_x = vig_scale * (cx[None, :] - oc_x)
        vig_y = vig_scale * (cy[None, :] - oc_y)

        amp = build_pupil_amplitude(
            grid_size=g,
            oversampling=cfg.oversampling,
            obstruction_ratio=_p("obstruction_ratio", 0.0)[:, None],
            n_vanes=n_vanes,
            vane_width_frac=dt(0.03),
            vane_angle_rad=_p("vane_angle_rad", 0.0)[:, None],
            vane_curvature=_p("vane_curvature", 0.0)[:, None],
            curved_cable_frac=_p("curved_cable_frac", 0.0)[:, None],
            vignette_shift_x=vig_x,
            vignette_shift_y=vig_y,
            backend=cfg.backend,
            dtype=cfg.dtype,
        )  # (B, 4, G, G)

        coeffs = compute_field_zernike_coeffs(
            params,
            self._corner_xy,
            (oc_x, oc_y),
            xp=xp,
            dtype=cfg.dtype,
        )  # (B, 4, 8)
        w0 = self.zernike.evaluate_wavefront(coeffs)  # (B, 4, G, G)

        chrom_def = _p("chrom_defocus_waves", 0.0)[:, None, None, None]
        adc_shift = _p("adc_shift_px", 0.0)[:, None, None, None]
        adc_ang = _p("adc_angle_rad", 0.0)[:, None, None, None]
        # Convert lateral pixel shift into Zernike/linear pupil tilt in waves:
        # 1 wave of peak-to-edge tilt shifts focal spot by oversampling px -> tilt_waves = shift / (2 * Q)
        adc_tilt_dir = self.zernike.x_norm[None, None, :, :] * xp.cos(adc_ang) + self.zernike.y_norm[None, None, :, :] * xp.sin(adc_ang)

        two_pi = dt(2.0 * np.pi)
        c_dt = xp.complex64 if dt == xp.float32 else xp.complex128
        d_lams = (self._lam_rel - dt(1.0))[:, None, None, None, None]  # (W, 1, 1, 1, 1)
        w_all = (
            w0[None, ...]
            + (chrom_def[None, ...] * d_lams) * self.zernike.z4[None, None, None, :, :]
            + (adc_shift[None, ...] * d_lams / dt(2.0 * cfg.oversampling)) * adc_tilt_dir[None, ...]
        )  # (W, B, 4, G, G)
        phase_all = two_pi * w_all
        pupil_c = xp.empty(phase_all.shape, dtype=c_dt)
        pupil_c.real = amp[None, ...] * xp.cos(phase_all)
        pupil_c.imag = amp[None, ...] * xp.sin(phase_all)
        field_all = xp.fft.fft2(pupil_c, axes=(-2, -1))
        intensity_all = field_all.real * field_all.real + field_all.imag * field_all.imag
        intensity_sum = xp.sum(
            intensity_all * self._lam_weights[:, None, None, None, None],
            axis=0,
        )

        # Convolve with atmospheric Kolmogorov OTF & 2D guiding OTF in Fourier domain (peak remains at (0,0))
        otf_atm = self.compute_kolmogorov_otf(_p("seeing_fwhm_px", 2.5))
        otf_guide = self.compute_guiding_otf(
            _p("guide_drift_px", 0.0),
            _p("guide_angle_rad", 0.0),
            _p("guide_pe_amp_px", 0.0),
            _p("guide_jitter_px", 0.0),
            rng,
        )
        psf_fft = xp.fft.rfft2(intensity_sum, axes=(-2, -1))
        psf_full = xp.fft.irfft2(psf_fft * otf_atm * otf_guide, s=(g, g), axes=(-2, -1))

        # Gather centered (K, K) directly from unshifted (0,0)-peaked array via 4 quadrant slices
        # Equivalent to fftshift(psf_full)[..., c-r:c+r+1, c-r:c+r+1] with zero full-array shift copy
        # Note: in unshifted layout, negative offsets [-r..-1] live at [g-r..g-1] and [0..r] at [0..r].
        psf_crop = xp.empty((batch_size, 4, k, k), dtype=dt)
        psf_crop[:, :, :r, :r] = psf_full[:, :, g - r :, g - r :]
        psf_crop[:, :, :r, r:] = psf_full[:, :, g - r :, : r + 1]
        psf_crop[:, :, r:, :r] = psf_full[:, :, : r + 1, g - r :]
        psf_crop[:, :, r:, r:] = psf_full[:, :, : r + 1, : r + 1]

        psf_crop = xp.maximum(psf_crop, dt(0.0))
        return psf_crop / xp.maximum(xp.sum(psf_crop, axis=(-2, -1), keepdims=True), dt(1e-12))
