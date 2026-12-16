"""Latin-Hypercube degradation priors built on ``obscu.sbi``."""

from __future__ import annotations

import math
from typing import Any

from obscu.sbi import ParameterPrior, sample_prior


def default_degradation_priors() -> tuple[ParameterPrior, ...]:
    """Return physical degradation priors covering FWHM, ellipticity, coma, guiding, and SNR."""
    return (
        ParameterPrior("fwhm_px", 1.5, 7.5, "uniform"),
        ParameterPrior("ellipticity", 0.0, 0.75, "uniform"),
        ParameterPrior("psf_angle_rad", 0.0, math.pi, "uniform"),
        ParameterPrior("coma_strength", 0.0, 0.45, "uniform"),
        ParameterPrior("guide_len_px", 0.0, 3.5, "uniform"),
        ParameterPrior("guide_angle_rad", 0.0, math.pi, "uniform"),
        ParameterPrior("snr_db", 3.0, 40.0, "uniform"),
        ParameterPrior("read_noise_frac", 0.05, 0.50, "uniform"),
        ParameterPrior("banding_frac", 0.0, 0.25, "uniform"),
    )


def default_optics_priors() -> tuple[ParameterPrior, ...]:
    """Return physical wave-optics, atmospheric seeing, guiding, halo, and correlated-noise priors."""
    return (
        ParameterPrior("seeing_fwhm_px", 1.2, 6.2, "uniform"),
        ParameterPrior("obstruction_ratio", 0.0, 0.38, "uniform"),
        ParameterPrior("vane_choice", 0.0, 3.0, "uniform"),
        ParameterPrior("vane_angle_rad", 0.0, 0.5 * math.pi, "uniform"),
        ParameterPrior("vignette_strength", 0.0, 0.16, "uniform"),
        ParameterPrior("defocus_waves", -0.35, 0.35, "uniform"),
        ParameterPrior("field_curvature_waves", -0.25, 0.25, "uniform"),
        ParameterPrior("tilt_x_waves", -0.25, 0.25, "uniform"),
        ParameterPrior("tilt_y_waves", -0.25, 0.25, "uniform"),
        ParameterPrior("astig_field_waves", 0.0, 0.30, "uniform"),
        ParameterPrior("coma_field_waves", 0.0, 0.35, "uniform"),
        ParameterPrior("trefoil_waves", -0.18, 0.18, "uniform"),
        ParameterPrior("spherical_waves", -0.18, 0.18, "uniform"),
        ParameterPrior("chrom_defocus_waves", 0.0, 0.25, "uniform"),
        ParameterPrior("adc_shift_px", 0.0, 1.2, "uniform"),
        ParameterPrior("adc_angle_rad", 0.0, math.pi, "uniform"),
        ParameterPrior("guide_drift_px", 0.0, 2.8, "uniform"),
        ParameterPrior("guide_angle_rad", 0.0, math.pi, "uniform"),
        ParameterPrior("guide_pe_amp_px", 0.0, 0.8, "uniform"),
        ParameterPrior("guide_jitter_px", 0.0, 0.6, "uniform"),
        ParameterPrior("halo_strength", 0.0, 0.03, "uniform"),
        ParameterPrior("halo_radius_px", 10.0, 24.0, "uniform"),
        ParameterPrior("snr_db", 3.0, 40.0, "uniform"),
        ParameterPrior("read_noise_frac", 0.05, 0.50, "uniform"),
        ParameterPrior("banding_frac", 0.0, 0.25, "uniform"),
        ParameterPrior("corr_noise_strength", 0.0, 0.75, "uniform"),
    )


def sample_degradation_params(
    n_samples: int,
    *,
    seed: int = 0,
    method: str = "lhs",
    priors: tuple[ParameterPrior, ...] | None = None,
) -> dict[str, Any]:
    """Sample optical and sensor degradation parameters via ``obscu.sbi.sample_prior``."""
    active_priors = default_degradation_priors() if priors is None else priors
    theta = sample_prior(active_priors, n_samples, seed=seed, method=method)
    return {prior.name: theta[:, idx] for idx, prior in enumerate(active_priors)}


def sample_optics_params(
    n_samples: int,
    *,
    seed: int = 0,
    method: str = "lhs",
    priors: tuple[ParameterPrior, ...] | None = None,
) -> dict[str, Any]:
    """Sample physical wave-optics and sensor noise parameters via ``obscu.sbi.sample_prior``."""
    active_priors = default_optics_priors() if priors is None else priors
    theta = sample_prior(active_priors, n_samples, seed=seed, method=method)
    return {prior.name: theta[:, idx] for idx, prior in enumerate(active_priors)}
