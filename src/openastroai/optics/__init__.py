"""Decoupled physical wave-optics simulation package (pure NumPy/CuPy, zero PyTorch)."""

from .halos import apply_bright_star_halos, apply_long_diffraction_spikes
from .psf import WaveOpticsPSFConfig, WaveOpticsPSFGenerator
from .pupil import PupilConfig, build_pupil_amplitude, get_optics_xp
from .zernike import FieldAberrationParams, ZernikeBasis, compute_field_zernike_coeffs

__all__ = [
    "FieldAberrationParams",
    "PupilConfig",
    "WaveOpticsPSFConfig",
    "WaveOpticsPSFGenerator",
    "ZernikeBasis",
    "apply_bright_star_halos",
    "apply_long_diffraction_spikes",
    "build_pupil_amplitude",
    "compute_field_zernike_coeffs",
    "get_optics_xp",
]
