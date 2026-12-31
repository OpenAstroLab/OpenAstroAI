"""Wave-optics PSF, pupil diffraction, Zernike, halos, and long diffraction spikes tests."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import numpy as np
import pytest
import torch
import warnings
from openastroai import cli
from openastroai.cli import main as cli_main
from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator, measure_psf_metrics
from openastroai.data.clean_sources import ScientificPatchBank
from openastroai.eval.report import generate_scientific_report
from openastroai.export import build_release_manifest, export_coreml, export_onnx
from openastroai.io import (
    AstroImage,
    denormalize_linear_astro,
    detect_input_domain,
    estimate_sky_stats,
    normalize_linear_astro,
    read_fits,
    save_astro_image,
    write_fits,
)
from openastroai.losses import StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    warm_start_state_dict,
)
from openastroai.optics import (
    PupilConfig,
    WaveOpticsPSFConfig,
    WaveOpticsPSFGenerator,
    ZernikeBasis,
    apply_bright_star_halos,
    apply_long_diffraction_spikes,
    build_pupil_amplitude,
)
from openastroai.optics.halos import apply_bright_star_halos
from openastroai.optics.pupil import PupilConfig, build_pupil_amplitude
from openastroai.runtime import AstroModelRunner, AstroPipeline
from pathlib import Path

def test_optics_has_zero_torch_dependency() -> None:
    optics_dir = Path(__file__).resolve().parents[1] / "src" / "openastroai" / "optics"
    py_files = sorted(optics_dir.glob("*.py"))
    assert len(py_files) >= 5

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("torch"), f"Forbidden torch import in {path}"


def test_airy_first_dark_ring_matches_theory() -> None:
    grid_size = 256
    oversampling = 8.0
    amp = build_pupil_amplitude(
        PupilConfig(grid_size=grid_size, oversampling=oversampling),
        backend="numpy",
        dtype="float64",
    )
    gen = WaveOpticsPSFGenerator(
        WaveOpticsPSFConfig(
            grid_size=grid_size,
            kernel_size=65,
            oversampling=oversampling,
            n_wavelengths=1,
            backend="numpy",
            dtype="float64",
        )
    )
    psf = gen.compute_monochromatic_psf(amp, np.zeros_like(amp))
    c = grid_size // 2
    radial = np.asarray(psf[c, c : c + 16], dtype=np.float64)

    # First minimum after central peak at index 0
    min_idx = int(np.argmin(radial[1 : 13]) + 1)
    # 3-point parabolic sub-pixel refinement around min_idx
    y_m, y_0, y_p = radial[min_idx - 1], radial[min_idx], radial[min_idx + 1]
    denom = 2.0 * (y_m - 2.0 * y_0 + y_p)
    delta = 0.0 if abs(denom) < 1e-18 else (y_m - y_p) / denom
    r_measured = min_idx + float(np.clip(delta, -0.5, 0.5))

    r_theory = 1.21966989 * oversampling
    rel_err = abs(r_measured - r_theory) / r_theory
    assert rel_err < 0.03, f"Measured Airy dark ring {r_measured:.3f} vs theory {r_theory:.3f}"


def test_parseval_energy_conservation() -> None:
    grid_size = 64
    amp = build_pupil_amplitude(
        PupilConfig(grid_size=grid_size, oversampling=2.5, obstruction_ratio=0.3, n_vanes=4),
        backend="numpy",
        dtype="float64",
    )
    wf = 0.15 * ZernikeBasis(grid_size, 2.5, backend="numpy", dtype="float64").basis[0]
    gen = WaveOpticsPSFGenerator(
        WaveOpticsPSFConfig(grid_size=grid_size, kernel_size=33, oversampling=2.5, backend="numpy", dtype="float64")
    )
    out = gen.compute_monochromatic_psf(amp, wf, crop_to_kernel=False, return_parseval=True)
    rel_parseval = abs(float(out["focal_energy"]) - float(out["pupil_energy"])) / float(out["pupil_energy"])
    assert rel_parseval < 1e-5
    assert abs(float(np.sum(out["psf"])) - 1.0) < 1e-6
    assert np.all(out["psf"] >= 0.0)


def test_zernike_orthonormality_on_unit_disk() -> None:
    z = ZernikeBasis(grid_size=256, oversampling=2.0, backend="numpy", dtype="float64")
    mask = z.disk_mask
    n_pix = float(np.sum(mask))
    modes = z.basis[:, mask]  # (8, N_disk)
    gram = (modes @ modes.T) / n_pix
    max_err = float(np.max(np.abs(gram - np.eye(8))))
    assert max_err < 0.03, f"Zernike Gram deviation {max_err:.4f}"


def test_spider_vanes_create_orthogonal_spikes() -> None:
    grid_size = 128
    amp = build_pupil_amplitude(
        PupilConfig(grid_size=grid_size, oversampling=2.5, obstruction_ratio=0.30, n_vanes=4, vane_width_frac=0.06, vane_angle_rad=0.0),
        backend="numpy",
        dtype="float64",
    )
    gen = WaveOpticsPSFGenerator(
        WaveOpticsPSFConfig(grid_size=grid_size, kernel_size=65, oversampling=2.5, backend="numpy", dtype="float64")
    )
    psf = gen.compute_monochromatic_psf(amp, np.zeros_like(amp), crop_to_kernel=True)
    c = 32
    # Compare 3-pixel-wide horizontal/vertical spike strips vs diagonal strips outside central Airy core
    rs = np.arange(10, 30)
    axial_energy = float(np.sum(psf[c - 1 : c + 2, c + rs]) + np.sum(psf[c + rs, c - 1 : c + 2]))
    diag_energy = float(
        sum(
            np.sum(psf[c + rs + d, c + rs]) + np.sum(psf[c + rs + d, c - rs])
            for d in (-1, 0, 1)
        )
    )
    assert axial_energy > 4.0 * diag_energy


def test_sensor_tilt_asymmetric_corner_defocus() -> None:
    gen = WaveOpticsPSFGenerator(
        WaveOpticsPSFConfig(grid_size=64, kernel_size=33, oversampling=2.5, n_wavelengths=1, backend="numpy", dtype="float32")
    )
    rng = np.random.default_rng(0)
    params = {
        "seeing_fwhm_px": np.array([1.5], dtype=np.float32),
        "obstruction_ratio": np.array([0.0], dtype=np.float32),
        "vane_choice": np.array([0.0], dtype=np.float32),
        "tilt_x_waves": np.array([0.45], dtype=np.float32),
        "defocus_waves": np.array([0.15], dtype=np.float32),
    }
    psfs = gen.generate_corner_psfs(1, params, rng)
    fwhm_left = measure_psf_metrics(psfs[0, 0])["fwhm_px"]
    fwhm_right = measure_psf_metrics(psfs[0, 1])["fwhm_px"]
    assert abs(fwhm_right - fwhm_left) > 0.35


def test_kolmogorov_seeing_scales_fwhm() -> None:
    gen = WaveOpticsPSFGenerator(
        WaveOpticsPSFConfig(grid_size=64, kernel_size=33, oversampling=2.5, n_wavelengths=1, backend="numpy", dtype="float32")
    )
    rng = np.random.default_rng(1)
    fwhms = []
    for seeing in (1.5, 3.0, 5.5):
        psfs = gen.generate_corner_psfs(1, {"seeing_fwhm_px": np.array([seeing], dtype=np.float32)}, rng)
        fwhms.append(measure_psf_metrics(psfs[0, 0])["fwhm_px"])
    assert fwhms[0] < fwhms[1] < fwhms[2]
    assert fwhms[2] - fwhms[0] > 2.5


def test_bright_star_halos_preserve_faint_stars() -> None:
    scene = np.zeros((1, 64, 64), dtype=np.float32)
    scene[0, 16, 16] = 10.0  # bright star above threshold
    scene[0, 50, 50] = 1.0   # faint star below threshold

    out = apply_bright_star_halos(
        scene,
        halo_strength=np.array([0.05], dtype=np.float32),
        halo_radius_px=np.array([6.0], dtype=np.float32),
        flux_threshold=2.5,
        xp=np,
        dtype="float32",
    )
    # Halo adds ring flux around (16, 16)
    assert out[0, 16, 22] > 1e-4
    # Faint star far from bright star is strictly unchanged
    assert math.isclose(float(out[0, 50, 50]), 1.0, rel_tol=0.0, abs_tol=1e-7)


def test_bright_star_halos_no_wraparound():
    from openastroai.optics.halos import apply_bright_star_halos

    src = np.zeros((1, 64, 64), dtype=np.float32)
    src[0, 2, 2] = 10.0
    out = apply_bright_star_halos(src, halo_strength=0.2, halo_radius_px=8.0, flux_threshold=2.0, xp=np, dtype="float32")
    assert out.shape == src.shape and out.dtype == np.float32
    near_peak = float(np.max(out[0, :12, :12] - src[0, :12, :12]))
    opp_peak = float(np.max(np.abs(out[0, -6:, -6:] - src[0, -6:, -6:])))
    assert near_peak > 1e-4
    assert (opp_peak / near_peak) < 1e-6


def test_pupil_curved_vanes_and_rasa_cable():
    base = build_pupil_amplitude(
        PupilConfig(grid_size=64, obstruction_ratio=0.32, n_vanes=4, vane_width_frac=0.04, vane_angle_rad=0.0),
        backend="numpy",
    )
    curved = build_pupil_amplitude(
        PupilConfig(
            grid_size=64,
            obstruction_ratio=0.32,
            n_vanes=4,
            vane_width_frac=0.04,
            vane_angle_rad=0.0,
            vane_curvature=0.25,
        ),
        backend="numpy",
    )
    assert curved.shape == (64, 64)
    assert float(np.max(np.abs(curved - base))) > 0.5
    # Straight 4-vane cross at angle=0 is symmetric across x=0 and y=0; curvature breaks reflection symmetry
    assert float(np.mean(np.abs(curved - curved[::-1, :]))) > 1e-3

    # RASA/HyperStar curved cable routing on 0-vane obstructed aperture breaks quadrant symmetry
    rasa_base = build_pupil_amplitude(
        PupilConfig(grid_size=64, obstruction_ratio=0.38, n_vanes=0, curved_cable_frac=0.0),
        backend="numpy",
    )
    rasa_cable = build_pupil_amplitude(
        PupilConfig(grid_size=64, obstruction_ratio=0.38, n_vanes=0, curved_cable_frac=0.08),
        backend="numpy",
    )
    assert float(np.sum(rasa_base) - np.sum(rasa_cable)) > 5.0
    # Left half (x < 0) should remain untouched while right half (x >= 0) carries the cable arc
    np.testing.assert_allclose(rasa_cable[:, :30], rasa_base[:, :30], atol=1e-6)
    assert float(np.mean(np.abs(rasa_cable[:, 34:] - rasa_base[:, 34:]))) > 1e-3


def test_halos_eccentric_shift_and_secondary_ring_no_wraparound():
    src = np.zeros((1, 96, 96), dtype=np.float32)
    src[0, 48, 48] = 20.0

    centered = apply_bright_star_halos(
        src, halo_strength=0.25, halo_radius_px=10.0, flux_threshold=2.0, xp=np, dtype="float32"
    )
    eccentric = apply_bright_star_halos(
        src,
        halo_strength=0.25,
        halo_radius_px=10.0,
        flux_threshold=2.0,
        eccentric_shift_yx=(5.0, -4.0),
        xp=np,
        dtype="float32",
    )
    with_sec = apply_bright_star_halos(
        src,
        halo_strength=0.25,
        halo_radius_px=10.0,
        flux_threshold=2.0,
        secondary_ring_strength=0.4,
        xp=np,
        dtype="float32",
    )

    h_c = np.maximum(centered[0] - src[0], 0.0)
    h_e = np.maximum(eccentric[0] - src[0], 0.0)
    h_s = np.maximum(with_sec[0] - src[0], 0.0)
    yy, xx = np.mgrid[0:96, 0:96]
    cy_c = float(np.sum(yy * h_c) / np.sum(h_c))
    cx_c = float(np.sum(xx * h_c) / np.sum(h_c))
    cy_e = float(np.sum(yy * h_e) / np.sum(h_e))
    cx_e = float(np.sum(xx * h_e) / np.sum(h_e))
    assert (cy_e - cy_c) > 2.5
    assert (cx_e - cx_c) < -2.0

    # Secondary ring at r ~= 1.85 * 10 = 18.5 px boosts outer annulus energy relative to centered single ring
    rr = np.hypot(yy - 48.0, xx - 48.0)
    outer_ring = (rr >= 16.0) & (rr <= 21.0)
    assert float(np.mean(h_s[outer_ring])) > float(np.mean(h_c[outer_ring])) * 1.4

    # Edge star with eccentric shift + secondary ring must still have zero circular wraparound
    edge = np.zeros((1, 96, 96), dtype=np.float32)
    edge[0, 3, 3] = 20.0
    out_edge = apply_bright_star_halos(
        edge,
        halo_strength=0.25,
        halo_radius_px=10.0,
        flux_threshold=2.0,
        eccentric_shift_yx=(4.0, 4.0),
        secondary_ring_strength=0.35,
        xp=np,
        dtype="float32",
    )
    near_peak = float(np.max(out_edge[0, :24, :24] - edge[0, :24, :24]))
    opp_peak = float(np.max(np.abs(out_edge[0, -10:, -10:] - edge[0, -10:, -10:])))
    assert near_peak > 1e-4
    assert (opp_peak / near_peak) < 1e-6


def test_apply_long_diffraction_spikes_extends_beyond_core() -> None:
    canvas = np.zeros((1, 160, 160), dtype=np.float32)
    canvas[0, 80, 80] = 12.0
    out = apply_long_diffraction_spikes(
        canvas,
        spike_strength=0.45,
        spike_length_px=60.0,
        angle_rad=0.0,
        n_vanes=4,
        flux_threshold=1.5,
        xp=np,
        dtype="float32",
    )
    assert out.shape == canvas.shape
    # Long spikes must deposit positive flux well beyond 33x33 PSF radius (e.g., r = 35 px)
    assert float(out[0, 80, 80 + 35]) > 1e-4
    assert float(out[0, 80 + 35, 80]) > 1e-4
    # Off-axis diagonal far from 0/90 deg vanes stays ~0
    assert float(out[0, 80 + 35, 80 + 35]) < 1e-6


def test_v30_surface_brightness_wide_ring_and_long_spike_visibility() -> None:
    canvas = np.zeros((1, 256, 256), dtype=np.float32)
    canvas[0, 128, 128] = 8.0
    ring_out = apply_bright_star_halos(
        canvas,
        halo_strength=np.array([0.08], dtype=np.float32),
        halo_radius_px=np.array([56.0], dtype=np.float32),
        flux_threshold=2.0,
        surface_brightness_mode=True,
        xp=np,
        dtype="float32",
    )
    assert float(ring_out[0, 128, 184]) > 0.02

    spike_out = apply_long_diffraction_spikes(
        canvas,
        spike_strength=np.array([0.25], dtype=np.float32),
        spike_length_px=np.array([90.0], dtype=np.float32),
        angle_rad=np.array([0.0], dtype=np.float32),
        n_vanes=4,
        flux_threshold=2.0,
        surface_brightness_mode=True,
        xp=np,
        dtype="float32",
    )
    assert float(spike_out[0, 128, 178]) > 0.03
