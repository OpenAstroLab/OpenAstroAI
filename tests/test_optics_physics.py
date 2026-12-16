"""First-principles physics verification tests for ``openastroai.optics``."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from openastroai.data import measure_psf_metrics
from openastroai.optics import (
    PupilConfig,
    WaveOpticsPSFConfig,
    WaveOpticsPSFGenerator,
    ZernikeBasis,
    apply_bright_star_halos,
    build_pupil_amplitude,
)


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
