"""Unit tests for the online GPU/CPU astrophotography degradation flywheel."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from openastroai.data import (
    AstroDegradationConfig,
    ObsCUGalaxyBank,
    OnlineAstroPairGenerator,
    ScientificPatchBank,
    measure_psf_metrics,
    measure_snr_db,
    sample_degradation_params,
    sample_optics_params,
)
from openastroai.data.generator import _to_torch


def test_obscu_galaxy_bank_builds() -> None:
    bank = ObsCUGalaxyBank.build(n_bank=32, stamp_size=17, backend="numpy", dtype="float32")
    assert bank.stamps.shape == (32, 17, 17)
    assert bank.fluxes.shape == (32,)
    assert bank.e1.shape == (32,)
    assert bank.e2.shape == (32,)
    assert np.all(np.isfinite(bank.stamps))
    assert np.all(bank.fluxes > 0.0)


def test_generator_512_shape_and_dtype_cpu() -> None:
    cfg = AstroDegradationConfig(image_size=512, channels=1, backend="numpy", dtype="float32", seed=10)
    gen = OnlineAstroPairGenerator(cfg)
    batch = gen.generate_batch(2)
    assert batch["clean"].shape == (2, 1, 512, 512)
    assert batch["degraded"].shape == (2, 1, 512, 512)
    assert batch["clean"].dtype == torch.float32
    assert batch["degraded"].dtype == torch.float32
    assert torch.isfinite(batch["clean"]).all()
    assert torch.isfinite(batch["degraded"]).all()


def test_psf_flux_conservation_and_parameter_coverage() -> None:
    cfg = AstroDegradationConfig(
        image_size=128,
        channels=1,
        psf_mode="analytic",
        backend="numpy",
        dtype="float32",
        seed=11,
    )
    gen = OnlineAstroPairGenerator(cfg)

    # Probe extremes + LHS sweep for PSF FWHM [1.5, 7.5], ellipticity [0.0, 0.75], SNR [3, 40] dB
    n_samples = 24
    lhs = sample_degradation_params(n_samples - 2, seed=99, method="lhs")
    params = {
        "fwhm_px": np.concatenate([[1.5, 7.5], lhs["fwhm_px"]]),
        "ellipticity": np.concatenate([[0.0, 0.75], lhs["ellipticity"]]),
        "psf_angle_rad": np.concatenate([[0.0, math.pi / 3.0], lhs["psf_angle_rad"]]),
        "coma_strength": np.concatenate([[0.0, 0.0], lhs["coma_strength"]]),
        "guide_len_px": np.concatenate([[0.0, 0.0], lhs["guide_len_px"]]),
        "guide_angle_rad": np.concatenate([[0.0, 0.0], lhs["guide_angle_rad"]]),
        "snr_db": np.concatenate([[3.0, 40.0], lhs["snr_db"]]),
        "read_noise_frac": np.concatenate([[0.2, 0.2], lhs["read_noise_frac"]]),
        "banding_frac": np.concatenate([[0.1, 0.1], lhs["banding_frac"]]),
    }

    batch = gen.generate_batch(n_samples, params=params, return_psf=True, return_noiseless=True)
    clean = batch["clean"]
    noiseless = batch["degraded_noiseless"]
    degraded = batch["degraded"]
    psfs = batch["psf_kernels"]

    # 1. Flux conservation under noiseless spatially varying PSF convolution
    rel_flux_err = torch.abs(noiseless.sum(dim=(-2, -1)) - clean.sum(dim=(-2, -1))) / clean.sum(
        dim=(-2, -1)
    )
    assert float(rel_flux_err.max().item()) < 1e-4

    # 2. Empirical FWHM, ellipticity, and SNR coverage across the target ranges
    fwhms = []
    ells = []
    snrs = []
    for i in range(n_samples):
        m = measure_psf_metrics(psfs[i, 0])
        fwhms.append(m["fwhm_px"])
        ells.append(m["ellipticity"])
        snrs.append(measure_snr_db(noiseless[i], degraded[i]))

    assert min(fwhms) <= 1.65 and max(fwhms) >= 7.2, f"FWHM range {min(fwhms):.2f}..{max(fwhms):.2f}"
    assert min(ells) <= 0.05 and max(ells) >= 0.72, f"Ell range {min(ells):.2f}..{max(ells):.2f}"
    assert min(snrs) <= 4.0 and max(snrs) >= 38.5, f"SNR range {min(snrs):.2f}..{max(snrs):.2f}"


def test_wave_optics_mode_flux_conservation_and_ranges() -> None:
    cfg = AstroDegradationConfig(
        image_size=128,
        channels=1,
        psf_mode="wave_optics",
        enable_halos=False,
        enable_correlated_noise=True,
        backend="numpy",
        dtype="float32",
        seed=21,
    )
    gen = OnlineAstroPairGenerator(cfg)

    n_samples = 16
    lhs = sample_optics_params(n_samples - 2, seed=77, method="lhs")
    params = {k: np.concatenate([[v[0], v[-1]], v]) for k, v in lhs.items()}
    # Index 0: diffraction + mild seeing limit; Index 1: strong seeing + aberrations
    for key in (
        "obstruction_ratio",
        "vane_choice",
        "vignette_strength",
        "defocus_waves",
        "field_curvature_waves",
        "tilt_x_waves",
        "tilt_y_waves",
        "astig_field_waves",
        "coma_field_waves",
        "trefoil_waves",
        "spherical_waves",
        "chrom_defocus_waves",
        "adc_shift_px",
        "guide_drift_px",
        "guide_pe_amp_px",
        "guide_jitter_px",
    ):
        params[key][0] = 0.0
    params["seeing_fwhm_px"][:2] = [1.2, 6.0]
    params["snr_db"][:2] = [3.0, 40.0]
    params["defocus_waves"][1] = 0.30
    params["guide_drift_px"][1] = 2.5

    batch = gen.generate_batch(n_samples, params=params, return_psf=True, return_noiseless=True)
    clean = batch["clean"]
    noiseless = batch["degraded_noiseless"]
    degraded = batch["degraded"]
    psfs = batch["psf_kernels"]

    assert torch.isfinite(clean).all()
    assert torch.isfinite(degraded).all()

    rel_flux_err = torch.abs(noiseless.sum(dim=(-2, -1)) - clean.sum(dim=(-2, -1))) / clean.sum(
        dim=(-2, -1)
    )
    assert float(rel_flux_err.max().item()) < 1e-4

    fwhms_hm = [measure_psf_metrics(psfs[i, 0])["fwhm_hm_px"] for i in range(n_samples)]
    snrs = [measure_snr_db(noiseless[i], degraded[i]) for i in range(n_samples)]
    assert min(fwhms_hm) <= 3.0 and max(fwhms_hm) >= 6.0, (
        f"Wave-optics half-max FWHM {min(fwhms_hm):.2f}..{max(fwhms_hm):.2f}"
    )
    assert min(snrs) <= 4.5 and max(snrs) >= 38.0, f"Wave-optics SNR {min(snrs):.2f}..{max(snrs):.2f}"


def test_scientific_patch_bank_mixing(tmp_path) -> None:
    arr = np.linspace(0.0, 1.0, 160 * 160, dtype=np.float32).reshape(160, 160)
    np.savez(tmp_path / "sample_clean.npz", clean=arr)
    bank = ScientificPatchBank.from_directory(tmp_path)

    cfg = AstroDegradationConfig(
        image_size=128,
        psf_mode="wave_optics",
        clean_patch_dir=str(tmp_path),
        clean_patch_mix_prob=1.0,
        backend="numpy",
        dtype="float32",
        seed=33,
    )
    gen = OnlineAstroPairGenerator(cfg)
    assert gen.patch_bank is not None and len(gen.patch_bank.patches) == len(bank.patches)
    batch = gen.generate_batch(2)
    assert batch["clean"].shape == (2, 1, 128, 128)
    assert torch.isfinite(batch["clean"]).all()


def test_cupy_dlpack_zero_copy_if_available() -> None:
    cp = pytest.importorskip("cupy")
    if int(cp.cuda.runtime.getDeviceCount()) == 0:
        pytest.skip("No CUDA GPU available")

    arr_cp = cp.arange(16, dtype=cp.float32).reshape(4, 4)
    t_torch = _to_torch(arr_cp, cp)
    assert t_torch.is_cuda
    assert t_torch.data_ptr() == arr_cp.data.ptr

    for mode in ("analytic", "wave_optics"):
        cfg = AstroDegradationConfig(image_size=128, psf_mode=mode, backend="cupy", dtype="float32", seed=5)
        gen = OnlineAstroPairGenerator(cfg)
        batch = gen.generate_batch(4)
        assert batch["clean"].is_cuda
        assert batch["degraded"].is_cuda
        assert batch["clean"].shape == (4, 1, 128, 128)
