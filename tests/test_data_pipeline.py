"""Online astrophotography data generator, FFT convolution, noise, and patch-bank tests."""

from __future__ import annotations

import importlib.util
import json
import math
import numpy as np
import pytest
import torch
import warnings
from openastroai import cli
from openastroai.cli import main as cli_main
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
from openastroai.data.clean_sources import ScientificPatchBank
from openastroai.data.generator import _to_torch
from openastroai.eval.report import generate_scientific_report
from openastroai.export import build_release_manifest, export_coreml, export_onnx
from openastroai.io import (
    AstroImage,
    PSFEstimate,
    PSFFieldEstimate,
    denormalize_linear_astro,
    detect_input_domain,
    estimate_image_psf,
    estimate_psf_field,
    estimate_sky_stats,
    normalize_linear_astro,
    read_fits,
    save_astro_image,
    write_fits,
)
from openastroai.losses import (
    DeconvCompositeLoss,
    DenoiseCompositeLoss,
    DifferentiableRGBPhotometryLoss,
    StarSepCompositeLoss,
)
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    inflate_mono_to_rgb_state_dict,
    warm_start_state_dict,
)
from openastroai.optics import apply_bright_star_halos, apply_long_diffraction_spikes
from openastroai.optics.halos import apply_bright_star_halos
from openastroai.optics.pupil import PupilConfig, build_pupil_amplitude
from openastroai.runtime import AstroModelRunner, AstroPipeline
from pathlib import Path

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


@pytest.fixture(scope="module")
def generator():
    return OnlineAstroPairGenerator(
        AstroDegradationConfig(image_size=64, psf_kernel_size=7, psf_mode="analytic", backend="numpy", seed=1221)
    )


@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("mode", ["zero", "edge", "reflect"])
def test_fft_matches_linear_convolution(generator, varying, mode):
    rng = np.random.default_rng(121)
    convolve = generator._convolve_spatially_varying if varying else generator._convolve_isotropic
    for h, w, k in [(32, 35, 7), (37, 32, 9), (32, 35, 7)]:
        image = np.zeros((2, h, w), dtype=np.float32)
        image[0, 1, 1] = 10
        image[1] = 0.25
        kernel = rng.random((2, k, k), dtype=np.float32)
        kernel /= kernel.sum(axis=(-2, -1), keepdims=True)
        psfs = np.repeat(kernel[:, None], 4, axis=1) if varying else kernel
        out = convolve(image, psfs, pad_mode=mode)
        r = k // 2
        padded = np.pad(image, ((0, 0), (r, r), (r, r)), mode="constant" if mode == "zero" else mode)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(-2, -1))
        reference = np.einsum("bijxy,bxy->bij", windows, kernel[:, ::-1, ::-1])
        assert out.dtype == image.dtype
        assert abs(out[0, -1, -1]) < 1e-6
        np.testing.assert_allclose(out, reference, atol=5e-7)


def test_corner_interpolation_and_interior_flux(generator):
    image = np.zeros((1, 33, 49), np.float32)
    image[0, 8, 36] = 16
    psfs = np.zeros((1, 4, 7, 7), np.float32)
    psfs[0, np.arange(4), 3, np.arange(4)] = 1
    out = generator._convolve_spatially_varying(image, psfs)
    np.testing.assert_allclose(out[0, 8, 33:37], [3, 9, 1, 3], atol=1e-6)
    assert out.sum() == pytest.approx(16, rel=1e-6)


def test_shot_variance_and_exact_sky_in_mixed_frames(generator):
    # One image has mean lambda below 500, the other above. The override
    # caps the gain calibration signal at 2, so a matching RMS gives gain 1.
    clean = np.ones((2, 512, 512), np.float32)
    clean[0, :, ::256] = 32768
    clean[1, :, ::16] = 32768
    rms = np.sqrt(np.minimum(clean, 2).mean(axis=(-2, -1), keepdims=True))
    params = {name: np.zeros(2, np.float32) for name in ("read_noise_frac", "banding_frac", "snr_db")}
    noisy = generator._apply_sensor_noise(clean, params, sig_rms_override=rms)
    assert np.all(np.isfinite(noisy))
    for source, sampled in zip(clean, noisy):
        sky = sampled[source == 1]
        np.testing.assert_allclose(sky, np.rint(sky), atol=3e-6)
        assert sky.var() == pytest.approx(1, rel=0.03)
        assert sampled[source > 1].var() == pytest.approx(32768, rel=0.15)


def test_v11_augment_generators_no_canvas_aliasing() -> None:
    cfg = AstroDegradationConfig(
        image_size=128,
        channels=1,
        psf_mode="analytic",
        n_stars_per_image=48,
        n_galaxies_per_image=4,
        n_wavelengths=1,
        enable_halos=False,
        enable_correlated_noise=True,
        backend="numpy",
        dtype="float32",
        seed=42,
    )
    gen = OnlineAstroPairGenerator(cfg)

    b_den = gen.generate_batch(4, v11_augment=True)
    assert b_den["clean"].shape == (4, 1, 128, 128)
    assert torch.isfinite(b_den["degraded"]).all()

    b_dec = gen.generate_deconv_batch(4, v11_augment=True)
    assert b_dec["target"].shape == (4, 1, 128, 128)
    assert b_dec["cond_vec"].shape == (4, 3)
    assert torch.isfinite(b_dec["input"]).all()

    gen_v10 = OnlineAstroPairGenerator(AstroDegradationConfig(**{**cfg.__dict__, "seed": 77}))
    gen_v11 = OnlineAstroPairGenerator(AstroDegradationConfig(**{**cfg.__dict__, "seed": 77}))
    b_sep_v10 = gen_v10.generate_starsep_batch(8, v11_augment=False)
    b_sep_v11 = gen_v11.generate_starsep_batch(8, v11_augment=True)

    assert torch.isfinite(b_sep_v11["input"]).all()
    assert torch.isfinite(b_sep_v11["target_starless"]).all()
    # Regression check: v11_augment must not alias self._canvas_cache and wipe base/dense stars
    assert float(b_sep_v11["gt_star_mask"].mean()) > float(b_sep_v10["gt_star_mask"].mean())
    assert float(b_sep_v11["target_stars"].mean()) > float(b_sep_v10["target_stars"].mean())


def test_clean_patch_bank_loads_fits_without_astropy_and_preserves_rgb(tmp_path: Path):
    rng = np.random.default_rng(130)
    mono = (rng.uniform(0.0, 1.0, (48, 48)) + 0.2).astype(np.float32)
    rgb = np.stack(
        [
            rng.uniform(0.1, 1.0, (48, 48)).astype(np.float32),
            rng.uniform(0.2, 1.2, (48, 48)).astype(np.float32),
            rng.uniform(0.05, 0.8, (48, 48)).astype(np.float32),
        ],
        axis=0,
    )
    write_fits(tmp_path / "mono.fits", mono)
    write_fits(tmp_path / "rgb.fits", rgb)

    bank_2d = ScientificPatchBank.from_directory(tmp_path, preserve_channels=False)
    batch_2d = bank_2d.sample_batch(batch_size=3, image_size=32, seed=7, xp=np)
    assert batch_2d.shape == (3, 32, 32)
    assert np.all(np.isfinite(batch_2d)) and float(batch_2d.min()) >= 0.0

    bank_3d = ScientificPatchBank.from_directory(tmp_path, preserve_channels=True)
    batch_3d = bank_3d.sample_batch(batch_size=4, image_size=32, seed=9, xp=np)
    assert batch_3d.shape == (4, 3, 32, 32)
    assert np.all(np.isfinite(batch_3d)) and float(batch_3d.min()) >= 0.0


def test_deconv_v14_generator_pedestal_and_hdr_coverage():
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=128,
            channels=1,
            psf_mode="wave_optics",
            n_stars_per_image=32,
            n_galaxies_per_image=4,
            backend="numpy",
            dtype="float32",
            seed=140,
        )
    )
    batch = gen.generate_deconv_batch(8, snr_range=(8.0, 40.0), v11_augment=True)
    assert batch["input"].shape == (8, 1, 128, 128)
    assert batch["target"].shape == (8, 1, 128, 128)
    assert torch.isfinite(batch["input"]).all()
    assert torch.isfinite(batch["target"]).all()
    # Randomized pedestal should span above the old fixed 0.02 pedestal
    meds = [float(torch.median(batch["target"][i])) for i in range(8)]
    assert max(meds) > 0.045
    assert (max(meds) - min(meds)) > 0.015


def test_rgb_chromatic_generator_and_color_losses():
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=128,
            channels=3,
            psf_mode="wave_optics",
            n_stars_per_image=32,
            n_galaxies_per_image=4,
            backend="numpy",
            dtype="float32",
            seed=202,
        )
    )
    sep_batch = gen.generate_starsep_batch(2, v11_augment=True)
    assert sep_batch["input"].shape == (2, 3, 128, 128)
    assert sep_batch["gt_star_mask"].shape == (2, 1, 128, 128)
    # True multi-color RGB: R, G, B channels must NOT be identical copies
    assert float((sep_batch["target_stars"][:, 0] - sep_batch["target_stars"][:, 2]).abs().max()) > 1e-3

    sep_loss = StarSepCompositeLoss(w_local_bg=4.0, w_rgb_color=2.0)
    sep_model = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=3))
    pred_sep = sep_model(sep_batch["input"], return_aux=True)
    loss_s, logs_s = sep_loss(
        pred_sep,
        sep_batch["target_starless"],
        sep_batch["target_stars"],
        sep_batch["gt_star_mask"],
        sep_batch["gt_galaxy_core_mask"],
    )
    assert logs_s["loss_rgb_color"] > 0.0 and torch.isfinite(loss_s)
    loss_s.backward()

    dec_batch = gen.generate_deconv_batch(2, v11_augment=True)
    assert dec_batch["input"].shape == (2, 3, 128, 128)
    assert dec_batch["psf_map"].shape == (2, 3, 128, 128)
    assert float((dec_batch["input"][:, 0] - dec_batch["input"][:, 2]).abs().max()) > 1e-3

    dec_loss = DeconvCompositeLoss(w_flux_conserve=1.0, w_peak_guard=0.5, w_rgb_color=1.5)
    dec_model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3))
    pred_dec = dec_model.forward_tensor(dec_batch["input"], dec_batch["cond_vec"], psf_map=dec_batch["psf_map"])
    loss_d, logs_d = dec_loss(pred_dec, dec_batch["target"], dec_batch["star_mask"], dec_batch["gal_mask"])
    assert logs_d["loss_rgb_color"] > 0.0 and torch.isfinite(loss_d)
    loss_d.backward()


def test_generator_preserves_3band_clean_patches_and_losses_backprop(tmp_path: Path):
    # Create a distinct spatially-colored 3-band FITS clean patch (red left half, blue right half)
    patch = np.zeros((3, 128, 128), dtype=np.float32)
    patch[0, :, :64] = 1.0
    patch[1, :, :] = 0.5
    patch[2, :, 64:] = 1.0
    write_fits(tmp_path / "color_gal.fits", patch)

    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=128,
            channels=3,
            psf_mode="analytic",
            n_stars_per_image=24,
            n_galaxies_per_image=3,
            clean_patch_dir=str(tmp_path),
            clean_patch_mix_prob=1.0,
            backend="numpy",
            dtype="float32",
            seed=210,
        )
    )
    assert gen.patch_bank is not None and gen.patch_bank.preserve_channels is True

    sep_b = gen.generate_starsep_batch(2, v11_augment=True)
    assert sep_b["input"].shape == (2, 3, 128, 128)
    # Spatially varying RGB background color must be preserved across R vs B
    assert float((sep_b["starless_noiseless"][:, 0] - sep_b["starless_noiseless"][:, 2]).abs().max()) > 0.05

    dec_b = gen.generate_deconv_batch(2, v11_augment=True)
    assert dec_b["input"].shape == (2, 3, 128, 128) and dec_b["psf_map"].shape == (2, 3, 128, 128)

    # Verify both composite losses backpropagate cleanly with DifferentiableRGBPhotometryLoss
    p_sl = sep_b["target_starless"].clone().requires_grad_(True)
    p_st = sep_b["target_stars"].clone().requires_grad_(True)
    m_logits = torch.zeros_like(sep_b["gt_star_mask"]).requires_grad_(True)
    s_loss, s_logs = StarSepCompositeLoss(w_local_bg=4.0, w_rgb_color=2.5)(
        {"starless": p_sl, "stars": p_st, "star_mask": torch.sigmoid(m_logits), "mask_logits": m_logits},
        sep_b["target_starless"],
        sep_b["target_stars"],
        sep_b["gt_star_mask"],
        sep_b["gt_galaxy_core_mask"],
    )
    assert torch.isfinite(s_loss) and s_logs["loss_rgb_color"] >= 0.0
    s_loss.backward()
    assert torch.isfinite(p_sl.grad).all() and torch.isfinite(p_st.grad).all()

    p_dec = dec_b["target"].clone().requires_grad_(True)
    d_loss, d_logs = DeconvCompositeLoss(w_flux_conserve=1.0, w_rgb_color=2.5)(
        p_dec, dec_b["target"], dec_b["star_mask"], dec_b["gal_mask"]
    )
    assert torch.isfinite(d_loss) and d_logs["loss_rgb_color"] >= 0.0
    d_loss.backward()
    assert torch.isfinite(p_dec.grad).all()


def test_v22_generators_and_artifact_loss_backward() -> None:
    # 1. Denoise v2.2 structured noise (walking + banding + low-freq mottle)
    gen_m = OnlineAstroPairGenerator(AstroDegradationConfig(image_size=128, channels=1, backend="numpy", seed=221))
    b_den = gen_m.generate_batch(4, return_noiseless=True, v22_augment=True)
    assert b_den["degraded"].shape == (4, 1, 128, 128)
    assert torch.isfinite(b_den["degraded"]).all()

    # 2. StarSep Mono & RGB v2.2 extreme bright-star artifact mask + artifact loss backward
    for ch in (1, 3):
        gen_s = OnlineAstroPairGenerator(AstroDegradationConfig(image_size=128, channels=ch, backend="numpy", seed=222 + ch))
        b_sep = gen_s.generate_starsep_batch(6, v22_augment=True)
        assert "gt_artifact_mask" in b_sep
        assert b_sep["gt_artifact_mask"].shape == (6, 1, 128, 128)
        assert float(b_sep["gt_artifact_mask"].sum().item()) > 0.0

        model = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=ch))
        crit = StarSepCompositeLoss(w_artifact=2.5, w_rgb_color=(0.8 if ch == 3 else 0.0))
        pred = model(b_sep["input"][:2], return_aux=True)
        loss, parts = crit(
            pred,
            b_sep["target_starless"][:2],
            b_sep["target_stars"][:2],
            b_sep["gt_star_mask"][:2],
            b_sep["gt_galaxy_core_mask"][:2],
            gt_artifact_mask=b_sep["gt_artifact_mask"][:2],
        )
        assert torch.isfinite(loss)
        assert "loss_artifact" in parts
        loss.backward()

    # 3. Deconv RGB v2.2 boosts Correct-Only sampling and exposes has_adc
    gen_d = OnlineAstroPairGenerator(AstroDegradationConfig(image_size=128, channels=3, backend="numpy", seed=229))
    b_dec = gen_d.generate_deconv_batch(20, v22_augment=True)
    assert "has_adc" in b_dec and b_dec["has_adc"].shape == (20,)
    co_count = int(((b_dec["cond_vec"][:, 0] > 0.5) & (b_dec["cond_vec"][:, 1] < 0.05) & (b_dec["cond_vec"][:, 2] < 0.05)).sum())
    assert co_count >= 3, f"Expected boosted Correct-Only samples in v22_augment, got {co_count}/20"


def test_v30_denoise_decoupled_structured_mask() -> None:
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(image_size=128, channels=1, psf_mode="analytic", backend="numpy", seed=123)
    )
    batch = gen.generate_batch(8, return_noiseless=True, v22_augment=True, structured_prob=0.5)
    assert "has_structured" in batch
    assert batch["has_structured"].dtype == torch.bool
    assert batch["has_structured"].shape == (8,)
