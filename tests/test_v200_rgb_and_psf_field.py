"""End-to-end tests for OpenAstroAI v2.0.0: spatial PSF field, native 3-ch RGB, and ONNX/runtime routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.export import export_onnx
from openastroai.io import PSFFieldEstimate, estimate_psf_field
from openastroai.losses import DeconvCompositeLoss, StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    inflate_mono_to_rgb_state_dict,
)
from openastroai.runtime import AstroModelRunner, AstroPipeline


def test_estimate_psf_field_recovers_spatial_gradient():
    rng = np.random.default_rng(200)
    h, w = 256, 256
    img = rng.normal(500.0, 2.0, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    # Left half: sharp round stars (FWHM ~ 2.4 px); right half: wider elliptical stars (FWHM ~ 4.4 px, e1 > 0)
    for r_i in range(5):
        for c_i in range(5):
            cy = 28.0 + r_i * 48.0
            cx = 28.0 + c_i * 48.0
            frac_x = cx / float(w)
            sig_x = (2.2 + 2.4 * frac_x) / 2.354820045
            sig_y = (2.2 + 0.6 * frac_x) / 2.354820045
            img += (250.0 * np.exp(-0.5 * (((xx - cx) / sig_x) ** 2 + ((yy - cy) / sig_y) ** 2))).astype(np.float32)

    field = estimate_psf_field(img)
    assert isinstance(field, PSFFieldEstimate)
    assert field.psf_map.shape == (3, h, w) and field.psf_map.dtype == np.float32
    assert field.n_stars_used >= 18
    # Right side FWHM prior should exceed left side FWHM prior
    left_f = float(np.mean(field.psf_map[0, :, :64]))
    right_f = float(np.mean(field.psf_map[0, :, -64:]))
    assert right_f > left_f + 0.08
    # Right side e1 should be significantly positive (sig_x > sig_y)
    assert float(np.mean(field.psf_map[1, :, -64:])) > 0.15


def test_mono_to_rgb_inflation_exact_step0_parity():
    # StarSep 1ch -> 3ch exact gray parity
    mono_sep = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=1)).eval()
    rgb_sep = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=3)).eval()
    rgb_sep.load_state_dict(inflate_mono_to_rgb_state_dict(mono_sep.state_dict(), rgb_sep))

    x1 = torch.rand(1, 1, 64, 64, dtype=torch.float32) * 0.5 + 0.05
    x3 = x1.repeat(1, 3, 1, 1)
    with torch.no_grad():
        out1 = mono_sep(x1, return_aux=True)
        out3 = rgb_sep(x3, return_aux=True)
    torch.testing.assert_close(out3["starless"][:, 0:1], out1["starless"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out3["starless"][:, 1:2], out1["starless"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out3["starless"][:, 2:3], out1["starless"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out3["star_mask"], out1["star_mask"], atol=1e-5, rtol=1e-5)

    # Deconv 1ch -> 3ch + zero-init psf_proj exact gray parity
    mono_dec = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny", in_channels=1, psf_prior_channels=0)).eval()
    rgb_dec = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3)).eval()
    rgb_dec.load_state_dict(inflate_mono_to_rgb_state_dict(mono_dec.state_dict(), rgb_dec))

    cond = torch.tensor([[1.0, 0.85, 0.65]], dtype=torch.float32)
    psf_map = torch.randn(1, 3, 64, 64, dtype=torch.float32) * 0.2
    with torch.no_grad():
        d1 = mono_dec.forward_tensor(x1, cond)
        d3 = rgb_dec.forward_tensor(x3, cond, psf_map=psf_map)
    for ch in range(3):
        torch.testing.assert_close(d3[:, ch : ch + 1], d1, atol=1e-5, rtol=1e-5)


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


def test_native_rgb_onnx_export_and_pipeline_auto_routing(tmp_path: Path):
    sep_rgb_cfg = AstroStarSepConfig.from_preset("tiny", in_channels=3)
    dec_rgb_cfg = AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3)
    sep_mono_cfg = AstroStarSepConfig.from_preset("tiny", in_channels=1)

    sep_rgb_pt = tmp_path / "starsep_rgb_v2.pt"
    dec_rgb_pt = tmp_path / "deconv_rgb_psf_v2.pt"
    sep_mono_pt = tmp_path / "starsep_nafnet_phase2.pt"

    torch.save({"config": sep_rgb_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_rgb_cfg).eval().state_dict()}, sep_rgb_pt)
    torch.save({"config": dec_rgb_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_rgb_cfg).eval().state_dict()}, dec_rgb_pt)
    torch.save({"config": sep_mono_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_mono_cfg).eval().state_dict()}, sep_mono_pt)

    # Export both RGB models to ONNX with parity verification
    sep_rep = export_onnx("starsep_rgb", sep_rgb_pt, tmp_path / "AstroStarSepRGB_fp32.onnx", tile_size=64, verify=True)
    dec_rep = export_onnx("deconv_rgb", dec_rgb_pt, tmp_path / "AstroDeconvRGB_fp32.onnx", tile_size=64, verify=True)
    assert sep_rep["in_channels"] == 3 and sep_rep["onnxruntime_verified"]
    assert dec_rep["in_channels"] == 3 and dec_rep["psf_prior_channels"] == 3 and dec_rep["onnxruntime_verified"]

    # Verify AstroModelRunner auto-detects in_channels=3 & psf_prior_channels=3 from ONNX
    r_sep = AstroModelRunner("starsep_rgb", tmp_path / "AstroStarSepRGB_fp32.onnx", backend="onnx")
    r_dec = AstroModelRunner("deconv_rgb", tmp_path / "AstroDeconvRGB_fp32.onnx", backend="onnx")
    assert r_sep.in_channels == 3 and r_sep.psf_prior_channels == 0
    assert r_dec.in_channels == 3 and r_dec.psf_prior_channels == 3

    rng = np.random.default_rng(204)
    rgb_img = rng.normal(1000.0, 10.0, (3, 80, 80)).astype(np.float32)
    rgb_img[:, 40, 40] += np.array([500.0, 800.0, 1200.0], dtype=np.float32)

    pipe = AstroPipeline(
        starsep_model=sep_mono_pt,
        starsep_rgb_model=tmp_path / "AstroStarSepRGB_fp32.onnx",
        deconv_rgb_model=tmp_path / "AstroDeconvRGB_fp32.onnx",
        backend="auto",
    )
    # Default policy ("mono") routes StarSep to mono when mono model is loaded
    sep_mono_out = pipe.starsep(rgb_img, tile_size=64, overlap=16)
    np.testing.assert_array_equal(sep_mono_out["starless"] + sep_mono_out["stars"], rgb_img)
    assert "native_rgb_joint" not in pipe.get_runner("starsep").last_guardrails

    # Explicit native policy routes to 3-channel joint RGB StarSep
    sep_out = pipe.starsep(rgb_img, tile_size=64, overlap=16, rgb_mode="linked", rgb_model_policy="native")
    np.testing.assert_array_equal(sep_out["starless"] + sep_out["stars"], rgb_img)
    assert "native_rgb_joint" in pipe.get_runner("starsep_rgb").last_guardrails

    # When only deconv_rgb is loaded, mono policy safely falls back to deconv_rgb
    dec_out = pipe.deconv(rgb_img, tile_size=64, overlap=24, guard_margin=8, rgb_mode="linked")
    assert dec_out.shape == rgb_img.shape and np.isfinite(dec_out).all()
    assert "native_rgb_joint" in pipe.get_runner("deconv_rgb").last_guardrails
    assert "spatial_psf_prior" in pipe.get_runner("deconv_rgb").last_guardrails
