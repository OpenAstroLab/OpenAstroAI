"""Denoise, StarSep, and Deconv architectures, adapters, tiling, and composite loss tests."""

from __future__ import annotations

import importlib.util
import json
import numpy as np
import pytest
import torch
import torch.nn as nn
import warnings
from dataclasses import asdict
from openastroai import cli
from openastroai.cli import main as cli_main
from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.data.clean_sources import ScientificPatchBank
from openastroai.eval import (
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    evaluate_starsep_suite,
)
from openastroai.eval.report import generate_scientific_report
from openastroai.export import (
    TiledDenoiser,
    TiledStarSeparator,
    build_release_manifest,
    export_coreml,
    export_onnx,
)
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

def test_base_model_param_budget_6m_to_12m() -> None:
    model = AstroDenoiseNAFNet(preset="base")
    n_params = model.count_parameters()
    assert 6_000_000 <= n_params <= 12_000_000, f"Unexpected param count {n_params}"


def test_tiny_model_non_divisible_shape_and_zero_strength_identity() -> None:
    model = AstroDenoiseNAFNet(preset="tiny").eval()
    x = torch.rand(2, 1, 130, 134, dtype=torch.float32) * 5.0

    with torch.no_grad():
        y_zero = model(x, denoise_strength=0.0, detail_preserve=0.5)
        y_half = model(x, denoise_strength=0.5, detail_preserve=0.5)
        y_full = model(x, denoise_strength=1.0, detail_preserve=0.9)

    assert y_zero.shape == x.shape
    assert torch.isfinite(y_full).all()
    max_err = float((y_zero - x).abs().max().item())
    assert max_err < 1e-5, f"denoise_strength=0 identity err {max_err}"
    # Different conditioning settings must produce distinct outputs
    assert float((y_full - y_half).abs().mean().item()) > 1e-5


def test_denoise_composite_loss_backward() -> None:
    torch.manual_seed(0)
    model = AstroDenoiseNAFNet(preset="tiny")
    noisy = torch.rand(2, 1, 64, 64, dtype=torch.float32) * 2.0 + 0.02
    clean = torch.rand(2, 1, 64, 64, dtype=torch.float32) * 2.0 + 0.02
    alpha = torch.tensor([0.3, 1.0], dtype=torch.float32)
    detail = torch.tensor([0.1, 0.9], dtype=torch.float32)

    pred = model(noisy, denoise_strength=alpha, detail_preserve=detail)
    criterion = DenoiseCompositeLoss()
    loss, metrics = criterion(pred, clean, detail_preserve=detail)

    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()

    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert sum(grad_norms) > 0.0


def test_tiled_denoiser_seamless_identity() -> None:
    model = AstroDenoiseNAFNet(preset="tiny").eval()
    img = np.random.default_rng(7).uniform(0.01, 2.0, size=(1, 1, 300, 340)).astype(np.float32)

    def _tile_fn(tile: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(tile)
            return model(t, denoise_strength=0.0, detail_preserve=0.5).numpy()

    tiled = TiledDenoiser(_tile_fn, tile_size=128, overlap=32)
    out = tiled.run(img)
    assert out.shape == img.shape
    assert float(np.max(np.abs(out - img))) < 1e-5


def test_starsep_base_param_budget_6m_to_12m() -> None:
    model = AstroStarSepNet(preset="base")
    n_params = model.count_parameters()
    assert 6_000_000 <= n_params <= 12_000_000, f"Unexpected StarSep param count {n_params}"


def test_starsep_tiny_reversibility_and_shapes() -> None:
    model = AstroStarSepNet(preset="tiny").eval()
    x = torch.rand(2, 1, 130, 134, dtype=torch.float32) * 4.0 + 0.02

    with torch.no_grad():
        out = model(x, return_aux=True)
        sl_only = model.forward_starless(x)

    assert out["starless"].shape == x.shape
    assert out["stars"].shape == x.shape
    assert out["star_mask"].shape == x.shape
    assert torch.isfinite(out["starless"]).all()
    assert torch.isfinite(out["stars"]).all()

    rev_err = float((out["starless"] + out["stars"] - x).abs().max().item())
    assert rev_err < 1e-5, f"Reversible residual {rev_err}"
    assert torch.allclose(out["starless"], sl_only, atol=1e-6)


def test_starsep_composite_loss_backward_both_branches() -> None:
    torch.manual_seed(0)
    model = AstroStarSepNet(preset="tiny")
    inp = torch.rand(2, 1, 64, 64, dtype=torch.float32) * 3.0 + 0.02
    t_sl = torch.rand(2, 1, 64, 64, dtype=torch.float32) * 0.4 + 0.02
    t_st = inp - t_sl
    m_star = (t_st > 0.2).float()
    m_gal = torch.zeros_like(m_star)
    m_gal[:, :, 16:26, 16:26] = 1.0

    pred = model(inp, return_aux=True)
    criterion = StarSepCompositeLoss()
    loss, metrics = criterion(pred, t_sl, t_st, m_star, m_gal)

    assert torch.isfinite(loss)
    assert metrics["loss_total"] > 0.0
    loss.backward()

    sl_grad = sum(p.grad.abs().sum().item() for p in model.dec_starless.parameters() if p.grad is not None)
    mk_grad = sum(p.grad.abs().sum().item() for p in model.dec_mask.parameters() if p.grad is not None)
    assert sl_grad > 0.0
    assert mk_grad > 0.0


def test_generate_starsep_batch_and_oracle_eval() -> None:
    cfg = AstroDegradationConfig(image_size=128, psf_mode="wave_optics", backend="numpy", seed=17)
    gen = OnlineAstroPairGenerator(cfg)
    batch = gen.generate_starsep_batch(2, snr_range=(15.0, 40.0))

    assert batch["input"].shape == (2, 1, 128, 128)
    assert batch["gt_star_mask"].sum().item() > 0
    assert batch["gt_galaxy_core_mask"].sum().item() > 0
    add_err = float((batch["target_starless"] + batch["target_stars"] - batch["input"]).abs().max().item())
    assert add_err < 1e-5

    def _oracle_sep(x_in: torch.Tensor) -> dict[str, torch.Tensor]:
        # Re-read matching seeded batch inside test via closure on single call
        return {"starless": batch["target_starless"], "stars": batch["target_stars"]}

    metrics = evaluate_starsep_suite(_oracle_sep, gen, n_batches=1, batch_size=2, seed=17)
    assert metrics["max_reversible_residual"] < 1e-5
    assert metrics["galaxy_core_false_removal_pct"] == 0.0


def test_tiled_star_separator_exact_reversibility() -> None:
    model = AstroStarSepNet(preset="tiny").eval()
    img = np.random.default_rng(42).uniform(0.02, 3.0, size=(1, 1, 300, 340)).astype(np.float32)

    def _tile_fn(tiles: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model.forward_starless(torch.from_numpy(tiles)).numpy()

    sep = TiledStarSeparator(_tile_fn, tile_size=128, overlap=32, batch_size=4)
    out = sep.run_separate(img)
    assert out["starless"].shape == img.shape
    assert out["stars"].shape == img.shape
    rev_err = float(np.max(np.abs(out["starless"] + out["stars"] - img)))
    assert rev_err < 1e-5


def test_deconv_base_param_budget_6m_to_12m() -> None:
    model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("base"))
    n_params = model.count_parameters()
    assert 6_000_000 <= n_params <= 12_000_000
    assert not any(isinstance(m, nn.AdaptiveAvgPool2d) for m in model.modules())


def test_deconv_tiny_non_divisible_and_zero_strength_identity() -> None:
    model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny")).eval()
    x = torch.rand(1, 1, 70, 74) + 0.05
    with torch.no_grad():
        y_id = model(x, correct_strength=0.0, sharpen_stars=0.8, sharpen_nonstellar=0.6)
        y_co = model(x, correct_only=True, sharpen_stars=1.0, sharpen_nonstellar=1.0)
        y_dc = model(x, correct_strength=1.0, sharpen_stars=0.9, sharpen_nonstellar=0.7)
    assert y_id.shape == x.shape
    assert y_co.shape == x.shape
    assert y_dc.shape == x.shape
    assert torch.allclose(y_id, x, atol=1e-5, rtol=1e-5)


def test_deconv_composite_loss_backward() -> None:
    model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny"))
    criterion = DeconvCompositeLoss()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    x = torch.rand(2, 1, 64, 64) + 0.05
    cond = torch.tensor([[1.0, 0.8, 0.5], [1.0, 0.0, 0.0]], dtype=torch.float32)
    target = torch.rand(2, 1, 64, 64) + 0.05
    m_star = (torch.rand(2, 1, 64, 64) > 0.92).float()
    m_gal = (torch.rand(2, 1, 64, 64) > 0.90).float()

    # Step 1: verify UNet & gate gradients (beta/gamma initialize at 0 for identity init)
    opt.zero_grad()
    pred = model.forward_tensor(x, cond)
    loss, parts = criterion(pred, target, m_star, m_gal)
    assert torch.isfinite(loss)
    assert all(k in parts for k in ("loss_total", "loss_asinh", "loss_grad", "loss_anti_ring", "loss_phot", "loss_wst"))
    loss.backward()
    assert model.intro.weight.grad is not None
    assert float(model.middle_blks[0].beta.grad.abs().sum().item()) > 0.0
    opt.step()

    # Step 2: once beta != 0, cond_mlp receives non-zero FiLM gradients
    opt.zero_grad()
    pred2 = model.forward_tensor(x, cond)
    loss2, _ = criterion(pred2, target, m_star, m_gal)
    loss2.backward()
    assert model.cond_mlp[0].weight.grad is not None
    assert float(model.cond_mlp[0].weight.grad.abs().sum().item()) > 0.0


def test_generate_deconv_batch_and_oracle_eval() -> None:
    suite_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=256,
            channels=1,
            psf_mode="analytic",
            n_stars_per_image=64,
            n_galaxies_per_image=8,
            backend="numpy",
            seed=3030,
        )
    )
    batch = suite_gen.generate_deconv_batch(2, snr_range=(20.0, 38.0))
    assert batch["input"].shape == (2, 1, 256, 256)
    assert batch["target"].shape == (2, 1, 256, 256)
    assert batch["cond_vec"].shape == (2, 3)
    assert (batch["cond_vec"] >= 0.0).all() and (batch["cond_vec"] <= 1.0).all()

    cache: dict[str, torch.Tensor] = {}
    orig_generate = suite_gen.generate_deconv_batch

    def _recording_generate(*args, **kwargs):
        out = orig_generate(*args, **kwargs)
        cache["input"] = out["input"]
        cache["target"] = out["target"]
        return out

    suite_gen.generate_deconv_batch = _recording_generate  # type: ignore[method-assign]

    def _oracle_fn(x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        if "input" in cache and cache["input"].shape == x.shape and torch.allclose(cache["input"], x):
            return cache["target"]
        return x

    suite = evaluate_deconv_suite(_oracle_fn, suite_gen, n_batches=2, batch_size=2, seed=6000)
    assert suite["fwhm_shrinkage_pct"] >= 35.0
    assert suite["false_star_rate_pct"] < 0.2
    assert suite["galaxy_ellipticity_pearson_r"] >= 0.96

    corner = evaluate_corner_coma_stress_test(_oracle_fn, suite_gen, n_batches=2, batch_size=2, seed=7000)
    assert corner["corner_ell_in_median"] >= 0.45
    assert corner["corner_ell_deconv_median"] < 0.10


def test_tiled_deconv_seamless() -> None:
    model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny")).eval()
    cond = torch.tensor([[1.0, 0.8, 0.5]], dtype=torch.float32)

    def _tile_fn(tile_np):
        with torch.no_grad():
            t = torch.from_numpy(tile_np)
            return model.forward_tensor(t, cond.expand(len(t), -1)).numpy()

    tiler = TiledDenoiser(_tile_fn, tile_size=64, overlap=16)
    img = torch.rand(1, 1, 90, 100).numpy()
    out = tiler.run(img)
    assert out.shape == img.shape

    tiler_guard = TiledDenoiser(_tile_fn, tile_size=64, overlap=24, guard_margin=6)
    out_guard = tiler_guard.run(img)
    assert out_guard.shape == img.shape
    assert torch.isfinite(torch.from_numpy(out_guard)).all()


def test_v11_loss_terms_finite_and_differentiable() -> None:
    x = torch.rand(2, 1, 64, 64, dtype=torch.float32) * 0.5 + 0.05

    # 1. Denoise w_pinpoint
    den_model = AstroDenoiseNAFNet(AstroDenoiseConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05))
    den_loss_fn = DenoiseCompositeLoss(asinh_scale=0.05, w_pinpoint=0.40)
    pred_den = den_model(x, denoise_strength=1.0, detail_preserve=0.65)
    loss_den, parts_den = den_loss_fn(pred_den, x * 1.1, torch.full((2,), 0.65))
    assert np.isfinite(parts_den["loss_pinpoint"]) and parts_den["loss_pinpoint"] > 0.0
    loss_den.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in den_model.parameters())

    # 2. StarSep w_bright_complete
    sep_model = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05))
    sep_loss_fn = StarSepCompositeLoss(asinh_scale=0.05, w_bright_complete=0.8)
    out_sep = sep_model(x, return_aux=True)
    m_star = torch.zeros_like(x)
    m_star[:, :, 16:48, 16:48] = 1.0
    loss_sep, parts_sep = sep_loss_fn(out_sep, x * 0.5, x * 0.8, m_star, torch.zeros_like(x))
    assert np.isfinite(parts_sep["loss_bright_complete"]) and parts_sep["loss_bright_complete"] > 0.0
    loss_sep.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in sep_model.parameters())

    # 3. Deconv w_low_snr_quiet
    dec_model = AstroDeconvNAFNet(AstroDeconvConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05))
    dec_loss_fn = DeconvCompositeLoss(asinh_scale=0.05, w_low_snr_quiet=2.0)
    cond = torch.tensor([[1.0, 0.85, 0.65], [1.0, 0.85, 0.65]], dtype=torch.float32)
    pred_dec = dec_model.forward_tensor(x, cond)
    loss_dec, parts_dec = dec_loss_fn(
        pred_dec,
        x * 0.9,
        torch.zeros_like(x),
        torch.zeros_like(x),
    )
    assert np.isfinite(parts_dec["loss_low_snr_quiet"]) and parts_dec["loss_low_snr_quiet"] >= 0.0
    loss_dec.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dec_model.parameters())


def test_starsep_undershoot_deadzone_and_asymmetric_crater_penalty() -> None:
    criterion = StarSepCompositeLoss(w_undershoot=18.0)

    t_sl = torch.full((1, 1, 64, 64), 0.25, dtype=torch.float32)
    t_st = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    m_star = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    m_gal = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    t_st[:, :, 29:34, 29:34] = 0.60
    m_star[:, :, 29:34, 29:34] = 1.0

    inp = t_sl + t_st
    logits = torch.where(m_star > 0.5, torch.full_like(m_star, 6.0), torch.full_like(m_star, -6.0))
    mask = torch.sigmoid(logits)

    # 1. Tiny negative perturbation inside dead-zone (< 0.006 linear, < 0.02 asinh) -> zero undershoot penalty
    sl_tiny = t_sl.clone()
    sl_tiny[:, :, 29:34, 29:34] = 0.25 - 0.003
    pred_tiny = {
        "starless": sl_tiny,
        "stars": inp - sl_tiny,
        "star_mask": mask,
        "mask_logits": logits,
        "x_cand": sl_tiny,
    }
    _, m_tiny = criterion(pred_tiny, t_sl, t_st, m_star, m_gal)
    assert m_tiny["loss_undershoot"] == 0.0

    # 2. Crater undershoot (0.15 vs 0.25) penalized strictly more than equal overshoot (0.35 vs 0.25)
    sl_under = t_sl.clone()
    sl_under[:, :, 29:34, 29:34] = 0.15
    sl_under.requires_grad_(True)
    pred_under = {
        "starless": sl_under,
        "stars": inp - sl_under,
        "star_mask": mask,
        "mask_logits": logits,
        "x_cand": sl_under,
    }
    loss_under, m_under = criterion(pred_under, t_sl, t_st, m_star, m_gal)

    sl_over = t_sl.clone()
    sl_over[:, :, 29:34, 29:34] = 0.35
    pred_over = {
        "starless": sl_over,
        "stars": inp - sl_over,
        "star_mask": mask,
        "mask_logits": logits,
        "x_cand": sl_over,
    }
    loss_over, m_over = criterion(pred_over, t_sl, t_st, m_star, m_gal)

    assert m_under["loss_undershoot"] > 0.0
    assert m_over["loss_undershoot"] == 0.0
    assert float(loss_under.item()) > float(loss_over.item())

    loss_under.backward()
    assert sl_under.grad is not None
    assert torch.all(torch.isfinite(sl_under.grad))
    assert float(sl_under.grad.abs().sum().item()) > 0.0


def test_starsep_local_annular_bg_loss_asymmetry_and_gradients():
    loss_fn = StarSepCompositeLoss(w_local_bg=5.0)
    b, h, w = 1, 64, 64
    target = torch.full((b, 1, h, w), 0.1, dtype=torch.float32)
    star_mask = torch.zeros((b, 1, h, w), dtype=torch.float32)
    star_mask[:, :, 30:34, 30:34] = 1.0
    gal_mask = torch.zeros((b, 1, h, w), dtype=torch.float32)
    stars = torch.zeros((b, 1, h, w), dtype=torch.float32)
    stars[:, :, 30:34, 30:34] = 2.0
    inp = target + stars

    def _pack(sl_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "starless": sl_tensor,
            "stars": inp - sl_tensor,
            "star_mask": star_mask,
            "mask_logits": (star_mask * 4.0 - 2.0),
        }

    # Checkerboard zero-mean noise should largely cancel under 11x11 local averaging
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    checker = ((((yy + xx) % 2) * 2 - 1).float() * 0.02).view(1, 1, h, w)
    pred_checker = target + checker
    _, logs_chk = loss_fn(_pack(pred_checker), target, stars, star_mask, gal_mask)

    # Coherent negative dark crater vs equal-magnitude positive halo ring in annulus around star
    pred_crater = (target - 0.02).detach().clone().requires_grad_(True)
    pred_halo = (target + 0.02).detach().clone().requires_grad_(True)

    loss_crater, logs_crater = loss_fn(_pack(pred_crater), target, stars, star_mask, gal_mask)
    loss_halo, logs_halo = loss_fn(_pack(pred_halo), target, stars, star_mask, gal_mask)

    assert logs_chk["loss_local_bg"] < 0.15 * logs_halo["loss_local_bg"]
    # Negative crater is weighted 2.0x vs 1.0x for positive halo
    ratio = logs_crater["loss_local_bg"] / max(logs_halo["loss_local_bg"], 1e-12)
    assert ratio == pytest.approx(2.0, rel=1e-3)

    loss_crater.backward()
    assert pred_crater.grad is not None and torch.isfinite(pred_crater.grad).all()
    assert float(pred_crater.grad.abs().sum()) > 0.0


def test_deconv_flux_conserve_and_peak_guard_loss():
    loss_fn = DeconvCompositeLoss(w_flux_conserve=2.0, w_peak_guard=1.0)
    b, h, w = 1, 64, 64
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    star = 0.08 * torch.exp(-0.5 * (((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (1.5 ** 2)))
    # Elevated pedestal matching normalize_linear_astro (0.05)
    target = (0.05 + star).view(b, 1, h, w).float()
    star_mask = (star > 0.005).view(b, 1, h, w).float()
    gal_mask = torch.zeros_like(star_mask)

    # Exact match gives near-zero flux conservation & peak guard losses
    _, logs_exact = loss_fn(target, target, star_mask, gal_mask)
    assert logs_exact["loss_flux_conserve"] < 1e-6
    assert logs_exact["loss_peak_guard"] < 1e-6

    # Uniform pedestal shift cancels in background-subtracted loss_flux_conserve
    pred_shifted = target + 0.03
    _, logs_shift = loss_fn(pred_shifted, target, star_mask, gal_mask)
    assert logs_shift["loss_flux_conserve"] < 1e-4

    # 2x inflated faint star flux triggers both loss_flux_conserve and loss_peak_guard with clean gradients
    pred_inflated = (0.05 + 2.0 * star).view(b, 1, h, w).float().detach().clone().requires_grad_(True)
    loss_inf, logs_inf = loss_fn(pred_inflated, target, star_mask, gal_mask)
    assert logs_inf["loss_flux_conserve"] > 0.5
    assert logs_inf["loss_peak_guard"] > 0.15
    loss_inf.backward()
    assert pred_inflated.grad is not None and torch.isfinite(pred_inflated.grad).all()
    assert float(pred_inflated.grad.abs().sum()) > 0.0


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


def test_differentiable_rgb_photometry_loss_tracks_color_and_centroid():
    loss_fn = DifferentiableRGBPhotometryLoss(asinh_scale=0.05)
    h, w = 96, 96
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")

    # Build synthetic 3-channel target with two colored stars on non-zero pedestals
    bg = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32).view(1, 3, 1, 1)
    s1 = torch.exp(-0.5 * (((yy - 32.0) / 1.4) ** 2 + ((xx - 32.0) / 1.4) ** 2))
    s2 = torch.exp(-0.5 * (((yy - 64.0) / 1.4) ** 2 + ((xx - 64.0) / 1.4) ** 2))
    c1 = torch.tensor([0.6, 0.3, 0.15], dtype=torch.float32).view(1, 3, 1, 1)
    c2 = torch.tensor([0.15, 0.35, 0.7], dtype=torch.float32).view(1, 3, 1, 1)
    tgt = bg + c1 * s1 + c2 * s2
    m_star = ((s1 + s2) > 0.05).float().view(1, 1, h, w)

    # Exact match gives near-zero loss
    exact = loss_fn(tgt, tgt, m_star)
    # Color-shifted prediction (boost R by 1.4x, suppress B by 0.7x) must give much larger loss & finite grad
    shifted = tgt.clone().detach().requires_grad_(True)
    color_scale = torch.tensor([1.4, 1.0, 0.7], dtype=torch.float32).view(1, 3, 1, 1)
    pred_col = bg + (shifted - bg) * color_scale
    l_col = loss_fn(pred_col, tgt, m_star)
    assert float(l_col.item()) > float(exact.item()) + 0.5
    l_col.backward()
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all()
    assert float(shifted.grad.abs().max()) > 0.0

    # Pure lateral chromatic shift (R shifted by +1px) also increases centroid drift penalty
    pred_shift = tgt.clone()
    pred_shift[:, 0, :, 1:] = tgt[:, 0, :, :-1]
    l_shift = loss_fn(pred_shift, tgt, m_star)
    assert float(l_shift.item()) > float(exact.item()) + 0.2


def test_starsep_context_bridge_step0_parity_and_gradients() -> None:
    torch.manual_seed(0)
    for ch in (1, 3):
        base = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=ch, context_bridge=False)).eval()
        v3 = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=ch, context_bridge=True)).eval()
        v3.load_state_dict(warm_start_state_dict(base.state_dict(), v3))

        x = torch.rand(1, ch, 64, 64) + 0.05
        with torch.no_grad():
            o_base = base(x)
            o_v3 = v3(x)
        assert float((o_base["starless"] - o_v3["starless"]).abs().max().item()) < 1e-6
        assert float((o_v3["starless"] + o_v3["stars"] - x).abs().max().item()) < 1e-6

        v3.train()
        assert v3.context_bridge is not None
        v3(x)["starless"].pow(2).mean().backward()
        assert v3.context_bridge.fuse.weight.grad is not None
        assert float(v3.context_bridge.fuse.weight.grad.abs().max().item()) > 0.0


def test_v30_correct_only_adapter_invariance_and_export(tmp_path: Path) -> None:
    torch.manual_seed(99)
    base_dec = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, correct_only_adapter=False)
    ).eval()
    v3_dec = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, correct_only_adapter=True)
    ).eval()
    v3_dec.load_state_dict(warm_start_state_dict(base_dec.state_dict(), v3_dec))
    assert v3_dec.correct_only_adapter is not None

    with torch.no_grad():
        torch.nn.init.normal_(v3_dec.correct_only_adapter.ending.weight, std=0.05)
        torch.nn.init.normal_(v3_dec.correct_only_adapter.ending.bias, std=0.02)
        x3 = torch.rand(1, 3, 64, 64) + 0.05
        psf3 = torch.randn(1, 3, 64, 64) * 0.2
        o_dec_base = base_dec(x3, correct_strength=1.0, sharpen_stars=0.85, sharpen_nonstellar=0.65, psf_map=psf3)
        o_dec_sharp = v3_dec(x3, correct_strength=1.0, sharpen_stars=0.85, sharpen_nonstellar=0.65, psf_map=psf3)
        o_dec_co_base = base_dec(x3, correct_only=True, psf_map=psf3)
        o_dec_co_v3 = v3_dec(x3, correct_only=True, psf_map=psf3)
    assert float((o_dec_base - o_dec_sharp).abs().max().item()) < 1e-6
    assert float((o_dec_co_v3 - o_dec_co_base).abs().max().item()) > 1e-4

    models = {
        "denoise": AstroDenoiseNAFNet(AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=3)).eval(),
        "starsep": AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=1, context_bridge=True)).eval(),
        "deconv_rgb": v3_dec,
    }
    ckpt_names = {
        "denoise": "denoise_nafnet_phase1.pt",
        "starsep": "starsep_nafnet_phase2.pt",
        "deconv_rgb": "deconv_rgb_psf_v2.pt",
    }
    onnx_names = {
        "denoise": "AstroDenoiseNAFNet_fp32.onnx",
        "starsep": "AstroStarSepNet_fp32.onnx",
        "deconv_rgb": "AstroDeconvRGB_fp32.onnx",
    }
    coreml_names = {
        "denoise": "AstroDenoiseNAFNet_fp16.mlpackage",
        "starsep": "AstroStarSepNet_fp16.mlpackage",
        "deconv_rgb": "AstroDeconvRGB_fp16.mlpackage",
    }

    has_coreml = importlib.util.find_spec("coremltools") is not None
    for task, model in models.items():
        pt_path = tmp_path / ckpt_names[task]
        torch.save({"config": model.config.__dict__, "model_state_dict": model.state_dict()}, pt_path)

        rep_onnx = export_onnx(task, pt_path, tmp_path / onnx_names[task], tile_size=64, verify=True)
        assert rep_onnx["onnx_checker_passed"] is True
        assert rep_onnx["pytorch_vs_onnx_asinh_mae"] < 1e-4

        if has_coreml:
            rep_cm = export_coreml(
                task,
                pt_path,
                tmp_path / coreml_names[task],
                tile_size=64,
                fp16=True,
                compute_units="CPU_AND_GPU",
                verify=True,
            )
            assert rep_cm["pytorch_vs_coreml_asinh_mae"] < 1e-2

    manifest = build_release_manifest(tmp_path, version="3.0.1")
    assert manifest["models"]["denoise"]["cond_dim"] == 3
    assert manifest["models"]["deconv_rgb"]["psf_prior_channels"] == 3

    # Verify runtime backward-compatibility: passing 2-tuple cond=(1.0, 0.5) to a 3-cond Denoise model
    den_runner = AstroModelRunner("denoise", tmp_path / onnx_names["denoise"], backend="onnx", device="cpu")
    assert den_runner.cond_dim == 3
    img = np.random.default_rng(11).uniform(0.05, 0.5, size=(64, 64)).astype(np.float32)
    out2 = den_runner.run_array(img, cond=(1.0, 0.5), tile_size=64, overlap=16, normalize="none")
    out3 = den_runner.run_array(img, cond=(1.0, 0.5, 0.0), tile_size=64, overlap=16, normalize="none")
    assert isinstance(out2, np.ndarray) and isinstance(out3, np.ndarray)
    assert float(np.max(np.abs(out2 - out3))) < 1e-6
