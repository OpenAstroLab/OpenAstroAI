"""Phase 3 Deconv tests: architecture budget, local equivariance, loss grads, oracle gates, and tiling."""

from __future__ import annotations

import torch
import torch.nn as nn

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_corner_coma_stress_test, evaluate_deconv_suite
from openastroai.export import TiledDenoiser
from openastroai.losses import DeconvCompositeLoss
from openastroai.models import AstroDeconvConfig, AstroDeconvNAFNet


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
