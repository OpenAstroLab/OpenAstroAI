"""Unit tests for Phase 2 StarSep model, loss, data synthesis, tiling, and evaluator."""

from __future__ import annotations

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_starsep_suite
from openastroai.export import TiledStarSeparator
from openastroai.losses import StarSepCompositeLoss
from openastroai.models import AstroStarSepNet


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
