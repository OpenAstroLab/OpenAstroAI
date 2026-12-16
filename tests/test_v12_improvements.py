"""Regression tests for OpenAstroAI v1.2.0 dark-hole loss, stretched-Deconv damping, and StarSep floor clamp."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from openastroai.io import estimate_sky_stats
from openastroai.losses import StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)
from openastroai.runtime import AstroModelRunner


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


def test_deconv_runner_stretched_input_damping_and_bounds(tmp_path: Path, monkeypatch) -> None:
    cfg = AstroDeconvConfig.from_preset("tiny")
    model = AstroDeconvNAFNet(cfg).eval()
    with torch.no_grad():
        model.ending.bias.fill_(2.5)
    ckpt_path = tmp_path / "deconv_tiny.pt"
    torch.save({"config": cfg.__dict__, "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(1201)
    # Pre-stretched non-linear image: bright nebula ramp lifts median well above dark corner while keeping SNR >= 15
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    img = (0.15 + 0.45 * (xx / 127.0) + rng.normal(0.0, 0.002, size=(128, 128))).astype(np.float32)
    img += (0.40 * np.exp(-((yy - 64) ** 2 + (xx - 64) ** 2) / (2.0 * 2.5 ** 2))).astype(np.float32)

    bg_in, sig_in = estimate_sky_stats(img)
    runner = AstroModelRunner(task="deconv", model_path=ckpt_path, backend="pytorch")

    unguarded = runner.run_array(
        img,
        cond=(0.6, 0.85, 0.85),
        tile_size=128,
        overlap=0,
        guard_margin=0,
        normalize="none",
        warn_domain=False,
    )
    assert float(np.max(unguarded)) > 2.0 * float(np.max(img))

    captured_conds: list[tuple[float, float, float]] = []
    orig_forward = AstroDeconvNAFNet.forward_tensor

    def _spy(self_m: AstroDeconvNAFNet, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        captured_conds.append(tuple(float(v) for v in cond[0].detach().cpu().tolist()))
        return orig_forward(self_m, x, cond)

    monkeypatch.setattr(AstroDeconvNAFNet, "forward_tensor", _spy)

    out = runner.run_array(
        img,
        cond=(0.6, 0.85, 0.85),
        tile_size=128,
        overlap=0,
        guard_margin=0,
        normalize="auto",
    )
    assert runner.last_domain_check is not None
    assert runner.last_domain_check.is_likely_stretched is True
    assert runner.last_domain_check.dynamic_snr >= 15.0
    assert captured_conds
    assert np.allclose(captured_conds[-1], (0.6, 0.85 * 0.45, 0.85 * 0.45), atol=1e-5)

    # Stretched output bounds clamp: [min_in - 3*sig, max_in + 0.25*(max_in - bg)]
    lo = float(np.min(img)) - 3.0 * sig_in
    hi = float(np.max(img)) + 0.25 * max(float(np.max(img)) - bg_in, 0.0)
    assert np.all(np.isfinite(out))
    assert float(np.min(out)) >= lo - 1e-5
    assert float(np.max(out)) <= hi + 1e-5


def test_starsep_runner_positive_floor_clamp_and_reversibility(tmp_path: Path) -> None:
    cfg = AstroStarSepConfig.from_preset("tiny")
    model = AstroStarSepNet(cfg).eval()
    ckpt_path = tmp_path / "starsep_tiny.pt"
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(1202)
    img = (0.25 + rng.normal(0.0, 0.004, size=(128, 128))).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    img += (1.20 * np.exp(-((yy - 64) ** 2 + (xx - 64) ** 2) / (2.0 * 2.0 ** 2))).astype(np.float32)
    assert float(np.min(img)) > 0.0

    _, sig_in = estimate_sky_stats(img)
    runner = AstroModelRunner(task="starsep", model_path=ckpt_path, backend="pytorch")
    res = runner.run_array(
        img,
        tile_size=128,
        overlap=0,
        guard_margin=0,
        normalize="auto",
    )
    starless = res["starless"]
    stars = res["stars"]

    expected_floor = max(0.0, float(np.min(img)) - 2.0 * sig_in)
    assert float(np.min(starless)) >= expected_floor - 1e-6
    assert float(np.max(np.abs((starless + stars) - img))) < 1e-5
