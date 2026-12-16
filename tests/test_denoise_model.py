"""Unit tests for AstroDenoiseNAFNet, DenoiseCompositeLoss, and TiledDenoiser."""

from __future__ import annotations

import numpy as np
import torch

from openastroai.export import TiledDenoiser
from openastroai.losses import DenoiseCompositeLoss
from openastroai.models import AstroDenoiseNAFNet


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
