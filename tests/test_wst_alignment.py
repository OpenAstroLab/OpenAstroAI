"""Numerical alignment and autograd tests for 2D Wavelet Scattering Loss."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from obscu.summary_stats import compute_scattering_coefficients
from openastroai.losses import WaveletScattering2D, WaveletScattering2DLoss


@pytest.mark.parametrize("shape", [(64, 64), (128, 128)])
@pytest.mark.parametrize("seed", [0, 7])
def test_wst_matches_obscu_within_1e6(shape: tuple[int, int], seed: int) -> None:
    rng = np.random.default_rng(seed)
    field = rng.normal(loc=1.5, scale=0.8, size=shape).astype(np.float64)

    ref = compute_scattering_coefficients(field, j_max=3, l_angles=4, backend="numpy")
    wst = WaveletScattering2D(j_max=3, l_angles=4, eps=0.0)
    out = wst(torch.from_numpy(field))

    err_s0 = abs(float(out["S0"].item()) - float(ref["S0"]))
    err_s1 = float(np.max(np.abs(out["S1"].numpy() - np.asarray(ref["S1"]))))
    err_s2 = float(np.max(np.abs(out["S2"].numpy() - np.asarray(ref["S2"]))))

    assert err_s0 < 1e-6, f"S0 error {err_s0}"
    assert err_s1 < 1e-6, f"S1 error {err_s1}"
    assert err_s2 < 1e-6, f"S2 error {err_s2}"


def test_wst_batched_consistency() -> None:
    rng = np.random.default_rng(123)
    arr = rng.normal(size=(3, 2, 64, 64)).astype(np.float64)
    wst = WaveletScattering2D(j_max=3, l_angles=4, eps=0.0)

    batched = wst(torch.from_numpy(arr))
    assert batched["S0"].shape == (3, 2)
    assert batched["S1"].shape == (3, 2, 3)
    assert batched["S2"].shape == (3, 2, 3, 3)

    single = wst(torch.from_numpy(arr[1, 0]))
    assert torch.allclose(batched["S0"][1, 0], single["S0"], atol=1e-12)
    assert torch.allclose(batched["S1"][1, 0], single["S1"], atol=1e-12)
    assert torch.allclose(batched["S2"][1, 0], single["S2"], atol=1e-12)


def test_wst_loss_backward_with_zeros() -> None:
    torch.manual_seed(42)
    target = torch.rand((2, 1, 64, 64), dtype=torch.float32)
    sparse_mask = (torch.rand((2, 1, 64, 64)) > 0.5).to(torch.float32)
    pred = (torch.rand((2, 1, 64, 64), dtype=torch.float32) * sparse_mask).requires_grad_(True)

    criterion = WaveletScattering2DLoss(j_max=3, l_angles=4, eps=1e-12)
    loss = criterion(pred, target)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0

    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum().item() > 0.0
