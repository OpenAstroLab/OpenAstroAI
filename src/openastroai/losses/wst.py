"""Differentiable 2D log-Gabor Wavelet Scattering Transform (WST) in PyTorch.

Numerically aligned with ``obscu.summary_stats.compute_scattering_coefficients``
within < 1e-6 in float64 while supporting batched GPU autograd.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_log_gabor_bank(
    ny: int,
    nx: int,
    *,
    j_max: int = 3,
    l_angles: int = 4,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build oriented 2D log-Gabor wavelet bank ``psi_hat`` of shape ``(j_max, l_angles, ny, nx)``."""
    ky = torch.fft.fftfreq(ny, dtype=torch.float64, device=device) * (2.0 * math.pi)
    kx = torch.fft.fftfreq(nx, dtype=torch.float64, device=device) * (2.0 * math.pi)
    kyg, kxg = torch.meshgrid(ky, kx, indexing="ij")
    k_mag = torch.sqrt(kxg * kxg + kyg * kyg)
    k_angle = torch.atan2(kyg, kxg)
    safe_k = torch.where(k_mag > 0.0, k_mag, torch.ones_like(k_mag))

    sigma_log = 0.6
    sigma_ang = math.pi / (2.0 * max(l_angles, 1))

    bank = torch.empty((j_max, l_angles, ny, nx), dtype=torch.float64, device=device)
    nonzero_mask = k_mag > 0.0
    zeros = torch.zeros_like(k_mag)

    for j in range(j_max):
        k0 = math.pi * (2.0 ** (-(j + 1)))
        radial = torch.where(
            nonzero_mask,
            torch.exp(-0.5 * (torch.log(safe_k / k0) / sigma_log) ** 2),
            zeros,
        )
        for l_idx in range(l_angles):
            theta0 = l_idx * math.pi / l_angles
            diff = k_angle - theta0
            dtheta = torch.atan2(torch.sin(diff), torch.cos(diff))
            ang = torch.exp(-0.5 * (dtheta / sigma_ang) ** 2)
            bank[j, l_idx] = radial * ang

    return bank.to(dtype=dtype)


class WaveletScattering2D(nn.Module):
    """Differentiable 2D log-Gabor wavelet scattering moments ``S0``, ``S1``, ``S2``."""

    def __init__(
        self,
        j_max: int = 3,
        l_angles: int = 4,
        *,
        eps: float = 0.0,
    ) -> None:
        super().__init__()
        if j_max < 1:
            raise ValueError(f"j_max must be >= 1, got {j_max}")
        if l_angles < 1:
            raise ValueError(f"l_angles must be >= 1, got {l_angles}")
        self.j_max = int(j_max)
        self.l_angles = int(l_angles)
        self.eps = float(eps)
        self._bank_cache: dict[tuple[int, int, torch.dtype, torch.device], torch.Tensor] = {}

    def _get_bank(self, ny: int, nx: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = (ny, nx, dtype, device)
        bank = self._bank_cache.get(key)
        if bank is None:
            bank = build_log_gabor_bank(
                ny,
                nx,
                j_max=self.j_max,
                l_angles=self.l_angles,
                dtype=dtype,
                device=device,
            )
            self._bank_cache[key] = bank
        return bank

    def _complex_abs(self, z: torch.Tensor) -> torch.Tensor:
        if self.eps > 0.0:
            return torch.sqrt(z.real * z.real + z.imag * z.imag + self.eps)
        return torch.abs(z)

    def _real_abs(self, x: torch.Tensor) -> torch.Tensor:
        if self.eps > 0.0:
            return torch.sqrt(x * x + self.eps)
        return torch.abs(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute ``S0``, ``S1``, ``S2`` for input of shape ``(H, W)``, ``(B, H, W)``, or ``(B, C, H, W)``."""
        if x.ndim < 2 or x.ndim > 4:
            raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(x.shape)}")

        work_dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        x_work = x.to(dtype=work_dtype)
        ny, nx = x_work.shape[-2], x_work.shape[-1]
        prefix_shape = x_work.shape[:-2]

        psi_hat = self._get_bank(ny, nx, work_dtype, x_work.device)

        s0 = self._real_abs(x_work).mean(dim=(-2, -1))

        f_hat = torch.fft.fft2(x_work)
        u1 = self._complex_abs(torch.fft.ifft2(f_hat.unsqueeze(-3).unsqueeze(-3) * psi_hat))
        s1 = u1.mean(dim=(-2, -1)).mean(dim=-1)

        s2 = torch.zeros(
            (*prefix_shape, self.j_max, self.j_max),
            dtype=work_dtype,
            device=x_work.device,
        )
        for j1 in range(self.j_max - 1):
            u1_hat_j1 = torch.fft.fft2(u1[..., j1, :, :, :])
            for j2 in range(j1 + 1, self.j_max):
                u2 = self._complex_abs(
                    torch.fft.ifft2(u1_hat_j1.unsqueeze(-3) * psi_hat[j2].unsqueeze(-4))
                )
                s2[..., j1, j2] = u2.mean(dim=(-4, -3, -2, -1))

        return {"S0": s0, "S1": s1, "S2": s2}


class WaveletScattering2DLoss(nn.Module):
    """Weighted L1 loss on 2D wavelet scattering moments ``S0``, ``S1``, ``S2``."""

    def __init__(
        self,
        j_max: int = 3,
        l_angles: int = 4,
        *,
        w_s0: float = 0.25,
        w_s1: float = 1.0,
        w_s2: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.wst = WaveletScattering2D(j_max=j_max, l_angles=l_angles, eps=eps)
        self.w_s0 = float(w_s0)
        self.w_s1 = float(w_s1)
        self.w_s2 = float(w_s2)

        triu_idx = torch.triu_indices(j_max, j_max, offset=1)
        self.register_buffer("_triu_row", triu_idx[0], persistent=False)
        self.register_buffer("_triu_col", triu_idx[1], persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"pred shape {tuple(pred.shape)} != target shape {tuple(target.shape)}")

        p_stats = self.wst(pred)
        t_stats = self.wst(target)

        loss = self.w_s0 * F.l1_loss(p_stats["S0"], t_stats["S0"])
        loss = loss + self.w_s1 * F.l1_loss(p_stats["S1"], t_stats["S1"])

        if self._triu_row.numel() > 0:
            p_s2 = p_stats["S2"][..., self._triu_row, self._triu_col]
            t_s2 = t_stats["S2"][..., self._triu_row, self._triu_col]
            loss = loss + self.w_s2 * F.l1_loss(p_s2, t_s2)

        return loss
