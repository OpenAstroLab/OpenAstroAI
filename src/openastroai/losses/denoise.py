"""Composite Phase 1 denoising loss: Asinh Charbonnier + detail-modulated WST + aperture photometry."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from openastroai.models.denoise_nafnet import asinh_stretch

from .wst import WaveletScattering2D


class DenoiseCompositeLoss(nn.Module):
    """Physics-aware training loss conserving aperture photometry and multi-scale WST texture."""

    def __init__(
        self,
        *,
        asinh_scale: float = 0.05,
        w_asinh: float = 1.0,
        w_wst: float = 0.30,
        w_phot: float = 0.45,
        w_grad: float = 0.15,
        w_pinpoint: float = 0.0,
        aperture_kernels: tuple[int, ...] = (5, 11),
    ) -> None:
        super().__init__()
        self.asinh_scale = float(asinh_scale)
        self.w_asinh = float(w_asinh)
        self.w_wst = float(w_wst)
        self.w_phot = float(w_phot)
        self.w_grad = float(w_grad)
        self.w_pinpoint = float(w_pinpoint)
        self.aperture_kernels = tuple(int(k) for k in aperture_kernels)

        self.wst = WaveletScattering2D(j_max=3, l_angles=4, eps=1e-12)
        triu_idx = torch.triu_indices(3, 3, offset=1)
        self.register_buffer("_triu_row", triu_idx[0], persistent=False)
        self.register_buffer("_triu_col", triu_idx[1], persistent=False)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        detail_preserve: torch.Tensor | float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if pred.shape != target.shape:
            raise ValueError(f"pred shape {tuple(pred.shape)} != target shape {tuple(target.shape)}")

        pred_f = pred.float()
        target_f = target.float()
        b = pred_f.shape[0]

        if isinstance(detail_preserve, torch.Tensor):
            detail = torch.clamp(detail_preserve.float().reshape(b), 0.0, 1.0)
        else:
            detail = torch.full((b,), float(detail_preserve), device=pred_f.device, dtype=torch.float32)

        # 1. Asinh Charbonnier reconstruction loss
        y_p = asinh_stretch(pred_f, self.asinh_scale)
        y_t = asinh_stretch(target_f, self.asinh_scale)
        loss_asinh = torch.sqrt((y_p - y_t) ** 2 + 1e-6).mean()

        # 2. Detail-modulated 2D Wavelet Scattering loss (S0, S1, S2)
        p_wst = self.wst(y_p)
        t_wst = self.wst(y_t)
        s0_l1 = (p_wst["S0"] - t_wst["S0"]).abs().mean(dim=-1)
        s1_l1 = (p_wst["S1"] - t_wst["S1"]).abs().mean(dim=(-2, -1))
        p_s2 = p_wst["S2"][..., self._triu_row, self._triu_col]
        t_s2 = t_wst["S2"][..., self._triu_row, self._triu_col]
        s2_l1 = (p_s2 - t_s2).abs().mean(dim=(-2, -1))
        wst_per_sample = 0.25 * s0_l1 + s1_l1 + s2_l1
        wst_weights = 0.30 + 1.40 * detail
        loss_wst = (wst_per_sample * wst_weights).mean()

        # 3. Unbiased linear-flux multi-scale aperture photometry & signed star-flux conservation
        local_bg = F.avg_pool2d(target_f, kernel_size=21, stride=1, padding=10)
        phot_terms = []
        for k in self.aperture_kernels:
            ap_p = F.avg_pool2d(pred_f, kernel_size=k, stride=1, padding=k // 2)
            ap_t = F.avg_pool2d(target_f, kernel_size=k, stride=1, padding=k // 2)
            bg_ref = ap_t.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
            salience = 1.0 + 4.0 * torch.clamp(ap_t / bg_ref, 0.0, 10.0)
            rel_err = (ap_p - ap_t).abs() / (ap_t.abs() + 0.02)
            # Unbiased linear MSE counters concave-asinh Jensen shrinkage on stars
            lin_mse = 20.0 * (salience * ((ap_p - ap_t) ** 2) / (ap_t.abs() + 0.05)).mean()
            star_mask = (ap_t > (local_bg + 0.015)).float()
            signed_bias = 2.0 * (
                (star_mask * (ap_p - ap_t)).sum(dim=(-3, -2, -1)).abs()
                / ((star_mask * ap_t).sum(dim=(-3, -2, -1)).abs() + 1e-2)
            ).mean()
            phot_terms.append((salience * rel_err).mean() + lin_mse + signed_bias)

        global_bias = (
            (pred_f.mean(dim=(-2, -1)) - target_f.mean(dim=(-2, -1))).abs()
            / (target_f.mean(dim=(-2, -1)).abs() + 0.02)
        ).mean()
        loss_phot = sum(phot_terms) / max(len(phot_terms), 1) + global_bias

        # 4. Detail-modulated spatial gradient loss in Asinh domain
        grad_y = (y_p[:, :, 1:, :] - y_p[:, :, :-1, :]) - (y_t[:, :, 1:, :] - y_t[:, :, :-1, :])
        grad_x = (y_p[:, :, :, 1:] - y_p[:, :, :, :-1]) - (y_t[:, :, :, 1:] - y_t[:, :, :, :-1])
        grad_per_sample = 0.5 * (
            grad_y.abs().mean(dim=(-3, -2, -1)) + grad_x.abs().mean(dim=(-3, -2, -1))
        )
        grad_weights = 0.20 + 0.80 * detail
        loss_grad = (grad_per_sample * grad_weights).mean()

        total = (
            self.w_asinh * loss_asinh
            + self.w_wst * loss_wst
            + self.w_phot * loss_phot
            + self.w_grad * loss_grad
        )
        loss_pin_val = 0.0
        if self.w_pinpoint > 0.0:
            ap3_p = F.avg_pool2d(pred_f, kernel_size=3, stride=1, padding=1)
            ap3_t = F.avg_pool2d(target_f, kernel_size=3, stride=1, padding=1)
            pin_mask = (ap3_t > (local_bg + 0.004)).float()
            detail_w = (0.5 + detail).view(b, 1, 1, 1)
            pin_peak = (
                detail_w * pin_mask * (ap3_p - ap3_t).abs() / (ap3_t.abs() + 0.01)
            ).mean()
            gx_t = y_t[:, :, :, 1:] - y_t[:, :, :, :-1]
            gy_t = y_t[:, :, 1:, :] - y_t[:, :, :-1, :]
            fil_x = (gx_t.abs() > 0.015).float()
            fil_y = (gy_t.abs() > 0.015).float()
            fil_grad = 0.5 * (
                (detail_w * fil_x * grad_x.abs()).mean() + (detail_w * fil_y * grad_y.abs()).mean()
            )
            loss_pin = pin_peak + 1.5 * fil_grad
            total = total + self.w_pinpoint * loss_pin
            loss_pin_val = float(loss_pin.detach().item())

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_asinh": float(loss_asinh.detach().item()),
            "loss_wst": float(loss_wst.detach().item()),
            "loss_phot": float(loss_phot.detach().item()),
            "loss_grad": float(loss_grad.detach().item()),
            "loss_pinpoint": loss_pin_val,
        }
        return total, metrics
