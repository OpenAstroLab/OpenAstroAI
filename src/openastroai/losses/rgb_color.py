"""Differentiable circular-aperture RGB magnitude color & inter-channel centroid alignment loss."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from openastroai.models.denoise_nafnet import asinh_stretch

_MAG_SCALE = 2.5 / math.log(10.0)


def _build_aperture_kernels() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build static 23x23 circular aperture, outer annulus, and first-moment kernels."""
    half = 11
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)

    ap5 = (rr <= 5.0).float()
    ap5 = ap5 / ap5.sum().clamp_min(1.0)

    ap3 = (rr <= 3.5).float()
    ap3 = ap3 / ap3.sum().clamp_min(1.0)

    ann = ((rr >= 7.5) & (rr <= 11.0)).float()
    ann = ann / ann.sum().clamp_min(1.0)

    ky = ap5 * yy
    kx = ap5 * xx

    # Expand to depthwise (3, 1, 23, 23) for 3-channel RGB convolution
    def _dw(k: torch.Tensor) -> torch.Tensor:
        return k.view(1, 1, 23, 23).repeat(3, 1, 1, 1).contiguous()

    return _dw(ap5), _dw(ap3), _dw(ann), _dw(ky), _dw(kx)


class DifferentiableRGBPhotometryLoss(nn.Module):
    """Exact differentiable stellar aperture magnitude color, flux, and centroid alignment loss.

    Directly mirrors ``measure_rgb_star_color_preservation`` by measuring local
    background-subtracted circular aperture fluxes (``r <= 5.0`` and ``r <= 3.5`` minus
    annulus ``7.5 <= r <= 11.0``) at detected star peaks and penalizing:
    1. Magnitude color errors ``|Δ(R-G)| + |Δ(G-B)| + 0.5 |Δ(R-B)|`` (in mag).
    2. Multi-scale per-channel relative aperture flux errors.
    3. Inter-channel first-moment centroid drift ``|(c_R - c_G) - (c_R_gt - c_G_gt)|``.
    4. Pairwise Asinh channel-difference consistency on stars and optional starless background.
    """

    def __init__(self, *, asinh_scale: float = 0.05, min_flux: float = 0.015) -> None:
        super().__init__()
        self.asinh_scale = float(asinh_scale)
        self.min_flux = float(min_flux)
        k_ap5, k_ap3, k_ann, k_y, k_x = _build_aperture_kernels()
        self.register_buffer("_k_diff5", k_ap5 - k_ann, persistent=False)
        self.register_buffer("_k_diff3", k_ap3 - k_ann, persistent=False)
        self.register_buffer("_k_ap5", k_ap5, persistent=False)
        self.register_buffer("_k_ann", k_ann, persistent=False)
        self.register_buffer("_k_y", k_y, persistent=False)
        self.register_buffer("_k_x", k_x, persistent=False)

    @staticmethod
    def _pair_diffs(z: torch.Tensor) -> torch.Tensor:
        return torch.stack([z[:, 0] - z[:, 1], z[:, 1] - z[:, 2], z[:, 0] - z[:, 2]], dim=1)

    def _aperture_color_and_flux(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        peak_mask: torch.Tensor,
        kernel_diff: torch.Tensor,
        *,
        flux_floor: float = 0.002,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fp = F.conv2d(pred, kernel_diff, padding=11, groups=3)
        ft = F.conv2d(target, kernel_diff, padding=11, groups=3)

        # Valid star peaks where all 3 channels carry genuine SNR above sky noise
        min_ft = ft.amin(dim=1, keepdim=True)
        valid = peak_mask * (min_ft > self.min_flux).float()
        # Gently emphasize medium/faint real stars without letting sky noise dominate
        weight = valid * torch.clamp(1.0 + 0.04 / (min_ft.clamp_min(self.min_flux) + 0.03), max=2.2)
        denom = weight.sum().clamp_min(1.0)

        log_fp = torch.log(fp.clamp_min(flux_floor))
        log_ft = torch.log(ft.clamp_min(flux_floor))
        d_rg = _MAG_SCALE * ((log_fp[:, 0:1] - log_fp[:, 1:2]) - (log_ft[:, 0:1] - log_ft[:, 1:2]))
        d_gb = _MAG_SCALE * ((log_fp[:, 1:2] - log_fp[:, 2:3]) - (log_ft[:, 1:2] - log_ft[:, 2:3]))
        d_rb = _MAG_SCALE * ((log_fp[:, 0:1] - log_fp[:, 2:3]) - (log_ft[:, 0:1] - log_ft[:, 2:3]))

        # Huber-capped magnitude error so noisy outliers never destabilize recall or anti-ringing
        mag_err = (
            F.smooth_l1_loss(d_rg, torch.zeros_like(d_rg), reduction="none", beta=0.10).clamp(max=1.5)
            + F.smooth_l1_loss(d_gb, torch.zeros_like(d_gb), reduction="none", beta=0.10).clamp(max=1.5)
            + 0.5 * F.smooth_l1_loss(d_rb, torch.zeros_like(d_rb), reduction="none", beta=0.10).clamp(max=1.5)
        )
        loss_mag = (weight * mag_err).sum() / denom

        # Penalize collapsed predicted aperture flux gently
        neg_pen = (weight * F.relu(0.25 * ft - fp) / (ft.clamp_min(self.min_flux) + 0.005)).sum() / (3.0 * denom)

        rel_flux = (fp - ft).abs() / (ft.abs() + 0.005)
        loss_flux = (weight * rel_flux.clamp(max=2.0)).sum() / (3.0 * denom)
        return loss_mag + 0.8 * neg_pen, loss_flux, valid

    def forward(
        self,
        pred_stars_or_img: torch.Tensor,
        target_stars_or_img: torch.Tensor,
        star_mask: torch.Tensor,
        *,
        pred_starless: torch.Tensor | None = None,
        target_starless: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p = pred_stars_or_img.float()
        t = target_stars_or_img.float()
        m = star_mask.float()

        # Detect local star centers from target background-subtracted r=3.5 aperture map (11px border excluded)
        ft_det = F.conv2d(t, self._k_diff3, padding=11, groups=3)
        t_lum = ft_det.mean(dim=1, keepdim=True)
        local_max = F.max_pool2d(t_lum, kernel_size=5, stride=1, padding=2)
        border = torch.zeros_like(m)
        if m.shape[-2] > 24 and m.shape[-1] > 24:
            border[:, :, 12:-12, 12:-12] = 1.0
        else:
            border.fill_(1.0)
        peak_mask = m * border * ((t_lum >= local_max - 1e-7) & (t_lum > self.min_flux)).float()

        # 1. Multi-scale background-subtracted aperture magnitude color & relative flux loss
        mag5, flux5, valid5 = self._aperture_color_and_flux(p, t, peak_mask, self._k_diff5)
        mag3, flux3, _ = self._aperture_color_and_flux(p, t, peak_mask, self._k_diff3)
        loss_ap_mag = 0.65 * mag5 + 0.35 * mag3
        loss_ap_flux = 0.60 * flux5 + 0.40 * flux3

        # 2. Differentiable inter-channel centroid drift on background-subtracted star spots
        bg_p = F.conv2d(p, self._k_ann, padding=11, groups=3)
        bg_t = F.conv2d(t, self._k_ann, padding=11, groups=3)
        net_p = (p - bg_p).clamp_min(0.0)
        net_t = (t - bg_t).clamp_min(0.0)
        den_p = F.conv2d(net_p, self._k_ap5, padding=11, groups=3).clamp_min(5e-4)
        den_t = F.conv2d(net_t, self._k_ap5, padding=11, groups=3).clamp_min(5e-4)
        cy_p = F.conv2d(net_p, self._k_y, padding=11, groups=3) / den_p
        cx_p = F.conv2d(net_p, self._k_x, padding=11, groups=3) / den_p
        cy_t = F.conv2d(net_t, self._k_y, padding=11, groups=3) / den_t
        cx_t = F.conv2d(net_t, self._k_x, padding=11, groups=3) / den_t

        dcy_rg = (cy_p[:, 0:1] - cy_p[:, 1:2]) - (cy_t[:, 0:1] - cy_t[:, 1:2])
        dcx_rg = (cx_p[:, 0:1] - cx_p[:, 1:2]) - (cx_t[:, 0:1] - cx_t[:, 1:2])
        dcy_gb = (cy_p[:, 1:2] - cy_p[:, 2:3]) - (cy_t[:, 1:2] - cy_t[:, 2:3])
        dcx_gb = (cx_p[:, 1:2] - cx_p[:, 2:3]) - (cx_t[:, 1:2] - cx_t[:, 2:3])
        drift = torch.sqrt(dcy_rg ** 2 + dcx_rg ** 2 + 1e-6) + torch.sqrt(dcy_gb ** 2 + dcx_gb ** 2 + 1e-6)
        loss_centroid = (valid5 * drift).sum() / valid5.sum().clamp_min(1.0)

        # 3. Pairwise Asinh channel-difference consistency on stars + optional starless background
        y_p = asinh_stretch(p, self.asinh_scale)
        y_t = asinh_stretch(t, self.asinh_scale)
        m_den = m.sum().clamp_min(1.0)
        pair_star = (m * (self._pair_diffs(y_p) - self._pair_diffs(y_t)).abs()).sum() / (3.0 * m_den)

        total = 1.1 * loss_ap_mag + 0.6 * loss_ap_flux + 1.0 * loss_centroid + 0.4 * pair_star

        if pred_starless is not None and target_starless is not None:
            sl_p = pred_starless.float()
            sl_t = target_starless.float()
            y_slp = asinh_stretch(sl_p, self.asinh_scale)
            y_slt = asinh_stretch(sl_t, self.asinh_scale)
            pair_sl = ((1.0 + 3.0 * m) * (self._pair_diffs(y_slp) - self._pair_diffs(y_slt)).abs()).mean()
            # Suppress per-channel background color bias inside starless aperture under removed stars
            sl_res = F.conv2d(sl_p - sl_t, self._k_ap5, padding=11, groups=3) / max(self.asinh_scale, 1e-4)
            sl_col_bias = (valid5 * self._pair_diffs(sl_res).abs().clamp(max=2.0)).sum() / (3.0 * valid5.sum().clamp_min(1.0))
            total = total + 0.4 * pair_sl + 0.6 * sl_col_bias

        return total
