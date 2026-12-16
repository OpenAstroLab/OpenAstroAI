"""Composite Phase 2 StarSep loss: reversible inpainting, faint-star boost, and galaxy-core protection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from openastroai.models.denoise_nafnet import asinh_stretch

from .rgb_color import DifferentiableRGBPhotometryLoss
from .wst import WaveletScattering2D


class StarSepCompositeLoss(nn.Module):
    """Multi-objective loss balancing faint-star recall, nebula texture, and ObsCU galaxy-core protection."""

    def __init__(
        self,
        *,
        asinh_scale: float = 0.05,
        w_starless: float = 1.0,
        w_stars: float = 1.2,
        w_mask: float = 0.5,
        w_gal_protect: float = 3.0,
        w_wst: float = 0.25,
        w_bright_complete: float = 0.0,
        w_undershoot: float = 0.0,
        w_local_bg: float = 0.0,
        w_rgb_color: float = 0.0,
        w_artifact: float = 0.0,
    ) -> None:
        super().__init__()
        self.asinh_scale = float(asinh_scale)
        self.w_starless = float(w_starless)
        self.w_stars = float(w_stars)
        self.w_mask = float(w_mask)
        self.w_gal_protect = float(w_gal_protect)
        self.w_wst = float(w_wst)
        self.w_bright_complete = float(w_bright_complete)
        self.w_undershoot = float(w_undershoot)
        self.w_local_bg = float(w_local_bg)
        self.w_rgb_color = float(w_rgb_color)
        self.w_artifact = float(w_artifact)

        self.wst = WaveletScattering2D(j_max=3, l_angles=4, eps=1e-12)
        self.rgb_phot_loss = DifferentiableRGBPhotometryLoss(asinh_scale=self.asinh_scale)
        triu_idx = torch.triu_indices(3, 3, offset=1)
        self.register_buffer("_triu_row", triu_idx[0], persistent=False)
        self.register_buffer("_triu_col", triu_idx[1], persistent=False)

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        target_starless: torch.Tensor,
        target_stars: torch.Tensor,
        gt_star_mask: torch.Tensor,
        gt_galaxy_core_mask: torch.Tensor,
        gt_artifact_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        starless = pred["starless"].float()
        stars = pred["stars"].float()
        star_mask = pred["star_mask"].float()
        mask_logits = pred["mask_logits"].float()
        x_cand = pred.get("x_cand")

        t_sl = target_starless.float()
        t_st = target_stars.float()
        m_star = gt_star_mask.float()
        m_gal = gt_galaxy_core_mask.float()
        gal_nonstar = m_gal * (1.0 - m_star)
        sky_nonstar = (1.0 - m_star) * (1.0 - m_gal)
        faint_boost = torch.clamp(1.0 + 2.5 / (t_st.abs() / self.asinh_scale + 0.5), max=5.0)
        star_w = m_star * faint_boost

        # 1. Starless Asinh Charbonnier with faint-star boost + galaxy core preservation
        #    plus direct supervision on x_cand so dec_starless retains clean gradients
        y_sl = asinh_stretch(starless, self.asinh_scale)
        y_tsl = asinh_stretch(t_sl, self.asinh_scale)
        loss_sl_main = ((1.0 + 4.0 * star_w + 6.0 * gal_nonstar) * torch.sqrt((y_sl - y_tsl) ** 2 + 1e-6)).mean()
        if x_cand is not None:
            y_cand = asinh_stretch(x_cand.float(), self.asinh_scale)
            loss_cand = ((1.0 + 6.0 * star_w + 8.0 * gal_nonstar) * torch.sqrt((y_cand - y_tsl) ** 2 + 1e-6)).mean()
            loss_starless = loss_sl_main + 0.8 * loss_cand
        else:
            loss_starless = loss_sl_main

        # 2. Stars Asinh Charbonnier with faint-star boost + flux conservation + quiet sky
        y_st = asinh_stretch(stars, self.asinh_scale)
        y_tst = asinh_stretch(t_st, self.asinh_scale)
        loss_stars_asinh = ((1.0 + 6.0 * star_w) * torch.sqrt((y_st - y_tst) ** 2 + 1e-6)).mean()
        ap_sp = F.avg_pool2d(stars, kernel_size=7, stride=1, padding=3)
        ap_st = F.avg_pool2d(t_st, kernel_size=7, stride=1, padding=3)
        loss_stars_flux = (
            ((1.0 + 4.0 * star_w) * (ap_sp - ap_st).abs() / (ap_st.abs() + 0.02)).mean()
        )
        loss_sky_quiet = (sky_nonstar * (stars.abs() / self.asinh_scale + 0.25 * star_mask)).mean()
        loss_stars = loss_stars_asinh + 0.5 * loss_stars_flux + 0.10 * loss_sky_quiet

        # 3. Adversarial ObsCU galaxy-core protection (pixel, aperture, squared mask + hard-galaxy tail)
        leak_pix = stars.abs() / (t_sl.abs() + 0.02)
        ap_leak = F.avg_pool2d(stars.abs(), kernel_size=7, stride=1, padding=3) / (
            F.avg_pool2d(t_sl.abs(), kernel_size=7, stride=1, padding=3) + 0.02
        )
        gal_mean_pen = (
            gal_nonstar * (3.0 * leak_pix + 4.0 * ap_leak + 4.0 * star_mask + 12.0 * (star_mask ** 2))
        ).sum() / (gal_nonstar.sum() + 1e-3)
        hard_gal_mask = F.max_pool2d(gal_nonstar * star_mask, kernel_size=15, stride=8, padding=7).mean()
        hard_gal_leak = F.max_pool2d(gal_nonstar * ap_leak, kernel_size=15, stride=8, padding=7).mean()
        loss_gal_protect = gal_mean_pen + 1.5 * hard_gal_mask + 1.5 * hard_gal_leak

        # 4. Region-balanced star-mask BCE + Tversky loss (alpha=0.35 FP, beta=0.65 FN)
        bce = F.binary_cross_entropy_with_logits(mask_logits, m_star, reduction="none")
        pos_bce = (bce * m_star).sum() / (m_star.sum() + 1e-4)
        gal_bce = (bce * gal_nonstar).sum() / (gal_nonstar.sum() + 1e-4)
        sky_bce = (bce * sky_nonstar).sum() / (sky_nonstar.sum() + 1e-4)
        loss_bce = 1.5 * pos_bce + 4.0 * gal_bce + 0.5 * sky_bce

        tp = (star_mask * m_star).sum(dim=(-3, -2, -1))
        fp = (star_mask * (1.0 - m_star)).sum(dim=(-3, -2, -1))
        fn = ((1.0 - star_mask) * m_star).sum(dim=(-3, -2, -1))
        tversky = (tp + 1e-4) / (tp + 0.35 * fp + 0.65 * fn + 1e-4)
        loss_tversky = (1.0 - tversky).mean()
        loss_mask = loss_bce + 0.8 * loss_tversky

        # 5. WST texture preservation on inpainted starless background
        p_wst = self.wst(y_sl)
        t_wst = self.wst(y_tsl)
        p_s2 = p_wst["S2"][..., self._triu_row, self._triu_col]
        t_s2 = t_wst["S2"][..., self._triu_row, self._triu_col]
        loss_wst = (
            0.25 * F.l1_loss(p_wst["S0"], t_wst["S0"])
            + F.l1_loss(p_wst["S1"], t_wst["S1"])
            + F.l1_loss(p_s2, t_s2)
        )

        total = (
            self.w_starless * loss_starless
            + self.w_stars * loss_stars
            + self.w_mask * loss_mask
            + self.w_gal_protect * loss_gal_protect
            + self.w_wst * loss_wst
        )
        loss_bright_val = 0.0
        if self.w_bright_complete > 0.0:
            bright_star_w = m_star * (1.0 - m_gal) * torch.clamp(t_st.abs() / 0.25, 0.0, 4.0)
            denom_b = bright_star_w.sum() + 1e-4
            res_sl_pen = (bright_star_w * torch.sqrt((y_sl - y_tsl) ** 2 + 1e-6)).sum() / denom_b
            mask_under_pen = (bright_star_w * F.relu(0.85 - star_mask)).sum() / denom_b
            loss_bright = res_sl_pen + 1.5 * mask_under_pen
            total = total + self.w_bright_complete * loss_bright
            loss_bright_val = float(loss_bright.detach().item())

        loss_under_val = 0.0
        if self.w_undershoot > 0.0:
            m_ring = F.max_pool2d(m_star, kernel_size=11, stride=1, padding=5)
            under_sl = F.relu((y_tsl - y_sl) - 0.02)
            under_lin = F.relu((t_sl - starless) - 0.006)
            st_peak = F.max_pool2d(t_st.abs(), kernel_size=9, stride=1, padding=4)
            bright_gate = torch.clamp((st_peak - 0.03) / 0.12, 0.15, 1.0)
            w_u = (
                m_ring
                * bright_gate
                * (1.0 + 3.0 * torch.clamp(st_peak / 0.20, 0.0, 4.0))
                * (1.0 + 3.0 * torch.clamp(t_sl / 0.10, 0.0, 3.0))
            )
            denom_u = w_u.sum() + 1e-4
            loss_u = (w_u * (under_sl + 2.0 * (under_sl ** 2) + 3.0 * under_lin)).sum() / denom_u
            if x_cand is not None:
                under_cand = F.relu((y_tsl - y_cand) - 0.02)
                loss_u = (
                    loss_u
                    + 0.8 * (w_u * (under_cand + 2.0 * (under_cand ** 2))).sum() / denom_u
                    + 1.0 * (m_ring * F.relu(-x_cand.float())).mean()
                )
            loss_u = (
                loss_u
                + 2.0 * F.max_pool2d(m_ring * under_sl, kernel_size=15, stride=8, padding=7).mean()
                + 2.0 * (m_ring * F.relu(-starless)).mean()
            )
            total = total + self.w_undershoot * loss_u
            loss_under_val = float(loss_u.detach().item())

        loss_local_bg_val = 0.0
        if self.w_local_bg > 0.0:
            m_inner = F.max_pool2d(m_star, kernel_size=5, stride=1, padding=2)
            m_outer = F.max_pool2d(m_star, kernel_size=15, stride=1, padding=7)
            m_ann = torch.clamp(m_outer - m_inner, 0.0, 1.0) * (1.0 - m_gal)
            ann_cov = F.avg_pool2d(m_ann, kernel_size=11, stride=1, padding=5)
            mean_res = F.avg_pool2d((starless - t_sl) * m_ann, kernel_size=11, stride=1, padding=5) / (ann_cov + 1e-4)
            valid_ring = (ann_cov > 0.02).float()
            loss_lbg = (
                valid_ring * (2.0 * F.relu(-mean_res) + 1.0 * F.relu(mean_res))
            ).sum() / (valid_ring.sum() * float(starless.shape[1]) + 1e-4)
            total = total + self.w_local_bg * loss_lbg
            loss_local_bg_val = float(loss_lbg.detach().item())

        loss_rgb_color_val = 0.0
        if self.w_rgb_color > 0.0 and starless.shape[1] == 3:
            loss_rgb = self.rgb_phot_loss(
                stars,
                t_st,
                m_star,
                pred_starless=starless,
                target_starless=t_sl,
            )
            total = total + self.w_rgb_color * loss_rgb
            loss_rgb_color_val = float(loss_rgb.detach().item())

        loss_artifact_val = 0.0
        if self.w_artifact > 0.0 and gt_artifact_mask is not None:
            m_art = gt_artifact_mask.float() * (1.0 - m_gal)
            art_sum = m_art.sum()
            if float(art_sum.detach().item()) > 1.0:
                denom_a = art_sum * float(starless.shape[1]) + 1e-4
                art_sl = (m_art * torch.sqrt((y_sl - y_tsl) ** 2 + 1e-6)).sum() / denom_a
                art_st = (m_art * torch.sqrt((y_st - y_tst) ** 2 + 1e-6)).sum() / denom_a
                art_mask_pen = (m_art * F.relu(0.75 - star_mask)).sum() / (art_sum + 1e-4)
                loss_art = art_sl + art_st + 0.5 * art_mask_pen
                if x_cand is not None:
                    art_cand = (m_art * torch.sqrt((y_cand - y_tsl) ** 2 + 1e-6)).sum() / denom_a
                    loss_art = loss_art + 0.6 * art_cand
                total = total + self.w_artifact * loss_art
                loss_artifact_val = float(loss_art.detach().item())

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_starless": float(loss_starless.detach().item()),
            "loss_stars": float(loss_stars.detach().item()),
            "loss_mask": float(loss_mask.detach().item()),
            "loss_gal_protect": float(loss_gal_protect.detach().item()),
            "loss_wst": float(loss_wst.detach().item()),
            "loss_bright_complete": loss_bright_val,
            "loss_undershoot": loss_under_val,
            "loss_local_bg": loss_local_bg_val,
            "loss_rgb_color": loss_rgb_color_val,
            "loss_artifact": loss_artifact_val,
        }
        return total, metrics
