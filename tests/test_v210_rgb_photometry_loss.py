"""Unit tests for OpenAstroAI v2.1.0 differentiable RGB aperture photometry loss and 3-band clean patch mixing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.io import write_fits
from openastroai.losses import DeconvCompositeLoss, DifferentiableRGBPhotometryLoss, StarSepCompositeLoss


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


def test_generator_preserves_3band_clean_patches_and_losses_backprop(tmp_path: Path):
    # Create a distinct spatially-colored 3-band FITS clean patch (red left half, blue right half)
    patch = np.zeros((3, 128, 128), dtype=np.float32)
    patch[0, :, :64] = 1.0
    patch[1, :, :] = 0.5
    patch[2, :, 64:] = 1.0
    write_fits(tmp_path / "color_gal.fits", patch)

    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=128,
            channels=3,
            psf_mode="analytic",
            n_stars_per_image=24,
            n_galaxies_per_image=3,
            clean_patch_dir=str(tmp_path),
            clean_patch_mix_prob=1.0,
            backend="numpy",
            dtype="float32",
            seed=210,
        )
    )
    assert gen.patch_bank is not None and gen.patch_bank.preserve_channels is True

    sep_b = gen.generate_starsep_batch(2, v11_augment=True)
    assert sep_b["input"].shape == (2, 3, 128, 128)
    # Spatially varying RGB background color must be preserved across R vs B
    assert float((sep_b["starless_noiseless"][:, 0] - sep_b["starless_noiseless"][:, 2]).abs().max()) > 0.05

    dec_b = gen.generate_deconv_batch(2, v11_augment=True)
    assert dec_b["input"].shape == (2, 3, 128, 128) and dec_b["psf_map"].shape == (2, 3, 128, 128)

    # Verify both composite losses backpropagate cleanly with DifferentiableRGBPhotometryLoss
    p_sl = sep_b["target_starless"].clone().requires_grad_(True)
    p_st = sep_b["target_stars"].clone().requires_grad_(True)
    m_logits = torch.zeros_like(sep_b["gt_star_mask"]).requires_grad_(True)
    s_loss, s_logs = StarSepCompositeLoss(w_local_bg=4.0, w_rgb_color=2.5)(
        {"starless": p_sl, "stars": p_st, "star_mask": torch.sigmoid(m_logits), "mask_logits": m_logits},
        sep_b["target_starless"],
        sep_b["target_stars"],
        sep_b["gt_star_mask"],
        sep_b["gt_galaxy_core_mask"],
    )
    assert torch.isfinite(s_loss) and s_logs["loss_rgb_color"] >= 0.0
    s_loss.backward()
    assert torch.isfinite(p_sl.grad).all() and torch.isfinite(p_st.grad).all()

    p_dec = dec_b["target"].clone().requires_grad_(True)
    d_loss, d_logs = DeconvCompositeLoss(w_flux_conserve=1.0, w_rgb_color=2.5)(
        p_dec, dec_b["target"], dec_b["star_mask"], dec_b["gal_mask"]
    )
    assert torch.isfinite(d_loss) and d_logs["loss_rgb_color"] >= 0.0
    d_loss.backward()
    assert torch.isfinite(p_dec.grad).all()
