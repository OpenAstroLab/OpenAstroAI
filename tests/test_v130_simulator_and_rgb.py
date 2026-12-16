"""Unit and regression tests for v1.3.0 Part 2 simulator, annular loss, and linked RGB upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openastroai import cli
from openastroai.data.clean_sources import ScientificPatchBank
from openastroai.io import AstroImage, denormalize_linear_astro, normalize_linear_astro, read_fits, write_fits
from openastroai.losses import StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)
from openastroai.optics.halos import apply_bright_star_halos
from openastroai.optics.pupil import PupilConfig, build_pupil_amplitude
from openastroai.runtime import AstroPipeline


def test_pupil_curved_vanes_and_rasa_cable():
    base = build_pupil_amplitude(
        PupilConfig(grid_size=64, obstruction_ratio=0.32, n_vanes=4, vane_width_frac=0.04, vane_angle_rad=0.0),
        backend="numpy",
    )
    curved = build_pupil_amplitude(
        PupilConfig(
            grid_size=64,
            obstruction_ratio=0.32,
            n_vanes=4,
            vane_width_frac=0.04,
            vane_angle_rad=0.0,
            vane_curvature=0.25,
        ),
        backend="numpy",
    )
    assert curved.shape == (64, 64)
    assert float(np.max(np.abs(curved - base))) > 0.5
    # Straight 4-vane cross at angle=0 is symmetric across x=0 and y=0; curvature breaks reflection symmetry
    assert float(np.mean(np.abs(curved - curved[::-1, :]))) > 1e-3

    # RASA/HyperStar curved cable routing on 0-vane obstructed aperture breaks quadrant symmetry
    rasa_base = build_pupil_amplitude(
        PupilConfig(grid_size=64, obstruction_ratio=0.38, n_vanes=0, curved_cable_frac=0.0),
        backend="numpy",
    )
    rasa_cable = build_pupil_amplitude(
        PupilConfig(grid_size=64, obstruction_ratio=0.38, n_vanes=0, curved_cable_frac=0.08),
        backend="numpy",
    )
    assert float(np.sum(rasa_base) - np.sum(rasa_cable)) > 5.0
    # Left half (x < 0) should remain untouched while right half (x >= 0) carries the cable arc
    np.testing.assert_allclose(rasa_cable[:, :30], rasa_base[:, :30], atol=1e-6)
    assert float(np.mean(np.abs(rasa_cable[:, 34:] - rasa_base[:, 34:]))) > 1e-3


def test_halos_eccentric_shift_and_secondary_ring_no_wraparound():
    src = np.zeros((1, 96, 96), dtype=np.float32)
    src[0, 48, 48] = 20.0

    centered = apply_bright_star_halos(
        src, halo_strength=0.25, halo_radius_px=10.0, flux_threshold=2.0, xp=np, dtype="float32"
    )
    eccentric = apply_bright_star_halos(
        src,
        halo_strength=0.25,
        halo_radius_px=10.0,
        flux_threshold=2.0,
        eccentric_shift_yx=(5.0, -4.0),
        xp=np,
        dtype="float32",
    )
    with_sec = apply_bright_star_halos(
        src,
        halo_strength=0.25,
        halo_radius_px=10.0,
        flux_threshold=2.0,
        secondary_ring_strength=0.4,
        xp=np,
        dtype="float32",
    )

    h_c = np.maximum(centered[0] - src[0], 0.0)
    h_e = np.maximum(eccentric[0] - src[0], 0.0)
    h_s = np.maximum(with_sec[0] - src[0], 0.0)
    yy, xx = np.mgrid[0:96, 0:96]
    cy_c = float(np.sum(yy * h_c) / np.sum(h_c))
    cx_c = float(np.sum(xx * h_c) / np.sum(h_c))
    cy_e = float(np.sum(yy * h_e) / np.sum(h_e))
    cx_e = float(np.sum(xx * h_e) / np.sum(h_e))
    assert (cy_e - cy_c) > 2.5
    assert (cx_e - cx_c) < -2.0

    # Secondary ring at r ~= 1.85 * 10 = 18.5 px boosts outer annulus energy relative to centered single ring
    rr = np.hypot(yy - 48.0, xx - 48.0)
    outer_ring = (rr >= 16.0) & (rr <= 21.0)
    assert float(np.mean(h_s[outer_ring])) > float(np.mean(h_c[outer_ring])) * 1.4

    # Edge star with eccentric shift + secondary ring must still have zero circular wraparound
    edge = np.zeros((1, 96, 96), dtype=np.float32)
    edge[0, 3, 3] = 20.0
    out_edge = apply_bright_star_halos(
        edge,
        halo_strength=0.25,
        halo_radius_px=10.0,
        flux_threshold=2.0,
        eccentric_shift_yx=(4.0, 4.0),
        secondary_ring_strength=0.35,
        xp=np,
        dtype="float32",
    )
    near_peak = float(np.max(out_edge[0, :24, :24] - edge[0, :24, :24]))
    opp_peak = float(np.max(np.abs(out_edge[0, -10:, -10:] - edge[0, -10:, -10:])))
    assert near_peak > 1e-4
    assert (opp_peak / near_peak) < 1e-6


def test_clean_patch_bank_loads_fits_without_astropy_and_preserves_rgb(tmp_path: Path):
    rng = np.random.default_rng(130)
    mono = (rng.uniform(0.0, 1.0, (48, 48)) + 0.2).astype(np.float32)
    rgb = np.stack(
        [
            rng.uniform(0.1, 1.0, (48, 48)).astype(np.float32),
            rng.uniform(0.2, 1.2, (48, 48)).astype(np.float32),
            rng.uniform(0.05, 0.8, (48, 48)).astype(np.float32),
        ],
        axis=0,
    )
    write_fits(tmp_path / "mono.fits", mono)
    write_fits(tmp_path / "rgb.fits", rgb)

    bank_2d = ScientificPatchBank.from_directory(tmp_path, preserve_channels=False)
    batch_2d = bank_2d.sample_batch(batch_size=3, image_size=32, seed=7, xp=np)
    assert batch_2d.shape == (3, 32, 32)
    assert np.all(np.isfinite(batch_2d)) and float(batch_2d.min()) >= 0.0

    bank_3d = ScientificPatchBank.from_directory(tmp_path, preserve_channels=True)
    batch_3d = bank_3d.sample_batch(batch_size=4, image_size=32, seed=9, xp=np)
    assert batch_3d.shape == (4, 3, 32, 32)
    assert np.all(np.isfinite(batch_3d)) and float(batch_3d.min()) >= 0.0


def test_starsep_local_annular_bg_loss_asymmetry_and_gradients():
    loss_fn = StarSepCompositeLoss(w_local_bg=5.0)
    b, h, w = 1, 64, 64
    target = torch.full((b, 1, h, w), 0.1, dtype=torch.float32)
    star_mask = torch.zeros((b, 1, h, w), dtype=torch.float32)
    star_mask[:, :, 30:34, 30:34] = 1.0
    gal_mask = torch.zeros((b, 1, h, w), dtype=torch.float32)
    stars = torch.zeros((b, 1, h, w), dtype=torch.float32)
    stars[:, :, 30:34, 30:34] = 2.0
    inp = target + stars

    def _pack(sl_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "starless": sl_tensor,
            "stars": inp - sl_tensor,
            "star_mask": star_mask,
            "mask_logits": (star_mask * 4.0 - 2.0),
        }

    # Checkerboard zero-mean noise should largely cancel under 11x11 local averaging
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    checker = ((((yy + xx) % 2) * 2 - 1).float() * 0.02).view(1, 1, h, w)
    pred_checker = target + checker
    _, logs_chk = loss_fn(_pack(pred_checker), target, stars, star_mask, gal_mask)

    # Coherent negative dark crater vs equal-magnitude positive halo ring in annulus around star
    pred_crater = (target - 0.02).detach().clone().requires_grad_(True)
    pred_halo = (target + 0.02).detach().clone().requires_grad_(True)

    loss_crater, logs_crater = loss_fn(_pack(pred_crater), target, stars, star_mask, gal_mask)
    loss_halo, logs_halo = loss_fn(_pack(pred_halo), target, stars, star_mask, gal_mask)

    assert logs_chk["loss_local_bg"] < 0.15 * logs_halo["loss_local_bg"]
    # Negative crater is weighted 2.0x vs 1.0x for positive halo
    ratio = logs_crater["loss_local_bg"] / max(logs_halo["loss_local_bg"], 1e-12)
    assert ratio == pytest.approx(2.0, rel=1e-3)

    loss_crater.backward()
    assert pred_crater.grad is not None and torch.isfinite(pred_crater.grad).all()
    assert float(pred_crater.grad.abs().sum()) > 0.0


def test_linked_rgb_normalization_runtime_and_cli(tmp_path: Path, capsys):
    rng = np.random.default_rng(2026)
    h, w = 64, 64
    # Three channels with deliberately different sky backgrounds and dynamic ranges
    ch0 = rng.normal(100.0, 2.0, (h, w)).astype(np.float32)
    ch1 = rng.normal(500.0, 5.0, (h, w)).astype(np.float32)
    ch2 = rng.normal(1000.0, 12.0, (h, w)).astype(np.float32)
    # Inject a calibrated RGB star with exact R:G:B flux ratio 1:2:4
    ch0[32, 32] += 100.0
    ch1[32, 32] += 200.0
    ch2[32, 32] += 400.0
    rgb = np.stack([ch0, ch1, ch2], axis=0)

    norm_ind, p_ind = normalize_linear_astro(rgb, linked_scale=False)
    norm_lnk, p_lnk = normalize_linear_astro(rgb, linked_scale=True)
    # Linked mode uses one common scale across all channels equal to max(independent scales)
    assert p_lnk.scale[0] == p_lnk.scale[1] == p_lnk.scale[2]
    assert p_lnk.scale[0] == pytest.approx(float(np.max(p_ind.scale)), rel=1e-6)
    # Per-channel sky pedestal is still subtracted so the star peak ratio above pedestal stays 1:2:4
    peaks_lnk = norm_lnk[:, 32, 32] - p_lnk.target_pedestal
    assert (peaks_lnk[1] / peaks_lnk[0]) == pytest.approx(2.0, rel=0.15)
    assert (peaks_lnk[2] / peaks_lnk[0]) == pytest.approx(4.0, rel=0.15)
    # Exact round-trip denormalization
    restored = denormalize_linear_astro(norm_lnk, p_lnk)
    np.testing.assert_allclose(restored, rgb, rtol=1e-5, atol=1e-3)

    # Verify runtime + FITS provenance + CLI --rgb-mode linked
    den_ckpt = tmp_path / "den.pt"
    sep_ckpt = tmp_path / "sep.pt"
    dec_ckpt = tmp_path / "dec.pt"
    den_cfg = AstroDenoiseConfig.from_preset("tiny")
    sep_cfg = AstroStarSepConfig.from_preset("tiny")
    dec_cfg = AstroDeconvConfig.from_preset("tiny")
    torch.save({"config": den_cfg.__dict__, "model_state_dict": AstroDenoiseNAFNet(den_cfg).eval().state_dict()}, den_ckpt)
    torch.save({"config": sep_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_cfg).eval().state_dict()}, sep_ckpt)
    torch.save({"config": dec_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_cfg).eval().state_dict()}, dec_ckpt)

    pipe = AstroPipeline(denoise_model=den_ckpt, starsep_model=sep_ckpt, deconv_model=dec_ckpt, backend="pytorch")
    sep_out = pipe.starsep(rgb, tile_size=64, overlap=8, rgb_mode="linked")
    np.testing.assert_array_equal(sep_out["starless"] + sep_out["stars"], rgb)
    assert "rgb_linked_scale" in pipe.get_runner("starsep").last_guardrails

    with pytest.raises(ValueError, match="rgb_mode"):
        pipe.denoise(rgb, rgb_mode="invalid")

    inp_fits = tmp_path / "rgb_in.fits"
    out_fits = tmp_path / "rgb_den.fits"
    write_fits(inp_fits, rgb)
    rc = cli.main([
        "denoise", str(inp_fits), "-o", str(out_fits),
        "--model", str(den_ckpt), "--backend", "pytorch",
        "--tile-size", "64", "--overlap", "8", "--rgb-mode", "linked",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rgb_mode"] == "linked"
    assert "rgb_linked_scale" in payload["guardrails"]

    saved = read_fits(out_fits)
    hist = " ".join(saved.header["HISTORY"])
    assert "rgb_mode=linked" in hist
    assert "rgb_linked_scale" in hist
