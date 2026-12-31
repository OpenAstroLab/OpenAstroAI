"""Task-specific StarSep (Phase 2) and Deconv (Phase 3) online batch builders."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import torch

from obscu._common import to_backend

from openastroai.optics import apply_bright_star_halos, apply_long_diffraction_spikes

from .scene_ops import (
    apply_rgb_channel_chromatic_aberration,
    compute_corner_psf_moments,
    expand_channels_to_torch,
    inject_curved_vane_and_rasa_params,
    sample_rgb_channel_regime,
    to_torch,
)

if TYPE_CHECKING:
    from .generator import OnlineAstroPairGenerator


def _sample_milky_way_floor(
    v11_rng: np.random.Generator,
    v11_hard_np: np.ndarray,
    batch_size: int,
    image_size: int,
    xp: Any,
    dt: Any,
) -> Any:
    mw_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.65)
    if not np.any(mw_sel):
        return dt(0.0)
    yy_c, xx_c = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    ny = (yy_c / max(float(image_size - 1), 1.0)) * 2.0 - 1.0
    nx = (xx_c / max(float(image_size - 1), 1.0)) * 2.0 - 1.0
    mw_cloud_np = np.zeros((batch_size, image_size, image_size), dtype=np.float32)
    for idx_b in range(batch_size):
        if not mw_sel[idx_b]:
            continue
        cy0 = float(v11_rng.uniform(-0.45, 0.45))
        cx0 = float(v11_rng.uniform(-0.45, 0.45))
        sy0 = float(v11_rng.uniform(0.45, 0.95))
        sx0 = float(v11_rng.uniform(0.45, 0.95))
        amp_c = float(v11_rng.uniform(0.08, 0.36))
        cloud = np.exp(-0.5 * (((ny - cy0) / sy0) ** 2 + ((nx - cx0) / sx0) ** 2))
        grad_c = float(v11_rng.uniform(-0.04, 0.04)) * nx + float(v11_rng.uniform(-0.04, 0.04)) * ny
        mw_cloud_np[idx_b] = np.clip(amp_c * (0.35 + 0.65 * cloud) + grad_c, 0.06, 0.36)
    return to_backend(mw_cloud_np, xp, dtype=dt)


def _apply_starsep_mono_v11_v22_augments(
    gen: OnlineAstroPairGenerator,
    stars_clean: Any,
    batch_size: int,
    n_stars: int,
    p_np: dict[str, np.ndarray],
    p_xp: dict[str, Any],
    v11_rng: np.random.Generator,
    v11_hard_np: np.ndarray,
    v22_augment: bool,
) -> tuple[Any, Any, np.ndarray, Any, np.ndarray]:
    xp, dt, cfg = gen.xp, gen.dt, gen.config
    stars_clean = stars_clean.copy()
    area_scale = (cfg.image_size * cfg.image_size) / (256.0 * 256.0)
    n_dense = max(n_stars, int(round(float(v11_rng.integers(200, 451)) * area_scale)))
    dense_stars, _, _ = gen._render_stars_layer(batch_size, n_dense, canvas_cache={}, raw_base=0.55, soft_knee=30.0)
    bright_stars, _, _ = gen._render_stars_layer(batch_size, 3, canvas_cache={}, raw_base=3.0, soft_knee=18.0)
    hard_mask_xp = to_backend(v11_hard_np.astype(np.float32)[:, None, None], xp, dtype=dt)
    dense_sel_np = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.60)
    dense_mask_xp = to_backend(dense_sel_np.astype(np.float32)[:, None, None], xp, dtype=dt)
    stars_clean = xp.where(dense_mask_xp > dt(0.5), dense_stars, stars_clean) + bright_stars * hard_mask_xp

    halo_str_xp = to_backend(v11_rng.uniform(0.03, 0.16, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    halo_rad_xp = to_backend(v11_rng.uniform(7.0, 20.0, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    ecc_shift = (
        (float(v11_rng.uniform(-4.5, 4.5)), float(v11_rng.uniform(-4.5, 4.5)))
        if float(v11_rng.uniform(0.0, 1.0)) < 0.50
        else (0.0, 0.0)
    )
    sec_ring_str = float(v11_rng.uniform(0.10, 0.40)) if float(v11_rng.uniform(0.0, 1.0)) < 0.45 else 0.0
    stars_with_halos = apply_bright_star_halos(
        stars_clean,
        halo_str_xp,
        halo_rad_xp,
        flux_threshold=1.2,
        eccentric_shift_yx=ecc_shift,
        secondary_ring_strength=sec_ring_str,
        xp=xp,
        dtype=cfg.dtype,
    )
    halo_sel_np = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.30)
    halo_mask_xp = to_backend(halo_sel_np.astype(np.float32)[:, None, None], xp, dtype=dt)
    stars_clean = xp.where(halo_mask_xp > dt(0.5), stars_with_halos, stars_clean)

    v22_mono_art_delta = None
    v22_mono_art_sel = np.zeros((batch_size,), dtype=bool)
    if v22_augment:
        v22_rng = np.random.default_rng(gen._param_seed_counter + 22401)
        gen._param_seed_counter += 1
        glob_sel = v22_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25
        if np.any(glob_sel):
            n_glob = max(n_stars, int(round(float(v22_rng.integers(300, 520)) * area_scale)))
            glob_stars, _, _ = gen._render_stars_layer(batch_size, n_glob, canvas_cache={}, raw_base=0.50, soft_knee=30.0)
            glob_m = to_backend(glob_sel.astype(np.float32)[:, None, None], xp, dtype=dt)
            stars_clean = xp.where(glob_m > dt(0.5), glob_stars, stars_clean)

        art_sel = v22_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.45
        v22_mono_art_sel = art_sel
        if np.any(art_sel):
            super_bright, _, _ = gen._render_stars_layer(
                batch_size, int(v22_rng.integers(1, 4)), canvas_cache={}, raw_base=6.0, soft_knee=36.0
            )
            art_m = to_backend(art_sel.astype(np.float32)[:, None, None], xp, dtype=dt)
            stars_before_art = stars_clean + super_bright * art_m
            r_wide = to_backend(v22_rng.uniform(14.0, 68.0, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
            s_wide = to_backend((art_sel * v22_rng.uniform(0.03, 0.14, size=(batch_size,))).astype(np.float32), xp, dtype=dt)
            ecc_v22 = (float(v22_rng.uniform(-6.0, 6.0)), float(v22_rng.uniform(-6.0, 6.0)))
            stars_art = apply_bright_star_halos(
                stars_before_art,
                s_wide,
                r_wide,
                flux_threshold=2.0,
                eccentric_shift_yx=ecc_v22,
                secondary_ring_strength=float(v22_rng.uniform(0.25, 0.60)),
                surface_brightness_mode=True,
                xp=xp,
                dtype=cfg.dtype,
            )
            spike_sel = art_sel & (v22_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.85)
            if np.any(spike_sel):
                sp_len = to_backend(v22_rng.uniform(42.0, 115.0, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
                sp_str = to_backend((spike_sel * v22_rng.uniform(0.10, 0.42, size=(batch_size,))).astype(np.float32), xp, dtype=dt)
                sp_ang = to_backend(v22_rng.uniform(0.0, math.pi, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
                stars_art = apply_long_diffraction_spikes(
                    stars_art,
                    sp_str,
                    sp_len,
                    angle_rad=sp_ang,
                    n_vanes=(6 if float(v22_rng.uniform(0.0, 1.0)) < 0.25 else 4),
                    flux_threshold=2.0,
                    surface_brightness_mode=True,
                    xp=xp,
                    dtype=cfg.dtype,
                )
            v22_mono_art_delta = xp.maximum(stars_art - stars_before_art, dt(0.0))
            stars_clean = xp.where(art_m > dt(0.5), stars_art, stars_clean)

    inject_curved_vane_and_rasa_params(
        p_np, p_xp, v11_rng, batch_size, xp, dt,
        gate_mask=v11_hard_np, rasa_prob=0.15, rasa_cable_hi=0.10, set_rasa_obstruction=True,
    )

    low_c_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25)
    contrast_np = np.where(low_c_sel, v11_rng.uniform(0.45, 0.90, size=(batch_size,)), 1.0).astype(np.float32)[:, None, None]
    contrast_xp = to_backend(contrast_np, xp, dtype=dt)
    stars_clean = stars_clean * contrast_xp
    is_elevated_ped_np = (v11_rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < 0.15) | low_c_sel[:, None, None]
    return stars_clean, contrast_xp, is_elevated_ped_np, v22_mono_art_delta, v22_mono_art_sel


def _build_starsep_rgb_batch(
    gen: OnlineAstroPairGenerator,
    batch_size: int,
    n_stars: int,
    gal_clean: Any,
    gal_coords: np.ndarray,
    bg_struct: Any,
    bg_struct_rgb: Any | None,
    transmission: Any,
    mw_floor_xp: Any,
    corner_psfs: Any,
    p_xp: dict[str, Any],
    p_np: dict[str, np.ndarray],
    v11_rng: np.random.Generator | None,
    v11_hard_np: np.ndarray | None,
    v11_augment: bool,
    v22_augment: bool,
) -> dict[str, Any]:
    xp, dt, cfg = gen.xp, gen.dt, gen.config
    stars_rgb, star_coords, star_fluxes = gen._render_rgb_stars_layer(batch_size, n_stars, raw_base=0.45, soft_knee=28.0)
    if v11_rng is not None and v11_hard_np is not None:
        area_scale = (cfg.image_size * cfg.image_size) / (256.0 * 256.0)
        n_dense = max(n_stars, int(round(float(v11_rng.integers(180, 400)) * area_scale)))
        dense_rgb, _, _ = gen._render_rgb_stars_layer(batch_size, n_dense, raw_base=0.55, soft_knee=30.0)
        bright_rgb, _, _ = gen._render_rgb_stars_layer(batch_size, 3, raw_base=3.0, soft_knee=18.0)
        hard_m4 = to_backend(v11_hard_np.astype(np.float32)[:, None, None, None], xp, dtype=dt)
        dense_sel = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.55)
        dense_m4 = to_backend(dense_sel.astype(np.float32)[:, None, None, None], xp, dtype=dt)
        stars_rgb = xp.where(dense_m4 > dt(0.5), dense_rgb, stars_rgb) + bright_rgb * hard_m4

    tint_rng = np.random.default_rng(gen._param_seed_counter + 13101)
    if v11_augment:
        faint_sel = tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.40
        if np.any(faint_sel):
            faint_s4 = np.where(faint_sel, tint_rng.uniform(0.15, 0.55, size=(batch_size,)), 1.0).astype(np.float32)[:, None, None, None]
            stars_rgb = stars_rgb * to_backend(faint_s4, xp, dtype=dt)

    neb_tint = to_backend(
        tint_rng.uniform(0.82, 1.18, size=(batch_size, 3, 1, 1)).astype(np.float32)
        if bg_struct_rgb is not None
        else tint_rng.uniform(0.50, 1.50, size=(batch_size, 3, 1, 1)).astype(np.float32),
        xp,
        dtype=dt,
    )
    gal_tint = to_backend(tint_rng.uniform(0.65, 1.35, size=(batch_size, 3, 1, 1)).astype(np.float32), xp, dtype=dt)
    ped_rgb, ch_gain = sample_rgb_channel_regime(tint_rng, batch_size, xp, dt, ped_indep_range=(0.02, 0.11))
    adc_on = (tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.50).astype(np.float32)
    adc_dy = to_backend(adc_on * tint_rng.uniform(-0.25, 0.25, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    adc_dx = to_backend(adc_on * tint_rng.uniform(-0.25, 0.25, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    defocus_on = bool(v11_augment and tint_rng.uniform(0.0, 1.0) < 0.35)
    defocus_r = to_backend(tint_rng.uniform(0.0, 0.08, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    defocus_b = to_backend(tint_rng.uniform(0.0, 0.10, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    halo_rgb_on = bool(v11_augment and tint_rng.uniform(0.0, 1.0) < 0.25)

    v22_art_cfg: dict[str, Any] | None = None
    v22_rgb_art_sel: np.ndarray | None = None
    if v22_augment:
        v22_rgb_rng = np.random.default_rng(gen._param_seed_counter + 22501)
        gen._param_seed_counter += 1
        v22_rgb_art_sel = v22_rgb_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.45
        if np.any(v22_rgb_art_sel):
            super_rgb, _, _ = gen._render_rgb_stars_layer(
                batch_size, int(v22_rgb_rng.integers(1, 4)), raw_base=6.0, soft_knee=36.0
            )
            stars_rgb = stars_rgb + super_rgb * to_backend(v22_rgb_art_sel.astype(np.float32)[:, None, None, None], xp, dtype=dt)
            sp_sel_rgb = v22_rgb_art_sel & (v22_rgb_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.85)
            v22_art_cfg = {
                "r_wide": v22_rgb_rng.uniform(14.0, 68.0, size=(batch_size,)).astype(np.float32),
                "s_wide": (v22_rgb_art_sel * v22_rgb_rng.uniform(0.03, 0.14, size=(batch_size,))).astype(np.float32),
                "ecc": (float(v22_rgb_rng.uniform(-6.0, 6.0)), float(v22_rgb_rng.uniform(-6.0, 6.0))),
                "sec_ring": float(v22_rgb_rng.uniform(0.25, 0.60)),
                "sp_len": v22_rgb_rng.uniform(42.0, 115.0, size=(batch_size,)).astype(np.float32),
                "sp_str": (sp_sel_rgb * v22_rgb_rng.uniform(0.10, 0.42, size=(batch_size,))).astype(np.float32),
                "sp_ang": v22_rgb_rng.uniform(0.0, math.pi, size=(batch_size,)).astype(np.float32),
                "sp_vanes": 6 if float(v22_rgb_rng.uniform(0.0, 1.0)) < 0.25 else 4,
            }

    stars_ch, gal_ch, sl_ch, noisy_ch, art_ch = [], [], [], [], []
    for ch in range(3):
        g_c = ch_gain[:, ch]
        st_pre = stars_rgb[:, ch] * g_c * transmission
        st_pre_base = st_pre
        if v22_art_cfg is not None:
            st_pre = apply_bright_star_halos(
                st_pre,
                to_backend(v22_art_cfg["s_wide"], xp, dtype=dt),
                to_backend(v22_art_cfg["r_wide"] * float(0.95 + 0.05 * ch), xp, dtype=dt),
                flux_threshold=2.0,
                eccentric_shift_yx=v22_art_cfg["ecc"],
                secondary_ring_strength=v22_art_cfg["sec_ring"],
                surface_brightness_mode=True,
                xp=xp,
                dtype=cfg.dtype,
            )
            if float(np.max(v22_art_cfg["sp_str"])) > 0.0:
                st_pre = apply_long_diffraction_spikes(
                    st_pre,
                    to_backend(v22_art_cfg["sp_str"], xp, dtype=dt),
                    to_backend(v22_art_cfg["sp_len"], xp, dtype=dt),
                    angle_rad=to_backend(v22_art_cfg["sp_ang"], xp, dtype=dt),
                    n_vanes=v22_art_cfg["sp_vanes"],
                    flux_threshold=2.0,
                    surface_brightness_mode=True,
                    xp=xp,
                    dtype=cfg.dtype,
                )
        st_c = gen._convolve_spatially_varying(st_pre, corner_psfs)
        if v22_art_cfg is None and halo_rgb_on:
            st_c_base = st_c
            st_c = apply_bright_star_halos(
                st_c,
                halo_strength=float(tint_rng.uniform(0.08, 0.28)),
                halo_radius_px=float(tint_rng.uniform(10.0, 22.0)),
                flux_threshold=1.5,
                xp=xp,
                dtype=cfg.dtype,
            )
            art_ch.append(xp.maximum(st_c - st_c_base, dt(0.0)))
        else:
            art_ch.append(gen._convolve_spatially_varying(xp.maximum(st_pre - st_pre_base, dt(0.0)), corner_psfs))
        st_c = apply_rgb_channel_chromatic_aberration(st_c, ch, adc_dy, adc_dx, defocus_on, defocus_r, defocus_b, xp, dt)
        ga_c = gen._convolve_spatially_varying(gal_clean * gal_tint[:, ch] * g_c * transmission, corner_psfs)
        bg_c = bg_struct_rgb[:, ch] if bg_struct_rgb is not None else bg_struct
        nb_c = gen._convolve_spatially_varying(
            bg_c * neb_tint[:, ch] * g_c * transmission + ped_rgb[:, ch] + mw_floor_xp * neb_tint[:, ch] * g_c,
            corner_psfs,
            pad_mode="edge",
        )
        sl_c = ga_c + nb_c
        tot_c = st_c + sl_c
        sig_c = xp.maximum(xp.std(xp.minimum(tot_c, dt(1.5)), axis=(-2, -1), keepdims=True), dt(1e-5))
        n_c = gen._apply_sensor_noise(tot_c, p_xp, sig_rms_override=(sig_c if v11_augment else None))
        stars_ch.append(st_c)
        gal_ch.append(ga_c)
        sl_ch.append(sl_c)
        noisy_ch.append(n_c)

    target_stars_rgb = xp.stack(stars_ch, axis=1)
    galaxies_conv_rgb = xp.stack(gal_ch, axis=1)
    starless_conv_rgb = xp.stack(sl_ch, axis=1)
    total_noisy_rgb = xp.stack(noisy_ch, axis=1)
    target_starless_rgb = total_noisy_rgb - target_stars_rgb
    if v22_augment:
        sat_rgb = tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.30
        if np.any(sat_rgb):
            clip_rgb = np.where(sat_rgb, tint_rng.uniform(0.90, 1.60, size=(batch_size,)), 1e6).astype(np.float32)[:, None, None, None]
            total_noisy_rgb = xp.minimum(total_noisy_rgb, to_backend(clip_rgb, xp, dtype=dt))
            target_starless_rgb = xp.minimum(target_starless_rgb, total_noisy_rgb)
            target_stars_rgb = total_noisy_rgb - target_starless_rgb

    sig_rgb = xp.maximum(xp.std(xp.minimum(total_noisy_rgb, dt(1.5)), axis=(-2, -1), keepdims=True), dt(1e-5))
    noise_est_rgb = sig_rgb * (dt(10.0) ** (-p_xp["snr_db"][:, None, None, None] / dt(20.0)))
    gt_star_mask_rgb = (xp.max(target_stars_rgb, axis=1, keepdims=True) > xp.maximum(dt(0.002), xp.mean(noise_est_rgb, axis=1, keepdims=True))).astype(dt)
    gt_gal_mask_rgb = (xp.max(galaxies_conv_rgb, axis=1, keepdims=True) > dt(0.004)).astype(dt)
    gt_art_mask_rgb = (xp.max(xp.stack(art_ch, axis=1), axis=1, keepdims=True) > dt(0.0015)).astype(dt)

    return {
        "input": to_torch(total_noisy_rgb, xp),
        "target_starless": to_torch(target_starless_rgb, xp),
        "target_stars": to_torch(target_stars_rgb, xp),
        "starless_noiseless": to_torch(starless_conv_rgb, xp),
        "galaxies_noiseless": to_torch(galaxies_conv_rgb, xp),
        "gt_star_mask": to_torch(gt_star_mask_rgb, xp),
        "gt_galaxy_core_mask": to_torch(gt_gal_mask_rgb, xp),
        "gt_artifact_mask": to_torch(gt_art_mask_rgb, xp),
        "has_v22_art": torch.from_numpy(
            (v22_rgb_art_sel.astype(bool)) if v22_rgb_art_sel is not None else np.zeros((batch_size,), dtype=bool)
        ),
        "star_coords": star_coords,
        "star_fluxes": star_fluxes,
        "galaxy_coords": gal_coords,
        "has_adc": torch.from_numpy((adc_on > 0.5)),
        "params": p_np,
    }


def generate_starsep_batch(
    gen: OnlineAstroPairGenerator,
    batch_size: int,
    *,
    params: Mapping[str, Any] | None = None,
    snr_range: tuple[float, float] = (12.0, 40.0),
    n_stars_override: int | None = None,
    n_galaxies_override: int | None = None,
    v11_augment: bool = False,
    v22_augment: bool = False,
) -> dict[str, Any]:
    """Generate reversible ``(input, starless, stars)`` pairs with ``ObsCU`` galaxy cores."""
    if v22_augment:
        v11_augment = True
    xp, dt, cfg = gen.xp, gen.dt, gen.config

    p_xp, p_np = gen._sample_params_xp(batch_size, params)
    v11_rng = np.random.default_rng(gen._param_seed_counter + 4101) if v11_augment else None
    v11_hard_np = (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.50) if v11_rng is not None else None
    if params is None:
        snr_lo, snr_hi = float(snr_range[0]), float(snr_range[1])
        u_snr = (p_np["snr_db"] - 3.0) / 37.0
        p_np["snr_db"] = snr_lo + np.clip(u_snr, 0.0, 1.0) * (snr_hi - snr_lo)
        p_xp["snr_db"] = to_backend(p_np["snr_db"], xp, dtype=dt)
        if "seeing_fwhm_px" in p_np:
            seeing_base = np.clip(1.2 + (p_np["seeing_fwhm_px"] - 1.2) * ((3.0 - 1.2) / 5.0), 1.2, 3.0)
            p_np["seeing_fwhm_px"] = (
                np.where(v11_hard_np, v11_rng.uniform(0.85, 4.5, size=(batch_size,)), seeing_base)  # type: ignore[union-attr]
                if v11_hard_np is not None
                else seeing_base
            )
            p_xp["seeing_fwhm_px"] = to_backend(p_np["seeing_fwhm_px"], xp, dtype=dt)
        for key in (
            "defocus_waves", "field_curvature_waves", "tilt_x_waves", "tilt_y_waves",
            "astig_field_waves", "coma_field_waves", "trefoil_waves", "spherical_waves", "chrom_defocus_waves",
        ):
            if key in p_np:
                p_np[key] = p_np[key] * 0.40
                p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
        for key in ("guide_drift_px", "guide_pe_amp_px", "guide_jitter_px", "adc_shift_px"):
            if key in p_np:
                p_np[key] = p_np[key] * 0.30
                p_xp[key] = to_backend(p_np[key], xp, dtype=dt)

    n_stars = int(cfg.n_stars_per_image if n_stars_override is None else n_stars_override)
    n_gal = int(cfg.n_galaxies_per_image if n_galaxies_override is None else n_galaxies_override)

    stars_clean, star_coords, star_fluxes = gen._render_stars_layer(batch_size, n_stars, raw_base=0.45, soft_knee=28.0)
    is_elevated_ped_np = None
    contrast_xp = None
    v22_mono_art_delta = None
    v22_mono_art_sel = np.zeros((batch_size,), dtype=bool)
    if v11_rng is not None and v11_hard_np is not None:
        stars_clean, contrast_xp, is_elevated_ped_np, v22_mono_art_delta, v22_mono_art_sel = (
            _apply_starsep_mono_v11_v22_augments(
                gen, stars_clean, batch_size, n_stars, p_np, p_xp, v11_rng, v11_hard_np, v22_augment
            )
        )
    elif cfg.enable_halos and "halo_strength" in p_xp:
        stars_clean = apply_bright_star_halos(
            stars_clean, p_xp["halo_strength"], p_xp.get("halo_radius_px", dt(16.0)), xp=xp, dtype=cfg.dtype
        )

    gal_clean, gal_coords = gen._render_galaxies_layer(
        batch_size, n_gal, bank=gen.starsep_galaxy_bank, gal_dy=gen._sep_gal_dy, gal_dx=gen._sep_gal_dx
    )
    nebula, transmission = gen._render_nebula_and_dust(batch_size)
    bg_struct, bg_struct_rgb = gen._sample_bg_struct(nebula, batch_size)
    if contrast_xp is not None:
        bg_struct = bg_struct * contrast_xp
        if bg_struct_rgb is not None:
            bg_struct_rgb = bg_struct_rgb * contrast_xp[:, None, :, :]
    mw_floor_xp = (
        _sample_milky_way_floor(v11_rng, v11_hard_np, batch_size, int(cfg.image_size), xp, dt)
        if (v11_rng is not None and v11_hard_np is not None)
        else dt(0.0)
    )
    corner_psfs = (
        gen.wave_optics.generate_corner_psfs(batch_size, p_xp, gen.rng)
        if gen.wave_optics is not None
        else gen._build_corner_psfs(batch_size, p_xp)
    )

    if cfg.channels == 3:
        return _build_starsep_rgb_batch(
            gen, batch_size, n_stars, gal_clean, gal_coords, bg_struct, bg_struct_rgb,
            transmission, mw_floor_xp, corner_psfs, p_xp, p_np, v11_rng, v11_hard_np,
            v11_augment, v22_augment,
        )

    ped_xp = (
        to_backend(
            np.where(is_elevated_ped_np, v11_rng.uniform(0.08, 0.22, size=(batch_size, 1, 1)), cfg.sky_pedestal).astype(np.float32),  # type: ignore[union-attr]
            xp,
            dtype=dt,
        )
        if is_elevated_ped_np is not None
        else dt(cfg.sky_pedestal)
    )
    stars_conv = gen._convolve_spatially_varying(stars_clean * transmission, corner_psfs)
    galaxies_conv = gen._convolve_spatially_varying(gal_clean * transmission, corner_psfs)
    neb_conv = gen._convolve_spatially_varying(bg_struct * transmission + ped_xp + mw_floor_xp, corner_psfs, pad_mode="edge")

    starless_conv = galaxies_conv + neb_conv
    total_conv = stars_conv + starless_conv
    sig_rms_ref = (
        xp.maximum(xp.std(xp.minimum(total_conv, dt(1.5)), axis=(-2, -1), keepdims=True), dt(1e-5))
        if v11_augment
        else xp.maximum(xp.std(total_conv, axis=(-2, -1), keepdims=True), dt(1e-5))
    )
    total_noisy = gen._apply_sensor_noise(total_conv, p_xp, sig_rms_override=(sig_rms_ref if v11_augment else None))
    target_stars = stars_conv
    target_starless = total_noisy - target_stars
    if v11_rng is not None and v11_hard_np is not None:
        sat_sel_np = v11_hard_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25)
        if np.any(sat_sel_np):
            clip_lvls = np.where(sat_sel_np, v11_rng.uniform(0.85, 1.35, size=(batch_size,)), 1e6).astype(np.float32)[:, None, None]
            total_noisy = xp.minimum(total_noisy, to_backend(clip_lvls, xp, dtype=dt))
            target_starless = xp.minimum(target_starless, total_noisy)
            target_stars = total_noisy - target_starless

    noise_est = sig_rms_ref * (dt(10.0) ** (-p_xp["snr_db"][:, None, None] / dt(20.0)))
    gt_star_mask = (target_stars > xp.maximum(dt(0.002), dt(1.0) * noise_est)).astype(dt)
    gt_galaxy_core_mask = (galaxies_conv > dt(0.004)).astype(dt)
    if v22_augment and v22_mono_art_delta is not None:
        art_conv = gen._convolve_spatially_varying(v22_mono_art_delta * transmission, corner_psfs)
        gt_artifact_mask = (art_conv > dt(0.0015)).astype(dt)
    else:
        gt_artifact_mask = xp.zeros_like(gt_star_mask)

    return {
        "input": expand_channels_to_torch(total_noisy, cfg.channels, xp),
        "target_starless": expand_channels_to_torch(target_starless, cfg.channels, xp),
        "target_stars": expand_channels_to_torch(target_stars, cfg.channels, xp),
        "starless_noiseless": expand_channels_to_torch(starless_conv, cfg.channels, xp),
        "galaxies_noiseless": expand_channels_to_torch(galaxies_conv, cfg.channels, xp),
        "gt_star_mask": to_torch(gt_star_mask[:, None, :, :], xp),
        "gt_galaxy_core_mask": to_torch(gt_galaxy_core_mask[:, None, :, :], xp),
        "gt_artifact_mask": to_torch(gt_artifact_mask[:, None, :, :], xp),
        "has_v22_art": torch.from_numpy(v22_mono_art_sel.astype(bool)),
        "star_coords": star_coords,
        "star_fluxes": star_fluxes,
        "galaxy_coords": gal_coords,
        "params": p_np,
    }


def _sample_deconv_corner_psfs(
    gen: OnlineAstroPairGenerator,
    batch_size: int,
    p_xp: dict[str, Any],
    *,
    force_extreme_corners: bool,
    analytic_mix_prob: float,
    v11_augment: bool,
    v22_augment: bool,
) -> Any:
    xp, dt = gen.xp, gen.dt
    if force_extreme_corners:
        rng_ext = np.random.default_rng(gen._param_seed_counter + 5000)
        return gen._build_radial_coma_corner_psfs(
            batch_size,
            rng_ext.uniform(3.6, 5.2, size=batch_size),
            rng_ext.uniform(0.68, 0.78, size=batch_size),
            rng_ext.uniform(0.55, 0.90, size=batch_size),
            coherent_tilt=True,
        )
    if gen.wave_optics is not None:
        psfs_wave = gen.wave_optics.generate_corner_psfs(batch_size, p_xp, gen.rng)
        if analytic_mix_prob <= 0.0:
            return psfs_wave
        gen._param_seed_counter += 1
        rng_mix = np.random.default_rng(gen._param_seed_counter + 7000)
        fwhm_mix = rng_mix.uniform(3.2, 5.8, size=batch_size)
        ell_hi = 0.82 if v22_augment else (0.80 if v11_augment else 0.78)
        ell_mix = rng_mix.uniform(0.35 if v22_augment else 0.30, ell_hi, size=batch_size)
        coma_mix = rng_mix.uniform(
            0.25 if v22_augment else 0.20,
            1.20 if v22_augment else (1.15 if v11_augment else 0.95),
            size=batch_size,
        )
        psfs_radial = gen._build_radial_coma_corner_psfs(batch_size, fwhm_mix, ell_mix, coma_mix, coherent_tilt=False)
        psfs_tilt = gen._build_radial_coma_corner_psfs(
            batch_size, fwhm_mix, np.clip(ell_mix + 0.08, 0.40 if v22_augment else 0.35, ell_hi), coma_mix, coherent_tilt=True
        )
        u_mix = to_backend(rng_mix.uniform(0.0, 1.0, size=(batch_size, 1, 1, 1)), xp, dtype=dt)
        half_ana = dt(0.4 * analytic_mix_prob if v22_augment else 0.5 * analytic_mix_prob)
        return xp.where(u_mix < half_ana, psfs_radial, xp.where(u_mix < dt(analytic_mix_prob), psfs_tilt, psfs_wave))

    gen._param_seed_counter += 1
    rng_a = np.random.default_rng(gen._param_seed_counter + 7500)
    return gen._build_radial_coma_corner_psfs(
        batch_size,
        rng_a.uniform(3.2, 5.8, size=batch_size),
        rng_a.uniform(0.25, 0.78, size=batch_size),
        rng_a.uniform(0.20, 0.95, size=batch_size),
        coherent_tilt=False,
    )


def _sample_deconv_cond(
    batch_size: int,
    cond_override: tuple[float, float, float] | np.ndarray | torch.Tensor | None,
    seed: int,
    v22_augment: bool,
) -> np.ndarray:
    if cond_override is not None:
        cond_np = (
            cond_override.detach().cpu().numpy().astype(np.float32)
            if isinstance(cond_override, torch.Tensor)
            else np.asarray(cond_override, dtype=np.float32)
        )
        return np.broadcast_to(cond_np[None, :], (batch_size, 3)).copy() if cond_np.ndim == 1 else cond_np

    cond_rng = np.random.default_rng(seed)
    cond_np = np.empty((batch_size, 3), dtype=np.float32)
    p_co = 0.35 if v22_augment else 0.10
    p_star_only = 0.48 if v22_augment else 0.25
    p_non_only = 0.58 if v22_augment else 0.40
    p_full = 0.85 if v22_augment else 0.75
    for idx_b in range(batch_size):
        u_mode = float(cond_rng.uniform(0.0, 1.0))
        if u_mode < p_co:
            cond_np[idx_b] = (1.0, 0.0, 0.0)
        elif u_mode < p_star_only:
            cond_np[idx_b] = (1.0, float(cond_rng.uniform(0.4, 1.0)), 0.0)
        elif u_mode < p_non_only:
            cond_np[idx_b] = (1.0, 0.0, float(cond_rng.uniform(0.4, 1.0)))
        elif u_mode < p_full:
            cond_np[idx_b] = (1.0, float(cond_rng.uniform(0.6, 1.0)), float(cond_rng.uniform(0.6, 1.0)))
        else:
            cond_np[idx_b] = tuple(float(cond_rng.uniform(0.0, 1.0)) for _ in range(3))
    return cond_np


def _build_deconv_rgb_batch(
    gen: OnlineAstroPairGenerator,
    batch_size: int,
    n_stars: int,
    gal_clean: Any,
    gal_coords: np.ndarray,
    bg_struct: Any,
    bg_struct_rgb: Any | None,
    transmission_eff: Any,
    corner_psfs: Any,
    psf_map: Any,
    cond_np: np.ndarray,
    c_xp: Any,
    s_star_xp: Any,
    s_non_xp: Any,
    fwhm_iso: Any,
    fwhm_sharp_star: Any,
    p_xp: dict[str, Any],
    p_np: dict[str, np.ndarray],
    v11_rng: np.random.Generator | None,
    v11_augment: bool,
    force_extreme_corners: bool,
) -> dict[str, Any]:
    xp, dt = gen.xp, gen.dt
    stars_rgb, star_coords, star_fluxes = gen._render_rgb_stars_layer(batch_size, n_stars, raw_base=0.45, soft_knee=28.0)
    if v11_rng is not None and not force_extreme_corners:
        hdr_sel = v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.35
        if np.any(hdr_sel):
            hdr_s4 = np.where(hdr_sel, v11_rng.uniform(0.08, 0.35, size=(batch_size,)), 1.0).astype(np.float32)[:, None, None, None]
            stars_rgb = stars_rgb * to_backend(hdr_s4, xp, dtype=dt)

    tint_rng = np.random.default_rng(gen._param_seed_counter + 15101)
    neb_tint = to_backend(
        tint_rng.uniform(0.85, 1.15, size=(batch_size, 3, 1, 1)).astype(np.float32)
        if bg_struct_rgb is not None
        else tint_rng.uniform(0.55, 1.45, size=(batch_size, 3, 1, 1)).astype(np.float32),
        xp,
        dtype=dt,
    )
    gal_tint = to_backend(tint_rng.uniform(0.70, 1.30, size=(batch_size, 3, 1, 1)).astype(np.float32), xp, dtype=dt)
    ped_rgb, ch_gain = sample_rgb_channel_regime(tint_rng, batch_size, xp, dt, ped_indep_range=(0.015, 0.11))
    adc_on = (tint_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.50).astype(np.float32)
    adc_dy = to_backend(adc_on * tint_rng.uniform(-0.35, 0.35, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    adc_dx = to_backend(adc_on * tint_rng.uniform(-0.35, 0.35, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    defocus_on = bool(v11_augment and tint_rng.uniform(0.0, 1.0) < 0.40)
    defocus_r = to_backend(tint_rng.uniform(0.0, 0.08, size=(batch_size,)).astype(np.float32), xp, dtype=dt)
    defocus_b = to_backend(tint_rng.uniform(0.0, 0.10, size=(batch_size,)).astype(np.float32), xp, dtype=dt)

    fwhm_star = (dt(1.0) - s_star_xp) * fwhm_iso + s_star_xp * fwhm_sharp_star
    iso_star_psf = gen._build_isotropic_gaussian_psfs(fwhm_star)
    iso_non_psf = gen._build_isotropic_gaussian_psfs(fwhm_iso)
    s_non_3d = s_non_xp[:, None, None]
    c_3d = c_xp[:, None, None]

    in_ch, tgt_ch, nl_ch, st_tgt_ch, gal_ch, neb_ch = [], [], [], [], [], []
    for ch in range(3):
        g_c = ch_gain[:, ch]
        st_c = stars_rgb[:, ch] * g_c * transmission_eff
        ga_c = gal_clean * gal_tint[:, ch] * g_c * transmission_eff
        bg_c = bg_struct_rgb[:, ch] if bg_struct_rgb is not None else bg_struct
        nb_c = bg_c * neb_tint[:, ch] * g_c * transmission_eff + ped_rgb[:, ch]
        non_c = ga_c + nb_c
        deg_nl = gen._convolve_spatially_varying(st_c + non_c, corner_psfs, pad_mode="edge")
        deg_nl = apply_rgb_channel_chromatic_aberration(deg_nl, ch, adc_dy, adc_dx, defocus_on, defocus_r, defocus_b, xp, dt)
        deg_noisy = gen._apply_sensor_noise(deg_nl, p_xp)

        st_tgt = gen._convolve_isotropic(st_c, iso_star_psf)
        non_iso = gen._convolve_isotropic(non_c, iso_non_psf, pad_mode="edge")
        non_tgt = (dt(1.0) - s_non_3d) * non_iso + s_non_3d * non_c
        tgt_c = (dt(1.0) - c_3d) * deg_nl + c_3d * (st_tgt + non_tgt)

        in_ch.append(deg_noisy)
        tgt_ch.append(tgt_c)
        nl_ch.append(deg_nl)
        st_tgt_ch.append(st_tgt)
        gal_ch.append(ga_c)
        neb_ch.append(nb_c)

    st_tgt_rgb = xp.stack(st_tgt_ch, axis=1)
    gal_rgb = xp.stack(gal_ch, axis=1)
    star_thresh = dt(0.0025) if v11_augment else dt(0.008)
    star_mask_rgb = (xp.max(st_tgt_rgb, axis=1, keepdims=True) > star_thresh).astype(dt)
    gal_mask_rgb = (xp.max(gal_rgb, axis=1, keepdims=True) > dt(0.004)).astype(dt)

    return {
        "input": to_torch(xp.stack(in_ch, axis=1), xp),
        "target": to_torch(xp.stack(tgt_ch, axis=1), xp),
        "cond_vec": torch.from_numpy(cond_np),
        "psf_map": to_torch(psf_map, xp),
        "degraded_noiseless": to_torch(xp.stack(nl_ch, axis=1), xp),
        "stars_target": to_torch(st_tgt_rgb, xp),
        "galaxies_clean": to_torch(gal_rgb, xp),
        "nebula_clean": to_torch(xp.stack(neb_ch, axis=1), xp),
        "star_mask": to_torch(star_mask_rgb, xp),
        "gal_mask": to_torch(gal_mask_rgb, xp),
        "star_coords": star_coords,
        "star_fluxes": star_fluxes,
        "galaxy_coords": gal_coords,
        "has_adc": torch.from_numpy((adc_on > 0.5)),
        "params": p_np,
    }


def generate_deconv_batch(
    gen: OnlineAstroPairGenerator,
    batch_size: int,
    *,
    params: Mapping[str, Any] | None = None,
    snr_range: tuple[float, float] = (15.0, 40.0),
    n_stars_override: int | None = None,
    n_galaxies_override: int | None = None,
    cond_override: tuple[float, float, float] | np.ndarray | torch.Tensor | None = None,
    analytic_mix_prob: float = 0.5,
    force_extreme_corners: bool = False,
    nebula_scale: float | None = None,
    v11_augment: bool = False,
    v22_augment: bool = False,
) -> dict[str, Any]:
    """Generate spatially varying aberrated ``(input, target, cond_vec)`` Phase 3 deconvolution pairs."""
    if v22_augment:
        v11_augment = True
        analytic_mix_prob = max(float(analytic_mix_prob), 0.65)
    xp, dt, cfg = gen.xp, gen.dt, gen.config

    p_xp, p_np = gen._sample_params_xp(batch_size, params)
    v11_rng = np.random.default_rng(gen._param_seed_counter + 6101) if v11_augment else None
    is_low_snr_neg_np = (
        (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.25)
        if (v11_rng is not None and not force_extreme_corners)
        else None
    )
    if params is None:
        eff_snr_range = (5.0, 40.0) if (v11_augment and snr_range == (15.0, 40.0)) else snr_range
        snr_lo, snr_hi = float(eff_snr_range[0]), float(eff_snr_range[1])
        u_snr = (p_np["snr_db"] - 3.0) / 37.0
        snr_mapped = snr_lo + np.clip(u_snr, 0.0, 1.0) * (snr_hi - snr_lo)
        if is_low_snr_neg_np is not None:
            snr_mapped = np.where(is_low_snr_neg_np, v11_rng.uniform(4.0, 11.0, size=(batch_size,)), snr_mapped)  # type: ignore[union-attr]
            if "corr_noise_strength" in p_np:
                p_np["corr_noise_strength"] = np.where(
                    is_low_snr_neg_np, v11_rng.uniform(0.45, 0.90, size=(batch_size,)), p_np["corr_noise_strength"]  # type: ignore[union-attr]
                )
                p_xp["corr_noise_strength"] = to_backend(p_np["corr_noise_strength"], xp, dtype=dt)
        p_np["snr_db"] = snr_mapped
        p_xp["snr_db"] = to_backend(snr_mapped, xp, dtype=dt)

        if gen.wave_optics is not None and not force_extreme_corners:
            if "seeing_fwhm_px" in p_np:
                p_np["seeing_fwhm_px"] = np.clip(1.0 + (p_np["seeing_fwhm_px"] - 1.2) * (2.0 / 5.0), 1.0, 3.0)
                p_xp["seeing_fwhm_px"] = to_backend(p_np["seeing_fwhm_px"], xp, dtype=dt)
            for key in ("defocus_waves", "field_curvature_waves"):
                if key in p_np:
                    p_np[key] = p_np[key] * 0.60
                    p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
            for key in ("astig_field_waves", "coma_field_waves"):
                if key in p_np:
                    p_np[key] = np.clip(p_np[key] * 1.4, 0.10, 0.55)
                    p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
            if v11_rng is not None:
                inject_curved_vane_and_rasa_params(
                    p_np, p_xp, v11_rng, batch_size, xp, dt, rasa_prob=0.12, rasa_cable_hi=0.09
                )

    corner_psfs = _sample_deconv_corner_psfs(
        gen, batch_size, p_xp,
        force_extreme_corners=force_extreme_corners,
        analytic_mix_prob=analytic_mix_prob,
        v11_augment=v11_augment,
        v22_augment=v22_augment,
    )
    fwhm_corners, _, _ = compute_corner_psf_moments(corner_psfs, gen._psf_kx, gen._psf_ky, xp, dt)
    fwhm_lo = dt(1.85) if (v11_augment and not force_extreme_corners) else dt(2.8)
    fwhm_iso = xp.clip(xp.mean(fwhm_corners, axis=1), fwhm_lo, dt(5.6))
    fwhm_sharp_star = xp.clip(dt(0.45) * fwhm_iso, dt(1.25 if v11_augment else 1.35), dt(2.05))

    cond_np = _sample_deconv_cond(batch_size, cond_override, gen._param_seed_counter + 9001, v22_augment)
    c_xp = to_backend(cond_np[:, 0], xp, dtype=dt)
    s_star_xp = to_backend(cond_np[:, 1], xp, dtype=dt)
    s_non_xp = to_backend(cond_np[:, 2], xp, dtype=dt)

    n_stars = int(cfg.n_stars_per_image if n_stars_override is None else n_stars_override)
    n_gal = int(cfg.n_galaxies_per_image if n_galaxies_override is None else n_galaxies_override)

    stars_clean, star_coords, star_fluxes = gen._render_stars_layer(batch_size, n_stars, raw_base=0.45, soft_knee=28.0)
    if v11_rng is not None and not force_extreme_corners:
        hdr_sel = v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.35
        if np.any(hdr_sel):
            hdr_scale = np.where(hdr_sel, v11_rng.uniform(0.08, 0.35, size=(batch_size,)), 1.0).astype(np.float32)[:, None, None]
            stars_clean = stars_clean * to_backend(hdr_scale, xp, dtype=dt)
    gal_clean, gal_coords = gen._render_galaxies_layer(
        batch_size, n_gal, bank=gen.starsep_galaxy_bank, gal_dy=gen._sep_gal_dy, gal_dx=gen._sep_gal_dx
    )
    nebula, transmission = gen._render_nebula_and_dust(batch_size)
    bg_struct_rgb: Any | None = None
    if nebula_scale is None:
        neb_rng = np.random.default_rng(gen._param_seed_counter + 11001)
        neb_w_xp = to_backend(
            np.where(neb_rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < 0.35, 0.02, 1.0).astype(np.float32), xp, dtype=dt
        )
        is_wl_mask = neb_w_xp < dt(0.1)
        bg_struct, bg_struct_rgb = gen._sample_bg_struct(nebula, batch_size, gate_mask=(~is_wl_mask))
        bg_struct = bg_struct * neb_w_xp
        if bg_struct_rgb is not None:
            bg_struct_rgb = bg_struct_rgb * neb_w_xp[:, None, :, :]
        transmission_eff = xp.where(is_wl_mask, dt(0.90) + dt(0.10) * transmission, transmission)
    else:
        neb_w = float(nebula_scale)
        is_wl_flag = neb_w < 0.1
        bg_struct, bg_struct_rgb = (nebula, None) if is_wl_flag else gen._sample_bg_struct(nebula, batch_size)
        bg_struct = bg_struct * dt(neb_w)
        if bg_struct_rgb is not None:
            bg_struct_rgb = bg_struct_rgb * dt(neb_w)
        transmission_eff = (dt(0.90) + dt(0.10) * transmission) if is_wl_flag else transmission

    stars_t = stars_clean * transmission_eff
    gal_t = gal_clean * transmission_eff
    ped_deconv_xp = (
        to_backend(v11_rng.uniform(0.015, 0.11, size=(batch_size, 1, 1)).astype(np.float32), xp, dtype=dt)
        if (v11_rng is not None and not force_extreme_corners)
        else dt(cfg.sky_pedestal)
    )
    neb_t = bg_struct * transmission_eff + ped_deconv_xp

    if is_low_snr_neg_np is not None and bool(np.any(is_low_snr_neg_np)):
        faint_stars, _, _ = gen._render_stars_layer(batch_size, 4, raw_base=0.12, soft_knee=3.0)
        neg_mask_xp = to_backend(is_low_snr_neg_np.astype(np.float32)[:, None, None], xp, dtype=dt)
        stars_t = xp.where(neg_mask_xp > dt(0.5), faint_stars * transmission_eff, stars_t)
        gal_t = xp.where(neg_mask_xp > dt(0.5), dt(0.0), gal_t)
        neb_t = xp.where(neg_mask_xp > dt(0.5), nebula * dt(0.04) * transmission_eff + dt(cfg.sky_pedestal), neb_t)

    nonstellar_clean = gal_t + neb_t
    psf_map = gen._build_psf_prior_map(corner_psfs, int(cfg.image_size), int(cfg.image_size), add_noise=bool(v11_augment))

    if cfg.channels == 3:
        return _build_deconv_rgb_batch(
            gen, batch_size, n_stars, gal_clean, gal_coords, bg_struct, bg_struct_rgb,
            transmission_eff, corner_psfs, psf_map, cond_np, c_xp, s_star_xp, s_non_xp,
            fwhm_iso, fwhm_sharp_star, p_xp, p_np, v11_rng, v11_augment, force_extreme_corners,
        )

    degraded_nl = gen._convolve_spatially_varying(stars_t + nonstellar_clean, corner_psfs, pad_mode="edge")
    degraded_noisy = gen._apply_sensor_noise(degraded_nl, p_xp)
    if is_low_snr_neg_np is not None and bool(np.any(is_low_snr_neg_np)):
        q_step = dt(1.0 / 255.0)
        quant_noisy = xp.round(xp.maximum(degraded_noisy, dt(0.0)) / q_step) * q_step
        use_q = is_low_snr_neg_np & (v11_rng.uniform(0.0, 1.0, size=(batch_size,)) < 0.5)  # type: ignore[union-attr]
        degraded_noisy = xp.where(to_backend(use_q.astype(np.float32)[:, None, None], xp, dtype=dt) > dt(0.5), quant_noisy, degraded_noisy)

    fwhm_star = (dt(1.0) - s_star_xp) * fwhm_iso + s_star_xp * fwhm_sharp_star
    stars_target = gen._convolve_isotropic(stars_t, gen._build_isotropic_gaussian_psfs(fwhm_star))
    nonstellar_iso = gen._convolve_isotropic(nonstellar_clean, gen._build_isotropic_gaussian_psfs(fwhm_iso), pad_mode="edge")
    s_non_3d = s_non_xp[:, None, None]
    nonstellar_target = (dt(1.0) - s_non_3d) * nonstellar_iso + s_non_3d * nonstellar_clean
    c_3d = c_xp[:, None, None]
    target = (dt(1.0) - c_3d) * degraded_nl + c_3d * (stars_target + nonstellar_target)

    star_thresh = dt(0.0025) if v11_augment else dt(0.008)
    star_mask = (stars_target > star_thresh).astype(dt)
    gal_mask = (gal_t > dt(0.004)).astype(dt)

    return {
        "input": expand_channels_to_torch(degraded_noisy, cfg.channels, xp),
        "target": expand_channels_to_torch(target, cfg.channels, xp),
        "cond_vec": torch.from_numpy(cond_np),
        "psf_map": to_torch(psf_map, xp),
        "degraded_noiseless": expand_channels_to_torch(degraded_nl, cfg.channels, xp),
        "stars_target": expand_channels_to_torch(stars_target, cfg.channels, xp),
        "galaxies_clean": expand_channels_to_torch(gal_t, cfg.channels, xp),
        "nebula_clean": expand_channels_to_torch(neb_t, cfg.channels, xp),
        "star_mask": to_torch(star_mask[:, None, :, :], xp),
        "gal_mask": to_torch(gal_mask[:, None, :, :], xp),
        "star_coords": star_coords,
        "star_fluxes": star_fluxes,
        "galaxy_coords": gal_coords,
        "params": p_np,
    }
