#!/usr/bin/env python3
"""OpenAstroAI v2.2 hard-case stress benchmark (reproducing & gating the 3 commercial-gap suites)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_corner_coma_stress_test
from openastroai.io import estimate_psf_field, estimate_sky_stats, read_fits
from openastroai.runtime import AstroPipeline


def _load_real_bg_2d(path: Path) -> np.ndarray:
    arr = read_fits(path).data.squeeze().astype(np.float32)
    return np.nan_to_num(arr, nan=float(np.nanmedian(arr)))


def eval_deconv_rgb_corner_coma(pipe: AstroPipeline) -> dict[str, Any]:
    """Measure per-channel corner ellipticity on extreme coma (e~0.60) for Deconv RGB+PSF and Mono+PSF."""
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=3,
            psf_mode="wave_optics",
            n_stars_per_image=60,
            n_galaxies_per_image=0,
            backend="numpy",
            dtype="float32",
            seed=7000,
        )
    )
    results: dict[str, Any] = {}
    for task_key, policy in (("deconv_rgb", "native"), ("deconv", "mono")):
        if task_key not in set(pipe.available_tasks()):
            continue

        def _eval_fn(x_in: torch.Tensor, cond_in: torch.Tensor, psf_in: torch.Tensor | None = None) -> torch.Tensor:
            outs = []
            for i in range(x_in.shape[0]):
                arr = x_in[i].cpu().numpy().astype(np.float32)
                c_vec = tuple(float(v) for v in cond_in[i].cpu().numpy().tolist())
                psf_np = psf_in[i].cpu().numpy().astype(np.float32) if psf_in is not None else None
                out = pipe.deconv(
                    arr,
                    correct_strength=c_vec[0],
                    sharpen_stars=c_vec[1],
                    sharpen_nonstellar=c_vec[2],
                    normalize="none",
                    psf_map=psf_np,
                    rgb_model_policy=policy,
                )
                outs.append(torch.from_numpy(np.asarray(out, dtype=np.float32)))
            return torch.stack(outs, dim=0)

        m = evaluate_corner_coma_stress_test(_eval_fn, gen, n_batches=1, batch_size=2, seed=7000)
        results[task_key] = m
    return results


def eval_starsep_extreme_artifacts(pipe: AstroPipeline, bg_paths: list[Path]) -> dict[str, Any]:
    """Inject saturated bright stars + long cross spikes + r=16/56px reflection rings onto real-sky backgrounds."""
    if not bg_paths:
        return {"skipped": True, "reason": "no real_fits backgrounds found"}
    bgs = [_load_real_bg_2d(p) for p in bg_paths if p.exists()]
    if not bgs:
        return {"skipped": True, "reason": "real_fits paths missing"}

    rng = np.random.default_rng(2201)
    core_res, spike_res, r16_res, r56_res = [], [], [], []
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    for bg_raw in bgs:
        bh, bw = bg_raw.shape
        y0 = max(0, (bh - h) // 2)
        x0 = max(0, (bw - w) // 2)
        bg = bg_raw[y0 : y0 + h, x0 : x0 + w].copy()
        if bg.shape != (h, w):
            continue
        sky, sig = estimate_sky_stats(bg)
        p995 = float(np.percentile(bg - sky, 99.5))
        scale = max(p995, sig / 0.015, 1e-6)

        inj = np.zeros((h, w), dtype=np.float32)
        masks_core = np.zeros((h, w), dtype=bool)
        masks_spike = np.zeros((h, w), dtype=bool)
        masks_r16 = np.zeros((h, w), dtype=bool)
        masks_r56 = np.zeros((h, w), dtype=bool)

        centers = [(130, 140), (145, 370), (365, 155), (370, 360)]
        for cy, cx in centers:
            dy = yy - float(cy)
            dx = xx - float(cx)
            rr = np.sqrt(dx * dx + dy * dy)
            # Saturated bright star core (peak ~8 * scale, clipped flat-top at 3.5 * scale)
            core = np.minimum(8.0 * scale * np.exp(-0.5 * (rr / 2.6) ** 2), 3.5 * scale)
            # Long cross diffraction spikes spanning r=20..85 px
            sp_h = 0.28 * scale * np.exp(-0.5 * (dy / 0.9) ** 2) * np.exp(-np.abs(dx) / 42.0) * (np.abs(dx) <= 85.0)
            sp_v = 0.28 * scale * np.exp(-0.5 * (dx / 0.9) ** 2) * np.exp(-np.abs(dy) / 42.0) * (np.abs(dy) <= 85.0)
            spikes = (sp_h + sp_v) * (rr >= 4.0)
            # Eccentric r=16 px and r=56 px low-surface-brightness filter reflection rings
            rr_ecc = np.sqrt((dx - 2.0) ** 2 + (dy + 1.5) ** 2)
            ring16 = 0.08 * scale * np.exp(-0.5 * ((rr_ecc - 16.0) / 2.6) ** 2)
            ring56 = 0.04 * scale * np.exp(-0.5 * ((rr_ecc - 56.0) / 5.5) ** 2)
            inj += (core + spikes + ring16 + ring56).astype(np.float32)

            masks_core |= rr <= 5.0
            masks_spike |= ((np.abs(dy) <= 1.5) & (np.abs(dx) >= 25.0) & (np.abs(dx) <= 80.0)) | (
                (np.abs(dx) <= 1.5) & (np.abs(dy) >= 25.0) & (np.abs(dy) <= 80.0)
            )
            masks_r16 |= np.abs(rr_ecc - 16.0) <= 2.5
            masks_r56 |= np.abs(rr_ecc - 56.0) <= 4.5

        sl_bg = np.asarray(pipe.starsep(bg, normalize="auto")["starless"], dtype=np.float32)
        sl_inj = np.asarray(pipe.starsep(bg + inj, normalize="auto")["starless"], dtype=np.float32)
        resid = np.abs(sl_inj - sl_bg)

        for m_arr, dst in (
            (masks_core, core_res),
            (masks_spike, spike_res),
            (masks_r16, r16_res),
            (masks_r56, r56_res),
        ):
            denom = np.maximum(inj[m_arr], 1e-6)
            dst.append(float(np.median(resid[m_arr] / denom) * 100.0))

    return {
        "n_bg_frames_used": len(core_res),
        "core_residual_median_pct": round(float(np.median(core_res)), 2),
        "long_spike_tip_residual_median_pct": round(float(np.median(spike_res)), 2),
        "ring16_residual_median_pct": round(float(np.median(r16_res)), 2),
        "ring56_residual_median_pct": round(float(np.median(r56_res)), 2),
    }


def eval_denoise_structured_noise(
    pipe: AstroPipeline,
    bg_paths: list[Path],
    *,
    structured_denoise: float = 0.0,
) -> dict[str, Any]:
    """Measure residual RMS % after Denoise across white, row-banding, diagonal walking, and sigma=5 mottle."""
    bgs = [_load_real_bg_2d(p) for p in bg_paths if p.exists()]
    if not bgs:
        return {"skipped": True, "reason": "real_fits paths missing"}

    metrics: dict[str, list[float]] = {"white": [], "row_banding": [], "walking": [], "mottle_s5": []}
    n_used = 0
    for bg_idx, bg_raw in enumerate(bgs):
        n_used += 1
        h, w = min(512, bg_raw.shape[0]), min(512, bg_raw.shape[1])
        bg = bg_raw[:h, :w].astype(np.float32)
        _, sig = estimate_sky_stats(bg)
        amp = max(float(sig) * 1.5, 1e-5)
        ref_out = np.asarray(
            pipe.denoise(
                bg,
                normalize="auto",
                strength=1.0,
                detail_preserve=0.65,
                structured_denoise=structured_denoise,
            ),
            dtype=np.float32,
        )

        for seed_off in range(3):
            rng = np.random.default_rng(22000 + bg_idx * 100 + seed_off)
            raw_n = rng.standard_normal((h, w)).astype(np.float32)

            # 1) White
            n_white = raw_n * (amp / max(float(np.std(raw_n)), 1e-12))
            # 2) Row banding
            rb = rng.standard_normal((h, 1)).astype(np.float32)
            rb = np.broadcast_to(rb - np.mean(rb), (h, w)).copy()
            n_band = rb * (amp / max(float(np.std(rb)), 1e-12))
            # 3) Diagonal walking noise (11-tap diagonal streak)
            walk = np.zeros_like(raw_n)
            for k in range(11):
                walk += np.roll(np.roll(raw_n, k, axis=0), k, axis=1)
            walk -= np.mean(walk)
            n_walk = walk * (amp / max(float(np.std(walk)), 1e-12))
            # 4) Low-frequency mottle (sigma=5 px)
            mot = gaussian_filter(raw_n, sigma=5.0)
            mot -= np.mean(mot)
            n_mot = mot * (amp / max(float(np.std(mot)), 1e-12))

            for key, pert in (
                ("white", n_white),
                ("row_banding", n_band),
                ("walking", n_walk),
                ("mottle_s5", n_mot),
            ):
                den_p = np.asarray(
                    pipe.denoise(
                        bg + pert,
                        normalize="auto",
                        strength=1.0,
                        detail_preserve=0.65,
                        structured_denoise=structured_denoise,
                    ),
                    dtype=np.float32,
                )
                rem_rms = float(np.std(den_p - ref_out))
                metrics[key].append(rem_rms / max(float(np.std(pert)), 1e-12) * 100.0)

    res: dict[str, Any] = {"n_bg_frames_used": n_used}
    res.update({f"{k}_remaining_rms_pct": round(float(np.median(v)), 2) for k, v in metrics.items()})
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenAstroAI v2.2 commercial-gap stress benchmark.")
    parser.add_argument("--models-dir", default="checkpoints", type=str)
    parser.add_argument("--backend", default="pytorch", choices=("auto", "pytorch", "onnx", "coreml"))
    parser.add_argument("--device", default="auto", type=str)
    parser.add_argument("--real-fits-dir", default="data/real_fits", type=str)
    parser.add_argument("--report", default="reports/v22_stress_eval.json", type=str)
    args = parser.parse_args()

    pipe = AstroPipeline(models_dir=args.models_dir, backend=args.backend, device=args.device)
    real_dir = Path(args.real_fits_dir)
    preferred = (
        "m51_dss2r.fits",
        "m13_dss2r.fits",
        "m42_dss2r.fits",
        "m51_ls_dr10_r.fits",
        "m74_ls_dr10_r.fits",
        "ngc4565_ls_dr10_r.fits",
    )
    bg_paths = [real_dir / fn for fn in preferred if (real_dir / fn).exists()]
    if len(bg_paths) < 3:
        for p in sorted(real_dir.glob("*.fits")):
            if p not in bg_paths:
                bg_paths.append(p)
    if not bg_paths:
        raise FileNotFoundError(f"No real FITS backgrounds found in {real_dir}")

    model_sha256 = {
        task: pipe.get_runner(task).model_sha256
        for task in pipe.available_tasks()
    }
    out: dict[str, Any] = {
        "models_dir": args.models_dir,
        "backend": args.backend,
        "bg_frames": [p.name for p in bg_paths],
        "model_sha256": model_sha256,
        "deconv_corner_coma": eval_deconv_rgb_corner_coma(pipe),
        "starsep_extreme_artifacts": eval_starsep_extreme_artifacts(pipe, bg_paths),
        "denoise_structured_noise": eval_denoise_structured_noise(pipe, bg_paths, structured_denoise=0.0),
    }
    if "denoise" in set(pipe.available_tasks()) and pipe.get_runner("denoise").cond_dim >= 3:
        out["denoise_structured_noise_s1"] = eval_denoise_structured_noise(pipe, bg_paths, structured_denoise=1.0)
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
