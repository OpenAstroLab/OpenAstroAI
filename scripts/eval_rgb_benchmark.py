#!/usr/bin/env python3
"""Reproducible real-sky RGB benchmark comparing Mono vs Native RGB + 2D PSF-prior models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np
from scipy.ndimage import shift as nd_shift

from openastroai.eval import (
    inject_synthetic_stars,
    measure_local_annular_bg_bias,
    measure_rgb_star_color_preservation,
)
from openastroai.io import estimate_sky_stats, read_fits
from openastroai.runtime import AstroPipeline


def _fetch_ls_dr10_band(ra: float, dec: float, band: str, dest: Path) -> np.ndarray:
    if not (dest.exists() and dest.stat().st_size > 2880):
        url = (
            f"https://www.legacysurvey.org/viewer/fits-cutout?"
            f"ra={ra:.4f}&dec={dec:.4f}&size=512&layer=ls-dr10&pixscale=0.52&bands={band}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "OpenAstroAI/2.0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if not data.startswith(b"SIMPLE"):
            raise RuntimeError(f"Non-FITS response for band {band}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    astro = read_fits(dest)
    arr = astro.data[0] if astro.data.ndim == 3 else astro.data
    arr = np.asarray(arr, dtype=np.float32)
    return np.nan_to_num(arr, nan=float(np.nanmedian(arr)))


def _make_rgb_injected(
    bg_rgb: np.ndarray,
    *,
    n_stars: int = 40,
    seed: int = 1350,
    adc_px: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, h, w = bg_rgb.shape
    rng = np.random.default_rng(int(seed))
    _, base_stars, coords, _, _ = inject_synthetic_stars(
        bg_rgb[1],
        n_stars=n_stars,
        fwhm_range=(2.4, 4.0),
        snr_range=(35.0, 180.0),
        seed=seed,
    )
    yy, xx = np.mgrid[0:h, 0:w]
    weight_maps = np.ones((3, h, w), dtype=np.float32)
    for cy, cx in coords:
        t = float(rng.uniform(0.0, 1.0))
        c_weights = np.array(
            [0.55 + 0.95 * t, 0.92 + 0.16 * (1.0 - abs(2.0 * t - 1.0)), 1.45 - 0.95 * t],
            dtype=np.float32,
        )
        iy, ix = int(round(float(cy))), int(round(float(cx)))
        y0, y1 = max(0, iy - 16), min(h, iy + 17)
        x0, x1 = max(0, ix - 16), min(w, ix + 17)
        mask = ((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) <= (15.0 ** 2)
        for ch in range(3):
            weight_maps[ch, y0:y1, x0:x1][mask] = c_weights[ch]
    rgb_stars_clean = np.stack([(base_stars * weight_maps[ch]).astype(np.float32) for ch in range(3)], axis=0)
    rgb_stars_in = rgb_stars_clean.copy()
    if adc_px > 0.0:
        rgb_stars_in[0] = nd_shift(rgb_stars_in[0], shift=(adc_px, adc_px), order=1, mode="nearest")
        rgb_stars_in[2] = nd_shift(rgb_stars_in[2], shift=(-adc_px, -adc_px), order=1, mode="nearest")
    return (bg_rgb + rgb_stars_in).astype(np.float32), rgb_stars_clean, coords


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Mono vs Native RGB models on real-sky RGB FITS.")
    parser.add_argument("--models-dir", default="checkpoints", type=str)
    parser.add_argument("--backend", default="onnx", choices=("auto", "pytorch", "onnx", "coreml"))
    parser.add_argument("--device", default="auto", type=str)
    parser.add_argument("--data-dir", default="data/real_fits_rgb", type=str)
    parser.add_argument("--dss-dir", default="data/real_fits", type=str)
    parser.add_argument("--n-stars", default=40, type=int)
    parser.add_argument("--seed", default=1350, type=int)
    parser.add_argument("--report", default="reports/rgb_benchmark.json", type=str)
    args = parser.parse_args()

    rgb_dir = Path(args.data_dir)
    r_band = _fetch_ls_dr10_band(202.4696, 47.1952, "z", rgb_dir / "m51_ls_dr10_z.fits")
    g_band = _fetch_ls_dr10_band(202.4696, 47.1952, "r", rgb_dir / "m51_ls_dr10_r.fits")
    b_band = _fetch_ls_dr10_band(202.4696, 47.1952, "g", rgb_dir / "m51_ls_dr10_g.fits")
    m51_rgb = np.stack([r_band, g_band, b_band], axis=0).astype(np.float32)

    suites: list[tuple[str, np.ndarray, float]] = [
        ("m51_true_zrg_no_adc", m51_rgb, 0.0),
        ("m51_true_zrg_adc_030px", m51_rgb, 0.30),
    ]

    dss_dir = Path(args.dss_dir)
    dss_files = [dss_dir / fn for fn in ("m13_dss2r.fits", "m42_dss2r.fits", "m51_dss2r.fits")]
    if all(p.exists() for p in dss_files):
        dss_frames = [read_fits(p).data.squeeze().astype(np.float32) for p in dss_files]
        h_d = min(f.shape[0] for f in dss_frames)
        w_d = min(f.shape[1] for f in dss_frames)
        dss_rgb = np.stack([f[:h_d, :w_d] for f in dss_frames], axis=0).astype(np.float32)
        suites.append(("dss2_asymmetric_3plate", dss_rgb, 0.0))

    pipe = AstroPipeline(models_dir=args.models_dir, backend=args.backend, device=args.device)
    avail = set(pipe.available_tasks())

    from openastroai import __version__

    results: dict[str, Any] = {
        "openastroai_version": __version__,
        "backend": args.backend,
        "models_dir": args.models_dir,
        "n_stars": int(args.n_stars),
        "seed": int(args.seed),
        "available_tasks": sorted(avail),
        "model_sha256": {t: pipe.get_runner(t).model_sha256 for t in sorted(avail)},
    }

    for suite_name, bg_rgb, adc_px in suites:
        rgb_inj, rgb_stars_ref, coords = _make_rgb_injected(
            bg_rgb,
            n_stars=args.n_stars,
            seed=args.seed,
            adc_px=adc_px,
        )
        sky_sigs = [estimate_sky_stats(bg_rgb[c])[1] for c in range(3)]
        suite_res: dict[str, Any] = {}

        if "denoise" in avail:
            for label, rmode in [("denoise_mono_indep", "independent"), ("denoise_mono_linked", "linked")]:
                d_inj = np.asarray(pipe.denoise(rgb_inj, normalize="auto", rgb_mode=rmode), dtype=np.float32)
                d_bg = np.asarray(pipe.denoise(bg_rgb, normalize="auto", rgb_mode=rmode), dtype=np.float32)
                suite_res[label] = measure_rgb_star_color_preservation(d_inj - d_bg, rgb_stars_ref, coords)

        sep_configs: list[tuple[str, str, str]] = []
        if "starsep" in avail:
            sep_configs += [("starsep_mono_indep", "mono", "independent"), ("starsep_mono_linked", "mono", "linked")]
        if "starsep_rgb" in avail:
            sep_configs += [("starsep_rgb_indep", "native", "independent"), ("starsep_rgb_linked", "native", "linked")]
        for label, policy, rmode in sep_configs:
            o_inj = pipe.starsep(rgb_inj, normalize="auto", rgb_mode=rmode, rgb_model_policy=policy)
            o_bg = pipe.starsep(bg_rgb, normalize="auto", rgb_mode=rmode, rgb_model_policy=policy)
            st_diff = np.asarray(o_inj["stars"], dtype=np.float32) - np.asarray(o_bg["stars"], dtype=np.float32)
            sl_diff = np.asarray(o_inj["starless"], dtype=np.float32) - np.asarray(o_bg["starless"], dtype=np.float32)
            col = measure_rgb_star_color_preservation(st_diff, rgb_stars_ref, coords)
            craters = [
                measure_local_annular_bg_bias(sl_diff[c], np.zeros_like(bg_rgb[c]), coords, sky_sigma=sky_sigs[c])[
                    "neg_crater_frac_gt_1sigma"
                ]
                for c in range(3)
            ]
            suite_res[label] = {**col, "mean_neg_crater_gt_1s": round(float(np.mean(craters)), 4)}

        dec_configs: list[tuple[str, str, str]] = []
        if "deconv" in avail:
            dec_configs += [("deconv_mono_indep", "mono", "independent"), ("deconv_mono_linked", "mono", "linked")]
        if "deconv_rgb" in avail:
            dec_configs += [("deconv_rgb_psf_indep", "native", "independent"), ("deconv_rgb_psf_linked", "native", "linked")]
        for label, policy, rmode in dec_configs:
            o_inj = np.asarray(
                pipe.deconv(rgb_inj, normalize="auto", rgb_mode=rmode, rgb_model_policy=policy),
                dtype=np.float32,
            )
            o_bg = np.asarray(
                pipe.deconv(bg_rgb, normalize="auto", rgb_mode=rmode, rgb_model_policy=policy),
                dtype=np.float32,
            )
            suite_res[label] = measure_rgb_star_color_preservation(o_inj - o_bg, rgb_stars_ref, coords)

        results[suite_name] = suite_res
        print(f"[{suite_name}] completed {len(suite_res)} configs", flush=True)

    out_path = Path(args.report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved RGB benchmark report to {out_path}")


if __name__ == "__main__":
    main()
