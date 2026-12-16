#!/usr/bin/env python3
"""Run differential real-sky FITS star-injection, local dark-hole, and RGB star-color benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np

from openastroai.eval import (
    evaluate_real_fits_injection,
    inject_synthetic_stars,
    measure_rgb_star_color_preservation,
)
from openastroai.io import read_fits
from openastroai.runtime import AstroPipeline

CORE_TARGETS: dict[str, str] = {
    "m51_ls_dr10_r.fits": "https://www.legacysurvey.org/viewer/fits-cutout?ra=202.4696&dec=47.1952&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    "ngc4565_ls_dr10_r.fits": "https://www.legacysurvey.org/viewer/fits-cutout?ra=189.0866&dec=25.9877&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    "m74_ls_dr10_r.fits": "https://www.legacysurvey.org/viewer/fits-cutout?ra=24.1739&dec=15.7836&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    "m51_dss2r.fits": "https://archive.stsci.edu/cgi-bin/dss_search?v=poss2ukstu_red&r=13+29+52.7&d=+47+11+43&e=J2000&h=10.0&w=10.0&f=fits&c=none&fov=NONE&v3=",
}

EXTENDED_TARGETS: dict[str, str] = {
    "m101_ls_dr10_r.fits": "https://www.legacysurvey.org/viewer/fits-cutout?ra=210.8023&dec=54.3489&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    "ngc891_ls_dr10_r.fits": "https://www.legacysurvey.org/viewer/fits-cutout?ra=35.6392&dec=42.3491&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
}


def _try_download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 2880:
        return True
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "OpenAstroAI/1.2.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        if not data.startswith(b"SIMPLE"):
            return False
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except Exception:  # noqa: BLE001
        return False


def _load_2d_frame(path: Path) -> np.ndarray:
    astro = read_fits(path)
    arr = astro.data[0] if (astro.data.ndim == 3 and astro.data.shape[0] == 1) else astro.data
    if arr.ndim != 2:
        arr = np.mean(arr, axis=0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _evaluate_rgb_color_preservation(
    pipe: AstroPipeline,
    frames: dict[str, np.ndarray],
    *,
    n_stars: int = 40,
    seed: int = 1350,
    rgb_mode: str = "independent",
) -> dict[str, Any]:
    keys = sorted(frames)
    # Build 3-band real-sky background cropped to common spatial shape
    chosen = [frames[keys[i % len(keys)]] for i in range(3)]
    h = min(f.shape[0] for f in chosen)
    w = min(f.shape[1] for f in chosen)
    bg_rgb = np.stack([f[:h, :w] for f in chosen], axis=0).astype(np.float32)

    rng = np.random.default_rng(int(seed))
    _, base_stars, coords, _, _ = inject_synthetic_stars(
        bg_rgb[0],
        n_stars=n_stars,
        fwhm_range=(2.4, 4.0),
        snr_range=(40.0, 180.0),
        seed=seed,
    )
    # Construct calibrated multi-color stars by modulating R/G/B weights smoothly per star spot
    star_layers = []
    yy, xx = np.mgrid[0:h, 0:w]
    weight_maps = np.ones((3, h, w), dtype=np.float32)
    for cy, cx in coords:
        c_weights = rng.uniform(0.65, 1.35, size=(3,)).astype(np.float32)
        iy, ix = int(round(float(cy))), int(round(float(cx)))
        y0, y1 = max(0, iy - 16), min(h, iy + 17)
        x0, x1 = max(0, ix - 16), min(w, ix + 17)
        mask = ((yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2) <= (15.0 ** 2)
        for ch in range(3):
            weight_maps[ch, y0:y1, x0:x1][mask] = c_weights[ch]
    for ch in range(3):
        star_layers.append((base_stars * weight_maps[ch]).astype(np.float32))
    rgb_stars = np.stack(star_layers, axis=0)
    rgb_inj = (bg_rgb + rgb_stars).astype(np.float32)

    modes = ("independent", "linked") if rgb_mode == "both" else (rgb_mode,)
    mode_results: dict[str, Any] = {}
    for mode in modes:
        den_diff = (
            np.asarray(pipe.denoise(rgb_inj, normalize="auto", rgb_mode=mode), dtype=np.float32)
            - np.asarray(pipe.denoise(bg_rgb, normalize="auto", rgb_mode=mode), dtype=np.float32)
        )
        dec_diff = (
            np.asarray(pipe.deconv(rgb_inj, normalize="auto", rgb_mode=mode), dtype=np.float32)
            - np.asarray(pipe.deconv(bg_rgb, normalize="auto", rgb_mode=mode), dtype=np.float32)
        )
        sep_inj = pipe.starsep(rgb_inj, normalize="auto", rgb_mode=mode)
        sep_bg = pipe.starsep(bg_rgb, normalize="auto", rgb_mode=mode)
        sep_diff = (
            np.asarray(sep_inj["stars"], dtype=np.float32)
            - np.asarray(sep_bg["stars"], dtype=np.float32)
        )
        mode_results[mode] = {
            "denoise": measure_rgb_star_color_preservation(den_diff, rgb_stars, coords),
            "deconv": measure_rgb_star_color_preservation(dec_diff, rgb_stars, coords),
            "starsep_stars": measure_rgb_star_color_preservation(sep_diff, rgb_stars, coords),
        }

    meta = {
        "source_frames": keys[:3] if len(keys) >= 3 else [keys[i % len(keys)] for i in range(3)],
        "shape": [3, h, w],
    }
    if rgb_mode == "both":
        return {**meta, "modes": mode_results}
    return {**meta, "rgb_mode": rgb_mode, **mode_results[rgb_mode]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate real-sky FITS star injection & RGB color fidelity.")
    parser.add_argument("--models-dir", default="checkpoints", type=str)
    parser.add_argument("--backend", default="onnx", choices=("auto", "pytorch", "onnx", "coreml"))
    parser.add_argument("--data-dir", default="data/real_fits", type=str)
    parser.add_argument("--n-stars", default=40, type=int)
    parser.add_argument("--seed", default=1300, type=int)
    parser.add_argument("--extended", action="store_true", help="Attempt fetching extended public FITS cutouts")
    parser.add_argument("--rgb-mode", default="both", choices=("independent", "linked", "both"))
    parser.add_argument("--report", default="reports/real_injection_validation.json", type=str)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for fname, url in CORE_TARGETS.items():
        _try_download(url, data_dir / fname)
    if args.extended:
        for fname, url in EXTENDED_TARGETS.items():
            _try_download(url, data_dir / fname)

    fits_paths = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in (".fits", ".fit", ".fts")) if data_dir.is_dir() else []
    if not fits_paths:
        raise FileNotFoundError(f"No cached FITS files found in {data_dir}")

    frames = {p.stem: _load_2d_frame(p) for p in fits_paths}
    pipe = AstroPipeline(models_dir=args.models_dir, backend=args.backend)

    inj_report = evaluate_real_fits_injection(
        pipe,
        frames,
        n_stars_per_frame=args.n_stars,
        seed=args.seed,
    )
    rgb_report = _evaluate_rgb_color_preservation(
        pipe,
        frames,
        n_stars=args.n_stars,
        seed=args.seed + 50,
        rgb_mode=args.rgb_mode,
    )

    from openastroai import __version__

    out: dict[str, Any] = {
        "openastroai_version": __version__,
        "backend": args.backend,
        "models_dir": args.models_dir,
        "n_stars": int(args.n_stars),
        "seed": int(args.seed),
        "model_sha256": {t: pipe.get_runner(t).model_sha256 for t in pipe.available_tasks()},
        "injection": inj_report,
        "rgb_star_color": rgb_report,
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
