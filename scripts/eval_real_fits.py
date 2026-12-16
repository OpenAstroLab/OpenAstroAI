#!/usr/bin/env python3
"""Download real STScI DSS2 deep-sky FITS plates and evaluate Denoise, Deconv, and StarSep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np
from scipy.ndimage import maximum_filter

from openastroai.eval import measure_aperture_fluxes, measure_object_shape
from openastroai.io import estimate_sky_stats, read_fits, save_asinh_preview_png
from openastroai.runtime import AstroPipeline

REAL_SKY_TARGETS: dict[str, dict[str, str]] = {
    "m51_ls_dr10": {
        "label": "M51 Whirlpool Galaxy (DESI Legacy Survey DR10 r-band CCD)",
        "filename": "m51_ls_dr10_r.fits",
        "url": "https://www.legacysurvey.org/viewer/fits-cutout?ra=202.4696&dec=47.1952&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    },
    "ngc4565_ls_dr10": {
        "label": "NGC 4565 Needle Galaxy (DESI Legacy Survey DR10 r-band CCD)",
        "filename": "ngc4565_ls_dr10_r.fits",
        "url": "https://www.legacysurvey.org/viewer/fits-cutout?ra=189.0866&dec=25.9877&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    },
    "m74_ls_dr10": {
        "label": "M74 Phantom Galaxy (DESI Legacy Survey DR10 r-band CCD)",
        "filename": "m74_ls_dr10_r.fits",
        "url": "https://www.legacysurvey.org/viewer/fits-cutout?ra=24.1739&dec=15.7836&size=512&layer=ls-dr10&pixscale=0.52&bands=r",
    },
    "m51_dss2r": {
        "label": "M51 Whirlpool Galaxy (STScI DSS2 Red Archival Plate)",
        "filename": "m51_dss2r.fits",
        "url": "https://archive.stsci.edu/cgi-bin/dss_search?v=poss2ukstu_red&r=13+29+52.7&d=+47+11+43&e=J2000&h=10.0&w=10.0&f=fits&c=none&fov=NONE&v3=",
    },
}


def _download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 2880:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "OpenAstroAI/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if not data.startswith(b"SIMPLE"):
        raise RuntimeError(f"Downloaded payload from {url} is not a valid FITS file (len={len(data)})")
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def _detect_isolated_stars(
    img_2d: np.ndarray,
    bg: float,
    sky_sigma: float,
    *,
    snr_thresh: float = 12.0,
    min_sep_px: float = 16.0,
    border_px: int = 16,
    max_stars: int = 40,
) -> np.ndarray:
    h, w = img_2d.shape
    local_max = maximum_filter(img_2d, size=11, mode="nearest")
    peak_mask = (img_2d == local_max) & (img_2d > bg + snr_thresh * max(sky_sigma, 1e-6))
    peak_mask[:border_px, :] = False
    peak_mask[-border_px:, :] = False
    peak_mask[:, :border_px] = False
    peak_mask[:, -border_px:] = False

    ys, xs = np.nonzero(peak_mask)
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    vals = img_2d[ys, xs]
    order = np.argsort(vals)[::-1]

    selected: list[tuple[float, float]] = []
    min_sep2 = float(min_sep_px * min_sep_px)
    for idx in order:
        y = int(ys[idx])
        x = int(xs[idx])
        pk = float(img_2d[y, x])
        patch3 = img_2d[y - 1 : y + 2, x - 1 : x + 2]
        # Skip flat saturated DSS2 photographic plate cores
        if int(np.sum(np.isclose(patch3, pk, rtol=0.0, atol=1e-4))) > 2:
            continue
        if any((y - sy) ** 2 + (x - sx) ** 2 < min_sep2 for sy, sx in selected):
            continue
        selected.append((float(y), float(x)))
        if len(selected) >= max_stars:
            break

    return np.asarray(selected, dtype=np.float64) if selected else np.empty((0, 2), dtype=np.float64)


def _evaluate_plate(
    key: str,
    meta: dict[str, str],
    pipe: AstroPipeline,
    data_dir: Path,
    preview_dir: Path,
) -> dict[str, Any]:
    fits_path = _download_if_missing(meta["url"], data_dir / meta["filename"])
    astro = read_fits(fits_path)
    img_in = astro.data[0] if (astro.data.ndim == 3 and astro.data.shape[0] == 1) else astro.data
    if img_in.ndim != 2:
        img_in = np.mean(img_in, axis=0)

    bg_in, sigma_in = estimate_sky_stats(img_in)
    stars_yx = _detect_isolated_stars(img_in, bg_in, sigma_in)

    denoised = pipe.denoise(img_in, normalize="auto")
    deconvolved = pipe.deconv(img_in, normalize="auto")
    sep = pipe.starsep(img_in, normalize="auto")
    starless = sep["starless"]
    stars_res = sep["stars"]

    assert isinstance(denoised, np.ndarray)
    assert isinstance(deconvolved, np.ndarray)
    assert isinstance(starless, np.ndarray)
    assert isinstance(stars_res, np.ndarray)

    _, sigma_den = estimate_sky_stats(denoised)
    noise_reduction_pct = (1.0 - sigma_den / max(sigma_in, 1e-9)) * 100.0

    # Photometric aperture conservation across Denoise
    if len(stars_yx) >= 3:
        fl_in = measure_aperture_fluxes(img_in, stars_yx)
        fl_den = measure_aperture_fluxes(denoised, stars_yx)
        valid_f = fl_in > 0.0
        flux_ratio_med = float(np.median(fl_den[valid_f] / fl_in[valid_f])) if np.any(valid_f) else 1.0
        flux_r = float(np.corrcoef(fl_in[valid_f], fl_den[valid_f])[0, 1]) if int(np.sum(valid_f)) >= 3 else 1.0
    else:
        flux_ratio_med = 1.0
        flux_r = 1.0

    # Morphological PSF shrinkage across Deconv
    fwhm_in_list: list[float] = []
    fwhm_out_list: list[float] = []
    ell_in_list: list[float] = []
    ell_out_list: list[float] = []
    peak_removal_list: list[float] = []
    for cy, cx in stars_yx:
        sh_in = measure_object_shape(img_in, cy, cx)
        sh_out = measure_object_shape(deconvolved, cy, cx)
        if sh_in["fwhm_px"] > 0.5 and sh_out["fwhm_px"] > 0.5:
            fwhm_in_list.append(sh_in["fwhm_px"])
            fwhm_out_list.append(sh_out["fwhm_px"])
            ell_in_list.append(sh_in["ellipticity"])
            ell_out_list.append(sh_out["ellipticity"])
        iy, ix = int(round(cy)), int(round(cx))
        p_in = float(np.max(img_in[iy - 2 : iy + 3, ix - 2 : ix + 3]) - bg_in)
        p_sl = float(np.max(starless[iy - 2 : iy + 3, ix - 2 : ix + 3]) - bg_in)
        if p_in > 0.0:
            peak_removal_list.append((1.0 - max(p_sl, 0.0) / p_in) * 100.0)

    fwhm_in_med = float(np.median(fwhm_in_list)) if fwhm_in_list else 0.0
    fwhm_out_med = float(np.median(fwhm_out_list)) if fwhm_out_list else 0.0
    fwhm_shrink_pct = ((fwhm_in_med - fwhm_out_med) / max(fwhm_in_med, 1e-9)) * 100.0 if fwhm_in_med > 0 else 0.0

    rev_err = float(np.max(np.abs((starless + stars_res) - img_in)))
    dyn_range = max(float(np.max(img_in) - np.min(img_in)), 1e-6)
    rel_rev_err = rev_err / dyn_range

    bg_sl, _ = estimate_sky_stats(starless)
    sky_shift_pct = ((bg_sl - bg_in) / max(abs(bg_in), 1e-6)) * 100.0

    preview_path = preview_dir / f"{key}_compare.png"
    save_asinh_preview_png(
        preview_path,
        [img_in, denoised, deconvolved, starless, stars_res],
        zero_bg_panels=(4,),
    )

    return {
        "target": key,
        "label": meta["label"],
        "fits_path": str(fits_path),
        "preview_png": str(preview_path),
        "shape": list(img_in.shape),
        "object_header": astro.header.get("OBJECT", ""),
        "n_isolated_stars_measured": len(fwhm_in_list),
        "sky_bg_in_adu": round(bg_in, 2),
        "sky_sigma_in_adu": round(sigma_in, 3),
        "sky_sigma_denoised_adu": round(sigma_den, 3),
        "noise_reduction_pct": round(noise_reduction_pct, 2),
        "denoise_flux_ratio_median": round(flux_ratio_med, 4),
        "denoise_flux_pearson_r": round(flux_r, 5),
        "deconv_fwhm_in_median_px": round(fwhm_in_med, 3),
        "deconv_fwhm_out_median_px": round(fwhm_out_med, 3),
        "deconv_fwhm_shrinkage_pct": round(fwhm_shrink_pct, 2),
        "deconv_ell_in_median": round(float(np.median(ell_in_list)) if ell_in_list else 0.0, 4),
        "deconv_ell_out_median": round(float(np.median(ell_out_list)) if ell_out_list else 0.0, 4),
        "starsep_max_reversible_residual_adu": float(f"{rev_err:.3e}"),
        "starsep_rel_reversible_residual": float(f"{rel_rev_err:.3e}"),
        "starsep_star_peak_removal_median_pct": round(
            float(np.median(peak_removal_list)) if peak_removal_list else 0.0, 2
        ),
        "starsep_sky_median_shift_pct": round(sky_shift_pct, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate OpenAstroAI models on real STScI DSS2 deep-sky FITS.")
    parser.add_argument("--models-dir", default="checkpoints", type=str)
    parser.add_argument("--backend", default="onnx", choices=("auto", "pytorch", "onnx", "coreml"))
    parser.add_argument("--data-dir", default="data/real_fits", type=str)
    parser.add_argument("--preview-dir", default="reports/real_sky", type=str)
    parser.add_argument("--report", default="reports/real_sky_validation.json", type=str)
    args = parser.parse_args()

    pipe = AstroPipeline(models_dir=args.models_dir, backend=args.backend)
    data_dir = Path(args.data_dir)
    preview_dir = Path(args.preview_dir)

    results: dict[str, Any] = {
        "backend": args.backend,
        "models_dir": args.models_dir,
        "targets": {},
    }
    for key, meta in REAL_SKY_TARGETS.items():
        results["targets"][key] = _evaluate_plate(key, meta, pipe, data_dir, preview_dir)

    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
