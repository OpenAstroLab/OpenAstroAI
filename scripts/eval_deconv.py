#!/usr/bin/env python3
"""Evaluate Phase 3 AstroDeconvNAFNet: corner coma, FWHM shrinkage, false stars, ObsCU R, and 60MP tiling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_corner_coma_stress_test, evaluate_deconv_suite
from openastroai.export import TiledDenoiser
from openastroai.export.manifest import compute_sha256
from openastroai.models import AstroDeconvConfig, AstroDeconvNAFNet


def benchmark_60mp_deconv_tiling(
    model: AstroDeconvNAFNet,
    device: torch.device,
    *,
    width: int = 9576,
    height: int = 6388,
    tile_size: int = 640,
    overlap: int = 256,
    guard_margin: int = 96,
    batch_size: int = 16,
    seed: int = 8000,
) -> dict[str, float | int | str]:
    """Run 60MP tiled deconvolution and probe 24 interior seams against centered 512x512 references."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height:16, 0:width:16].astype(np.float32)
    coarse_neb = 0.08 * (1.0 + 0.5 * np.sin(2.0 * np.pi * xx / 2400.0) * np.cos(2.0 * np.pi * yy / 1800.0))
    in_ch = int(model.config.in_channels)
    psf_ch = int(getattr(model.config, "psf_prior_channels", 0))
    img = np.full((1, in_ch, height, width), 0.03, dtype=np.float32)
    coarse_up = np.repeat(np.repeat(coarse_neb, 16, axis=0), 16, axis=1)[:height, :width]
    for c in range(in_ch):
        img[0, c] += coarse_up

    n_stars = 3500
    sy = rng.integers(16, height - 16, size=n_stars)
    sx = rng.integers(16, width - 16, size=n_stars)
    fl = np.minimum(0.12 * (rng.uniform(0.02, 1.0, size=n_stars) ** -1.1), 8.0).astype(np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w_pix = 0.25 if (dy == 0 and dx == 0) else (0.125 if abs(dy) + abs(dx) == 1 else 0.0625)
            for c in range(in_ch):
                img[0, c, sy + dy, sx + dx] += fl * w_pix
    img += rng.normal(0.0, 0.005, size=img.shape).astype(np.float32)

    cond_base = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32, device=device)

    def _tile_fn(tile_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(tile_np).to(device)
            psf_t = (
                torch.zeros((len(t), psf_ch, t.shape[-2], t.shape[-1]), dtype=torch.float32, device=device)
                if psf_ch > 0
                else None
            )
            return model.forward_tensor(t, cond_base.expand(len(t), -1), psf_map=psf_t).cpu().numpy()

    tiler = TiledDenoiser(_tile_fn, tile_size=tile_size, overlap=overlap, guard_margin=guard_margin)
    t0 = time.perf_counter()
    out = tiler.run(img)
    elapsed = time.perf_counter() - t0

    ys = tiler._tile_starts(height + 2 * guard_margin)
    xs = tiler._tile_starts(width + 2 * guard_margin)
    half_t = tile_size // 2
    seam_points: list[tuple[int, int]] = []
    for y0 in ys[1:-1]:
        y_mid = y0 - guard_margin + overlap // 2
        for x0 in xs[1:-1]:
            x_mid = x0 - guard_margin + overlap // 2
            if half_t <= y_mid < height - half_t and half_t <= x_mid < width - half_t:
                seam_points.append((y_mid, x_mid))
    seam_points = seam_points[:24]

    seam_errs: list[float] = []
    seam_maxs: list[float] = []
    if seam_points:
        ref_crops = np.concatenate(
            [
                np.ascontiguousarray(img[:, :, ym - half_t : ym + half_t, xm - half_t : xm + half_t])
                for ym, xm in seam_points
            ],
            axis=0,
        )
        ref_outs: list[np.ndarray] = []
        for start in range(0, len(ref_crops), batch_size):
            ref_outs.append(_tile_fn(ref_crops[start : start + batch_size]))
        ref_out = np.concatenate(ref_outs, axis=0)
        for idx, (ym, xm) in enumerate(seam_points):
            patch_tiled = out[0, 0, ym - 32 : ym + 32, xm - 32 : xm + 32]
            patch_ref = ref_out[idx, 0, half_t - 32 : half_t + 32, half_t - 32 : half_t + 32]
            diff = np.abs(patch_tiled - patch_ref)
            seam_errs.append(float(np.mean(diff)))
            seam_maxs.append(float(np.max(diff)))

    return {
        "resolution": f"{width}x{height}",
        "megapixels": round((width * height) / 1e6, 2),
        "tile_size": tile_size,
        "overlap": overlap,
        "guard_margin": guard_margin,
        "n_tiles": len(ys) * len(xs),
        "elapsed_sec": round(elapsed, 3),
        "n_seam_probes": len(seam_points),
        "seam_mean_abs_err": float(f"{(np.mean(seam_errs) if seam_errs else 0.0):.3e}"),
        "seam_median_abs_err": float(f"{(np.median(seam_errs) if seam_errs else 0.0):.3e}"),
        "seam_max_abs_err": float(f"{(np.max(seam_maxs) if seam_maxs else 0.0):.3e}"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 AstroDeconvNAFNet.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-60mp", action="store_true")
    parser.add_argument("--report", type=str, default="reports/phase3_deconv_eval.json")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        dev_name = "Apple Silicon MPS"
    else:
        device = torch.device("cpu")
        dev_name = "CPU"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    for key in ("enc_blk_nums", "dec_blk_nums"):
        cfg_dict[key] = tuple(cfg_dict[key])
    cfg = AstroDeconvConfig(**cfg_dict)

    model = AstroDeconvNAFNet(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    eval_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=int(cfg.in_channels),
            psf_mode="wave_optics",
            n_stars_per_image=240,
            n_galaxies_per_image=24,
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=9003,
        )
    )

    def _deconv_fn(x_in: torch.Tensor, cond_in: torch.Tensor, psf_in: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            psf_t = psf_in.to(device).float() if (psf_in is not None and cfg.psf_prior_channels > 0) else None
            return model.forward_tensor(x_in.to(device).float(), cond_in.to(device).float(), psf_map=psf_t).cpu()

    suite = evaluate_deconv_suite(
        _deconv_fn,
        eval_gen,
        n_batches=args.n_batches,
        batch_size=args.batch_size,
        seed=6000,
        asinh_scale=cfg.asinh_scale,
    )
    corner = evaluate_corner_coma_stress_test(
        _deconv_fn,
        eval_gen,
        n_batches=max(2, args.n_batches // 4),
        batch_size=args.batch_size,
        seed=7000,
    )
    tiling_60mp = None
    if not args.skip_60mp:
        tiling_60mp = benchmark_60mp_deconv_tiling(model, device, batch_size=4 if device.type == "mps" else 16)

    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": compute_sha256(args.checkpoint),
        "in_channels": int(cfg.in_channels),
        "psf_prior_channels": int(cfg.psf_prior_channels),
        "psf_map_passed": bool(cfg.psf_prior_channels > 0),
        "n_params": model.count_parameters(),
        "device": dev_name,
        "suite": suite,
        "corner_coma": corner,
        "tiling_60mp": tiling_60mp,
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
