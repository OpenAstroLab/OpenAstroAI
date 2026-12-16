#!/usr/bin/env python3
"""Evaluate Phase 2 AstroStarSepNet on faint-star recall, ObsCU galaxy cores, and 60MP tiling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import benchmark_60mp_seamless_tiling, evaluate_starsep_suite
from openastroai.models import AstroStarSepConfig, AstroStarSepNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 AstroStarSepNet.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-60mp", action="store_true")
    parser.add_argument("--report", type=str, default="reports/phase2_starsep_eval.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    for key in ("enc_blk_nums", "dec_starless_blk_nums", "dec_mask_blk_nums"):
        cfg_dict[key] = tuple(cfg_dict[key])
    cfg = AstroStarSepConfig(**cfg_dict)

    model = AstroStarSepNet(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    eval_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=1,
            psf_mode="wave_optics",
            n_stars_per_image=256,
            n_galaxies_per_image=24,
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=9002,
        )
    )

    def _sep_fn(x_in: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            return model(x_in.to(device).float(), return_aux=False)

    suite = evaluate_starsep_suite(
        _sep_fn,
        eval_gen,
        n_batches=args.n_batches,
        batch_size=args.batch_size,
        seed=5000,
        asinh_scale=cfg.asinh_scale,
    )

    tiling_60mp = None
    if not args.skip_60mp:
        def _tile_fn(tiles_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                t = torch.from_numpy(tiles_np).to(device)
                return model.forward_starless(t).cpu().numpy()

        tiling_60mp = benchmark_60mp_seamless_tiling(
            _tile_fn,
            width=9576,
            height=6388,
            tile_size=512,
            overlap=96,
            batch_size=16 if device.type == "cuda" else 2,
        )

    from openastroai.export.manifest import compute_sha256

    dev_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else ("Apple Silicon MPS" if device.type == "mps" else "CPU")
    )
    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": compute_sha256(args.checkpoint),
        "n_params": model.count_parameters(),
        "device": dev_name,
        "suite": suite,
        "tiling_60mp": tiling_60mp,
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
