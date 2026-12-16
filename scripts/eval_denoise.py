#!/usr/bin/env python3
"""Evaluate Phase 1 AstroDenoiseNAFNet checkpoint against MultiscaleTGV & isolated photometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import compute_psnr_db, evaluate_denoise_suite
from openastroai.models import AstroDenoiseConfig, AstroDenoiseNAFNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 AstroDenoiseNAFNet.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--detail-preserve", type=float, default=0.5)
    parser.add_argument("--report", type=str, default="reports/phase1_denoise_eval.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    cfg_dict["enc_blk_nums"] = tuple(cfg_dict["enc_blk_nums"])
    cfg_dict["dec_blk_nums"] = tuple(cfg_dict["dec_blk_nums"])
    cfg = AstroDenoiseConfig(**cfg_dict)

    model = AstroDenoiseNAFNet(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    eval_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=1,
            psf_mode="wave_optics",
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=9001,
        )
    )

    def _denoise_fn(x_in: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(
                x_in.to(device).float(),
                denoise_strength=1.0,
                detail_preserve=args.detail_preserve,
            ).float()

    suite = evaluate_denoise_suite(
        _denoise_fn,
        eval_gen,
        n_batches=args.n_batches,
        batch_size=args.batch_size,
        seed=3000,
        asinh_scale=cfg.asinh_scale,
    )

    # Conditioning sweep check
    probe = eval_gen.generate_batch(4, return_noiseless=True)
    degraded = probe["degraded"].to(device)
    noiseless = probe["degraded_noiseless"].to(device)

    strength_sweep = {}
    with torch.no_grad():
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            out = model(degraded, denoise_strength=alpha, detail_preserve=0.5)
            psnr = compute_psnr_db(out, noiseless, asinh_scale=cfg.asinh_scale)
            diff_in = float((out - degraded).abs().max().item())
            strength_sweep[str(alpha)] = {"psnr_asinh_db": round(psnr, 3), "max_diff_from_input": round(diff_in, 6)}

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
        "strength_sweep": strength_sweep,
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
