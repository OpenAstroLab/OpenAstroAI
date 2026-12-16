#!/usr/bin/env python3
"""Run OpenAstroAI v1.1 stress tests covering Issues #1 (StarSep), #2 (Deconv), and #3 (Denoise)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.data.generator import _xp_rng
from openastroai.eval import (
    evaluate_deconv_low_snr_stress_test,
    evaluate_starsep_dense_halo_stress_test,
)
from openastroai.export import load_model_from_checkpoint


@torch.no_grad()
def _eval_denoise_pinpoint_stress(
    denoise_model: torch.nn.Module,
    generator: OnlineAstroPairGenerator,
    device: torch.device,
    *,
    n_batches: int = 4,
    batch_size: int = 4,
    seed: int = 2500,
    detail: float = 0.65,
) -> dict[str, float]:
    generator._param_seed_counter = int(seed)
    generator.rng = _xp_rng(generator.xp, int(seed))
    peak_retentions: list[float] = []
    sky_noise_reds: list[float] = []

    for _ in range(n_batches):
        batch = generator.generate_batch(batch_size, return_noiseless=True, v11_augment=True)
        noiseless = batch["degraded_noiseless"]
        degraded = batch["degraded"]
        pred = denoise_model(degraded.to(device).float(), denoise_strength=1.0, detail_preserve=detail).cpu()

        nl_np = noiseless[:, 0].detach().cpu().numpy()
        d_np = degraded[:, 0].detach().cpu().numpy()
        p_np = pred[:, 0].detach().cpu().numpy()

        for i in range(batch_size):
            bg_nl = float(np.median(nl_np[i]))
            noise_in = float(np.std(d_np[i] - nl_np[i]))
            noise_out = float(np.std(p_np[i] - nl_np[i]))
            sky_noise_reds.append((1.0 - noise_out / max(noise_in, 1e-6)) * 100.0)

            pin_mask = (nl_np[i] > bg_nl + 0.08) & (nl_np[i] < bg_nl + 0.50)
            if np.any(pin_mask):
                ref_excess = nl_np[i][pin_mask] - bg_nl
                pred_excess = np.maximum(p_np[i][pin_mask] - bg_nl, 0.0)
                peak_retentions.append(float(np.median(pred_excess / np.maximum(ref_excess, 1e-5))) * 100.0)

    return {
        "n_pinpoint_scenes": int(n_batches * batch_size),
        "pinpoint_excess_retention_pct": round(float(np.median(peak_retentions)) if peak_retentions else 0.0, 2),
        "pinpoint_sky_noise_reduction_pct": round(float(np.median(sky_noise_reds)) if sky_noise_reds else 0.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OpenAstroAI v1.1 stress benchmarks.")
    parser.add_argument("--denoise-ckpt", required=True, type=str)
    parser.add_argument("--starsep-ckpt", required=True, type=str)
    parser.add_argument("--deconv-ckpt", required=True, type=str)
    parser.add_argument("--report", default=None, type=str)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=1,
            psf_mode="wave_optics",
            n_stars_per_image=240,
            n_galaxies_per_image=24,
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=4500,
        )
    )

    den_model = load_model_from_checkpoint("denoise", args.denoise_ckpt, device=device)
    sep_model = load_model_from_checkpoint("starsep", args.starsep_ckpt, device=device)
    dec_model = load_model_from_checkpoint("deconv", args.deconv_ckpt, device=device)

    starsep_stress = evaluate_starsep_dense_halo_stress_test(
        lambda x: sep_model(x.to(device).float(), return_aux=False),
        gen,
    )
    deconv_stress = evaluate_deconv_low_snr_stress_test(
        lambda x, c: dec_model.forward_tensor(x.to(device).float(), c.to(device).float()),
        gen,
    )
    denoise_stress = _eval_denoise_pinpoint_stress(den_model, gen, device)

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "starsep_dense_halo_stress": starsep_stress,
        "deconv_low_snr_stress": deconv_stress,
        "denoise_pinpoint_stress": denoise_stress,
    }
    if args.report is not None:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
