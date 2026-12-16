#!/usr/bin/env python3
"""RTX 4090 / GPU throughput benchmark for Phase 0 & 0.5 OnlineAstroPairGenerator."""

from __future__ import annotations

import argparse
import json
import time

import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator, measure_psf_metrics, measure_snr_db


def sync_all(backend: str) -> None:
    if backend == "cupy":
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 0 / 0.5 online astro pair throughput.")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--backend", type=str, default="auto")
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--psf-mode", type=str, default="wave_optics", choices=("wave_optics", "analytic"))
    parser.add_argument("--n-wavelengths", type=int, default=3)
    args = parser.parse_args()

    cfg = AstroDegradationConfig(
        image_size=args.image_size,
        channels=args.channels,
        psf_mode=args.psf_mode,
        n_wavelengths=args.n_wavelengths,
        backend=args.backend,
        dtype="float32",
        seed=42,
    )
    gen = OnlineAstroPairGenerator(cfg)

    for _ in range(args.warmup):
        _ = gen.generate_batch(args.batch_size)
    sync_all(gen.resolved_backend)

    t0 = time.perf_counter()
    for _ in range(args.iters):
        batch = gen.generate_batch(args.batch_size)
    sync_all(gen.resolved_backend)
    elapsed = time.perf_counter() - t0

    total_pairs = args.iters * args.batch_size
    pairs_per_sec = total_pairs / elapsed

    # Sample QA metrics on one validation batch
    qa_batch = gen.generate_batch(8, return_psf=True, return_noiseless=True)
    fwhms = [measure_psf_metrics(qa_batch["psf_kernels"][i, 0])["fwhm_px"] for i in range(8)]
    ells = [measure_psf_metrics(qa_batch["psf_kernels"][i, 0])["ellipticity"] for i in range(8)]
    snrs = [measure_snr_db(qa_batch["degraded_noiseless"][i], qa_batch["degraded"][i]) for i in range(8)]

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    report = {
        "device": gpu_name,
        "backend": gen.resolved_backend,
        "psf_mode": args.psf_mode,
        "n_wavelengths": args.n_wavelengths,
        "image_size": args.image_size,
        "channels": args.channels,
        "batch_size": args.batch_size,
        "iters": args.iters,
        "total_pairs": total_pairs,
        "elapsed_sec": round(elapsed, 4),
        "pairs_per_sec": round(pairs_per_sec, 2),
        "ms_per_pair": round(1000.0 / pairs_per_sec, 4),
        "clean_is_cuda": bool(batch["clean"].is_cuda),
        "sample_fwhm_range": [round(min(fwhms), 3), round(max(fwhms), 3)],
        "sample_ellipticity_range": [round(min(ells), 3), round(max(ells), 3)],
        "sample_snr_db_range": [round(min(snrs), 2), round(max(snrs), 2)],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
