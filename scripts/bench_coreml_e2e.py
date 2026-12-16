#!/usr/bin/env python3
"""Benchmark Apple Silicon CoreML FP16 4K Deconv and 42MP 3-stage serial pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import coremltools as ct
import numpy as np

from openastroai.export.tiling import TiledDenoiser, TiledStarSeparator


def _benchmark_stage(
    mlpackage_path: str | Path,
    *,
    width: int,
    height: int,
    tile_size: int,
    overlap: int,
    guard_margin: int,
    inp_names: tuple[str, ...],
    out_name: str,
    cond_vec: list[float] | None,
    is_starsep: bool = False,
    input_image: np.ndarray | None = None,
    compute_units: str = "ALL",
) -> tuple[np.ndarray, dict[str, Any]]:
    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    mlmodel = ct.models.MLModel(str(mlpackage_path), compute_units=cu_map[compute_units.upper()])

    rng = np.random.default_rng(2026)
    dummy_tile = rng.uniform(0.02, 1.5, size=(1, 1, tile_size, tile_size)).astype(np.float32)
    cond_np = np.array([cond_vec], dtype=np.float32) if cond_vec is not None else None

    warm_feed: dict[str, Any] = {inp_names[0]: dummy_tile}
    if cond_np is not None:
        warm_feed[inp_names[1]] = cond_np
    for _ in range(3):
        _ = mlmodel.predict(warm_feed)

    def _run_tile(tile: np.ndarray) -> np.ndarray:
        feed: dict[str, Any] = {inp_names[0]: tile}
        if cond_np is not None:
            feed[inp_names[1]] = cond_np
        return np.asarray(mlmodel.predict(feed)[out_name], dtype=np.float32)

    img = (
        input_image
        if input_image is not None
        else rng.uniform(0.02, 1.5, size=(1, 1, height, width)).astype(np.float32)
    )

    if is_starsep:
        tiler = TiledStarSeparator(_run_tile, tile_size=tile_size, overlap=overlap, batch_size=1)
        wh = max(tile_size, height)
        ww = max(tile_size, width)
    else:
        tiler = TiledDenoiser(_run_tile, tile_size=tile_size, overlap=overlap, guard_margin=guard_margin)
        pad_h = max(0, tile_size - (height + 2 * guard_margin))
        pad_w = max(0, tile_size - (width + 2 * guard_margin))
        wh = height + 2 * guard_margin + pad_h
        ww = width + 2 * guard_margin + pad_w

    n_tiles = len(tiler._tile_starts(wh)) * len(tiler._tile_starts(ww))

    t0 = time.perf_counter()
    for _ in range(n_tiles):
        _ = mlmodel.predict(warm_feed)
    raw_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    if is_starsep:
        out_res = tiler.run_separate(img)  # type: ignore[union-attr]
        out_arr = out_res["starless"]
    else:
        out_arr = tiler.run(img)
    e2e_sec = time.perf_counter() - t1

    return out_arr, {
        "mlpackage": str(mlpackage_path),
        "resolution": f"{width}x{height}",
        "megapixels": round((width * height) / 1e6, 2),
        "tile_size": tile_size,
        "overlap": overlap,
        "guard_margin": guard_margin,
        "n_tiles": n_tiles,
        "raw_coreml_sec": round(raw_sec, 4),
        "end_to_end_sec": round(e2e_sec, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Apple Silicon CoreML 4K Deconv & 42MP 3-stage serial.")
    parser.add_argument("--checkpoints-dir", default="checkpoints", type=str)
    parser.add_argument("--compute-units", default="ALL", type=str)
    parser.add_argument("--report", default="reports/phase4_coreml_e2e_bench.json", type=str)
    args = parser.parse_args()

    cdir = Path(args.checkpoints_dir)
    dec_pkg = cdir / "AstroDeconvNAFNet_fp16.mlpackage"
    den_pkg = cdir / "AstroDenoiseNAFNet_fp16.mlpackage"
    sep_pkg = cdir / "AstroStarSepNet_fp16.mlpackage"

    # 1. 4K (3840x2160) Deconv
    _, deconv_4k = _benchmark_stage(
        dec_pkg,
        width=3840,
        height=2160,
        tile_size=512,
        overlap=160,
        guard_margin=48,
        inp_names=("image", "cond_vec"),
        out_name="deconvolved",
        cond_vec=[1.0, 0.85, 0.65],
        compute_units=args.compute_units,
    )

    # 2. 42MP (7952x5304) 3-stage serial: Deconv -> Denoise -> StarSep
    stage1_out, s1_meta = _benchmark_stage(
        dec_pkg,
        width=7952,
        height=5304,
        tile_size=512,
        overlap=160,
        guard_margin=48,
        inp_names=("image", "cond_vec"),
        out_name="deconvolved",
        cond_vec=[1.0, 0.85, 0.65],
        compute_units=args.compute_units,
    )
    stage2_out, s2_meta = _benchmark_stage(
        den_pkg,
        width=7952,
        height=5304,
        tile_size=512,
        overlap=32,
        guard_margin=0,
        inp_names=("image", "cond"),
        out_name="denoised",
        cond_vec=[1.0, 0.5],
        input_image=stage1_out,
        compute_units=args.compute_units,
    )
    _, s3_meta = _benchmark_stage(
        sep_pkg,
        width=7952,
        height=5304,
        tile_size=512,
        overlap=96,
        guard_margin=0,
        inp_names=("image",),
        out_name="starless",
        cond_vec=None,
        is_starsep=True,
        input_image=stage2_out,
        compute_units=args.compute_units,
    )

    report = {
        "compute_units": args.compute_units,
        "deconv_4k": deconv_4k,
        "serial_42mp_3stage": {
            "deconv": s1_meta,
            "denoise": s2_meta,
            "starsep": s3_meta,
            "total_raw_coreml_sec": round(
                s1_meta["raw_coreml_sec"] + s2_meta["raw_coreml_sec"] + s3_meta["raw_coreml_sec"], 4
            ),
            "total_end_to_end_sec": round(
                s1_meta["end_to_end_sec"] + s2_meta["end_to_end_sec"] + s3_meta["end_to_end_sec"], 4
            ),
        },
    }
    rep_p = Path(args.report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
