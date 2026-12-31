#!/usr/bin/env python3
"""Unified CoreML FP16 export, parity verification, and optional 42MP benchmark for all OpenAstroAI tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openastroai.export import (
    TASK_SPECS,
    benchmark_coreml_42mp,
    compute_sha256,
    export_coreml,
    load_model_from_checkpoint,
)
from openastroai.export.manifest import _CANONICAL_FILES


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark OpenAstroAI models on Apple Silicon CoreML.")
    parser.add_argument("--task", required=True, choices=tuple(TASK_SPECS))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default=None, help="Output .mlpackage path (defaults to canonical name)")
    parser.add_argument("--no-export", action="store_true", help="Benchmark existing .mlpackage without re-exporting")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--compute-units", type=str, default="ALL")
    parser.add_argument("--benchmark-42mp", action="store_true", help="Run 42MP (7952x5304) tiled Denoise benchmark")
    parser.add_argument("--report", type=str, required=True)
    args = parser.parse_args()

    out_path = Path(args.output or (Path("checkpoints") / _CANONICAL_FILES[args.task]["coreml"]))
    if args.no_export and out_path.exists():
        import coremltools as ct
        import numpy as np
        import time
        import torch
        from openastroai.export import wrap_for_export

        model = load_model_from_checkpoint(args.task, args.checkpoint, device="cpu")
        cfg = getattr(model, "config")
        spec = TASK_SPECS[args.task]
        in_ch = int(cfg.in_channels)
        psf_ch = int(getattr(cfg, "psf_prior_channels", 0))
        cond_dim = int(getattr(cfg, "cond_in_dim", spec["cond_dim"])) if spec["cond_dim"] > 0 else 0
        default_cond = list(spec["default_cond"]) + [0.0] * max(0, cond_dim - len(spec["default_cond"]))

        rng = np.random.default_rng(7)
        sample = rng.uniform(0.02, 2.5, size=(1, in_ch, args.tile_size, args.tile_size)).astype(np.float32)
        feed: dict[str, Any] = {spec["input_names"][0]: sample}
        pt_args: list[torch.Tensor] = [torch.from_numpy(sample)]
        if cond_dim > 0:
            cond_np = np.array([default_cond[:cond_dim]], dtype=np.float32)
            feed[spec["input_names"][1]] = cond_np
            pt_args.append(torch.from_numpy(cond_np))
            if psf_ch > 0:
                psf_np = rng.uniform(-0.2, 0.5, size=(1, psf_ch, args.tile_size, args.tile_size)).astype(np.float32)
                feed["psf_map"] = psf_np
                pt_args.append(torch.from_numpy(psf_np))
        wrapper = wrap_for_export(args.task, model)
        with torch.no_grad():
            pt_out = wrapper(*pt_args).numpy()

        mlmodel = ct.models.MLModel(str(out_path), compute_units=getattr(ct.ComputeUnit, args.compute_units.upper(), ct.ComputeUnit.ALL))
        for _ in range(2):
            _ = mlmodel.predict(feed)
        t0 = time.perf_counter()
        cm_out = np.asarray(mlmodel.predict(feed)[spec["output_names"][0]], dtype=np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        mae = float(np.mean(np.abs(np.arcsinh(pt_out / float(cfg.asinh_scale)) - np.arcsinh(cm_out / float(cfg.asinh_scale)))))
        report: dict[str, Any] = {
            "task": args.task,
            "architecture": spec["model_name"],
            "in_channels": in_ch,
            "psf_prior_channels": psf_ch,
            "mlpackage": str(out_path),
            "n_params": int(model.count_parameters()),
            "tile_size": args.tile_size,
            "precision": "fp16",
            "sha256": compute_sha256(out_path),
            "single_tile_ms": round(ms, 2),
            "pytorch_vs_coreml_asinh_mae": round(mae, 6),
        }
    else:
        report = export_coreml(
            args.task,
            args.checkpoint,
            out_path,
            tile_size=args.tile_size,
            fp16=True,
            compute_units=args.compute_units,
            verify=True,
        )

    if args.benchmark_42mp and args.task == "denoise":
        bench = benchmark_coreml_42mp(
            out_path,
            width=7952,
            height=5304,
            tile_size=args.tile_size,
            overlap=args.overlap,
            channels=int(report.get("in_channels", 1)),
            compute_units=args.compute_units,
        )
        bench["sha256"] = report["sha256"]
        bench["n_params"] = report["n_params"]
        bench["pytorch_vs_coreml_asinh_mae"] = report["pytorch_vs_coreml_asinh_mae"]
        report = bench

    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
