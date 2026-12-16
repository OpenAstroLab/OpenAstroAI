#!/usr/bin/env python3
"""Export AstroDenoiseNAFNet to CoreML FP16 and benchmark 42MP (7952x5304) on Apple Silicon."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from openastroai.export import benchmark_coreml_42mp, export_denoise_coreml
from openastroai.export.manifest import compute_sha256
from openastroai.models import AstroDenoiseConfig, AstroDenoiseNAFNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark CoreML FP16 42MP Denoise.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--preset", type=str, default="base", choices=("base", "tiny"))
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--compute-units", type=str, default="ALL")
    parser.add_argument("--output", type=str, default="checkpoints/AstroDenoiseNAFNet_fp16.mlpackage")
    parser.add_argument("--no-export", action="store_true", help="Benchmark existing --output .mlpackage without re-exporting")
    parser.add_argument("--report", type=str, default="reports/phase1_coreml_42mp.json")
    args = parser.parse_args()

    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg_dict = dict(ckpt["config"])
        cfg_dict["enc_blk_nums"] = tuple(cfg_dict["enc_blk_nums"])
        cfg_dict["dec_blk_nums"] = tuple(cfg_dict["dec_blk_nums"])
        cfg = AstroDenoiseConfig(**cfg_dict)
        model = AstroDenoiseNAFNet(cfg).eval()
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        cfg = AstroDenoiseConfig.from_preset(args.preset, in_channels=1, asinh_scale=0.05)
        model = AstroDenoiseNAFNet(cfg).eval()

    if args.no_export and Path(args.output).exists():
        mlpath = Path(args.output)
    else:
        mlpath = export_denoise_coreml(
            model,
            args.output,
            tile_size=args.tile_size,
            channels=cfg.in_channels,
            fp16=True,
            compute_units=args.compute_units,
        )

    # Parity check between PyTorch FP32 and CoreML FP16 on a realistic tile
    rng = np.random.default_rng(42)
    sample_tile = rng.uniform(0.02, 2.0, size=(1, cfg.in_channels, args.tile_size, args.tile_size)).astype(np.float32)
    cond_dim = int(getattr(cfg, "cond_in_dim", 2))
    cond_np = np.array([[1.0, 0.5] + ([0.0] * max(0, cond_dim - 2))], dtype=np.float32)

    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample_tile), denoise_strength=1.0, detail_preserve=0.5, structured_denoise=0.0).numpy()

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    mlmodel = ct.models.MLModel(str(mlpath), compute_units=cu_map[args.compute_units.upper()])
    cm_out = mlmodel.predict({"image": sample_tile, "cond": cond_np})["denoised"]
    asinh_mae = float(np.mean(np.abs(np.arcsinh(pt_out / cfg.asinh_scale) - np.arcsinh(cm_out / cfg.asinh_scale))))

    bench = benchmark_coreml_42mp(
        mlpath,
        width=7952,
        height=5304,
        tile_size=args.tile_size,
        overlap=args.overlap,
        channels=cfg.in_channels,
        compute_units=args.compute_units,
    )
    bench["sha256"] = compute_sha256(mlpath)
    bench["n_params"] = model.count_parameters()
    bench["pytorch_vs_coreml_asinh_mae"] = round(asinh_mae, 6)

    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
