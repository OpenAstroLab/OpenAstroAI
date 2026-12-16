#!/usr/bin/env python3
"""Export Phase 3 AstroDeconvNAFNet to CoreML FP16 and verify Apple Silicon parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn

from openastroai.models import AstroDeconvConfig, AstroDeconvNAFNet


class _CoreMLDeconvWrapper(nn.Module):
    def __init__(self, model: AstroDeconvNAFNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        return self.model.forward_tensor(image, cond_vec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark CoreML FP16 Deconv.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--output", type=str, default="checkpoints/AstroDeconvNAFNet_fp16.mlpackage")
    parser.add_argument("--report", type=str, default="reports/phase3_coreml.json")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    for key in ("enc_blk_nums", "dec_blk_nums"):
        cfg_dict[key] = tuple(cfg_dict[key])
    cfg = AstroDeconvConfig(**cfg_dict)

    model = AstroDeconvNAFNet(cfg).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    wrapper = _CoreMLDeconvWrapper(model).eval()
    ex_img = torch.randn(1, cfg.in_channels, args.tile_size, args.tile_size, dtype=torch.float32)
    ex_cond = torch.tensor([[1.0, 0.85, 0.65]], dtype=torch.float32)
    traced = torch.jit.trace(wrapper, (ex_img, ex_cond))

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="image", shape=(1, cfg.in_channels, args.tile_size, args.tile_size), dtype=np.float32),
            ct.TensorType(name="cond_vec", shape=(1, 3), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="deconvolved", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS14,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))

    rng = np.random.default_rng(11)
    sample = rng.uniform(0.02, 2.5, size=(1, cfg.in_channels, args.tile_size, args.tile_size)).astype(np.float32)
    cond_np = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
    with torch.no_grad():
        pt_out = model.forward_tensor(torch.from_numpy(sample), torch.from_numpy(cond_np)).numpy()

    for _ in range(3):
        _ = mlmodel.predict({"image": sample, "cond_vec": cond_np})

    t0 = time.perf_counter()
    cm_out = mlmodel.predict({"image": sample, "cond_vec": cond_np})["deconvolved"]
    single_tile_ms = (time.perf_counter() - t0) * 1000.0

    asinh_mae = float(np.mean(np.abs(np.arcsinh(pt_out / cfg.asinh_scale) - np.arcsinh(cm_out / cfg.asinh_scale))))

    report = {
        "mlpackage": str(out_path),
        "n_params": model.count_parameters(),
        "tile_size": args.tile_size,
        "single_tile_ms": round(single_tile_ms, 2),
        "pytorch_vs_coreml_asinh_mae": round(asinh_mae, 6),
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
