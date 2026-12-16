"""CoreML FP16 export & Apple Silicon 42MP inference benchmark."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from openastroai.models import AstroDeconvNAFNet, AstroDenoiseNAFNet, AstroStarSepNet

from .manifest import compute_sha256
from .onnx_export import TASK_SPECS, load_model_from_checkpoint, wrap_for_export
from .tiling import TiledDenoiser


class _CoreMLDenoiseWrapper(nn.Module):
    def __init__(self, model: AstroDenoiseNAFNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.model.forward_tensor(image, cond)


def export_denoise_coreml(
    model: AstroDenoiseNAFNet,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    channels: int = 1,
    fp16: bool = True,
    compute_units: str = "ALL",
) -> Path:
    """Trace and convert ``AstroDenoiseNAFNet`` to CoreML ``.mlpackage``."""
    import coremltools as ct

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.eval().cpu().float()
    wrapper = _CoreMLDenoiseWrapper(model_cpu).eval()
    ex_img = torch.randn(1, channels, tile_size, tile_size, dtype=torch.float32)
    ex_cond = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    traced = torch.jit.trace(wrapper, (ex_img, ex_cond))

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)
    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="image", shape=(1, channels, tile_size, tile_size), dtype=np.float32),
            ct.TensorType(name="cond", shape=(1, 2), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="denoised", dtype=np.float32)],
        compute_precision=precision,
        compute_units=cu,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(str(out_path))
    return out_path


def benchmark_coreml_42mp(
    mlpackage_path: str | Path,
    *,
    width: int = 7952,
    height: int = 5304,
    tile_size: int = 512,
    overlap: int = 32,
    channels: int = 1,
    denoise_strength: float = 1.0,
    detail_preserve: float = 0.5,
    compute_units: str = "ALL",
) -> dict[str, Any]:
    """Benchmark CoreML FP16 tiled inference over a 42MP (7952x5304) image on Apple Silicon."""
    import coremltools as ct

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    mlmodel = ct.models.MLModel(str(mlpackage_path), compute_units=cu_map[compute_units.upper()])

    cond_dim = 2
    for inp in mlmodel.get_spec().description.input:
        if inp.name == "cond":
            shape = list(inp.type.multiArrayType.shape)
            if len(shape) >= 2 and int(shape[1]) > 0:
                cond_dim = int(shape[1])
            break
    cond_vals = [denoise_strength, detail_preserve] + ([0.0] * max(0, cond_dim - 2))
    cond = np.array([cond_vals[:cond_dim]], dtype=np.float32)
    dummy_tile = np.random.default_rng(0).uniform(0.01, 1.0, size=(1, channels, tile_size, tile_size)).astype(np.float32)
    # Warmup Neural Engine / GPU Metal shaders
    for _ in range(3):
        _ = mlmodel.predict({"image": dummy_tile, "cond": cond})

    def _run_tile(tile: np.ndarray) -> np.ndarray:
        out = mlmodel.predict({"image": tile, "cond": cond})
        return out["denoised"]

    tiled = TiledDenoiser(_run_tile, tile_size=tile_size, overlap=overlap)
    n_tiles = len(tiled._tile_starts(height)) * len(tiled._tile_starts(width))

    # Measure pure CoreML tile-execution loop & full tiled blend
    image = np.random.default_rng(1).uniform(0.01, 1.0, size=(1, channels, height, width)).astype(np.float32)

    t0 = time.perf_counter()
    for _ in range(n_tiles):
        _ = mlmodel.predict({"image": dummy_tile, "cond": cond})
    raw_predict_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    out_img = tiled.run(image)
    end_to_end_sec = time.perf_counter() - t1

    return {
        "mlpackage": str(mlpackage_path),
        "compute_units": compute_units,
        "resolution": f"{width}x{height}",
        "megapixels": round((width * height) / 1e6, 2),
        "tile_size": tile_size,
        "overlap": overlap,
        "n_tiles": n_tiles,
        "raw_coreml_sec": round(raw_predict_sec, 4),
        "end_to_end_tiled_sec": round(end_to_end_sec, 4),
        "output_shape": list(out_img.shape),
    }


def _convert_wrapper_to_coreml(
    task: str,
    model: nn.Module,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    fp16: bool = True,
    compute_units: str = "ALL",
) -> Path:
    import coremltools as ct

    task_norm = task.lower()
    if task_norm not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")
    if tile_size <= 0 or tile_size % 16 != 0:
        raise ValueError(f"tile_size must be a positive multiple of 16, got {tile_size}")

    spec = TASK_SPECS[task_norm]
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.eval().cpu().float()
    cfg = getattr(model_cpu, "config")
    in_channels = int(cfg.in_channels)
    psf_prior_channels = int(getattr(cfg, "psf_prior_channels", 0))
    cond_dim = int(getattr(cfg, "cond_in_dim", spec["cond_dim"])) if spec["cond_dim"] > 0 else 0
    default_cond = list(spec["default_cond"])
    if cond_dim > len(default_cond):
        default_cond.extend([0.0] * (cond_dim - len(default_cond)))
    wrapper = wrap_for_export(task_norm, model_cpu)

    ex_img = torch.randn(1, in_channels, tile_size, tile_size, dtype=torch.float32)
    input_names = list(spec["input_names"])
    output_names = list(spec["output_names"])
    ct_inputs = [
        ct.TensorType(name=input_names[0], shape=(1, in_channels, tile_size, tile_size), dtype=np.float32)
    ]

    if cond_dim > 0:
        ex_cond = torch.tensor([default_cond[:cond_dim]], dtype=torch.float32)
        ct_inputs.append(ct.TensorType(name=input_names[1], shape=(1, cond_dim), dtype=np.float32))
        if psf_prior_channels > 0:
            ex_psf = torch.zeros(1, psf_prior_channels, tile_size, tile_size, dtype=torch.float32)
            trace_args: tuple[torch.Tensor, ...] = (ex_img, ex_cond, ex_psf)
            ct_inputs.append(
                ct.TensorType(name="psf_map", shape=(1, psf_prior_channels, tile_size, tile_size), dtype=np.float32)
            )
        else:
            trace_args = (ex_img, ex_cond)
    else:
        trace_args = (ex_img,)

    traced = torch.jit.trace(wrapper, trace_args)
    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)
    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32

    mlmodel = ct.convert(
        traced,
        inputs=ct_inputs,
        outputs=[ct.TensorType(name=output_names[0], dtype=np.float32)],
        compute_precision=precision,
        compute_units=cu,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(str(out_path))
    return out_path


def export_starsep_coreml(
    model: AstroStarSepNet,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    fp16: bool = True,
    compute_units: str = "ALL",
) -> Path:
    """Trace and convert ``AstroStarSepNet`` to CoreML ``.mlpackage``."""
    return _convert_wrapper_to_coreml(
        "starsep",
        model,
        output_path,
        tile_size=tile_size,
        fp16=fp16,
        compute_units=compute_units,
    )


def export_deconv_coreml(
    model: AstroDeconvNAFNet,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    fp16: bool = True,
    compute_units: str = "ALL",
) -> Path:
    """Trace and convert ``AstroDeconvNAFNet`` to CoreML ``.mlpackage``."""
    return _convert_wrapper_to_coreml(
        "deconv",
        model,
        output_path,
        tile_size=tile_size,
        fp16=fp16,
        compute_units=compute_units,
    )


def export_coreml(
    task: str,
    model_or_checkpoint: nn.Module | str | Path,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    fp16: bool = True,
    compute_units: str = "ALL",
    verify: bool = True,
) -> dict[str, Any]:
    """Unified CoreML FP16/FP32 exporter with optional parity verification for all 3 tasks."""
    import coremltools as ct

    task_norm = task.lower()
    if task_norm not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")

    if isinstance(model_or_checkpoint, (str, Path)):
        model = load_model_from_checkpoint(task_norm, model_or_checkpoint, device="cpu")
    else:
        model = model_or_checkpoint.eval().cpu().float()

    out_path = _convert_wrapper_to_coreml(
        task_norm,
        model,
        output_path,
        tile_size=tile_size,
        fp16=fp16,
        compute_units=compute_units,
    )

    spec = TASK_SPECS[task_norm]
    cfg = getattr(model, "config")
    in_channels = int(cfg.in_channels)
    psf_prior_channels = int(getattr(cfg, "psf_prior_channels", 0))
    cond_dim = int(getattr(cfg, "cond_in_dim", spec["cond_dim"])) if spec["cond_dim"] > 0 else 0
    default_cond = list(spec["default_cond"])
    if cond_dim > len(default_cond):
        default_cond.extend([0.0] * (cond_dim - len(default_cond)))
    asinh_scale = float(cfg.asinh_scale)
    report: dict[str, Any] = {
        "task": task_norm,
        "architecture": spec["model_name"],
        "in_channels": in_channels,
        "psf_prior_channels": psf_prior_channels,
        "cond_dim": cond_dim,
        "mlpackage": str(out_path),
        "n_params": int(model.count_parameters()) if hasattr(model, "count_parameters") else None,
        "tile_size": tile_size,
        "precision": "fp16" if fp16 else "fp32",
        "sha256": compute_sha256(out_path),
    }

    if verify:
        cu_map = {
            "ALL": ct.ComputeUnit.ALL,
            "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
            "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
            "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
        }
        mlmodel = ct.models.MLModel(str(out_path), compute_units=cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL))
        wrapper = wrap_for_export(task_norm, model)

        rng = np.random.default_rng(7)
        sample_np = rng.uniform(0.02, 2.5, size=(1, in_channels, tile_size, tile_size)).astype(np.float32)
        input_names = list(spec["input_names"])
        output_name = spec["output_names"][0]
        feed: dict[str, np.ndarray] = {input_names[0]: sample_np}
        if cond_dim > 0:
            cond_np = np.array([default_cond[:cond_dim]], dtype=np.float32)
            feed[input_names[1]] = cond_np
            if psf_prior_channels > 0:
                psf_np = rng.uniform(-0.2, 0.5, size=(1, psf_prior_channels, tile_size, tile_size)).astype(np.float32)
                feed["psf_map"] = psf_np
                pt_args: tuple[torch.Tensor, ...] = (
                    torch.from_numpy(sample_np),
                    torch.from_numpy(cond_np),
                    torch.from_numpy(psf_np),
                )
            else:
                pt_args = (torch.from_numpy(sample_np), torch.from_numpy(cond_np))
        else:
            pt_args = (torch.from_numpy(sample_np),)

        with torch.no_grad():
            pt_out = wrapper(*pt_args).numpy()

        for _ in range(2):
            _ = mlmodel.predict(feed)
        t0 = time.perf_counter()
        cm_out = np.asarray(mlmodel.predict(feed)[output_name], dtype=np.float32)
        single_tile_ms = (time.perf_counter() - t0) * 1000.0

        asinh_mae = float(np.mean(np.abs(np.arcsinh(pt_out / asinh_scale) - np.arcsinh(cm_out / asinh_scale))))
        report.update(
            {
                "single_tile_ms": round(single_tile_ms, 2),
                "pytorch_vs_coreml_asinh_mae": round(asinh_mae, 6),
            }
        )

    return report
