"""Unified PyTorch checkpoint loader and standardized ONNX exporter."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)

TASK_SPECS: dict[str, dict[str, Any]] = {
    "denoise": {
        "model_name": "AstroDenoiseNAFNet",
        "input_names": ("image", "cond"),
        "output_names": ("denoised",),
        "cond_dim": 2,
        "default_cond": (1.0, 0.65),
        "default_tiling": {"tile_size": 512, "overlap": 32, "guard_margin": 0},
        "coreml_tiling": {"tile_size": 512, "overlap": 32, "guard_margin": 0},
    },
    "starsep": {
        "model_name": "AstroStarSepNet",
        "input_names": ("image",),
        "output_names": ("starless",),
        "cond_dim": 0,
        "default_cond": (),
        "default_tiling": {"tile_size": 512, "overlap": 96, "guard_margin": 0},
        "coreml_tiling": {"tile_size": 512, "overlap": 96, "guard_margin": 0},
    },
    "deconv": {
        "model_name": "AstroDeconvNAFNet",
        "input_names": ("image", "cond_vec"),
        "output_names": ("deconvolved",),
        "cond_dim": 3,
        "default_cond": (1.0, 0.85, 0.65),
        "default_tiling": {"tile_size": 640, "overlap": 256, "guard_margin": 96},
        "coreml_tiling": {"tile_size": 512, "overlap": 160, "guard_margin": 48},
    },
    "starsep_rgb": {
        "model_name": "AstroStarSepRGB",
        "base_task": "starsep",
        "input_names": ("image",),
        "output_names": ("starless",),
        "cond_dim": 0,
        "default_cond": (),
        "default_tiling": {"tile_size": 512, "overlap": 96, "guard_margin": 0},
        "coreml_tiling": {"tile_size": 512, "overlap": 96, "guard_margin": 0},
    },
    "deconv_rgb": {
        "model_name": "AstroDeconvRGB",
        "base_task": "deconv",
        "input_names": ("image", "cond_vec"),
        "output_names": ("deconvolved",),
        "cond_dim": 3,
        "default_cond": (1.0, 0.85, 0.65),
        "default_tiling": {"tile_size": 640, "overlap": 256, "guard_margin": 96},
        "coreml_tiling": {"tile_size": 512, "overlap": 160, "guard_margin": 48},
    },
}


class _DenoiseExportWrapper(nn.Module):
    def __init__(self, model: AstroDenoiseNAFNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.model.forward_tensor(image, cond)


class _StarSepExportWrapper(nn.Module):
    def __init__(self, model: AstroStarSepNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model.forward_starless(image)


class _DeconvExportWrapper(nn.Module):
    def __init__(self, model: AstroDeconvNAFNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        return self.model.forward_tensor(image, cond_vec)


class _DeconvPSFExportWrapper(nn.Module):
    def __init__(self, model: AstroDeconvNAFNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, cond_vec: torch.Tensor, psf_map: torch.Tensor) -> torch.Tensor:
        return self.model.forward_tensor(image, cond_vec, psf_map=psf_map)


def wrap_for_export(task: str, model: nn.Module) -> nn.Module:
    """Wrap a trained OpenAstroAI model into a pure tensor-I/O ``nn.Module``."""
    task_norm = task.lower()
    base = TASK_SPECS.get(task_norm, {}).get("base_task", task_norm)
    if base == "denoise":
        return _DenoiseExportWrapper(model).eval()  # type: ignore[arg-type]
    if base == "starsep":
        return _StarSepExportWrapper(model).eval()  # type: ignore[arg-type]
    if base == "deconv":
        if int(getattr(model, "psf_prior_channels", 0)) > 0:
            return _DeconvPSFExportWrapper(model).eval()  # type: ignore[arg-type]
        return _DeconvExportWrapper(model).eval()  # type: ignore[arg-type]
    raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")


def load_model_from_checkpoint(
    task: str,
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load an OpenAstroAI checkpoint (``denoise``, ``starsep``, ``deconv``, or RGB variants) onto ``device``."""
    task_norm = task.lower()
    if task_norm not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")
    base = TASK_SPECS[task_norm].get("base_task", task_norm)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    for key in ("enc_blk_nums", "dec_blk_nums", "dec_starless_blk_nums", "dec_mask_blk_nums"):
        if key in cfg_dict and not isinstance(cfg_dict[key], tuple):
            cfg_dict[key] = tuple(cfg_dict[key])

    if base == "denoise":
        model: nn.Module = AstroDenoiseNAFNet(AstroDenoiseConfig(**cfg_dict))
    elif base == "starsep":
        model = AstroStarSepNet(AstroStarSepConfig(**cfg_dict))
    else:
        model = AstroDeconvNAFNet(AstroDeconvConfig(**cfg_dict))

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_onnx(
    task: str,
    model_or_checkpoint: nn.Module | str | Path,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    opset_version: int = 17,
    dynamic_spatial: bool = True,
    verify: bool = True,
) -> dict[str, Any]:
    """Export ``denoise``, ``starsep``, or ``deconv`` to a self-contained FP32 ONNX graph."""
    import onnx

    task_norm = task.lower()
    if task_norm not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")
    if tile_size <= 0 or tile_size % 16 != 0:
        raise ValueError(f"tile_size must be a positive multiple of 16, got {tile_size}")

    spec = TASK_SPECS[task_norm]
    if isinstance(model_or_checkpoint, (str, Path)):
        model = load_model_from_checkpoint(task_norm, model_or_checkpoint, device="cpu")
    else:
        model = model_or_checkpoint.eval().cpu().float()

    cfg = getattr(model, "config")
    in_channels = int(cfg.in_channels)
    psf_prior_channels = int(getattr(cfg, "psf_prior_channels", 0))
    cond_dim = int(getattr(cfg, "cond_in_dim", spec["cond_dim"])) if spec["cond_dim"] > 0 else 0
    default_cond = list(spec["default_cond"])
    if cond_dim > len(default_cond):
        default_cond.extend([0.0] * (cond_dim - len(default_cond)))
    asinh_scale = float(cfg.asinh_scale)
    wrapper = wrap_for_export(task_norm, model)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ex_img = torch.randn(1, in_channels, tile_size, tile_size, dtype=torch.float32)
    input_names = list(spec["input_names"])
    if psf_prior_channels > 0:
        input_names.append("psf_map")
    output_names = list(spec["output_names"])
    spatial_axes = {0: "batch", 2: "height", 3: "width"} if dynamic_spatial else {0: "batch"}
    dynamic_axes: dict[str, dict[int, str]] = {
        input_names[0]: spatial_axes,
        output_names[0]: spatial_axes,
    }

    if cond_dim > 0:
        ex_cond = torch.tensor([default_cond[:cond_dim]], dtype=torch.float32)
        dynamic_axes[input_names[1]] = {0: "batch"}
        if psf_prior_channels > 0:
            ex_psf = torch.zeros(1, psf_prior_channels, tile_size, tile_size, dtype=torch.float32)
            example_args: tuple[torch.Tensor, ...] = (ex_img, ex_cond, ex_psf)
            dynamic_axes["psf_map"] = spatial_axes
        else:
            example_args = (ex_img, ex_cond)
    else:
        example_args = (ex_img,)

    torch.onnx.export(
        wrapper,
        example_args,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        dynamo=False,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
    )

    onnx.checker.check_model(str(out_path))

    size_bytes = out_path.stat().st_size
    report: dict[str, Any] = {
        "task": task_norm,
        "architecture": spec["model_name"],
        "in_channels": in_channels,
        "psf_prior_channels": psf_prior_channels,
        "cond_dim": cond_dim,
        "onnx_path": str(out_path),
        "n_params": int(model.count_parameters()) if hasattr(model, "count_parameters") else None,
        "opset_version": opset_version,
        "dynamic_spatial": dynamic_spatial,
        "tile_size": tile_size,
        "file_size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "sha256": _sha256_file(out_path),
        "onnx_checker_passed": True,
    }

    if verify:
        try:
            import onnxruntime as ort
        except ImportError:
            report["onnxruntime_verified"] = False
            return report

        rng = np.random.default_rng(7)
        sample_np = rng.uniform(0.02, 2.5, size=(1, in_channels, tile_size, tile_size)).astype(np.float32)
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

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        _ = sess.run(output_names, feed)
        t0 = time.perf_counter()
        ort_out = np.asarray(sess.run(output_names, feed)[0], dtype=np.float32)
        single_tile_ms = (time.perf_counter() - t0) * 1000.0

        asinh_mae = float(np.mean(np.abs(np.arcsinh(pt_out / asinh_scale) - np.arcsinh(ort_out / asinh_scale))))
        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

        report.update(
            {
                "onnxruntime_verified": True,
                "single_tile_cpu_ms": round(single_tile_ms, 2),
                "pytorch_vs_onnx_asinh_mae": float(f"{asinh_mae:.3e}"),
                "pytorch_vs_onnx_max_abs_diff": float(f"{max_abs_diff:.3e}"),
            }
        )

    return report
