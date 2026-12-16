"""Local-first artifact SHA-256 manifest builder (zero external platform lock-in)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

from .onnx_export import TASK_SPECS

_CANONICAL_FILES: dict[str, dict[str, str]] = {
    "denoise": {
        "pytorch": "denoise_nafnet_phase1.pt",
        "onnx": "AstroDenoiseNAFNet_fp32.onnx",
        "coreml": "AstroDenoiseNAFNet_fp16.mlpackage",
    },
    "starsep": {
        "pytorch": "starsep_nafnet_phase2.pt",
        "onnx": "AstroStarSepNet_fp32.onnx",
        "coreml": "AstroStarSepNet_fp16.mlpackage",
    },
    "deconv": {
        "pytorch": "deconv_nafnet_phase3.pt",
        "onnx": "AstroDeconvNAFNet_fp32.onnx",
        "coreml": "AstroDeconvNAFNet_fp16.mlpackage",
    },
    "starsep_rgb": {
        "pytorch": "starsep_rgb_v2.pt",
        "onnx": "AstroStarSepRGB_fp32.onnx",
        "coreml": "AstroStarSepRGB_fp16.mlpackage",
    },
    "deconv_rgb": {
        "pytorch": "deconv_rgb_psf_v2.pt",
        "onnx": "AstroDeconvRGB_fp32.onnx",
        "coreml": "AstroDeconvRGB_fp16.mlpackage",
    },
}


def compute_sha256(path: str | Path) -> str:
    """Compute deterministic SHA-256 hex digest for a file or `.mlpackage` directory bundle."""
    target = Path(path)
    hasher = hashlib.sha256()
    if target.is_file():
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    if target.is_dir():
        files = sorted(p for p in target.rglob("*") if p.is_file())
        for fp in files:
            rel = fp.relative_to(target).as_posix().encode("utf-8")
            hasher.update(rel)
            hasher.update(b"\0")
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
        return hasher.hexdigest()
    raise FileNotFoundError(f"Artifact path does not exist: {target}")


def _bundle_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def _find_task_artifact(artifacts_dir: Path, task: str, fmt: str) -> Path | None:
    canonical = artifacts_dir / _CANONICAL_FILES[task][fmt]
    if canonical.exists():
        return canonical

    if task in ("starsep_rgb", "deconv_rgb"):
        return None
    ext_map = {"pytorch": ".pt", "onnx": ".onnx", "coreml": ".mlpackage"}
    suffix = ext_map[fmt]
    candidates = sorted(
        p for p in artifacts_dir.iterdir()
        if p.name.lower().endswith(suffix) and task in p.name.lower()
    )
    return candidates[0] if candidates else None


def _inspect_artifact_signature(artifact: Path, fmt: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Inspect real PyTorch/ONNX/CoreML artifact metadata to report verified inputs & channel counts."""
    base_inputs = list(spec["input_names"])
    in_channels = int(spec.get("in_channels", 1))
    psf_prior_channels = 0
    cond_dim = int(spec.get("cond_dim", 0))
    cond_name = base_inputs[1] if cond_dim > 0 and len(base_inputs) > 1 else None
    inputs = list(base_inputs)

    if fmt == "pytorch":
        import torch

        ckpt = torch.load(artifact, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        if isinstance(cfg, dict):
            in_channels = int(cfg.get("in_channels", in_channels))
            psf_prior_channels = int(cfg.get("psf_prior_channels", 0))
            if cond_dim > 0 and "cond_in_dim" in cfg:
                cond_dim = int(cfg["cond_in_dim"])
            if psf_prior_channels > 0 and "psf_map" not in inputs:
                inputs.append("psf_map")
    elif fmt == "onnx" and importlib.util.find_spec("onnx") is not None:
        import onnx

        model_proto = onnx.load(str(artifact), load_external_data=False)
        inputs = [inp.name for inp in model_proto.graph.input]
        img_name = base_inputs[0]
        for inp in model_proto.graph.input:
            dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            if inp.name == img_name and len(dims) >= 2 and dims[1] > 0:
                in_channels = int(dims[1])
            elif inp.name == "psf_map" and len(dims) >= 2 and dims[1] > 0:
                psf_prior_channels = int(dims[1])
            elif cond_name is not None and inp.name == cond_name and len(dims) >= 2 and dims[1] > 0:
                cond_dim = int(dims[1])
    elif fmt == "coreml" and (artifact / "Manifest.json").exists() and importlib.util.find_spec("coremltools") is not None:
        import coremltools as ct

        mlmodel = ct.models.MLModel(str(artifact), skip_model_load=True)
        spec_proto = mlmodel.get_spec()
        inputs = [inp.name for inp in spec_proto.description.input]
        img_name = base_inputs[0]
        for inp in spec_proto.description.input:
            if inp.type.HasField("multiArrayType"):
                shape = list(inp.type.multiArrayType.shape)
                if inp.name == img_name and len(shape) >= 2 and int(shape[1]) > 0:
                    in_channels = int(shape[1])
                elif inp.name == "psf_map" and len(shape) >= 2 and int(shape[1]) > 0:
                    psf_prior_channels = int(shape[1])
                elif cond_name is not None and inp.name == cond_name and len(shape) >= 2 and int(shape[1]) > 0:
                    cond_dim = int(shape[1])

    return {
        "inputs": inputs,
        "in_channels": in_channels,
        "psf_prior_channels": psf_prior_channels,
        "cond_dim": cond_dim,
    }


def build_release_manifest(
    artifacts_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    version: str = "3.0.0",
    release_base_url: str | None = None,
) -> dict[str, Any]:
    """Build a SHA-256 verified local (or GitHub Releases) artifact manifest."""
    root = Path(artifacts_dir)
    if not root.exists():
        raise FileNotFoundError(f"Artifacts directory not found: {root}")

    models_manifest: dict[str, Any] = {}
    for task, spec in TASK_SPECS.items():
        formats: dict[str, Any] = {}
        observed_sigs: list[tuple[str, dict[str, Any]]] = []
        for fmt in ("pytorch", "onnx", "coreml"):
            artifact = _find_task_artifact(root, task, fmt)
            if artifact is None:
                continue
            size_bytes = _bundle_size_bytes(artifact)
            precision = "fp16" if fmt == "coreml" else "fp32"
            sig = _inspect_artifact_signature(artifact, fmt, spec)
            observed_sigs.append((fmt, sig))
            entry: dict[str, Any] = {
                "path": artifact.name,
                "format": fmt,
                "precision": precision,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
                "sha256": compute_sha256(artifact),
                "inputs": list(sig["inputs"]),
                "in_channels": int(sig["in_channels"]),
                "psf_prior_channels": int(sig["psf_prior_channels"]),
                "recommended_tiling": dict(
                    spec["coreml_tiling"] if fmt == "coreml" else spec["default_tiling"]
                ),
            }
            if release_base_url:
                base = release_base_url.rstrip("/")
                entry["url"] = f"{base}/{artifact.name}"
            formats[fmt] = entry

        if formats:
            ref_fmt, ref_sig = observed_sigs[0]
            for other_fmt, other_sig in observed_sigs[1:]:
                if other_sig != ref_sig:
                    raise ValueError(
                        f"Signature mismatch for task {task!r}: {ref_fmt} has {ref_sig}, "
                        f"but {other_fmt} has {other_sig}"
                    )
            models_manifest[task] = {
                "architecture": spec["model_name"],
                "inputs": list(ref_sig["inputs"]),
                "outputs": list(spec["output_names"]),
                "in_channels": int(ref_sig["in_channels"]),
                "psf_prior_channels": int(ref_sig["psf_prior_channels"]),
                "cond_dim": int(ref_sig["cond_dim"]),
                "multiple_of": 16,
                "domain": "linear_32bit_float_asinh",
                "artifacts": formats,
            }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "engine": "OpenAstroAI",
        "version": version,
        "distribution": "github_releases" if release_base_url else "local",
        "artifacts_dir": str(root),
        "models": models_manifest,
    }
    if release_base_url:
        manifest["release_base_url"] = release_base_url.rstrip("/")

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
