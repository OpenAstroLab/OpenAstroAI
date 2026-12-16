"""Command-line interface for OpenAstroAI inference, export, and validation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .eval import generate_scientific_report
from .export import TASK_SPECS, build_release_manifest, export_coreml, export_onnx
from .export.manifest import _CANONICAL_FILES
from .runtime import AstroPipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openastroai",
        description="OpenAstroAI: open-source astrophotography restoration CLI & artifact tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # denoise
    p_den = sub.add_parser("denoise", help="Run Asinh-domain FiLM-NAFNet denoising on FITS/TIFF/NPY.")
    p_den.add_argument("input", type=str, help="Input image path (.fits/.fit/.fts/.npy/.tif)")
    p_den.add_argument("-o", "--output", required=True, type=str, help="Output denoised image path")
    p_den.add_argument("--model", required=True, type=str, help="Path to .mlpackage, .onnx, or .pt model")
    p_den.add_argument("--backend", default="auto", choices=("auto", "pytorch", "onnx", "coreml"))
    p_den.add_argument("--device", default="auto", type=str)
    p_den.add_argument("--strength", type=float, default=1.0)
    p_den.add_argument("--detail", type=float, default=0.65)
    p_den.add_argument(
        "--structured-denoise",
        type=float,
        default=0.0,
        help="Optional aesthetic CMOS banding/mottle suppression [0, 1] (non-photometric; keep 0.0 for science)",
    )
    p_den.add_argument("--normalize", default="auto", choices=("auto", "none"))
    p_den.add_argument("--domain-mode", default="auto", choices=("auto", "linear", "stretched"))
    p_den.add_argument("--nan-policy", default="preserve", choices=("preserve", "fill"))
    p_den.add_argument("--rgb-mode", default="linked", choices=("independent", "linked"))
    p_den.add_argument("--tile-size", type=int, default=None)
    p_den.add_argument("--overlap", type=int, default=None)

    # starsep
    p_sep = sub.add_parser("starsep", help="Separate stars and starless background with exact reversibility.")
    p_sep.add_argument("input", type=str, help="Input image path (.fits/.fit/.fts/.npy/.tif)")
    p_sep.add_argument("--starless", required=True, type=str, help="Output starless image path")
    p_sep.add_argument("--stars", required=True, type=str, help="Output stars residual image path")
    p_sep.add_argument("--model", required=True, type=str, help="Path to .mlpackage, .onnx, or .pt model")
    p_sep.add_argument("--backend", default="auto", choices=("auto", "pytorch", "onnx", "coreml"))
    p_sep.add_argument("--device", default="auto", type=str)
    p_sep.add_argument("--normalize", default="auto", choices=("auto", "none"))
    p_sep.add_argument("--domain-mode", default="auto", choices=("auto", "linear", "stretched"))
    p_sep.add_argument("--nan-policy", default="preserve", choices=("preserve", "fill"))
    p_sep.add_argument("--rgb-mode", default="independent", choices=("independent", "linked"))
    p_sep.add_argument("--tile-size", type=int, default=None)
    p_sep.add_argument("--overlap", type=int, default=None)

    # deconv
    p_dec = sub.add_parser("deconv", help="Run spatially adaptive PSF deconvolution.")
    p_dec.add_argument("input", type=str, help="Input image path (.fits/.fit/.fts/.npy/.tif)")
    p_dec.add_argument("-o", "--output", required=True, type=str, help="Output deconvolved image path")
    p_dec.add_argument("--model", required=True, type=str, help="Path to .mlpackage, .onnx, or .pt model")
    p_dec.add_argument("--backend", default="auto", choices=("auto", "pytorch", "onnx", "coreml"))
    p_dec.add_argument("--device", default="auto", type=str)
    p_dec.add_argument("--correct", type=float, default=1.0)
    p_dec.add_argument("--sharpen-stars", type=float, default=0.85)
    p_dec.add_argument("--sharpen-nonstellar", type=float, default=0.65)
    p_dec.add_argument("--correct-only", action="store_true")
    p_dec.add_argument("--normalize", default="auto", choices=("auto", "none"))
    p_dec.add_argument("--domain-mode", default="auto", choices=("auto", "linear", "stretched"))
    p_dec.add_argument("--nan-policy", default="preserve", choices=("preserve", "fill"))
    p_dec.add_argument("--rgb-mode", default="linked", choices=("independent", "linked"))
    p_dec.add_argument("--tile-size", type=int, default=None)
    p_dec.add_argument("--overlap", type=int, default=None)
    p_dec.add_argument("--guard-margin", type=int, default=None)

    # export
    p_exp = sub.add_parser("export", help="Export PyTorch checkpoints to ONNX / CoreML and build SHA-256 manifest.")
    p_exp.add_argument(
        "--task",
        default="all",
        choices=("denoise", "starsep", "deconv", "starsep_rgb", "deconv_rgb", "all"),
    )
    p_exp.add_argument("--checkpoints-dir", default="checkpoints", type=str)
    p_exp.add_argument("--out-dir", default="checkpoints", type=str)
    p_exp.add_argument("--checkpoint", default=None, type=str, help="Explicit checkpoint path for single-task export")
    p_exp.add_argument("--format", default="all", choices=("onnx", "coreml", "all"))
    p_exp.add_argument("--tile-size", type=int, default=512)
    p_exp.add_argument("--opset", type=int, default=17)
    p_exp.add_argument("--no-dynamic-spatial", action="store_true")
    p_exp.add_argument("--manifest", default=None, type=str, help="Optional output manifest.json path")
    p_exp.add_argument("--release-base-url", default=None, type=str, help="Optional GitHub Releases base URL")
    p_exp.add_argument("--report", default=None, type=str, help="Optional phase4 export JSON report path")

    # report
    p_rep = sub.add_parser("report", help="Generate Markdown/JSON scientific validation report from saved metrics.")
    p_rep.add_argument("--reports-dir", default="reports", type=str)
    p_rep.add_argument("--output", default="reports/SCIENTIFIC_VALIDATION_REPORT.md", type=str)
    p_rep.add_argument("--json-output", default=None, type=str)
    p_rep.add_argument("--manifest", default=None, type=str, help="Optional checkpoints/manifest.json to verify cross-report SHA-256 provenance")
    p_rep.add_argument("--strict", action="store_true", help="Fail if any canonical validation report JSON is missing or SHA-mismatched")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``openastroai`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "denoise":
        pipe = AstroPipeline(denoise_model=args.model, backend=args.backend, device=args.device)
        pipe.denoise(
            args.input,
            strength=args.strength,
            detail_preserve=args.detail,
            structured_denoise=args.structured_denoise,
            output_path=args.output,
            tile_size=args.tile_size,
            overlap=args.overlap,
            normalize=args.normalize,
            nan_policy=args.nan_policy,
            domain_mode=args.domain_mode,
            rgb_mode=args.rgb_mode,
        )
        runner = pipe.get_runner("denoise")
        payload: dict[str, Any] = {
            "command": "denoise",
            "input": args.input,
            "output": args.output,
            "backend": runner.backend,
            "model": runner.model_name,
            "model_sha256": runner.model_sha256[:12],
            "domain_mode": args.domain_mode,
            "nan_policy": args.nan_policy,
            "rgb_mode": args.rgb_mode,
        }
        if runner.last_effective_cond is not None:
            payload["effective_cond"] = list(runner.last_effective_cond)
        if runner.last_guardrails:
            payload["guardrails"] = list(runner.last_guardrails)
        cli_warnings: list[str] = []
        if runner.last_domain_check is not None and runner.last_domain_check.warnings:
            cli_warnings.extend(runner.last_domain_check.warnings)
        if args.structured_denoise > 0.0 and runner.cond_dim >= 3:
            cli_warnings.append(
                "structured_denoise > 0 is an aesthetic CMOS suppression mode and is NOT photometrically calibrated."
            )
        if cli_warnings:
            payload["warnings"] = cli_warnings
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "starsep":
        pipe = AstroPipeline(starsep_model=args.model, backend=args.backend, device=args.device)
        pipe.starsep(
            args.input,
            starless_path=args.starless,
            stars_path=args.stars,
            tile_size=args.tile_size,
            overlap=args.overlap,
            normalize=args.normalize,
            nan_policy=args.nan_policy,
            domain_mode=args.domain_mode,
            rgb_mode=args.rgb_mode,
        )
        runner = pipe.get_runner("starsep")
        payload = {
            "command": "starsep",
            "input": args.input,
            "starless": args.starless,
            "stars": args.stars,
            "backend": runner.backend,
            "model": runner.model_name,
            "model_sha256": runner.model_sha256[:12],
            "domain_mode": args.domain_mode,
            "nan_policy": args.nan_policy,
            "rgb_mode": args.rgb_mode,
        }
        if runner.last_effective_cond is not None:
            payload["effective_cond"] = list(runner.last_effective_cond)
        if runner.last_guardrails:
            payload["guardrails"] = list(runner.last_guardrails)
        if runner.last_domain_check is not None and runner.last_domain_check.warnings:
            payload["warnings"] = list(runner.last_domain_check.warnings)
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "deconv":
        pipe = AstroPipeline(deconv_model=args.model, backend=args.backend, device=args.device)
        pipe.deconv(
            args.input,
            correct_strength=args.correct,
            sharpen_stars=args.sharpen_stars,
            sharpen_nonstellar=args.sharpen_nonstellar,
            correct_only=args.correct_only,
            output_path=args.output,
            tile_size=args.tile_size,
            overlap=args.overlap,
            guard_margin=args.guard_margin,
            normalize=args.normalize,
            nan_policy=args.nan_policy,
            domain_mode=args.domain_mode,
            rgb_mode=args.rgb_mode,
        )
        runner = pipe.get_runner("deconv")
        payload = {
            "command": "deconv",
            "input": args.input,
            "output": args.output,
            "backend": runner.backend,
            "model": runner.model_name,
            "model_sha256": runner.model_sha256[:12],
            "domain_mode": args.domain_mode,
            "nan_policy": args.nan_policy,
            "rgb_mode": args.rgb_mode,
        }
        if runner.last_effective_cond is not None:
            payload["effective_cond"] = list(runner.last_effective_cond)
        if runner.last_psf_field is not None:
            payload["psf_stars"] = int(runner.last_psf_field.n_stars_used)
            payload["psf_fwhm_px"] = round(float(runner.last_psf_field.median_fwhm_px), 3)
        if runner.last_guardrails:
            payload["guardrails"] = list(runner.last_guardrails)
        if runner.last_domain_check is not None and runner.last_domain_check.warnings:
            payload["warnings"] = list(runner.last_domain_check.warnings)
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "export":
        tasks = ["denoise", "starsep", "deconv"] if args.task == "all" else [args.task]
        if args.task == "all":
            ckpt_dir_probe = Path(args.checkpoints_dir)
            for opt_task in ("starsep_rgb", "deconv_rgb"):
                if (ckpt_dir_probe / _CANONICAL_FILES[opt_task]["pytorch"]).exists():
                    tasks.append(opt_task)
        if args.checkpoint is not None and len(tasks) > 1:
            parser.error("--checkpoint can only be used with a single --task (not 'all')")

        ckpt_dir = Path(args.checkpoints_dir)
        out_dir = Path(args.out_dir)
        summary: dict[str, Any] = {"onnx": {}, "coreml": {}}

        for task in tasks:
            ckpt_path = Path(args.checkpoint) if args.checkpoint is not None else (ckpt_dir / _CANONICAL_FILES[task]["pytorch"])
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found for task {task!r}: {ckpt_path}")

            if args.format in ("onnx", "all"):
                onnx_out = out_dir / _CANONICAL_FILES[task]["onnx"]
                summary["onnx"][task] = export_onnx(
                    task,
                    ckpt_path,
                    onnx_out,
                    tile_size=args.tile_size,
                    opset_version=args.opset,
                    dynamic_spatial=not args.no_dynamic_spatial,
                    verify=True,
                )

            if args.format in ("coreml", "all"):
                cm_out = out_dir / _CANONICAL_FILES[task]["coreml"]
                summary["coreml"][task] = export_coreml(
                    task,
                    ckpt_path,
                    cm_out,
                    tile_size=args.tile_size,
                    fp16=True,
                    verify=True,
                )

        if args.manifest is not None:
            manifest = build_release_manifest(
                out_dir,
                output_path=args.manifest,
                release_base_url=args.release_base_url,
            )
            summary["manifest_path"] = args.manifest
            summary["manifest_models"] = sorted(manifest["models"])

        if args.report is not None:
            rep_p = Path(args.report)
            rep_p.parent.mkdir(parents=True, exist_ok=True)
            rep_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "report":
        res = generate_scientific_report(
            args.reports_dir,
            output_markdown=args.output,
            output_json=args.json_output,
            require_all_suites=bool(args.strict),
            manifest_path=args.manifest,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "markdown"}, indent=2))
        return 0 if res["all_passed"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
