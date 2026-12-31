"""Automated scientific validation report generator for Phase 1-4 gates."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class _ScalarGate:
    phase: str
    metric: str
    path: tuple[str, ...]
    op: str  # ">=", "<=", "<", "abs<"
    limit: float
    threshold: str
    optional: bool = False


@dataclass(frozen=True)
class _SuiteSpec:
    scope: str
    filename: str
    task: str
    fmt: str
    sha_key: str
    backend_override: str | None
    gates: tuple[_ScalarGate, ...]


# Declarative gate specifications for single-file Phase 1-3 reports.
_SCALAR_SUITES: tuple[_SuiteSpec, ...] = (
    _SuiteSpec(
        scope="Phase 1 (Denoise)",
        filename="phase1_denoise_eval.json",
        task="denoise",
        fmt="pytorch",
        sha_key="checkpoint_sha256",
        backend_override=None,
        gates=(
            _ScalarGate("Phase 1 (Denoise)", "psnr_gain_asinh_db", ("suite", "psnr_gain_asinh_db"), ">=", 2.5, ">= 2.5 dB"),
            _ScalarGate("Phase 1 (Denoise)", "cal_median_signed_phot_bias_pct", ("suite", "cal_median_signed_phot_bias_pct"), "abs<", 1.0, "|bias| < 1.0%"),
            _ScalarGate("Phase 1 (Denoise)", "cal_phot_r2", ("suite", "cal_phot_r2"), ">=", 0.99, ">= 0.99"),
        ),
    ),
    _SuiteSpec(
        scope="Phase 1 (CoreML 42MP)",
        filename="phase1_coreml_42mp.json",
        task="denoise",
        fmt="coreml",
        sha_key="sha256",
        backend_override="coreml_fp16",
        gates=(
            _ScalarGate("Phase 1 (CoreML 42MP)", "end_to_end_tiled_sec", ("end_to_end_tiled_sec",), "<=", 10.0, "<= 10.0 s"),
            _ScalarGate("Phase 1 (CoreML 42MP)", "pytorch_vs_coreml_asinh_mae", ("pytorch_vs_coreml_asinh_mae",), "<", 1e-2, "< 1e-2"),
        ),
    ),
    _SuiteSpec(
        scope="Phase 2 (StarSep)",
        filename="phase2_starsep_eval.json",
        task="starsep",
        fmt="pytorch",
        sha_key="checkpoint_sha256",
        backend_override=None,
        gates=(
            _ScalarGate("Phase 2 (StarSep)", "faint_star_recall_pct", ("suite", "faint_star_recall_pct"), ">=", 97.0, ">= 97.0%"),
            _ScalarGate("Phase 2 (StarSep)", "galaxy_core_false_removal_pct", ("suite", "galaxy_core_false_removal_pct"), "<", 1.0, "< 1.0%"),
            _ScalarGate("Phase 2 (StarSep)", "max_reversible_residual", ("suite", "max_reversible_residual"), "<", 1e-5, "< 1e-5"),
            _ScalarGate("Phase 2 (StarSep 60MP)", "seam_mean_abs_err", ("tiling_60mp", "seam_mean_abs_err"), "<", 1e-4, "< 1e-4"),
        ),
    ),
    _SuiteSpec(
        scope="Phase 2 (CoreML)",
        filename="phase2_coreml.json",
        task="starsep",
        fmt="coreml",
        sha_key="sha256",
        backend_override="coreml_fp16",
        gates=(
            _ScalarGate("Phase 2 (CoreML)", "pytorch_vs_coreml_asinh_mae", ("pytorch_vs_coreml_asinh_mae",), "<", 1e-2, "< 1e-2"),
        ),
    ),
    _SuiteSpec(
        scope="Phase 3 (Deconv)",
        filename="phase3_deconv_eval.json",
        task="deconv",
        fmt="pytorch",
        sha_key="checkpoint_sha256",
        backend_override=None,
        gates=(
            _ScalarGate("Phase 3 (Deconv)", "corner_ell_deconv_median", ("corner_coma", "corner_ell_deconv_median"), "<", 0.15, "< 0.15"),
            _ScalarGate("Phase 3 (Deconv)", "corner_ell_correct_only_median", ("corner_coma", "corner_ell_correct_only_median"), "<", 0.15, "< 0.15"),
            _ScalarGate("Phase 3 (Deconv)", "fwhm_shrinkage_pct", ("suite", "fwhm_shrinkage_pct"), ">=", 35.0, ">= 35.0%"),
            _ScalarGate("Phase 3 (Deconv)", "false_star_rate_pct", ("suite", "false_star_rate_pct"), "<", 0.2, "< 0.2%"),
            _ScalarGate("Phase 3 (Deconv)", "galaxy_ellipticity_pearson_r", ("suite", "galaxy_ellipticity_pearson_r"), ">=", 0.96, ">= 0.96"),
            _ScalarGate("Phase 3 (Deconv 60MP)", "seam_mean_abs_err", ("tiling_60mp", "seam_mean_abs_err"), "<", 1e-4, "< 1e-4", optional=True),
        ),
    ),
    _SuiteSpec(
        scope="Phase 3 (Deconv RGB)",
        filename="phase3_deconv_rgb_eval.json",
        task="deconv_rgb",
        fmt="pytorch",
        sha_key="checkpoint_sha256",
        backend_override=None,
        gates=(
            _ScalarGate("Phase 3 (Deconv RGB+PSF)", "fwhm_shrinkage_pct", ("suite", "fwhm_shrinkage_pct"), ">=", 35.0, ">= 35.0%"),
            _ScalarGate("Phase 3 (Deconv RGB+PSF)", "galaxy_ellipticity_pearson_r", ("suite", "galaxy_ellipticity_pearson_r"), ">=", 0.96, ">= 0.96"),
            _ScalarGate("Phase 3 (Deconv RGB+PSF)", "corner_ell_deconv_median", ("corner_coma", "corner_ell_deconv_median"), "<", 0.20, "< 0.20"),
            _ScalarGate("Phase 3 (Deconv RGB+PSF)", "false_star_rate_pct", ("suite", "false_star_rate_pct"), "<", 5.0, "< 5.0% (RGB monitor)"),
        ),
    ),
    _SuiteSpec(
        scope="Phase 3 (CoreML)",
        filename="phase3_coreml.json",
        task="deconv",
        fmt="coreml",
        sha_key="sha256",
        backend_override="coreml_fp16",
        gates=(
            _ScalarGate("Phase 3 (CoreML)", "pytorch_vs_coreml_asinh_mae", ("pytorch_vs_coreml_asinh_mae",), "<", 1e-2, "< 1e-2"),
        ),
    ),
)

_REAL_INJECTION_GATES: tuple[_ScalarGate, ...] = (
    _ScalarGate("Real-Sky Injection (Denoise)", "denoise_signed_flux_bias_pct", ("denoise_signed_flux_bias_pct",), "abs<", 1.0, "|bias| < 1.0%"),
    _ScalarGate("Real-Sky Injection (StarSep)", "starsep_injected_recall_pct", ("starsep_injected_recall_pct",), ">=", 78.0, ">= 78.0%"),
    _ScalarGate("Real-Sky Injection (StarSep)", "starsep_neg_crater_frac_gt_1sigma", ("starsep_neg_crater_frac_gt_1sigma",), "<=", 0.05, "<= 0.05"),
    _ScalarGate("Real-Sky Injection (Deconv)", "deconv_signed_flux_bias_pct", ("deconv_signed_flux_bias_pct",), "abs<", 2.0, "|bias| < 2.0%"),
    _ScalarGate("Real-Sky Injection (Deconv)", "deconv_centroid_drift_px", ("deconv_centroid_drift_px",), "<=", 0.10, "<= 0.10 px"),
)

# (entry_key, phase_label, max_color_mag, drift_spec_or_none, crater_spec_or_none)
_RGB_BENCH_SPECS: tuple[tuple[str, str, float, tuple[float, str] | None, tuple[float, str] | None], ...] = (
    ("deconv_mono_linked", "RGB Default (Deconv Mono linked)", 0.030, (0.050, "<= 0.050 px"), None),
    ("starsep_mono_indep", "RGB Default (StarSep Mono indep)", 0.120, None, (0.020, "<= 0.020")),
    ("deconv_rgb_psf_linked", "RGB Native (Deconv RGB+PSF linked)", 0.035, (0.020, "<= 0.020 px"), None),
    ("starsep_rgb_linked", "RGB Native (StarSep RGB linked)", 0.100, (0.055, "<= 0.055 px (v2.2 target <=0.035)"), (0.010, "<= 0.010")),
)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _add_check(
    checks: list[dict[str, Any]],
    *,
    phase: str,
    metric: str,
    value: float | bool | str,
    threshold: str,
    passed: bool,
) -> None:
    checks.append(
        {"phase": phase, "metric": metric, "value": value, "threshold": threshold, "passed": bool(passed)}
    )


def _eval_op(value: float, op: str, limit: float) -> bool:
    if op == ">=":
        return value >= limit
    if op == "<=":
        return value <= limit
    if op == "<":
        return value < limit
    if op == "abs<":
        return abs(value) < limit
    raise ValueError(f"Unsupported gate operator {op!r}")


def _extract_nested(payload: dict[str, Any], path: tuple[str, ...]) -> tuple[bool, Any]:
    cur: Any = payload
    for key in path:
        if not isinstance(cur, dict) or key not in cur or cur[key] is None:
            return False, None
        cur = cur[key]
    return True, cur


def _eval_scalar_gates(checks: list[dict[str, Any]], payload: dict[str, Any], gates: tuple[_ScalarGate, ...]) -> None:
    for gate in gates:
        found, raw = _extract_nested(payload, gate.path)
        if not found:
            if gate.optional:
                continue
            raise KeyError(".".join(gate.path))
        val = float(raw)
        _add_check(
            checks,
            phase=gate.phase,
            metric=gate.metric,
            value=val,
            threshold=gate.threshold,
            passed=_eval_op(val, gate.op, gate.limit),
        )


def _rgb_entry_recovered(entry: dict[str, Any], *, min_recovery_pct: float = 90.0) -> tuple[bool, float]:
    """Return ``(ok, recovery_pct)`` rejecting zero-star / low-recovery survivor-bias outputs."""
    n_rgb = int(entry.get("n_rgb_stars", 0))
    if "rgb_star_recovery_pct" in entry:
        rec = float(entry["rgb_star_recovery_pct"])
    elif "n_eligible_stars" in entry:
        rec = round(100.0 * n_rgb / max(int(entry["n_eligible_stars"]), 1), 2)
    else:
        rec = 100.0 if n_rgb > 0 else 0.0
    return (n_rgb > 0 and rec >= min_recovery_pct), rec


def _infer_format_from_backend(backend: str) -> str:
    return "coreml" if "coreml" in backend else ("onnx" if "onnx" in backend else "pytorch")


def _evaluate_phase4_export(
    p4_exp: dict[str, Any],
    checks: list[dict[str, Any]],
    provenance_rows: list[tuple[str, str, str]],
    sha_bindings: list[tuple[str, str, str, str | None]],
) -> None:
    onnx_entries = p4_exp.get("onnx", {})
    onnx_iter = (
        [(str(item.get("task", idx)), item) for idx, item in enumerate(onnx_entries)]
        if isinstance(onnx_entries, list)
        else list(onnx_entries.items())
    )
    for task_name, entry in onnx_iter:
        if "sha256" in entry:
            provenance_rows.append((f"onnx:{task_name}", "onnx", str(entry["sha256"])[:12]))
            sha_bindings.append((f"phase4:onnx:{task_name}", task_name, "onnx", str(entry["sha256"])))
        chk_ok = bool(entry.get("onnx_checker_passed", False))
        _add_check(checks, phase=f"Phase 4 (ONNX {task_name})", metric="onnx_checker_passed", value=chk_ok, threshold="True", passed=chk_ok)
        if "pytorch_vs_onnx_asinh_mae" in entry:
            mae = float(entry["pytorch_vs_onnx_asinh_mae"])
            _add_check(checks, phase=f"Phase 4 (ONNX {task_name})", metric="pytorch_vs_onnx_asinh_mae", value=mae, threshold="< 1e-4", passed=mae < 1e-4)

    cm_entries = p4_exp.get("coreml", {})
    if isinstance(cm_entries, dict):
        for task_name, entry in cm_entries.items():
            if "sha256" in entry:
                provenance_rows.append((f"coreml:{task_name}", "coreml_fp16", str(entry["sha256"])[:12]))
                sha_bindings.append((f"phase4:coreml:{task_name}", task_name, "coreml", str(entry["sha256"])))
            if "pytorch_vs_coreml_asinh_mae" in entry:
                mae = float(entry["pytorch_vs_coreml_asinh_mae"])
                _add_check(checks, phase=f"Phase 4 (CoreML {task_name})", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)


def _evaluate_rgb_benchmark(
    rgb_bench: dict[str, Any],
    checks: list[dict[str, Any]],
    provenance_rows: list[tuple[str, str, str]],
    sha_bindings: list[tuple[str, str, str, str | None]],
) -> None:
    backend_rgb = str(rgb_bench.get("backend", "unknown"))
    fmt_rgb = _infer_format_from_backend(backend_rgb)
    for tk, digest in sorted(rgb_bench.get("model_sha256", {}).items()):
        provenance_rows.append((f"rgb_bench:{tk}", backend_rgb, str(digest)[:12]))
        sha_bindings.append((f"rgb_bench:{tk}", tk, fmt_rgb, str(digest)))

    m51 = rgb_bench.get("m51_true_zrg_no_adc", {})
    for key, phase_label, max_col, drift_spec, crater_spec in _RGB_BENCH_SPECS:
        if key not in m51:
            continue
        entry = m51[key]
        rec_ok, rec_pct = _rgb_entry_recovered(entry)
        col = float(entry["median_abs_color_err_mag"])
        _add_check(checks, phase=phase_label, metric="m51_rgb_star_recovery_pct", value=rec_pct, threshold=">= 90.0%", passed=rec_ok)
        _add_check(checks, phase=phase_label, metric="m51_median_abs_color_err_mag", value=col, threshold=f"<= {max_col:.3f} mag", passed=rec_ok and col <= max_col)
        if drift_spec is not None:
            max_drf, drf_label = drift_spec
            drf = float(entry["median_interchannel_centroid_drift_px"])
            _add_check(checks, phase=phase_label, metric="m51_interchannel_centroid_drift_px", value=drf, threshold=drf_label, passed=rec_ok and drf <= max_drf)
        if crater_spec is not None:
            max_cr, cr_label = crater_spec
            has_cr = "mean_neg_crater_gt_1s" in entry
            cr_val: float | str = float(entry["mean_neg_crater_gt_1s"]) if has_cr else "MISSING"
            _add_check(checks, phase=phase_label, metric="m51_mean_neg_crater_gt_1s", value=cr_val, threshold=cr_label, passed=rec_ok and has_cr and float(cr_val) <= max_cr)


def _verify_manifest_shas(
    manifest_path: Path,
    sha_bindings: list[tuple[str, str, str, str | None]],
    checks: list[dict[str, Any]],
) -> None:
    manifest = _load_json_if_exists(manifest_path)
    if manifest is None:
        _add_check(checks, phase="Provenance (Manifest)", metric="manifest_present", value=False, threshold="present", passed=False)
        return
    models_meta = manifest.get("models", {})
    for src_label, task_key, fmt_key, got_sha in sha_bindings:
        expected_sha = models_meta.get(task_key, {}).get("artifacts", {}).get(fmt_key, {}).get("sha256")
        if not expected_sha:
            _add_check(checks, phase="Provenance (SHA Match)", metric=src_label, value="MANIFEST_SHA_MISSING", threshold=f"manifest[{task_key}.{fmt_key}].sha256 present", passed=False)
        elif got_sha is None:
            _add_check(checks, phase="Provenance (SHA Match)", metric=src_label, value="MISSING", threshold=f"== {str(expected_sha)[:12]}", passed=False)
        else:
            _add_check(
                checks,
                phase="Provenance (SHA Match)",
                metric=src_label,
                value=str(got_sha)[:12],
                threshold=f"== {str(expected_sha)[:12]}",
                passed=str(got_sha).lower() == str(expected_sha).lower(),
            )


def _render_markdown(
    rdir: Path,
    require_all_suites: bool,
    summary: dict[str, Any],
    checks: list[dict[str, Any]],
    provenance_rows: list[tuple[str, str, str]],
) -> str:
    lines = [
        "# OpenAstroAI Scientific Validation Report",
        "",
        f"- **Summary**: `{summary['n_passed']} / {summary['n_checks']}` gates passed — **{'PASS' if summary['all_passed'] else 'FAIL'}**",
        f"- **Reports Directory**: `{rdir}`",
        f"- **Strict Suite Completeness**: `{bool(require_all_suites)}`",
        "",
        "| Phase / Scope | Gate Metric | Measured | Threshold | Status |",
        "| --- | --- | ---: | --- | :---: |",
    ]
    for item in checks:
        lines.append(
            f"| {item['phase']} | `{item['metric']}` | `{item['value']}` | {item['threshold']} | {'PASS' if item['passed'] else 'FAIL'} |"
        )
    if provenance_rows:
        lines.extend(
            [
                "",
                "## Artifact Provenance (Model SHA-256 & Backend)",
                "",
                "| Source | Backend | SHA-256 (12-hex) |",
                "| --- | --- | --- |",
            ]
        )
        for src, bkd, sha in provenance_rows:
            lines.append(f"| `{src}` | `{bkd}` | `{sha}` |")
    lines.append("")
    return "\n".join(lines)


def generate_scientific_report(
    reports_dir: str | Path,
    output_markdown: str | Path | None = None,
    output_json: str | Path | None = None,
    *,
    require_all_suites: bool = False,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate Phase 1-4, real-sky injection, and RGB evaluation reports and verify every gate."""
    rdir = Path(reports_dir)
    checks: list[dict[str, Any]] = []
    provenance_rows: list[tuple[str, str, str]] = []
    sha_bindings: list[tuple[str, str, str, str | None]] = []

    scalar_payloads = [(spec, _load_json_if_exists(rdir / spec.filename)) for spec in _SCALAR_SUITES]
    p4_exp = _load_json_if_exists(rdir / "phase4_export_summary.json")
    real_inj = _load_json_if_exists(rdir / "real_injection_validation.json")
    rgb_bench = _load_json_if_exists(rdir / "rgb_benchmark.json")

    if require_all_suites:
        required = [(s.scope, s.filename, p) for s, p in scalar_payloads] + [
            ("Phase 4 (Export)", "phase4_export_summary.json", p4_exp),
            ("Real-Sky Injection", "real_injection_validation.json", real_inj),
            ("RGB Benchmark", "rgb_benchmark.json", rgb_bench),
        ]
        for scope, fname, payload in required:
            if payload is None:
                _add_check(checks, phase=scope, metric=f"report_present:{fname}", value=False, threshold="present", passed=False)

    for spec, payload in scalar_payloads:
        if payload is None:
            continue
        sha = payload.get(spec.sha_key)
        if sha:
            backend = spec.backend_override or str(payload.get("device", "pytorch"))
            provenance_rows.append((spec.filename, backend, str(sha)[:12]))
        sha_bindings.append((spec.filename, spec.task, spec.fmt, str(sha) if sha else None))
        _eval_scalar_gates(checks, payload, spec.gates)

    if p4_exp is not None:
        _evaluate_phase4_export(p4_exp, checks, provenance_rows, sha_bindings)

    if real_inj is not None:
        backend_ri = str(real_inj.get("backend", "unknown"))
        fmt_ri = _infer_format_from_backend(backend_ri)
        for tk, digest in sorted(real_inj.get("model_sha256", {}).items()):
            provenance_rows.append((f"real_inj:{tk}", backend_ri, str(digest)[:12]))
            sha_bindings.append((f"real_inj:{tk}", tk, fmt_ri, str(digest)))
        inj_sum = real_inj.get("injection", {}).get("summary", {})
        if inj_sum:
            _eval_scalar_gates(checks, inj_sum, _REAL_INJECTION_GATES)

    if rgb_bench is not None:
        _evaluate_rgb_benchmark(rgb_bench, checks, provenance_rows, sha_bindings)

    if manifest_path is not None:
        _verify_manifest_shas(Path(manifest_path), sha_bindings, checks)

    all_passed = bool(checks) and all(c["passed"] for c in checks)
    summary: dict[str, Any] = {
        "reports_dir": str(rdir),
        "require_all_suites": bool(require_all_suites),
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "all_passed": all_passed,
        "checks": checks,
        "provenance": [{"source": s, "backend": b, "sha256_prefix": h} for s, b, h in provenance_rows],
    }
    markdown = _render_markdown(rdir, require_all_suites, summary, checks, provenance_rows)
    summary["markdown"] = markdown

    if output_markdown is not None:
        out_md = Path(output_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown, encoding="utf-8")

    if output_json is not None:
        out_js = Path(output_json)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        out_js.write_text(json.dumps({k: v for k, v in summary.items() if k != "markdown"}, indent=2), encoding="utf-8")

    return summary
