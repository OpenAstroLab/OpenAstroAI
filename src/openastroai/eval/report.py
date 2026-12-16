"""Automated scientific validation report generator for Phase 1-4 gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
        {
            "phase": phase,
            "metric": metric,
            "value": value,
            "threshold": threshold,
            "passed": bool(passed),
        }
    )


def _rgb_entry_recovered(entry: dict[str, Any], *, min_recovery_pct: float = 90.0) -> tuple[bool, float]:
    """Return ``(ok, recovery_pct)`` rejecting zero-star / low-recovery survivor-bias outputs."""
    n_rgb = int(entry.get("n_rgb_stars", 0))
    if "rgb_star_recovery_pct" in entry:
        rec = float(entry["rgb_star_recovery_pct"])
    elif "n_eligible_stars" in entry:
        n_el = max(int(entry["n_eligible_stars"]), 1)
        rec = round(100.0 * n_rgb / n_el, 2)
    else:
        rec = 100.0 if n_rgb > 0 else 0.0
    return (n_rgb > 0 and rec >= min_recovery_pct), rec


def generate_scientific_report(
    reports_dir: str | Path,
    output_markdown: str | Path | None = None,
    output_json: str | Path | None = None,
    *,
    require_all_suites: bool = False,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate Phase 1-4, real-sky injection, and RGB evaluation reports and verify every gate.

    Parameters
    ----------
    require_all_suites:
        When ``True``, missing canonical report JSONs emit explicit ``FAIL`` checks instead of
        being skipped, preventing partial/stale directories from reporting ``all_passed=True``.
    manifest_path:
        Optional path to ``checkpoints/manifest.json``. When supplied, every sub-report's recorded
        model SHA-256 is cross-checked against the manifest's active artifact digests, failing
        immediately if any stale report from an older checkpoint is present.
    """
    rdir = Path(reports_dir)
    checks: list[dict[str, Any]] = []
    provenance_rows: list[tuple[str, str, str]] = []
    # (source_label, task, format_key, sha_or_none) for cross-report manifest verification
    sha_bindings: list[tuple[str, str, str, str | None]] = []

    p1_eval = _load_json_if_exists(rdir / "phase1_denoise_eval.json")
    p1_cm = _load_json_if_exists(rdir / "phase1_coreml_42mp.json")
    p2_eval = _load_json_if_exists(rdir / "phase2_starsep_eval.json")
    p2_cm = _load_json_if_exists(rdir / "phase2_coreml.json")
    p3_eval = _load_json_if_exists(rdir / "phase3_deconv_eval.json")
    p3_rgb_eval = _load_json_if_exists(rdir / "phase3_deconv_rgb_eval.json")
    p3_cm = _load_json_if_exists(rdir / "phase3_coreml.json")
    p4_exp = _load_json_if_exists(rdir / "phase4_export_summary.json")
    real_inj = _load_json_if_exists(rdir / "real_injection_validation.json")
    rgb_bench = _load_json_if_exists(rdir / "rgb_benchmark.json")

    if require_all_suites:
        required = (
            ("Phase 1 (Denoise)", "phase1_denoise_eval.json", p1_eval),
            ("Phase 1 (CoreML 42MP)", "phase1_coreml_42mp.json", p1_cm),
            ("Phase 2 (StarSep)", "phase2_starsep_eval.json", p2_eval),
            ("Phase 2 (CoreML)", "phase2_coreml.json", p2_cm),
            ("Phase 3 (Deconv)", "phase3_deconv_eval.json", p3_eval),
            ("Phase 3 (Deconv RGB)", "phase3_deconv_rgb_eval.json", p3_rgb_eval),
            ("Phase 3 (CoreML)", "phase3_coreml.json", p3_cm),
            ("Phase 4 (Export)", "phase4_export_summary.json", p4_exp),
            ("Real-Sky Injection", "real_injection_validation.json", real_inj),
            ("RGB Benchmark", "rgb_benchmark.json", rgb_bench),
        )
        for scope, fname, payload in required:
            if payload is None:
                _add_check(
                    checks,
                    phase=scope,
                    metric=f"report_present:{fname}",
                    value=False,
                    threshold="present",
                    passed=False,
                )

    if p1_eval is not None:
        p1_sha = p1_eval.get("checkpoint_sha256")
        if p1_sha:
            provenance_rows.append(("phase1_denoise_eval.json", str(p1_eval.get("device", "pytorch")), str(p1_sha)[:12]))
        sha_bindings.append(("phase1_denoise_eval.json", "denoise", "pytorch", str(p1_sha) if p1_sha else None))
        s = p1_eval["suite"]
        gain = float(s["psnr_gain_asinh_db"])
        bias = float(s["cal_median_signed_phot_bias_pct"])
        r2 = float(s["cal_phot_r2"])
        _add_check(checks, phase="Phase 1 (Denoise)", metric="psnr_gain_asinh_db", value=gain, threshold=">= 2.5 dB", passed=gain >= 2.5)
        _add_check(checks, phase="Phase 1 (Denoise)", metric="cal_median_signed_phot_bias_pct", value=bias, threshold="|bias| < 1.0%", passed=abs(bias) < 1.0)
        _add_check(checks, phase="Phase 1 (Denoise)", metric="cal_phot_r2", value=r2, threshold=">= 0.99", passed=r2 >= 0.99)

    if p1_cm is not None:
        p1_cm_sha = p1_cm.get("sha256")
        if p1_cm_sha:
            provenance_rows.append(("phase1_coreml_42mp.json", "coreml_fp16", str(p1_cm_sha)[:12]))
        sha_bindings.append(("phase1_coreml_42mp.json", "denoise", "coreml", str(p1_cm_sha) if p1_cm_sha else None))
        sec = float(p1_cm["end_to_end_tiled_sec"])
        mae = float(p1_cm["pytorch_vs_coreml_asinh_mae"])
        _add_check(checks, phase="Phase 1 (CoreML 42MP)", metric="end_to_end_tiled_sec", value=sec, threshold="<= 10.0 s", passed=sec <= 10.0)
        _add_check(checks, phase="Phase 1 (CoreML 42MP)", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)

    if p2_eval is not None:
        p2_sha = p2_eval.get("checkpoint_sha256")
        if p2_sha:
            provenance_rows.append(("phase2_starsep_eval.json", str(p2_eval.get("device", "pytorch")), str(p2_sha)[:12]))
        sha_bindings.append(("phase2_starsep_eval.json", "starsep", "pytorch", str(p2_sha) if p2_sha else None))
        s = p2_eval["suite"]
        t = p2_eval["tiling_60mp"]
        faint = float(s["faint_star_recall_pct"])
        gal_loss = float(s["galaxy_core_false_removal_pct"])
        rev = float(s["max_reversible_residual"])
        seam = float(t["seam_mean_abs_err"])
        _add_check(checks, phase="Phase 2 (StarSep)", metric="faint_star_recall_pct", value=faint, threshold=">= 97.0%", passed=faint >= 97.0)
        _add_check(checks, phase="Phase 2 (StarSep)", metric="galaxy_core_false_removal_pct", value=gal_loss, threshold="< 1.0%", passed=gal_loss < 1.0)
        _add_check(checks, phase="Phase 2 (StarSep)", metric="max_reversible_residual", value=rev, threshold="< 1e-5", passed=rev < 1e-5)
        _add_check(checks, phase="Phase 2 (StarSep 60MP)", metric="seam_mean_abs_err", value=seam, threshold="< 1e-4", passed=seam < 1e-4)

    if p2_cm is not None:
        p2_cm_sha = p2_cm.get("sha256")
        if p2_cm_sha:
            provenance_rows.append(("phase2_coreml.json", "coreml_fp16", str(p2_cm_sha)[:12]))
        sha_bindings.append(("phase2_coreml.json", "starsep", "coreml", str(p2_cm_sha) if p2_cm_sha else None))
        mae = float(p2_cm["pytorch_vs_coreml_asinh_mae"])
        _add_check(checks, phase="Phase 2 (CoreML)", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)

    if p3_eval is not None:
        p3_sha = p3_eval.get("checkpoint_sha256")
        if p3_sha:
            provenance_rows.append(("phase3_deconv_eval.json", str(p3_eval.get("device", "pytorch")), str(p3_sha)[:12]))
        sha_bindings.append(("phase3_deconv_eval.json", "deconv", "pytorch", str(p3_sha) if p3_sha else None))
        s = p3_eval["suite"]
        c = p3_eval["corner_coma"]
        t = p3_eval.get("tiling_60mp")
        c_deconv = float(c["corner_ell_deconv_median"])
        c_corr = float(c["corner_ell_correct_only_median"])
        fwhm = float(s["fwhm_shrinkage_pct"])
        false_star = float(s["false_star_rate_pct"])
        gal_r = float(s["galaxy_ellipticity_pearson_r"])
        _add_check(checks, phase="Phase 3 (Deconv)", metric="corner_ell_deconv_median", value=c_deconv, threshold="< 0.15", passed=c_deconv < 0.15)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="corner_ell_correct_only_median", value=c_corr, threshold="< 0.15", passed=c_corr < 0.15)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="fwhm_shrinkage_pct", value=fwhm, threshold=">= 35.0%", passed=fwhm >= 35.0)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="false_star_rate_pct", value=false_star, threshold="< 0.2%", passed=false_star < 0.2)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="galaxy_ellipticity_pearson_r", value=gal_r, threshold=">= 0.96", passed=gal_r >= 0.96)
        if t is not None:
            seam = float(t["seam_mean_abs_err"])
            _add_check(checks, phase="Phase 3 (Deconv 60MP)", metric="seam_mean_abs_err", value=seam, threshold="< 1e-4", passed=seam < 1e-4)

    if p3_rgb_eval is not None:
        p3_rgb_sha = p3_rgb_eval.get("checkpoint_sha256")
        if p3_rgb_sha:
            provenance_rows.append(("phase3_deconv_rgb_eval.json", str(p3_rgb_eval.get("device", "pytorch")), str(p3_rgb_sha)[:12]))
        sha_bindings.append(("phase3_deconv_rgb_eval.json", "deconv_rgb", "pytorch", str(p3_rgb_sha) if p3_rgb_sha else None))
        s = p3_rgb_eval["suite"]
        c = p3_rgb_eval["corner_coma"]
        fwhm = float(s["fwhm_shrinkage_pct"])
        gal_r = float(s["galaxy_ellipticity_pearson_r"])
        false_star = float(s["false_star_rate_pct"])
        c_deconv = float(c["corner_ell_deconv_median"])
        _add_check(checks, phase="Phase 3 (Deconv RGB+PSF)", metric="fwhm_shrinkage_pct", value=fwhm, threshold=">= 35.0%", passed=fwhm >= 35.0)
        _add_check(checks, phase="Phase 3 (Deconv RGB+PSF)", metric="galaxy_ellipticity_pearson_r", value=gal_r, threshold=">= 0.96", passed=gal_r >= 0.96)
        _add_check(checks, phase="Phase 3 (Deconv RGB+PSF)", metric="corner_ell_deconv_median", value=c_deconv, threshold="< 0.20", passed=c_deconv < 0.20)
        _add_check(checks, phase="Phase 3 (Deconv RGB+PSF)", metric="false_star_rate_pct", value=false_star, threshold="< 5.0% (RGB monitor)", passed=false_star < 5.0)

    if p3_cm is not None:
        p3_cm_sha = p3_cm.get("sha256")
        if p3_cm_sha:
            provenance_rows.append(("phase3_coreml.json", "coreml_fp16", str(p3_cm_sha)[:12]))
        sha_bindings.append(("phase3_coreml.json", "deconv", "coreml", str(p3_cm_sha) if p3_cm_sha else None))
        mae = float(p3_cm["pytorch_vs_coreml_asinh_mae"])
        _add_check(checks, phase="Phase 3 (CoreML)", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)

    if p4_exp is not None:
        onnx_entries = p4_exp.get("onnx", {})
        if isinstance(onnx_entries, list):
            onnx_iter = [(str(item.get("task", idx)), item) for idx, item in enumerate(onnx_entries)]
        else:
            onnx_iter = list(onnx_entries.items())
        for task_name, entry in onnx_iter:
            if "sha256" in entry:
                provenance_rows.append((f"onnx:{task_name}", "onnx", str(entry["sha256"])[:12]))
                sha_bindings.append((f"phase4:onnx:{task_name}", task_name, "onnx", str(entry["sha256"])))
            chk_ok = bool(entry.get("onnx_checker_passed", False))
            _add_check(
                checks,
                phase=f"Phase 4 (ONNX {task_name})",
                metric="onnx_checker_passed",
                value=chk_ok,
                threshold="True",
                passed=chk_ok,
            )
            if "pytorch_vs_onnx_asinh_mae" in entry:
                mae = float(entry["pytorch_vs_onnx_asinh_mae"])
                _add_check(
                    checks,
                    phase=f"Phase 4 (ONNX {task_name})",
                    metric="pytorch_vs_onnx_asinh_mae",
                    value=mae,
                    threshold="< 1e-4",
                    passed=mae < 1e-4,
                )
        cm_entries = p4_exp.get("coreml", {})
        if isinstance(cm_entries, dict):
            for task_name, entry in cm_entries.items():
                if "sha256" in entry:
                    provenance_rows.append((f"coreml:{task_name}", "coreml_fp16", str(entry["sha256"])[:12]))
                    sha_bindings.append((f"phase4:coreml:{task_name}", task_name, "coreml", str(entry["sha256"])))
                if "pytorch_vs_coreml_asinh_mae" in entry:
                    mae = float(entry["pytorch_vs_coreml_asinh_mae"])
                    _add_check(
                        checks,
                        phase=f"Phase 4 (CoreML {task_name})",
                        metric="pytorch_vs_coreml_asinh_mae",
                        value=mae,
                        threshold="< 1e-2",
                        passed=mae < 1e-2,
                    )

    if real_inj is not None:
        backend_ri = str(real_inj.get("backend", "unknown"))
        fmt_ri = "coreml" if "coreml" in backend_ri else ("onnx" if "onnx" in backend_ri else "pytorch")
        for tk, digest in sorted(real_inj.get("model_sha256", {}).items()):
            provenance_rows.append((f"real_inj:{tk}", backend_ri, str(digest)[:12]))
            sha_bindings.append((f"real_inj:{tk}", tk, fmt_ri, str(digest)))
        inj_sum = real_inj.get("injection", {}).get("summary", {})
        if inj_sum:
            den_bias = float(inj_sum["denoise_signed_flux_bias_pct"])
            sep_rec = float(inj_sum["starsep_injected_recall_pct"])
            sep_crater = float(inj_sum["starsep_neg_crater_frac_gt_1sigma"])
            dec_bias = float(inj_sum["deconv_signed_flux_bias_pct"])
            dec_drift = float(inj_sum["deconv_centroid_drift_px"])
            _add_check(checks, phase="Real-Sky Injection (Denoise)", metric="denoise_signed_flux_bias_pct", value=den_bias, threshold="|bias| < 1.0%", passed=abs(den_bias) < 1.0)
            _add_check(checks, phase="Real-Sky Injection (StarSep)", metric="starsep_injected_recall_pct", value=sep_rec, threshold=">= 78.0%", passed=sep_rec >= 78.0)
            _add_check(checks, phase="Real-Sky Injection (StarSep)", metric="starsep_neg_crater_frac_gt_1sigma", value=sep_crater, threshold="<= 0.05", passed=sep_crater <= 0.05)
            _add_check(checks, phase="Real-Sky Injection (Deconv)", metric="deconv_signed_flux_bias_pct", value=dec_bias, threshold="|bias| < 2.0%", passed=abs(dec_bias) < 2.0)
            _add_check(checks, phase="Real-Sky Injection (Deconv)", metric="deconv_centroid_drift_px", value=dec_drift, threshold="<= 0.10 px", passed=dec_drift <= 0.10)

    if rgb_bench is not None:
        backend_rgb = str(rgb_bench.get("backend", "unknown"))
        fmt_rgb = "coreml" if "coreml" in backend_rgb else ("onnx" if "onnx" in backend_rgb else "pytorch")
        for tk, digest in sorted(rgb_bench.get("model_sha256", {}).items()):
            provenance_rows.append((f"rgb_bench:{tk}", backend_rgb, str(digest)[:12]))
            sha_bindings.append((f"rgb_bench:{tk}", tk, fmt_rgb, str(digest)))
        m51 = rgb_bench.get("m51_true_zrg_no_adc", {})
        if "deconv_mono_linked" in m51:
            dm = m51["deconv_mono_linked"]
            rec_ok, rec_pct = _rgb_entry_recovered(dm)
            col = float(dm["median_abs_color_err_mag"])
            drf = float(dm["median_interchannel_centroid_drift_px"])
            _add_check(checks, phase="RGB Default (Deconv Mono linked)", metric="m51_rgb_star_recovery_pct", value=rec_pct, threshold=">= 90.0%", passed=rec_ok)
            _add_check(checks, phase="RGB Default (Deconv Mono linked)", metric="m51_median_abs_color_err_mag", value=col, threshold="<= 0.030 mag", passed=rec_ok and col <= 0.030)
            _add_check(checks, phase="RGB Default (Deconv Mono linked)", metric="m51_interchannel_centroid_drift_px", value=drf, threshold="<= 0.050 px", passed=rec_ok and drf <= 0.050)
        if "starsep_mono_indep" in m51:
            sm = m51["starsep_mono_indep"]
            rec_ok, rec_pct = _rgb_entry_recovered(sm)
            col = float(sm["median_abs_color_err_mag"])
            has_cr = "mean_neg_crater_gt_1s" in sm
            cr_val: float | str = float(sm["mean_neg_crater_gt_1s"]) if has_cr else "MISSING"
            _add_check(checks, phase="RGB Default (StarSep Mono indep)", metric="m51_rgb_star_recovery_pct", value=rec_pct, threshold=">= 90.0%", passed=rec_ok)
            _add_check(checks, phase="RGB Default (StarSep Mono indep)", metric="m51_median_abs_color_err_mag", value=col, threshold="<= 0.120 mag", passed=rec_ok and col <= 0.120)
            _add_check(checks, phase="RGB Default (StarSep Mono indep)", metric="m51_mean_neg_crater_gt_1s", value=cr_val, threshold="<= 0.020", passed=rec_ok and has_cr and float(cr_val) <= 0.020)
        if "deconv_rgb_psf_linked" in m51:
            dr = m51["deconv_rgb_psf_linked"]
            rec_ok, rec_pct = _rgb_entry_recovered(dr)
            col = float(dr["median_abs_color_err_mag"])
            drf = float(dr["median_interchannel_centroid_drift_px"])
            _add_check(checks, phase="RGB Native (Deconv RGB+PSF linked)", metric="m51_rgb_star_recovery_pct", value=rec_pct, threshold=">= 90.0%", passed=rec_ok)
            _add_check(checks, phase="RGB Native (Deconv RGB+PSF linked)", metric="m51_median_abs_color_err_mag", value=col, threshold="<= 0.035 mag", passed=rec_ok and col <= 0.035)
            _add_check(checks, phase="RGB Native (Deconv RGB+PSF linked)", metric="m51_interchannel_centroid_drift_px", value=drf, threshold="<= 0.020 px", passed=rec_ok and drf <= 0.020)
        if "starsep_rgb_linked" in m51:
            sr = m51["starsep_rgb_linked"]
            rec_ok, rec_pct = _rgb_entry_recovered(sr)
            col = float(sr["median_abs_color_err_mag"])
            drf = float(sr["median_interchannel_centroid_drift_px"])
            has_cr = "mean_neg_crater_gt_1s" in sr
            cr_val = float(sr["mean_neg_crater_gt_1s"]) if has_cr else "MISSING"
            _add_check(checks, phase="RGB Native (StarSep RGB linked)", metric="m51_rgb_star_recovery_pct", value=rec_pct, threshold=">= 90.0%", passed=rec_ok)
            _add_check(checks, phase="RGB Native (StarSep RGB linked)", metric="m51_median_abs_color_err_mag", value=col, threshold="<= 0.100 mag", passed=rec_ok and col <= 0.100)
            _add_check(checks, phase="RGB Native (StarSep RGB linked)", metric="m51_interchannel_centroid_drift_px", value=drf, threshold="<= 0.055 px (v2.2 target <=0.035)", passed=rec_ok and drf <= 0.055)
            _add_check(checks, phase="RGB Native (StarSep RGB linked)", metric="m51_mean_neg_crater_gt_1s", value=cr_val, threshold="<= 0.010", passed=rec_ok and has_cr and float(cr_val) <= 0.010)

    if manifest_path is not None:
        m_path = Path(manifest_path)
        manifest = _load_json_if_exists(m_path)
        if manifest is None:
            _add_check(
                checks,
                phase="Provenance (Manifest)",
                metric="manifest_present",
                value=False,
                threshold="present",
                passed=False,
            )
        else:
            models_meta = manifest.get("models", {})
            for src_label, task_key, fmt_key, got_sha in sha_bindings:
                expected_sha = (
                    models_meta.get(task_key, {}).get("artifacts", {}).get(fmt_key, {}).get("sha256")
                )
                if not expected_sha:
                    _add_check(
                        checks,
                        phase="Provenance (SHA Match)",
                        metric=f"{src_label}",
                        value="MANIFEST_SHA_MISSING",
                        threshold=f"manifest[{task_key}.{fmt_key}].sha256 present",
                        passed=False,
                    )
                    continue
                if got_sha is None:
                    _add_check(
                        checks,
                        phase="Provenance (SHA Match)",
                        metric=f"{src_label}",
                        value="MISSING",
                        threshold=f"== {str(expected_sha)[:12]}",
                        passed=False,
                    )
                else:
                    matched = str(got_sha).lower() == str(expected_sha).lower()
                    _add_check(
                        checks,
                        phase="Provenance (SHA Match)",
                        metric=f"{src_label}",
                        value=str(got_sha)[:12],
                        threshold=f"== {str(expected_sha)[:12]}",
                        passed=matched,
                    )

    all_passed = bool(checks) and all(c["passed"] for c in checks)
    summary: dict[str, Any] = {
        "reports_dir": str(rdir),
        "require_all_suites": bool(require_all_suites),
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "all_passed": all_passed,
        "checks": checks,
        "provenance": [
            {"source": s, "backend": b, "sha256_prefix": h} for s, b, h in provenance_rows
        ],
    }

    lines = [
        "# OpenAstroAI Scientific Validation Report",
        "",
        f"- **Summary**: `{summary['n_passed']} / {summary['n_checks']}` gates passed — **{'PASS' if all_passed else 'FAIL'}**",
        f"- **Reports Directory**: `{rdir}`",
        f"- **Strict Suite Completeness**: `{bool(require_all_suites)}`",
        "",
        "| Phase / Scope | Gate Metric | Measured | Threshold | Status |",
        "| --- | --- | ---: | --- | :---: |",
    ]
    for item in checks:
        val_str = f"`{item['value']}`"
        status_str = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| {item['phase']} | `{item['metric']}` | {val_str} | {item['threshold']} | {status_str} |"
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
    markdown = "\n".join(lines)
    summary["markdown"] = markdown

    if output_markdown is not None:
        out_md = Path(output_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown, encoding="utf-8")

    if output_json is not None:
        out_js = Path(output_json)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in summary.items() if k != "markdown"}
        out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return summary
