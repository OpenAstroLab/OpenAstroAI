"""Regression tests for OpenAstroAI v2.1.1 validation & integration hardening (P0-A through P0-G)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import (
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    generate_scientific_report,
)
from openastroai.export import build_release_manifest, export_onnx
from openastroai.io import read_fits, write_fits
from openastroai.models import AstroDeconvConfig, AstroDeconvNAFNet
from openastroai.runtime import AstroModelRunner, AstroPipeline


def test_manifest_inspects_real_psf_map_inputs_and_detects_mismatch(tmp_path: Path):
    cfg = AstroDeconvConfig.from_preset("tiny", in_channels=1, psf_prior_channels=3)
    pt_path = tmp_path / "deconv_nafnet_phase3.pt"
    onnx_path = tmp_path / "AstroDeconvNAFNet_fp32.onnx"
    torch.save({"config": cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(cfg).eval().state_dict()}, pt_path)
    export_onnx("deconv", pt_path, onnx_path, tile_size=64, verify=True)

    manifest = build_release_manifest(tmp_path)
    dec_m = manifest["models"]["deconv"]
    assert dec_m["inputs"] == ["image", "cond_vec", "psf_map"]
    assert dec_m["in_channels"] == 1
    assert dec_m["psf_prior_channels"] == 3
    assert dec_m["artifacts"]["onnx"]["inputs"] == ["image", "cond_vec", "psf_map"]
    assert dec_m["artifacts"]["pytorch"]["inputs"] == ["image", "cond_vec", "psf_map"]

    # Overwrite .pt with a 0-PSF checkpoint while keeping 3-PSF ONNX -> manifest must reject mismatch
    cfg_old = AstroDeconvConfig.from_preset("tiny", in_channels=1, psf_prior_channels=0)
    torch.save({"config": cfg_old.__dict__, "model_state_dict": AstroDeconvNAFNet(cfg_old).eval().state_dict()}, pt_path)
    with pytest.raises(ValueError, match="Signature mismatch"):
        build_release_manifest(tmp_path)


def test_report_rejects_zero_recovery_missing_crater_and_strict_missing_suites(tmp_path: Path):
    # Counterexample 1: zero-star recovery with 0.0 reported error MUST FAIL
    (tmp_path / "rgb_benchmark.json").write_text(
        json.dumps(
            {
                "m51_true_zrg_no_adc": {
                    "starsep_rgb_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 0,
                        "rgb_star_recovery_pct": 0.0,
                        "median_abs_color_err_mag": 0.0,
                        "median_interchannel_centroid_drift_px": 0.0,
                        "mean_neg_crater_gt_1s": 0.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_zero = generate_scientific_report(tmp_path)
    assert rep_zero["all_passed"] is False
    assert all(not c["passed"] for c in rep_zero["checks"])

    # Counterexample 2: full recovery but missing crater key MUST NOT default to 0.0 PASS
    (tmp_path / "rgb_benchmark.json").write_text(
        json.dumps(
            {
                "m51_true_zrg_no_adc": {
                    "starsep_rgb_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.07,
                        "median_interchannel_centroid_drift_px": 0.04,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    rep_missing_crater = generate_scientific_report(tmp_path)
    assert rep_missing_crater["all_passed"] is False
    crater_checks = [c for c in rep_missing_crater["checks"] if c["metric"] == "m51_mean_neg_crater_gt_1s"]
    assert len(crater_checks) == 1 and crater_checks[0]["passed"] is False and crater_checks[0]["value"] == "MISSING"

    # Counterexample 3: require_all_suites=True rejects incomplete directory
    rep_strict = generate_scientific_report(tmp_path, require_all_suites=True)
    assert rep_strict["all_passed"] is False
    assert any(c["metric"].startswith("report_present:") and not c["passed"] for c in rep_strict["checks"])


def test_strict_policy_and_external_psf_provenance(tmp_path: Path):
    cfg_rgb = AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3)
    rgb_pt = tmp_path / "deconv_rgb_psf_v2.pt"
    torch.save({"config": cfg_rgb.__dict__, "model_state_dict": AstroDeconvNAFNet(cfg_rgb).eval().state_dict()}, rgb_pt)

    pipe = AstroPipeline(deconv_rgb_model=rgb_pt, backend="pytorch", device="cpu")
    rgb = np.random.default_rng(211).normal(500.0, 5.0, (3, 64, 64)).astype(np.float32)
    in_fits = tmp_path / "rgb.fits"
    out_fits = tmp_path / "out.fits"
    write_fits(in_fits, rgb)

    # Strict mono policy rejects silent fallback to native RGB when mono model is absent
    with pytest.raises(KeyError, match="deconv"):
        pipe.deconv(in_fits, rgb_model_policy="mono", strict_policy=True, tile_size=64, overlap=16, guard_margin=0)

    # External psf_map is recorded explicitly in FITS HISTORY provenance
    ext_psf = np.zeros((3, 64, 64), dtype=np.float32)
    pipe.deconv(
        in_fits,
        output_path=out_fits,
        rgb_model_policy="native",
        psf_map=ext_psf,
        tile_size=64,
        overlap=16,
        guard_margin=0,
    )
    hist = " ".join(read_fits(out_fits).header["HISTORY"])
    assert "engine=OpenAstroAI/" in hist
    assert "policy=native->deconv_rgb" in hist
    assert "psf_source=external" in hist


def test_deconv_eval_passes_psf_map_and_hdr_onnx_sweep(tmp_path: Path):
    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=64,
            channels=1,
            psf_mode="analytic",
            n_stars_per_image=12,
            n_galaxies_per_image=2,
            backend="numpy",
            dtype="float32",
            seed=211,
        )
    )
    seen_psf: list[tuple[int, ...]] = []

    def _fn_3arg(x: torch.Tensor, cond: torch.Tensor, psf_map: torch.Tensor | None = None) -> torch.Tensor:
        if psf_map is not None:
            seen_psf.append(tuple(psf_map.shape))
        return x

    evaluate_deconv_suite(_fn_3arg, gen, n_batches=1, batch_size=1, seed=6000)
    evaluate_corner_coma_stress_test(_fn_3arg, gen, n_batches=1, batch_size=1, seed=7000)
    assert len(seen_psf) >= 4
    assert all(s == (1, 3, 64, 64) for s in seen_psf)

    # Exported ONNX model stays 100% finite across bright-star HDR sweep up to 65504
    cfg = AstroDeconvConfig.from_preset("tiny", in_channels=1, psf_prior_channels=3)
    pt_path = tmp_path / "dec_hdr.pt"
    onnx_path = tmp_path / "dec_hdr.onnx"
    torch.save({"config": cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(cfg).eval().state_dict()}, pt_path)
    export_onnx("deconv", pt_path, onnx_path, tile_size=64, verify=True)

    runner = AstroModelRunner("deconv", onnx_path, backend="onnx", device="cpu")
    tile = np.full((1, 1, 64, 64), 0.05, dtype=np.float32)
    for idx, amp in enumerate((12.8, 100.0, 1000.0, 10000.0, 18000.0, 20000.0, 65504.0)):
        tile[0, 0, 8 + idx * 7, 32] = amp
    out = runner.run_tile(tile, cond=(1.0, 0.85, 0.65), psf_map=np.zeros((1, 3, 64, 64), dtype=np.float32))
    assert np.isfinite(out).all()
