"""Regression tests for OpenAstroAI v2.0.1 P0 fixes: FP16 HDR asinh, RGB routing, starsep_params, provenance, and gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openastroai.cli import main as cli_main
from openastroai.eval import generate_scientific_report, measure_rgb_star_color_preservation
from openastroai.io import read_fits, write_fits
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    asinh_stretch,
    asinh_unstretch,
)
from openastroai.runtime import AstroPipeline


def test_asinh_stretch_fp16_hdr_safe_and_exact_autograd():
    # Previously (x / 0.05)^2 overflowed FP16 at |x| >= 12.8; now safe up to |x| = 15,000+
    vals = torch.tensor(
        [-10000.0, -500.0, -22.5, -1.0, -0.05, 0.0, 0.05, 1.0, 12.8, 22.5, 100.0, 1000.0, 10000.0],
        dtype=torch.float32,
    )
    y32 = asinh_stretch(vals, 0.05)
    ref = torch.asinh(vals / 0.05)
    torch.testing.assert_close(y32, ref, atol=1e-5, rtol=1e-5)

    x_rt = asinh_unstretch(y32, 0.05)
    torch.testing.assert_close(x_rt, vals, atol=1e-3, rtol=1e-4)

    v16 = vals.half()
    y16 = asinh_stretch(v16, 0.05)
    x16 = asinh_unstretch(y16, 0.05)
    assert torch.isfinite(y16).all()
    assert torch.isfinite(x16).all()
    assert float((y16.float() - ref).abs().max()) < 0.01

    # Autograd must stay exact at x=0 (d/dx asinh(x/0.05) = 20.0)
    xg = torch.tensor([-10.0, -0.05, 0.0, 0.05, 10.0], requires_grad=True)
    asinh_stretch(xg, 0.05).sum().backward()
    xref = xg.detach().clone().requires_grad_(True)
    torch.asinh(xref / 0.05).sum().backward()
    torch.testing.assert_close(xg.grad, xref.grad, atol=1e-4, rtol=1e-4)


def test_pipeline_rgb_policy_starsep_params_and_enriched_provenance(tmp_path: Path, capsys):
    den_cfg = AstroDenoiseConfig.from_preset("tiny", in_channels=1)
    sep_cfg = AstroStarSepConfig.from_preset("tiny", in_channels=1)
    dec_cfg = AstroDeconvConfig.from_preset("tiny", in_channels=1, psf_prior_channels=0)
    sep_rgb_cfg = AstroStarSepConfig.from_preset("tiny", in_channels=3)
    dec_rgb_cfg = AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3)

    paths = {
        "den": tmp_path / "denoise.pt",
        "sep": tmp_path / "starsep.pt",
        "dec": tmp_path / "deconv.pt",
        "sep_rgb": tmp_path / "starsep_rgb.pt",
        "dec_rgb": tmp_path / "deconv_rgb.pt",
    }
    torch.save({"config": den_cfg.__dict__, "model_state_dict": AstroDenoiseNAFNet(den_cfg).eval().state_dict()}, paths["den"])
    torch.save({"config": sep_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_cfg).eval().state_dict()}, paths["sep"])
    torch.save({"config": dec_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_cfg).eval().state_dict()}, paths["dec"])
    torch.save({"config": sep_rgb_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_rgb_cfg).eval().state_dict()}, paths["sep_rgb"])
    torch.save({"config": dec_rgb_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_rgb_cfg).eval().state_dict()}, paths["dec_rgb"])

    pipe = AstroPipeline(
        denoise_model=paths["den"],
        starsep_model=paths["sep"],
        deconv_model=paths["dec"],
        starsep_rgb_model=paths["sep_rgb"],
        deconv_rgb_model=paths["dec_rgb"],
        backend="pytorch",
        device="cpu",
    )

    rng = np.random.default_rng(201)
    rgb = rng.normal(500.0, 5.0, (3, 64, 64)).astype(np.float32)
    rgb[:, 32, 32] += np.array([400.0, 600.0, 900.0], dtype=np.float32)
    in_fits = tmp_path / "in_rgb.fits"
    write_fits(in_fits, rgb)

    # Default workflow: Mono + optimal per-stage rgb_mode (deconv=linked, denoise=linked, starsep=independent)
    out_fits = tmp_path / "wf_out.fits"
    sl_fits = tmp_path / "wf_sl.fits"
    st_fits = tmp_path / "wf_st.fits"
    wf = pipe.run_workflow(
        in_fits,
        do_deconv=True,
        do_denoise=True,
        do_starsep=True,
        deconv_params={"tile_size": 64, "overlap": 16, "guard_margin": 0},
        denoise_params={"tile_size": 64, "overlap": 16},
        starsep_params={"tile_size": 64, "overlap": 16},
        output_path=out_fits,
        starless_path=sl_fits,
        stars_path=st_fits,
    )
    assert "starless" in wf and "stars" in wf
    hist_sl = " ".join(read_fits(sl_fits).header["HISTORY"])
    assert "model=deconv.pt" in hist_sl and "rgb_mode=linked" in hist_sl
    assert "model=denoise.pt" in hist_sl
    assert "model=starsep.pt" in hist_sl and "rgb_mode=independent" in hist_sl
    assert f"sha256={pipe.get_runner('starsep').model_sha256[:12]}" in hist_sl

    # Override starsep_params to use native RGB + linked, and deconv_params to native RGB + PSF
    wf_native = pipe.run_workflow(
        in_fits,
        do_deconv=True,
        do_denoise=False,
        do_starsep=True,
        deconv_params={"tile_size": 64, "overlap": 16, "guard_margin": 0, "rgb_model_policy": "native"},
        starsep_params={"tile_size": 64, "overlap": 16, "rgb_model_policy": "native", "rgb_mode": "linked"},
        starless_path=tmp_path / "native_sl.fits",
    )
    assert "native_rgb_joint" in pipe.get_runner("deconv_rgb").last_guardrails
    assert "spatial_psf_prior" in pipe.get_runner("deconv_rgb").last_guardrails
    assert "native_rgb_joint" in pipe.get_runner("starsep_rgb").last_guardrails
    hist_native = " ".join(read_fits(tmp_path / "native_sl.fits").header["HISTORY"])
    assert "model=deconv_rgb.pt" in hist_native and "psf_stars=" in hist_native
    assert "model=starsep_rgb.pt" in hist_native
    assert wf_native["starless"].data.shape == (3, 64, 64)

    with pytest.raises(ValueError, match="rgb_model_policy"):
        pipe.deconv(rgb, rgb_model_policy="invalid")

    # CLI JSON payload includes model name, sha256, and PSF stats for deconv_rgb
    rc = cli_main([
        "deconv",
        str(in_fits),
        "-o",
        str(tmp_path / "cli_dec.fits"),
        "--model",
        str(paths["dec_rgb"]),
        "--backend",
        "pytorch",
        "--device",
        "cpu",
        "--tile-size",
        "64",
        "--overlap",
        "16",
        "--guard-margin",
        "0",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "deconv_rgb.pt"
    assert payload["model_sha256"] == pipe.get_runner("deconv_rgb").model_sha256[:12]
    assert payload["rgb_mode"] == "linked"
    assert "psf_stars" in payload


def test_rgb_survivor_bias_reporting_and_extended_scientific_gates(tmp_path: Path):
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    gt = np.zeros((3, 64, 64), dtype=np.float32)
    coords = np.array([[20.0, 20.0], [44.0, 44.0]], dtype=np.float64)
    for cy, cx in coords:
        star = 200.0 * np.exp(-0.5 * (((yy - cy) / 1.2) ** 2 + ((xx - cx) / 1.2) ** 2))
        gt[0] += star * 1.2
        gt[1] += star * 1.0
        gt[2] += star * 0.8

    # Drop one star in output to verify survivor-bias tracking
    out = gt.copy()
    out[:, 36:, 36:] = 0.0
    res = measure_rgb_star_color_preservation(out, gt, coords, min_snr=5.0)
    assert res["n_eligible_stars"] == 2
    assert res["n_rgb_stars"] == 1
    assert res["rgb_star_recovery_pct"] == 50.0

    # Verify generate_scientific_report picks up real_injection and rgb_benchmark gates
    (tmp_path / "real_injection_validation.json").write_text(
        json.dumps(
            {
                "injection": {
                    "summary": {
                        "denoise_signed_flux_bias_pct": -0.30,
                        "starsep_injected_recall_pct": 91.5,
                        "starsep_neg_crater_frac_gt_1sigma": 0.02,
                        "deconv_signed_flux_bias_pct": 0.24,
                        "deconv_centroid_drift_px": 0.061,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "rgb_benchmark.json").write_text(
        json.dumps(
            {
                "m51_true_zrg_no_adc": {
                    "deconv_mono_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.01955,
                        "median_interchannel_centroid_drift_px": 0.03867,
                    },
                    "starsep_mono_indep": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 39,
                        "rgb_star_recovery_pct": 97.5,
                        "median_abs_color_err_mag": 0.09467,
                        "mean_neg_crater_gt_1s": 0.0,
                    },
                    "deconv_rgb_psf_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.02929,
                        "median_interchannel_centroid_drift_px": 0.01088,
                    },
                    "starsep_rgb_linked": {
                        "n_eligible_stars": 40,
                        "n_rgb_stars": 40,
                        "rgb_star_recovery_pct": 100.0,
                        "median_abs_color_err_mag": 0.07397,
                        "mean_neg_crater_gt_1s": 0.0,
                        "median_interchannel_centroid_drift_px": 0.04666,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    rep = generate_scientific_report(tmp_path)
    assert rep["n_checks"] == 18
    assert rep["all_passed"] is True
