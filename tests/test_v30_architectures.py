"""Unit, Step-0 warm-start parity, and ONNX/CoreML export tests for OpenAstroAI v3.0 architectures."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from openastroai.export import build_release_manifest, export_coreml, export_onnx
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    warm_start_state_dict,
)
from openastroai.runtime import AstroModelRunner


def test_starsep_context_bridge_step0_parity_and_gradients() -> None:
    torch.manual_seed(0)
    for ch in (1, 3):
        base = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=ch, context_bridge=False)).eval()
        v3 = AstroStarSepNet(AstroStarSepConfig.from_preset("tiny", in_channels=ch, context_bridge=True)).eval()
        v3.load_state_dict(warm_start_state_dict(base.state_dict(), v3))

        x = torch.rand(1, ch, 64, 64) + 0.05
        with torch.no_grad():
            o_base = base(x)
            o_v3 = v3(x)
        assert float((o_base["starless"] - o_v3["starless"]).abs().max().item()) < 1e-6
        assert float((o_v3["starless"] + o_v3["stars"] - x).abs().max().item()) < 1e-6

        # Verify gradients flow through context_bridge
        v3.train()
        assert v3.context_bridge is not None
        nn_loss = v3(x)["starless"].pow(2).mean()
        nn_loss.backward()
        assert v3.context_bridge.fuse.weight.grad is not None
        assert float(v3.context_bridge.fuse.weight.grad.abs().max().item()) > 0.0


def test_denoise_3cond_structured_bridge_step0_parity_and_exact_zero_gate() -> None:
    torch.manual_seed(1)
    base = AstroDenoiseNAFNet(
        AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=2, structured_bridge=False)
    ).eval()
    v3 = AstroDenoiseNAFNet(
        AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=3, structured_bridge=True)
    ).eval()
    v3.load_state_dict(warm_start_state_dict(base.state_dict(), v3))

    x = torch.rand(2, 1, 64, 64) + 0.05
    with torch.no_grad():
        o_base = base(x, denoise_strength=1.0, detail_preserve=0.65)
        o_v3_s0 = v3(x, denoise_strength=1.0, detail_preserve=0.65, structured_denoise=0.0)
        o_v3_s1 = v3(x, denoise_strength=1.0, detail_preserve=0.65, structured_denoise=1.0)
    assert float((o_base - o_v3_s0).abs().max().item()) < 1e-6
    assert float((o_base - o_v3_s1).abs().max().item()) < 1e-6

    # Even after StructuredNoiseBridge has non-zero weights, s_struct=0.0 MUST leave bridge output exactly zero
    assert v3.structured_bridge is not None
    with torch.no_grad():
        torch.nn.init.normal_(v3.structured_bridge.fuse.weight, std=0.05)
        torch.nn.init.normal_(v3.structured_bridge.fuse.bias, std=0.02)
        o_after_s0 = v3(x, denoise_strength=1.0, detail_preserve=0.65, structured_denoise=0.0)
        o_after_s1 = v3(x, denoise_strength=1.0, detail_preserve=0.65, structured_denoise=1.0)
    assert float((o_base - o_after_s0).abs().max().item()) < 1e-6
    assert float((o_after_s1 - o_after_s0).abs().max().item()) > 1e-4

    # Gradients flow when s_struct > 0
    v3.train()
    loss = v3(x, denoise_strength=1.0, detail_preserve=0.5, structured_denoise=1.0).pow(2).mean()
    loss.backward()
    assert v3.structured_bridge.fuse.weight.grad is not None
    assert float(v3.structured_bridge.fuse.weight.grad.abs().max().item()) > 0.0


def test_deconv_multiscale_psf_film_step0_parity_and_gradients() -> None:
    torch.manual_seed(2)
    base = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, psf_multiscale=False)
    ).eval()
    v3 = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, psf_multiscale=True)
    ).eval()
    v3.load_state_dict(warm_start_state_dict(base.state_dict(), v3))

    x = torch.rand(1, 3, 64, 64) + 0.05
    psf = torch.randn(1, 3, 64, 64) * 0.3
    with torch.no_grad():
        o_base = base(x, correct_only=True, psf_map=psf)
        o_v3 = v3(x, correct_only=True, psf_map=psf)
    assert float((o_base - o_v3).abs().max().item()) < 1e-6

    v3.train()
    assert v3.middle_psf_film is not None and v3.dec_psf_films is not None
    loss = v3(x, correct_only=True, psf_map=psf).pow(2).mean()
    loss.backward()
    assert v3.middle_psf_film.to_film.weight.grad is not None
    assert float(v3.middle_psf_film.to_film.weight.grad.abs().max().item()) > 0.0
    for film in v3.dec_psf_films:
        assert film.to_film.weight.grad is not None
        assert float(film.to_film.weight.grad.abs().max().item()) > 0.0


def test_v30_onnx_coreml_export_manifest_and_runtime_parity(tmp_path: Path) -> None:
    torch.manual_seed(3)
    models = {
        "denoise": AstroDenoiseNAFNet(
            AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=3, structured_bridge=True)
        ).eval(),
        "starsep": AstroStarSepNet(
            AstroStarSepConfig.from_preset("tiny", in_channels=1, context_bridge=True)
        ).eval(),
        "deconv_rgb": AstroDeconvNAFNet(
            AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, psf_multiscale=True)
        ).eval(),
    }
    ckpt_names = {
        "denoise": "denoise_nafnet_phase1.pt",
        "starsep": "starsep_nafnet_phase2.pt",
        "deconv_rgb": "deconv_rgb_psf_v2.pt",
    }
    onnx_names = {
        "denoise": "AstroDenoiseNAFNet_fp32.onnx",
        "starsep": "AstroStarSepNet_fp32.onnx",
        "deconv_rgb": "AstroDeconvRGB_fp32.onnx",
    }
    coreml_names = {
        "denoise": "AstroDenoiseNAFNet_fp16.mlpackage",
        "starsep": "AstroStarSepNet_fp16.mlpackage",
        "deconv_rgb": "AstroDeconvRGB_fp16.mlpackage",
    }

    has_coreml = importlib.util.find_spec("coremltools") is not None
    for task, model in models.items():
        pt_path = tmp_path / ckpt_names[task]
        torch.save({"config": model.config.__dict__, "model_state_dict": model.state_dict()}, pt_path)

        rep_onnx = export_onnx(task, pt_path, tmp_path / onnx_names[task], tile_size=64, verify=True)
        assert rep_onnx["onnx_checker_passed"] is True
        assert rep_onnx["pytorch_vs_onnx_asinh_mae"] < 1e-4

        if has_coreml:
            rep_cm = export_coreml(
                task,
                pt_path,
                tmp_path / coreml_names[task],
                tile_size=64,
                fp16=True,
                compute_units="CPU_AND_GPU",
                verify=True,
            )
            assert rep_cm["pytorch_vs_coreml_asinh_mae"] < 1e-2

    manifest = build_release_manifest(tmp_path, version="3.0.0")
    assert manifest["models"]["denoise"]["cond_dim"] == 3
    assert manifest["models"]["deconv_rgb"]["psf_prior_channels"] == 3

    # Verify runtime backward-compatibility: passing 2-tuple cond=(1.0, 0.5) to a 3-cond Denoise model
    den_runner = AstroModelRunner("denoise", tmp_path / onnx_names["denoise"], backend="onnx", device="cpu")
    assert den_runner.cond_dim == 3
    img = np.random.default_rng(11).uniform(0.05, 0.5, size=(64, 64)).astype(np.float32)
    out2 = den_runner.run_array(img, cond=(1.0, 0.5), tile_size=64, overlap=16, normalize="none")
    out3 = den_runner.run_array(img, cond=(1.0, 0.5, 0.0), tile_size=64, overlap=16, normalize="none")
    assert isinstance(out2, np.ndarray) and isinstance(out3, np.ndarray)
    assert float(np.max(np.abs(out2 - out3))) < 1e-6


def test_v30_surface_brightness_wide_ring_and_long_spike_visibility() -> None:
    from openastroai.optics import apply_bright_star_halos, apply_long_diffraction_spikes

    canvas = np.zeros((1, 256, 256), dtype=np.float32)
    canvas[0, 128, 128] = 8.0
    ring_out = apply_bright_star_halos(
        canvas,
        halo_strength=np.array([0.08], dtype=np.float32),
        halo_radius_px=np.array([56.0], dtype=np.float32),
        flux_threshold=2.0,
        surface_brightness_mode=True,
        xp=np,
        dtype="float32",
    )
    # At r=56 px from center (128, 128) -> pixel (128, 184) must carry realistic visible flux (>0.02)
    assert float(ring_out[0, 128, 184]) > 0.02

    spike_out = apply_long_diffraction_spikes(
        canvas,
        spike_strength=np.array([0.25], dtype=np.float32),
        spike_length_px=np.array([90.0], dtype=np.float32),
        angle_rad=np.array([0.0], dtype=np.float32),
        n_vanes=4,
        flux_threshold=2.0,
        surface_brightness_mode=True,
        xp=np,
        dtype="float32",
    )
    # At r=50 px along horizontal vane -> pixel (128, 178) must carry realistic visible flux (>0.03)
    assert float(spike_out[0, 128, 178]) > 0.03


def test_v30_denoise_decoupled_structured_mask() -> None:
    from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator

    gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(image_size=128, channels=1, psf_mode="analytic", backend="numpy", seed=123)
    )
    batch = gen.generate_batch(8, return_noiseless=True, v22_augment=True, structured_prob=0.5)
    assert "has_structured" in batch
    assert batch["has_structured"].dtype == torch.bool
    assert batch["has_structured"].shape == (8,)


def test_v30_frozen_base_adapters_exact_invariance_and_export(tmp_path: Path) -> None:
    torch.manual_seed(99)
    # 1. Denoise StructuredNoiseAdapter: bit-exact invariance at s_struct=0 even with non-zero adapter weights
    base_den = AstroDenoiseNAFNet(
        AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=2, structured_adapter=False)
    ).eval()
    v3_den = AstroDenoiseNAFNet(
        AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=3, structured_adapter=True)
    ).eval()
    v3_den.load_state_dict(warm_start_state_dict(base_den.state_dict(), v3_den))
    assert v3_den.structured_adapter is not None
    with torch.no_grad():
        torch.nn.init.normal_(v3_den.structured_adapter.ending.weight, std=0.05)
        torch.nn.init.normal_(v3_den.structured_adapter.ending.bias, std=0.02)
        x1 = torch.rand(1, 1, 64, 64) + 0.05
        o_base = base_den(x1, denoise_strength=1.0, detail_preserve=0.65)
        o_s0 = v3_den(x1, denoise_strength=1.0, detail_preserve=0.65, structured_denoise=0.0)
        o_s1 = v3_den(x1, denoise_strength=1.0, detail_preserve=0.65, structured_denoise=1.0)
    assert float((o_base - o_s0).abs().max().item()) < 1e-6
    assert float((o_s1 - o_s0).abs().max().item()) > 1e-4

    # 2. Deconv CorrectOnlyAdapter: bit-exact invariance at default sharpening even with non-zero adapter weights
    base_dec = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, correct_only_adapter=False)
    ).eval()
    v3_dec = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, correct_only_adapter=True)
    ).eval()
    v3_dec.load_state_dict(warm_start_state_dict(base_dec.state_dict(), v3_dec))
    assert v3_dec.correct_only_adapter is not None
    with torch.no_grad():
        torch.nn.init.normal_(v3_dec.correct_only_adapter.ending.weight, std=0.05)
        torch.nn.init.normal_(v3_dec.correct_only_adapter.ending.bias, std=0.02)
        x3 = torch.rand(1, 3, 64, 64) + 0.05
        psf3 = torch.randn(1, 3, 64, 64) * 0.2
        o_dec_base = base_dec(x3, correct_strength=1.0, sharpen_stars=0.85, sharpen_nonstellar=0.65, psf_map=psf3)
        o_dec_sharp = v3_dec(x3, correct_strength=1.0, sharpen_stars=0.85, sharpen_nonstellar=0.65, psf_map=psf3)
        o_dec_co_base = base_dec(x3, correct_only=True, psf_map=psf3)
        o_dec_co_v3 = v3_dec(x3, correct_only=True, psf_map=psf3)
    assert float((o_dec_base - o_dec_sharp).abs().max().item()) < 1e-6
    assert float((o_dec_co_v3 - o_dec_co_base).abs().max().item()) > 1e-4

    # 3. ONNX + CoreML FP16 export & parity check
    for task, model, fn in (
        ("denoise", v3_den, "den_v3"),
        ("deconv_rgb", v3_dec, "dec_v3"),
    ):
        pt_p = tmp_path / f"{fn}.pt"
        torch.save({"config": model.config.__dict__, "model_state_dict": model.state_dict()}, pt_p)
        rep_o = export_onnx(task, pt_p, tmp_path / f"{fn}.onnx", tile_size=64, verify=True)
        assert rep_o["onnx_checker_passed"] is True
        assert rep_o["pytorch_vs_onnx_asinh_mae"] < 1e-4
        if importlib.util.find_spec("coremltools") is not None:
            rep_c = export_coreml(
                task,
                pt_p,
                tmp_path / f"{fn}.mlpackage",
                tile_size=64,
                fp16=True,
                compute_units="CPU_AND_GPU",
                verify=True,
            )
            assert rep_c["pytorch_vs_coreml_asinh_mae"] < 1e-2


def test_v301_hardening_psf_none_cogate_guard_cli_and_manifest_sha_check(tmp_path: Path) -> None:
    """Verify v3.0.1 hardening fixes: psf_map=None fallback, stretched co_gate guard, CLI flag, and report SHA check."""
    import json
    import warnings
    from openastroai.cli import main as cli_main
    from openastroai.eval.report import generate_scientific_report
    from openastroai.io import save_astro_image
    from openastroai.runtime import AstroPipeline

    # 1. Direct PyTorch Deconv RGB + CorrectOnlyAdapter with psf_map=None must not crash with channel mismatch
    dec = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, correct_only_adapter=True)
    ).eval()
    x3 = torch.rand(1, 3, 64, 64) + 0.05
    with torch.no_grad():
        out_none = dec(x3, correct_only=True, psf_map=None)
        out_zero = dec(x3, correct_only=True, psf_map=torch.zeros_like(x3))
    assert out_none.shape == x3.shape
    assert float((out_none - out_zero).abs().max().item()) < 1e-6

    # 2. Stretched-image damping on 3-ch Deconv RGB must keep max(s_star, s_non) >= 0.5 (co_gate == 0.0)
    dec_pt = tmp_path / "deconv_rgb_psf_v2.pt"
    torch.save({"config": dec.config.__dict__, "model_state_dict": dec.state_dict()}, dec_pt)
    pipe_dec = AstroPipeline(deconv_rgb_model=dec_pt, backend="pytorch", device="cpu")
    img_rgb = (np.random.default_rng(7).uniform(0.05, 0.9, size=(3, 64, 64))).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = pipe_dec.deconv(
            img_rgb,
            correct_strength=1.0,
            sharpen_stars=0.85,
            sharpen_nonstellar=0.65,
            normalize="auto",
            domain_mode="stretched",
            rgb_model_policy="native",
        )
    runner_dec = pipe_dec.get_runner("deconv_rgb")
    assert runner_dec.last_effective_cond is not None
    c_eff, s_star_eff, s_non_eff = runner_dec.last_effective_cond
    assert max(s_star_eff, s_non_eff) >= 0.5 - 1e-6
    assert c_eff < 1.0
    assert "co_gate_guard" in runner_dec.last_guardrails

    # 3. CLI --structured-denoise flag passes 3rd cond and emits non-photometric warning & guardrail
    den = AstroDenoiseNAFNet(
        AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=3, structured_adapter=True)
    ).eval()
    den_pt = tmp_path / "denoise_nafnet_phase1.pt"
    torch.save({"config": den.config.__dict__, "model_state_dict": den.state_dict()}, den_pt)
    in_fits = tmp_path / "in.fits"
    out_fits = tmp_path / "out.fits"
    save_astro_image(in_fits, np.random.default_rng(11).uniform(0.04, 0.2, size=(64, 64)).astype(np.float32))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc = cli_main([
            "denoise", str(in_fits), "-o", str(out_fits),
            "--model", str(den_pt), "--backend", "pytorch", "--device", "cpu",
            "--structured-denoise", "0.5",
        ])
    assert rc == 0
    assert out_fits.exists()
    assert any("NOT photometrically calibrated" in str(w.message) for w in caught)

    # 4. generate_scientific_report(..., manifest_path=...) catches stale/mismatched SHA-256
    rdir = tmp_path / "reports"
    rdir.mkdir()
    (rdir / "phase1_denoise_eval.json").write_text(json.dumps({
        "checkpoint_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "device": "CPU",
        "suite": {"psnr_gain_asinh_db": 4.0, "cal_median_signed_phot_bias_pct": 0.1, "cal_phot_r2": 0.995},
    }), encoding="utf-8")
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({
        "models": {
            "denoise": {"artifacts": {"pytorch": {"sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}}
        }
    }), encoding="utf-8")
    res_fail = generate_scientific_report(rdir, manifest_path=manifest_p)
    assert res_fail["all_passed"] is False
    assert any(c["phase"] == "Provenance (SHA Match)" and not c["passed"] for c in res_fail["checks"])

    manifest_p.write_text(json.dumps({
        "models": {
            "denoise": {"artifacts": {"pytorch": {"sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}
        }
    }), encoding="utf-8")
    res_ok = generate_scientific_report(rdir, manifest_path=manifest_p)
    assert res_ok["all_passed"] is True

    # Missing expected SHA in manifest must FAIL rather than silently skipping
    manifest_p.write_text(json.dumps({"models": {"denoise": {"artifacts": {"pytorch": {}}}}}), encoding="utf-8")
    res_missing = generate_scientific_report(rdir, manifest_path=manifest_p)
    assert res_missing["all_passed"] is False
    assert any(c["value"] == "MANIFEST_SHA_MISSING" and not c["passed"] for c in res_missing["checks"])



