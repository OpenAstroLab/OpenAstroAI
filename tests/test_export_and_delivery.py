"""FITS I/O, ONNX/CoreML export, manifest SHA verification, AstroPipeline, and CLI E2E tests."""

from __future__ import annotations

import json
import numpy as np
import onnxruntime as ort
import pytest
import torch
from dataclasses import asdict
from openastroai.cli import main as cli_main
from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import (
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    generate_scientific_report,
)
from openastroai.export import build_release_manifest, export_onnx, wrap_for_export
from openastroai.export.manifest import _CANONICAL_FILES
from openastroai.io import (
    AstroImage,
    PSFFieldEstimate,
    estimate_psf_field,
    load_astro_image,
    read_fits,
    save_astro_image,
    write_fits,
)
from openastroai.io.fits_io import _format_card_kv
from openastroai.losses import DeconvCompositeLoss, StarSepCompositeLoss
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
    inflate_mono_to_rgb_state_dict,
)
from openastroai.runtime import AstroModelRunner, AstroPipeline
from pathlib import Path

def _save_tiny_checkpoints(ckpt_dir: Path) -> dict[str, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    den_cfg = AstroDenoiseConfig.from_preset("tiny")
    den_model = AstroDenoiseNAFNet(den_cfg).eval()
    den_path = ckpt_dir / _CANONICAL_FILES["denoise"]["pytorch"]
    torch.save({"config": asdict(den_cfg), "model_state_dict": den_model.state_dict()}, den_path)

    sep_cfg = AstroStarSepConfig.from_preset("tiny")
    sep_model = AstroStarSepNet(sep_cfg).eval()
    sep_path = ckpt_dir / _CANONICAL_FILES["starsep"]["pytorch"]
    torch.save({"config": asdict(sep_cfg), "model_state_dict": sep_model.state_dict()}, sep_path)

    dec_cfg = AstroDeconvConfig.from_preset("tiny")
    dec_model = AstroDeconvNAFNet(dec_cfg).eval()
    dec_path = ckpt_dir / _CANONICAL_FILES["deconv"]["pytorch"]
    torch.save({"config": asdict(dec_cfg), "model_state_dict": dec_model.state_dict()}, dec_path)

    return {"denoise": den_path, "starsep": sep_path, "deconv": dec_path}


def test_fits_roundtrip_2d_3d_and_uint16_bzero(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)

    # 1. 2D float32 round-trip with preserved WCS & HISTORY append
    img2d = rng.uniform(0.01, 2.5, size=(37, 53)).astype(np.float32)
    raw_cards = [
        _format_card_kv("OBJECT", "M31"),
        _format_card_kv("CTYPE1", "RA---TAN"),
        _format_card_kv("CRVAL1", 10.6847083),
    ]
    fits2d = tmp_path / "m31_2d.fits"
    write_fits(fits2d, img2d, raw_cards=raw_cards, history=["Calibrated darks/flats"], was_2d=True)

    loaded2d = read_fits(fits2d)
    assert loaded2d.was_2d is True
    assert loaded2d.data.shape == (1, 37, 53)
    np.testing.assert_allclose(loaded2d.data[0], img2d, atol=1e-6, rtol=1e-6)
    assert loaded2d.header["OBJECT"] == "M31"
    assert loaded2d.header["CTYPE1"] == "RA---TAN"
    assert loaded2d.header["CRVAL1"] == pytest.approx(10.6847083, rel=1e-6)
    assert "Calibrated darks/flats" in loaded2d.header["HISTORY"][0]

    # 2. 3D RGB float32 round-trip via load_astro_image / save_astro_image
    img3d = rng.uniform(0.01, 1.5, size=(3, 29, 41)).astype(np.float32)
    fits3d = tmp_path / "rgb_3d.fits"
    save_astro_image(fits3d, AstroImage(data=img3d, raw_cards=raw_cards, was_2d=False), history=["Stacked RGB"])
    loaded3d = load_astro_image(fits3d)
    assert loaded3d.was_2d is False
    assert loaded3d.data.shape == (3, 29, 41)
    np.testing.assert_allclose(loaded3d.data, img3d, atol=1e-6, rtol=1e-6)

    # 3. Legacy unsigned 16-bit FITS (BITPIX=16, BZERO=32768, BSCALE=1)
    u16_vals = np.array([[0, 123, 32768, 65535], [500, 1000, 45000, 60000]], dtype=np.uint16)
    i16_stored = (u16_vals.astype(np.int32) - 32768).astype(">i2")
    cards = [
        _format_card_kv("SIMPLE", True),
        _format_card_kv("BITPIX", 16),
        _format_card_kv("NAXIS", 2),
        _format_card_kv("NAXIS1", 4),
        _format_card_kv("NAXIS2", 2),
        _format_card_kv("BSCALE", 1.0),
        _format_card_kv("BZERO", 32768.0),
        "END".ljust(80),
    ]
    hdr_str = "".join(cards)
    hdr_str += " " * (2880 - len(hdr_str) % 2880)
    payload = i16_stored.tobytes()
    payload += b"\x00" * (2880 - len(payload) % 2880)
    fits_u16 = tmp_path / "legacy_u16.fits"
    fits_u16.write_bytes(hdr_str.encode("ascii") + payload)

    loaded_u16 = read_fits(fits_u16)
    assert loaded_u16.was_2d is True
    assert loaded_u16.data.shape == (1, 2, 4)
    np.testing.assert_allclose(loaded_u16.data[0], u16_vals.astype(np.float32), atol=1e-4)


def test_export_onnx_all_three_tiny_models_and_dynamic_shapes(tmp_path: Path) -> None:
    ckpts = _save_tiny_checkpoints(tmp_path)
    rng = np.random.default_rng(19)

    for task, ckpt_path in ckpts.items():
        onnx_path = tmp_path / _CANONICAL_FILES[task]["onnx"]
        rep = export_onnx(task, ckpt_path, onnx_path, tile_size=64, dynamic_spatial=True, verify=True)
        assert rep["onnx_checker_passed"] is True
        assert rep["onnxruntime_verified"] is True
        assert rep["pytorch_vs_onnx_asinh_mae"] < 1e-4

        # Verify dynamic spatial shapes (64x64 and 80x80) both match PyTorch
        model = AstroDenoiseNAFNet if task == "denoise" else (AstroStarSepNet if task == "starsep" else AstroDeconvNAFNet)
        from openastroai.export import load_model_from_checkpoint

        pt_model = load_model_from_checkpoint(task, ckpt_path, device="cpu")
        wrapper = wrap_for_export(task, pt_model)
        assert isinstance(pt_model, model)

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        for hw in (64, 80):
            img_np = rng.uniform(0.02, 2.0, size=(1, 1, hw, hw)).astype(np.float32)
            feed = {inp_name: img_np}
            if task == "denoise":
                cond_np = np.array([[0.8, 0.4]], dtype=np.float32)
                feed["cond"] = cond_np
                pt_args: tuple[torch.Tensor, ...] = (torch.from_numpy(img_np), torch.from_numpy(cond_np))
            elif task == "deconv":
                cond_np = np.array([[1.0, 0.7, 0.5]], dtype=np.float32)
                feed["cond_vec"] = cond_np
                pt_args = (torch.from_numpy(img_np), torch.from_numpy(cond_np))
            else:
                pt_args = (torch.from_numpy(img_np),)

            with torch.no_grad():
                pt_out = wrapper(*pt_args).numpy()
            ort_out = sess.run([out_name], feed)[0]
            mae = float(np.mean(np.abs(np.arcsinh(pt_out / 0.05) - np.arcsinh(ort_out / 0.05))))
            assert mae < 1e-4, f"{task} dynamic {hw}x{hw} ONNX mismatch: {mae}"


def test_astro_pipeline_pytorch_and_onnx_and_reversibility(tmp_path: Path) -> None:
    ckpts = _save_tiny_checkpoints(tmp_path)
    for task, ckpt_path in ckpts.items():
        export_onnx(task, ckpt_path, tmp_path / _CANONICAL_FILES[task]["onnx"], tile_size=64, verify=False)

    rng = np.random.default_rng(77)
    img_2d = rng.uniform(0.05, 1.8, size=(48, 48)).astype(np.float32)
    img_rgb = rng.uniform(0.05, 1.8, size=(3, 48, 48)).astype(np.float32)

    pipe_pt = AstroPipeline(models_dir=tmp_path, backend="pytorch", device="cpu")
    pipe_ox = AstroPipeline(models_dir=tmp_path, backend="onnx", device="cpu")

    # 2D parity + StarSep exact reversibility
    den_pt = pipe_pt.denoise(img_2d, tile_size=64, overlap=16)
    den_ox = pipe_ox.denoise(img_2d, tile_size=64, overlap=16)
    assert isinstance(den_pt, np.ndarray) and den_pt.shape == (48, 48)
    assert np.mean(np.abs(np.arcsinh(den_pt / 0.05) - np.arcsinh(den_ox / 0.05))) < 1e-4

    dec_pt = pipe_pt.deconv(img_2d, tile_size=64, overlap=16, guard_margin=0)
    dec_ox = pipe_ox.deconv(img_2d, tile_size=64, overlap=16, guard_margin=0)
    assert isinstance(dec_pt, np.ndarray) and dec_pt.shape == (48, 48)
    assert np.mean(np.abs(np.arcsinh(dec_pt / 0.05) - np.arcsinh(dec_ox / 0.05))) < 1e-4

    sep_pt = pipe_pt.starsep(img_2d, tile_size=64, overlap=16)
    sep_ox = pipe_ox.starsep(img_2d, tile_size=64, overlap=16)
    assert float(np.max(np.abs(sep_pt["starless"] + sep_pt["stars"] - img_2d))) < 1e-6
    assert float(np.max(np.abs(sep_ox["starless"] + sep_ox["stars"] - img_2d))) < 1e-6

    # 3-channel RGB support
    den_rgb = pipe_ox.denoise(img_rgb, tile_size=64, overlap=16)
    sep_rgb = pipe_ox.starsep(img_rgb, tile_size=64, overlap=16)
    assert isinstance(den_rgb, np.ndarray) and den_rgb.shape == (3, 48, 48)
    assert sep_rgb["starless"].shape == (3, 48, 48)
    assert float(np.max(np.abs(sep_rgb["starless"] + sep_rgb["stars"] - img_rgb))) < 1e-6


def test_release_manifest_sha256_and_no_huggingface(tmp_path: Path) -> None:
    ckpts = _save_tiny_checkpoints(tmp_path)
    export_onnx("denoise", ckpts["denoise"], tmp_path / _CANONICAL_FILES["denoise"]["onnx"], tile_size=64, verify=False)
    fake_pkg = tmp_path / _CANONICAL_FILES["denoise"]["coreml"] / "Data"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "weights.bin").write_bytes(b"coreml-dummy-weights")

    manifest_path = tmp_path / "manifest.json"
    manifest = build_release_manifest(tmp_path, output_path=manifest_path, version="1.0.0")
    raw_text = manifest_path.read_text(encoding="utf-8")

    assert "huggingface" not in raw_text.lower()
    assert manifest["distribution"] == "local"
    assert "denoise" in manifest["models"]
    den_arts = manifest["models"]["denoise"]["artifacts"]
    assert set(den_arts) == {"pytorch", "onnx", "coreml"}
    for entry in den_arts.values():
        assert len(entry["sha256"]) == 64
        assert entry["size_bytes"] > 0

    # Deterministic bundle hash across repeated runs
    manifest2 = build_release_manifest(tmp_path)
    assert manifest2["models"]["denoise"]["artifacts"]["coreml"]["sha256"] == den_arts["coreml"]["sha256"]


def test_cli_end_to_end_fits_and_report(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpts = _save_tiny_checkpoints(ckpt_dir)
    onnx_path = ckpt_dir / _CANONICAL_FILES["denoise"]["onnx"]
    export_onnx("denoise", ckpts["denoise"], onnx_path, tile_size=64, verify=False)
    sep_onnx = ckpt_dir / _CANONICAL_FILES["starsep"]["onnx"]
    export_onnx("starsep", ckpts["starsep"], sep_onnx, tile_size=64, verify=False)
    dec_onnx = ckpt_dir / _CANONICAL_FILES["deconv"]["onnx"]
    export_onnx("deconv", ckpts["deconv"], dec_onnx, tile_size=64, verify=False)

    rng = np.random.default_rng(9)
    in_fits = tmp_path / "input.fits"
    raw = rng.uniform(0.05, 1.5, size=(48, 48)).astype(np.float32)
    write_fits(in_fits, raw, raw_cards=[_format_card_kv("OBJECT", "NGC7000")], was_2d=True)

    out_dec = tmp_path / "out_deconv.fits"
    out_den = tmp_path / "out_denoise.fits"
    out_sl = tmp_path / "out_starless.fits"
    out_st = tmp_path / "out_stars.fits"

    assert cli_main(["deconv", str(in_fits), "-o", str(out_dec), "--model", str(dec_onnx), "--tile-size", "64", "--overlap", "16", "--guard-margin", "0"]) == 0
    assert cli_main(["denoise", str(out_dec), "-o", str(out_den), "--model", str(onnx_path), "--tile-size", "64", "--overlap", "16"]) == 0
    assert cli_main(["starsep", str(out_den), "--starless", str(out_sl), "--stars", str(out_st), "--model", str(sep_onnx), "--tile-size", "64", "--overlap", "16"]) == 0

    den_loaded = read_fits(out_den)
    sl_loaded = read_fits(out_sl)
    st_loaded = read_fits(out_st)
    assert den_loaded.header["OBJECT"] == "NGC7000"
    assert any("OpenAstroAI Deconv" in h for h in den_loaded.header.get("HISTORY", []))
    assert any("OpenAstroAI Denoise" in h for h in den_loaded.header.get("HISTORY", []))
    assert float(np.max(np.abs(sl_loaded.data + st_loaded.data - den_loaded.data))) < 1e-6

    # Report command against synthetic valid JSON reports
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    (rep_dir / "phase1_denoise_eval.json").write_text(
        json.dumps({"suite": {"psnr_gain_asinh_db": 4.8, "cal_median_signed_phot_bias_pct": -0.5, "cal_phot_r2": 0.994}}),
        encoding="utf-8",
    )
    (rep_dir / "phase4_export_summary.json").write_text(
        json.dumps({"onnx": {"denoise": {"onnx_checker_passed": True, "pytorch_vs_onnx_asinh_mae": 1e-6}}}),
        encoding="utf-8",
    )
    rep_md = rep_dir / "SCIENTIFIC_VALIDATION_REPORT.md"
    assert cli_main(["report", "--reports-dir", str(rep_dir), "--output", str(rep_md)]) == 0
    assert rep_md.exists() and "PASS" in rep_md.read_text(encoding="utf-8")
    summary = generate_scientific_report(rep_dir)
    assert summary["all_passed"] is True


def test_native_rgb_onnx_export_and_pipeline_auto_routing(tmp_path: Path):
    sep_rgb_cfg = AstroStarSepConfig.from_preset("tiny", in_channels=3)
    dec_rgb_cfg = AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3)
    sep_mono_cfg = AstroStarSepConfig.from_preset("tiny", in_channels=1)

    sep_rgb_pt = tmp_path / "starsep_rgb_v2.pt"
    dec_rgb_pt = tmp_path / "deconv_rgb_psf_v2.pt"
    sep_mono_pt = tmp_path / "starsep_nafnet_phase2.pt"

    torch.save({"config": sep_rgb_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_rgb_cfg).eval().state_dict()}, sep_rgb_pt)
    torch.save({"config": dec_rgb_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_rgb_cfg).eval().state_dict()}, dec_rgb_pt)
    torch.save({"config": sep_mono_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_mono_cfg).eval().state_dict()}, sep_mono_pt)

    # Export both RGB models to ONNX with parity verification
    sep_rep = export_onnx("starsep_rgb", sep_rgb_pt, tmp_path / "AstroStarSepRGB_fp32.onnx", tile_size=64, verify=True)
    dec_rep = export_onnx("deconv_rgb", dec_rgb_pt, tmp_path / "AstroDeconvRGB_fp32.onnx", tile_size=64, verify=True)
    assert sep_rep["in_channels"] == 3 and sep_rep["onnxruntime_verified"]
    assert dec_rep["in_channels"] == 3 and dec_rep["psf_prior_channels"] == 3 and dec_rep["onnxruntime_verified"]

    # Verify AstroModelRunner auto-detects in_channels=3 & psf_prior_channels=3 from ONNX
    r_sep = AstroModelRunner("starsep_rgb", tmp_path / "AstroStarSepRGB_fp32.onnx", backend="onnx")
    r_dec = AstroModelRunner("deconv_rgb", tmp_path / "AstroDeconvRGB_fp32.onnx", backend="onnx")
    assert r_sep.in_channels == 3 and r_sep.psf_prior_channels == 0
    assert r_dec.in_channels == 3 and r_dec.psf_prior_channels == 3

    rng = np.random.default_rng(204)
    rgb_img = rng.normal(1000.0, 10.0, (3, 80, 80)).astype(np.float32)
    rgb_img[:, 40, 40] += np.array([500.0, 800.0, 1200.0], dtype=np.float32)

    pipe = AstroPipeline(
        starsep_model=sep_mono_pt,
        starsep_rgb_model=tmp_path / "AstroStarSepRGB_fp32.onnx",
        deconv_rgb_model=tmp_path / "AstroDeconvRGB_fp32.onnx",
        backend="auto",
    )
    # Default policy ("mono") routes StarSep to mono when mono model is loaded
    sep_mono_out = pipe.starsep(rgb_img, tile_size=64, overlap=16)
    np.testing.assert_array_equal(sep_mono_out["starless"] + sep_mono_out["stars"], rgb_img)
    assert "native_rgb_joint" not in pipe.get_runner("starsep").last_guardrails

    # Explicit native policy routes to 3-channel joint RGB StarSep
    sep_out = pipe.starsep(rgb_img, tile_size=64, overlap=16, rgb_mode="linked", rgb_model_policy="native")
    np.testing.assert_array_equal(sep_out["starless"] + sep_out["stars"], rgb_img)
    assert "native_rgb_joint" in pipe.get_runner("starsep_rgb").last_guardrails

    # When only deconv_rgb is loaded, mono policy safely falls back to deconv_rgb
    dec_out = pipe.deconv(rgb_img, tile_size=64, overlap=24, guard_margin=8, rgb_mode="linked")
    assert dec_out.shape == rgb_img.shape and np.isfinite(dec_out).all()
    assert "native_rgb_joint" in pipe.get_runner("deconv_rgb").last_guardrails
    assert "spatial_psf_prior" in pipe.get_runner("deconv_rgb").last_guardrails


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
