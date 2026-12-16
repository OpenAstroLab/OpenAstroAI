"""Phase 4 unit and integration tests: FITS I/O, ONNX export, local SDK, manifest, and CLI."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from openastroai.cli import main as cli_main
from openastroai.eval import generate_scientific_report
from openastroai.export import build_release_manifest, export_onnx, wrap_for_export
from openastroai.export.manifest import _CANONICAL_FILES
from openastroai.io import AstroImage, load_astro_image, read_fits, save_astro_image, write_fits
from openastroai.io.fits_io import _format_card_kv
from openastroai.models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)
from openastroai.runtime import AstroPipeline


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
