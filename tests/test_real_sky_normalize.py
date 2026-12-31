"""Linear sky normalization, input-domain detection, HDR Asinh FP16, and preview tests."""

from __future__ import annotations

import json
import numpy as np
import pytest
import struct
import torch
import warnings
from dataclasses import asdict
from openastroai import cli
from openastroai.cli import main as cli_main
from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.data.clean_sources import ScientificPatchBank
from openastroai.eval import generate_scientific_report, measure_rgb_star_color_preservation
from openastroai.export.manifest import _CANONICAL_FILES
from openastroai.io import (
    AstroImage,
    denormalize_linear_astro,
    detect_input_domain,
    estimate_sky_stats,
    normalize_linear_astro,
    read_fits,
    save_asinh_preview_png,
    write_fits,
)
from openastroai.losses import DeconvCompositeLoss, DenoiseCompositeLoss, StarSepCompositeLoss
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
from openastroai.optics.halos import apply_bright_star_halos
from openastroai.optics.pupil import PupilConfig, build_pupil_amplitude
from openastroai.runtime import AstroModelRunner, AstroPipeline
from pathlib import Path

def test_linear_auto_normalize_roundtrip_arbitrary_adu_and_nan_safety() -> None:
    rng = np.random.default_rng(101)

    # 1. Large 16-bit ADU scale (1000..55000) with NaN / +Inf / -Inf pixels
    adu = rng.normal(loc=4800.0, scale=45.0, size=(128, 128)).astype(np.float32)
    adu[20:25, 20:25] = 48000.0
    adu_raw = adu.copy()
    adu[0, 0] = np.nan
    adu[1, 1] = np.inf
    adu[2, 2] = -np.inf

    norm, params = normalize_linear_astro(adu)
    assert np.all(np.isfinite(norm))
    assert abs(float(np.median(norm)) - 0.05) < 0.01
    restored = denormalize_linear_astro(norm, params)
    # Valid pixels invert within float32 precision
    mask = np.isfinite(adu)
    assert float(np.max(np.abs(restored[mask] - adu_raw[mask]))) < 0.02

    # 2. Tiny physical flux scale (1e-4..0.05)
    tiny = (rng.normal(loc=0.002, scale=1e-4, size=(3, 64, 64)) + 0.02 * (rng.uniform(size=(3, 64, 64)) > 0.995)).astype(np.float32)
    norm_t, params_t = normalize_linear_astro(tiny)
    restored_t = denormalize_linear_astro(norm_t, params_t)
    assert float(np.max(np.abs(restored_t - tiny))) < 1e-6

    # 3. Negative pedestal input (zero-subtracted survey residual image)
    neg = (rng.normal(loc=-5.0, scale=0.8, size=(64, 64)) + 40.0 * (rng.uniform(size=(64, 64)) > 0.99)).astype(np.float32)
    norm_n, params_n = normalize_linear_astro(neg)
    assert float(np.percentile(norm_n, 10)) > 0.0
    restored_n = denormalize_linear_astro(norm_n, params_n)
    assert float(np.max(np.abs(restored_n - neg))) < 1e-4


def test_dark_sky_estimator_ignores_large_bright_cluster_core() -> None:
    rng = np.random.default_rng(202)
    img = rng.normal(loc=5000.0, scale=50.0, size=(256, 256)).astype(np.float64)
    # Dense bright cluster core spanning ~128 px diameter in the center (~50% width)
    yy, xx = np.mgrid[0:256, 0:256]
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    img += 8000.0 * np.exp(-r2 / (2.0 * 32.0 ** 2))

    bg, sigma = estimate_sky_stats(img)
    assert abs(bg - 5000.0) < 30.0, f"Dark-sky bg drifted to {bg}"
    assert abs(sigma - 50.0) < 20.0, f"Dark-sky sigma drifted to {sigma}"


def test_starsep_reversibility_preserved_under_auto_normalize(tmp_path: Path) -> None:
    import torch

    cfg = AstroStarSepConfig.from_preset("tiny")
    model = AstroStarSepNet(cfg).eval()
    ckpt_path = tmp_path / _CANONICAL_FILES["starsep"]["pytorch"]
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(303)
    img_adu = rng.normal(loc=5200.0, scale=40.0, size=(64, 64)).astype(np.float32)
    img_adu[12:15, 18:21] += 25000.0

    pipe = AstroPipeline(starsep_model=ckpt_path, backend="pytorch", device="cpu")
    res = pipe.starsep(img_adu, tile_size=64, overlap=16, normalize="auto")
    max_err = float(np.max(np.abs(res["starless"] + res["stars"] - img_adu)))
    dyn = float(np.max(img_adu) - np.min(img_adu))
    assert (max_err / dyn) < 1e-6


def test_save_asinh_preview_png_valid_header(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    p0 = rng.uniform(100.0, 200.0, size=(64, 80)).astype(np.float32)
    p1 = p0 * 0.99
    p_res = np.maximum(p0 - 150.0, 0.0)

    out_png = tmp_path / "preview.png"
    save_asinh_preview_png(out_png, [p0, p1, p_res], gap=6, zero_bg_panels=(2,))
    raw = out_png.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    # IHDR chunk width/height at bytes 16..24: total width = 3 * 80 + 2 * 6 = 252, height = 64
    w, h, bit_depth, color_type = struct.unpack("!IIBB", raw[16:26])
    assert (w, h) == (252, 64)
    assert (bit_depth, color_type) == (8, 0)


def test_detect_input_domain_clean_vs_stretched_quantized_and_low_snr() -> None:
    rng = np.random.default_rng(7)
    # 1. Clean 32-bit linear astronomical frame (sky + 20 resolved pinpoint stars)
    clean = np.full((128, 128), 0.05, dtype=np.float32) + rng.normal(0.0, 0.002, (128, 128)).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    for sy in range(16, 112, 24):
        for sx in range(16, 112, 24):
            clean += 2.2 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.1 ** 2))
    res_clean = detect_input_domain(clean)
    assert not res_clean.is_likely_stretched
    assert not res_clean.is_quantized_8bit
    assert res_clean.dynamic_snr > 50.0
    assert res_clean.warnings == ()

    # 2. 8-bit quantized survey plate
    q8 = np.clip(np.round(rng.uniform(20, 220, size=(128, 128))), 0, 255).astype(np.float32)
    res_q8 = detect_input_domain(q8)
    assert res_q8.is_quantized_8bit
    assert any("8-bit quantized" in w for w in res_q8.warnings)

    # 3. Pre-stretched non-linear frame (median too close to peak)
    stretched = rng.normal(0.45, 0.02, size=(128, 128)).astype(np.float32)
    stretched[20, 20] = 1.0
    res_stretch = detect_input_domain(stretched)
    assert res_stretch.is_likely_stretched
    assert res_stretch.median_to_peak_ratio >= 0.25
    assert any("pre-stretched/non-linear" in w for w in res_stretch.warnings)

    # 4. Low dynamic SNR dark corner
    low_snr = (0.025 + rng.normal(0.0, 0.008, size=(128, 128))).astype(np.float32)
    low_snr[64, 64] = 0.06
    res_low = detect_input_domain(low_snr)
    assert res_low.dynamic_snr < 12.0
    assert any("Low dynamic SNR" in w for w in res_low.warnings)


@pytest.mark.parametrize("pedestal,sigma", [(0.025, 0.008), (5000, 50), (0.45, 0.02)])
def test_gaussian_sky_needs_independent_evidence_of_stretch(pedestal, sigma):
    image = np.random.default_rng(121).normal(pedestal, sigma, (128, 128)).astype(np.float32)
    for peak in (pedestal, pedestal + 5 * sigma):
        image[20, 20] = peak
        check = detect_input_domain(image)
        assert check.dynamic_snr < 8 and check.median_to_peak_ratio > 0.15
        assert not check.is_likely_stretched
        assert any("Low dynamic SNR" in msg for msg in check.warnings)
    if pedestal == 0.45:
        image[20, 20] = 1.0
        assert detect_input_domain(image).is_likely_stretched


def test_linked_rgb_normalization_runtime_and_cli(tmp_path: Path, capsys):
    rng = np.random.default_rng(2026)
    h, w = 64, 64
    # Three channels with deliberately different sky backgrounds and dynamic ranges
    ch0 = rng.normal(100.0, 2.0, (h, w)).astype(np.float32)
    ch1 = rng.normal(500.0, 5.0, (h, w)).astype(np.float32)
    ch2 = rng.normal(1000.0, 12.0, (h, w)).astype(np.float32)
    # Inject a calibrated RGB star with exact R:G:B flux ratio 1:2:4
    ch0[32, 32] += 100.0
    ch1[32, 32] += 200.0
    ch2[32, 32] += 400.0
    rgb = np.stack([ch0, ch1, ch2], axis=0)

    norm_ind, p_ind = normalize_linear_astro(rgb, linked_scale=False)
    norm_lnk, p_lnk = normalize_linear_astro(rgb, linked_scale=True)
    # Linked mode uses one common scale across all channels equal to max(independent scales)
    assert p_lnk.scale[0] == p_lnk.scale[1] == p_lnk.scale[2]
    assert p_lnk.scale[0] == pytest.approx(float(np.max(p_ind.scale)), rel=1e-6)
    # Per-channel sky pedestal is still subtracted so the star peak ratio above pedestal stays 1:2:4
    peaks_lnk = norm_lnk[:, 32, 32] - p_lnk.target_pedestal
    assert (peaks_lnk[1] / peaks_lnk[0]) == pytest.approx(2.0, rel=0.15)
    assert (peaks_lnk[2] / peaks_lnk[0]) == pytest.approx(4.0, rel=0.15)
    # Exact round-trip denormalization
    restored = denormalize_linear_astro(norm_lnk, p_lnk)
    np.testing.assert_allclose(restored, rgb, rtol=1e-5, atol=1e-3)

    # Verify runtime + FITS provenance + CLI --rgb-mode linked
    den_ckpt = tmp_path / "den.pt"
    sep_ckpt = tmp_path / "sep.pt"
    dec_ckpt = tmp_path / "dec.pt"
    den_cfg = AstroDenoiseConfig.from_preset("tiny")
    sep_cfg = AstroStarSepConfig.from_preset("tiny")
    dec_cfg = AstroDeconvConfig.from_preset("tiny")
    torch.save({"config": den_cfg.__dict__, "model_state_dict": AstroDenoiseNAFNet(den_cfg).eval().state_dict()}, den_ckpt)
    torch.save({"config": sep_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_cfg).eval().state_dict()}, sep_ckpt)
    torch.save({"config": dec_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_cfg).eval().state_dict()}, dec_ckpt)

    pipe = AstroPipeline(denoise_model=den_ckpt, starsep_model=sep_ckpt, deconv_model=dec_ckpt, backend="pytorch")
    sep_out = pipe.starsep(rgb, tile_size=64, overlap=8, rgb_mode="linked")
    np.testing.assert_array_equal(sep_out["starless"] + sep_out["stars"], rgb)
    assert "rgb_linked_scale" in pipe.get_runner("starsep").last_guardrails

    with pytest.raises(ValueError, match="rgb_mode"):
        pipe.denoise(rgb, rgb_mode="invalid")

    inp_fits = tmp_path / "rgb_in.fits"
    out_fits = tmp_path / "rgb_den.fits"
    write_fits(inp_fits, rgb)
    rc = cli.main([
        "denoise", str(inp_fits), "-o", str(out_fits),
        "--model", str(den_ckpt), "--backend", "pytorch",
        "--tile-size", "64", "--overlap", "8", "--rgb-mode", "linked",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rgb_mode"] == "linked"
    assert "rgb_linked_scale" in payload["guardrails"]

    saved = read_fits(out_fits)
    hist = " ".join(saved.header["HISTORY"])
    assert "rgb_mode=linked" in hist
    assert "rgb_linked_scale" in hist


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
