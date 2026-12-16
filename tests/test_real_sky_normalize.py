"""Tests for invertible real-sky linear auto-normalization and PNG preview generation."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import struct

import numpy as np

from openastroai.export.manifest import _CANONICAL_FILES
from openastroai.io import (
    denormalize_linear_astro,
    estimate_sky_stats,
    normalize_linear_astro,
    save_asinh_preview_png,
)
from openastroai.models import AstroStarSepConfig, AstroStarSepNet
from openastroai.runtime import AstroPipeline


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
