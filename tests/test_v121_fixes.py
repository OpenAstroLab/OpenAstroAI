"""Numerical and runtime regression tests for v1.2.1."""

from pathlib import Path

import numpy as np
import pytest
import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.io import AstroImage, detect_input_domain, estimate_sky_stats, read_fits
from openastroai.runtime import AstroPipeline


@pytest.fixture(scope="module")
def generator():
    return OnlineAstroPairGenerator(
        AstroDegradationConfig(image_size=64, psf_kernel_size=7, psf_mode="analytic", backend="numpy", seed=1221)
    )


@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("mode", ["zero", "edge", "reflect"])
def test_fft_matches_linear_convolution(generator, varying, mode):
    rng = np.random.default_rng(121)
    convolve = generator._convolve_spatially_varying if varying else generator._convolve_isotropic
    for h, w, k in [(32, 35, 7), (37, 32, 9), (32, 35, 7)]:
        image = np.zeros((2, h, w), dtype=np.float32)
        image[0, 1, 1] = 10
        image[1] = 0.25
        kernel = rng.random((2, k, k), dtype=np.float32)
        kernel /= kernel.sum(axis=(-2, -1), keepdims=True)
        psfs = np.repeat(kernel[:, None], 4, axis=1) if varying else kernel
        out = convolve(image, psfs, pad_mode=mode)
        r = k // 2
        padded = np.pad(image, ((0, 0), (r, r), (r, r)), mode="constant" if mode == "zero" else mode)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(-2, -1))
        reference = np.einsum("bijxy,bxy->bij", windows, kernel[:, ::-1, ::-1])
        assert out.dtype == image.dtype
        assert abs(out[0, -1, -1]) < 1e-6
        np.testing.assert_allclose(out, reference, atol=5e-7)


def test_corner_interpolation_and_interior_flux(generator):
    image = np.zeros((1, 33, 49), np.float32)
    image[0, 8, 36] = 16
    psfs = np.zeros((1, 4, 7, 7), np.float32)
    psfs[0, np.arange(4), 3, np.arange(4)] = 1
    out = generator._convolve_spatially_varying(image, psfs)
    np.testing.assert_allclose(out[0, 8, 33:37], [3, 9, 1, 3], atol=1e-6)
    assert out.sum() == pytest.approx(16, rel=1e-6)


def test_shot_variance_and_exact_sky_in_mixed_frames(generator):
    # One image has mean lambda below 500, the other above. The override
    # caps the gain calibration signal at 2, so a matching RMS gives gain 1.
    clean = np.ones((2, 512, 512), np.float32)
    clean[0, :, ::256] = 32768
    clean[1, :, ::16] = 32768
    rms = np.sqrt(np.minimum(clean, 2).mean(axis=(-2, -1), keepdims=True))
    params = {name: np.zeros(2, np.float32) for name in ("read_noise_frac", "banding_frac", "snr_db")}
    noisy = generator._apply_sensor_noise(clean, params, sig_rms_override=rms)
    assert np.all(np.isfinite(noisy))
    for source, sampled in zip(clean, noisy):
        sky = sampled[source == 1]
        np.testing.assert_allclose(sky, np.rint(sky), atol=3e-6)
        assert sky.var() == pytest.approx(1, rel=0.03)
        assert sampled[source > 1].var() == pytest.approx(32768, rel=0.15)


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


class ProbeModel(torch.nn.Module):
    """Exercise the real wrapper and tiler with predictable per-tile predictions."""

    def forward_tensor(self, image, cond):
        assert torch.isfinite(image).all()
        self.cond = cond[0].tolist()
        return image

    def forward_starless(self, image):
        assert torch.isfinite(image).all()
        return image * 0.31 - 1.0


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr("openastroai.runtime.load_model_from_checkpoint", lambda *args, **kwargs: ProbeModel())
    return AstroPipeline(
        denoise_model=__file__, deconv_model=__file__, starsep_model=__file__, backend="pytorch", device="cpu"
    )


@pytest.mark.parametrize("normalize", ["none", "auto"])
@pytest.mark.parametrize("task", ["denoise", "deconv", "starsep"])
def test_channel_masks_and_reconstruction(pipeline, task, normalize):
    raw = np.random.default_rng(121).normal(0.25, 0.01, (3, 48, 64)).astype(np.float32)
    raw[0, 10, :3] = [np.nan, np.inf, -np.inf]
    raw[1] += 1.0
    raw[1, 7, 4] = np.nan
    raw[2] = np.inf
    valid = np.isfinite(raw)
    filled = raw.copy()
    for ch, mask in zip(filled, valid):
        ch[~mask] = np.median(ch[mask]) if mask.any() else 0
    raw.flags.writeable = False
    run = getattr(pipeline, task)
    kwargs = dict(tile_size=32, overlap=8, normalize=normalize)
    preserved = run(raw, **kwargs)
    replaced = run(raw, nan_policy="fill", **kwargs)
    if task == "starsep":
        np.testing.assert_array_equal((preserved["starless"] + preserved["stars"])[valid], raw[valid])
        np.testing.assert_array_equal(replaced["starless"] + replaced["stars"], filled)
        pairs = [(preserved[k], replaced[k]) for k in ("stars", "starless")]
    else:
        pairs = [(preserved, replaced)]
        np.testing.assert_allclose(replaced, filled, atol=1e-6)
    for masked, dense in pairs:
        np.testing.assert_array_equal(np.isnan(masked), ~valid)
        assert np.isfinite(dense).all() and not dense[2].any()
        np.testing.assert_array_equal(masked[valid], dense[valid])
    with pytest.raises(ValueError, match="nan_policy"):
        run(raw, nan_policy="bad")
    with pytest.raises(ValueError, match="domain_mode"):
        run(raw, domain_mode="bad")


@pytest.mark.parametrize("task", ["denoise", "deconv", "starsep"])
def test_completely_invalid_input_skips_model(pipeline, task, monkeypatch):
    runner = pipeline.get_runner(task)
    monkeypatch.setattr(runner, "run_tile", lambda *args, **kwargs: pytest.fail("empty channel reached model"))
    image = np.full((32, 32), np.nan, np.float32)
    for policy in ("preserve", "fill"):
        result = runner.run_array(image, normalize="auto", nan_policy=policy, warn_domain=False)
        for plane in result.values() if isinstance(result, dict) else [result]:
            assert plane.shape == image.shape
            if policy == "preserve":
                assert np.isnan(plane).all()
            else:
                assert (plane == 0).all()
        assert runner.last_effective_cond is None and not runner.last_guardrails


def test_floor_ignores_glitch_but_respects_signed_sky(pipeline):
    sky = np.random.default_rng(121).normal(0.25, 0.004, (64, 64)).astype(np.float32)
    sky[0, 0] = -1.0
    _, sigma = estimate_sky_stats(sky)
    runner = pipeline.get_runner("starsep")
    kwargs = dict(normalize="auto", tile_size=64, warn_domain=False)
    out = runner.run_array(sky, **kwargs)
    assert out["starless"].min() >= np.percentile(sky, 0.1) - 2 * sigma - 1e-6
    assert "starsep_floor" in runner.last_guardrails
    np.testing.assert_array_equal(out["starless"] + out["stars"], sky)
    signed = runner.run_array(sky - 0.26, **kwargs)
    assert signed["starless"].min() < 0
    assert not runner.last_guardrails


def test_domain_override_and_empty_channel_do_not_disable_sharpening(pipeline):
    runner = pipeline.get_runner("deconv")
    ramp = np.tile(np.linspace(0.15, 0.60, 128, dtype=np.float32), (128, 1))
    image = np.stack([ramp, np.full_like(ramp, np.nan)])
    kwargs = dict(normalize="auto", tile_size=128, warn_domain=False)
    runner.run_array(image, **kwargs)
    assert runner.last_domain_check.is_likely_stretched
    assert runner.last_effective_cond == pytest.approx((1, 0.3825, 0.2925))
    runner.run_array(image, domain_mode="linear", **kwargs)
    assert runner.last_effective_cond == (1, 0.85, 0.65)
    assert not runner.last_guardrails
    linear = np.random.default_rng(121).normal(0.05, 0.002, ramp.shape).astype(np.float32)
    linear[::8, ::8] += 0.5
    runner.run_array(linear, domain_mode="stretched", **kwargs)
    assert not runner.last_domain_check.is_likely_stretched
    assert runner.last_effective_cond == pytest.approx((1, 0.3825, 0.2925))
    assert runner._torch_wrapper.model.cond == pytest.approx(runner.last_effective_cond)
    assert "stretched_damping" in runner.last_guardrails
    runner.run_array(linear, domain_mode="stretched", normalize="none", tile_size=128)
    assert runner.last_effective_cond == pytest.approx((1, 0.3825, 0.2925))
    runner.run_array(linear, normalize="none", tile_size=128)
    assert runner.last_effective_cond == (1, 0.85, 0.65)
    assert not runner.last_guardrails


def test_pipeline_fits_provenance(pipeline, tmp_path: Path):
    raw = np.random.default_rng(121).normal(5000, 50, (64, 64)).astype(np.float32)
    raw[0, 0] = np.nan
    paths = {name: tmp_path / f"{name}.fits" for name in ("denoise", "deconv", "starless", "stars")}
    kwargs = dict(tile_size=64, nan_policy="fill", domain_mode="linear")
    with pytest.warns(UserWarning, match="Low dynamic SNR"):
        pipeline.denoise(raw, output_path=paths["denoise"], **kwargs)
        pipeline.deconv(AstroImage(data=raw[None], was_2d=True), output_path=paths["deconv"], **kwargs)
        pipeline.starsep(raw, starless_path=paths["starless"], stars_path=paths["stars"], **kwargs)
    for name, path in paths.items():
        result = read_fits(path)
        assert np.isfinite(result.data).all()
        history = " ".join(result.header["HISTORY"])
        assert "nan_policy=fill" in history and "domain_mode=linear" in history
        if name == "deconv":
            effective = pipeline.get_runner(name).last_effective_cond
            assert f"effective_cond=({effective[0]:.9g},0,0)" in history
            assert "guardrails=low_snr_damping,deconv_bounds" in history
        elif name == "denoise":
            assert "effective_cond=(1,0.65)" in history and "guardrails=none" in history
        else:
            assert "guardrails=starsep_floor" in history
            assert "effective_cond" not in history


def test_bright_star_halos_no_wraparound():
    from openastroai.optics.halos import apply_bright_star_halos

    src = np.zeros((1, 64, 64), dtype=np.float32)
    src[0, 2, 2] = 10.0
    out = apply_bright_star_halos(src, halo_strength=0.2, halo_radius_px=8.0, flux_threshold=2.0, xp=np, dtype="float32")
    assert out.shape == src.shape and out.dtype == np.float32
    near_peak = float(np.max(out[0, :12, :12] - src[0, :12, :12]))
    opp_peak = float(np.max(np.abs(out[0, -6:, -6:] - src[0, -6:, -6:])))
    assert near_peak > 1e-4
    assert (opp_peak / near_peak) < 1e-6


def test_tiling_edge_cases_and_validation():
    from openastroai.export.tiling import TiledDenoiser, TiledStarSeparator

    identity_tile = lambda x: x
    td = TiledDenoiser(identity_tile, tile_size=16, overlap=4, guard_margin=0)
    td_guard = TiledDenoiser(identity_tile, tile_size=64, overlap=24, guard_margin=8)
    ts = TiledStarSeparator(lambda x: x * np.float32(0.5), tile_size=16, overlap=4)

    for h, w in [(1, 1), (1, 19), (19, 1), (17, 23), (73, 89)]:
        arr = np.linspace(0.1, 1.0, h * w, dtype=np.float32).reshape(1, h, w)
        np.testing.assert_allclose(td.run(arr), arr, atol=1e-6)
        if h >= 2 and w >= 2:
            np.testing.assert_allclose(td_guard.run(arr), arr, atol=1e-6)
        sep = ts.run_separate(arr)
        np.testing.assert_allclose(sep["starless"] + sep["stars"], arr, atol=1e-6)

    const_img = np.full((1, 16, 16), 0.25, dtype=np.float32)
    np.testing.assert_allclose(td.run(const_img), const_img, atol=1e-6)

    for bad_shape in [(1, 0, 16), (1, 16, 0)]:
        empty = np.zeros(bad_shape, dtype=np.float32)
        with pytest.raises(ValueError, match="non-empty"):
            td.run(empty)
        with pytest.raises(ValueError, match="non-empty"):
            ts.run_separate(empty)


def test_cli_domain_mode_nan_policy_and_provenance(tmp_path: Path, capsys):
    import json

    from openastroai import cli
    from openastroai.models import (
        AstroDeconvConfig,
        AstroDeconvNAFNet,
        AstroDenoiseConfig,
        AstroDenoiseNAFNet,
        AstroStarSepConfig,
        AstroStarSepNet,
    )

    den_ckpt = tmp_path / "den.pt"
    sep_ckpt = tmp_path / "sep.pt"
    dec_ckpt = tmp_path / "dec.pt"
    den_cfg = AstroDenoiseConfig.from_preset("tiny")
    sep_cfg = AstroStarSepConfig.from_preset("tiny")
    dec_cfg = AstroDeconvConfig.from_preset("tiny")
    torch.save({"config": den_cfg.__dict__, "model_state_dict": AstroDenoiseNAFNet(den_cfg).eval().state_dict()}, den_ckpt)
    torch.save({"config": sep_cfg.__dict__, "model_state_dict": AstroStarSepNet(sep_cfg).eval().state_dict()}, sep_ckpt)
    torch.save({"config": dec_cfg.__dict__, "model_state_dict": AstroDeconvNAFNet(dec_cfg).eval().state_dict()}, dec_ckpt)

    inp_npy = tmp_path / "in.npy"
    img = np.random.default_rng(121).normal(5000.0, 50.0, (64, 64)).astype(np.float32)
    img[::12, ::12] += 2000.0
    img[0, 0] = np.nan
    np.save(inp_npy, img)

    rc = cli.main([
        "denoise", str(inp_npy), "-o", str(tmp_path / "den_out.npy"),
        "--model", str(den_ckpt), "--backend", "pytorch", "--tile-size", "64", "--overlap", "8",
        "--domain-mode", "linear", "--nan-policy", "preserve",
    ])
    assert rc == 0
    den_payload = json.loads(capsys.readouterr().out)
    assert den_payload["domain_mode"] == "linear"
    assert den_payload["nan_policy"] == "preserve"
    assert den_payload["effective_cond"] == [1.0, 0.65]
    assert np.isnan(np.load(tmp_path / "den_out.npy")[0, 0])

    rc = cli.main([
        "starsep", str(inp_npy), "--starless", str(tmp_path / "sl.npy"), "--stars", str(tmp_path / "st.npy"),
        "--model", str(sep_ckpt), "--backend", "pytorch", "--tile-size", "64", "--overlap", "8",
        "--nan-policy", "fill",
    ])
    assert rc == 0
    sep_payload = json.loads(capsys.readouterr().out)
    assert sep_payload["nan_policy"] == "fill"
    assert "starsep_floor" in sep_payload["guardrails"]
    assert np.all(np.isfinite(np.load(tmp_path / "sl.npy")))
    assert np.all(np.isfinite(np.load(tmp_path / "st.npy")))

    rc = cli.main([
        "deconv", str(inp_npy), "-o", str(tmp_path / "dec_out.npy"),
        "--model", str(dec_ckpt), "--backend", "pytorch", "--tile-size", "64", "--overlap", "16", "--guard-margin", "4",
        "--domain-mode", "stretched",
    ])
    assert rc == 0
    dec_payload = json.loads(capsys.readouterr().out)
    assert dec_payload["domain_mode"] == "stretched"
    assert "stretched_damping" in dec_payload["guardrails"]
    assert "deconv_bounds" in dec_payload["guardrails"]
    assert dec_payload["effective_cond"] == pytest.approx([1.0, 0.85 * 0.45, 0.65 * 0.45])
