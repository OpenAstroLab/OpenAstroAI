"""Runtime guardrails, stretched/low-SNR damping, RGB policy, co-gate guard, and CLI provenance tests."""

from __future__ import annotations

import importlib.util
import json
import numpy as np
import pytest
import torch
import warnings
from dataclasses import asdict
from openastroai.cli import main as cli_main
from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import (
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    generate_scientific_report,
    measure_rgb_star_color_preservation,
)
from openastroai.eval.report import generate_scientific_report
from openastroai.export import build_release_manifest, export_coreml, export_onnx
from openastroai.io import (
    AstroImage,
    detect_input_domain,
    estimate_sky_stats,
    read_fits,
    save_astro_image,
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
    warm_start_state_dict,
)
from openastroai.optics import apply_bright_star_halos, apply_long_diffraction_spikes
from openastroai.runtime import AstroModelRunner, AstroPipeline
from pathlib import Path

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


def test_deconv_runner_low_snr_ceiling_guardrail(tmp_path: Path) -> None:
    cfg = AstroDeconvConfig.from_preset("tiny", in_channels=1, asinh_scale=0.05)
    model = AstroDeconvNAFNet(cfg).eval()
    # Bias final head upward so an unguarded pass would overshoot low-SNR input dramatically
    with torch.no_grad():
        model.ending.bias.fill_(2.5)
    ckpt_path = tmp_path / "tiny_deconv_spike.pt"
    torch.save({"config": cfg.__dict__, "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(11)
    dark_corner = np.clip(0.025 + rng.normal(0.0, 0.008, size=(128, 128)), 0.008, 0.09).astype(np.float32)
    dark_corner[48, 48] = 0.085
    bg, sig = estimate_sky_stats(dark_corner)

    runner = AstroModelRunner(task="deconv", model_path=ckpt_path, backend="pytorch")
    unguarded = runner.run_array(
        dark_corner,
        cond=(1.0, 0.85, 0.65),
        tile_size=128,
        overlap=32,
        guard_margin=16,
        normalize="none",
        warn_domain=False,
    )
    assert isinstance(unguarded, np.ndarray)
    assert float(unguarded.max()) > 2.0 * float(dark_corner.max())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        guarded = runner.run_array(
            dark_corner,
            cond=(1.0, 0.85, 0.65),
            tile_size=128,
            overlap=32,
            guard_margin=16,
            normalize="auto",
            warn_domain=True,
        )
    assert isinstance(guarded, np.ndarray)
    assert runner.last_domain_check is not None
    assert runner.last_domain_check.dynamic_snr < 12.0
    assert any("Low dynamic SNR" in str(w.message) for w in caught)

    hi_cap = float(dark_corner.max()) + 0.25 * max(float(dark_corner.max()) - bg, 0.0)
    lo_cap = float(dark_corner.min()) - 3.0 * sig
    assert float(guarded.max()) <= hi_cap + 1e-5
    assert float(guarded.min()) >= lo_cap - 1e-5


def test_deconv_runner_stretched_input_damping_and_bounds(tmp_path: Path, monkeypatch) -> None:
    cfg = AstroDeconvConfig.from_preset("tiny")
    model = AstroDeconvNAFNet(cfg).eval()
    with torch.no_grad():
        model.ending.bias.fill_(2.5)
    ckpt_path = tmp_path / "deconv_tiny.pt"
    torch.save({"config": cfg.__dict__, "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(1201)
    # Pre-stretched non-linear image: bright nebula ramp lifts median well above dark corner while keeping SNR >= 15
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    img = (0.15 + 0.45 * (xx / 127.0) + rng.normal(0.0, 0.002, size=(128, 128))).astype(np.float32)
    img += (0.40 * np.exp(-((yy - 64) ** 2 + (xx - 64) ** 2) / (2.0 * 2.5 ** 2))).astype(np.float32)

    bg_in, sig_in = estimate_sky_stats(img)
    runner = AstroModelRunner(task="deconv", model_path=ckpt_path, backend="pytorch")

    unguarded = runner.run_array(
        img,
        cond=(0.6, 0.85, 0.85),
        tile_size=128,
        overlap=0,
        guard_margin=0,
        normalize="none",
        warn_domain=False,
    )
    assert float(np.max(unguarded)) > 2.0 * float(np.max(img))

    captured_conds: list[tuple[float, float, float]] = []
    orig_forward = AstroDeconvNAFNet.forward_tensor

    def _spy(self_m: AstroDeconvNAFNet, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        captured_conds.append(tuple(float(v) for v in cond[0].detach().cpu().tolist()))
        return orig_forward(self_m, x, cond)

    monkeypatch.setattr(AstroDeconvNAFNet, "forward_tensor", _spy)

    out = runner.run_array(
        img,
        cond=(0.6, 0.85, 0.85),
        tile_size=128,
        overlap=0,
        guard_margin=0,
        normalize="auto",
    )
    assert runner.last_domain_check is not None
    assert runner.last_domain_check.is_likely_stretched is True
    assert runner.last_domain_check.dynamic_snr >= 15.0
    assert captured_conds
    assert np.allclose(captured_conds[-1], (0.6, 0.85 * 0.45, 0.85 * 0.45), atol=1e-5)

    # Stretched output bounds clamp: [min_in - 3*sig, max_in + 0.25*(max_in - bg)]
    lo = float(np.min(img)) - 3.0 * sig_in
    hi = float(np.max(img)) + 0.25 * max(float(np.max(img)) - bg_in, 0.0)
    assert np.all(np.isfinite(out))
    assert float(np.min(out)) >= lo - 1e-5
    assert float(np.max(out)) <= hi + 1e-5


def test_starsep_runner_positive_floor_clamp_and_reversibility(tmp_path: Path) -> None:
    cfg = AstroStarSepConfig.from_preset("tiny")
    model = AstroStarSepNet(cfg).eval()
    ckpt_path = tmp_path / "starsep_tiny.pt"
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict()}, ckpt_path)

    rng = np.random.default_rng(1202)
    img = (0.25 + rng.normal(0.0, 0.004, size=(128, 128))).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    img += (1.20 * np.exp(-((yy - 64) ** 2 + (xx - 64) ** 2) / (2.0 * 2.0 ** 2))).astype(np.float32)
    assert float(np.min(img)) > 0.0

    _, sig_in = estimate_sky_stats(img)
    runner = AstroModelRunner(task="starsep", model_path=ckpt_path, backend="pytorch")
    res = runner.run_array(
        img,
        tile_size=128,
        overlap=0,
        guard_margin=0,
        normalize="auto",
    )
    starless = res["starless"]
    stars = res["stars"]

    expected_floor = max(0.0, float(np.min(img)) - 2.0 * sig_in)
    assert float(np.min(starless)) >= expected_floor - 1e-6
    assert float(np.max(np.abs((starless + stars) - img))) < 1e-5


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


def test_v301_hardening_psf_none_cogate_guard_cli_and_manifest_sha_check(tmp_path: Path) -> None:
    """Verify v3.0.1 hardening fixes: psf_map=None fallback, stretched co_gate guard, CLI flag, and report SHA check."""
    dec = AstroDeconvNAFNet(
        AstroDeconvConfig.from_preset("tiny", in_channels=3, psf_prior_channels=3, correct_only_adapter=True)
    ).eval()
    x3 = torch.rand(1, 3, 64, 64) + 0.05
    with torch.no_grad():
        out_none = dec(x3, correct_only=True, psf_map=None)
        out_zero = dec(x3, correct_only=True, psf_map=torch.zeros_like(x3))
    assert out_none.shape == x3.shape
    assert float((out_none - out_zero).abs().max().item()) < 1e-6

    dec_pt = tmp_path / "deconv_rgb_psf_v2.pt"
    torch.save({"config": dec.config.__dict__, "model_state_dict": dec.state_dict()}, dec_pt)
    pipe_dec = AstroPipeline(deconv_rgb_model=dec_pt, backend="pytorch", device="cpu")
    img_rgb = np.random.default_rng(7).uniform(0.05, 0.9, size=(3, 64, 64)).astype(np.float32)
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

    den = AstroDenoiseNAFNet(AstroDenoiseConfig.from_preset("tiny", in_channels=1, cond_in_dim=3)).eval()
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

    rdir = tmp_path / "reports"
    rdir.mkdir()
    (rdir / "phase1_denoise_eval.json").write_text(json.dumps({
        "checkpoint_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "device": "CPU",
        "suite": {"psnr_gain_asinh_db": 4.0, "cal_median_signed_phot_bias_pct": 0.1, "cal_phot_r2": 0.995},
    }), encoding="utf-8")
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({
        "models": {"denoise": {"artifacts": {"pytorch": {"sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}}}
    }), encoding="utf-8")
    res_fail = generate_scientific_report(rdir, manifest_path=manifest_p)
    assert res_fail["all_passed"] is False
    assert any(c["phase"] == "Provenance (SHA Match)" and not c["passed"] for c in res_fail["checks"])

    manifest_p.write_text(json.dumps({
        "models": {"denoise": {"artifacts": {"pytorch": {"sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}}
    }), encoding="utf-8")
    res_ok = generate_scientific_report(rdir, manifest_path=manifest_p)
    assert res_ok["all_passed"] is True

    manifest_p.write_text(json.dumps({"models": {"denoise": {"artifacts": {"pytorch": {}}}}}), encoding="utf-8")
    res_missing = generate_scientific_report(rdir, manifest_path=manifest_p)
    assert res_missing["all_passed"] is False
    assert any(c["value"] == "MANIFEST_SHA_MISSING" and not c["passed"] for c in res_missing["checks"])
