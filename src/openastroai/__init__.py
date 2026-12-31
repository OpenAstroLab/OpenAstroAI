"""OpenAstroAI: Open-source astrophotography restoration AI engine.

Top-level attributes are loaded lazily via PEP 562 ``__getattr__`` so lightweight
zero-PyTorch subpackages (``openastroai.heuristics``, ``openastroai.io``,
``openastroai.optics``) can be imported in torch-free environments such as AstroLab.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "3.0.1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # data
    "AstroDegradationConfig": (".data", "AstroDegradationConfig"),
    "OnlineAstroPairGenerator": (".data", "OnlineAstroPairGenerator"),
    "ScientificPatchBank": (".data", "ScientificPatchBank"),
    # eval
    "benchmark_60mp_seamless_tiling": (".eval", "benchmark_60mp_seamless_tiling"),
    "evaluate_corner_coma_stress_test": (".eval", "evaluate_corner_coma_stress_test"),
    "evaluate_deconv_suite": (".eval", "evaluate_deconv_suite"),
    "evaluate_denoise_suite": (".eval", "evaluate_denoise_suite"),
    "evaluate_real_fits_injection": (".eval", "evaluate_real_fits_injection"),
    "evaluate_starsep_suite": (".eval", "evaluate_starsep_suite"),
    "generate_scientific_report": (".eval", "generate_scientific_report"),
    "inject_synthetic_stars": (".eval", "inject_synthetic_stars"),
    "measure_local_annular_bg_bias": (".eval", "measure_local_annular_bg_bias"),
    "measure_object_shape": (".eval", "measure_object_shape"),
    "measure_rgb_star_color_preservation": (".eval", "measure_rgb_star_color_preservation"),
    "multiscale_tgv_denoise": (".eval", "multiscale_tgv_denoise"),
    # export
    "TiledDenoiser": (".export", "TiledDenoiser"),
    "TiledStarSeparator": (".export", "TiledStarSeparator"),
    "build_release_manifest": (".export", "build_release_manifest"),
    "export_coreml": (".export", "export_coreml"),
    "export_onnx": (".export", "export_onnx"),
    # heuristics (zero-torch)
    "BrightStarResidualConfig": (".heuristics", "BrightStarResidualConfig"),
    "BrightStarResidualResult": (".heuristics", "BrightStarResidualResult"),
    "StarMorphology": (".heuristics", "StarMorphology"),
    "StructuredNoiseDiagnostics": (".heuristics", "StructuredNoiseDiagnostics"),
    "diagnose_structured_noise": (".heuristics", "diagnose_structured_noise"),
    "estimate_psf_field_sparse_gp": (".heuristics", "estimate_psf_field_sparse_gp"),
    "extract_isolated_star_morphologies": (".heuristics", "extract_isolated_star_morphologies"),
    "subtract_bright_star_residuals": (".heuristics", "subtract_bright_star_residuals"),
    # io (zero-torch)
    "AstroImage": (".io", "AstroImage"),
    "DomainCheckResult": (".io", "DomainCheckResult"),
    "LinearNormParams": (".io", "LinearNormParams"),
    "PSFEstimate": (".io", "PSFEstimate"),
    "PSFFieldEstimate": (".io", "PSFFieldEstimate"),
    "denormalize_linear_astro": (".io", "denormalize_linear_astro"),
    "detect_input_domain": (".io", "detect_input_domain"),
    "estimate_image_psf": (".io", "estimate_image_psf"),
    "estimate_psf_field": (".io", "estimate_psf_field"),
    "estimate_sky_stats": (".io", "estimate_sky_stats"),
    "load_astro_image": (".io", "load_astro_image"),
    "normalize_linear_astro": (".io", "normalize_linear_astro"),
    "read_fits": (".io", "read_fits"),
    "save_asinh_preview_png": (".io", "save_asinh_preview_png"),
    "save_astro_image": (".io", "save_astro_image"),
    "write_fits": (".io", "write_fits"),
    # losses
    "DeconvCompositeLoss": (".losses", "DeconvCompositeLoss"),
    "DenoiseCompositeLoss": (".losses", "DenoiseCompositeLoss"),
    "StarSepCompositeLoss": (".losses", "StarSepCompositeLoss"),
    "WaveletScattering2D": (".losses", "WaveletScattering2D"),
    "WaveletScattering2DLoss": (".losses", "WaveletScattering2DLoss"),
    # models
    "AstroDeconvConfig": (".models", "AstroDeconvConfig"),
    "AstroDeconvNAFNet": (".models", "AstroDeconvNAFNet"),
    "AstroDenoiseConfig": (".models", "AstroDenoiseConfig"),
    "AstroDenoiseNAFNet": (".models", "AstroDenoiseNAFNet"),
    "AstroStarSepConfig": (".models", "AstroStarSepConfig"),
    "AstroStarSepNet": (".models", "AstroStarSepNet"),
    "inflate_mono_to_rgb_state_dict": (".models", "inflate_mono_to_rgb_state_dict"),
    # optics (zero-torch)
    "WaveOpticsPSFConfig": (".optics", "WaveOpticsPSFConfig"),
    "WaveOpticsPSFGenerator": (".optics", "WaveOpticsPSFGenerator"),
    # runtime
    "AstroModelRunner": (".runtime", "AstroModelRunner"),
    "AstroPipeline": (".runtime", "AstroPipeline"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    module = importlib.import_module(mod_name, __name__)
    val = getattr(module, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
