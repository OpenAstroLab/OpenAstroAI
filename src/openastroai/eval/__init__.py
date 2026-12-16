"""Scientific fidelity evaluation & traditional baselines."""

from .baselines import multiscale_tgv_denoise
from .deconv import (
    evaluate_corner_coma_stress_test,
    evaluate_deconv_low_snr_stress_test,
    evaluate_deconv_suite,
    measure_object_shape,
)
from .photometry import (
    compute_psnr_db,
    evaluate_denoise_suite,
    generate_photometry_benchmark_batch,
    measure_aperture_fluxes,
)
from .real_injection import (
    evaluate_real_fits_injection,
    inject_synthetic_stars,
    measure_local_annular_bg_bias,
    measure_rgb_star_color_preservation,
)
from .report import generate_scientific_report
from .starsep import (
    benchmark_60mp_seamless_tiling,
    evaluate_starsep_dense_halo_stress_test,
    evaluate_starsep_suite,
)

__all__ = [
    "benchmark_60mp_seamless_tiling",
    "compute_psnr_db",
    "evaluate_corner_coma_stress_test",
    "evaluate_deconv_low_snr_stress_test",
    "evaluate_deconv_suite",
    "evaluate_denoise_suite",
    "evaluate_real_fits_injection",
    "evaluate_starsep_dense_halo_stress_test",
    "evaluate_starsep_suite",
    "generate_photometry_benchmark_batch",
    "generate_scientific_report",
    "inject_synthetic_stars",
    "measure_aperture_fluxes",
    "measure_local_annular_bg_bias",
    "measure_object_shape",
    "measure_rgb_star_color_preservation",
    "multiscale_tgv_denoise",
]
