"""Zero-PyTorch Heuristic Learning modules (explicit physical geometry + lightweight classical statistics)."""

from .bright_star_residual import (
    BrightStarResidualConfig,
    BrightStarResidualResult,
    subtract_bright_star_residuals,
)
from .noise_diagnostics import (
    StructuredNoiseDiagnostics,
    diagnose_structured_noise,
)
from .psf_sparse_gp import (
    StarMorphology,
    estimate_psf_field_sparse_gp,
    extract_isolated_star_morphologies,
)

__all__ = [
    "BrightStarResidualConfig",
    "BrightStarResidualResult",
    "StarMorphology",
    "StructuredNoiseDiagnostics",
    "diagnose_structured_noise",
    "estimate_psf_field_sparse_gp",
    "extract_isolated_star_morphologies",
    "subtract_bright_star_residuals",
]
