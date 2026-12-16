"""Background galaxy truth bank derived from ``obscu.mock_galaxies`` and ``obscu.photometry``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from obscu._common import backend_name, get_array_module, resolve_dtype, to_backend, to_numpy
from obscu.mock_galaxies import make_synthetic_subhalo_catalog, populate_hod
from obscu.photometry import synthesize_photometry


@dataclass
class ObsCUGalaxyBank:
    """Pre-rendered Sersic/exponential galaxy stamp bank backed by ``ObsCU`` truth catalogs.

    Provides realistic fluxes (from AB apparent magnitudes), half-light radii, and
    known intrinsic ellipticities ``(e1, e2)`` for ground-truth deep-field injection
    and downstream weak-lensing / photometric fidelity benchmarks.
    """

    stamps: Any
    fluxes: Any
    e1: Any
    e2: Any
    half_light_px: Any
    ab_mag: Any
    stamp_size: int
    backend: str

    @classmethod
    def build(
        cls,
        *,
        n_bank: int = 64,
        stamp_size: int = 17,
        n_halos: int = 1200,
        redshift: float = 0.6,
        survey: str = "LSST",
        band: str = "r",
        seed: int = 42,
        backend: str = "auto",
        dtype: str = "float32",
        include_compact_cores: bool = True,
        resolved_mode: bool = False,
    ) -> "ObsCUGalaxyBank":
        """Generate a galaxy stamp bank using ``ObsCU`` subhalo/HOD/photometry models."""
        if stamp_size % 2 == 0 or stamp_size < 5:
            raise ValueError(f"stamp_size must be an odd integer >= 5, got {stamp_size}")

        xp = get_array_module(backend)
        dt = resolve_dtype(dtype, xp)
        bname = backend_name(xp)

        subhalos = make_synthetic_subhalo_catalog(
            n_halos=n_halos,
            box_mpc=120.0,
            z=redshift,
            seed=seed,
        )
        mock = populate_hod(
            subhalos,
            seed=seed + 1,
            backend="numpy",
            dtype="float64",
        )
        phot = synthesize_photometry(mock, survey=survey, bands=[band])

        mags = np.asarray(phot[band], dtype=np.float64)
        stellar_mass = np.asarray(to_numpy(mock.stellar_mass), dtype=np.float64)

        valid = np.isfinite(mags) & np.isfinite(stellar_mass) & (stellar_mass > 0.0)
        if int(np.sum(valid)) < n_bank:
            raise RuntimeError(
                f"ObsCU mock catalog produced only {int(np.sum(valid))} valid galaxies (< {n_bank})"
            )

        valid_idx = np.flatnonzero(valid)
        rng = np.random.default_rng(seed + 2)
        chosen = rng.choice(valid_idx, size=n_bank, replace=False)

        sel_mag = mags[chosen]
        sel_mstar = stellar_mass[chosen]

        # Convert AB magnitude difference relative to reference mag_ref=22.0 into linear flux
        rel_flux = 10.0 ** (-0.4 * (sel_mag - 22.0))
        rel_flux = np.clip(rel_flux, 0.05, 8.0)

        # Empirical size-mass scaling mapped onto pixel scale (~0.5-1.5 arcsec/px)
        r_e_px = np.clip(1.1 + 0.45 * (np.log10(np.maximum(sel_mstar, 1e8)) - 10.0), 0.7, 3.2)

        # Intrinsic weak-lensing shape dispersion sigma_e ~ 0.25 per component
        angle = rng.uniform(0.0, np.pi, size=n_bank)
        ell_mag = np.clip(rng.rayleigh(0.24, size=n_bank), 0.0, 0.65)
        e1_np = ell_mag * np.cos(2.0 * angle)
        e2_np = ell_mag * np.sin(2.0 * angle)

        # Render normalized Sersic-like (n=1..2.5) 2D galaxy profiles in NumPy, then transfer to xp
        half = stamp_size // 2
        yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
        stamps_np = np.empty((n_bank, stamp_size, stamp_size), dtype=np.float64)

        sersic_n = np.clip(1.0 + 0.5 * (np.log10(np.maximum(sel_mstar, 1e8)) - 9.5), 1.0, 2.5)
        if resolved_mode:
            # Resolved ObsCU galaxies with 5x5 sub-pixel oversampling + softened seeing core
            r_bulge = rng.uniform(3.2, 6.0, size=n_bank)
            sersic_n = rng.uniform(1.5, 3.0, size=n_bank)
            r_disk = rng.uniform(8.0, 16.0, size=n_bank)
            r_core = rng.uniform(1.2, 2.2, size=n_bank)
            bulge_frac = rng.uniform(0.20, 0.55, size=n_bank)
            rel_flux = np.clip(rel_flux * 8.0, 6.0, 32.0)
            ell_mag = np.clip(ell_mag, 0.10, 0.65)
            e1_np = ell_mag * np.cos(2.0 * angle)
            e2_np = ell_mag * np.sin(2.0 * angle)
            if include_compact_cores and n_bank >= 8:
                n_compact = max(1, n_bank // 4)
                compact_idx = np.arange(0, n_compact)
                r_bulge[compact_idx] = rng.uniform(3.0, 4.2, size=n_compact)
                r_disk[compact_idx] = rng.uniform(7.5, 12.0, size=n_compact)
                sersic_n[compact_idx] = rng.uniform(2.2, 3.2, size=n_compact)
                r_core[compact_idx] = rng.uniform(0.95, 1.4, size=n_compact)
                bulge_frac[compact_idx] = rng.uniform(0.45, 0.65, size=n_compact)
                rel_flux[compact_idx] = rng.uniform(12.0, 32.0, size=n_compact)
            r_e_px = bulge_frac * r_bulge + (1.0 - bulge_frac) * r_disk
            os_factor = 5
            coords_os = np.linspace(-half - 0.4, half + 0.4, stamp_size * os_factor, dtype=np.float64)
            yy_os, xx_os = np.meshgrid(coords_os, coords_os, indexing="ij")
        elif include_compact_cores and n_bank >= 8:
            # Make ~25% of stamps adversarial compact bright galaxy nuclei (de Vaucouleurs n=2.5..4.0)
            n_compact = max(1, n_bank // 4)
            compact_idx = np.arange(0, n_compact)
            r_e_px[compact_idx] = rng.uniform(1.3, 2.8, size=n_compact)
            sersic_n[compact_idx] = rng.uniform(2.5, 4.0, size=n_compact)
            rel_flux[compact_idx] = rng.uniform(2.0, 9.0, size=n_compact)
            ell_mag[compact_idx] = rng.uniform(0.10, 0.55, size=n_compact)
            e1_np[compact_idx] = ell_mag[compact_idx] * np.cos(2.0 * angle[compact_idx])
            e2_np[compact_idx] = ell_mag[compact_idx] * np.sin(2.0 * angle[compact_idx])

        bn_disk = 2.0 * 1.0 - 1.0 / 3.0
        for i in range(n_bank):
            cos_a = np.cos(angle[i])
            sin_a = np.sin(angle[i])
            gx_grid = xx_os if resolved_mode else xx
            gy_grid = yy_os if resolved_mode else yy
            x_rot = cos_a * gx_grid + sin_a * gy_grid
            y_rot = -sin_a * gx_grid + cos_a * gy_grid
            q = (1.0 - ell_mag[i]) / (1.0 + ell_mag[i])
            q = max(q, 0.15)
            r_ell = np.sqrt((x_rot * np.sqrt(q)) ** 2 + (y_rot / np.sqrt(q)) ** 2)
            bn = 2.0 * sersic_n[i] - 1.0 / 3.0
            if resolved_mode:
                r_soft = np.sqrt(r_ell * r_ell + r_core[i] * r_core[i])
                prof_bulge = np.exp(-bn * ((r_soft / r_bulge[i]) ** (1.0 / sersic_n[i]) - 1.0))
                prof_bulge /= np.maximum(np.sum(prof_bulge), 1e-12)
                prof_disk = np.exp(-bn_disk * (r_soft / r_disk[i] - 1.0))
                prof_disk /= np.maximum(np.sum(prof_disk), 1e-12)
                prof_os = bulge_frac[i] * prof_bulge + (1.0 - bulge_frac[i]) * prof_disk
                prof = prof_os.reshape(stamp_size, os_factor, stamp_size, os_factor).mean(axis=(1, 3))
            else:
                prof = np.exp(-bn * ((np.maximum(r_ell / r_e_px[i], 1e-3)) ** (1.0 / sersic_n[i]) - 1.0))
            prof /= np.maximum(np.sum(prof), 1e-12)
            stamps_np[i] = prof * rel_flux[i]

        return cls(
            stamps=to_backend(stamps_np, xp, dtype=dt),
            fluxes=to_backend(rel_flux, xp, dtype=dt),
            e1=to_backend(e1_np, xp, dtype=dt),
            e2=to_backend(e2_np, xp, dtype=dt),
            half_light_px=to_backend(r_e_px, xp, dtype=dt),
            ab_mag=to_backend(sel_mag, xp, dtype=dt),
            stamp_size=int(stamp_size),
            backend=bname,
        )
