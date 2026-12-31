"""Unified local inference SDK (PyTorch / ONNX Runtime / CoreML) for OpenAstroAI and AstroLab."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
import textwrap
from typing import Any, Sequence
import warnings

import numpy as np
import torch

from .export.manifest import _CANONICAL_FILES, compute_sha256
from .export.onnx_export import TASK_SPECS, load_model_from_checkpoint, wrap_for_export
from .export.tiling import TiledDenoiser, TiledStarSeparator
from .io import (
    AstroImage,
    DomainCheckResult,
    PSFFieldEstimate,
    denormalize_linear_astro,
    detect_input_domain,
    estimate_psf_field,
    load_astro_image,
    normalize_linear_astro,
    save_astro_image,
)
from .io.fits_io import _format_history_cards
from .io.normalize import _fill_nonfinite


def _infer_backend(model_path: Path, backend: str) -> str:
    norm = backend.lower()
    if norm != "auto":
        if norm not in ("pytorch", "onnx", "coreml"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'pytorch', 'onnx', or 'coreml'")
        return norm
    name_low = model_path.name.lower()
    if name_low.endswith(".mlpackage") or model_path.is_dir():
        return "coreml"
    if name_low.endswith(".onnx"):
        return "onnx"
    if name_low.endswith((".pt", ".pth", ".bin")):
        return "pytorch"
    raise ValueError(f"Cannot infer model backend from path {model_path}")


def _resolve_torch_device(device: str) -> torch.device:
    norm = device.lower()
    if norm == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(norm)


def _onnx_providers(device: str) -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    norm = device.lower()
    if norm == "cpu":
        return ["CPUExecutionProvider"]
    priority = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    chosen = [p for p in priority if p in available]
    return chosen if chosen else ["CPUExecutionProvider"]


def _star_residual(image: np.ndarray, starless: np.ndarray) -> np.ndarray:
    """Adjust rounded splits in place so float32 addition reconstructs the image."""
    stars = image - starless
    mismatch = (starless + stars) != image
    if mismatch.any():
        # Recompute the smaller term from the rounded residual. Severe
        # cancellation can make the requested split unrepresentable. In
        # that case assign the signal to the plane with the matching sign.
        target = image[mismatch]
        corrected = target - stars[mismatch]
        exact = corrected + stars[mismatch] == target
        fallback = np.where(np.signbit(target) == np.signbit(starless[mismatch]), target, 0.0)
        starless[mismatch] = np.where(exact, corrected, fallback)
        stars[mismatch] = target - starless[mismatch]
    return stars


class AstroModelRunner:
    """Single-model inference runner supporting PyTorch, ONNX Runtime, and CoreML."""

    def __init__(
        self,
        task: str,
        model_path: str | Path,
        *,
        backend: str = "auto",
        device: str = "auto",
        compute_units: str = "ALL",
    ) -> None:
        task_norm = task.lower()
        if task_norm not in TASK_SPECS:
            raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")
        self.task_key = task_norm
        self.spec = TASK_SPECS[task_norm]
        self.task = str(self.spec.get("base_task", task_norm))
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        self.model_name: str = self.model_path.name
        self.model_sha256: str = compute_sha256(self.model_path)

        self.backend = _infer_backend(self.model_path, backend)
        self.device_pref = device
        self.compute_units = compute_units
        self.static_tile_size: int | None = None
        self.in_channels: int = 1
        self.psf_prior_channels: int = 0
        self.cond_dim: int = int(self.spec["cond_dim"])
        self.last_domain_check: DomainCheckResult | None = None
        self.last_psf_field: PSFFieldEstimate | None = None
        self.last_psf_source: str | None = None
        self.last_effective_cond: tuple[float, ...] | None = None
        self.last_guardrails: tuple[str, ...] = ()
        self.last_bright_star_cleanup: Any = None

        self._torch_wrapper: torch.nn.Module | None = None
        self._torch_device: torch.device | None = None
        self._ort_session: Any = None
        self._mlmodel: Any = None

        if self.backend == "pytorch":
            self._torch_device = _resolve_torch_device(device)
            model = load_model_from_checkpoint(self.task_key, self.model_path, device=self._torch_device)
            cfg = getattr(model, "config", None)
            self.in_channels = int(getattr(cfg, "in_channels", 1))
            self.psf_prior_channels = int(getattr(cfg, "psf_prior_channels", 0))
            if self.cond_dim > 0 and hasattr(cfg, "cond_in_dim"):
                self.cond_dim = int(getattr(cfg, "cond_in_dim"))
            self._torch_wrapper = wrap_for_export(self.task_key, model).to(self._torch_device).eval()
        elif self.backend == "onnx":
            import onnxruntime as ort

            providers = _onnx_providers(device)
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
            img_name = self.spec["input_names"][0]
            cond_name = self.spec["input_names"][1] if len(self.spec["input_names"]) > 1 else None
            for inp in self._ort_session.get_inputs():
                if inp.name == img_name and len(inp.shape) >= 2 and isinstance(inp.shape[1], int):
                    self.in_channels = int(inp.shape[1])
                elif inp.name == "psf_map" and len(inp.shape) >= 2 and isinstance(inp.shape[1], int):
                    self.psf_prior_channels = int(inp.shape[1])
                elif cond_name is not None and inp.name == cond_name and len(inp.shape) >= 2 and isinstance(inp.shape[1], int):
                    self.cond_dim = int(inp.shape[1])
        elif self.backend == "coreml":
            import coremltools as ct

            cu_map = {
                "ALL": ct.ComputeUnit.ALL,
                "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
                "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
                "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
            }
            cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)
            self._mlmodel = ct.models.MLModel(str(self.model_path), compute_units=cu)
            spec_proto = self._mlmodel.get_spec()
            img_name = self.spec["input_names"][0]
            cond_name = self.spec["input_names"][1] if len(self.spec["input_names"]) > 1 else None
            for inp in spec_proto.description.input:
                if inp.name == img_name and inp.type.HasField("multiArrayType"):
                    shape = list(inp.type.multiArrayType.shape)
                    if len(shape) >= 4:
                        if int(shape[1]) > 0:
                            self.in_channels = int(shape[1])
                        if int(shape[-1]) > 0:
                            self.static_tile_size = int(shape[-1])
                elif inp.name == "psf_map" and inp.type.HasField("multiArrayType"):
                    shape = list(inp.type.multiArrayType.shape)
                    if len(shape) >= 2 and int(shape[1]) > 0:
                        self.psf_prior_channels = int(shape[1])
                elif cond_name is not None and inp.name == cond_name and inp.type.HasField("multiArrayType"):
                    shape = list(inp.type.multiArrayType.shape)
                    if len(shape) >= 2 and int(shape[1]) > 0:
                        self.cond_dim = int(shape[1])

    def resolve_tiling(
        self,
        *,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
    ) -> tuple[int, int, int]:
        """Resolve validated ``(tile_size, overlap, guard_margin)`` for this runner's backend."""
        defaults = dict(
            self.spec["coreml_tiling"] if self.backend == "coreml" else self.spec["default_tiling"]
        )
        if self.backend == "coreml" and self.static_tile_size is not None:
            ts = self.static_tile_size
            if tile_size is not None and int(tile_size) != ts:
                raise ValueError(
                    f"CoreML package {self.model_path.name} requires fixed tile_size={ts}, got {tile_size}"
                )
            if self.task == "deconv":
                if ts >= 640:
                    defaults = {"tile_size": ts, "overlap": 256, "guard_margin": 96}
                else:
                    defaults = {"tile_size": ts, "overlap": 160, "guard_margin": 48}
            else:
                defaults["tile_size"] = ts
        else:
            ts = int(tile_size) if tile_size is not None else int(defaults["tile_size"])

        ov = int(overlap) if overlap is not None else int(defaults["overlap"])
        gm = int(guard_margin) if guard_margin is not None else int(defaults["guard_margin"])
        if ts % 16 != 0:
            raise ValueError(f"tile_size ({ts}) must be a multiple of 16")
        if ov >= ts // 2:
            ov = max(0, (ts // 2 - 16) // 16 * 16)
        if gm > 0 and 2 * gm >= ov:
            gm = max(0, (ov // 2 - 16) // 16 * 16)
        return ts, ov, gm

    def run_tile(
        self,
        tile: np.ndarray,
        cond: Sequence[float] | None = None,
        psf_map: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run inference on a single ``(B, C, H, W)`` float32 tile with optional spatial ``psf_map``."""
        tile_f32 = np.ascontiguousarray(tile, dtype=np.float32)
        input_names = list(self.spec["input_names"])
        output_name = self.spec["output_names"][0]
        cond_dim = int(self.cond_dim)

        cond_arr: np.ndarray | None = None
        if cond_dim > 0:
            vals = list(self.spec["default_cond"]) if cond is None else [float(v) for v in cond]
            if self.task == "denoise" and cond_dim == 3 and len(vals) == 2:
                vals.append(0.0)
            elif self.task == "denoise" and cond_dim == 2 and len(vals) == 3:
                vals = vals[:2]
            if len(vals) != cond_dim:
                raise ValueError(f"Task {self.task!r} requires {cond_dim} conditioning values, got {len(vals)}")
            cond_arr = np.repeat(np.array([vals], dtype=np.float32), tile_f32.shape[0], axis=0)

        psf_f32: np.ndarray | None = None
        if self.psf_prior_channels > 0:
            if psf_map is None:
                psf_f32 = np.zeros(
                    (tile_f32.shape[0], self.psf_prior_channels, tile_f32.shape[2], tile_f32.shape[3]),
                    dtype=np.float32,
                )
            else:
                psf_f32 = np.ascontiguousarray(psf_map, dtype=np.float32)

        if self.backend == "pytorch":
            assert self._torch_wrapper is not None and self._torch_device is not None
            with torch.no_grad():
                t_img = torch.from_numpy(tile_f32).to(self._torch_device)
                if cond_arr is not None:
                    t_cond = torch.from_numpy(cond_arr).to(self._torch_device)
                    if psf_f32 is not None:
                        t_psf = torch.from_numpy(psf_f32).to(self._torch_device)
                        out = self._torch_wrapper(t_img, t_cond, t_psf)
                    else:
                        out = self._torch_wrapper(t_img, t_cond)
                else:
                    out = self._torch_wrapper(t_img)
                return np.ascontiguousarray(out.detach().cpu().numpy(), dtype=np.float32)

        if self.backend == "onnx":
            assert self._ort_session is not None
            feed = {input_names[0]: tile_f32}
            if cond_arr is not None:
                feed[input_names[1]] = cond_arr
            if psf_f32 is not None:
                feed["psf_map"] = psf_f32
            out = self._ort_session.run([output_name], feed)[0]
            return np.ascontiguousarray(out, dtype=np.float32)

        assert self._mlmodel is not None
        # CoreML static batch=1 wrapper: process batch items sequentially if batch > 1
        outputs: list[np.ndarray] = []
        for idx in range(tile_f32.shape[0]):
            feed = {input_names[0]: tile_f32[idx : idx + 1]}
            if cond_arr is not None:
                feed[input_names[1]] = cond_arr[idx : idx + 1]
            if psf_f32 is not None:
                feed["psf_map"] = psf_f32[idx : idx + 1]
            pred = self._mlmodel.predict(feed)[output_name]
            outputs.append(np.asarray(pred, dtype=np.float32))
        return np.ascontiguousarray(np.concatenate(outputs, axis=0), dtype=np.float32)

    def run_array(
        self,
        image: np.ndarray,
        *,
        cond: Sequence[float] | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
        batch_size: int = 1,
        normalize: str = "none",
        warn_domain: bool = True,
        nan_policy: str = "preserve",
        domain_mode: str = "auto",
        rgb_mode: str = "independent",
        psf_map: np.ndarray | None = None,
        psf_method: str = "poly2",
        psf_encoding: str = "model",
        bright_star_cleanup: bool | Any = False,
        check_structured_noise: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Process a float32 image of shape ``(H, W)`` or ``(C, H, W)`` with overlap tiling.

        Invalid samples are replaced by the channel median (zero for an
        empty channel). The default ``preserve`` restores their mask as NaN
        in every output. Use ``fill`` to keep the processed replacements.

        Automatic normalization enables domain detection and low-SNR
        safeguards. For Deconv, ``linear`` disables the stretch-specific cap
        and ``stretched`` forces it, even without normalization.
        Use ``rgb_mode="linked"`` on multi-channel inputs to share a common
        normalization gain across channels so relative R:G:B flux ratios are
        preserved.
        """
        if nan_policy not in ("preserve", "fill"):
            raise ValueError(f"Unsupported nan_policy {nan_policy!r}; expected 'preserve' or 'fill'")
        if domain_mode not in ("auto", "linear", "stretched"):
            raise ValueError(f"Unsupported domain_mode {domain_mode!r}; expected 'auto', 'linear', or 'stretched'")
        if rgb_mode not in ("independent", "linked"):
            raise ValueError(f"Unsupported rgb_mode {rgb_mode!r}; expected 'independent' or 'linked'")
        norm_mode = normalize.lower()
        if norm_mode not in ("auto", "none"):
            raise ValueError(f"Unsupported normalize mode {normalize!r}; expected 'auto' or 'none'")

        arr = np.asarray(image, dtype=np.float32)
        was_2d = arr.ndim == 2
        if was_2d:
            arr_chw = arr[None, ...]
        elif arr.ndim == 3:
            arr_chw = arr
        else:
            raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

        filled, finite = _fill_nonfinite(arr_chw)
        active = finite.any(axis=(-2, -1))
        channels = np.flatnonzero(active)
        self.last_domain_check = None
        self.last_psf_field = None
        self.last_psf_source = None
        self.last_effective_cond = None
        self.last_guardrails = ()
        self.last_bright_star_cleanup = None
        guardrails: list[str] = []
        eff_cond = None
        if self.cond_dim:
            vals = list(self.spec["default_cond"]) if cond is None else [float(v) for v in cond]
            if self.task == "denoise" and self.cond_dim == 3 and len(vals) == 2:
                vals.append(0.0)
            elif self.task == "denoise" and self.cond_dim == 2 and len(vals) == 3:
                vals = vals[:2]
            eff_cond = tuple(float(v) for v in vals)
            if len(eff_cond) != self.cond_dim:
                raise ValueError(f"Task {self.task!r} requires {self.cond_dim} conditioning values")

        work_chw = filled
        norm_params = None
        is_stretched = domain_mode == "stretched"
        if norm_mode == "auto":
            # Empty channels must not lower the SNR or dilute the domain
            # estimate of the channels that actually reach the model.
            frame = filled if active.all() else filled[active]
            self.last_domain_check = detect_input_domain(
                frame if channels.size else arr_chw[0],
                check_structured_noise=check_structured_noise,
            )
            if warn_domain:
                for msg in self.last_domain_check.warnings:
                    warnings.warn(msg, UserWarning, stacklevel=2)
            if domain_mode == "auto":
                is_stretched = self.last_domain_check.is_likely_stretched
            use_linked = rgb_mode == "linked" and channels.size > 1
            work_chw, norm_params = normalize_linear_astro(filled, linked_scale=use_linked)
            if use_linked:
                guardrails.append("rgb_linked_scale")

        if self.task == "denoise" and eff_cond is not None and len(eff_cond) >= 3 and eff_cond[2] > 0.0:
            guardrails.append("structured_denoise_non_photometric")
            if warn_domain:
                warnings.warn(
                    "structured_denoise > 0 enables the v3.0 aesthetic CMOS mottle/banding adapter, "
                    "which is NOT photometrically calibrated (attenuates stellar flux at high values). "
                    "Keep structured_denoise=0.0 for scientific photometry.",
                    UserWarning,
                    stacklevel=2,
                )

        limit_deconv = False
        if self.task == "deconv" and channels.size:
            assert eff_cond is not None
            correction, star, nonstellar = eff_cond
            damp = 1.0
            if norm_params is not None:
                snr = float(np.min(norm_params.dynamic_snr[active]))
                if snr < 15.0:
                    damp = float(np.clip((snr - 4.0) / 11.0, 0.0, 1.0))
                    correction *= float(np.clip(snr / 6.0, 0.25, 1.0))
                    guardrails.append("low_snr_damping")
            if is_stretched:
                damp = min(damp, 0.45)
                guardrails.append("stretched_damping")
            eff_star = star * damp
            eff_non = nonstellar * damp
            # Guard native 3-ch Deconv RGB CorrectOnlyAdapter (co_gate = clamp(1 - 2*max(s_star, s_non), 0, 1)):
            # damping a standard sharpening request (max >= 0.5) must never push max(eff_star, eff_non) < 0.5
            # and inadvertently open the untested CorrectOnlyAdapter transition zone.
            if self.in_channels == 3 and damp < 1.0 and max(star, nonstellar) >= 0.5 and max(eff_star, eff_non) < 0.5:
                max_damped = max(eff_star, eff_non)
                if max_damped > 1e-6:
                    scale_up = 0.5 / max_damped
                    eff_star = min(1.0, eff_star * scale_up)
                    eff_non = min(1.0, eff_non * scale_up)
                    correction *= max(0.25, 1.0 / scale_up)
                else:
                    eff_star = 0.5 if star >= nonstellar else 0.0
                    eff_non = 0.5 if nonstellar > star else 0.0
                    correction *= 0.25
                guardrails.append("co_gate_guard")
            eff_cond = (correction, eff_star, eff_non)
            limit_deconv = norm_params is not None and damp < 1.0
        if channels.size:
            self.last_effective_cond = eff_cond

        ts, ov, gm = self.resolve_tiling(tile_size=tile_size, overlap=overlap, guard_margin=guard_margin)

        psf_field_arr: np.ndarray | None = None
        if self.psf_prior_channels > 0 and channels.size:
            if psf_map is not None:
                psf_field_arr = np.ascontiguousarray(psf_map, dtype=np.float32)
                self.last_psf_source = "external"
            else:
                psf_est = estimate_psf_field(
                    work_chw if active.all() else work_chw[active],
                    method=psf_method,
                    psf_encoding=psf_encoding,
                    return_std=False,
                )
                self.last_psf_field = psf_est
                self.last_psf_source = "auto"
                psf_field_arr = psf_est.psf_map
            guardrails.append("spatial_psf_prior")

        use_native_rgb = self.in_channels == 3 and arr_chw.shape[0] == 3 and channels.size == 3
        restored = np.zeros_like(work_chw)

        if use_native_rgb:
            guardrails.append("native_rgb_joint")
            if self.task == "starsep":
                sep = TiledStarSeparator(lambda t: self.run_tile(t, cond=eff_cond), tile_size=ts, overlap=ov, batch_size=batch_size)
                restored = sep.run_separate(work_chw)["starless"]
            elif psf_field_arr is not None:
                def _tile_fn_rgb_psf(tile: np.ndarray) -> np.ndarray:
                    return self.run_tile(tile[:, :3], cond=eff_cond, psf_map=tile[:, 3:])

                tiler = TiledDenoiser(_tile_fn_rgb_psf, tile_size=ts, overlap=ov, guard_margin=gm, out_channels=3)
                restored = tiler.run(np.concatenate([work_chw, psf_field_arr], axis=0))
            else:
                tiler = TiledDenoiser(lambda t: self.run_tile(t, cond=eff_cond), tile_size=ts, overlap=ov, guard_margin=gm)
                restored = tiler.run(work_chw)
        elif self.in_channels == 3 and channels.size:
            # Broadcast mono / partial-channel input to 3 channels cleanly for a native RGB model
            for idx in channels:
                ch3 = np.repeat(work_chw[idx : idx + 1], 3, axis=0)
                if self.task == "starsep":
                    sep = TiledStarSeparator(lambda t: self.run_tile(t, cond=eff_cond), tile_size=ts, overlap=ov, batch_size=batch_size)
                    restored[idx] = np.mean(sep.run_separate(ch3)["starless"], axis=0)
                elif psf_field_arr is not None:
                    tiler = TiledDenoiser(
                        lambda t: self.run_tile(t[:, :3], cond=eff_cond, psf_map=t[:, 3:]),
                        tile_size=ts,
                        overlap=ov,
                        guard_margin=gm,
                        out_channels=3,
                    )
                    restored[idx] = np.mean(tiler.run(np.concatenate([ch3, psf_field_arr], axis=0)), axis=0)
                else:
                    tiler = TiledDenoiser(lambda t: self.run_tile(t, cond=eff_cond), tile_size=ts, overlap=ov, guard_margin=gm)
                    restored[idx] = np.mean(tiler.run(ch3), axis=0)
        elif self.task == "starsep":
            sep = TiledStarSeparator(lambda t: self.run_tile(t, cond=eff_cond), tile_size=ts, overlap=ov, batch_size=batch_size)
            for idx in channels:
                restored[idx] = sep.run_separate(work_chw[idx : idx + 1])["starless"][0]
        elif psf_field_arr is not None:
            def _tile_fn_mono_psf(tile: np.ndarray) -> np.ndarray:
                return self.run_tile(tile[:, :1], cond=eff_cond, psf_map=tile[:, 1:])

            tiler = TiledDenoiser(_tile_fn_mono_psf, tile_size=ts, overlap=ov, guard_margin=gm, out_channels=1)
            for idx in channels:
                restored[idx] = tiler.run(np.concatenate([work_chw[idx : idx + 1], psf_field_arr], axis=0))[0]
        else:
            tiler = TiledDenoiser(lambda t: self.run_tile(t, cond=eff_cond), tile_size=ts, overlap=ov, guard_margin=gm)
            for idx in channels:
                restored[idx] = tiler.run(work_chw[idx : idx + 1])[0]

        sl_before_bs_work: np.ndarray | None = None
        if self.task == "starsep" and channels.size and bright_star_cleanup:
            from .heuristics.bright_star_residual import (
                BrightStarResidualConfig,
                BrightStarResidualResult,
                subtract_bright_star_residuals,
            )

            bs_cfg = (
                bright_star_cleanup
                if isinstance(bright_star_cleanup, BrightStarResidualConfig)
                else BrightStarResidualConfig(enabled=True)
            )
            if bs_cfg.enabled:
                sl_before_bs_work = restored.copy()
                if active.all():
                    bs_res = subtract_bright_star_residuals(work_chw, restored, config=bs_cfg)
                    restored = bs_res.starless
                else:
                    bs_res = subtract_bright_star_residuals(work_chw[active], restored[active], config=bs_cfg)
                    restored[active] = bs_res.starless
                self.last_bright_star_cleanup = bs_res
                if bs_res.n_halos_subtracted > 0 or bs_res.n_spikes_subtracted > 0:
                    guardrails.append("bright_star_polar_cleanup")

        if norm_params is not None:
            restored = denormalize_linear_astro(restored, norm_params)
            restored[~active] = 0.0
            if self.task == "starsep":
                for idx in channels:
                    values = arr_chw[idx][finite[idx]]
                    # Round the percentile rank up so even a small frame
                    # tolerates one negative readout glitch.
                    low = float(np.percentile(values, 0.1, method="higher"))
                    if low >= 0.0:
                        floor = np.float32(max(0.0, low - 2.0 * norm_params.sky_sigma_in[idx]))
                        np.maximum(restored[idx], floor, out=restored[idx])
                        if "starsep_floor" not in guardrails:
                            guardrails.append("starsep_floor")
                # Re-sync bright-star diagnostics to the actual post-denorm, post-floor output
                if (
                    sl_before_bs_work is not None
                    and self.last_bright_star_cleanup is not None
                    and (
                        self.last_bright_star_cleanup.n_halos_subtracted > 0
                        or self.last_bright_star_cleanup.n_spikes_subtracted > 0
                    )
                ):
                    from .heuristics.bright_star_residual import BrightStarResidualResult

                    sl_nn_denorm = denormalize_linear_astro(sl_before_bs_work, norm_params)
                    sl_nn_denorm[~active] = 0.0
                    for idx in channels:
                        values = arr_chw[idx][finite[idx]]
                        low = float(np.percentile(values, 0.1, method="higher"))
                        if low >= 0.0:
                            floor = np.float32(max(0.0, low - 2.0 * norm_params.sky_sigma_in[idx]))
                            np.maximum(sl_nn_denorm[idx], floor, out=sl_nn_denorm[idx])
                    actual_rem = np.where(finite, sl_nn_denorm - restored, np.float32(0.0)).astype(np.float32)
                    sig_in = np.maximum(norm_params.sky_sigma_in, 1e-7)[:, None, None]
                    actual_mask = np.abs(actual_rem) > (0.5 * sig_in)
                    prev_bs = self.last_bright_star_cleanup
                    self.last_bright_star_cleanup = BrightStarResidualResult(
                        starless=restored[0] if was_2d else restored,
                        residual_removed=actual_rem[0] if was_2d else actual_rem,
                        subtraction_mask=actual_mask[0] if was_2d else actual_mask,
                        n_bright_anchors=prev_bs.n_bright_anchors,
                        n_halos_subtracted=prev_bs.n_halos_subtracted,
                        n_spikes_subtracted=prev_bs.n_spikes_subtracted,
                        anchor_centers_yx=prev_bs.anchor_centers_yx,
                        elapsed_ms=prev_bs.elapsed_ms,
                    )
            elif limit_deconv:
                guardrails.append("deconv_bounds")
                for idx in channels:
                    max_in = float(np.max(filled[idx]))
                    min_in = float(np.min(filled[idx]))
                    bg_i = float(norm_params.background[idx])
                    sig_i = float(norm_params.sky_sigma_in[idx])
                    hi_cap = max_in + 0.25 * max(max_in - bg_i, 0.0)
                    lo_cap = min_in - 3.0 * sig_i
                    np.clip(restored[idx], lo_cap, hi_cap, out=restored[idx])

        self.last_guardrails = tuple(guardrails)

        def _output(data: np.ndarray) -> np.ndarray:
            if nan_policy == "preserve":
                data[~finite] = np.nan
            return data[0] if was_2d else data

        if self.task == "starsep":
            stars = _star_residual(filled, restored)
            return {"starless": _output(restored), "stars": _output(stars)}
        return _output(restored)


def _resolve_model_from_dir(models_dir: Path, task: str, backend: str) -> Path | None:
    has_ct = importlib.util.find_spec("coremltools") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None

    if backend == "auto":
        if sys.platform == "darwin" and has_ct:
            order = ("coreml", "onnx", "pytorch")
        elif has_ort:
            order = ("onnx", "pytorch", "coreml")
        else:
            order = ("pytorch", "onnx", "coreml")
    else:
        order = (backend.lower(),)  # type: ignore[assignment]

    ext_map = {"pytorch": ".pt", "onnx": ".onnx", "coreml": ".mlpackage"}
    for fmt in order:
        if fmt == "coreml" and not has_ct:
            continue
        if fmt == "onnx" and not has_ort:
            continue
        canon = models_dir / _CANONICAL_FILES[task][fmt]
        if canon.exists():
            return canon
        if task in ("starsep_rgb", "deconv_rgb"):
            continue
        suffix = ext_map[fmt]
        cands = sorted(
            p for p in models_dir.iterdir()
            if p.name.lower().endswith(suffix) and task in p.name.lower()
        )
        if cands:
            return cands[0]
    return None


class AstroPipeline:
    """High-level multi-stage astrophotography restoration pipeline for Python and AstroLab."""

    def __init__(
        self,
        *,
        denoise_model: str | Path | None = None,
        starsep_model: str | Path | None = None,
        deconv_model: str | Path | None = None,
        starsep_rgb_model: str | Path | None = None,
        deconv_rgb_model: str | Path | None = None,
        models_dir: str | Path | None = None,
        backend: str = "auto",
        device: str = "auto",
        compute_units: str = "ALL",
    ) -> None:
        self.backend = backend
        self.device = device
        self.compute_units = compute_units
        self._runners: dict[str, AstroModelRunner] = {}

        explicit = {
            "denoise": denoise_model,
            "starsep": starsep_model,
            "deconv": deconv_model,
            "starsep_rgb": starsep_rgb_model,
            "deconv_rgb": deconv_rgb_model,
        }
        mdir = Path(models_dir) if models_dir is not None else None
        for task, mpath in explicit.items():
            resolved = Path(mpath) if mpath is not None else (
                _resolve_model_from_dir(mdir, task, backend) if mdir is not None and mdir.exists() else None
            )
            if resolved is not None:
                self._runners[task] = AstroModelRunner(
                    task,
                    resolved,
                    backend=backend,
                    device=device,
                    compute_units=compute_units,
                )

    def available_tasks(self) -> list[str]:
        return sorted(self._runners)

    def get_runner(self, task: str) -> AstroModelRunner:
        task_norm = task.lower()
        if task_norm not in self._runners:
            raise KeyError(f"No model loaded for task {task_norm!r}. Loaded tasks: {self.available_tasks()}")
        return self._runners[task_norm]

    def _unpack_input(self, image_or_path: np.ndarray | AstroImage | str | Path) -> tuple[np.ndarray, AstroImage | None]:
        if isinstance(image_or_path, (str, Path)):
            img = load_astro_image(image_or_path)
            arr = img.data[0] if (img.was_2d and img.data.shape[0] == 1) else img.data
            return arr, img
        if isinstance(image_or_path, AstroImage):
            arr = image_or_path.data[0] if (image_or_path.was_2d and image_or_path.data.shape[0] == 1) else image_or_path.data
            return arr, image_or_path
        return np.asarray(image_or_path, dtype=np.float32), None

    @staticmethod
    def _provenance(
        runner: AstroModelRunner,
        normalize: str,
        domain_mode: str,
        nan_policy: str,
        rgb_mode: str = "independent",
        *,
        requested_policy: str | None = None,
    ) -> str:
        from . import __version__

        domain = domain_mode
        if domain_mode == "auto":
            check = runner.last_domain_check
            if check is None or not check.unique_value_count:
                domain = "unchecked"
            else:
                domain = "stretched" if check.is_likely_stretched else "linear"
        entry = (
            f"engine=OpenAstroAI/{__version__} model={runner.model_name} sha256={runner.model_sha256[:12]} "
            f"norm={normalize} domain_mode={domain_mode} domain={domain} "
            f"nan_policy={nan_policy} rgb_mode={rgb_mode}"
        )
        if requested_policy is not None:
            entry += f" policy={requested_policy}->{runner.task_key}"
        if runner.last_effective_cond is not None:
            cond = ",".join(f"{v:.9g}" for v in runner.last_effective_cond)
            entry += f" effective_cond=({cond})"
        if runner.last_psf_field is not None:
            psf = runner.last_psf_field
            entry += (
                f" psf_source={runner.last_psf_source or 'auto'} psf_method={psf.method} "
                f"psf_stars={psf.n_stars_used} psf_fwhm={psf.median_fwhm_px:.2f}"
            )
        elif runner.last_psf_source == "external":
            entry += " psf_source=external"
        if runner.last_bright_star_cleanup is not None:
            bs = runner.last_bright_star_cleanup
            entry += (
                f" bs_clean={bs.n_bright_anchors}/{bs.n_halos_subtracted}/{bs.n_spikes_subtracted}"
            )
        if runner.last_domain_check is not None and runner.last_domain_check.structured_noise is not None:
            sn = runner.last_domain_check.structured_noise
            sn_modes = ",".join(sn.detected_modes) or "none"
            entry += f" struct_noise={sn_modes}({sn.status})"
        return entry + " guardrails=" + (",".join(runner.last_guardrails) or "none")

    def _resolve_rgb_runner(
        self,
        base_task: str,
        *,
        is_rgb: bool,
        rgb_model_policy: str = "mono",
        use_rgb_model: bool | None = None,
        strict_policy: bool = False,
    ) -> AstroModelRunner:
        """Select mono vs native 3-channel runner according to ``rgb_model_policy``.

        Policies:
        - ``"mono"`` (default): prefer calibrated mono model (highest star-color fidelity),
          falling back to ``{base_task}_rgb`` only if no mono model is loaded (unless
          ``strict_policy=True``, in which case missing mono raises ``KeyError``).
        - ``"native"``: require ``{base_task}_rgb`` on 3-channel inputs.
        - ``"auto"``: use ``{base_task}_rgb`` on 3-channel inputs when loaded, else mono.

        Explicit ``use_rgb_model`` overrides ``rgb_model_policy`` for backward compatibility
        (``True`` -> ``"auto"``, ``False`` -> ``"mono"``).
        """
        policy = rgb_model_policy.lower()
        if policy not in ("mono", "native", "auto"):
            raise ValueError(
                f"Unsupported rgb_model_policy {rgb_model_policy!r}; expected 'mono', 'native', or 'auto'"
            )
        if use_rgb_model is not None:
            policy = "auto" if bool(use_rgb_model) else "mono"

        rgb_task = f"{base_task}_rgb"
        if is_rgb:
            if policy == "native":
                return self.get_runner(rgb_task)
            if policy == "auto":
                return self.get_runner(rgb_task) if rgb_task in self._runners else self.get_runner(base_task)
            if strict_policy:
                return self.get_runner(base_task)
            return self.get_runner(base_task) if base_task in self._runners else self.get_runner(rgb_task)
        if strict_policy and policy == "mono":
            return self.get_runner(base_task)
        return self.get_runner(base_task) if base_task in self._runners else self.get_runner(rgb_task)

    def _repack_output(
        self, arr: np.ndarray, template: AstroImage | None, hist_entry: str, output_path: str | Path | None,
    ) -> np.ndarray | AstroImage:
        # FITS reserves eight characters per card for the HISTORY keyword.
        lines = textwrap.wrap(hist_entry, width=72, break_on_hyphens=False)
        if template is None:
            if output_path is not None:
                save_astro_image(output_path, arr, history=lines)
            return arr
        data_chw = arr[None, ...] if arr.ndim == 2 else arr
        hist = list(template.header.get("HISTORY", []))
        hist.append(hist_entry)
        new_header = dict(template.header)
        new_header["HISTORY"] = hist
        new_raw_cards = list(template.raw_cards) + [card for line in lines for card in _format_history_cards(line)]
        result = replace(
            template,
            data=np.ascontiguousarray(data_chw, dtype=np.float32),
            header=new_header,
            raw_cards=new_raw_cards,
        )
        if output_path is not None:
            save_astro_image(output_path, result)
        return result

    def denoise(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        strength: float = 1.0,
        detail_preserve: float = 0.65,
        structured_denoise: float = 0.0,
        output_path: str | Path | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
        normalize: str = "auto",
        nan_policy: str = "preserve",
        domain_mode: str = "auto",
        rgb_mode: str = "linked",
    ) -> np.ndarray | AstroImage:
        """Run Denoise restoration and optionally write FITS/TIFF/NPY output.

        Defaults to ``rgb_mode="linked"`` on multi-channel inputs to preserve R:G:B
        stellar flux ratios (a no-op on single-channel mono frames).
        """
        arr, template = self._unpack_input(image_or_path)
        runner = self.get_runner("denoise")
        cond_tuple: tuple[float, ...] = (
            (strength, detail_preserve, structured_denoise)
            if runner.cond_dim >= 3
            else (strength, detail_preserve)
        )
        out_arr = runner.run_array(
            arr,
            cond=cond_tuple,
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=guard_margin,
            normalize=normalize,
            nan_policy=nan_policy,
            domain_mode=domain_mode,
            rgb_mode=rgb_mode,
        )
        provenance = self._provenance(runner, normalize, domain_mode, nan_policy, rgb_mode)
        assert isinstance(out_arr, np.ndarray)
        struct_str = f" structured={structured_denoise:.3f}" if runner.cond_dim >= 3 else ""
        hist = (
            f"OpenAstroAI Denoise ({runner.backend}) strength={strength:.3f} "
            f"detail={detail_preserve:.3f}{struct_str} {provenance}"
        )
        return self._repack_output(out_arr, template, hist, output_path)

    def starsep(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        starless_path: str | Path | None = None,
        stars_path: str | Path | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        batch_size: int = 1,
        normalize: str = "auto",
        nan_policy: str = "preserve",
        domain_mode: str = "auto",
        rgb_mode: str = "independent",
        rgb_model_policy: str = "mono",
        use_rgb_model: bool | None = None,
        strict_policy: bool = False,
        bright_star_cleanup: bool | Any = False,
    ) -> dict[str, Any]:
        """Separate stars and starless background with exact float32 reversibility.

        Defaults to ``rgb_model_policy="mono"`` + ``rgb_mode="independent"`` for optimal
        calibrated RGB star-color fidelity and zero annular craters. Pass
        ``rgb_model_policy="native", rgb_mode="linked"`` to use the joint 3-channel RGB model.
        """
        arr, template = self._unpack_input(image_or_path)
        is_rgb = arr.ndim == 3 and arr.shape[0] == 3
        runner = self._resolve_rgb_runner(
            "starsep",
            is_rgb=is_rgb,
            rgb_model_policy=rgb_model_policy,
            use_rgb_model=use_rgb_model,
            strict_policy=strict_policy,
        )
        out_dict = runner.run_array(
            arr,
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=0,
            batch_size=batch_size,
            normalize=normalize,
            nan_policy=nan_policy,
            domain_mode=domain_mode,
            rgb_mode=rgb_mode,
            bright_star_cleanup=bright_star_cleanup,
        )
        eff_policy = ("auto" if use_rgb_model else "mono") if use_rgb_model is not None else rgb_model_policy.lower()
        provenance = self._provenance(runner, normalize, domain_mode, nan_policy, rgb_mode, requested_policy=eff_policy)
        assert isinstance(out_dict, dict)
        hist_sl = f"OpenAstroAI StarSep starless ({runner.backend}) {provenance}"
        hist_st = f"OpenAstroAI StarSep stars ({runner.backend}) {provenance}"
        return {
            "starless": self._repack_output(out_dict["starless"], template, hist_sl, starless_path),
            "stars": self._repack_output(out_dict["stars"], template, hist_st, stars_path),
        }

    def deconv(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        correct_strength: float = 1.0,
        sharpen_stars: float = 0.85,
        sharpen_nonstellar: float = 0.65,
        correct_only: bool = False,
        output_path: str | Path | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
        normalize: str = "auto",
        nan_policy: str = "preserve",
        domain_mode: str = "auto",
        rgb_mode: str = "linked",
        rgb_model_policy: str = "mono",
        use_rgb_model: bool | None = None,
        strict_policy: bool = False,
        psf_map: np.ndarray | None = None,
        psf_method: str = "poly2",
        psf_encoding: str = "model",
    ) -> np.ndarray | AstroImage:
        """Run spatially adaptive PSF Deconv with decoupled aberration/star/nonstellar controls.

        Note that ``correct_strength`` acts as the master restoration residual gain
        (``y_out = y_in + alpha * delta``), so ``correct_strength=0`` disables the full
        restoration residual (including sharpening), whereas ``correct_only=True`` zeroes
        only the star and nonstellar sharpening channels.

        Defaults to ``rgb_model_policy="mono"`` + ``rgb_mode="linked"`` for best calibrated
        RGB color fidelity; pass ``rgb_model_policy="native"`` (or ``"auto"``) to enable
        joint 3-channel RGB + explicit 2D spatial PSF-field inference.
        """
        arr, template = self._unpack_input(image_or_path)
        is_rgb = arr.ndim == 3 and arr.shape[0] == 3
        runner = self._resolve_rgb_runner(
            "deconv",
            is_rgb=is_rgb,
            rgb_model_policy=rgb_model_policy,
            use_rgb_model=use_rgb_model,
            strict_policy=strict_policy,
        )
        s_star = 0.0 if correct_only else sharpen_stars
        s_non = 0.0 if correct_only else sharpen_nonstellar
        out_arr = runner.run_array(
            arr,
            cond=(correct_strength, s_star, s_non),
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=guard_margin,
            normalize=normalize,
            nan_policy=nan_policy,
            domain_mode=domain_mode,
            rgb_mode=rgb_mode,
            psf_map=psf_map,
            psf_method=psf_method,
            psf_encoding=psf_encoding,
        )
        eff_policy = ("auto" if use_rgb_model else "mono") if use_rgb_model is not None else rgb_model_policy.lower()
        provenance = self._provenance(runner, normalize, domain_mode, nan_policy, rgb_mode, requested_policy=eff_policy)
        assert isinstance(out_arr, np.ndarray)
        hist = (
            f"OpenAstroAI Deconv ({runner.backend}) correct={correct_strength:.3f} "
            f"stars={s_star:.3f} nonstellar={s_non:.3f} {provenance}"
        )
        return self._repack_output(out_arr, template, hist, output_path)

    def run_workflow(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        do_deconv: bool = True,
        do_denoise: bool = True,
        do_starsep: bool = False,
        deconv_params: dict[str, Any] | None = None,
        denoise_params: dict[str, Any] | None = None,
        starsep_params: dict[str, Any] | None = None,
        output_path: str | Path | None = None,
        starless_path: str | Path | None = None,
        stars_path: str | Path | None = None,
        normalize: str = "auto",
        rgb_mode: str | None = None,
        rgb_model_policy: str = "mono",
    ) -> dict[str, Any]:
        """Run chained linear-domain astro workflow (Deconv -> Denoise -> optional StarSep).

        When ``rgb_mode`` is ``None`` (default), each stage uses its benchmark-optimal
        scaling mode (``linked`` for Deconv and Denoise, ``independent`` for StarSep),
        overridable per stage via ``deconv_params``, ``denoise_params``, or ``starsep_params``.
        """
        current: Any = image_or_path
        if isinstance(image_or_path, (str, Path)):
            current = load_astro_image(image_or_path)

        if do_deconv:
            kw: dict[str, Any] = {
                "normalize": normalize,
                "rgb_mode": "linked" if rgb_mode is None else rgb_mode,
                "rgb_model_policy": rgb_model_policy,
                **(deconv_params or {}),
            }
            current = self.deconv(current, **kw)
        if do_denoise:
            kw = {
                "normalize": normalize,
                "rgb_mode": "linked" if rgb_mode is None else rgb_mode,
                **(denoise_params or {}),
            }
            current = self.denoise(current, **kw)
        if output_path is not None:
            save_astro_image(output_path, current)

        out: dict[str, Any] = {"image": current}
        if do_starsep:
            kw = {
                "normalize": normalize,
                "rgb_mode": "independent" if rgb_mode is None else rgb_mode,
                "rgb_model_policy": rgb_model_policy,
                **(starsep_params or {}),
            }
            sep = self.starsep(
                current,
                starless_path=starless_path,
                stars_path=stars_path,
                **kw,
            )
            out.update(sep)
        return out
