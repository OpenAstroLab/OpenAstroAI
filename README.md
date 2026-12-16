# OpenAstroAI (`openastroai`)

Pure open-source astrophotography & astronomical image restoration AI engine (MIT License), decoupled from and built atop `ObsCU` (`obscu`).

## Architecture & Three-Repo Boundaries

- **`ObsCU`** (`obscu >= 1.6.1`): Upstream cosmological survey forward-modeling layer (`numpy + scipy`, optional `cupy`). Untouched by `OpenAstroAI`; consumed for mock galaxy truth catalogs, photometry, LHS prior sampling, DLPack interop, and 2D wavelet scattering verification.
- **`OpenAstroAI`** (`openastroai` `v3.0.1`): Online GPU astrophotography degradation flywheel (CuPy → DLPack → PyTorch), differentiable 2D Wavelet Scattering Loss & circular-aperture RGB photometry loss, Denoise (with optional aesthetic CMOS `StructuredNoiseAdapter`) / StarSep (512² `MultiScaleContextBridge` + native 3-ch RGB) / Deconv (mono + native 3-ch RGB with 2D spatial PSF-field prior & `CorrectOnlyAdapter`) models, scientific photometric & weak-lensing ellipticity validation, zero-dependency FITS/NPY I/O, input-domain diagnostic guardrails, unified local runtime (`PyTorch` / `ONNX Runtime` / `CoreML`), CLI, and SHA-verified scientific validation reporting.
- **v3.0.1 (Audit Hardening, Cross-Report SHA Provenance & `Denoise-Mono` Rollback to Frozen `v2.1.0`)**:
  - **`Denoise-Mono` Rolled Back to Frozen `v2.1.0` (`7.13M` params)**: Independent audit & fresh CoreML 42MP benchmarking revealed that the `v3.0.0` `StructuredNoiseAdapter` doubled 42MP CoreML runtime (`8.16s -> 18.95s`, failing the `<= 10.0s` speed gate even at `s=0`) and attenuated stellar flux at `s=1.0`. `v3.0.1` restores the proven `v2.1.0` `Denoise-Mono` weights while keeping the promoted **`StarSep-Mono v3.0`** and **`Deconv-RGB+PSF v3.0`** winners (`81 / 81` strict gates + manifest SHA checks **PASS**). The `StructuredNoiseAdapter` module remains in code for future `v3.1` lightweight photometric retraining.
  - **Cross-Report SHA-256 Enforcement (`openastroai report --strict --manifest`)**: `generate_scientific_report(..., manifest_path=...)` now cross-checks every sub-report's recorded model SHA-256 against `checkpoints/manifest.json` (`pytorch` / `onnx` / `coreml`), failing immediately on any stale or unverified report.
  - **Runtime & CLI Safety Fixes**: Synthesizes zero `psf_map` in `CorrectOnlyAdapter` when calling PyTorch `AstroDeconvNAFNet` with `psf_map=None`; guards 3-ch `Deconv-RGB` stretched/low-SNR damping (`co_gate_guard`) so standard sharpening never inadvertently opens the `CorrectOnlyAdapter` transition zone (`co_gate == 0.0`); exposes `--structured-denoise` in `openastroai denoise` CLI with explicit non-photometric warnings when used with 3-dim checkpoints; fixes `train_denoise.py` checkpoint selection to validate at `s=1.0` when training the structured adapter; fixes `eval_v22_stress.py` to evaluate across all 6 real FITS frames.
- **v3.0.0 (Promoted `StarSep-Mono v3.0` & `Deconv-RGB+PSF v3.0`)**:
  - **`Deconv-RGB+PSF v3.0`** (`AstroDeconvRGB`, `correct_only_adapter=True`): Adds a frozen-base `CorrectOnlyAdapter` gated by `co_gate = clamp(1 - 2·max(s_star, s_non), 0, 1)`. Default sharpening `(1.0, 0.85, 0.65)` preserves `v2.1.1` (`0.0%` false stars, `R = 0.98035`, M51 linked color `0.02841 mag`, drift `0.01108 px`), while **`Correct Only (1, 0, 0)`** cuts extreme corner coma ellipticity (`0.3270 -> 0.1844` on 42 corner stars; Mono+PSF remains superior at `0.048` on extreme corners).
  - **`StarSep-Mono v3.0`** (`AstroStarSepNet`, `512×512 + MultiScaleContextBridge`): Trained on 512×512 crops with calibrated surface-brightness bright-star halos/spikes. Passes 64-scene gates (`faint_star_recall=97.727%`, `galaxy_core_false_removal=0.64%`, 60MP seam MAE `1.363e-06`, CoreML `38.02 ms/tile`), boosts 6-frame real-sky CoreML recall **`80.0% -> 88.75%`** (**M13 `62.5% -> 82.5%`**), and cuts saturated star core residual **`19.53% -> 6.56%`** (6-frame median spike tip `48.16%`, `r=16 px` ring `75.37%`; wide `r=56 px` detached rings remain open work for v3.1).
  - **Strict Non-Regression Gate**: `Denoise-Mono`, `Deconv-Mono+PSF`, and `StarSep-RGB` use frozen `v2.1.0` weights; all canonical suites + 27 cross-report manifest SHA provenance checks pass (`reports/SCIENTIFIC_VALIDATION_REPORT.md`).
- **v2.1.1 (Validation & Integration Hardening — Frozen `v2.1.0` Weights)**:
  - **Verified Manifest Input Signatures (`manifest.json`)**: `build_release_manifest()` now directly inspects exported PyTorch, ONNX, and CoreML artifacts, declares exact verified `inputs` (`["image", "cond_vec", "psf_map"]` on both `deconv` and `deconv_rgb`), `in_channels`, and `psf_prior_channels`, and raises `ValueError` on any cross-format mismatch.
  - **PSF-Aware Phase 3 & Standalone RGB Deconv Verification**: Updated `evaluate_deconv_suite`, `evaluate_corner_coma_stress_test`, `scripts/eval_deconv.py`, and `scripts/train_deconv.py` to pass `psf_map` into 3-input models; refreshed `phase3_deconv_eval.json` (Mono+PSF: **`0.0%`** false stars across 1,372 stars, **`R = 0.99302`**, signed phot bias **`+0.0302%`**, 60MP seam MAE **`3.227e-05`**) and added standalone `phase3_deconv_rgb_eval.json` (RGB+PSF: **`0.0%`** false stars across 1,360 stars, **`R = 0.98035`**, PSNR **`35.87 dB`**).
  - **Hardened Scientific Gates & Provenance**: Fixed zero-recovery PASS and missing-crater default bugs in `generate_scientific_report()`, removed stale report fallbacks, added `--strict` suite-completeness mode, restored `StarSep-RGB` drift regression gate, bound model SHA-256 + backend into benchmark JSONs & report provenance tables, and added `strict_policy` + `engine` / `psf_source` / `policy` FITS `HISTORY` fields for production `AstroLab` integration.
- **v2.1.0 (P1 Differentiable RGB Aperture Photometry Training + P2 Mono+2D PSF Deconv)**:
  - **Differentiable Circular-Aperture RGB Photometry Loss (`DifferentiableRGBPhotometryLoss`)**: Directly optimizes local background-subtracted circular aperture magnitude color errors (`|Δ(R-G)| + |Δ(G-B)| + 0.5|Δ(R-B)|`), multi-scale per-channel flux conservation, inter-channel centroid drift, and starless color bias, trained on 22 held-out true 3-band (`z/r/g`) DESI Legacy Survey DR10 starless galaxy templates with realistic linked-scale channel dynamic-range asymmetry and 50/50 registered/ADC scenes.
  - **`StarSep-RGB v2.1.0` Breakthrough**: Cuts M51 true `z/r/g` RGB star-color error by **`-66.1%`** (`0.21837 -> 0.07397 mag` linked, beating Mono `0.09467 mag` by `22%`; `0.31381 -> 0.08549 mag` independent, `-72.8%`), eliminates annular dark craters (**`2.5% -> 0.0%`**), achieves **`100.0%`** star recovery (`40/40`), and reaches **`44.10 dB`** synthetic starless Asinh PSNR (`0.356%` galaxy-core false removal).
  - **`Deconv-RGB+PSF v2.1.0`**: Cuts M51 RGB star-color error by **`-34.9%`** (`0.04502 -> 0.02929 mag` no-ADC; `0.05023 -> 0.03950 mag` with `0.30 px` ADC) while tightening inter-channel centroid drift to **`0.01088 px`** (`3.6×` tighter than mono).
  - **P2 `Deconv-Mono+PSF v2.1.0`**: Brings explicit 2D spatial PSF-field conditioning (`psf_prior_channels=3`) to single-channel L / Hα / OIII / SII and default Mono+linked RGB Deconv: cuts 6-frame real-sky signed flux bias by **`2.8×`** (`+0.236% -> +0.083%`, `110×` tighter than `v1.2.0`), increases real-sky FWHM shrinkage (`22.18% -> 23.14%`), reduces centroid drift (`0.0608 -> 0.0587 px`), and achieves **`0.0%`** false stars (`0 / 1,396`) & **`R = 0.99185`** weak-lensing galaxy ellipticity (`RMSE = 0.0279`) on official Phase 3 validation.
- **v2.0.1 / v2.0.0 / v1.4.0 / v1.3.0 Milestones**: CoreML FP16 HDR overflow-free `asinh` (`|x| <= 18,000+`), safe default `rgb_model_policy="mono"`, enriched FITS/CLI provenance (`model`, `sha256`, `psf_stars`), and `40/40` scientific validation gates.
- **`AstroLab`**: Open-source desktop darkroom & local inference UI loading `.mlpackage` / `.onnx` weights and `checkpoints/manifest.json`.

## Roadmap

- **Phase 0 (Completed)**: Repo scaffolding, differentiable 2D Wavelet Scattering Loss aligned with `ObsCU`, and online GPU degradation flywheel (verified `1,539 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090).
- **Phase 0.5 (`openastroai.optics`, Completed)**: Decoupled NumPy/CuPy-only (zero-PyTorch) GPU physical wave-optics simulation subpackage — aperture masks & spider-vane diffraction spikes (`pupil.py`), Zernike wavefront aberrations + field curvature & sensor tilt (`zernike.py`), polychromatic dispersion + Kolmogorov atmospheric OTF + 2D guiding trajectories (`psf.py`), and bright-star filter halos (`halos.py`), integrated via `psf_mode="wave_optics" | "analytic"`. Verified Airy dark ring, Parseval conservation, Zernike orthogonality, and `1,310 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090.
- **Phase 1 (`Denoise`, v1.1.0)**: `AstroDenoiseNAFNet` (`7.13M` params, FiLM-conditioned Asinh-domain UNet, v1.1 `--v11-augment` pinpoint star & filament preservation with `--w-pinpoint 0.40`, default `--detail 0.65`) + `DenoiseCompositeLoss` + `MultiscaleTGV` baseline. On 64 held-out `512×512` `wave_optics` scenes (1,405 stars) at `detail=0.65`: **`+5.093 dB`** Asinh PSNR (`+3.312 dB` linear) over `MultiscaleTGV`; SNR `>= 20 dB` photometry signed bias **`-0.7832%`** (vs TGV `-5.997%`), **`R^2 = 0.9927`**; v1.1 pinpoint stress test: **`100.01%`** pinpoint star excess retention with **`86.70%`** sky noise reduction; CoreML FP16 42MP (`7952×5304`) on Apple Silicon: **`7.499s`** raw / **`8.158s`** end-to-end tiled, PyTorch parity Asinh MAE **`0.001313`**.
- **Phase 2 (`StarSep`, v1.2.0)**: `AstroStarSepNet` (`6.78M` params, dual-branch reversible star/nebula NAFNet with local `AvgPool2d(3,1,1)` channel attention, v1.2 dead-zone asymmetric undershoot penalty + 25% bright-halo / 65% Milky-Way continuum / 25% saturation augmentation + 3-way weight soup & runtime non-negative floor clamp) + `StarSepCompositeLoss`. On 64 held-out `512×512` `wave_optics` scenes (5,498 detectable stars, 1,099 isolated `ObsCU` galaxies): faint-star recall **`97.453%`** (overall **`97.726%`**), `ObsCU` galaxy-core false-removal **`0.273%`** (median loss **`0.0006%`**), `starless` / `stars` Asinh PSNR **`43.988 / 38.905 dB`**, max reversible residual **`1.192e-07`**, 60MP (`9576×6388`, 368 tiles, `overlap=96`) Apple Silicon MPS seamless tiling with seam MAE **`8.932e-07`**; dense Milky-Way dark-hole stress: crater pixel rate reduced **`5.18% -> 0.341%`** (**`-93.4%`**), p99.9 undershoot **`0.06551 -> 0.03057`** (**`-53.3%`**), negative pixels **`0.0%`**, bright-halo removal **`93.11%`**; direct `v1.1.0 -> v1.2.0` ONNX A/B tests cut dense-MW crater pixels (`> 0.015`) **`42,303 -> 9,931`** (`-76.5%`) and Milky-Way edge craters **`10,013 -> 3,527`** (`-64.8%`); Apple Silicon CoreML FP16: **`38.08 ms`** / `512×512` tile, PyTorch parity MAE **`0.000399`**, reversible residual **`0.0`**.
- **Phase 3 (`Deconv`, v1.1.0 + v1.2.0 stretched-input guardrail)**: `AstroDeconvNAFNet` (`7.13M` params, `LocalFiLMNAFBlock` with `reflect` padding + local `AvgPool2d` channel attention, 3-slider decoupling `Correct Only` / `Sharpen Stars` / `Sharpen Nonstellar`, `--v11-augment` + `--w-low-snr-quiet 2.0` + runtime low-SNR damping & v1.2 `0.45×` stretched-input sharpening damping with output ceiling/floor bounds when `is_likely_stretched=True` and `dynamic_snr >= 15.0`) + `DeconvCompositeLoss`. On 64 held-out `512×512` `wave_optics` scenes (2,743 isolated stars, 263 `ObsCU` galaxies) + 62 extreme coma corners: corner ellipticity **`0.6516 -> 0.0614`** (`Correct Only` **`0.0412`**), stellar FWHM shrinkage **`48.112%`** (`7.3325 -> 2.7402 px`; decoupled `Correct Only` `-6.114%` vs `Sharpen Stars` `52.146%`), false-star rate **`0.0%`** (`0 / 2,743`), `ObsCU` weak-lensing galaxy ellipticity Pearson **`R = 0.98779`** (vs input `0.91384`, RMSE `0.03424`), Asinh PSNR **`31.982 dB`**; v1.1 low-SNR stress test: hallucinated sky false speckles reduced from **`28.0 -> 0.0`**; 60MP (`9576×6388`, 425 tiles) GPU seamless tiling **`10.176s`** with seam MAE **`7.236e-05`**; Apple Silicon CoreML FP16: **`50.71 ms`** / `512×512` tile, PyTorch parity Asinh MAE **`0.004393`**.
- **Phase 4 (`Local Delivery, SDK, FITS CLI & Validation Report`, v1.2.0)**: Standardized self-contained FP32 ONNX (`opset 17`, dynamic spatial axes) + Apple CoreML FP16 `.mlpackage` + local SHA-256 `manifest.json` (zero external hub lock-in), zero-dependency pure-NumPy IEEE FITS I/O (`openastroai.io`), automatic input-domain guardrail warnings & stretched/low-SNR damping (`detect_input_domain`), unified Python SDK (`AstroPipeline`, `AstroModelRunner`), `openastroai` CLI, and automated `23/23` gate validation reporter (`reports/SCIENTIFIC_VALIDATION_REPORT.md`). ONNX `onnx.checker` + CPU parity Asinh MAE: Denoise **`2.426e-07`**, StarSep **`3.733e-08`**, Deconv **`2.44e-07`**.

## Real-Sky Observatory FITS Validation (`--normalize auto`)

Raw observatory FITS frames vary by orders of magnitude in arbitrary ADU scales (e.g., nanomaggies vs. 16-bit integer counts). By default, `openastroai` CLI and `AstroPipeline` apply invertible block-based dark-sky linear normalization (`--normalize auto`, `target_pedestal=0.05`) and map outputs back into native ADU units while keeping `stars == input - starless` exact.

Verified via `python scripts/eval_real_fits.py --backend onnx` against real public observatory cutouts (`512×512` DESI Legacy Survey DR10 linear `r`-band CCD + `595×594` STScI DSS2 Red):

| Real Target | Survey / Sensor | Denoise Noise Reduction | Denoise Aperture Photometry | Deconv FWHM Shrink | StarSep Peak Removal & Reversibility |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **M74 (NGC 628)** | DESI Legacy Survey DR10 CCD | `18.83%` | ratio `0.9812`, `R = 0.99491` | `4.976 -> 3.777 px` (**`-24.10%`**) | **`78.69%`** peak removal, rel residual `4.732e-08` |
| **M51 (Whirlpool)** | DESI Legacy Survey DR10 CCD | `1.03%` (high-SNR stack) | ratio `1.0010`, `R = 0.98646` | `6.658 -> 4.823 px` (**`-27.56%`**) | **`59.41%`** peak removal, rel residual `4.49e-08` |
| **NGC 4565 (Needle)** | DESI Legacy Survey DR10 CCD | **`77.56%`** | ratio `0.9789`, `R = 0.99337` | `9.228 -> 8.788 px` (`-4.76%`) | Dust-disk protected (`0.3%`), rel residual `6.897e-08` |
| **M51 (Archival Plate)** | STScI DSS2 Red Scan | **`51.30%`** | ratio `1.0105`, **`R = 0.99856`** | `7.717 -> 7.214 px` (`-6.52%`) | `0.0` ADU residual, `0.0109%` sky shift |

## Quickstart

```bash
pip install -e ../ObsCU
pip install -e ".[dev,export]"
pytest -v
```

### Downloading Pretrained Models (`v3.0.1`)

Pretrained `.onnx` (FP32), `.mlpackage.zip` (Apple Silicon CoreML FP16 with overflow-free HDR `asinh`), and `.pt` (PyTorch) weights for the active release (`starsep v3.0` and `deconv_rgb + 2D PSF v3.0` from `v3.0.0`, plus frozen `v2.1.0` `denoise`, `deconv + 2D PSF`, and `starsep_rgb`), cross-format-verified `manifest.json`, and refreshed `81/81` strict SHA-verified validation reports are published at [GitHub Releases `v3.0.1`](https://github.com/OpenAstroLab/OpenAstroAI/releases/tag/v3.0.1) (and [v3.0.0](https://github.com/OpenAstroLab/OpenAstroAI/releases/tag/v3.0.0) / [v2.1.0](https://github.com/OpenAstroLab/OpenAstroAI/releases/tag/v2.1.0)). Place downloaded weights in `checkpoints/` (unzip `.mlpackage.zip` into `checkpoints/` on macOS).

> **Domain Note**: OpenAstroAI expects linear unstretched 16/32-bit FITS imagery (`--normalize auto`). Under `--normalize auto`, `detect_input_domain` emits diagnostic warnings (both Python `UserWarning` and CLI JSON `"warnings"`) if the input appears pre-stretched, 8-bit quantized, or very low dynamic SNR (`< 12.0`).

### CLI Usage (Zero-Dependency FITS / NPY / Optional TIFF)

```bash
# 1. Spatially adaptive PSF deconvolution (--normalize auto handles arbitrary linear FITS ADU units)
openastroai deconv input.fits -o deconv.fits --model checkpoints/AstroDeconvNAFNet_fp32.onnx \
  --correct 1.0 --sharpen-stars 0.85 --sharpen-nonstellar 0.65 --normalize auto

# 2. Asinh-domain photometric denoising (v1.1 default --detail 0.65 preserves faint pinpoint stars)
openastroai denoise deconv.fits -o denoised.fits --model checkpoints/AstroDenoiseNAFNet_fp32.onnx \
  --strength 1.0 --detail 0.65 --normalize auto

# 3. Reversible star / nebula separation (stars == input - starless in native ADU units)
openastroai starsep denoised.fits --starless starless.fits --stars stars.fits \
  --model checkpoints/AstroStarSepNet_fp32.onnx --normalize auto

# 4. Export ONNX / CoreML + SHA-256 local manifest + Scientific Validation Report
openastroai export --task all --checkpoints-dir checkpoints --out-dir checkpoints --format onnx \
  --manifest checkpoints/manifest.json --report reports/phase4_export_summary.json
openastroai report --reports-dir reports --output reports/SCIENTIFIC_VALIDATION_REPORT.md
```

### Python SDK Usage

```python
from openastroai import AstroPipeline

pipe = AstroPipeline(models_dir="checkpoints", backend="auto")
out = pipe.run_workflow(
    "input.fits",
    do_deconv=True,
    do_denoise=True,
    do_starsep=True,
    output_path="restored.fits",
    starless_path="starless.fits",
    stars_path="stars.fits",
)
```

### `AstroLab` Tensor Integration Contract

All exported ONNX (`fp32`, dynamic spatial axes `H, W % 16 == 0`) and CoreML (`fp16`, static `512×512`) models operate in **32-bit linear flux domain** (internal overflow-free Asinh stretch `asinh_scale = 0.05` is embedded inside the model graph). Default `AstroPipeline` routing uses calibrated mono models (`Deconv: mono + linked`, `Denoise: mono + linked`, `StarSep: mono + independent`); opt-in native 3-channel joint models (`starsep_rgb`, `deconv_rgb` with `psf_map`) are selected via `rgb_model_policy="native"` or `"auto"`. Note that in `AstroDeconvNAFNet`, `correct_strength` (`alpha`) scales the entire restoration residual (`y_out = y_in + alpha * delta`).

| Task | Model | Inputs | Outputs | Default Tiling (ONNX / PyTorch) | CoreML `512` Tiling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `denoise` | `AstroDenoiseNAFNet` | `image (B,1,H,W)`, `cond (B,2)` = `[strength, detail]` (v3.1 `cond (B,3)` auto-supported) | `denoised (B,1,H,W)` | `tile=512, overlap=32, guard=0` | `tile=512, overlap=32, guard=0` |
| `starsep` | `AstroStarSepNet` | `image (B,1,H,W)` | `starless (B,1,H,W)` (`stars = image - starless`) | `tile=512, overlap=96, guard=0` | `tile=512, overlap=96, guard=0` |
| `deconv` | `AstroDeconvNAFNet` | `image (B,1,H,W)`, `cond_vec (B,3)`, `psf_map (B,3,H,W)` | `deconvolved (B,1,H,W)` | `tile=640, overlap=256, guard=96` | `tile=512, overlap=160, guard=48` |
| `starsep_rgb` | `AstroStarSepRGB` | `image (B,3,H,W)` | `starless (B,3,H,W)` (`stars = image - starless`) | `tile=512, overlap=96, guard=0` | `tile=512, overlap=96, guard=0` |
| `deconv_rgb` | `AstroDeconvRGB` | `image (B,3,H,W)`, `cond_vec (B,3)`, `psf_map (B,3,H,W)` | `deconvolved (B,3,H,W)` | `tile=640, overlap=256, guard=96` | `tile=512, overlap=160, guard=48` |
