#!/usr/bin/env python3
"""Train Phase 3 AstroDeconvNAFNet on RTX 4090 with wave-optics + analytic hybrid PSF and ObsCU galaxies."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_corner_coma_stress_test, evaluate_deconv_suite
from openastroai.losses import DeconvCompositeLoss
from openastroai.models import AstroDeconvConfig, AstroDeconvNAFNet, inflate_mono_to_rgb_state_dict


def update_ema(ema_model: AstroDeconvNAFNet, model: AstroDeconvNAFNet, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 3 AstroDeconvNAFNet.")
    parser.add_argument("--preset", type=str, default="base", choices=("base", "tiny"))
    parser.add_argument("--channels", type=int, default=1, choices=(1, 3))
    parser.add_argument("--psf-prior-channels", type=int, default=0, choices=(0, 3))
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--w-phot", type=float, default=0.4)
    parser.add_argument("--w-low-snr-quiet", type=float, default=0.0)
    parser.add_argument("--w-flux-conserve", type=float, default=0.0)
    parser.add_argument("--w-peak-guard", type=float, default=0.0)
    parser.add_argument("--w-rgb-color", type=float, default=0.0)
    parser.add_argument("--clean-patch-dir", type=str, default=None)
    parser.add_argument("--clean-patch-mix-prob", type=float, default=0.35)
    parser.add_argument("--v11-augment", action="store_true")
    parser.add_argument("--output", type=str, default="checkpoints/deconv_nafnet_phase3.pt")
    parser.add_argument("--report", type=str, default="reports/phase3_deconv_train.json")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--warm-start-mono", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    cfg_model = AstroDeconvConfig.from_preset(
        args.preset,
        in_channels=args.channels,
        asinh_scale=0.05,
        psf_prior_channels=args.psf_prior_channels,
    )
    model = AstroDeconvNAFNet(cfg_model).to(device)
    ema_model = copy.deepcopy(model).eval()

    if args.warm_start_mono is not None:
        ckpt = torch.load(args.warm_start_mono, map_location=device, weights_only=False)
        sd = inflate_mono_to_rgb_state_dict(ckpt["model_state_dict"], model)
        model.load_state_dict(sd)
        ema_model.load_state_dict(sd)
    elif args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt["model_state_dict"])

    criterion = DeconvCompositeLoss(
        asinh_scale=cfg_model.asinh_scale,
        w_phot=args.w_phot,
        w_low_snr_quiet=args.w_low_snr_quiet,
        w_flux_conserve=args.w_flux_conserve,
        w_peak_guard=args.w_peak_guard,
        w_rgb_color=args.w_rgb_color,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=1e-5)

    train_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=args.image_size,
            channels=args.channels,
            psf_mode="wave_optics",
            n_stars_per_image=64,
            n_galaxies_per_image=8,
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            clean_patch_dir=args.clean_patch_dir,
            clean_patch_mix_prob=args.clean_patch_mix_prob,
            backend="auto",
            dtype="float32",
            seed=142,
        )
    )
    val_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=args.channels,
            psf_mode="wave_optics",
            n_stars_per_image=240,
            n_galaxies_per_image=24,
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            clean_patch_dir=args.clean_patch_dir,
            clean_patch_mix_prob=args.clean_patch_mix_prob,
            backend="auto",
            dtype="float32",
            seed=999,
        )
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    n_params = model.count_parameters()
    print(f"Deconv preset={args.preset}, params={n_params:,}, device={device}, backend={train_gen.resolved_backend}")

    best_score = -1e9
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    running_loss = 0.0

    for step in range(1, args.steps + 1):
        model.train()
        batch = train_gen.generate_deconv_batch(
            args.batch_size,
            snr_range=(5.0, 40.0) if args.v11_augment else (15.0, 40.0),
            analytic_mix_prob=0.5,
            v11_augment=args.v11_augment,
        )
        inp = batch["input"].to(device, non_blocking=True)
        tgt = batch["target"].to(device, non_blocking=True)
        cond = batch["cond_vec"].to(device, non_blocking=True)
        m_star = batch["star_mask"].to(device, non_blocking=True)
        m_gal = batch["gal_mask"].to(device, non_blocking=True)
        psf_map = batch["psf_map"].to(device, non_blocking=True) if args.psf_prior_channels > 0 else None
        if psf_map is not None:
            drop = (torch.rand((inp.shape[0], 1, 1, 1), device=device) < 0.15).to(psf_map.dtype)
            psf_map = psf_map * (1.0 - drop)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model.forward_tensor(inp, cond, psf_map=psf_map)
            loss, loss_parts = criterion(pred, tgt, m_star, m_gal)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        ema_decay = min(0.999, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_decay)
        running_loss += loss_parts["loss_total"]

        if step % args.log_every == 0 or step == 1:
            dt_elapsed = time.perf_counter() - t_start
            avg_loss = running_loss / (1 if step == 1 else args.log_every)
            if step > 1:
                running_loss = 0.0
            print(
                f"[step {step:5d}/{args.steps}] loss={avg_loss:.4f} "
                f"(asinh={loss_parts['loss_asinh']:.4f}, grad={loss_parts['loss_grad']:.4f}, "
                f"ring={loss_parts['loss_anti_ring']:.4f}, phot={loss_parts['loss_phot']:.4f}, "
                f"flux={loss_parts['loss_flux_conserve']:.4f}, peak={loss_parts['loss_peak_guard']:.4f}, "
                f"rgb={loss_parts['loss_rgb_color']:.4f}, wst={loss_parts['loss_wst']:.4f}) lr={scheduler.get_last_lr()[0]:.2e} elapsed={dt_elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ema_model.eval()

            def _eval_fn(x_in: torch.Tensor, cond_in: torch.Tensor, psf_in: torch.Tensor | None = None) -> torch.Tensor:
                with torch.no_grad():
                    psf_t = psf_in.to(device).float() if (psf_in is not None and args.psf_prior_channels > 0) else None
                    return ema_model.forward_tensor(x_in.to(device).float(), cond_in.to(device).float(), psf_map=psf_t).cpu()

            suite = evaluate_deconv_suite(
                _eval_fn,
                val_gen,
                n_batches=2,
                batch_size=4,
                seed=6000,
                asinh_scale=cfg_model.asinh_scale,
            )
            corner = evaluate_corner_coma_stress_test(
                _eval_fn,
                val_gen,
                n_batches=1,
                batch_size=4,
                seed=7000,
            )
            merged = {**suite, **corner, "step": step}
            history.append(merged)
            print(f"  [eval step {step}] {json.dumps(merged)}", flush=True)

            gates_ok = (
                merged["fwhm_shrinkage_pct"] >= 35.0
                and merged["false_star_rate_pct"] < 0.2
                and merged["galaxy_ellipticity_pearson_r"] >= 0.96
                and merged["corner_ell_deconv_median"] < 0.15
                and merged["corner_ell_correct_only_median"] < 0.15
            )
            score = (
                (1000.0 if gates_ok else 0.0)
                + 100.0 * merged["galaxy_ellipticity_pearson_r"]
                + 0.5 * merged["fwhm_shrinkage_pct"]
                - 100.0 * merged["corner_ell_deconv_median"]
                - 50.0 * merged["false_star_rate_pct"]
                + 0.25 * merged["deconv_psnr_asinh_db"]
            )
            if score > best_score:
                best_score = score
                best_metrics = dict(merged)
                torch.save(
                    {
                        "config": cfg_model.__dict__,
                        "model_state_dict": ema_model.state_dict(),
                        "metrics": best_metrics,
                        "step": step,
                    },
                    out_path,
                )
                print(f"  -> saved best checkpoint to {out_path}", flush=True)

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            mid_path = out_path.with_name(f"{out_path.stem}_step{step}.pt")
            torch.save(
                {
                    "config": cfg_model.__dict__,
                    "model_state_dict": ema_model.state_dict(),
                    "metrics": history[-1] if history else best_metrics,
                    "step": step,
                },
                mid_path,
            )
            print(f"  -> saved mid EMA checkpoint to {mid_path}", flush=True)

    last_path = out_path.with_name(f"{out_path.stem}_last.pt")
    torch.save(
        {
            "config": cfg_model.__dict__,
            "model_state_dict": ema_model.state_dict(),
            "metrics": history[-1] if history else best_metrics,
            "step": args.steps,
        },
        last_path,
    )
    print(f"  -> saved last EMA checkpoint to {last_path}", flush=True)

    summary = {
        "n_params": n_params,
        "steps": args.steps,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_metrics": best_metrics,
        "history": history,
    }
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Summary saved to {rep_path}")


if __name__ == "__main__":
    main()
