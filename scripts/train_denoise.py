#!/usr/bin/env python3
"""Train AstroDenoiseNAFNet on RTX 4090 with online GPU wave-optics data flywheel."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_denoise_suite
from openastroai.losses import DenoiseCompositeLoss
from openastroai.models import AstroDenoiseConfig, AstroDenoiseNAFNet


def update_ema(ema_model: AstroDenoiseNAFNet, model: AstroDenoiseNAFNet, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 1 AstroDenoiseNAFNet.")
    parser.add_argument("--preset", type=str, default="base", choices=("base", "tiny"))
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--w-asinh", type=float, default=1.0)
    parser.add_argument("--w-wst", type=float, default=0.30)
    parser.add_argument("--w-phot", type=float, default=0.45)
    parser.add_argument("--w-grad", type=float, default=0.15)
    parser.add_argument("--w-pinpoint", type=float, default=0.0)
    parser.add_argument("--v11-augment", action="store_true")
    parser.add_argument("--output", type=str, default="checkpoints/denoise_nafnet_phase1.pt")
    parser.add_argument("--report", type=str, default="reports/phase1_denoise_train.json")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    cfg_model = AstroDenoiseConfig.from_preset(args.preset, in_channels=1, asinh_scale=0.05)
    model = AstroDenoiseNAFNet(cfg_model).to(device)
    ema_model = copy.deepcopy(model).eval()

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt["model_state_dict"])

    criterion = DenoiseCompositeLoss(
        asinh_scale=cfg_model.asinh_scale,
        w_asinh=args.w_asinh,
        w_wst=args.w_wst,
        w_phot=args.w_phot,
        w_grad=args.w_grad,
        w_pinpoint=args.w_pinpoint,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=1e-5)

    train_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=args.image_size,
            channels=1,
            psf_mode="wave_optics",
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=42,
        )
    )
    val_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=1,
            psf_mode="wave_optics",
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=777,
        )
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    n_params = model.count_parameters()
    print(f"Model preset={args.preset}, params={n_params:,}, device={device}, backend={train_gen.resolved_backend}")

    best_score = -1e9
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    running_loss = 0.0

    for step in range(1, args.steps + 1):
        model.train()
        batch = train_gen.generate_batch(args.batch_size, return_noiseless=True, v11_augment=args.v11_augment)
        degraded = batch["degraded"].to(device, non_blocking=True)
        noiseless = batch["degraded_noiseless"].to(device, non_blocking=True)

        u = torch.rand(args.batch_size, device=device)
        alpha = torch.where(
            u < 0.25,
            torch.ones_like(u),
            torch.where(u < 0.30, torch.zeros_like(u), 0.20 + 0.80 * torch.rand(args.batch_size, device=device)),
        )
        detail = torch.rand(args.batch_size, device=device)

        a_view = alpha.view(-1, 1, 1, 1)
        target = (1.0 - a_view) * degraded + a_view * noiseless

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model(degraded, denoise_strength=alpha, detail_preserve=detail)
            loss, loss_parts = criterion(pred, target, detail_preserve=detail)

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
                f"(asinh={loss_parts['loss_asinh']:.4f}, wst={loss_parts['loss_wst']:.4f}, "
                f"phot={loss_parts['loss_phot']:.4f}) lr={scheduler.get_last_lr()[0]:.2e} "
                f"elapsed={dt_elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ema_model.eval()
            val_gen._param_seed_counter = 777

            def _eval_fn(x_in: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    return ema_model(x_in.to(device).float(), denoise_strength=1.0, detail_preserve=0.5).float()

            metrics = evaluate_denoise_suite(
                _eval_fn,
                val_gen,
                n_batches=4,
                batch_size=4,
                seed=2000,
                asinh_scale=cfg_model.asinh_scale,
            )
            metrics["step"] = step
            history.append(metrics)
            print(f"  [eval step {step}] {json.dumps(metrics)}", flush=True)

            # Prioritize unbiased signed photometry (< 0.5%) and cal R2 >= 0.999, then maximize PSNR gain
            signed_bias_abs = abs(metrics["median_signed_phot_bias_pct"])
            cal_r2 = metrics["cal_phot_r2"]
            bias_ok = signed_bias_abs < 0.5 and (math.isnan(cal_r2) or cal_r2 >= 0.999)
            score = (100.0 if bias_ok else -10.0 * signed_bias_abs) + metrics["psnr_gain_asinh_db"]
            if score > best_score:
                best_score = score
                best_metrics = dict(metrics)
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
