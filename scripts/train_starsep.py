#!/usr/bin/env python3
"""Train Phase 2 AstroStarSepNet on RTX 4090 with online GPU wave-optics + ObsCU galaxy cores."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import torch

from openastroai.data import AstroDegradationConfig, OnlineAstroPairGenerator
from openastroai.eval import evaluate_starsep_suite
from openastroai.losses import StarSepCompositeLoss
from openastroai.models import AstroStarSepConfig, AstroStarSepNet, warm_start_state_dict
from openastroai.models.denoise_nafnet import asinh_stretch


def update_ema(ema_model: AstroStarSepNet, model: AstroStarSepNet, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 AstroStarSepNet.")
    parser.add_argument("--preset", type=str, default="base", choices=("base", "tiny"))
    parser.add_argument("--channels", type=int, default=1, choices=(1, 3))
    parser.add_argument("--context-bridge", action="store_true")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--w-starless", type=float, default=1.0)
    parser.add_argument("--w-stars", type=float, default=1.2)
    parser.add_argument("--w-mask", type=float, default=0.5)
    parser.add_argument("--w-gal-protect", type=float, default=3.0)
    parser.add_argument("--w-wst", type=float, default=0.25)
    parser.add_argument("--w-bright-complete", type=float, default=0.0)
    parser.add_argument("--w-undershoot", type=float, default=0.0)
    parser.add_argument("--w-local-bg", type=float, default=0.0)
    parser.add_argument("--w-rgb-color", type=float, default=0.0)
    parser.add_argument("--w-artifact", type=float, default=0.0)
    parser.add_argument("--w-anchor", type=float, default=0.0)
    parser.add_argument("--anchor-ckpt", type=str, default=None)
    parser.add_argument("--v11-augment", action="store_true")
    parser.add_argument("--v22-augment", action="store_true")
    parser.add_argument("--clean-patch-dir", type=str, default=None)
    parser.add_argument("--clean-patch-mix-prob", type=float, default=0.35)
    parser.add_argument("--output", type=str, default="checkpoints/starsep_nafnet_phase2.pt")
    parser.add_argument("--report", type=str, default="reports/phase2_starsep_train.json")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--warm-start-mono", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    cfg_model = AstroStarSepConfig.from_preset(
        args.preset,
        in_channels=args.channels,
        asinh_scale=0.05,
        context_bridge=args.context_bridge,
    )
    model = AstroStarSepNet(cfg_model).to(device)
    ema_model = copy.deepcopy(model).eval()

    if args.warm_start_mono is not None:
        ckpt = torch.load(args.warm_start_mono, map_location=device, weights_only=False)
        sd = warm_start_state_dict(ckpt["model_state_dict"], model)
        model.load_state_dict(sd)
        ema_model.load_state_dict(sd)
    elif args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        sd = warm_start_state_dict(ckpt["model_state_dict"], model)
        model.load_state_dict(sd)
        ema_model.load_state_dict(sd)

    anchor_model: AstroStarSepNet | None = None
    if args.anchor_ckpt is not None and args.w_anchor > 0.0:
        a_ckpt = torch.load(args.anchor_ckpt, map_location=device, weights_only=False)
        a_cfg_d = dict(a_ckpt["config"])
        for k in ("enc_blk_nums", "dec_starless_blk_nums", "dec_mask_blk_nums"):
            if k in a_cfg_d and not isinstance(a_cfg_d[k], tuple):
                a_cfg_d[k] = tuple(a_cfg_d[k])
        anchor_model = AstroStarSepNet(AstroStarSepConfig(**a_cfg_d)).to(device)
        anchor_model.load_state_dict(a_ckpt["model_state_dict"])
        anchor_model.eval()
        for p_a in anchor_model.parameters():
            p_a.requires_grad_(False)
        print(f"Loaded frozen StarSep anchor from {args.anchor_ckpt} (w_anchor={args.w_anchor})")

    criterion = StarSepCompositeLoss(
        asinh_scale=cfg_model.asinh_scale,
        w_starless=args.w_starless,
        w_stars=args.w_stars,
        w_mask=args.w_mask,
        w_gal_protect=args.w_gal_protect,
        w_wst=args.w_wst,
        w_bright_complete=args.w_bright_complete,
        w_undershoot=args.w_undershoot,
        w_local_bg=args.w_local_bg,
        w_rgb_color=args.w_rgb_color,
        w_artifact=args.w_artifact,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=1e-5)

    area_scale = (float(args.image_size) / 256.0) ** 2
    train_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=args.image_size,
            channels=args.channels,
            psf_mode="wave_optics",
            n_stars_per_image=max(64, int(round(64 * area_scale))),
            n_galaxies_per_image=max(8, int(round(8 * area_scale))),
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            clean_patch_dir=args.clean_patch_dir,
            clean_patch_mix_prob=args.clean_patch_mix_prob,
            backend="auto",
            dtype="float32",
            seed=42,
        )
    )
    val_gen = OnlineAstroPairGenerator(
        AstroDegradationConfig(
            image_size=512,
            channels=args.channels,
            psf_mode="wave_optics",
            n_stars_per_image=256,
            n_galaxies_per_image=24,
            n_wavelengths=3,
            enable_halos=False,
            enable_correlated_noise=True,
            backend="auto",
            dtype="float32",
            seed=888,
        )
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    n_params = model.count_parameters()
    print(f"StarSep preset={args.preset}, params={n_params:,}, device={device}, backend={train_gen.resolved_backend}")

    best_score = -1e9
    best_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    running_loss = 0.0

    grad_accum = max(1, int(args.grad_accum))
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss_total = 0.0
        loss_parts: dict[str, float] = {}
        for _ in range(grad_accum):
            batch = train_gen.generate_starsep_batch(
                args.batch_size,
                snr_range=(12.0, 40.0),
                v11_augment=(args.v11_augment or args.v22_augment),
                v22_augment=args.v22_augment,
            )
            inp = batch["input"].to(device, non_blocking=True)
            t_sl = batch["target_starless"].to(device, non_blocking=True)
            t_st = batch["target_stars"].to(device, non_blocking=True)
            m_star = batch["gt_star_mask"].to(device, non_blocking=True)
            m_gal = batch["gt_galaxy_core_mask"].to(device, non_blocking=True)
            m_art = batch.get("gt_artifact_mask")
            if m_art is not None:
                m_art = m_art.to(device, non_blocking=True)
            has_art = batch.get("has_v22_art")
            if has_art is not None:
                has_art = has_art.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(inp, return_aux=True)
                loss, loss_parts = criterion(pred, t_sl, t_st, m_star, m_gal, gt_artifact_mask=m_art)
                loss_anc_val = 0.0
                if anchor_model is not None and args.w_anchor > 0.0:
                    clean_sel = (~has_art) if has_art is not None else torch.ones(inp.shape[0], dtype=torch.bool, device=device)
                    if bool(clean_sel.any()):
                        with torch.no_grad():
                            anc_out = anchor_model(inp[clean_sel], return_aux=False)
                        y_p_sl = asinh_stretch(pred["starless"][clean_sel].float(), cfg_model.asinh_scale)
                        y_a_sl = asinh_stretch(anc_out["starless"].float(), cfg_model.asinh_scale)
                        y_p_st = asinh_stretch(pred["stars"][clean_sel].float(), cfg_model.asinh_scale)
                        y_a_st = asinh_stretch(anc_out["stars"].float(), cfg_model.asinh_scale)
                        loss_anc = (
                            torch.sqrt((y_p_sl - y_a_sl) ** 2 + 1e-6).mean()
                            + torch.sqrt((y_p_st - y_a_st) ** 2 + 1e-6).mean()
                        )
                        loss = loss + args.w_anchor * loss_anc
                        loss_anc_val = float(loss_anc.detach().item())
                loss_parts["loss_anchor"] = loss_anc_val
                (loss / float(grad_accum)).backward()
                step_loss_total += float(loss.detach().item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        ema_decay = min(0.999, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_decay)
        running_loss += step_loss_total

        if step % args.log_every == 0 or step == 1:
            dt_elapsed = time.perf_counter() - t_start
            avg_loss = running_loss / (1 if step == 1 else args.log_every)
            if step > 1:
                running_loss = 0.0
            print(
                f"[step {step:5d}/{args.steps}] loss={avg_loss:.4f} "
                f"(sl={loss_parts['loss_starless']:.4f}, st={loss_parts['loss_stars']:.4f}, "
                f"mask={loss_parts['loss_mask']:.4f}, gal={loss_parts['loss_gal_protect']:.4f}, "
                f"under={loss_parts['loss_undershoot']:.4f}, locbg={loss_parts['loss_local_bg']:.4f}, "
                f"rgb={loss_parts['loss_rgb_color']:.4f}, art={loss_parts.get('loss_artifact', 0.0):.4f}, "
                f"anc={loss_parts.get('loss_anchor', 0.0):.4f}) "
                f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={dt_elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ema_model.eval()

            def _eval_sep(x_in: torch.Tensor) -> dict[str, torch.Tensor]:
                with torch.no_grad():
                    return ema_model(x_in.to(device).float(), return_aux=False)

            metrics = evaluate_starsep_suite(
                _eval_sep,
                val_gen,
                n_batches=4,
                batch_size=4,
                seed=4000,
                asinh_scale=cfg_model.asinh_scale,
            )
            metrics["step"] = step
            history.append(metrics)
            print(f"  [eval step {step}] {json.dumps(metrics)}", flush=True)

            recall_ok = metrics["faint_star_recall_pct"] >= 97.0
            gal_ok = metrics["galaxy_core_false_removal_pct"] < 1.0
            score = (
                (1000.0 if (recall_ok and gal_ok) else 0.0)
                + metrics["faint_star_recall_pct"]
                - 15.0 * max(0.0, metrics["galaxy_core_false_removal_pct"] - 0.3)
                + 0.5 * metrics["starless_psnr_asinh_db"]
            )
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
