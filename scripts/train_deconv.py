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
from openastroai.models import AstroDeconvConfig, AstroDeconvNAFNet, warm_start_state_dict
from openastroai.models.denoise_nafnet import asinh_stretch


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
    parser.add_argument("--psf-multiscale", action="store_true")
    parser.add_argument("--correct-only-adapter", action="store_true")
    parser.add_argument("--freeze-base", action="store_true")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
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
    parser.add_argument("--w-correct-only", type=float, default=0.0)
    parser.add_argument("--w-teacher-distill", type=float, default=0.0)
    parser.add_argument("--teacher-mono", type=str, default=None)
    parser.add_argument("--w-anchor", type=float, default=0.0)
    parser.add_argument("--anchor-ckpt", type=str, default=None)
    parser.add_argument("--clean-patch-dir", type=str, default=None)
    parser.add_argument("--clean-patch-mix-prob", type=float, default=0.35)
    parser.add_argument("--v11-augment", action="store_true")
    parser.add_argument("--v22-augment", action="store_true")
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
        psf_multiscale=args.psf_multiscale,
        correct_only_adapter=args.correct_only_adapter,
    )
    model = AstroDeconvNAFNet(cfg_model).to(device)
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

    if args.freeze_base and args.correct_only_adapter:
        trainable = 0
        for name, p in model.named_parameters():
            if name.startswith("correct_only_adapter."):
                p.requires_grad_(True)
                trainable += p.numel()
            else:
                p.requires_grad_(False)
        print(f"Frozen base v2.1 Deconv U-Net; training correct_only_adapter only ({trainable:,} trainable params)")

    anchor_model: AstroDeconvNAFNet | None = None
    if args.anchor_ckpt is not None and args.w_anchor > 0.0:
        a_ckpt = torch.load(args.anchor_ckpt, map_location=device, weights_only=False)
        a_cfg_d = dict(a_ckpt["config"])
        for k in ("enc_blk_nums", "dec_blk_nums"):
            if k in a_cfg_d and not isinstance(a_cfg_d[k], tuple):
                a_cfg_d[k] = tuple(a_cfg_d[k])
        anchor_model = AstroDeconvNAFNet(AstroDeconvConfig(**a_cfg_d)).to(device)
        anchor_model.load_state_dict(a_ckpt["model_state_dict"])
        anchor_model.eval()
        for p_a in anchor_model.parameters():
            p_a.requires_grad_(False)
        print(f"Loaded frozen Deconv anchor from {args.anchor_ckpt} (w_anchor={args.w_anchor})")

    teacher_model: AstroDeconvNAFNet | None = None
    if args.teacher_mono is not None and args.w_teacher_distill > 0.0 and args.channels == 3:
        t_ckpt = torch.load(args.teacher_mono, map_location=device, weights_only=False)
        t_cfg = AstroDeconvConfig(**t_ckpt["config"])
        teacher_model = AstroDeconvNAFNet(t_cfg).to(device)
        teacher_model.load_state_dict(t_ckpt["model_state_dict"])
        teacher_model.eval()
        for p_t in teacher_model.parameters():
            p_t.requires_grad_(False)
        print(f"Loaded frozen Mono teacher from {args.teacher_mono} (psf_prior_channels={t_cfg.psf_prior_channels})")

    criterion = DeconvCompositeLoss(
        asinh_scale=cfg_model.asinh_scale,
        w_phot=args.w_phot,
        w_low_snr_quiet=args.w_low_snr_quiet,
        w_flux_conserve=args.w_flux_conserve,
        w_peak_guard=args.w_peak_guard,
        w_rgb_color=args.w_rgb_color,
    ).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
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

    grad_accum = max(1, int(args.grad_accum))
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss_total = 0.0
        loss_parts: dict[str, float] = {}
        for _ in range(grad_accum):
            cond_ov = (1.0, 0.0, 0.0) if (args.freeze_base and args.correct_only_adapter) else None
            batch = train_gen.generate_deconv_batch(
                args.batch_size,
                cond_override=cond_ov,
                snr_range=(5.0, 40.0) if (args.v11_augment or args.v22_augment) else (15.0, 40.0),
                analytic_mix_prob=0.70 if (args.freeze_base and args.correct_only_adapter) else (0.65 if args.v22_augment else 0.5),
                v11_augment=(args.v11_augment or args.v22_augment),
                v22_augment=args.v22_augment,
            )
            inp = batch["input"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            cond = batch["cond_vec"].to(device, non_blocking=True)
            m_star = batch["star_mask"].to(device, non_blocking=True)
            m_gal = batch["gal_mask"].to(device, non_blocking=True)
            has_adc = batch.get("has_adc")
            if has_adc is not None:
                has_adc = has_adc.to(device, non_blocking=True)
            psf_map = batch["psf_map"].to(device, non_blocking=True) if args.psf_prior_channels > 0 else None
            if psf_map is not None:
                drop_p = 0.10 if args.v22_augment else 0.15
                drop = (torch.rand((inp.shape[0], 1, 1, 1), device=device) < drop_p).to(psf_map.dtype)
                psf_map = psf_map * (1.0 - drop)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model.forward_tensor(inp, cond, psf_map=psf_map)
                loss, loss_parts = criterion(pred, tgt, m_star, m_gal)

                co_mask = (cond[:, 0] > 0.5) & (cond[:, 1] < 0.05) & (cond[:, 2] < 0.05)
                loss_co_val = 0.0
                if args.w_correct_only > 0.0 and bool(co_mask.any()):
                    y_p_co = asinh_stretch(pred[co_mask].float(), cfg_model.asinh_scale)
                    y_t_co = asinh_stretch(tgt[co_mask].float(), cfg_model.asinh_scale)
                    m_co = m_star[co_mask].float()
                    w_co_pix = 1.0 + 10.0 * m_co
                    loss_co_pix = (w_co_pix * torch.sqrt((y_p_co - y_t_co) ** 2 + 1e-6)).mean()
                    # Spatial gradient fidelity on stars in Correct-Only mode directly rounds coma tails
                    dx_p = y_p_co[:, :, :, 1:] - y_p_co[:, :, :, :-1]
                    dx_t = y_t_co[:, :, :, 1:] - y_t_co[:, :, :, :-1]
                    dy_p = y_p_co[:, :, 1:, :] - y_p_co[:, :, :-1, :]
                    dy_t = y_t_co[:, :, 1:, :] - y_t_co[:, :, :-1, :]
                    loss_co_grad = 0.5 * (
                        ((1.0 + 6.0 * m_co[:, :, :, 1:]) * (dx_p - dx_t).abs()).mean()
                        + ((1.0 + 6.0 * m_co[:, :, 1:, :]) * (dy_p - dy_t).abs()).mean()
                    )
                    loss_co = loss_co_pix + 0.8 * loss_co_grad
                    loss = loss + args.w_correct_only * loss_co
                    loss_co_val = float(loss_co.detach().item())

                loss_td_val = 0.0
                if teacher_model is not None and args.w_teacher_distill > 0.0:
                    td_mask = co_mask & (~has_adc) if has_adc is not None else co_mask
                    if bool(td_mask.any()):
                        k_td = int(td_mask.sum().item())
                        inp_td = inp[td_mask]
                        inp_1c = inp_td.reshape(k_td * 3, 1, inp.shape[-2], inp.shape[-1])
                        cond_1c = cond[td_mask].repeat_interleave(3, dim=0)
                        psf_1c = (
                            psf_map[td_mask].repeat_interleave(3, dim=0)
                            if (psf_map is not None and teacher_model.config.psf_prior_channels > 0)
                            else None
                        )
                        with torch.no_grad():
                            teach_out = teacher_model.forward_tensor(inp_1c, cond_1c, psf_map=psf_1c).reshape(
                                k_td, 3, inp.shape[-2], inp.shape[-1]
                            )
                        y_p_td = asinh_stretch(pred[td_mask].float(), cfg_model.asinh_scale)
                        y_tea_td = asinh_stretch(teach_out.float(), cfg_model.asinh_scale)
                        w_td_pix = 1.0 + 8.0 * m_star[td_mask].float()
                        loss_td = (w_td_pix * torch.sqrt((y_p_td - y_tea_td) ** 2 + 1e-6)).mean()
                        loss = loss + args.w_teacher_distill * loss_td
                        loss_td_val = float(loss_td.detach().item())

                loss_anc_val = 0.0
                if anchor_model is not None and args.w_anchor > 0.0:
                    # Lock full-deconv / standard sharpening color & false-star safety to frozen v2.1.0 RGB
                    anc_mask = ~co_mask
                    if bool(anc_mask.any()):
                        with torch.no_grad():
                            psf_a = psf_map[anc_mask] if (psf_map is not None and anchor_model.config.psf_prior_channels > 0) else None
                            anc_out = anchor_model.forward_tensor(inp[anc_mask], cond[anc_mask], psf_map=psf_a)
                        y_p_a = asinh_stretch(pred[anc_mask].float(), cfg_model.asinh_scale)
                        y_a_a = asinh_stretch(anc_out.float(), cfg_model.asinh_scale)
                        loss_anc = torch.sqrt((y_p_a - y_a_a) ** 2 + 1e-6).mean()
                        loss = loss + args.w_anchor * loss_anc
                        loss_anc_val = float(loss_anc.detach().item())

                loss_parts["loss_co"] = loss_co_val
                loss_parts["loss_teacher"] = loss_td_val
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
                f"(asinh={loss_parts['loss_asinh']:.4f}, grad={loss_parts['loss_grad']:.4f}, "
                f"ring={loss_parts['loss_anti_ring']:.4f}, phot={loss_parts['loss_phot']:.4f}, "
                f"flux={loss_parts['loss_flux_conserve']:.4f}, peak={loss_parts['loss_peak_guard']:.4f}, "
                f"rgb={loss_parts['loss_rgb_color']:.4f}, co={loss_parts.get('loss_co', 0.0):.4f}, "
                f"tea={loss_parts.get('loss_teacher', 0.0):.4f}, anc={loss_parts.get('loss_anchor', 0.0):.4f}, "
                f"wst={loss_parts['loss_wst']:.4f}) lr={scheduler.get_last_lr()[0]:.2e} elapsed={dt_elapsed:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ema_model.eval()

            def _eval_fn(x_in: torch.Tensor, cond_in: torch.Tensor, psf_in: torch.Tensor | None = None) -> torch.Tensor:
                with torch.no_grad():
                    psf_t = psf_in.to(device).float() if (psf_in is not None and args.psf_prior_channels > 0) else None
                    return ema_model.forward_tensor(x_in.to(device).float(), cond_in.to(device).float(), psf_map=psf_t).float()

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
                and merged["corner_ell_deconv_median"] < 0.12
                and merged["corner_ell_correct_only_median"] < 0.12
            )
            score = (
                (1000.0 if gates_ok else 0.0)
                + 100.0 * merged["galaxy_ellipticity_pearson_r"]
                + 0.5 * merged["fwhm_shrinkage_pct"]
                - 120.0 * merged["corner_ell_deconv_median"]
                - 150.0 * merged["corner_ell_correct_only_median"]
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
