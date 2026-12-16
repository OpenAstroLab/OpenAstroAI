"""Traditional astronomical denoising baselines (Multiscale Total Generalized Variation)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from openastroai.models.denoise_nafnet import asinh_stretch, asinh_unstretch


def _estimate_noise_mad(y: torch.Tensor) -> torch.Tensor:
    """Estimate per-image noise std in ``y`` via 2D diagonal Haar MAD."""
    hh = y[:, :, 1:, 1:] - y[:, :, 1:, :-1] - y[:, :, :-1, 1:] + y[:, :, :-1, :-1]
    flat = hh.abs().reshape(y.shape[0], y.shape[1], -1)
    med = torch.median(flat, dim=-1).values
    sigma = med / (0.67448975 * 2.0)
    return sigma.clamp_min(1e-4).unsqueeze(-1).unsqueeze(-1)


def _grad(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ux = F.pad(u[:, :, :, 1:] - u[:, :, :, :-1], (0, 1, 0, 0))
    uy = F.pad(u[:, :, 1:, :] - u[:, :, :-1, :], (0, 0, 0, 1))
    return ux, uy


def _div(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    # Adjoint of forward differences with zero Neumann boundary
    px_pad = F.pad(px[:, :, :, :-1], (1, 0, 0, 0)) - F.pad(px[:, :, :, :-1], (0, 1, 0, 0))
    py_pad = F.pad(py[:, :, :-1, :], (0, 0, 1, 0)) - F.pad(py[:, :, :-1, :], (0, 0, 0, 1))
    return -(px_pad + py_pad)


def _solve_tgv_2d(
    f: torch.Tensor,
    alpha1: torch.Tensor,
    alpha0: torch.Tensor,
    *,
    n_iters: int = 50,
    u_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Chambolle-Pock primal-dual solver for 2nd-order Total Generalized Variation."""
    u = f.clone() if u_init is None else u_init.clone()
    u_bar = u.clone()
    vx = torch.zeros_like(f)
    vy = torch.zeros_like(f)
    vx_bar = torch.zeros_like(f)
    vy_bar = torch.zeros_like(f)

    px = torch.zeros_like(f)
    py = torch.zeros_like(f)
    qxx = torch.zeros_like(f)
    qyy = torch.zeros_like(f)
    qxy = torch.zeros_like(f)

    tau = 0.25
    sigma_d = 0.25

    for _ in range(n_iters):
        ux, uy = _grad(u_bar)
        px = px + sigma_d * (ux - vx_bar)
        py = py + sigma_d * (uy - vy_bar)
        p_norm = torch.sqrt(px * px + py * py + 1e-12)
        p_scale = torch.maximum(torch.ones_like(p_norm), p_norm / alpha1)
        px = px / p_scale
        py = py / p_scale

        dvx_x, dvx_y = _grad(vx_bar)
        dvy_x, dvy_y = _grad(vy_bar)
        sym_xy = 0.5 * (dvx_y + dvy_x)
        qxx = qxx + sigma_d * dvx_x
        qyy = qyy + sigma_d * dvy_y
        qxy = qxy + sigma_d * sym_xy
        q_norm = torch.sqrt(qxx * qxx + qyy * qyy + 2.0 * qxy * qxy + 1e-12)
        q_scale = torch.maximum(torch.ones_like(q_norm), q_norm / alpha0)
        qxx = qxx / q_scale
        qyy = qyy / q_scale
        qxy = qxy / q_scale

        # Primal updates
        u_prev = u
        u = (u + tau * (_div(px, py) + f)) / (1.0 + tau)

        vx_prev = vx
        vy_prev = vy
        # Adjoint of sym_grad applied to (qxx, qyy, qxy)
        div_qx = _div(qxx, qxy)
        div_qy = _div(qxy, qyy)
        vx = vx + tau * (px + div_qx)
        vy = vy + tau * (py + div_qy)

        u_bar = 2.0 * u - u_prev
        vx_bar = 2.0 * vx - vx_prev
        vy_bar = 2.0 * vy - vy_prev

    return u


@torch.no_grad()
def multiscale_tgv_denoise(
    image: torch.Tensor,
    *,
    alpha1_mult: float = 1.35,
    alpha0_ratio: float = 2.0,
    n_iters: int = 50,
    scales: int = 2,
    asinh_scale: float = 0.05,
) -> torch.Tensor:
    """Noise-adaptive 2-scale TGV denoiser operating in the invertible Asinh domain."""
    work_dtype = torch.float32
    y = asinh_stretch(image.to(dtype=work_dtype), asinh_scale)
    sigma = _estimate_noise_mad(y)

    u_init = None
    if scales >= 2 and min(y.shape[-2], y.shape[-1]) >= 64:
        y_coarse = F.avg_pool2d(y, kernel_size=2, stride=2)
        sigma_c = sigma * 0.5
        a1_c = alpha1_mult * sigma_c
        u_coarse = _solve_tgv_2d(
            y_coarse,
            alpha1=a1_c,
            alpha0=alpha0_ratio * a1_c,
            n_iters=max(n_iters // 2, 20),
        )
        u_init = F.interpolate(u_coarse, size=y.shape[-2:], mode="bilinear", align_corners=False)

    a1 = alpha1_mult * sigma
    u_fine = _solve_tgv_2d(
        y,
        alpha1=a1,
        alpha0=alpha0_ratio * a1,
        n_iters=n_iters,
        u_init=u_init,
    )
    return asinh_unstretch(u_fine, asinh_scale).to(dtype=image.dtype)
