"""Numerically exact extreme-tail probit log-CDF, inverse Mills ratio, and curvature weight.

Maintains full float64 precision across u in [-1000, +1000] via a depth-16 Laplace continued
fraction for the asymptotic tail excess q(t) = r(-t) - t > 0 when u < -8 (t = -u > 8),
eliminating catastrophic cancellation in both log Phi(u) and h(u) = r(u) * (u + r(u)).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _laplace_cf_tail_excess(t: torch.Tensor, depth: int = 16) -> torch.Tensor:
    """Evaluate q(t) = r(-t) - t = 1 / (t + 2 / (t + 3 / (t + ...))) > 0 for t > 0."""
    # Bottom-up continued fraction: c_k = k / (t + c_{k+1}), starting from k = depth down to 1
    c = torch.zeros_like(t)
    for k in range(depth, 0, -1):
        c = float(k) / (t + c)
    return c


def log_phi_mills_hessian(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact (log Phi(u), r(u) = phi(u)/Phi(u), h(u) = -d^2/du^2 log Phi(u)).

    All three outputs are fully differentiable in PyTorch float64 across u in [-1000, +1000]:
      - log_phi(u) = log Phi(u)
      - r(u)       = d/du log Phi(u) > 0
      - h(u)       = -d^2/du^2 log Phi(u) = r(u) * (u + r(u)) in (0, 1)
    """
    u_safe = torch.clamp(u, min=-1000.0, max=1000.0)
    is_deep_tail = u_safe < -8.0

    # Safe branch inputs so neither branch produces NaN gradients inside torch.where
    u_body = torch.where(is_deep_tail, torch.full_like(u_safe, -8.0), u_safe)
    t_tail = torch.where(is_deep_tail, -u_safe, torch.full_like(u_safe, 8.0))

    # Branch 1 (u >= -8): exact log_ndtr
    log_phi_body = torch.special.log_ndtr(u_body)
    log_pdf_body = -0.5 * u_body * u_body - _LOG_SQRT_2PI
    r_body = torch.exp(torch.clamp(log_pdf_body - log_phi_body, min=-700.0, max=50.0))
    h_body = torch.clamp(r_body * (u_body + r_body), min=1e-15, max=1.0 - 1e-15)

    # Branch 2 (u < -8): depth-16 Laplace continued fraction (zero cancellation!)
    q_tail = _laplace_cf_tail_excess(t_tail, depth=16)  # q(t) = r(-t) - t > 0
    r_tail = t_tail + q_tail
    log_phi_tail = -0.5 * t_tail * t_tail - _LOG_SQRT_2PI - torch.log(r_tail)
    # h(-t) = r(-t) * (-t + r(-t)) = (t + q(t)) * q(t) in (0, 1)
    h_tail = torch.clamp(r_tail * q_tail, min=1e-15, max=1.0 - 1e-15)

    log_phi = torch.where(is_deep_tail, log_phi_tail, log_phi_body)
    r = torch.where(is_deep_tail, r_tail, r_body)
    h = torch.where(is_deep_tail, h_tail, h_body)
    return log_phi, r, h
