"""Rounding bounds of the margin identity: spacings of a float format, the residual-stream
adds and the head matmul (round-to-nearest, stated premises).

``_stream_rounding_bound`` bounds the roundings of the residual adds of a captured row and
``_head_bound`` the native head's dot products and output rounding; ``explain`` and
``circuits.build`` use them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..numerics.labels import f64, f64_at
from .capture import RowCapture


def _ulp(x: float, eps: float) -> float:
    """Spacing of a float format with machine epsilon ``eps`` at ``x``: ``eps 2^floor(log2|x|)``."""
    x = abs(float(x))
    return 0.0 if x == 0.0 else eps * 2.0 ** math.floor(math.log2(x))


def _half_ulp(z: Any) -> Any:
    """Per-coordinate ``1/2 ulp(|z_i|)`` of ``z``'s own dtype as float64 (0 where ``z_i = 0``)."""
    import torch

    eps = float(torch.finfo(z.dtype).eps)
    x = f64(z).reshape(-1).abs()
    spacing = eps * torch.exp2(torch.floor(torch.log2(x.clamp_min(1e-300))))
    return 0.5 * torch.where(x > 0, spacing, torch.zeros_like(x))


def _stream_rounding_bound(caps: RowCapture, originals: Sequence[Mapping[str, Any]],
                           c: Any) -> float:
    """``sum_i |c_i| sum_adds 1/2 ulp(|z_i|)`` over the residual adds of the row (without ``rho``).

    Each native add ``z = fl(x + y)`` rounds once, to nearest, in the dtype of the stream, so
    ``|z - (x + y)| <= 1/2 ulp(z)`` per coordinate (``ulp`` = spacing of the binade of the result;
    this also holds when the sum rounds up into the next binade). The adds are ``r = h + o`` and
    ``h_out = r + m`` of every layer; ``z`` is the captured ``r`` / ``h_out`` (for an edited
    ``h_out`` the pre-edit native add result when it is retained). The remainder is the exact sum
    of these roundings (``e = sum_l [r - (h + o)] + [h_out - (r + m)]`` telescopes), so
    ``|rho c^T e| <= rho sum_i |c_i| sum_adds 1/2 ulp(|z_i|)``.
    """
    total = 0 * c
    for layer, ports in enumerate(caps.ports):
        held = originals[layer] if layer < len(originals) else {}
        total = total + _half_ulp(ports["r"]) + _half_ulp(held.get("h_out", ports["h_out"]))
    return float(c.abs() @ total)


def _head_bound(caps: RowCapture, weight: Any, bias: Any, a: int, b: int,
                acc: Any = None) -> tuple[float | None, list]:
    """Bound on ``|native margin - (W_a - W_b).fn - (b_a - b_b)|`` and its premises.

    Each native logit is ``fl(W_j . fn + b_j)``. A length-``d`` dot product in accumulation
    precision ``u`` obeys ``|fl(w.x) - w.x| <= gamma_d sum_i |w_i x_i|``, ``gamma_d = d u / (1 - d u)``
    (any summation order, FMA allowed); a 16-bit output is then rounded once more
    (``1/2 ulp`` of the logit), and a bias add rounds once more. The margin is the float64
    difference of the two native logits, so the bound is the sum over ``j in {a, b}``.

    ``acc`` (``accumulation.Accumulation`` of the run) gives ``u`` for a 16-bit head: float32
    unless CUDA reduced-precision reductions are allowed; when ``gamma_d`` does not exist there
    the bound is None and the premises' last entry is the refusal.
    """
    import torch

    dtype = caps.logits.dtype
    sixteen = dtype in (torch.bfloat16, torch.float16)
    x = f64(caps.normed).reshape(-1)
    d = x.numel()
    if sixteen and acc is not None:
        premise = acc.premise
        gamma = acc.gamma(d)
        if gamma is None:
            return None, ["round-to-nearest", f"logit dtype {dtype}", acc.refusal(d)]
    else:
        u = 2.0 ** -24 if sixteen else float(torch.finfo(dtype).eps) / 2.0
        premise = "matmul accumulated in " + ("float32 (16-bit inputs)" if sixteen else str(dtype))
        gamma = d * u / (1.0 - d * u)
    logits = caps.logits.reshape(-1)
    rounds = (1 if sixteen else 0) + (1 if bias is not None else 0)
    spacing = float(torch.finfo(dtype).eps)
    total = 0.0
    for j in (a, b):
        total += gamma * float((f64_at(weight, j) * x).abs().sum())   # one row, not the head
        total += rounds * 0.5 * _ulp(float(logits[j]), spacing)
    premises = ["round-to-nearest", f"logit dtype {dtype}",
                premise,
                "head output rounded once" if sixteen else "no extra output rounding"]
    if bias is not None:
        premises.append("bias added with one rounding")
    return total, premises
