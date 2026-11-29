"""Authority labels and labelled numbers shared by every analysis module.

``EXACT``/``LOCAL``/``BOUND``/``MEASURED``/``SUPPLIED`` are the authority vocabulary, ``num``
builds a labelled number ``{value, authority, proof}``, ``premise`` a checked premise, and
``f64``/``f64_at`` the float64 CPU casts. Torch is imported inside functions only.
"""

from __future__ import annotations

import math
from typing import Any

EXACT = "derived-exact"
LOCAL = "derived-local"
BOUND = "bound"
MEASURED = "measured"
SUPPLIED = "supplied"
STATES = ("resolved", "unresolved", "refused")


def _torch():
    import torch

    return torch


def f64(x: Any) -> Any:
    """Float64 CPU copy of a tensor or array-like (exact for bf16/fp16/fp32 inputs).

    Model weights (and slices of them) are detached; float64 tensors keep autograd tracking so a
    caller's float64 replica can be differentiated through these functions.
    """
    torch = _torch()
    if isinstance(x, torch.Tensor) and (isinstance(x, torch.nn.Parameter)
                                        or (x.requires_grad and x.dtype != torch.float64)):
        x = x.detach()
    if isinstance(x, torch.Tensor):
        return x.to(device="cpu", dtype=torch.float64)
    return torch.as_tensor(x, dtype=torch.float64)


def f64_at(x: Any, index: Any) -> Any:
    """``f64(x)[index]`` without casting the rest of ``x`` (index, then cast: the same values).
    A Parameter is detached first, as ``f64`` detaches it."""
    torch = _torch()
    if isinstance(x, torch.nn.Parameter):
        x = x.detach()
    return f64(x[index])


AUTHORITIES = ("measured", "derived-exact", "derived-local", "bound", "supplied")
_RECORD_NUM: list[Any] = []


def num(value: float, authority: str, proof: str | None = None) -> dict[str, Any]:
    """A labelled number ``{value, authority, proof}``.

    Uses ``mdb.core.records.num`` when that module imports cleanly (it does in this repository);
    the local fallback below validates identically (booleans, non-numbers and non-finite floats
    refused, integers kept as integers, numpy scalars unwrapped, authority checked against the
    same vocabulary) and is used only if that import fails.
    """
    if not isinstance(value, (bool, int, float)) and hasattr(value, "item"):
        value = value.item()  # 0-d tensors and numpy scalars
    if not _RECORD_NUM:
        try:
            from mdb.core.records import num as record_num
        except Exception:  # noqa: BLE001 - any import-time failure means "not available"
            record_num = None
        _RECORD_NUM.append(record_num)
    if _RECORD_NUM[0] is not None:
        return _RECORD_NUM[0](value, authority, proof=proof)
    import numbers

    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or (not isinstance(value, numbers.Integral) and not math.isfinite(value))):
        raise ValueError("a numeric claim needs a finite number")
    if authority not in AUTHORITIES:
        raise ValueError(f"authority must be one of {', '.join(AUTHORITIES)}")
    out: dict[str, Any] = {
        "value": int(value) if isinstance(value, numbers.Integral) else float(value),
        "authority": authority}
    if proof is not None:
        if not isinstance(proof, str) or not proof or proof != proof.strip():
            raise ValueError("proof must be short text")
        out["proof"] = proof
    return out


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def premise(holds: bool, value: float, tolerance: float | None, proof: str, *,
            authority: str = MEASURED) -> dict[str, Any]:
    """One checked premise: ``{holds, value: num, tolerance: num | None}``.

    ``value`` is the checked quantity (``measured`` unless stated); ``tolerance`` is the limit the
    check used, a constant chosen here (``supplied``), or ``None`` when no limit applies.
    """
    return {"holds": bool(holds),
            "value": num(float(value), authority, proof) if _is_finite(value) else None,
            "tolerance": None if tolerance is None else num(float(tolerance), SUPPLIED, proof)}
