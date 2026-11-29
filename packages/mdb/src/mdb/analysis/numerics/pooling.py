"""Donor pooling: the labels and pooled verdict of a causal null measured over donors.

``informative`` says whether a donor's patched value differs (bitwise) from the base's,
``label`` is the text a reader sees (``no effect (1 donor)``, ``no effect (16 donors, 12
informative)``), ``stamp`` puts ``donors`` and ``label`` on a verdict and ``pooled`` pools
per-donor verdicts by ``RULE``. The multi-donor runners are in ``measure.donors``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .labels import MEASURED, SUPPLIED, num

EFFECT, NO_EFFECT, UNRESOLVED = "effect", "no effect", "unresolved"
RULE = ("pooled over donors: effect when >= 1 donor has an effect; no effect when every donor "
        "was measured and none had; else unresolved. informative = the donor's patched value "
        "differs (bitwise) from the base value at the patched site")


def _torch():
    import torch

    return torch


def informative(base: Any, donor: Any) -> bool | None:
    """Whether the donor's value differs from the base's (bitwise, in the stored dtype); None
    when either is missing or the shapes differ."""
    if base is None or donor is None:
        return None
    torch = _torch()
    base, donor = torch.as_tensor(base), torch.as_tensor(donor)
    if base.shape != donor.shape and base.numel() != donor.numel():
        return None
    return not torch.equal(base.reshape(-1).to(donor.dtype).cpu(), donor.reshape(-1).cpu())


def label(verdict: str, n: int = 1, k: int | None = None) -> str:
    """The text of a verdict with its donor count (module docstring); effects and unresolved
    verdicts of one donor are printed as they are."""
    if verdict != NO_EFFECT and n == 1:
        return verdict
    if n == 1:
        if k == 0:
            return f"{verdict} (1 donor, not informative: the donor value equals the base)"
        return f"{verdict} (1 donor)"
    shown = "informative not measured" if k is None else f"{k} informative"
    return f"{verdict} ({n} donors, {shown})"


def stamp(effect: dict[str, Any], n: int = 1, k: int | None = None) -> dict[str, Any]:
    """Attach ``donors`` and ``label`` to a verdict dict (``verdict.decide``'s, or any dict with
    a ``verdict``); returns it."""
    effect["donors"] = {"n": num(int(n), SUPPLIED),
                        "informative": (num(int(k), MEASURED) if k is not None else
                                        {"compared": False,
                                         "reason": "the donor value was not compared with the "
                                                   "base value"})}
    effect["label"] = label(effect["verdict"], n, k)
    return effect


def pooled(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool per-donor verdicts. Each row: ``verdict`` and ``informative`` (bool or None), and
    optionally ``path_diverged`` (bool). Returns the pooled verdict with its counts and label."""
    n = len(rows)
    verdicts = [r["verdict"] for r in rows]
    known = [r.get("informative") for r in rows]
    k = None if any(x is None for x in known) else sum(bool(x) for x in known)
    n_effect = sum(v == EFFECT for v in verdicts)
    if n_effect:
        verdict = EFFECT
    elif n and all(v == NO_EFFECT for v in verdicts):
        verdict = NO_EFFECT
    else:
        verdict = UNRESOLVED
    out = {"verdict": verdict, "n_donors": n, "n_informative": k, "n_effect": n_effect,
           "n_unresolved": sum(v not in (EFFECT, NO_EFFECT) for v in verdicts),
           "rule": RULE}
    if any("path_diverged" in r for r in rows):
        out["n_path_diverged"] = sum(bool(r.get("path_diverged")) for r in rows)
    out["label"] = (f"effect ({n_effect} of {n} donors, {k} informative)" if verdict == EFFECT
                    and n > 1 else label(verdict, n, k))
    return out


__all__ = ["EFFECT", "NO_EFFECT", "RULE", "UNRESOLVED", "informative", "label", "pooled", "stamp"]
