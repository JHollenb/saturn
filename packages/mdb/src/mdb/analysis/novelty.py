"""Novelty of a candidate intermediate: is a cell's value new, or a re-encoding of the input?

A forecast or an interchange test names a causal unit next to the consumer. On a shortcut program
(no intermediate is ever computed) that unit is the input itself, and multi-donor interchange
still confirms it causal (binary ground truth 2026-11-16, study L). What separates a bridge from a
re-encoded input is a cross-item test of the unit's *value*. This module holds that test and the
walk that applies it along a reads graph.

``bridge_share``: for one cell address aligned across N items (``values[i]`` the cell's value on
item ``i``, ``None`` where the item has no such cell), each item's

    share_i = 1 - mean ||v_i - v_j||^2 over same-bridge partners j (another descriptor)
                / mean ||v_i - v_k||^2 over different-bridge partners k of the same family

``share`` is the part of the cell's cross-item variation that the bridge label explains, with the
family (prompt template) held fixed in the denominator: 1 when same-bridge items carry the same
value, 0 when a same-bridge partner is no closer than any other item of the family, negative when
it is farther. With unique descriptors, ``1 - share`` is the descriptor-specific part, so
``share >= 0.5`` reads "explained more by the bridge than by the descriptor".

``novelty``: the verdict of each item at one cell, against a ``reference`` representation of the
same items' input (for a language model: the descriptor's token embeddings; for a program: the
input bytes). The cell is ``novel`` when ``share >= min_share`` and ``share - share_ref >=
min_gain``: the bridge structure is in the cell and was not already in the input. ``input
re-encoding`` when the share passes but the input already carries it (a shortcut whose input names
the bridge has ``share_ref = 1``, so nothing downstream of it can be novel). ``no bridge code``
when ``share < min_share``. ``undecidable`` when the item has no same-bridge or no
different-bridge partner, or no cell.

The answer clause (not a re-encoding of the answer) needs items where bridge and answer
partitions differ. ``answer_separable`` reports whether they do; when the answer is a one-to-one
function of the bridge on the given items, the clause cannot be decided from identities and the
verdict says so instead of passing it silently.

``walk_back``: breadth-first along a caller-supplied ``parents`` function from a start node
(a forecast's cell) to the first node whose ``passes`` is true, visiting each step's parents in
the order given. Returns the node, the step, the visit order and the passing nodes seen.

Labels: every share is ``derived-exact`` from the supplied values (float64); the verdict is a rule
applied to it. Importing this module does not import torch.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import Any

NOVEL, INPUT, NO_CODE, UNDECIDABLE = ("novel", "input re-encoding", "no bridge code",
                                      "undecidable")
RULE = ("novel when share >= min_share and share - share_ref >= min_gain; share = 1 - mean sq "
        "distance to same-bridge partners / mean sq distance to different-bridge same-family "
        "items")


def _torch():
    import torch

    return torch


def _stack(values: Sequence[Any]) -> tuple[Any, list[bool]]:
    """(N, d) float64 tensor with zero rows where a value is missing, and the presence mask."""
    torch = _torch()
    present = [v is not None for v in values]
    if not any(present):
        return torch.zeros(len(values), 1, dtype=torch.float64), present
    d = next(torch.as_tensor(v).numel() for v in values if v is not None)
    out = torch.zeros(len(values), d, dtype=torch.float64)
    for i, v in enumerate(values):
        if v is not None:
            out[i] = torch.as_tensor(v).reshape(-1).to(torch.float64).cpu()
    return out, present


def bridge_share(values: Sequence[Any], bridge: Sequence[Hashable], family: Sequence[Hashable],
                 *, items: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """Per-item bridge share of one aligned cell (module docstring). ``items``: the indices to
    score (default all); every index with a value is a partner."""
    torch = _torch()
    n = len(values)
    if not (len(bridge) == len(family) == n):
        raise ValueError("values, bridge and family need one entry per item")
    x, present = _stack(values)
    d2 = torch.cdist(x, x).pow(2)
    code = {}
    b = torch.tensor([code.setdefault(v, len(code)) for v in bridge])
    fcode = {}
    f = torch.tensor([fcode.setdefault(v, len(fcode)) for v in family])
    p = torch.tensor(present)
    both = p[:, None] & p[None, :]
    same = (b[:, None] == b[None, :]) & both & ~torch.eye(n, dtype=torch.bool)
    diff = (b[:, None] != b[None, :]) & (f[:, None] == f[None, :]) & both
    ns, nd = same.sum(1), diff.sum(1)
    ds = (d2 * same).sum(1) / ns.clamp(min=1)
    dd = (d2 * diff).sum(1) / nd.clamp(min=1)
    out = []
    for i in (range(n) if items is None else items):
        if not present[i]:
            out.append({"item": i, "share": None, "n_same": 0, "n_diff": 0, "reason": "no cell"})
            continue
        row = {"item": i, "n_same": int(ns[i]), "n_diff": int(nd[i])}
        if not ns[i] or not nd[i]:
            row.update(share=None, reason="no same-bridge partner" if not ns[i]
                       else "no different-bridge item in the family")
        elif float(dd[i]) == 0.0:
            row.update(share=None, reason="all different-bridge items carry the same value")
        else:
            row.update(share=1.0 - float(ds[i]) / float(dd[i]), same_sq=float(ds[i]),
                       diff_sq=float(dd[i]))
        out.append(row)
    return out


def answer_separable(bridge: Sequence[Hashable], answer: Sequence[Hashable]) -> bool:
    """Whether the answer partition differs from the bridge partition on these items (some pair
    shares one label but not the other)."""
    b2a: dict[Hashable, set] = {}
    a2b: dict[Hashable, set] = {}
    for b, a in zip(bridge, answer):
        b2a.setdefault(b, set()).add(a)
        a2b.setdefault(a, set()).add(b)
    return any(len(s) > 1 for s in b2a.values()) or any(len(s) > 1 for s in a2b.values())


def novelty(values: Sequence[Any], reference: Sequence[Any], bridge: Sequence[Hashable],
            family: Sequence[Hashable], *, answer: Sequence[Hashable] | None = None,
            items: Sequence[int] | None = None, min_share: float = 0.5,
            min_gain: float = 0.25, reference_shares: Sequence[dict] | None = None
            ) -> list[dict[str, Any]]:
    """Per-item novelty verdict of one aligned cell (module docstring). ``reference``: the
    items' input representation (ignored when ``reference_shares``, a previous
    ``bridge_share(reference, ...)`` over all items, is given). ``answer``: the answer labels;
    when separable from the bridge, the cell must also beat the answer share by ``min_gain``."""
    idx = list(range(len(values))) if items is None else list(items)
    cell = bridge_share(values, bridge, family, items=idx)
    ref_all = (reference_shares if reference_shares is not None
               else bridge_share(reference, bridge, family))
    ref = {r["item"]: r for r in ref_all}
    sep = answer is not None and answer_separable(bridge, answer)
    ans = {r["item"]: r for r in bridge_share(values, answer, family, items=idx)} if sep else {}
    out = []
    for row in cell:
        i = row["item"]
        r = ref.get(i, {})
        share, sref = row.get("share"), r.get("share")
        res = {"item": i, "share": share, "share_ref": sref, "n_same": row["n_same"],
               "n_diff": row["n_diff"]}
        if answer is None:
            res["answer_clause"] = "not given"
        elif not sep:
            res["answer_clause"] = ("not decidable: the answer is a one-to-one function of the "
                                    "bridge on these items")
        else:
            res["share_answer"] = ans[i].get("share")
        if share is None or sref is None:
            res["verdict"] = UNDECIDABLE
            res["reason"] = row.get("reason") or r.get("reason") or "no reference"
        elif share < min_share:
            res["verdict"] = NO_CODE
        elif share - sref < min_gain:
            res["verdict"] = INPUT
        elif sep and res.get("share_answer") is not None and share - res["share_answer"] < min_gain:
            res["verdict"] = "answer re-encoding"
        else:
            res["verdict"] = NOVEL
        res["gain"] = None if share is None or sref is None else share - sref
        out.append(res)
    return out


def permutation_null(values: Sequence[Any], bridge: Sequence[Hashable],
                     family: Sequence[Hashable], *, n: int = 200, seed: int = 0) -> dict:
    """Median item share with bridge labels shuffled within each family (``n`` shuffles): the
    share a cell gets from the label structure alone. Returns the per-shuffle medians' median,
    5th and 95th percentiles."""
    import random
    import statistics

    rng = random.Random(seed)
    meds = []
    fams: dict[Hashable, list[int]] = {}
    for i, f in enumerate(family):
        fams.setdefault(f, []).append(i)
    for _ in range(n):
        shuffled = list(bridge)
        for idx in fams.values():
            labels = [bridge[i] for i in idx]
            rng.shuffle(labels)
            for i, b in zip(idx, labels):
                shuffled[i] = b
        shares = [r["share"] for r in bridge_share(values, shuffled, family)
                  if r.get("share") is not None]
        if shares:
            meds.append(statistics.median(shares))
    if not meds:
        return {"n": 0}
    meds.sort()
    pick = lambda q: meds[min(len(meds) - 1, int(q * len(meds)))]  # noqa: E731
    return {"n": len(meds), "median": statistics.median(meds), "p05": pick(0.05),
            "p95": pick(0.95)}


def walk_back(start: Hashable, parents: Callable[[Hashable], Sequence[Hashable]],
              passes: Callable[[Hashable], bool], *, max_steps: int = 64) -> dict[str, Any]:
    """Breadth-first walk from ``start`` (step 0) through ``parents`` to the first node whose
    ``passes`` is true. Each step's frontier is the parents of the previous frontier, in order,
    without repeats. Returns ``{"found", "node", "step", "visited": [(node, step, passed)]}``."""
    frontier, seen, visited = [start], {start}, []
    for step in range(max_steps + 1):
        nxt = []
        for node in frontier:
            ok = bool(passes(node))
            visited.append((node, step, ok))
            if ok:
                return {"found": True, "node": node, "step": step, "visited": visited}
            for p in parents(node):
                if p not in seen:
                    seen.add(p)
                    nxt.append(p)
        if not nxt:
            break
        frontier = nxt
    return {"found": False, "node": None, "step": None, "visited": visited}


__all__ = ["INPUT", "NOVEL", "NO_CODE", "RULE", "UNDECIDABLE", "answer_separable",
           "bridge_share", "novelty", "permutation_null", "walk_back"]
