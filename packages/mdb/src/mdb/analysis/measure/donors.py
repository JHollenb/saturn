"""Donor counts on causal nulls (measured on real binaries).

On real binaries, where the answer key is exact, a single resample donor wrongly said "no effect"
on 41-71% of live cells (mean over the 32 single-donor choices), and among donors whose value
differed from the base's only 0-3.5% did (MEASURED). Almost all single-donor
nulls were identity interventions: the donor carried the base's own value. A null therefore says
what it rests on:

* every ``no effect`` carries ``donors = {n, informative}``: how many donors were measured and in
  how many the patched value differed from the base's (bitwise). ``informative`` is ``None`` when
  the caller could not compare the two values (a supplied number, a vector consumer only);
* ``label`` is the text a reader sees: ``no effect (1 donor)`` for one donor, ``no effect (16
  donors, 12 informative)`` for several, ``no effect (1 donor, not informative: the donor value
  equals the base)`` for an identity patch. A bare ``no effect`` is never printed.

Multi-donor mode (``whatif``, ``compare``, ``liveness`` and ``reads`` take ``donors=``; ``sweep``
takes several origins): one native measurement per donor, then ``pooled``: ``effect`` when at least one
donor's verdict is ``effect`` (the x86 method's liveness rule: live if >= 1 donor changes y),
``no effect`` when every donor was measured and none had one, else ``unresolved``. ``n_effect``
and ``n_informative`` are reported beside it, so "1 of 16" and "16 of 16" read differently.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..numerics.labels import MEASURED, SUPPLIED, num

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


def _value(donor: Any) -> tuple[Any, Any]:
    """``(value, origin pointer)`` of a donor: a ``ValueRef`` (pool or run), a tensor or a
    number."""
    if hasattr(donor, "value") and hasattr(donor, "pointer"):
        return donor.value, dict(donor.pointer)
    return donor, None


_CELL = None


def cell_sites(address: str, kv_heads: int | None = None) -> list[tuple[int, str, int, int]]:
    """``cache.L<l>.<k|v|kv>[kv<g>|kv*, row=<r>|<a>:<b>]`` -> ``(layer, tensor, row, kv)`` sites
    (``kv`` = both tensors, ``kv*`` = every KV head, ``a:b`` = rows a..b-1). ``None`` when the
    address is not a cache cell."""
    import re

    global _CELL
    if _CELL is None:
        _CELL = re.compile(r"cache\.L(?P<l>\d+)\.(?P<t>kv|k|v)\[kv(?P<g>\d+|\*),\s*"
                           r"row=(?P<a>\d+)(?::(?P<b>\d+))?\]$")
    m = _CELL.match(address.strip())
    if m is None:
        return None
    layer = int(m["l"])
    tensors = ["k", "v"] if m["t"] == "kv" else [m["t"]]
    if m["g"] == "*":
        if kv_heads is None:
            raise ValueError("kv* needs the number of KV heads")
        heads = list(range(kv_heads))
    else:
        heads = [int(m["g"])]
    a = int(m["a"])
    rows = list(range(a, int(m["b"]))) if m["b"] is not None else [a]
    return [(layer, t, r, g) for t in tensors for r in rows for g in heads]


def whatif_cells(run: Any, sites: Sequence[tuple[int, str, int, int]] | str, donors: Sequence[Any],
                 consumer: Any, *, batch: int = 32, stepped_logits: Any = None,
                 floor_spacings: float | None = None) -> dict[str, Any]:
    """Multi-donor cache-cell interchange at the run's pending row (request
    ``mdb-donors-whatif-cache-cells``): ``sites`` (``(layer, "k"|"v", row, kv)`` or a
    ``cache.L..`` address, see ``cell_sites``) take each donor's values; one native batched
    forward per chunk through ``sweep.cell_sweep`` (the edited cells are read by the pending row
    only, as a staged ``set_cell`` is). A donor is a ``Run`` (its cache at the same sites is read,
    committed state) or a dict ``{site: tensor}``. ``consumer`` is a ``Margin`` of the pending
    row. Per donor: ``delta`` = edited margin - null margin (the chunk's own null arm), ``floor``
    = ``verdict.margin_floor`` at the null (2 spacings of the run dtype at the larger logit) plus
    the measured ``null_vs_stepped`` when ``stepped_logits`` is given; ``effect`` when
    ``|delta| > floor`` else ``no effect`` (native only, no emulated chain); ``informative`` when
    any patched cell differs bitwise from the base. Pooled with ``pooled``; ``n_flipped`` counts
    donors whose margin has the other sign than the null's."""
    from ..numerics.verdict import floors, margin_floor
    from ..predict.consumers import Margin
    from .sweep import Cell, cell_sweep

    if isinstance(sites, str):
        parsed = cell_sites(sites, int(run.adapter.num_kv_heads))
        if parsed is None:
            raise ValueError(f"not a cache cell address: {sites!r}")
        sites = parsed
    if not isinstance(consumer, Margin):
        raise ValueError("whatif_cells measures a margin M[a,b] of the pending row")
    sites = [tuple(s) for s in sites]
    base = {}
    for layer, tensor, row, kv in sites:
        base[(layer, tensor, row, kv)] = run.read_cache(layer, tensor, staged=False)[0, kv, row]
    arms, info = [], []
    for donor in donors:
        if isinstance(donor, dict):
            vals = {tuple(k): v for k, v in donor.items()}
        else:
            vals = {s: donor.read_cache(s[0], s[1], staged=False)[0, s[3], s[2]] for s in sites}
        arms.append([Cell(s[0], s[1], s[2], s[3], vals[s]) for s in sites])
        info.append(any(informative(base[s], vals[s]) for s in sites))
    tokens = [consumer.a, consumer.b]
    out = cell_sweep(run, arms, tokens=tokens, batch=batch, stepped_logits=stepped_logits)
    extra = float(out["null_vs_stepped"] or 0.0)
    null = out["null"][0]
    dtype = run.read_cache(0, "k", staged=False).dtype
    kw = {} if floor_spacings is None else {"spacings": floor_spacings}
    floor = margin_floor(null.to(dtype), 0, 1, extra=extra, **kw)
    m0 = float(null[0] - null[1])
    rows, per = [], []
    for i, lg in enumerate(out["logits"]):
        chunk_null = out["null"][i // batch]
        m_null = float(chunk_null[0] - chunk_null[1])
        m = float(lg[0] - lg[1])
        delta = m - m_null
        verdict = EFFECT if abs(delta) > floor else NO_EFFECT
        rows.append({"verdict": verdict, "informative": info[i]})
        per.append({"donor": i, "verdict": verdict, "informative": info[i], "margin": m,
                    "delta": delta, "floors": floors(delta, floor),
                    "flipped": (m > 0) != (m_null > 0)})
    return {"sites": len(sites), "consumer": consumer.text, "margin": m0, "floor": floor,
            "null_vs_stepped": out["null_vs_stepped"], **pooled(rows),
            "n_flipped": sum(p["flipped"] for p in per), "per_donor": per,
            "basis": "native batched cell_sweep; effect when |delta| > floor (2 dtype spacings at "
                     "the larger logit of the null + measured null_vs_stepped)"}


def whatif(run: Any, address: str, donors: Sequence[Any], consumer: Any, *, op: str = "replace",
           mask: Any = None, selection: str | None = None, path: bool = False) -> dict[str, Any]:
    """``propagate.whatif`` once per donor value at ``address`` (``ValueRef`` from
    ``Pool.donors`` or ``Run.ref``, tensor or number); each verdict keeps its own P20 accounting
    and donor stamp; the pooled verdict says how many donors were informative. ``path=True``
    also runs ``paths.paired`` per donor (total and frozen-selection effects). A ``cache.L..``
    cell address goes to ``whatif_cells`` (replace only; donors are runs or site dicts)."""
    from ..predict.propagate import Edit
    from ..predict.propagate import whatif as one

    if isinstance(address, str) and address.strip().startswith("cache."):
        if op != "replace" or mask is not None or selection is not None or path:
            raise ValueError("a cache-cell whatif takes replace donors only (no mask, selection "
                             "or path)")
        return {"address": address, **whatif_cells(run, address, donors, consumer)}
    rows, per = [], []
    for i, donor in enumerate(donors):
        value, origin = _value(donor)
        result = one(run, Edit(address, value, op, mask=mask, selection=selection,
                               source=f"donor {i}", origin=origin), consumer)
        effect = result.report["effect"]
        k = (effect.get("donors") or {}).get("informative", {})
        row = {"verdict": effect["verdict"], "informative": (bool(k["value"]) if "value" in k
                                                             else None)}
        entry = {"donor": i, "verdict": effect["verdict"], "label": effect.get("label"),
                 "informative": row["informative"], "delta": result.report["measured"]["delta"],
                 "record": result.report["record"], "origin": origin}
        if path:
            from .paths import paired

            report = paired(run, [(address, value, op, mask)], consumer)
            row["path_diverged"] = report["path"]["diverged"]
            entry["path"] = report
        rows.append(row)
        per.append(entry)
    return {"address": address, "consumer": getattr(consumer, "text", str(consumer)),
            **pooled(rows), "per_donor": per}


def compare(run: Any, sides: Callable[[Any], tuple[Any, Any]], donors: Sequence[Any],
            consumer: Any) -> dict[str, Any]:
    """``compare.compare`` once per donor: ``sides(donor)`` builds the two ``compare.Side``s for
    that donor. Each column (A, B, A+B) is pooled over donors."""
    from .compare import compare as one

    columns: dict[str, list[dict[str, Any]]] = {}
    per = []
    for i, donor in enumerate(donors):
        a, b = sides(donor)
        report = one(run, a, b, consumer)["report"]
        per.append({"donor": i, "verdicts": {k: v.get("label", v["verdict"])
                                             for k, v in report["verdicts"].items()}})
        for name, v in report["verdicts"].items():
            k = (v.get("donors") or {}).get("informative", {})
            columns.setdefault(name, []).append(
                {"verdict": v["verdict"], "informative": bool(k["value"]) if "value" in k
                 else None})
    return {"consumer": getattr(consumer, "text", str(consumer)),
            "columns": {name: pooled(rows) for name, rows in columns.items()}, "per_donor": per}


__all__ = ["EFFECT", "NO_EFFECT", "RULE", "UNRESOLVED", "cell_sites", "compare", "informative",
           "label", "pooled", "stamp", "whatif", "whatif_cells"]
