"""Who reads a value: the attention reads of one source row, with mass, exact contribution and a
natively measured causal verdict.

The attention value mix is exact (P06/P07): at reader row ``j`` and layer ``l`` head ``h``
writes ``A_h = sum_s p[h, s] v[kappa(h), s]`` and the layer writes ``o = sum_h W_o,h A_h``. So
the part of ``o`` that source ``s`` sends through head ``h`` is ``p[h, s] W_o,h v[kappa(h), s]``
(``derived-exact``, float64 on captured operands). A declared consumer reads it through an exact
linear map: a margin ``M[a,b]`` or a logit through the final-norm readout with the final-norm
scale ``rho`` evaluated once at the native final state (P19, the convention of
``explain_margin``), a residual-stream port of the same row (``h``, ``r``, ``h_out`` of a later
point) as itself, and ``o`` of the read's own layer (the default consumer) as itself.

The causal verdict of a read is a native measurement: the source's weight in that head is set to
zero (``p[h, src] = 0``, a masked ``replace`` at the ``p`` port) through
``analysis.predict.propagate.whatif``, which measures the consumer natively and restores the
session.
The verdict follows whatif's P20 verdict (``verdict.decide``: the native change against the
emulated change, the base and edited chains with the dtype's rounding where eager HF rounds,
within one spacing at the consumer): ``causal`` when whatif finds an effect (the native change is
not zero, as the emulation predicts) and the change exceeds ``min_effect`` (default 0); ``not
causal at this dose`` when whatif finds no effect (the dtype shows no change at the consumer);
``unresolved`` (with the reason) otherwise, or when the measurement could not be made. Both facts
are kept when they differ: a read whose exact change is real but below the dtype's resolution
at the consumer is ``not causal at this dose`` with the reason ``no change at bfloat16
resolution; exact ΔM 0.33``, and a native change that is rounding only carries its exact change.
No worst-case rounding bound gates it. Mass and effect are always reported side by side; a small
mass never hides a read.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..numerics.labels import BOUND, EXACT, MEASURED, SUPPLIED, f64, num
from ..numerics.verdict import EFFECT, NO_EFFECT
from ..predict.consumers import Refusal
from .readout import (
    HeadMix,
    Readout,
    claim,
    edited_block,
    first_row,
    head_mask,
    head_mix,
    readout,
    refused,
    size,
    unresolved,
)

VERDICTS = ("causal", "not causal at this dose", "unresolved")
_ROW = re.compile(r"t(?P<row>\d+)")
_SOURCE = re.compile(r"t(?P<row>\d+)(?:\.L(?P<layer>\d+)\.(?P<port>kr|kn|k|v))?")
_CELL = re.compile(r"cache\.L(?P<layer>\d+)\.(?P<port>k|v)\[(?P<sel>[^\]]*)\]")


# --------------------------------------------------------------------------- consumers




# --------------------------------------------------------------------------- the value mix




# --------------------------------------------------------------------------- sources


@dataclass(frozen=True)
class Source:
    """Cache cells of one source row: ``layers`` / ``kv`` / ``ports`` (``k``, ``v``) None means
    all. ``covers(layer, kv)`` asks about a read (any port); with ``port`` about one cell."""

    row: int
    layers: tuple[int, ...] | None = None
    kv: tuple[int, ...] | None = None
    text: str = ""
    ports: tuple[str, ...] | None = None

    def covers(self, layer: int, kv: int, port: str | None = None) -> bool:
        return ((self.layers is None or layer in self.layers)
                and (self.kv is None or kv in self.kv)
                and (port is None or self.ports is None or port in self.ports))


def parse_source(run: Any, text: str) -> Source:
    """``t<r>``, ``t<r>.L<l>.k|v|kn|kr`` or ``cache.L<l>.k|v[row=<r>]`` (with ``kv<i>``)."""
    text = text.strip()
    layers = run.adapter.layers
    match = _SOURCE.fullmatch(text)
    if match is not None:
        row = int(match["row"])
        layer = None if match["layer"] is None else int(match["layer"])
        if layer is not None and layer >= layers:
            raise Refusal(f"no layer {layer} in a {layers}-layer model")
        port = match["port"]
        return Source(row, None if layer is None else (layer,), None, text,
                      None if port is None else ("v",) if port == "v" else ("k",))
    match = _CELL.fullmatch(text)
    if match is None:
        raise Refusal(f"a read source is a token row t<r>, a cache-row occurrence t<r>.L<l>.k|v "
                      f"or a cache cell cache.L<l>.k|v[row=<r>], not {text!r}")
    layer = int(match["layer"])
    if layer >= layers:
        raise Refusal(f"no layer {layer} in a {layers}-layer model")
    row = kv = None
    for part in filter(None, (p.strip() for p in match["sel"].split(","))):
        key, _, value = part.partition("=")
        if not value and key.startswith("kv") and key[2:].isdigit():
            kv = int(key[2:])
        elif key == "kv" and value.isdigit():
            kv = int(value)
        elif key == "row" and value.isdigit():
            row = int(value)
        else:
            raise Refusal(f"{text}: a cache-cell source takes row=<r> and kv<i> only")
    if row is None:
        raise Refusal(f"{text}: name the source row (row=<r>)")
    if kv is not None and kv >= run.adapter.num_kv_heads:
        raise Refusal(f"{text}: no KV head {kv}")
    return Source(row, (layer,), None if kv is None else (kv,), text, (match["port"],))


def reader_rows(run: Any, source: Source, rows: str | None) -> list[int]:
    """Reader rows: the cursor's row by default; ``rows`` ``R``, ``A:B`` (half-open) or
    ``all`` (every stepped row from the source row to the cursor's row)."""
    here = int(_ROW.match(run.where)["row"])
    if rows is None:
        found = [here]
    elif rows == "all":
        found = list(range(max(source.row, first_row(run)), here + 1))
    elif re.fullmatch(r"\d+", rows):
        found = [int(rows)]
    elif re.fullmatch(r"\d+:\d+", rows):
        low, high = map(int, rows.split(":"))
        found = list(range(low, high))
    else:
        raise Refusal(f"rows is R, A:B or all, not {rows!r}")
    if not found:
        raise Refusal(f"rows={rows} names no row")
    late = [r for r in found if r > here]
    if late:
        raise Refusal(f"t{late[0]} has not been computed at {run.where}")
    early = [r for r in found if r < source.row]
    if early:
        raise Refusal(f"t{early[0]} cannot read t{source.row}: a row reads only itself and "
                      "earlier rows")
    return found


# --------------------------------------------------------------------------- reads


@dataclass
class Reads:
    """A ``reads`` result: ``report`` (bounded JSON, every number labelled) and the float64
    ``tensors`` behind it (for in-process callers and tests)."""

    report: dict[str, Any]
    tensors: dict[str, Any]


def _consumer_for(run: Any, consumer: Any, row: int, layer: int) -> Readout:
    """The declared consumer, or the default: ``o`` of the read's own row and layer."""
    if consumer is None:
        return readout(run, f"t{row}.L{layer}.o")
    return readout(run, consumer)


def _request(address: str, mask: Any, selection: str, target: Any) -> tuple[Any, Any]:
    """The what-if of one read: ``p`` at ``address`` set to 0 on ``mask``."""
    from ..predict.plan import Edit

    return (Edit(address, 0.0, "replace", mask, selection,
                 "remove the source's weight in this head"), target)


def _verdict(result: Any, min_effect: float) -> dict[str, Any]:
    """The causal verdict of one read from its what-if ``result`` (a ``WhatIf``, or the
    ``Refusal`` the what-if gave before anything native ran)."""
    if isinstance(result, Refusal):
        return {"verdict": "unresolved", "reason": str(result)}
    delta = f64(result.tensors["native_delta"]).reshape(-1)
    bound = result.tensors.get("rounding_bound")
    out: dict[str, Any] = {
        "delta": result.report["measured"]["delta"],
        "min_effect": num(float(min_effect), SUPPLIED),
        "record": result.report["record"],
        "dose": "p[h, src] = 0 (the source removed from this head; the other weights kept)",
    }
    prediction = result.report["prediction"]
    out["predicted"] = (prediction["exact"]["value"] if prediction["state"] == "resolved"
                        else {"state": prediction["state"], "reason": prediction["reason"]})
    emulated = prediction.get("emulated")
    if emulated is not None:   # the emulated change: what the verdict holds native against
        out["emulated"] = (emulated["value"] if "value" in emulated
                           else {"state": emulated["state"], "reason": emulated["reason"]})
    terms = {} if result.report["split"].get("state") == "refused" else {
        t["name"]: t for t in result.report["split"]["terms"]}
    term = terms.get("rounding effect") or terms.get("rounding") or {}
    if "bound_note" in term:   # no informative interval (cut, or at least |exact|): say why
        out["bound_note"] = term["bound_note"]
    elif bound is not None:   # the worst-case interval bound: shown beside, never decides
        out["rounding_bound"] = claim(f64(bound).reshape(-1).max(), BOUND)
    effect = result.report["effect"]
    out["effect"] = {key: value for key, value in effect.items() if key != "state"}
    out.update(_decide(delta, effect, min_effect))
    return out


_POOLED = {"causal": EFFECT, "not causal at this dose": NO_EFFECT}


def _donor_verdicts(run: Any, entries: list[dict[str, Any]], requests: list[Any],
                    donors: Sequence[Any], min_effect: float) -> None:
    """Multi-donor mode (``donors.pooled``): each listed read's ``p[h, j, src]`` is set to each
    donor run's weight at the same address (the donor must have computed it), measured like the
    removal; ``causal.donors`` holds the pooled verdict and the per-donor rows."""
    from ..numerics.pooling import pooled
    from ..predict.plan import Edit
    from ..predict.whatif import whatif_many

    rows: list[list[dict[str, Any]]] = [[] for _ in entries]
    for donor in donors:
        batch, where = [], []
        for i, (edit, target) in enumerate(requests):
            try:
                value = donor.read(edit.address)
            except (ValueError, KeyError, IndexError) as error:
                rows[i].append({"verdict": "unresolved", "informative": None,
                                "reason": f"the donor has no {edit.address}: {error}"})
                continue
            batch.append((Edit(edit.address, value, "replace", edit.mask, edit.selection,
                               f"donor {getattr(donor, 'name', '?')}"), target))
            where.append(i)
        for i, result in zip(where, whatif_many(run, batch, stages=False) if batch else [],
                             strict=True):
            one = _verdict(result, min_effect)
            known = ((one.get("effect") or {}).get("donors") or {}).get("informative", {})
            rows[i].append({"verdict": _POOLED.get(one["verdict"], "unresolved"),
                            "informative": bool(known["value"]) if "value" in known else None,
                            "delta": one.get("delta")})
    for entry, found in zip(entries, rows, strict=True):
        entry["causal"]["donors"] = {**pooled(found), "per_donor": found,
                                     "dose": "p[h, j, src] := the donor's weight there"}


def verdict(run: Any, address: str, mask: Any, selection: str, target: Any,
            min_effect: float) -> dict[str, Any]:
    """The causal verdict of one read: ``p`` at ``address`` set to 0 on ``mask`` through
    ``propagate.whatif`` (prediction sealed, measured natively, session restored)."""
    from ..predict.whatif import whatif

    try:
        result = whatif(run, *_request(address, mask, selection, target))
    except Refusal as error:
        result = error
    return _verdict(result, min_effect)


def _decide(delta: Any, effect: dict[str, Any], min_effect: float) -> dict[str, Any]:
    """The read's verdict from whatif's P20 verdict ``effect`` (``verdict.decide``): ``causal``
    on an effect beyond ``min_effect``; ``not causal at this dose`` on no effect (the reason
    says the dtype shows no change and gives the exact change); else ``unresolved`` with the
    whatif verdict and its reason (``not confirmed`` or ``unresolved``)."""
    if effect["verdict"] == NO_EFFECT:
        return {"verdict": "not causal at this dose",
                "reason": effect.get("note", f"no change at {effect['dtype']} resolution")}
    if effect["verdict"] == EFFECT:
        if size(delta) <= min_effect:
            return {"verdict": "unresolved", "reason": "changed, at or below min_effect"}
        return {"verdict": "causal", **({"reason": effect["note"]} if "note" in effect else {})}
    return {"verdict": "unresolved", "reason": f"whatif {effect['verdict']}: {effect['reason']}"}


def reads(run: Any, source: str | Source, *, rows: str | None = None, consumer: Any = None,
          top: int = 8, causal: bool = True, min_effect: float = 0.0,
          donors: Sequence[Any] = ()) -> Reads:
    """The attention reads of ``source`` made at the reader rows (the cursor's row by default),
    one entry per (reader row, layer, head), ranked by the size of the exact contribution to
    the consumer (default: ``o`` of the read's own layer). The first ``top`` entries carry a
    native causal verdict (``causal``); the rest are summed into ``omitted`` (count and sums).
    Layers whose ``p`` has not been computed are listed under ``not_computed``."""
    if not isinstance(source, Source):
        source = parse_source(run, source)
    if top < 1:
        raise Refusal("top must be at least 1")
    if not math.isfinite(min_effect) or min_effect < 0:
        raise Refusal("min_effect must be a finite number >= 0")
    found = reader_rows(run, source, rows)
    layers = run.adapter.layers
    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    checks: list[dict[str, Any]] = []
    weights: dict[int, Any] = {}        # float64 o_proj by layer, for this call only
    for j in found:
        for layer in range(layers):
            if source.layers is not None and layer not in source.layers:
                continue
            try:
                mix = head_mix(run, j, layer, weights)
            except Refusal as error:
                missing.append(f"t{j}.L{layer}: {error}")
                continue
            checks.append(mix.checks())
            try:
                reader = _consumer_for(run, consumer, j, layer)
            except Refusal as error:
                reader = error
            parts = mix.o_parts()
            heads = [h for h in range(mix.p.shape[0]) if source.covers(layer, mix.kappa[h])]
            for h in heads:
                s = source.row
                part = parts[h, s]
                entry: dict[str, Any] = {
                    "name": f"t{j}.L{layer}.h{h}", "address": f"t{j}.L{layer}.p[h{h},src={s}]",
                    "row": j, "layer": layer,
                    "mass": num(float(mix.p[h, s]), source_label(run, mix, h, s)),
                    "to_head": {"norm": num(float(mix.source_parts()[h, s].norm()), EXACT,
                                            "P06")},
                }
                blocked = edited_block(mix, run, h)
                entry["to_o"] = refused(blocked) if blocked else claim(part, EXACT, "P07")
                value = None
                if isinstance(reader, Refusal):
                    entry["to_consumer"] = refused(str(reader))
                elif blocked:
                    entry["to_consumer"] = refused(blocked)
                elif reader.reaches(layer, "attn") is not None or reader.row != j:
                    why = reader.reaches(layer, "attn") or (
                        f"{reader.text} is in another row: t{j} reaches it only through the "
                        "cache (no additive path)")
                    entry["to_consumer"] = refused(why)
                else:
                    value = reader.apply(part)
                    entry["to_consumer"] = claim(value, EXACT, "P19" if reader.scalar else "P07")
                entry["_rank"] = -1.0 if value is None else size(value)
                entry["_mask"] = (j, layer, h, s)
                # an edit that blocks the value mix decides the verdict too: not measured
                entry["_target"] = (None if isinstance(reader, Refusal) or blocked
                                    else reader.target)
                entry["_value"] = value
                entries.append(entry)
    weights.clear()
    mix = parts = None      # the last value mix is not needed by the verdicts' whatifs
    entries.sort(key=lambda e: (-e["_rank"], e["row"], e["layer"], e["name"]))
    listed, rest = entries[:top], entries[top:]
    measured: list[dict[str, Any]] = []
    requests = []
    for entry in listed:
        j, layer, h, s = entry["_mask"]
        if not causal:
            entry["causal"] = {"verdict": "unresolved", "reason": "causal=false: not measured"}
        elif entry["_target"] is None:
            entry["causal"] = {"verdict": "unresolved", "reason": entry["to_consumer"]["reason"]}
        else:
            measured.append(entry)
            requests.append(_request(f"t{j}.L{layer}.p", head_mask(run, j, layer, h, s),
                                     f"h{h},src={s}", entry["_target"]))
    if requests:    # one excursion for all the listed reads (the rewinds and the restore shared)
        from ..predict.whatif import whatif_many

        # the per-stage containment is not part of a read's verdict: not computed (M56c)
        for entry, result in zip(measured, whatif_many(run, requests, stages=False),
                                 strict=True):
            entry["causal"] = _verdict(result, min_effect)
        if donors:
            _donor_verdicts(run, measured, requests, donors, min_effect)
    report: dict[str, Any] = {
        "source": {"row": source.row, "address": source.text or f"t{source.row}",
                   "token": int(run.tokens[source.row]) if source.row < len(run.tokens) else
                   None},
        "rows": found,
        "consumer": ("o of each read's layer (default)" if consumer is None
                     else getattr(consumer, "text", consumer)),
        "reads": [_public(e) for e in listed],
        "total": len(entries),
    }
    if report["source"]["token"] is None:
        report["source"].pop("token")
    if rest:
        values = [e["_value"] for e in rest if e["_value"] is not None]
        report["omitted"] = {
            "count": len(rest),
            "mass": num(sum(float(e["mass"]["value"]) for e in rest), EXACT),
            "to_consumer": _omitted_sum(rest, values, consumer),
            "meaning": f"+{len(rest)} more reads (ranked below the top {top}), summed",
        }
    report["checks"] = _check_summary(checks)
    if missing:
        report["not_computed"] = missing[:16]
        if len(missing) > 16:
            report["not_computed_total"] = len(missing)
    return Reads(report, {"entries": entries})


def _omitted_sum(rest: list[dict[str, Any]], values: list[Any], consumer: Any) -> dict:
    """The omitted reads' summed contribution, only when they share one consumer (a declared
    one, or by default ``o`` of one row and layer)."""
    if not values:
        return unresolved("no omitted read reaches the consumer")
    if consumer is None and len({(e["row"], e["layer"]) for e in rest}) > 1:
        return unresolved("the omitted reads have different consumers (o of their own layers): "
                          "their contributions do not add")
    if len(values) < len(rest):
        return unresolved("some omitted reads do not reach the consumer")
    return claim(sum(values[1:], values[0]), EXACT)


def source_label(run: Any, mix: HeadMix, head: int, source: int) -> str:
    info = run.read_info(f"t{mix.row}.L{mix.layer}.p",
                         select=head_mask(run, mix.row, mix.layer, head, source))
    return info["authority"] or MEASURED


def _public(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _check_summary(checks: list[dict[str, Any]]) -> dict[str, Any]:
    """The value-mix (P06) and head-write (P07) identities over every (row, layer) visited:
    the largest measured ``|eta|``, the largest ratio ``|eta| / bound`` and whether every
    element is within its bound."""
    out: dict[str, Any] = {}
    for name in ("value_mix", "head_write"):
        found = [c[name] for c in checks if name in c]
        if not found:
            out[name] = unresolved("not computed at the cursor (the port is past it)")
            continue
        failed = next((c["refused"] for c in found if c["bound"] is None), None)
        if failed is not None:
            out[name] = refused(failed)
            continue
        eta = max(float(c["eta"].abs().max()) for c in found)
        ratio = max(float((c["eta"].abs() / c["bound"].clamp_min(1e-300)).max())
                    for c in found)
        out[name] = {"eta_max_abs": num(eta, MEASURED, found[0]["proof"]),
                     "worst_ratio": num(ratio, MEASURED, found[0]["proof"]),
                     "within_bound": all(bool((c["eta"].abs() <= c["bound"]).all())
                                         for c in found),
                     "count": len(found), "premises": found[0]["premises"]}
    return out


# old private names, kept for one commit
_edited_block, _first_row, _label = edited_block, first_row, source_label


__all__ = ["Reads", "Source", "VERDICTS", "parse_source", "reader_rows", "reads", "source_label",
           "verdict"]
