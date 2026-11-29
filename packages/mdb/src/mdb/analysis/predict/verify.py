"""Verify sealed forecasts against the native values once native code has run.

``verify`` checks every open forecast of a run whose target has been computed, by stage
(``stage_checks``: each stop of the chain inside its rounding interval), with the containment
check of the consumer and the first stage where exact and emulated part (``stage_parting``).
"""

from __future__ import annotations

import time
from typing import Any

from mdb.core.bounded import MAX_ITEMS
from mdb.core.records import num

from ..numerics import verdict as _verdict
from ..numerics.labels import BOUND, EXACT, MEASURED, f64
from .consumers import Margin, Refusal
from .forecast import (
    Forecast,
    _digest,
    _edit_key,
    _known,
    _labelled_edits,
    _summary,
    _target,
    ledger,
)
from .rowmodel import LIBRARY_ULPS, EmulatedRowModel, RowModel, _split


def _lineage(run: Any, sealed: dict[str, Any]) -> dict[str, Any]:
    """Whether the sealed cut is an ancestor of the current cut: the sealed cut (its fingerprint
    at its transition count) is a mark of the run's trail, which holds the whole path of the
    current cut however deep the model is and is rebuilt identically by a restore (``whatif``).
    A cut on another path (an edit or a rewind before the seal) is not on the trail."""
    trail = run.cut_trail()
    current = trail[-1][0]
    wanted = (sealed["cut"], sealed.get("transition"))
    at = next((i for i in range(len(trail) - 1, -1, -1)
               if trail[i][0] == wanted[0] and (wanted[1] is None or trail[i][1] == wanted[1])),
              None)
    after = 0 if at is None else trail[-1][1] - trail[at][1]
    return {"sealed_cut": sealed["cut"], "current_cut": current,
            "receipts_after_seal": {"count": after}, "descends": at is not None,
            "same_cut": current == sealed["cut"]}


def _rounded_steps(entry: Forecast) -> int:
    """Rounded operations between the sealed operands and the target: the identities of the chain
    up to and including the target's (a margin: through the logits). Each rounds its result to the
    model dtype, so their errors accumulate; ``derived-exact``, a count of the chain."""
    stops = [step["stop"] for step in entry.chain]
    address = f"t{entry.key[0]}.{entry.label}"
    return stops.index(address) + 1 if address in stops else max(len(stops), 1)


def _native(run: Any, entry: Forecast) -> tuple[Any, dict[str, Any], Any]:
    """The native value as float64, its read info, and the raw native tensor (its dtype and
    magnitude set the verdict floor)."""
    row = entry.key[0]
    stop = f"t{row}.{entry.label}"
    value = run.read(stop)
    info = run.read_info(stop)
    if entry.margin is not None:
        flat = value.reshape(-1)
        return f64(flat[entry.margin.a]) - f64(flat[entry.margin.b]), info, value
    if entry.label == "sample":
        return f64(value).reshape(()), info, value
    return f64(value).reshape(entry.predicted.shape), info, value


def verify(run: Any, ids: list[int] | None = None, *, kernel_path: str = "mdb-stepped",
           calibration: Any = None, stable_floors: float | None = None) -> list[dict[str, Any]]:
    """Compare open forecasts (or the given ids) whose target the cursor has passed with the
    native value. Each result: ``verdict`` (``confirmed | not confirmed | unresolved | edited |
    open``), decided by the measured residual native - emulated (P20) against ``floor`` =
    ``verdict.FLOOR_SPACINGS`` (supplied) x the dtype spacing at the consumer's magnitude (a
    margin: the sum of its two logits' spacings), judged per element; above the floor, where
    emulation and native part (``_parting``); ``rounding_effect`` = native - exact
    (``measured``); the sealed ``rounding_origin``; ``bound_max`` / ``within_bound`` against the
    exact prediction only when the bound is finite (information, not the verdict); and
    ``order`` (sealing stop before the target; lineage of cuts).

    Every decided result names ``kernel_path``, the realisation the native value comes from
    (``mdb-stepped`` for this run; a caller replaying another path declares its own). A margin
    forecast also carries ``stability`` (``analysis.numerics.stability``): the sign of the native
    margin is ``stable`` only when ``|M| > k`` noise floors (2 spacings at the larger |logit|,
    the ``supplied.judge`` floor), else ``kernel-sensitive``; ``k`` from ``calibration`` (per
    model), else ``stable_floors``, else ``stability.STABLE_FLOORS`` = 4. The ``verdict`` field
    is unchanged."""
    entries = ledger(run)
    here = run.parse(run.where)
    chosen = [entries[i] for i in ids] if ids else [e for e in entries.values()
                                                    if e.status == "open"]
    results = []
    for entry in chosen:
        body = entry.record["body"]
        sealed = body["sealed_at"]
        out: dict[str, Any] = {"id": entry.id, "target": body["target"]["address"],
                               "record": entry.record["id"], "sealed_at": sealed["where"]}
        if entry.status != "open":
            results.append({**out, **(entry.verdict or {}), "status": entry.status})
            continue
        if entry.key > here:
            results.append({**out, "status": "open", "verdict": "open",
                            "reason": f"target not reached (cursor {run.where})"})
            continue
        lineage = _lineage(run, sealed)
        sealed_key = (sealed["row"], sealed["index"])
        order = {"sealed": {"row": sealed_key[0], "index": sealed_key[1]},
                 "target": {"row": entry.key[0], "index": entry.key[1]},
                 "sealed_before_target": sealed_key < entry.key, **lineage}
        if not lineage["descends"]:
            results.append({**out, "status": "open", "verdict": "open", "order": order,
                            "reason": "the current cut does not descend from the sealed cut "
                                      "(rewound onto another path); the sealed target was not "
                                      "reached"})
            continue
        native, info, raw = _native(run, entry)
        later = [e for e in info["upstream_edits"] if _edit_key(e) not in entry.edits]
        verdict: dict[str, Any] = {"order": order}
        written = info["edited"] or info["kind"] in ("edit", "realisation")
        if written and entry.included and entry.label.startswith("L"):
            # sealed with staged="include": the target's own layer edits are in the chain
            layer = _split(entry.label)[0]
            own = {_edit_key(e) for e in _labelled_edits(run)
                   if int(e["row"]) == entry.key[0] and int(e["layer"]) == layer
                   and not str(e["port"]).startswith("cache.")}
            written = not own <= entry.included
        if entry.included:
            verdict["staged_included"] = sorted(
                f"t{k[0]}.L{k[1]}.{k[2]} {k[3]}" for k in entry.included)
        if written or later:
            what = [f"t{e['row']}.L{e['layer']}.{e['port']} {e['op']}" for e in later]
            if written:
                what.insert(0, f"{entry.label} written by {info['by']}")
            verdict.update(verdict="edited", edited_after_seal=what,
                           note="an edit reached the target after sealing; not a forecast "
                                "failure")
        else:
            label = info["authority"]  # measured, or derived-exact for the replica s
            if label is None:
                verdict.update(verdict="unresolved", state="unresolved", reason=info["reason"])
            else:
                verdict.update(_decide(run, entry, native, raw, label))
                verdict["kernel_path"] = kernel_path
                if entry.margin is not None:
                    verdict["stability"] = _margin_stability(
                        native, raw, entry.margin, kernel_path, calibration, stable_floors)
        entry.status = "closed"
        entry.verdict = verdict
        results.append({**out, "status": "closed", **verdict})
    return results


STABILITY_FLOOR_SPACINGS = 2.0   # the noise floor stability counts in (supplied.judge's)


def _margin_stability(native: Any, raw: Any, margin: Margin, kernel_path: str,
                      calibration: Any, stable_floors: float | None) -> dict[str, Any]:
    """The stability of a margin's sign: ``|M|`` in noise floors (2 spacings of the
    dtype at the larger |logit| of the pair) against ``k``."""
    from ..numerics.stability import stability

    flat = raw.reshape(-1).detach().abs().float()
    size = max(float(flat[margin.a]), float(flat[margin.b]))
    floor = STABILITY_FLOOR_SPACINGS * _verdict.spacing(size, raw.dtype)
    out = stability(float(native), floor, kernel_path=kernel_path, calibration=calibration,
                    k=stable_floors)
    out["floor"] = num(floor, MEASURED)
    out["floor_spacings"] = num(STABILITY_FLOOR_SPACINGS, "supplied")
    return out


def _decide(run: Any, entry: Forecast, native: Any, raw: Any, label: str) -> dict[str, Any]:
    """The verdict of one reached, unedited forecast from its native value (``label`` the
    native value's authority)."""
    out: dict[str, Any] = {}
    gap = (native - entry.emulated).abs()
    out["residual_max_abs"] = num(float(gap.max()), label)
    out["native"] = (num(float(native), label) if native.dim() == 0
                     else _summary(native, label))
    # the consumer's magnitude: the margin's two logits (both spacings), else the largest element
    size = _verdict.magnitude(entry.margin if entry.margin is not None else object(), raw)
    partner = None
    if entry.margin is not None:
        flat = raw.reshape(-1).detach().abs().float()
        size, partner = float(flat[entry.margin.a]), float(flat[entry.margin.b])
    decided = _verdict.confirm(gap, size, raw.dtype, partner=partner)
    out.update({k: decided[k] for k in (
        "verdict", "state", "floor", "floor_spacings", "spacing", "residual_spacings", "dtype",
        "criterion", "index") if k in decided}, basis="measured residual native - emulated, P20")
    step = decided["spacing"]["value"]
    effect = float((native - entry.predicted).abs().max())
    out["rounding_effect"] = {"max_abs": num(effect, label),
                              "basis": "native - exact (the float64 chain), measured"}
    if step:
        out["rounding_effect"]["spacings"] = num(effect / step, label)
    out["rounding_origin"] = entry.record["body"]["emulated"]["rounding_origin"]
    out["rounded_steps"] = num(_rounded_steps(entry), EXACT)
    row = entry.key[0]
    started = time.perf_counter()
    checks = stage_checks(run, [(row, step["stop"].split(".", 1)[1]) for step in entry.chain])
    out["stages"] = containment(checks, label, seconds=time.perf_counter() - started)
    if decided["verdict"] != _verdict.CONFIRMED:
        out.update(_parting(run, entry, label, checks))
    bound = entry.bound
    sealed = entry.record["body"]["bound"]
    if sealed.get("informative") is False:     # finite but not informative: the note, no "within"
        out["bound_note"] = sealed["note"]
    elif bound is not None and bool(bound.isfinite().all()):
        # information only: the worst-case propagated bound of the exact prediction
        exact_gap = (native - entry.predicted).abs()
        within = bool((exact_gap <= bound).all())
        out.update(within_bound=within, bound_max=num(float(bound.max()), BOUND))
        if not within:
            out["worst_excess"] = num(float((exact_gap - bound).max()), label)
    elif "note" in sealed:
        out["bound_note"] = sealed["note"]
    else:
        out["bound_note"] = f"no worst-case interval ({sealed['state']}: {sealed['reason']})"
    return out


MAX_TIES = 3
PER_STAGE = ("per stage: the rounding bound of each stage's own identity evaluated on that "
             "stage's native operands (read after the native run), against |native - identity|; "
             "it says each native step is its identity up to its own rounding, not how far a "
             "target can sit from the exact chain (that is a chain bound)")


def stage_checks(run: Any, stages: list[tuple[int, str]],
                 skip: dict[tuple[int, str], str] | None = None) -> list[dict[str, Any]]:
    """Each stage ``(row, stop)`` of a walked chain evaluated by its identity on its native
    operands (``RowModel`` with bounds, ``cut=False``: one identity, every producer read
    natively), the cursor at or past every stage: ``{stop, row, name, ratio, excess, within}``
    with ``ratio`` the largest ``|native - identity| / bound`` over elements with a positive
    bound and ``excess`` the largest ``|native - identity| - bound``; or ``{.., unchecked}``
    with why (``skip``, a port an edit wrote, no bound). Costs one float64 identity per stage
    (about one exact chain evaluation with bounds) and the native reads."""
    skip = skip or {}
    out: list[dict[str, Any]] = []
    for row, name in stages:
        stop = f"t{row}.{name}"
        item: dict[str, Any] = {"stop": stop, "row": row, "name": name}
        out.append(item)
        if (row, name) in skip:
            item["unchecked"] = skip[row, name]
            continue
        info = run.read_info(stop)
        if info["edited"] or info["kind"] in ("edit", "realisation"):
            item["unchecked"] = f"written by an edit ({info['by']})"
            continue
        if info["authority"] is None:
            item["unchecked"] = info.get("reason") or "no native label"
            continue
        model = RowModel(run, row, lambda n, at=name, r=row: None if n == at else run.read(
            f"t{r}.{n}"), cut=False)
        try:
            value, bound = model.get(name), model.bound(name)
        except Refusal as error:
            item["unchecked"] = str(error)
            continue
        if bound is None:
            item["unchecked"] = model.unbounded.get(name, "no bound")
            continue
        native = f64(run.read(stop)).reshape(value.shape)
        gap = (native - value).abs()
        if not bool(gap.isfinite().all()):
            # e.g. a structural attention mask installed outside the adapter (a pre-hook):
            # native scores carry -inf entries the row model's identity does not
            item["unchecked"] = ("native and identity differ by a non-finite amount (masked "
                                 "entries the row model does not carry)")
            continue
        positive = bound > 0
        ratio = (gap[positive] / bound[positive]) if bool(positive.any()) else gap.new_zeros(1)
        item.update(ratio=float(ratio.max()), excess=float((gap - bound).max()),
                    premises=model.premises)
        item["within"] = item["excess"] <= 0
        if bool(((~positive) & (gap > 0)).any()):
            item["zero_bound_exceeded"] = True
        del model, value, bound, native, gap
    return out


def containment(checks: list[dict[str, Any]], label: str,
                seconds: float | None = None) -> dict[str, Any]:
    """The summary of ``stage_checks``: ``each stage within its own rounding bound on
    native operands: 77/77`` with the worst ratio and its stage, the failing stages and the
    unchecked ones (each list capped at ``MAX_TIES``, with its count). A finite statement about
    every native step walked; labelled as a per-stage bound (``PER_STAGE``), not a chain bound."""
    done = [c for c in checks if "ratio" in c]
    failing = [c for c in done if not c["within"]]
    unchecked = [c for c in checks if "unchecked" in c]
    premises: set[str] = set()
    for c in done:
        premises |= c["premises"]
    out: dict[str, Any] = {"checked": num(len(done), EXACT),
                           "within": num(len(done) - len(failing), EXACT),
                           "walked": num(len(checks), EXACT),
                           "kind": "per-stage bound on native operands",
                           "authority": BOUND, "premise": PER_STAGE,
                           "premises": sorted(premises | {
                               "round to nearest; underflow bounded absolutely where stated",
                               f"float32 library functions within {LIBRARY_ULPS} ulp"}),
                           "cost": f"{len(done)} float64 identity evaluations on native operands"}
    text = (f"each stage within its own rounding bound on native operands: "
            f"{len(done) - len(failing)}/{len(done)}")
    if done:
        worst = max(done, key=lambda c: c["ratio"])
        out["worst_ratio"] = num(worst["ratio"], label)
        out["worst_stage"] = worst["stop"]
        text += f" (worst |native - identity|/bound {worst['ratio']:.3g} at {worst['stop']})"
    if failing:
        out["failing"] = [{"stop": c["stop"], "ratio": num(c["ratio"], label),
                           "excess": num(c["excess"], label),
                           **({"zero_bound_exceeded": True} if c.get("zero_bound_exceeded")
                              else {})} for c in failing[:MAX_TIES]]
        out["failing_count"] = num(len(failing), EXACT)
        text += "; outside: " + ", ".join(
            f"{c['stop']} by {c['excess']:.3g}" for c in failing[:MAX_TIES]) + (
            f" (+{len(failing) - MAX_TIES} more)" if len(failing) > MAX_TIES else "")
    if unchecked:
        out["not_checked"] = [f"{c['stop']} ({c['unchecked']})" for c in unchecked[:MAX_TIES]]
        out["not_checked_count"] = num(len(unchecked), EXACT)
        text += f"; {len(unchecked)} not checked"
    if seconds is not None:
        out["seconds"] = num(seconds, MEASURED)
    out["text"] = text
    return out


def _parting(run: Any, entry: Forecast, label: str,
             checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Where emulation and native part, for a residual above the floor.

    ``not confirmed`` when the prediction is not the emulated chain of the sealed operands (the
    held prediction or an operand read now differs from its sealed digest) or when a stage of
    the chain, from the first stop where emulated and native part by more than the floor to the
    target, does not reproduce its native value from its native operands within the rounding
    bound of its identity (``checks``, ``stage_checks``): the identity does not describe that
    native step. Otherwise ``unresolved``: every such stage is the native step, and the residual
    is rounding drift between stages (one-spacing differences of the sums carried forward);
    native top-score ties where the emulated softmax parts are named."""
    body = entry.record["body"]
    sealed_digest = body["digests"]["emulated"]
    row = entry.key[0]
    if _digest(entry.emulated) != sealed_digest:
        return {"verdict": _verdict.NOT_CONFIRMED, "state": "resolved",
                "reason": "the held prediction differs from its sealed digest"}
    sealed = (body["sealed_at"]["row"], body["sealed_at"]["index"])
    emulator = EmulatedRowModel(run, row, _known(run, row, sealed))
    if _digest(_target(emulator, entry.label, entry.margin)) != sealed_digest:
        return {"verdict": _verdict.NOT_CONFIRMED, "state": "resolved",
                "reason": "the emulated chain of the operands read now differs from the sealed "
                          "prediction: an operand is not the one sealed"}
    return stage_parting(run, [emulator], label, checks)


def stage_parting(run: Any, emulators: list[EmulatedRowModel], label: str,
                  checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Where emulated row models (one per row of a chain, in row order, each evaluated through
    what the chain needed) and the native values part, the cursor at or past every stop they
    computed (``_parting``; the whatif checks of ``propagate`` use it inside the edited
    excursion, over several rows too). The first stop, in row order, where they part by
    more than ``verdict.FLOOR_SPACINGS`` spacings; from there on, each stage's check on its
    native operands (``checks``, ``stage_checks`` over the same walk): a native value outside
    its identity's bound is ``not confirmed`` (the identity does not describe the native step),
    else ``unresolved`` (rounding drift), naming native top-score ties where the emulated softmax
    parts. ``label``: the authority of the native values."""
    dtype = run.adapter.dtype
    floor = _verdict.FLOOR_SPACINGS
    first, parts, step = None, 0.0, 0.0
    walk = [(m, name) for m in emulators for name in m.computed if name != "sample"]
    for model, name in walk:
        native = f64(run.read(f"t{model.row}.{name}")).reshape(model.shape(name))
        if not bool((model.values[name] - native).isfinite().all()):
            return {"verdict": _verdict.UNRESOLVED, "state": "unresolved",
                    "reason": f"emulated and native part at t{model.row}.{name} by a non-finite "
                              "amount: masked (-inf) entries the row model does not carry (an "
                              "attention mask installed outside the adapter)"}
        step = _verdict.spacing(float(native.abs().max()), dtype)
        parts = float((model.values[name] - native).abs().max()) / step
        if parts > floor:
            first = (model.row, name)
            break
    if first is None:       # every stop within the floor; the target (margin, token) is not
        first = (walk[-1][0].row, walk[-1][1]) if walk else None
    order = [(c["row"], c["name"]) for c in checks]
    start = order.index(first) if first in order else 0
    first_text = f"t{first[0]}.{first[1]}" if first is not None else "the target"
    unchecked, ties = [], []
    by_row = {m.row: m for m in emulators}
    for item in checks[start:]:
        if "unchecked" in item:
            unchecked.append(f"{item['stop']} ({item['unchecked']})")
            continue
        if not item["within"]:
            return {"verdict": _verdict.NOT_CONFIRMED, "state": "resolved",
                    "parting": {"stop": first_text, "spacings": num(parts, label),
                                "stage": item["stop"], "excess": num(item["excess"], label)},
                    "reason": f"{item['stop']}: the native value lies {item['excess']:.3g} "
                              "outside the rounding bound of its identity on the native operands"}
        name, row = item["name"], item["row"]
        model = by_row.get(row)
        if name.endswith(".p") and model is not None and name in model.values:
            scores = f64(run.read(f"t{row}.{name[:-1]}s")).reshape(model.shape(name))
            native = f64(run.read(item["stop"])).reshape(model.shape(name))
            top = scores.topk(min(2, scores.shape[-1]), dim=-1).values
            apart = (model.values[name] != native).any(-1)
            for head in range(scores.shape[0]):
                if top.shape[-1] == 2 and top[head, 0] == top[head, 1] and bool(apart[head]):
                    size = float(top[head, 0].abs())
                    ties.append(f"{item['stop']}[h{head}]: native top scores tie at "
                                f"{float(top[head, 0]):g} (score spacing "
                                f"{_verdict.spacing(size, dtype):g})")
    reason = (f"rounding drift: emulated and native part first at {first_text} by "
              f"{parts:.3g} spacings; every stage from there to the target reproduces its native "
              "value from its native operands within its rounding bound")
    if ties:
        reason += "; at native ties: " + "; ".join(ties[:MAX_TIES]) + (
            f" (+{len(ties) - MAX_TIES} more)" if len(ties) > MAX_TIES else "")
    if unchecked:
        reason += "; not checked: " + ", ".join(unchecked[:MAX_TIES]) + (
            f" (+{len(unchecked) - MAX_TIES} more)" if len(unchecked) > MAX_TIES else "")
    return {"verdict": _verdict.UNRESOLVED, "state": "unresolved", "reason": reason,
            "parting": {"stop": first_text, "spacings": num(parts, label),
                        "spacing": num(step, label), "ties": ties[:MAX_ITEMS],
                        "stages_checked": {"count": len(checks) - start - len(unchecked)}}}


__all__ = ["PER_STAGE", "containment", "stage_checks", "verify"]
