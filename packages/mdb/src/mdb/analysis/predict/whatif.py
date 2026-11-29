"""What-if: measure natively the change an edit makes in a consumer, beside its prediction.

``whatif`` stages the edit, predicts the consumer's change (``propagate``), measures it
natively from the same checkpoint (``stage``/``guard`` restore the session exactly), and
reports both with the P20 verdict; ``whatif_many`` measures several edits in one batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mdb.core.bounded import MAX_ITEMS, bound_list, load_json
from mdb.core.kinds import procedure
from mdb.core.records import num, seal_record

from ..numerics.accumulation import bound_state
from ..numerics.labels import BOUND, EXACT, LOCAL, MEASURED, SUPPLIED, f64
from ..numerics.verdict import FLOOR_SPACINGS, NOT_CONFIRMED, decide, magnitude, spacing
from .consumers import Refusal, run_session_id
from .plan import Edit, Plan, plan, state_digest
from .propagate import (
    WRITE_PREMISE,
    _cell_writer,
    _chain,
    _consumer_value,
    _emulated_edited,
    _port_edits,
    _predict,
    _torch,
)
from .rowmodel import EMULATION_PREMISE, EMULATION_PREMISES, EmulatedRowModel, RowModel, _split
from .verify import containment, stage_checks, stage_parting

SCHEMA = "mdb-whatif-v1"


def stage(run: Any, edit: Edit) -> dict[str, Any]:
    """Stage ``edit`` on ``run`` at the cursor (``Run.set`` at its port, or ``Run.set_cell`` for
    a state-cell edit); returns the engine's manifest."""
    if edit.cell is None:
        return run.set(edit.address, edit.value, edit.op, mask=edit.mask,
                       selection=edit.selection, origin=edit.origin)
    cell = edit.cell
    return run.set_cell(int(cell["layer"]), cell["tensor"], edit.value, edit.op,
                        rows=cell["rows"], kv=cell.get("kv"), d=cell.get("d"), dose=edit.dose,
                        selection=edit.selection, origin=edit.origin)


def guard(run: Any, checkpoint: dict[str, Any]) -> None:
    """Hold every edit tensor the checkpoint names so ``restore`` can rebuild it; refuse, before
    anything native runs, a checkpoint naming a tensor this run does not hold."""
    held = run.edit_tensors()
    manifests = [*checkpoint["edits"], *(m for item in checkpoint["path_edits"]
                                         for m in item["edits"])]
    for manifest in manifests:
        needed = [manifest["value"].get("sha256"), manifest.get("mask_sha256")]
        missing = [sha for sha in needed if sha is not None and sha not in held]
        if missing:
            raise Refusal(f"the session cannot be restored after the what-if: edit tensor "
                          f"{missing[0][:12]} at {manifest['port']} is not held by this run")
    run.hold(held)


def _complete_restore(run: Any, checkpoint: dict[str, Any], state: list[bool]) -> None:
    """``run.restore(checkpoint)`` that completes whatever interrupts it, then re-raises the
    interrupt (``state[0]`` is set once the restore has completed)."""
    interrupted = None
    while True:
        try:
            run.restore(checkpoint, defer_interrupt=True)
            break
        except KeyboardInterrupt as error:      # before the restore ran, or inside it
            interrupted = error
    state[0] = True
    if interrupted is not None:
        raise interrupted


def _restoring(run: Any, checkpoint: dict[str, Any], body: Any) -> Any:
    """``body()``, then ``checkpoint`` restored whatever happens, interrupts included: the
    restore is unconditional, so an interrupt landing exactly at the entry of the ``finally``
    (before its first statement) still finds the restore done before it propagates. An interrupt
    during the restore cannot roll it back to the edited excursion either."""
    state = [False]
    try:
        try:
            return body()
        finally:
            _complete_restore(run, checkpoint, state)
    except KeyboardInterrupt:
        if not state[0]:
            _complete_restore(run, checkpoint, state)
        raise


def _check(run: Any, out: dict[str, Any], side: str) -> None:
    """Run the what-if's check of ``side`` (``edited`` or ``base``) while the native state of
    that run is at the consumer (``_checker``)."""
    check = out.get("check")
    if check is not None:
        out[f"check_{side}"] = check(run, side, out[side])


def _measure_cell(run: Any, p: Plan, edit: Edit, checkpoint: dict[str, Any],
                  check: Any = None) -> dict[str, Any]:
    """``_measure`` of a state-cell edit: staged at ``p.stage_at``; ``realised`` is the cache
    tensor the native layer call wrote, read back at the consumer."""
    layer, tensor = int(edit.cell["layer"]), edit.cell["tensor"]
    out: dict[str, Any] = {"moves": [], "check": check}

    def edited() -> None:
        stage(run, edit)
        out["moves"].append(f"set {edit.address} at {run.where}")
        run.until(p.consumer_stop)
        out["moves"].append(f"until {p.consumer_stop}")
        out["edited"] = run.read(p.consumer_stop).clone()
        out["edited_info"] = run.read_info(p.consumer_stop)
        out["realised"] = run.read_cache(layer, tensor, staged=False).clone()
        _check(run, out, "edited")

    def body() -> None:
        if p.mode == "pending":     # the consumer is ahead: edited branch first, then the base
            edited()
            run.restore(checkpoint)
            out["moves"].append(f"restore {checkpoint['where']}")
            _base_ahead(run, p, edit, out)
            return
        out["base"] = run.read(p.consumer_stop).clone()
        out["base_info"] = run.read_info(p.consumer_stop)
        _check(run, out, "base")    # the unedited run already stands past the consumer
        while run.parse(run.where) >= run.parse(p.stage_at):
            run.reverse_step("layer")
        out["moves"].append(f"reverse-step layer to {run.where}")
        if run.where != p.stage_at:
            run.until(p.stage_at)
            out["moves"].append(f"until {p.stage_at}")
        edited()

    _restoring(run, checkpoint, body)
    out["moves"].append(f"restore {checkpoint['where']}")
    return out


def _measure(run: Any, p: Plan, edit: Edit, checkpoint: dict[str, Any],
             check: Any = None) -> dict[str, Any]:
    """Native consumer values without and with the edit, the value the edit wrote, and the
    native-call trail; restores ``checkpoint`` whatever happens. ``check(run, side, value)``
    (``_checker``) runs while each native run is at the consumer."""
    if edit.cell is not None:
        return _measure_cell(run, p, edit, checkpoint, check)
    layer = _split(p.label)[0]
    entry = f"t{p.row}.L{layer}.h"
    out: dict[str, Any] = {"moves": [], "check": check}

    def body() -> None:
        if p.consumer_key > p.here:  # edited branch first, then the base and its exact chain
            _edited(run, p, edit, entry, out)
            run.restore(checkpoint)
            out["moves"].append(f"restore {checkpoint['where']}")
            _base_ahead(run, p, edit, out)
            return
        out["base"] = run.read(p.consumer_stop).clone()
        out["base_info"] = run.read_info(p.consumer_stop)
        _check(run, out, "base")    # the unedited run already stands past the consumer
        out["base_port"] = _base_port(run, p)
        _edited(run, p, edit, entry, out)

    _restoring(run, checkpoint, body)
    out["moves"].append(f"restore {checkpoint['where']}")
    return out


def _base_ahead(run: Any, p: Plan, edit: Edit, out: dict[str, Any]) -> None:
    """From the checkpoint, with the consumer ahead of it: run the unedited branch to the
    consumer, read it, and compute there (every operand of the chain now measured) the exact
    change on measured operands (``out["posthoc"]``, ``_measured_exact``; the edited branch has
    already put the written operand in ``out["realised"]``). Runs after the prediction was
    sealed, so nothing it computes is presented as sealed."""
    run.until(p.consumer_stop)
    out["moves"].append(f"until {p.consumer_stop}")
    out["base"] = run.read(p.consumer_stop).clone()
    out["base_info"] = run.read_info(p.consumer_stop)
    _check(run, out, "base")
    out["base_port"] = _base_port(run, p)
    out["posthoc"] = _measured_exact(run, p, edit, out["realised"])


def _base_port(run: Any, p: Plan) -> Any:
    """The unedited run's value at the edited port (None when it cannot be read): what
    ``donors.informative`` compares the written value with."""
    try:
        return run.read(p.edit_stop).clone()
    except (ValueError, KeyError, IndexError, RuntimeError):
        return None


def _written_exact(run: Any, p: Plan, edit: Edit, found: dict[str, Any], realised: Any
                   ) -> dict[str, Any]:
    """The exact change with the operand the edit wrote (``realised``, read back natively) on
    the operands of ``found``'s chains: ``at_realised`` (its consumer minus ``found["base"]``),
    its rounding ``spread`` (None when unbounded) and ``spread_reason``."""
    torch = _torch()
    if edit.cell is not None:
        chain = _chain(run, p, bounds=True, skip=True,
                       cell=_cell_writer(edit, realised, "written"))
    else:
        written = f64(realised).reshape(found["edit_shape"])
        chain = _chain(run, p, bounds=True, skip=True,
                       overrides={p.label: lambda value, bound: (written,
                                                                 torch.zeros_like(written))})
    value, bound = _consumer_value(p, chain[-1])
    return {"at_realised": value - found["base"],
            "spread": None if bound is None or found["base_bound"] is None else (
                bound + found["base_bound"]),
            "spread_reason": _realised_reason(p, chain[-1], found),
            "spread_broken": next((m.broken for m in chain if m.broken is not None),
                                  found.get("broken")),
            "spread_wide": next((m.wide for m in chain if m.wide is not None),
                                found.get("wide"))}


def _measured_exact(run: Any, p: Plan, edit: Edit, realised: Any) -> dict[str, Any]:
    """The exact chains again with the cursor at (or past) the consumer, so every operand they
    read is the native value of the unedited run: ``base``, ``exact`` and bounds (requested
    operand) and ``at_realised`` (written operand), or ``reason``. P09 section 1 / P20 define
    ``native delta = F(x1) - F(x0) + residual`` on the retained operands; before the native run
    those operands past the cursor exist only as the chain's own forecast."""
    from dataclasses import replace

    q = replace(p, here=run.parse(run.where))
    try:
        post = _predict(run, q, edit, linear=False, emulate=False)
    except Refusal as error:
        return {"reason": str(error)}
    if post.get("reason") is None:
        post.update(_written_exact(run, q, edit, post, realised))
    return post


def _edited(run: Any, p: Plan, edit: Edit, entry: str, out: dict[str, Any],
            cut: dict[str, Any] | None = None, keep: bool = False) -> dict[str, Any] | None:
    """From the current cursor: reach ``entry`` (the layer's entry: back by layer boundaries in
    ``rewind`` mode, forward otherwise, or ``restore(cut)`` of a checkpoint taken at it), stage
    the edit, run to the consumer and read the edited value and the value the edit wrote into
    ``out``. With ``keep``, returns the checkpoint at ``entry`` taken before the edit (``cut``
    itself when given): restoring it drops the edit and keeps the edits committed at that layer, which
    stepping back stages again."""
    if cut is not None:
        run.restore(cut)
        out["moves"].append(f"restore the cut at {entry}")
    elif p.mode == "rewind":
        while run.parse(run.where) >= run.parse(entry):
            run.reverse_step("layer")
        out["moves"].append(f"reverse-step layer to {run.where}")
    if p.mode != "pending" and run.where != entry:
        run.until(entry)
        out["moves"].append(f"until {entry}")
    cut = cut or (run.checkpoint() if keep else None)
    run.set(p.edit_stop, edit.value, edit.op, mask=edit.mask, selection=edit.selection,
            origin=edit.origin)
    out["moves"].append(f"set {p.edit_stop}")
    if run.parse(run.where) < p.consumer_key:
        run.until(p.consumer_stop)
        out["moves"].append(f"until {p.consumer_stop}")
    out["edited"] = run.read(p.consumer_stop).clone()
    out["edited_info"] = run.read_info(p.consumer_stop)
    out["realised"] = run.read(p.edit_stop).clone()
    _check(run, out, "edited")
    return cut


def _measure_batch(run: Any, items: list[_Prepared]) -> list[dict[str, Any]]:
    """``_measure`` of several prepared what-ifs made at the same cursor, in one excursion.

    A what-if in ``rewind`` mode with the consumer at or before the cursor starts from
    a clean boundary of the original run, and the trail's marks below an edit are untouched by
    it: so they are measured from the latest entry to the earliest, each stepping back by layer
    boundaries from where the previous one ended, and the cursor is restored once at the end
    (the replay from the earliest entry) instead of after every one. The consumer's unedited
    value is read at the cursor before the first leaves it. The other what-ifs are measured one
    by one, first. Returns the native measurements in the order of ``items``; the session is
    restored whatever happens."""
    checkpoint = items[0].checkpoint
    results: list[dict[str, Any] | None] = [None] * len(items)
    batch = []
    for i, item in enumerate(items):
        if (item.edit.cell is None and item.p.mode == "rewind"
                and item.p.consumer_key <= item.p.here):
            batch.append(i)
        else:
            results[i] = _measure(run, item.p, item.edit, item.checkpoint, item.check)
    base = {i: (run.read(items[i].p.consumer_stop).clone(),
                run.read_info(items[i].p.consumer_stop), _base_port(run, items[i].p))
            for i in batch}
    # the unedited run stands past every batched consumer: check its stages there, as `_measure`
    checked = {i: items[i].check(run, "base", base[i][0]) for i in batch
               if items[i].check is not None}
    entries = {i: f"t{items[i].p.row}.L{_split(items[i].p.label)[0]}.h" for i in batch}
    batch.sort(key=lambda i: (run.parse(entries[i]), i), reverse=True)

    def body() -> None:
        cuts: dict[str, dict[str, Any]] = {}   # entry -> checkpoint there (several heads per layer)
        for i in batch:
            out: dict[str, Any] = {"moves": [], "base": base[i][0], "base_info": base[i][1],
                                   "base_port": base[i][2], "check": items[i].check}
            if i in checked:
                out["check_base"] = checked[i]
            cuts[entries[i]] = _edited(run, items[i].p, items[i].edit, entries[i], out,
                                       cuts.get(entries[i]), keep=True)
            results[i] = out

    if batch:
        _restoring(run, checkpoint, body)
        for i in batch:
            results[i]["moves"].append(f"restore {checkpoint['where']}")
    return results


def whatif_many(run: Any, requests: list[tuple[Edit, Any]], *, store: Any = None,
                stages: bool = True) -> list[WhatIf | Refusal]:
    """``whatif`` of each ``(edit, consumer)`` at the cursor, measured in one excursion: the
    predictions are sealed first (each needs the cursor's values), the native measurements share
    their rewinds and one final restore (``_measure_batch``), and each is then split and judged
    at the cursor again. Every result is the one ``whatif`` returns, number for number (the
    ``measured.moves`` trail names the shared steps); a request ``whatif`` refuses before
    anything native runs comes back as its ``Refusal``. ``stages`` False: no per-stage
    containment in the reports (a caller that drops it; the checks then run only where emulated
    and native part beyond the floor, which the verdict needs), saving their layer probes."""
    before = state_digest(run)
    prepared: list[_Prepared | Refusal] = []
    shared: dict = {}      # the emulated base chains, shared by the what-ifs of this call
    for edit, consumer in requests:
        try:
            prepared.append(_prepare(run, edit, consumer, before=before, store=store,
                                     shared=shared, stages=stages))
        except Refusal as error:
            prepared.append(error)
    shared.clear()         # nothing wider than the call: the row models go here
    ready = [item for item in prepared if isinstance(item, _Prepared)]
    natives = iter(_measure_batch(run, ready) if ready else [])
    after = state_digest(run) if ready else before
    return [item if isinstance(item, Refusal) else _finish(run, item, next(natives), after)
            for item in prepared]


# --------------------------------------------------------------------------- report


def _scalar(p: Plan, value: Any) -> Any:
    """The consumer's float64 value from the tensor read at its stop (index, then cast)."""
    flat = value.reshape(-1)
    if p.margin is not None:
        return f64(flat[p.margin.a]) - f64(flat[p.margin.b])
    if p.logit is not None:
        return f64(flat[p.logit.i])
    return f64(flat)


def _claim(value: Any, authority: str, proof: str | None = None) -> dict[str, Any]:
    """One labelled number for a scalar; ``{max_abs, norm}`` (both labelled) for a vector."""
    if value.dim() == 0:
        return num(float(value), authority, proof=proof)
    flat = value.reshape(-1)
    return {"max_abs": num(float(flat.abs().max()), authority, proof=proof),
            "norm": num(float(flat.norm()), authority, proof=proof)}


def _realised_reason(p: Plan, model: RowModel, found: dict[str, Any]) -> str:
    """Why the consumer of the realised chain has no rounding bound: its own reason, else the
    first one of the prediction's chains."""
    if p.consumer_label in model.unbounded:
        return model.unbounded[p.consumer_label]
    reason = found["operand_reason"]
    return reason if reason is not None else "no rounding bound for this chain"


def _bound_note(reason: str, broken: dict[str, str] | None) -> dict[str, Any]:
    """Why a worst-case interval is absent, as information: the stop where it stopped
    being informative and the cause with its numbers, else the refused premise or the reason."""
    if broken is not None and bound_state(reason) != "refused":
        return {"bound_note": broken["text"], "bound_informative": False,
                "bound_from": broken["stage"]}
    return {"bound_note": f"no worst-case interval bound ({bound_state(reason)}: {reason})"}


def _informative(bound: Any, size: Any, stage: str, wide: dict[str, str] | None
                 ) -> dict[str, Any] | None:
    """The note (and the recorded numeric bound) when a finite ``bound`` is at least ``size``,
    the consumer's ``|exact delta|`` (it does not fix the change's sign): None when it says
    something. Never printed as ``within bound <huge>``."""
    from .forecast import consumer_note

    worst = float(bound.reshape(-1).max())
    size = float(size.abs().max()) if size is not None and size.numel() else float("inf")
    note = consumer_note(worst, size, stage, wide)
    if note is None:
        return None
    return {"bound_note": note["text"], "bound_informative": False, "bound_from": note["stage"],
            "bound_value": num(worst, BOUND)}


def _within(gap: Any, bound: Any, reason: str,
            broken: dict[str, str] | None = None, size: Any = None, stage: str = "",
            wide: dict[str, str] | None = None) -> dict[str, Any]:
    if bound is None:
        return _bound_note(reason, broken)
    note = _informative(bound, size, stage, wide)
    if note is not None:
        return note
    return {"bound": num(float(bound.reshape(-1).max()), BOUND),
            "within_bound": bool((gap.abs() <= bound).all())}


def _edit_view(run: Any, p: Plan, edit: Edit) -> dict[str, Any]:
    from mdb.engine.ports import tensor_digest

    torch = _torch()
    out: dict[str, Any] = {"address": p.edit_stop, "row": p.row, "layer": _split(p.label)[0],
                           "port": _split(p.label)[1], "op": edit.op}
    if edit.cell is not None:
        cell = edit.cell
        out.update(address=edit.address, layer=int(cell["layer"]),
                   port=f"cache.L{cell['layer']}.{cell['tensor']}",
                   cell={key: cell.get(key) for key in ("layer", "tensor", "rows", "kv", "d")},
                   stage_at=p.stage_at, first_read=p.edit_stop)
        if edit.dose is not None:
            out["dose"] = num(float(edit.dose), SUPPLIED)
    if edit.origin is not None:
        out["origin"] = dict(edit.origin)
    if isinstance(edit.value, torch.Tensor):
        out.update(sha256=tensor_digest(edit.value.contiguous()),
                   shape=list(edit.value.shape))
    else:
        out["value"] = num(float(edit.value), SUPPLIED)
    if edit.mask is not None:
        out["mask_count"] = int(edit.mask.sum())
    if edit.selection is not None:
        out["selection"] = edit.selection
    if edit.source is not None:
        out["source"] = edit.source
    return out


@dataclass
class WhatIf:
    """A what-if result: ``report`` (bounded JSON, every number labelled), the sealed prediction
    ``record`` and the float64 ``tensors`` behind the numbers (for in-process callers)."""

    report: dict[str, Any]
    record: dict[str, Any]
    tensors: dict[str, Any]


def _within_view(found: dict[str, Any], stage: str = "") -> dict[str, Any]:
    if found["exact_bound"] is None:
        return _bound_note(found["unbounded"], found.get("broken"))
    premises = sorted(found["premises"] | {"round to nearest, no overflow or underflow",
                                           "replace/add/scale: the operand is cast to "
                                           "the model dtype and applied in one rounded "
                                           "op; mix: float64, rounded once"})
    note = _informative(found["exact_bound"], found["exact"], stage, found.get("wide"))
    if note is not None:     # a finite interval at least |exact|: the note, the number kept
        return {**note, "premises": premises}
    return {"bound": num(float(found["exact_bound"].reshape(-1).max()), BOUND),
            "premises": premises}


def _bound_scope(view: dict[str, Any], ahead: int) -> dict[str, Any]:
    """What the sealed worst-case bound covers, said plainly: it is interval arithmetic
    on the dtype's rounding, compounded through every stop of the chain, and through each
    forecast stop (one past the cursor, computed by the chain, not captured) on top of the
    rounding of the operands. Each RMSNorm scales an input interval by about ``1/rms`` of its
    input, so on a model with a small residual (the random tiny models: rms near 0.016) a
    bound through a few forecast layers reaches 1e4..1e5 while the realised gap stays within
    a spacing. ``wider_than_value``: the bound is at least ``|exact|``, so it does not fix the
    change's sign; it never decides a verdict either way."""
    bound, value = view.get("bound") or view.get("bound_value"), view.get("value")
    if not isinstance(bound, dict) or not isinstance(value, dict) \
            or not isinstance(value.get("value"), float):
        return {}
    wider = bound["value"] >= abs(value["value"])
    scope = ("worst-case interval of the dtype's rounding through the chain"
             + (f", {ahead} of its stops forecast from the cursor" if ahead else "")
             + ("; at least |exact|: it does not fix the sign" if wider else ""))
    return {"bound_scope": scope, "wider_than_value": wider}


@dataclass
class _Prepared:
    """A what-if up to its sealed prediction: everything that needs the cursor's values."""

    p: Plan
    edit: Edit
    checkpoint: dict[str, Any]
    found: dict[str, Any]
    prediction: dict[str, Any]
    body: dict[str, Any]
    record: dict[str, Any]
    before: str
    check: Any = None


CHECK_ERRORS = (Refusal, KeyError, IndexError, ValueError, RuntimeError)


def _checker(p: Plan, edit: Edit, found: dict[str, Any], report: bool = True) -> Any:
    """``check(run, side, value)``, run while the native run of ``side`` (``edited`` or
    ``base``) stands at the consumer: every stage the side's chain walked (the emulated chain's
    stops, else the exact chain's), over every row of the chain, checked by its identity on its
    native operands (``forecast.stage_checks``; ``stages``: the containment summary); the
    spacings between the native consumer value and the emulated one; beyond the floor, where
    they part (``finding``, ``stage_parting`` across the rows: not confirmed when a stage
    lies outside its identity's bound on its native operands, else unresolved).

    The checks read every walked port natively: a port inside a committed layer costs a probe
    of that layer (one native layer call per layer not yet probed). With ``report`` False (a
    caller that drops ``stages``, as ``reads``) they run only when needed: beyond the floor."""

    def checked(run: Any, side: str) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        walk = found.get(f"emulated_walk_{side}") or found[f"walk_{side}"]
        skip: dict[tuple[int, str], str] = {}
        if side == "edited" and edit.cell is not None:
            skip = {(j, p.label): "reads the edited cell"
                    for j in range(p.row, p.consumer_row + 1)}
        try:
            checks = stage_checks(run, walk, skip)
        except CHECK_ERRORS as error:
            return None, {"state": "refused", "reason": f"stages not checked ({error})"}
        # no wall-clock field: `each` holds a what-if's numbers bit for bit against running it
        # by hand; the cost is stated as a count (`cost`)
        return checks, containment(checks, MEASURED)

    def check(run: Any, side: str, value: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        checks = stages = None
        if report:
            checks, stages = checked(run, side)
            out["stages"] = stages
        predicted = found.get(f"emulated_{side}")
        if predicted is None:
            return out
        native = _scalar(p, value).reshape(predicted.shape)
        step = spacing(magnitude(p.margin or p.logit, value), value.dtype)
        gap = float((native - predicted).abs().max())
        out["spacings"] = gap / step
        if gap <= FLOOR_SPACINGS * step:
            return out
        if not report:
            checks, stages = checked(run, side)
        try:
            if checks is None:
                raise Refusal(stages["reason"])
            chain = (_chain(run, p, bounds=False, model=EmulatedRowModel) if side == "base"
                     else _emulated_edited(run, p, edit, found["emulated_written"]))
            chain[-1].get(p.consumer_label)
            finding = stage_parting(run, chain, MEASURED, checks)
        except CHECK_ERRORS as error:
            finding = {"verdict": "unresolved", "state": "unresolved",
                       "reason": f"stages not checked ({error})"}
        finding["reason"] = f"{side} run: {finding['reason']}"
        out["finding"] = finding
        return out

    return check


def _parting(native: dict[str, Any]) -> dict[str, Any] | None:
    """The verdict-relevant finding of the measurement's checks: a ``not confirmed`` one first,
    else the first ``unresolved`` one, else None."""
    findings = [native[key]["finding"] for key in ("check_edited", "check_base")
                if native.get(key) and "finding" in native[key]]
    return next((f for f in findings if f["verdict"] == NOT_CONFIRMED),
                findings[0] if findings else None)


def _prepare(run: Any, edit: Edit, consumer: Any, before_native: Any = None,
             before: str | None = None, store: Any = None,
             shared: dict | None = None, stages: bool = True) -> _Prepared:
    """Plan, hold the edit tensors, predict and seal; nothing native runs. ``before``: the
    ``state_digest`` of the cursor when the caller already has it. ``store``: a project store
    for the full operand list when it is over the record bound (see ``bound_operands``).
    ``shared``: the emulated base chains of one call (``_emulated_base``). ``stages``: report
    the per-stage containment (``_checker``)."""
    from mdb.analysis.predict.forecast import refuse_held

    refuse_held(run)
    p = plan(run, edit, consumer)
    if before is None:
        before = state_digest(run)
    checkpoint = run.checkpoint()
    guard(run, checkpoint)
    try:
        found = _predict(run, p, edit, shared=shared)
    except Refusal as error:
        found = {"reason": str(error)}
    reason = found.get("reason")
    prediction: dict[str, Any]
    if reason is not None:
        prediction = {"state": "refused", "reason": reason}
    else:
        exact_view = {"value": _claim(found["exact"], EXACT), **_within_view(found, p.consumer_stop)}
        stops = len(run.stops())
        ahead = sum(1 for j in range(p.row, p.consumer_row + 1) for i in range(stops)
                    if p.here < (j, i) <= p.consumer_key)
        if p.consumer_key > p.here:
            exact_view["operands"] = {
                "source": "forecast", "at": run.where,
                "stops": num(ahead, EXACT),
                "premise": f"the stops after {run.where} are this chain's own float64 values "
                           "from the operands captured there (a forecast), not native ones; "
                           "the exact change on measured operands is computed after the "
                           "native run (split term operands)"}
        else:
            exact_view["operands"] = {"source": "measured", "at": run.where}
        exact_view.update(_bound_scope(exact_view, ahead))
        if "linear" in found:
            linear_view: dict[str, Any] = {"value": _claim(found["linear"], LOCAL, "P14"),
                                           "meaning": "gradient of the consumer times the edit "
                                                      "displacement; not the effect"}
        else:
            linear_view = {"state": "refused", "reason": found["linear_reason"]}
        if found.get("emulated") is not None:
            emulated_view: dict[str, Any] = {
                "value": _claim(found["emulated"], EXACT),
                "base": _claim(found["emulated_base"], EXACT),
                "edited": _claim(found["emulated_edited"], EXACT),
                "premise": EMULATION_PREMISE,
                "premises": [*EMULATION_PREMISES, WRITE_PREMISE],
                "meaning": "the native change predicted bit for bit: base and edited chains "
                           "with the dtype's rounding where eager HF rounds"}
        else:
            emulated_view = {"state": "refused",
                             "reason": found.get("emulated_reason", "not computed")}
        prediction = {"state": "resolved", "linear": linear_view, "exact": exact_view,
                      "emulated": emulated_view, "base": _claim(found["base"], EXACT)}
        applied = [f"t{row}.{label} {' then '.join(e.op for e in edits)}"
                   for row, stops in sorted(_port_edits(run, p).items())
                   for label, edits in stops.items()]
        if applied:     # the chains honour every staged and committed edit of their rows
            prediction["other_edits"] = {
                "applied": applied[:MAX_ITEMS], "count": num(len(applied), EXACT),
                "rule": "staged and committed port edits of the chain's rows, applied where the "
                        "chains compute their stop (a captured value already carries its edit)"}
    body = {
        "schema": SCHEMA, "edit": _edit_view(run, p, edit),
        "consumer": {"address": p.consumer_text, "row": p.consumer_key[0],
                     "index": p.consumer_key[1],
                     "kind": "margin" if p.margin else "logit" if p.logit else "value",
                     **({"indices": [p.margin.a, p.margin.b]} if p.margin else {})},
        "sealed_at": {"where": run.where, "cut": checkpoint["cut"], "row": p.here[0],
                      "index": p.here[1], "transition": int(checkpoint["transitions"])},
        "mode": p.mode, "prediction": prediction,
        "method": {"exact": "F(x1) - F(x0): port-program identities on values at the cursor, "
                            "base and edited chains recomputing the same stops (those the edit "
                            "reaches) with the port at its value x0 or the edit written there "
                            "(rows chained through the cache)",
                   "linear": "forward-mode derivative of the same chain at the unedited point "
                             "(P14)",
                   "emulated": "the same chains with the dtype's rounding at every eager-HF "
                               "rounding point (EmulatedRowModel); the base takes the stops at "
                               "or before the cursor as captured"},
    }
    body["procedure"] = procedure(run)    # the prefill split the edit and consumer rows run under
    pointers: list[dict[str, Any]] = []
    if reason:
        body["operands"] = []
    else:
        body["operands"], summary = bound_list(
            found["operands"], MAX_ITEMS, store=store, run=run,
            keep=f"the first {MAX_ITEMS} in capture order (a row's ports, then its cache reads)")
        if summary is not None:
            tensor = summary["pointer"].pop("tensor", None)
            pointers = [] if tensor is None else [tensor]
            body["operands_summary"] = summary
    record = seal_record(session_id=run_session_id(run), kind="whatif",
                         model_identity=run.adapter.model_identity,
                         execution=dict(run.adapter.execution),
                         authority=LOCAL if reason is None else SUPPLIED, body=body,
                         pointers=pointers, run=run)
    # An evidence writer can persist/flush the sealed forecast before the first
    # counterfactual measurement. Writer failure prevents native release.
    if before_native is not None:
        before_native(record)
    return _Prepared(p, edit, checkpoint, found, prediction, body, record, before,
                     _checker(p, edit, found, stages) if reason is None else None)


def load_operands(record: dict[str, Any], *, store: Any = None, run: Any = None
                  ) -> list[dict[str, Any]]:
    """The full operand list of a ``whatif`` record: ``body.operands`` itself within the record
    bound, else the blob ``body.operands_summary.pointer`` names (project ``store``, or the
    run's in-memory copy), checked against its sha256; ``ValueError`` if absent or changed."""
    body = record["body"]
    summary = body.get("operands_summary")
    if summary is None:
        return body["operands"]
    pointer = summary["pointer"]
    tensor = next((p for p in record["pointers"]
                   if p.get("kind") == "tensor" and p.get("ref") == pointer.get("ref")), None)
    return load_json(pointer, store=store, run=run, tensor=tensor)


def whatif(run: Any, edit: Edit, consumer: Any, *, before_native: Any = None,
           store: Any = None) -> WhatIf:
    """Predict, seal, measure and split the change of ``consumer`` (a ``Margin``, a ``Logit`` or
    a stop address) under ``edit``; the session is left exactly where it was (checked by
    ``state_digest``; a difference raises ``RuntimeError``). ``before_native(record)``
    may persist and flush the sealed prediction; an exception prevents measurement.
    """
    prep = _prepare(run, edit, consumer, before_native, store=store)
    native = _measure(run, prep.p, edit, prep.checkpoint, prep.check)
    return _finish(run, prep, native, state_digest(run))


def _finish(run: Any, prep: _Prepared, native: dict[str, Any], after: str) -> WhatIf:
    """Split and judge the native change of a prepared what-if (needs the cursor's values, so
    the session is back where it was); ``after``: the session digest then.

    The split and the verdict use the exact chain on measured operands: computed at the cursor
    when the consumer was already captured at the seal (the sealed chain itself), else at the
    consumer inside the measurement (``_base_ahead``); then ``operands`` (that minus the sealed
    exact change) joins the split, so ``native = linear + nonlinear + operands + realisation +
    rounding effect + residual`` still holds term by term. The verdict holds the native change
    against the sealed emulated one (``verdict.decide``), the same at any cursor."""
    p, edit, found, prediction = prep.p, prep.edit, prep.found, prep.prediction
    body, record, before = prep.body, prep.record, prep.before
    reason = found.get("reason")
    if after != before:
        raise RuntimeError("whatif did not leave the session where it was (state digest "
                           f"{before[:12]} -> {after[:12]})")
    base_label = native["base_info"]["authority"] or MEASURED
    edited_label = native["edited_info"]["authority"] or MEASURED
    base, edited = _scalar(p, native["base"]), _scalar(p, native["edited"])
    change = edited - base
    from ..numerics.pooling import informative
    known = informative(native.get("base_port"), native.get("realised"))
    donors = (1, None if known is None else int(known))
    size = magnitude(p.margin or p.logit, native["base"], native["edited"])
    dtype = native["base"].dtype
    measured = {"base": _claim(base, base_label), "edited": _claim(edited, edited_label),
                "delta": _claim(change, MEASURED), "moves": native["moves"]}
    report: dict[str, Any] = {
        "edit": body["edit"], "consumer": body["consumer"], "mode": p.mode,
        "record": record["id"], "prediction": prediction, "measured": measured,
        "session": {"before": before, "after": after, "unchanged": True},
    }
    stages = {side: native[f"check_{side}"]["stages"] for side in ("edited", "base")
              if "stages" in (native.get(f"check_{side}") or {})}
    if stages:      # each walked stage on its native operands, information
        report["stages"] = stages
    tensors = {"native_base": native["base"], "native_edited": native["edited"],
               "realised": native["realised"], "native_delta": change}
    forecast = "posthoc" in native   # the operands past the cursor were forecast at the seal
    post = native.get("posthoc")
    if reason is None and post is not None and post.get("reason") is not None:
        reason = f"the exact chain on measured operands is refused ({post['reason']})"
        report["exact"] = {"state": "refused", "reason": reason}
    if reason is None:
        if post is None:       # every operand was measured when the prediction was sealed
            post = {**found, **_written_exact(run, p, edit, found, native["realised"])}
        exact, at_realised, spread = found["exact"], post["at_realised"], post["spread"]
        native_change = change.reshape(exact.shape)
        terms = []
        if "linear" in found:
            terms += [{"name": "linear", "value": _claim(found["linear"], LOCAL, "P14")},
                      {"name": "nonlinear", "value": _claim(exact - found["linear"], EXACT,
                                                            "P20"),
                       "meaning": "exact minus linear: the curvature the first-order term misses"}]
        else:
            terms.append({"name": "exact", "value": _claim(exact, EXACT)})
        if forecast:
            terms.append({"name": "operands", "value": _claim(post["exact"] - exact, EXACT, "P20"),
                          "meaning": "exact change on the measured operands minus the sealed "
                                     "exact change on operands forecast from "
                                     f"{body['sealed_at']['where']}"})
        rounding = native_change - at_realised
        terms.append(
            {"name": "realisation", "value": _claim(at_realised - post["exact"], EXACT, "P20"),
             "meaning": "exact change with the operand the edit wrote (read back) minus the "
                        "exact change with the requested operand, both on measured operands"})
        emulated = found.get("emulated")
        if emulated is not None:
            emulated = emulated.reshape(native_change.shape)
            terms += [
                {"name": "rounding effect", "value": _claim(emulated - at_realised, EXACT, "P20"),
                 "meaning": "the emulated change (the dtype's rounding where eager HF rounds, "
                            "sealed) minus the exact change with the written operand; derived "
                            "under the emulation premises",
                 **_within(rounding, spread, post["spread_reason"], post.get("spread_broken"),
                           post["exact"], p.consumer_stop, post.get("spread_wide"))},
                {"name": "residual", "value": _claim(native_change - emulated, MEASURED, "P20"),
                 "meaning": "native change minus the emulated change"}]
        else:
            terms.append({"name": "rounding", "value": _claim(rounding, MEASURED, "P20"),
                          "meaning": "native change minus the exact change with the written "
                                     "operand (no emulated chain: "
                                     f"{found.get('emulated_reason', 'not computed')})",
                          **_within(rounding, spread, post["spread_reason"],
                                    post.get("spread_broken"), post["exact"],
                                    p.consumer_stop, post.get("spread_wide"))})
        report["exact"] = {
            "requested": _claim(post["exact"], EXACT, "P20"),
            "written": _claim(at_realised, EXACT, "P20"),
            "operands": "measured",
            "meaning": "F(x1) - F(x0) (P09 section 1) on the native operands of the unedited "
                       "run; written: x1 the value the edit wrote (read back). The verdict "
                       "holds native against the written one",
        }
        report["difference"] = {
            "native_minus_exact": {"value": _claim(native_change - exact, MEASURED),
                                   **_within(native_change - exact, found["exact_bound"],
                                             found["unbounded"], found.get("broken"), exact,
                                             p.consumer_stop, found.get("wide"))},
            **({"native_minus_linear": _claim(native_change - found["linear"], MEASURED)}
               if "linear" in found else {}),
        }
        report["split"] = {"proof": "P20", "terms": terms,
                           "rule": "native delta = sum of the terms (float64)"}
        tensors.update(exact=exact, exact_bound=found["exact_bound"], exact_measured=post["exact"],
                       linear=found.get("linear"), at_realised=at_realised, rounding_bound=spread,
                       emulated=emulated)
        effect = decide(native_change, emulated, size, dtype, exact=at_realised,
                        why_native_only=f"the emulated chain is refused "
                                        f"({found.get('emulated_reason')})",
                        parting=_parting(native), donors=donors)
    else:
        report["split"] = {"state": "refused", "reason": reason}
        effect = decide(change, None, size, dtype,
                        why_native_only=f"the prediction is refused ({reason})", donors=donors)
    # the verdict follows the P20 accounting (measured), never the worst-case interval bound
    report["effect"] = effect
    report["state"] = effect["state"]
    return WhatIf(report, record, tensors)


_guard = guard  # old private name, kept for one commit


__all__ = ["WhatIf", "guard", "stage", "whatif"]
