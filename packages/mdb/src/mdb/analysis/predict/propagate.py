"""What-if: the change one edit makes in a downstream consumer, predicted at the cursor, then
measured natively, with the session left exactly where it was.

``whatif(run, edit, consumer)`` works in three steps.

1. **Prediction**, from values that exist at the cursor and the weights only (no native call):
   the row model of ``forecast`` (``RowModel``) is evaluated over the rows from the edit's row to
   the consumer's row, once without the edit (``base``) and once with the requested edit written
   at the edited port (``edited``); later rows read the earlier rows' keys and values from the
   same chain, and a sampled token is the chain's own argmax. ``exact = edited - base`` is
   ``derived-exact`` with a rounding ``bound`` (the forecast bounds plus the cast of the edit
   operand), and the first-order term ``linear = J delta`` (forward-mode derivative of the same
   chain at the unedited point, P14) is ``derived-local``. ``exact`` is ``F(x1) - F(x0)`` (P09
   section 1): both chains hold the edited port at ``x0`` or write the edit there and recompute
   the same stops (those the edit reaches) from the same operands; the base is never the native
   value (that would fold the base run's rounding into the exact change). The prediction is
   sealed as a record (kind ``whatif``) before anything native runs. When the consumer is ahead
   of the cursor, the operands past the cursor exist only as the chain's own float64 values: the
   sealed exact change says so (``prediction.exact.operands.source == "forecast"``). Beside them
   the **emulated** chains (``EmulatedRowModel``, forecast's premises: the dtype's rounding where
   eager HF rounds, backend kernels on the model's device) give the emulated base and edited
   values; their difference predicts the native change itself (``prediction.emulated``,
   ``derived-exact`` under those premises). The edit is written there by the engine's own
   arithmetic (``PortEdit.apply``, the cell write) on the emulated value. A staged edit ahead of
   the cursor refuses the emulated chains (they would not see it); a refused emulation leaves the
   rest of the prediction as it was. The emulated base does not depend on the edit: the what-ifs
   of one ``whatif_many`` call share it (per first row, consumer and cursor).
2. **Measurement**: checkpoint, stage the edit (moving to the edited layer first: forward, or back
   by layer boundaries when the layer is already committed), run natively to the consumer, read
   it, restore; the consumer's unedited value is read the same way. Labelled ``measured``. With
   the consumer ahead of the cursor the edited branch runs first, then the unedited branch to
   the consumer, where the exact chain is computed again on the measured operands (``report
   ["exact"]``, after the seal, never presented as sealed).
3. **Split** of the native change (P20): ``native = linear + nonlinear [+ operands] +
   realisation + rounding`` with ``nonlinear = exact - linear``, ``operands`` (forecast seal
   only) the exact change on measured operands minus the sealed one, ``realisation`` the change
   of the exact value on measured operands when the edit operand is the value the edit actually
   wrote (read back natively) instead of the requested one (all ``derived-exact``), ``rounding
   effect = emulated - exact(written, measured operands)`` (``derived-exact`` under the emulation
   premises; the worst-case interval ``bound`` on the native rounding is kept beside it only when
   finite) and ``residual = native - emulated`` (``measured``: 0 when the emulation holds).
   Without an emulated change the last two are one term, ``rounding = native - exact``
   (``measured``). The linear number is never reported as the effect.
4. **Verdict** (``report["effect"]``, ``verdict.decide``): the native change against the
   emulated one within the floor of ``verdict.FLOOR_SPACINGS`` (1, supplied, the constant verify
   uses) dtype spacings at the consumer. ``effect`` when they agree and the native change is not
   zero; ``no effect`` when they agree and it is zero (the note gives the exact change the dtype
   cannot show); beyond the floor verify's rule: ``not confirmed`` when a stage of the edited or
   base run lies outside the bound of its identity on its native operands (the parting stop
   named), else ``unresolved`` (rounding drift, or a chain over several rows: not stage-checked).
   With no emulated change (refused): ``effect`` iff the native edited and base values differ.
   The exact change is reported beside the verdict, never decides it. The result's ``state`` is
   the verdict's; the interval bound never sets it.

A state-cell edit (``Edit.cell``: ``cache.L<l>.k|v[kv,row,d]``, ops ``replace | add | scale |
mix``) is staged where the cursor is when the consumer is still ahead (``pending``), else at
the entry ``t<c>.L<l>.h`` of the consumer's row (``rewind``). It reaches every read of the cell
not yet made: the first is the cell layer's ``kr`` (keys) or ``A`` (values) of the cursor's row
when that read is still ahead (``first_read``), else of the next row, and the same read in every
later row. The prediction writes the cell into the cache rows the chain reads (float64, the
requested operation unrounded; the written value's distance is the edit's bound) and refuses
when the first affected row has not started at the cursor; the linear term is the forward-mode
derivative through the attention read (a value cell enters ``A`` linearly, P06/P07).

The session's ``state_digest`` (cursor, cut fingerprint, transition count, staged and committed
edits, lookahead state) is taken before and after; a difference raises. Every edit tensor the
checkpoint names is held (``Run.hold``) before anything native runs, so the restore can rebuild
them; a checkpoint naming a tensor the run does not hold is refused first.
"""

from __future__ import annotations

from typing import Any

from mdb.core.kinds import WHATIF

from ..numerics.labels import f64
from .consumers import Refusal
from .plan import Edit, Plan
from .rowmodel import EmulatedRowModel, RowModel, _split


def _torch():
    import torch

    return torch


# --------------------------------------------------------------------------- planning




# --------------------------------------------------------------------------- prediction


def _port_edits(run: Any, p: Plan) -> dict[int, dict[str, list[Any]]]:
    """Every port edit that fires (staged at the pending layer) or fired (committed) in the
    rows ``p.row .. p.consumer_row``, as the engine's ``PortEdit`` (value and mask from the run's
    held edit tensors), by row and stop, in firing order. The chains apply them where they
    compute the stop; a captured value already carries its edit."""
    from mdb.engine.ports import PortEdit

    tensors = run.edit_tensors()
    rows = range(p.row, p.consumer_row + 1)
    found: list[tuple[int, int, dict[str, Any]]] = [
        (int(e["row"]), int(e["layer"]), e) for e in run.committed_edits()]
    layer = run.status()["pending_layer"]
    if layer is not None:
        found += [(p.here[0], int(layer), e) for e in run.edits]
    out: dict[int, dict[str, list[Any]]] = {}
    for row, layer, manifest in found:
        if row not in rows:
            continue
        described = manifest["value"]
        value = (described["value"] if described["kind"] == "scalar"
                 else tensors[described["sha256"]])
        mask = tensors[manifest["mask_sha256"]] if manifest.get("mask_sha256") else None
        port = run.program.spec(manifest["port"]).name
        edit = PortEdit(port, value, manifest["op"], mask=mask)
        out.setdefault(row, {}).setdefault(f"L{layer}.{port}", []).append(edit)
    return out


def _edit_functions(run: Any, p: Plan, kind: str) -> dict[int, dict[str, Any]]:
    """``RowModel.edits`` per row for a chain of ``kind``: ``exact`` (float64 with the rounding
    bound of the native write), ``linear`` (float64, no bound: the forward-mode chain) or
    ``emulated`` (the engine's own ``PortEdit.apply`` on the dtype value). An ``r`` edit is
    realised natively as an ``o`` edit (``o' = op(h + o) - h``, ``r = h + o'``): exactly
    ``r' = op(r)``, emulated as the engine does it."""
    out: dict[int, dict[str, Any]] = {}
    for row, stops in _port_edits(run, p).items():
        for label, edits in stops.items():
            address = f"t{row}.{label}"
            out.setdefault(row, {})[label] = _edit_function(run, address, label, edits, kind)
    return out


def _edit_function(run: Any, address: str, label: str, edits: list[Any], kind: str) -> Any:
    torch = _torch()
    port = _split(label)[1]
    here = f"L{_split(label)[0]}."

    def emulated(model: Any, name: str, value: Any, bound: Any) -> tuple[Any, Any]:
        shape = tuple(run.address_shape(address))
        x = model._on(value).reshape(shape)
        target = x
        for edit in edits:
            target = edit.apply(target)
        if port == "r":
            h = model._on(model.values[here + "h"]).reshape(shape)
            new = h + (target - h)
            union = None
            for edit in edits:
                selected = edit.selected(shape, x.device)
                if selected is None:
                    union = None
                    break
                union = selected if union is None else union | selected
            target = new if union is None else torch.where(union, new, x)
        return model._back(target).reshape(value.shape), None

    def exact(model: Any, name: str, value: Any, bound: Any) -> tuple[Any, Any]:
        # the real-number edit and the bound of its native write (``_request``: the operand
        # cast to the dtype, one rounded op)
        for edit in edits:
            request = Edit(address, edit.value, edit.op, edit.mask)
            value, _, bound = _request(run, request, tuple(value.shape), value, bound, model.u)
        if kind == "linear" or not model.bounds:
            return value, None
        if port == "r" and bound is not None:     # o' = r' - h and r = h + o', both rounded
            h, u = model.values[here + "h"], model.u
            bound = bound + u * ((value - h).abs() * (1 + u) + value.abs())
        return value, bound

    return emulated if kind == "emulated" else exact


def _chain(run: Any, p: Plan, *, bounds: bool, overrides: dict[str, Any] | None = None,
           skip: bool = False, tokens: dict[int, int] | None = None,
           cell: Any = None, model: type = RowModel) -> list[RowModel]:
    """Row models for rows ``p.row .. p.consumer_row``. Stops at or before the cursor are taken
    as captured, except (``skip``) the ones the edit reaches; row ``j > p.row`` reads the cache
    rows ``p.row..j-1`` from the chain and its token from the prompt, from ``tokens`` or from the
    chain's argmax of row ``j - 1``. ``cell(layer, kind, value, spread)`` rewrites the cache
    rows ``0..p.row-1`` every row reads (a state-cell edit; the first row then reads them
    through it too). ``model``: ``RowModel`` (float64) or ``EmulatedRowModel`` (the dtype's
    rounding, no bounds). Every staged or committed port edit of those rows is applied where
    the chain computes its stop (``_edit_functions``); staged cells are in the cache the
    rows read (``Run.read_cache``)."""
    torch = _torch()
    models: list[RowModel] = []
    here = p.here
    rows: dict[tuple[int, str], tuple[Any, Any]] = {}   # cache rows 0..p.row-1, cast once
    kind = ("emulated" if issubclass(model, EmulatedRowModel) else "exact" if bounds
            else "linear")
    fired = _edit_functions(run, p, kind)

    def known_for(j: int):
        drop = p.affected.get(j, set()) if skip else set()

        def known(name: str) -> Any:
            if name == "start" or name in drop or run.parse(f"t{j}.{name}") > here:
                return None
            return run.read(f"t{j}.{name}")

        return known

    def cached(layer: int, kind: str) -> tuple[Any, Any]:
        """The cache rows every row of the chain reads (``cell`` written in), read and cast
        once per chain."""
        if (layer, kind) not in rows:
            base = f64(run.read_cache(layer, kind)[..., : p.row, :])[0]
            spread0 = torch.zeros_like(base)
            if cell is not None:
                base, spread0 = cell(layer, kind, base, spread0)
            rows[layer, kind] = base, spread0
        return rows[layer, kind]

    for j in range(p.row, p.consumer_row + 1):
        earlier = list(models)

        def past(layer: int, kind: str, earlier=earlier) -> Any:
            base, spread0 = cached(layer, kind)
            parts, spreads = [base], [spread0]
            for model in earlier:
                name = f"L{layer}.kr" if kind == "k" else f"L{layer}.v"
                value, spread = yield from model.need(name)
                shape = (model.kv_heads, -1, model.head_dim)
                value = value.reshape(shape)[:, -1:, :]
                parts.append(value)
                spreads.append(None if spread is None else spread.reshape(shape)[:, -1:, :])
            if any(s is None for s in spreads):
                return torch.cat(parts, 1), None
            return torch.cat(parts, 1), torch.cat(spreads, 1)

        def token(j=j, earlier=earlier) -> Any:
            if j < len(run.tokens):
                return run.tokens[j], None
            if tokens is not None:
                return tokens[j], None
            previous = earlier[-1]
            value, spread = yield from previous.need("sample")
            sampled = int(value)
            if bounds and spread is None:
                return sampled, (f"the sampled token of t{j - 1} is not certified: "
                                 + previous.unbounded.get("sample", "no bound on its logits"))
            return sampled, None

        first = j == p.row
        models.append(model(run, j, known_for(j), bounds=bounds,
                            overrides=(overrides or {}) if first else None,
                            past=None if first and cell is None else past,
                            token=None if first else token, edits=fired.get(j)))
    return models


def _consumer_value(p: Plan, model: RowModel) -> tuple[Any, Any]:
    value, bound = model.get(p.consumer_label), model.bound(p.consumer_label)
    if p.margin is not None:
        value = value[p.margin.a] - value[p.margin.b]
        bound = None if bound is None else bound[p.margin.a] + bound[p.margin.b]
    elif p.logit is not None:
        value = value[p.logit.i]
        bound = None if bound is None else bound[p.logit.i]
    return value, bound


def _sampled_tokens(p: Plan, models: list[RowModel], run: Any) -> dict[int, int]:
    return {j: int(models[j - p.row - 1].get("sample"))
            for j in range(p.row + 1, p.consumer_row + 1) if j >= len(run.tokens)}


def _request(run: Any, edit: Edit, shape: tuple[int, ...], x0: Any, b0: Any, u: float
             ) -> tuple[Any, Any, Any]:
    """``(requested, delta, bound)`` at the edited port in float64: the exact result of
    ``x0 op value`` on the selected elements and its rounding bound against the value the native
    edit writes (the operand cast to the model dtype, one rounded op; a ``mix`` is float64
    rounded once and casts no operand; ``b0`` the bound of ``x0``
    itself when ``x0`` is a prediction)."""
    torch = _torch()
    port_shape = tuple(run.address_shape(edit.address))  # the edited row's frame, not the cursor's
    if isinstance(edit.value, torch.Tensor):
        value = f64(edit.value).broadcast_to(port_shape).reshape(shape)
    else:
        value = torch.full(shape, float(edit.value), dtype=torch.float64)
    mask = (torch.ones(shape, dtype=torch.bool) if edit.mask is None
            else edit.mask.to(device=x0.device, dtype=torch.bool).broadcast_to(port_shape).reshape(shape))
    on: Any = None
    if edit.op == "replace":
        full = value
        on = u * value.abs()
    elif edit.op == "add":
        full = x0 + value
        if b0 is not None:
            on = u * (full.abs() + u * value.abs()) + u * value.abs() + b0 * (1 + u)
    else:
        full = x0 * value
        if b0 is not None:
            on = (2 * u + u * u) * full.abs() + b0 * value.abs() * (1 + u) ** 2
    requested = torch.where(mask, full, x0)
    if bool(mask.all()):
        bound = on
    else:
        bound = None if on is None or b0 is None else torch.where(mask, on, b0)
    return requested, requested - x0, bound


def _cell_edit(edit: Edit, value: Any = None) -> Any:
    """``edit`` as the engine's ``CellEdit`` (``value`` replaces its value when given)."""
    from mdb.engine.edits import CellEdit

    cell = edit.cell
    return CellEdit(int(cell["layer"]), cell["tensor"], tuple(cell["rows"]),
                    edit.value if value is None else value, edit.op, kv=cell.get("kv"),
                    d=cell.get("d"), dose=edit.dose, selection=edit.selection,
                    origin=edit.origin)


def _cell_writer(edit: Edit, written: Any, mode: str) -> Any:
    """``_chain``'s ``cell`` for a state-cell edit, on the cache rows ``0..row-1`` it reads.
    ``written`` is the whole cache tensor with the block the engine writes. ``mode``:
    ``ideal`` the float64 request on the selected block, its distance to the written block
    added to the spread; ``written`` the written block itself; ``tangent`` the unedited rows
    with the displacement ``ideal - base`` as forward-mode tangent (no spread)."""
    import torch.autograd.forward_ad as fwad

    torch = _torch()
    request = _cell_edit(edit)

    def write(layer: int, kind: str, value: Any, spread: Any) -> tuple[Any, Any]:
        if (layer, kind) != (request.layer, request.tensor):
            return value, spread
        x = value.unsqueeze(0)
        index = request.index(x.shape)
        ideal = request.ideal(x[index])
        actual = f64(written[..., : x.shape[2], :])[index]
        if mode == "tangent":
            direction = torch.zeros_like(x)
            direction[index] = ideal - x[index]
            return fwad.make_dual(value, direction[0]), None
        out = x.clone()
        out[index] = ideal if mode == "ideal" else actual
        if spread is None:
            return out[0], None
        grown = spread.unsqueeze(0).clone()
        if mode == "ideal":
            grown[index] = grown[index] + (ideal - actual).abs()
        return out[0], grown[0]

    return write


def _written_cell(run: Any, edit: Edit) -> Any:
    """The cache tensor at the cursor with the block the cell edit writes, by the engine's own
    arithmetic (``CellEdit.realise``, the code the native layer call runs)."""
    request = _cell_edit(edit)
    return request.realise(run.read_cache(request.layer, request.tensor))[0]


def _settle(run: Any, p: Plan, chain: list[RowModel], seen: dict[str, dict[str, Any]]
            ) -> dict[str, Any]:
    """Everything the report reads from one chain, so the chain (one float64 row model per row)
    can be dropped before the next is built: the consumer's value and bound, the premises, why
    its consumer is unbounded (the last row's reason, ``last``; the first row model's with a
    reason, ``first``), the sampled tokens, and its operand digests (added to ``seen``). Read
    in the order a whatif always read them, so every number and digest is unchanged."""
    value, bound = _consumer_value(p, chain[-1])
    out = {"value": value, "bound": bound,
           "premises": set().union(*(m.premises for m in chain)),
           "last": chain[-1].unbounded.get(p.consumer_label)}
    out["tokens"] = _sampled_tokens(p, chain, run)
    _operands(run, chain, seen)
    out["first"] = next((m.unbounded[p.consumer_label] for m in chain
                         if p.consumer_label in m.unbounded), None)
    out["broken"] = next((m.broken for m in chain if m.broken is not None), None)
    out["wide"] = next((m.wide for m in chain if m.wide is not None), None)
    out["walk"] = _walk(chain)
    return out


def _flip_reason(p: Plan, base: dict[str, Any], edited: dict[str, Any]) -> str | None:
    """Why the first-order term is refused: the edit flips a sampled token of the chain."""
    flipped = {j: (t, e) for (j, t), e in zip(base["tokens"].items(), edited["tokens"].values())
               if t != e}
    if not flipped:
        return None
    j, (was, now) = next(iter(flipped.items()))
    return (f"the edit flips the sampled token of t{j} ({was} -> {now}): the first-order term "
            "does not cross a token change")


def _found(base: dict[str, Any], edited: dict[str, Any], seen: dict[str, dict[str, Any]],
           shape: Any) -> dict[str, Any]:
    """The prediction of two settled chains (``_settle``)."""
    bound, base_bound = edited["bound"], base["bound"]
    return {
        "base": base["value"], "base_bound": base_bound, "exact": edited["value"] - base["value"],
        "exact_bound": None if bound is None or base_bound is None else bound + base_bound,
        "edit_shape": shape, "operands": list(seen.values()),
        "unbounded": next((r for r in (edited["last"], base["last"]) if r is not None),
                          "no rounding bound for this chain"),
        "operand_reason": base["first"] if base["first"] is not None else edited["first"],
        "premises": base["premises"] | edited["premises"],
        "broken": edited["broken"] or base["broken"],
        "wide": edited["wide"] or base["wide"],
        "walk_base": base["walk"], "walk_edited": edited["walk"],
    }


WRITE_PREMISE = ("the edit is written by the engine's own arithmetic (PortEdit.apply, "
                 "CellEdit.realise) on the emulated value of the edited port or cache")


def _emulated_base(run: Any, p: Plan, shared: dict | None) -> dict[str, Any]:
    """The emulated unedited chain (``EmulatedRowModel``: stops at or before the cursor as
    captured, the rest with the dtype's rounding): the consumer's value, the sampled tokens and
    the edited port's value ``x0`` (no row model is kept). The consumer's value does not depend
    on the edit, so the what-ifs of one call with the same first row, consumer and cursor share
    it (``shared``); ``x0`` is kept per edited port (a fresh first row model, evaluated only up
    to that port, for a port not seen yet)."""
    key = (p.row, p.consumer_stop, p.here)
    out = None if shared is None else shared.get(key)
    if out is None:
        chain = _chain(run, p, bounds=False, model=EmulatedRowModel)
        out = {"x0": {p.label: chain[0].get(p.label)},
               "value": _consumer_value(p, chain[-1])[0],
               "tokens": _sampled_tokens(p, chain, run), "walk": _walk(chain)}
        del chain               # one chain of row models alive at a time
        if shared is not None:
            shared[key] = out
    if p.label not in out["x0"]:
        first = _chain(run, p, bounds=False, model=EmulatedRowModel)[0]
        out["x0"][p.label] = first.get(p.label)
        del first
    return out


def _emulated_written(run: Any, p: Plan, edit: Edit, x0: Any) -> Any:
    """The value a port edit writes, by the engine's arithmetic (``PortEdit.apply``) on the
    emulated (or captured) value of the port in the model dtype, as float64 in the chain's
    shape."""
    from mdb.engine.ports import PortEdit

    shape = tuple(run.address_shape(p.edit_stop))
    port = run.program.spec(_split(p.label)[1]).name
    x = x0.reshape(shape).to(getattr(run.adapter, "device", None) or "cpu", run.adapter.dtype)
    written = PortEdit(port, edit.value, edit.op, mask=edit.mask).apply(x)
    return f64(written).reshape(x0.shape)


def _emulated_edited(run: Any, p: Plan, edit: Edit, written: Any) -> list[RowModel]:
    """The emulated edited chain: the stops the edit reaches recomputed with the dtype's rounding,
    the edit written at its port (``written``: a port edit's value) or into the cache (a cell
    edit: the engine's own write, ``_written_cell``)."""
    if edit.cell is not None:
        return _chain(run, p, bounds=False, skip=True, model=EmulatedRowModel,
                      cell=_cell_writer(edit, _written_cell(run, edit), "written"))
    return _chain(run, p, bounds=False, skip=True, model=EmulatedRowModel,
                  overrides={p.label: lambda value, bound: (written, None)})


def _emulate(run: Any, p: Plan, edit: Edit, shared: dict | None) -> dict[str, Any]:
    """The emulated base and edited consumer values and their change, or ``emulated_reason``.
    Staged and committed port edits are applied where the chains compute their stops
    (``_edit_functions``); ``emulated_walk_*``: the stops each chain computed, by row (the stages
    the measurement's checks walk)."""
    try:
        base = _emulated_base(run, p, shared)
        written = None if edit.cell is not None else _emulated_written(run, p, edit,
                                                                       base["x0"][p.label])
        chain = _emulated_edited(run, p, edit, written)
        edited = _consumer_value(p, chain[-1])[0]
        walk = _walk(chain)
        del chain
    except Refusal as error:
        return {"emulated_reason": str(error)}
    return {"emulated_base": base["value"], "emulated_edited": edited,
            "emulated": edited - base["value"], "emulated_written": written,
            "emulated_walk_base": base["walk"], "emulated_walk_edited": walk}


def _walk(chain: list[RowModel]) -> list[tuple[int, str]]:
    """The stops a chain computed, ``(row, stop)`` in row order."""
    return [(model.row, name) for model in chain for name in model.computed]


def _predict_cell(run: Any, p: Plan, edit: Edit, *, linear: bool = True,
                  emulate: bool = True, shared: dict | None = None) -> dict[str, Any]:
    """The prediction of a state-cell edit (``base``, ``exact`` and bounds, ``linear``), or
    ``reason``: the chain from the first affected row with the cell written into the cache rows
    every row reads. The base chain recomputes the same stops as the edited one, from the same
    operands (P09 section 1: ``F(x1) - F(x0)``, never ``F(x1)`` minus a native value)."""
    torch = _torch()
    if p.row > p.here[0]:
        return {"reason": f"the first read of {edit.address} is t{p.row}.{p.label}, in a row "
                          f"that has not started at the cursor {run.where}: none of its "
                          "operands exist yet"}
    written = _written_cell(run, edit)
    seen: dict[str, dict[str, Any]] = {}
    base = _settle(run, p, _chain(run, p, bounds=True, skip=True), seen)
    edited = _settle(run, p, _chain(run, p, bounds=True, skip=True,
                                    cell=_cell_writer(edit, written, "ideal")), seen)
    out = _found(base, edited, seen, None)
    if emulate:
        out.update(_emulate(run, p, edit, shared))
    reason = _flip_reason(p, base, edited)
    if reason is not None:
        out["linear_reason"] = reason
        return out
    if not linear:
        return out
    import torch.autograd.forward_ad as fwad

    with torch.inference_mode(False), fwad.dual_level():
        dual = _chain(run, p, bounds=False, skip=True, tokens=base["tokens"],
                      cell=_cell_writer(edit, written, "tangent"))
        primal, tangent = fwad.unpack_dual(_consumer_value(p, dual[-1])[0])
        out["linear"] = (torch.zeros_like(primal) if tangent is None else tangent).detach().clone()
    return out


def _predict(run: Any, p: Plan, edit: Edit, *, linear: bool = True, emulate: bool = True,
             shared: dict | None = None) -> dict[str, Any]:
    """The prediction's tensors (``base``, ``exact`` and bounds, ``linear``), or ``reason``.

    ``exact = F(x1) - F(x0)`` (P09 section 1, P20): both chains hold the edited port at its value
    at the cursor (``x0``: captured, or the chain's own value when the port is ahead) and
    recompute the same stops (those the edit reaches) from the same operands, every other stop
    taken as captured when it is at or before ``p.here``. ``linear`` (P14) is the forward-mode
    derivative of that base chain at ``x0``. ``linear=False`` skips it (the post-hoc exact
    chain on measured operands, ``_measured_exact``). With ``emulate`` the emulated base and
    edited chains (``_emulate``) predict the native change itself; ``shared`` holds the emulated
    base across the what-ifs of one call."""
    torch = _torch()
    if edit.cell is not None:
        return _predict_cell(run, p, edit, linear=linear, emulate=emulate, shared=shared)
    if p.row > p.here[0]:
        return {"reason": f"the edit site t{p.row}.{p.label} is in a row that has not started at "
                          f"the cursor {run.where}: none of its operands exist yet"}
    seen: dict[str, dict[str, Any]] = {}
    head = _chain(run, p, bounds=True)[:1]
    x0, b0, u = head[0].get(p.label), head[0].bound(p.label), head[0].u
    _operands(run, head, seen)
    del head                    # one chain of row models alive at a time
    shape = tuple(x0.shape)
    requested, delta, spread = _request(run, edit, shape, x0, b0, u)
    base = _settle(run, p, _chain(run, p, bounds=True, skip=True,
                                  overrides={p.label: lambda value, bound: (x0, b0)}), seen)
    edited = _settle(run, p, _chain(run, p, bounds=True, skip=True,
                                    overrides={p.label: lambda value, bound: (requested,
                                                                              spread)}), seen)
    out = _found(base, edited, seen, shape)
    if emulate:
        out.update(_emulate(run, p, edit, shared))
    reason = _flip_reason(p, base, edited)
    if reason is not None:
        out["linear_reason"] = reason
        return out
    if not linear:
        return out
    import torch.autograd.forward_ad as fwad

    with torch.inference_mode(False), fwad.dual_level():
        point = x0.clone()
        dual = _chain(run, p, bounds=False, skip=True, tokens=base["tokens"],
                      overrides={p.label: lambda value, bound: (fwad.make_dual(point, delta),
                                                                None)})
        primal, tangent = fwad.unpack_dual(_consumer_value(p, dual[-1])[0])
        out["linear"] = (torch.zeros_like(primal) if tangent is None else tangent).detach().clone()
    return out


# --------------------------------------------------------------------------- measurement




# --------------------------------------------------------------------------- report


def _operands(run: Any, models: list[RowModel], seen: dict[str, dict[str, Any]]) -> None:
    """Add the address, digest and shape of every captured operand of ``models`` to ``seen``
    (the first chain to read an address names it)."""
    from mdb.engine.ports import tensor_digest

    for model in models:
        tensors = {**{f"t{model.row}.{n}": t for n, t in model.captured.items()},
                   **{f"{n}[row=0:{model.row}]": t for n, t in model.cache_reads.items()}}
        for address, tensor in tensors.items():
            seen.setdefault(address, {"address": address,
                                      "sha256": tensor_digest(tensor.contiguous()),
                                      "shape": list(tensor.shape)})


__all__ = ["WHATIF"]
