"""Sealed forecasts of native values at the cursor, verified after the native step.

A forecast is computed only from values that exist at the cursor of an ``engine.run.Run``: the
ports at or before the cursor (``Run.read``), the key/value cache rows of earlier tokens
(``Run.read_cache``) and the weights. ``RowModel`` evaluates the port program's identities
(``finite``: P01 lookup and adds, P02 RMS, P04 affine reads and RoPE, P05 scores and softmax,
P10 SwiGLU, P19 readout) in float64 from those values, one stop of the token row at a time;
nothing native runs for the target. The prediction is ``derived-exact`` (exact real arithmetic
on captured operands) and carries a per-element rounding ``bound``: how far the native value can
sit from it under stated premises (round to nearest, the matmul accumulation precision of
``accumulation.accumulation`` (float32 unless the run's numeric scope allows CUDA reduced-precision
reductions, when a matmul bound is refused past ``n u >= 1``), float32 library functions within ``LIBRARY_ULPS`` ulp, no overflow or underflow). The bound of a
stop whose operands are themselves predictions propagates the operands' bounds through the
identity (linear maps exactly, SiLU by its Lipschitz constant, RMS and softmax by their exact
range over the operand box), so a forecast several stops ahead keeps a bound.

``EmulatedRowModel`` evaluates the same chain with the run's dtype rounding at every point where
eager HF rounds, each step with the backend's own kernels: a second prediction, of the native
bits (``derived-exact`` under ``EMULATION_PREMISE``). ``verify`` decides on it: the exact
chain can sit tens of spacings from native where rounded attention scores tie, and that
``rounding_effect`` (native - exact) is reported beside the verdict, not hidden in a floor.

``seal`` stores a sealed record (``mdb.core.records``, kind ``forecast``, no arrays: the
prediction is reached by an occurrence pointer and its digest) in the run's ledger. ``verify``
compares every open forecast whose target the cursor has passed with the native value, proves
order (the sealing stop precedes the target, and the session's receipts after sealing lead from
the sealed cut to the current one) and reports an edit staged or committed after sealing instead
of counting it as a failure. A forecast whose target was never reached stays open.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mdb.core.bounded import MAX_ITEMS, bound_list, load_json, put_json
from mdb.core.kinds import FORECAST, procedure
from mdb.core.pointers import occurrence_pointer, seal_digest
from mdb.core.records import num, seal_record

from ..numerics import verdict as _verdict
from ..numerics.accumulation import bound_state
from ..numerics.labels import BOUND, EXACT
from .consumers import Margin, Refusal, run_session_id
from .rowmodel import (
    EMULATION_PREMISE,
    EMULATION_PREMISES,
    LIBRARY_ULPS,
    NO_IDENTITY,
    NOT_INFORMATIVE,
    EmulatedRowModel,
    RowModel,
    _split,
    _torch,
)

SCHEMA = "mdb-forecast-v1"


# (function, proof) of the identity that computes each port from its producers
IDENTITY = {
    "h": ("copy", "P01"), "a": ("rms_norm", "P02"), "q": ("affine", "P04"),
    "k": ("affine", "P04"), "v": ("affine", "P04"), "qn": ("rms_norm", "P02"),
    "kn": ("rms_norm", "P02"), "qr": ("rope_rotate", "P04"), "kr": ("rope_rotate", "P04"),
    "s": ("scores", "P05"), "p": ("softmax", "P05"), "A": ("transport", "P01"),
    "o": ("head_write", "P01"), "r": ("residual_add", "P01"), "n": ("rms_norm", "P02"),
    "g": ("affine", "P10"), "u": ("affine", "P10"), "sg": ("swiglu_gate", "P10"),
    "f": ("swiglu_product", "P10"), "m": ("affine", "P10"), "h_out": ("residual_add", "P01"),
    "emb": ("embedding_lookup", "P01"), "fn": ("rms_norm", "P02"),
    "logits": ("readout_logits", "P19"), "sample": ("argmax", None),
}
GLOBAL_OPERATORS = {
    "emb": "emb = embed(token)", "fn": "fn = final_norm(h_out of the last layer)",
    "logits": "logits = lm_head(fn)", "sample": "sample = argmax(logits) (greedy)",
}



# --------------------------------------------------------------------------- ledger


@dataclass
class Forecast:
    """One sealed forecast and the in-process tensors its record points at."""

    id: int
    record: dict[str, Any]
    label: str
    margin: Margin | None
    key: tuple[int, int]
    predicted: Any
    bound: Any
    edits: frozenset
    status: str = "open"
    verdict: dict[str, Any] | None = field(default=None)
    chain: list = field(default_factory=list)   # the full identity chain (the record keeps a summary)
    emulated: Any = None   # the emulated prediction (EmulatedRowModel): what verify decides on
    included: frozenset = frozenset()   # staged port edits the chains apply (staged="include")


_LEDGERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def ledger(run: Any) -> dict[int, Forecast]:
    """The forecasts sealed on ``run`` in this process, by id."""
    if run not in _LEDGERS:
        _LEDGERS[run] = {}
    return _LEDGERS[run]


def _labelled_edits(run: Any) -> list[dict[str, Any]]:
    """Every edit present at sealing: committed ones and the staged ones of the pending layer."""
    out = [{"row": int(e["row"]), "layer": int(e["layer"]), "port": e["port"], "op": e["op"]}
           for e in run.committed_edits()]
    row = run.parse(run.where)[0]
    for edit in run.staged_info():
        out.append({"row": row, "layer": int(edit["layer"]), "port": edit["port"],
                    "op": edit["op"]})
    out += [{"row": int(e["row"]), "layer": int(e["cell"]["layer"]), "port": e["port"],
             "op": e["op"]} for e in run.committed_cells()]
    out += [{"row": row, "layer": int(e["cell"]["layer"]), "port": e["port"], "op": e["op"]}
            for e in run.staged_cells()]
    return out


def _staged_between(run: Any, row: int, low: tuple[int, int], high: tuple[int, int]) -> list[str]:
    """Staged edits at ports strictly after ``low`` and at or before ``high``."""
    found = []
    for edit in run.staged_info():
        port = run.program.spec(edit["port"]).name
        key = run.parse(f"t{row}.L{edit['layer']}.{port}")
        realised = run.parse(f"t{row}.L{edit['layer']}.o") if port == "r" else key
        if low < min(key, realised) <= high:
            found.append(f"t{row}.L{edit['layer']}.{port}")
    return found


STAGED_MODES = ("refuse", "include")
STAGED_RULE = {
    "refuse": "a staged port edit between the cursor and the target refuses the seal; staged "
              "cache-cell edits are in the operands (the cache reads see them)",
    "include": "the staged port edits of the pending layer are applied where the chain computes "
               "their stop (exact: the real-number edit with the bound of its native write; "
               "emulated: the engine's own PortEdit on the dtype value); staged cache-cell edits "
               "are in the operands (the cache reads see them)",
}


def _staged_edits(run: Any, row: int) -> tuple[dict[str, Any], dict[str, Any], list[dict]]:
    """``(exact, emulated, manifests)``: the ``RowModel.edits`` functions of the staged port
    edits of the pending layer (``propagate``'s edit functions) and their manifests."""
    from mdb.engine.ports import PortEdit

    from .propagate import _edit_function

    layer = run.status()["pending_layer"]
    if layer is None:
        return {}, {}, []
    tensors = run.edit_tensors()
    stops: dict[str, list[Any]] = {}
    manifests = []
    for manifest in run.edits:
        described = manifest["value"]
        value = (described["value"] if described["kind"] == "scalar"
                 else tensors[described["sha256"]])
        mask = tensors[manifest["mask_sha256"]] if manifest.get("mask_sha256") else None
        port = run.program.spec(manifest["port"]).name
        stops.setdefault(f"L{layer}.{port}", []).append(
            PortEdit(port, value, manifest["op"], mask=mask))
        manifests.append({"address": f"t{row}.L{layer}.{port}", "row": row, "layer": int(layer),
                          "port": manifest["port"], "op": manifest["op"],
                          "value": _value_view(described),
                          "mask_sha256": manifest.get("mask_sha256"),
                          "selection": manifest.get("selection")})
    exact = {label: _edit_function(run, f"t{row}.{label}", label, edits, "exact")
             for label, edits in stops.items()}
    emulated = {label: _edit_function(run, f"t{row}.{label}", label, edits, "emulated")
                for label, edits in stops.items()}
    return exact, emulated, manifests


def _value_view(described: dict[str, Any]) -> dict[str, Any]:
    """An edit's value descriptor with its scalar as a labelled number (``supplied``)."""
    if described["kind"] == "scalar":
        return {"kind": "scalar", "value": num(float(described["value"]), "supplied")}
    return {k: described[k] for k in ("kind", "sha256", "shape", "dtype") if k in described}


def _staged_view(run: Any, mode: str, ports: list[dict[str, Any]]) -> dict[str, Any]:
    """The sealed ``staged`` block: the mode, the staged edits the chain includes (port edits in
    ``include`` mode; cache cells always, through the cache reads) and their digest."""
    row = run.parse(run.where)[0]
    cells = [{"address": c["port"], "row": row, "layer": int(c["cell"]["layer"]),
              "port": c["port"], "op": c["op"], "value": _value_view(c["value"]),
              "rows": list(c["cell"]["rows"]), "kv": c["cell"]["kv"], "d": c["cell"]["d"],
              "timing": c["cell"]["timing"]}
             for c in run.cells]
    included = {"ports": ports, "cells": cells}
    return {"mode": mode, "rule": STAGED_RULE[mode], "included": included,
            "count": len(ports) + len(cells), "sha256": seal_digest(included)}


def _resolve_target(run: Any, target: str | Margin | None) -> tuple[str, Margin | None,
                                                                 tuple[int, int]]:
    here = run.parse(run.where)
    row = here[0]
    if isinstance(target, Margin):
        if target.row != row:
            raise Refusal(f"forecasts stay in the cursor's row t{row}; {target.text} is not")
        vocab = int(run.adapter.model.config.vocab_size)
        if not (0 <= target.a < vocab and 0 <= target.b < vocab) or target.a == target.b:
            raise Refusal(f"M[a,b] needs two different token ids in 0..{vocab - 1}")
        return "logits", target, run.parse(f"t{row}.logits")
    if target is None:
        stops = run.stops()
        index = here[1] + 1
        if index >= len(stops):
            raise Refusal(f"the next stop t{row + 1}.start is the token list of the next row: "
                          + NO_IDENTITY["start"])
        key = (row, index)
    else:
        key = run.parse(target)
    if key[0] != row:
        raise Refusal(f"forecasts stay in the cursor's row t{row}; t{key[0]} is another row")
    return run.stops()[key[1]], None, key


def refuse_held(run: Any) -> None:
    """Measured on a tiny qwen2 in fp32: the forecast chains reason from the
    committed edits, not from the edits active holds will stage ahead of the cursor, so a
    whatif under ``t@last.L>0.p`` held predicted the free continuation bit for bit (-8.6021e-05)
    while the held native change was -8.4773e-05. Until holds are part of the edit plan, a
    forecast on a run with active holds is refused (``run.release()`` first, or measure the
    held arm with ``Branches``)."""
    holds = getattr(run, "holds", None)
    if holds:
        names = ", ".join(h["name"] for h in holds)
        raise Refusal(f"the run has active holds ({names}); forecasts do not model the edits "
                      "a hold stages ahead of the cursor, so the prediction would be the free "
                      "continuation's. Release them (run.release()) or measure the held arm "
                      "with Branches")


def seal(run: Any, target: str | Margin | None = None, *, store: Any = None,
         staged: str = "refuse") -> dict[str, Any]:
    """Predict ``target`` (default: the next stop) from values at the cursor and seal it.

    ``staged``: ``"refuse"`` (default) refuses while a staged port edit sits between the
    cursor and the target; ``"include"`` applies the staged port edits of the pending layer in
    both chains where they compute the edited stop, so a forecast sealed before the edited
    layer computes covers the edit's own layer (a repair forecast, not an engine-fidelity check
    sealed after the edit). Staged cache-cell edits are in the operands in either mode (the
    chain's cache reads see them, ``Run.read_cache(staged=True)``). The record's
    ``staged`` block names the mode, every staged edit the chain includes and their sha256;
    ``verify`` then decides a target that an included edit wrote instead of reporting it
    ``edited``.

    The record keeps a bounded summary of the identity chain (``method.summary``); the full
    chain is stored as a JSON blob in ``store`` (a project ``LocalStore``) and the record points
    at it (``method.chain_pointer``, a tensor pointer to the uint8 bytes). Without a store the
    pointer is absent with its reason and the full chain stays on the ledger entry.

    Returns the forecast view (``id``, ``target``, ``method``, ``predicted``, ``bound``,
    ``record``); raises ``Refusal`` when the target is already computed (at or before the cursor,
    or past it by the native call: ``Run.status()["computed_past_cursor"]``), lies in another
    row, has no identity, or a staged edit sits between the cursor and the target.
    """
    refuse_held(run)
    here = run.parse(run.where)
    row = here[0]
    label, margin, key = _resolve_target(run, target)
    address = margin.text if margin is not None else f"t{row}.{label}"
    if label in NO_IDENTITY:
        raise Refusal(f"{address}: {NO_IDENTITY[label]}")
    if key <= here:
        raise Refusal(f"{address} is already computed at the cursor {run.where}: a forecast "
                      "must be sealed before the native value exists")
    status = run.status()
    if status["pending_layer"] is not None and label.startswith(f"L{status['pending_layer']}."):
        port = label.split(".", 1)[1]
        if port in status["computed_past_cursor"]:
            raise Refusal(f"{address} was already computed by the native call at {run.where} "
                          "(computed_past_cursor); seal before that call")
    if staged not in STAGED_MODES:
        raise ValueError(f"staged must be one of {STAGED_MODES}")
    between = _staged_between(run, row, here, key)
    exact_edits: dict[str, Any] = {}
    emulated_edits: dict[str, Any] = {}
    ports: list[dict[str, Any]] = []
    if between and staged == "refuse":
        raise Refusal(f"staged edit(s) at {', '.join(between)} rewrite an operand between the "
                      "cursor and the target; seal with staged='include' to forecast through "
                      "them, or use whatif to predict an edit's effect")
    if staged == "include":
        exact_edits, emulated_edits, ports = _staged_edits(run, row)
        if label.endswith(".o") and f"{label[:-2]}.r" in exact_edits:
            raise Refusal(f"{address} is the realisation of a staged r edit (o' = op(h + o) - h); "
                          "forecast the r port or a later stop")

    known = _known(run, row, here)
    model = RowModel(run, row, known, edits=exact_edits)
    value = model.get(label)
    bound = model.bound(label)
    if margin is not None:
        value = value[margin.a] - value[margin.b]
        bound = None if bound is None else bound[margin.a] + bound[margin.b]
    emulator = EmulatedRowModel(run, row, known, edits=emulated_edits)
    emulated = _target(emulator, label, margin)
    checkpoint = run.checkpoint()
    entries = ledger(run)
    number = max(entries, default=0) + 1
    chain = _chain(run, model, row)
    summary, chain_pointer = _store_chain(chain, store)
    body = _body(run, model, label, margin, address, key, here, value, bound, checkpoint,
                 status, summary)
    body["emulated"] = _emulated_view(emulated, label, margin, emulator,
                                      _rounding_origin(model, emulator, row, run.adapter.dtype))
    body["digests"] = {"exact": _digest(value), "emulated": _digest(emulated)}
    staged_view = _staged_view(run, staged, ports)
    if staged == "include" or staged_view["count"]:   # absent otherwise: legacy record bytes
        body["staged"] = staged_view
    body["procedure"] = procedure(run)        # the prefill split the operands come from
    pointers = [] if chain_pointer is None else [chain_pointer]
    body["operands"], operands_summary = bound_list(
        body["operands"], MAX_ITEMS, store=store, run=run,
        keep=f"the first {MAX_ITEMS} in capture order (a row's ports, then its cache reads)")
    if operands_summary is not None:       # the operand list grows with the layers too
        tensor = operands_summary["pointer"].pop("tensor", None)
        pointers += [] if tensor is None else [tensor]
        body["operands_summary"] = operands_summary
    if margin is None and label != "sample":
        from mdb.engine.ports import tensor_digest

        pointers.append(occurrence_pointer(
            f"t{row}.{label}", program="forecast", shape=list(value.shape), dtype="float64",
            sha256=tensor_digest(value.contiguous()), cut=checkpoint["cut"], authority=EXACT,
            ports=run.program.names))
    record = seal_record(session_id=run_session_id(run), kind="forecast",
                         model_identity=run.adapter.model_identity,
                         execution=dict(run.adapter.execution), authority=EXACT, body=body,
                         pointers=pointers, run=run)
    # the row model is dropped on return: the entry owns these tensors, no copy needed
    entry = Forecast(number, record, label, margin, key, value.detach(),
                     None if bound is None else bound.detach(),
                     frozenset(_edit_key(e) for e in body["edits_at_seal"]), chain=chain,
                     emulated=emulated.detach(),
                     included=frozenset(_edit_key(e) for e in ports))
    entries[number] = entry
    return view(entry)


def _known(run: Any, row: int, here: tuple[int, int]) -> Callable[[str], Any]:
    """The operands of a forecast sealed at ``here``: the native stops of ``row`` at or before
    it (None for later stops and the token list)."""

    def known(name: str) -> Any:
        if name == "start" or run.parse(f"t{row}.{name}") > here:
            return None
        return run.read(f"t{row}.{name}")

    return known


def _target(model: RowModel, label: str, margin: Margin | None) -> Any:
    value = model.get(label)
    return value if margin is None else value[margin.a] - value[margin.b]


def _digest(value: Any) -> str:
    """sha256 of a prediction as float64 (vector, margin scalar or token id alike)."""
    from mdb.engine.ports import tensor_digest

    torch = _torch()
    return tensor_digest(torch.as_tensor(value, dtype=torch.float64).reshape(-1).contiguous())


def _emulated_view(value: Any, label: str, margin: Margin | None, model: EmulatedRowModel,
                   origin: dict[str, Any]) -> dict[str, Any]:
    """The second sealed prediction: the emulated chain (``derived-exact`` under its premise)."""
    out: dict[str, Any] = {"authority": EXACT, "premise": EMULATION_PREMISE,
                           "premises": list(EMULATION_PREMISES), "sums": model.sums,
                           "sha256": _digest(value)}
    if margin is not None:
        out["margin"] = num(float(value), EXACT, proof="P19")
    elif label == "sample":
        out["token"] = int(value)
    else:
        out.update(shape=list(value.shape), **_summary(value, EXACT))
    out["rounding_origin"] = origin
    return out


def _rounding_origin(model: RowModel, emulator: EmulatedRowModel, row: int,
                     dtype: Any) -> dict[str, Any]:
    """The first stop of the chain where the exact and the emulated values part by more than one
    spacing of the dtype at the stop's magnitude (scores and softmax: the head, and the score
    magnitude and spacing that rounding acts on). Sealed with the forecast: where the rounding
    effect ``native - exact`` is born, before the native value exists."""
    for name in emulator.computed:
        if name == "sample" or name not in model.values:
            continue
        exact, emulated = model.values[name], emulator.values[name]
        size = float(emulated.abs().max())
        step = _verdict.spacing(size, dtype)
        gap = (exact - emulated).abs()
        parts = float(gap.max()) / step
        if parts <= 1.0:
            continue
        out: dict[str, Any] = {"state": "found", "stop": f"t{row}.{name}",
                               "spacings": num(parts, EXACT), "magnitude": num(size, EXACT),
                               "spacing": num(step, EXACT)}
        port = name.rsplit(".", 1)[-1]
        if port in ("s", "p"):
            head = int(gap.reshape(gap.shape[0], -1).max(-1).values.argmax())
            scores = emulator.values.get(name[:-1] + "s", emulated) if port == "p" else emulated
            score = float(scores[head].abs().max())
            score_step = _verdict.spacing(score, dtype)
            out.update(head=head, score_magnitude=num(score, EXACT),
                       score_spacing=num(score_step, EXACT))
            out["text"] = (f"t{row}.{name}[h{head}]: score spacing {score_step:g} at |s| "
                           f"{score:.3g}; exact and emulated part by {parts:.3g} spacings")
        else:
            out["text"] = (f"t{row}.{name}: exact and emulated part by {parts:.3g} spacings at "
                           f"|x| {size:.3g}")
        return out
    return {"state": "none", "text": "exact and emulated agree within one spacing at every "
                                     "stop of the chain"}


def _edit_key(edit: dict[str, Any]) -> tuple[int, int, str, str]:
    return int(edit["row"]), int(edit["layer"]), str(edit["port"]), str(edit["op"])


def _operator(program: Any, label: str) -> tuple[str, list[str]]:
    if label in GLOBAL_OPERATORS:
        return GLOBAL_OPERATORS[label], []
    spec = program.spec(_split(label)[1])
    return spec.operator, list(spec.proofs)


def _summary(value: Any, authority: str) -> dict[str, Any]:
    flat = value.reshape(-1)
    return {"max_abs": num(float(flat.abs().max()), authority),
            "norm": num(float(flat.norm()), authority)}


def _chain(run: Any, model: RowModel, row: int) -> list[dict[str, Any]]:
    """The identities the row model evaluated, in order (can be hundreds on a real model)."""
    chain = []
    for name in model.computed:
        operator, proofs = _operator(run.program, name)
        function, proof = IDENTITY[name.split(".", 1)[-1]]
        chain.append({"stop": f"t{row}.{name}", "operator": operator, "proofs": proofs,
                      "identity": function, "proof": proof})
    return chain


EDGE_STEPS = 3          # identities kept at each end of the chain in the record summary
MAX_LAYER_COUNTS = 64   # per-layer totals are listed only up to the record's sequence bound


def _store_chain(chain: list[dict[str, Any]], store: Any) -> tuple[dict[str, Any], Any]:
    """``(summary, tensor pointer or None)``: the bounded summary the record holds (count, proof
    use, first and last identities, per-layer totals) and, with a store, the pointer to the full
    chain blob (JSON bytes as a uint8 tensor)."""
    proofs: dict[str, int] = {}
    for step in chain:
        for proof in {step["proof"], *step["proofs"]} - {None}:
            proofs[proof] = proofs.get(proof, 0) + 1
    layers: dict[int, int] = {}
    for step in chain:
        port = step["stop"].split(".", 1)[1]
        if port in GLOBAL_OPERATORS:
            continue
        layer = _split(port)[0]
        layers[layer] = layers.get(layer, 0) + 1
    summary: dict[str, Any] = {
        "count": len(chain),
        "proof_counts": [{"proof": k, "count": v} for k, v in sorted(proofs.items())],
        "first": chain[:EDGE_STEPS], "last": chain[-EDGE_STEPS:],
        "global_steps": {"count": sum(1 for s in chain
                                      if s["stop"].split(".", 1)[1] in GLOBAL_OPERATORS)}}
    if layers and len(layers) <= MAX_LAYER_COUNTS:
        summary["layer_counts"] = [{"layer": i, "count": layers.get(i, 0)}
                                   for i in range(max(layers) + 1)]
    held = put_json(chain, store=store, absent_reason=(
        "no project store: the full chain is held in memory on the forecast entry "
        "(Forecast.chain), not stored"))
    summary["chain_sha256"] = held["sha256"]
    if held["state"] != "stored":
        summary["chain_pointer"] = {"state": "absent", "reason": held["reason"]}
        return summary, None
    summary["chain_pointer"] = {"state": "stored", "ref": held["ref"], "bytes": held["bytes"]}
    return summary, held["tensor"]


def load_chain(record: dict[str, Any], store: Any) -> list[dict[str, Any]]:
    """The full identity chain a forecast record points at, from ``store``; checked against the
    record's ``chain_sha256`` (``Unresolved`` or a refusal when absent or changed)."""
    summary = record["body"]["method"]["summary"]
    if summary["chain_pointer"]["state"] != "stored":
        raise Refusal("the record holds no chain pointer: " + summary["chain_pointer"]["reason"])
    pointer = next(p for p in record["pointers"] if p.get("kind") == "tensor"
                   and p["ref"] == summary["chain_pointer"]["ref"])
    try:
        return load_json({"state": "stored", "sha256": summary["chain_sha256"]}, store=store,
                         tensor=pointer)
    except ValueError:
        raise Refusal("the stored chain differs from the record's chain_sha256") from None


def _body(run, model, label, margin, address, key, here, value, bound, checkpoint,
          status, summary) -> dict[str, Any]:
    from mdb.engine.ports import tensor_digest

    row = here[0]
    operands = [{"address": f"t{row}.{name}", "sha256": tensor_digest(tensor.contiguous()),
                 "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}
                for name, tensor in model.captured.items()]
    operands += [{"address": f"{name}[row=0:{row}]" if row else name,
                  "sha256": tensor_digest(tensor.contiguous()), "shape": list(tensor.shape),
                  "dtype": str(tensor.dtype).removeprefix("torch.")}
                 for name, tensor in model.cache_reads.items()]
    if margin is not None:
        predicted: dict[str, Any] = {"value": num(float(value), EXACT, proof="P19"), "shape": []}
    elif label == "sample":
        predicted = {"token": int(value), "shape": []}
    else:
        predicted = {"shape": list(value.shape), "dtype": "float64",
                     "sha256": tensor_digest(value.contiguous()), **_summary(value, EXACT)}
    bound_view = bound_view_of(model, label, bound, run.adapter.dtype, value)
    return {
        "schema": SCHEMA,
        "target": {"address": address, "stop": f"t{row}.{label}", "row": key[0],
                   "index": key[1],
                   "kind": "margin" if margin is not None else "token" if label == "sample"
                   else "value",
                   **({"indices": [margin.a, margin.b]} if margin is not None else {})},
        "sealed_at": {"where": run.where, "cut": checkpoint["cut"], "row": here[0],
                      "index": here[1], "transition": int(checkpoint["transitions"]),
                      "receipts": {"count": len(run.session.receipts),
                                   "last": (run.session.receipts[-1].fingerprint
                                            if run.session.receipts else None)},
                      "lookahead": status["lookahead"],
                      "computed_past_cursor": list(status["computed_past_cursor"])},
        "method": {"authority": EXACT, "summary": summary,
                   "rule": "identities of the port program on values that exist at the cursor; "
                           "no native call for the target"},
        "operands": operands,
        "predicted": predicted,
        "bound": bound_view,
        "edits_at_seal": _labelled_edits(run),
    }


BOUND_ROLE = ("information: the worst-case interval (every rounding error aligned) beside the "
              "prediction; it never decides a verdict or a result's state")


def consumer_note(worst: float, size: float, stage: str,
                  wide: dict[str, str] | None) -> dict[str, Any] | None:
    """Whether the worst-case bound at the consumer says anything: None when it is finite and
    smaller than ``|value|`` (``size``; zero bound always informative), else ``{stage, text,
    value}``: the note names the first wide stage of the chain (``wide``, with its numbers) and
    the consumer bound beside ``|value|``, so the reader sees the size. ``value`` is the number
    (kept in the record as ``bound_value``, never printed as a confirmation)."""
    if not math.isfinite(worst) or worst == 0.0 or worst < size:
        return None
    if wide is None:
        text = (f"{NOT_INFORMATIVE} {stage} (consumer bound {worst:.3g} >= |value| {size:.3g}; "
                "no earlier stage was wide)")
        return {"stage": stage, "text": text, "value": worst}
    first = wide["stage"]
    text = (f"{NOT_INFORMATIVE} {first} ({wide['cause']}); at the consumer {stage} the bound is "
            f"{worst:.3g} >= |value| {size:.3g}")
    return {"stage": first, "text": text, "value": worst}


def bound_view_of(model: RowModel, label: str, bound: Any, dtype: Any,
                  value: Any = None) -> dict[str, Any]:
    """The sealed ``bound`` sub-dict of a forecast: the worst-case interval with its
    premises; or, where it stopped being informative, the stop and the cause with its numbers
    (``informative: False``, no state: an uninformative worst case is information, not an
    unresolved result); or the refused premise; else unresolved with the reason. Always marked
    ``information`` (``ops.registry.has_unresolved`` does not count it)."""
    if bound is None:
        reason = model.unbounded.get(label, "no rounding bound for this step")
        if model.broken is not None and bound_state(reason) != "refused":
            return {"informative": False, "from": model.broken["stage"],
                    "cause": model.broken["cause"], "note": model.broken["text"],
                    "information": True, "role": BOUND_ROLE}
        return {"state": bound_state(reason), "reason": reason, "information": True,
                "role": BOUND_ROLE}
    worst = float(bound.reshape(-1).max())
    size = float(value.abs().max()) if value is not None and value.numel() else math.inf
    premises = sorted(model.premises | {
        "round to nearest; underflow bounded absolutely where stated, no overflow",
        f"float32 library functions within {LIBRARY_ULPS} ulp",
        f"model dtype {str(dtype).removeprefix('torch.')}"})
    note = consumer_note(worst, size, f"t{model.row}.{label}", model.wide)
    if note is not None:     # finite, at least |value|: the note, the number kept
        return {"informative": False, "from": note["stage"], "note": note["text"],
                "bound_value": num(worst, BOUND), "information": True, "role": BOUND_ROLE,
                "premises": premises}
    return {"max": num(worst, BOUND), "elementwise": True,
            "information": True, "role": BOUND_ROLE, "premises": premises}


def view(entry: Forecast) -> dict[str, Any]:
    """The bounded JSON of one forecast: its id, record digest and sealed body."""
    body = entry.record["body"]
    out = {"id": entry.id, "record": entry.record["id"], "target": body["target"]["address"],
           "status": entry.status, "sealed_at": body["sealed_at"]["where"],
           "method": entry.chain[:MAX_ITEMS], "method_summary": body["method"]["summary"],
           "predicted": body["predicted"],
           "emulated": body.get("emulated"),
           "bound": body["bound"]}
    if len(entry.chain) > MAX_ITEMS:       # the view obeys the record bound too
        out["method_listed"] = {
            "count": len(entry.chain), "listed": MAX_ITEMS,
            "keep": f"the first {MAX_ITEMS} identities; all of them are in Forecast.chain and "
                    "(with a project) behind method_summary.chain_pointer (load_chain)"}
    if entry.verdict is not None:
        out["verdict"] = entry.verdict
    return out



_session_id = run_session_id  # old private name, kept for one commit


__all__ = ["FORECAST", "IDENTITY", "bound_view_of", "ledger", "seal", "view"]
