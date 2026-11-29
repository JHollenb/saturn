"""Row captures: the ports of one token row, held for the explain identities.

``capture_row`` captures a row from a model and prompt, ``captures_from_run`` from a debugger
run at its cursor (with what each port's value is: native, edited, supplied), and
``RowCapture`` holds the ports, the final norm's input and the logits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..numerics.labels import EXACT, MEASURED

_RUN_STOPS = ("logits", "sample")
# Edits at these ports change the residual stream at a layer boundary; explain_margin books them as
# their own listed terms ``L{l}.edit_{port}`` instead of letting them fall into rounding.
_BOUNDARY_EDIT_PORTS = ("h", "h_out")


@dataclass
class RowCapture:
    """All ports of one pending-token row, with the operands the identities need.

    ``ports[l][name]`` is the native capture at layer ``l`` (shapes as in ``engine.ports``);
    ``keys``/``values`` are the per-layer caches after the row (``(1, H_KV, T, d_h)``, keys
    post-RoPE); ``normed`` is the native final-norm output and ``logits`` the native logits.
    ``edits`` maps layer -> edit manifests realised in THIS row (``edits_this_row`` is the same
    data keyed ``(row, layer)``); ``edits_history`` maps ``(row, layer)`` of an EARLIER row ->
    manifests (they reach this row only through the cache). ``originals[l]`` holds the pre-edit
    capture of each edited port of layer ``l`` (the engine's ``controller.originals``); it is
    what lets ``explain_margin`` book an ``h``/``h_out`` edit as its own term.
    ``originals_missing`` lists ``(layer, port)`` of this-row ``h``/``h_out`` edits whose pre-edit
    value was not retained (``captures_from_run`` without ``recompute_originals``);
    ``originals_source`` says where each held original came from.

    ``infos[l][port]`` is ``Run.read_info`` of that value when the capture came from a ``Run``
    (``captures_from_run``); a ``capture_row`` capture leaves it empty and ``_info`` summarises
    the same fields from ``edits`` (the manifests) and ``realisations[l]`` (the controller's
    realisation record of layer ``l``).
    """

    family: str
    tokens: tuple[int, ...]
    position: int
    ports: list[dict[str, Any]]
    keys: list[Any]
    values: list[Any]
    normed: Any
    logits: Any
    adapter: Any
    edits: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    originals: list[dict[str, Any]] = field(default_factory=list)
    edits_history: dict[tuple[int, int], list[dict[str, Any]]] = field(default_factory=dict)
    originals_missing: list[tuple[int, str]] = field(default_factory=list)
    originals_source: dict[tuple[int, str], str] = field(default_factory=dict)
    infos: list[dict[str, dict[str, Any]]] = field(default_factory=list)
    realisations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def edits_this_row(self) -> dict[tuple[int, int], list[dict[str, Any]]]:
        return {(self.position, layer): v for layer, v in self.edits.items()}


def capture_row(adapter: Any, tokens: Sequence[int], *,
                edits: Mapping[int, Sequence[Any]] | None = None) -> RowCapture:
    """Run the pending row of ``tokens`` once through every layer with an all-port controller.

    ``edits`` maps a layer to ``engine.ports.PortEdit`` objects committed at that layer. Prefix
    rows come from the adapter's native prefill.
    """
    from mdb.engine.ports import PortController, program_for

    program = program_for(adapter)
    edits = dict(edits or {})
    session = adapter.session(list(tokens))
    session.continue_()
    ports, checks, manifests, originals, sources, realisations = [], [], {}, [], {}, []
    for layer in range(adapter.layers):
        controller = PortController(program, layer, edits=tuple(edits.get(layer, ())))
        session.continue_(1, ports=controller)
        ports.append(dict(controller.captures))
        checks.append(dict(controller.checks))
        realisations.append(dict(getattr(controller, "realisation", None) or {}))
        originals.append({k: v.clone() for k, v in controller.originals.items()})
        for key in controller.originals:
            if key in _BOUNDARY_EDIT_PORTS:
                sources[(layer, key)] = "controller.originals"
        if edits.get(layer):
            manifests[layer] = [edit.manifest() for edit in edits[layer]]
    payload = session.capture(retain=False).payload
    keys = [k.clone() for k in payload["keys"]]
    values = [v.clone() for v in payload["values"]]
    session.continue_()
    normed = session.read("hidden")
    session.continue_()
    logits = session.read("logits")
    return RowCapture(program.family, tuple(int(t) for t in tokens), len(tokens) - 1, ports, keys,
                      values, normed, logits, adapter, manifests, checks, originals, {}, [], sources,
                      [], realisations)


def captures_from_run(run: Any, *, recompute_originals: bool = False) -> RowCapture:
    """Read a ``RowCapture`` from an ``engine.run.Run`` whose cursor is at ``logits``/``sample``.

    Every layer port is read through ``Run.read`` (which replays the row's committed edits); the
    key/value caches through ``Run.read_cache``. Edits come from ``Run.committed_edits()``, keyed
    by ``(row, layer)``: those of the explained row go to ``edits`` (layer -> records), those of
    earlier rows to ``edits_history``.

    The pre-edit value of an ``h``/``h_out`` edit of the explained row is not retained for a
    committed layer. With ``recompute_originals=True`` it is rebuilt: ``h`` through
    ``Run.original(target, recompute=True)`` (a re-probe that leaves the run unchanged);
    ``h_out`` (which ``Run.original`` does not return) as the native add ``r + m`` of the
    captured ``r`` and ``m`` (the add the layer performed before the edit). Without it the edits
    land in ``originals_missing`` and ``explain_margin`` reports their terms ``unresolved``.
    With it, the pre-edit native value of every other port an edit or realisation wrote is also
    rebuilt (``Run.original(..., recompute=True)``) for ``explain_port``'s ``original`` field.
    ``Run.read_info`` of every port of the row is kept in ``RowCapture.infos``.
    """
    where = run.where
    row_text, label = where.split(".", 1)
    if label not in _RUN_STOPS:
        raise ValueError(f"explain needs the cursor at t<row>.logits or .sample, not {where}")
    row = int(row_text[1:])
    program = run.program
    layers = run.adapter.layers
    ports = [{name: run.read(f"t{row}.L{layer}.{name}") for name in program.names}
             for layer in range(layers)]
    tokens = tuple(int(t) for t in run.session.read("tokens")[0].tolist())
    edits: dict[int, list[dict[str, Any]]] = {}
    history: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for record in run.committed_edits():
        if int(record["row"]) != row:
            history.setdefault((int(record["row"]), int(record["layer"])), []).append(record)
        else:
            edits.setdefault(int(record["layer"]), []).append(record)
    infos = [{name: run.read_info(f"t{row}.L{layer}.{name}") for name in program.names}
             for layer in range(layers)]
    originals: list[dict[str, Any]] = [{} for _ in range(layers)]
    missing: list[tuple[int, str]] = []
    source: dict[tuple[int, str], str] = {}
    for layer, records in sorted(edits.items()):
        for port in sorted({program.spec(r["port"]).name for r in records}
                           & set(_BOUNDARY_EDIT_PORTS)):
            value = None
            if recompute_originals and port == "h":
                value = run.original(f"t{row}.L{layer}.h", recompute=True)
                source[(layer, port)] = "Run.original(recompute=True)"
            elif recompute_originals:
                value = ports[layer]["r"] + ports[layer]["m"]
                source[(layer, port)] = "native add r + m of the captured r and m"
            if value is None:
                source.pop((layer, port), None)
                missing.append((layer, port))
            else:
                originals[layer][port] = value.clone()
    if recompute_originals:
        # pre-edit native value of every other port an edit or realisation wrote (explain_port)
        for layer in range(layers):
            for name, info in infos[layer].items():
                if (info["kind"] in ("edit", "realisation") and name not in _BOUNDARY_EDIT_PORTS):
                    value = run.original(f"t{row}.L{layer}.{name}", recompute=True)
                    if value is not None:
                        originals[layer][name] = value.clone()
    return RowCapture(program.family, tokens, row, ports,
                      [run.read_cache(layer, "k")[..., : row + 1, :].clone()
                       for layer in range(layers)],
                      [run.read_cache(layer, "v")[..., : row + 1, :].clone()
                       for layer in range(layers)],
                      run.read(f"t{row}.fn"), run.read(f"t{row}.logits"), run.adapter, edits,
                      [], originals, history, missing, source, infos, [])


def _as_capture(source: Any) -> RowCapture:
    return source if isinstance(source, RowCapture) else captures_from_run(source)


def _info(caps: RowCapture, layer: int, port: str) -> dict[str, Any]:
    """How the value at ``L{layer}.{port}`` of the captured row came about (``Run.read_info`` keys).

    A capture from a ``Run`` carries ``Run.read_info`` itself (``caps.infos``). A ``capture_row``
    capture has only the edit manifests, so the same keys are summarised from them with the
    engine's rules: ``supplied`` only when the last write is an unmasked ``replace``; any other
    written value is ``derived-exact`` with its ``ops``; ``o`` under an ``r`` edit is a
    ``realisation``; ``r`` realised inexactly is ``measured``; ``s`` (and ``p``/``A`` under an
    ``s``/``p`` edit) is a ``replica`` whose check is read from ``caps.checks``.
    """
    if caps.infos:
        return caps.infos[layer][port]
    program = _program(caps.adapter)
    names, spec = program.names, program.spec
    index = names.index(port)
    records = caps.edits.get(layer, [])

    def name_of(record):
        return spec(record["port"]).name

    boundary = ([r for r in caps.edits.get(layer - 1, []) if name_of(r) == "h_out"]
                if port == "h" and layer > 0 else [])
    here = [r for r in records if name_of(r) == port]
    upstream = [{"row": int(row), "layer": int(l), "port": r["port"], "op": r["op"],
                 "staged": False}
                for (row, l), recs in sorted(caps.edits_history.items()) for r in recs]
    for l, recs in sorted(caps.edits.items()):
        for r in recs:
            if r in boundary:
                continue
            if l < layer or (l == layer and names.index(name_of(r)) < index):
                upstream.append({"row": caps.position, "layer": int(l), "port": r["port"],
                                 "op": r["op"], "staged": False})
    info: dict[str, Any] = {
        "edited": False, "by": None, "kind": "native", "authority": "measured",
        "state": "resolved", "reason": None, "ops": [], "selective": False,
        "upstream_edits": upstream, "replica_equal": None, "replica_checked": None,
        "max_abs_diff": None, "max_abs_diff_authority": None, "realisation_exact": None,
        "realisation_max_abs_error": None, "same_port_edit": None}
    edited_ports = {name_of(r) for r in records}
    r_edits = [r for r in records if name_of(r) == "r"]
    realisation = caps.realisations[layer] if layer < len(caps.realisations) else {}
    base = (port == "s" or (port == "p" and "s" in edited_ports)
            or (port == "A" and bool(edited_ports & {"s", "p"})))
    writes = boundary + here
    if port == "o" and r_edits:
        info.update(kind="realisation", authority=EXACT, by="r", ops=[r["op"] for r in r_edits],
                    selective=any("mask_count" in r for r in r_edits))
        if "exact" in realisation:
            info.update(realisation_exact=bool(realisation["exact"]),
                        realisation_max_abs_error=float(realisation["max_abs_error"]))
    elif writes:
        numel = int(caps.ports[layer][port].numel())
        last = writes[-1]
        full = "mask_count" not in last or int(last["mask_count"]) == numel
        info.update(edited=True, kind="edit", ops=[r["op"] for r in writes],
                    by=",".join(sorted({"h_out" if r in boundary else port for r in writes},
                                       key=names.index)),
                    selective=any("mask_count" in r for r in writes),
                    authority="supplied" if last["op"] == "replace" and full else EXACT)
        if port == "r" and "exact" in realisation:
            info.update(realisation_exact=bool(realisation["exact"]),
                        realisation_max_abs_error=float(realisation["max_abs_error"]))
            if not realisation["exact"]:
                info.update(kind="realisation", authority=MEASURED)
    if base and not info["edited"] and info["kind"] == "native":
        info.update(kind="replica", authority=EXACT)
    if port in ("s", "A") and layer < len(caps.checks):
        check = caps.checks[layer].get("s" if port == "s" else "mix_replica")
        info["replica_checked"] = check is not None
        if check is not None:
            info.update(replica_equal=bool(check["equal"]),
                        max_abs_diff=float(check.get("max_abs_diff", 0.0)),
                        max_abs_diff_authority=MEASURED)
            if base and info["authority"] != "supplied" and not check["equal"]:
                info.update(state="refused", authority=None,
                            reason=f"replica check failed: max |replica - native| = "
                                   f"{float(check.get('max_abs_diff', 0.0))}")
    return info


def _program(adapter: Any) -> Any:
    from mdb.engine.ports import program_for

    return program_for(adapter)
