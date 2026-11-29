"""Finite splits of a binding's effect on a scalar consumer between two captures of one prompt.

``run`` is the native run at ``t<j>.logits``; ``edited`` the same tokens with the binding's
cache cells moved (``edit_bindings``: every k/v cell the binding holds at rows ``<= j`` set to
``x + dose (target - x)``, target zero or a donor run's cell; dose 1 replaces). ``c`` is the
consumer's readout vector at the native final state (``reads.readout``: ``rho_0 gamma_F *
(W_U[a] - W_U[b])``); every term below is ``c`` applied to a change at the reader row ``j``.

* ``credit`` (key-cell credit, P07 ``transport_finite_split``): per layer and head,
  ``Delta A_h = sum_s [Delta p_s v0_s + p0_s Delta v_s + Delta p_s Delta v_s]`` (routing: where
  the head looks; payload: what the old route carries; interaction), read through
  ``W_O,h^T c``. Exact in real arithmetic (``closure_max``: the float64 summation gap); the
  ``remainder`` is the native ``A`` difference minus the float64 split (measured), so the terms
  sum to the native change at that attention output. ``*_on_binding`` restrict each term to the
  sources whose k or v cell the binding holds; a binding of ``k`` cells only gets a routing term.
* ``indirect`` (P15 ``swiglu_finite_split`` + the residual telescoping of ``symbols.hop_edge``):
  ``Delta M_native = direct + attention_rest + sum_l [gate_l + up_l + interaction_l + mlp
  remainder_l] + norm + rounding``. ``direct`` is the credit on the binding's own sources at
  every layer; ``attention_rest`` the rest of the attention change (renormalisation onto other
  sources, the reader row's own recomputed q/k/v, ``o_proj`` and mix rounding); per MLP layer
  the finite SwiGLU split ``Delta f = u0 Delta s + s0 Delta u + Delta s Delta u`` read through
  ``W_down^T c`` (exact) with the native ``Delta m`` remainder (measured); ``norm`` the exact
  final-RMS term ``(rho_1 - rho_0)/rho_0 c . h_1``; ``rounding`` the measured rest. This splits
  the hop table's lumped ``indirect_share = 1 - direct/native`` by layer and part.
  ``through`` (optional): the same MLP parts and each layer's attention change weighted by the
  consumer adjoint through the remaining layers (``explain.consumer_gradient`` at each layer
  input, past K/V fixed; the P14 pullback to the attention write): what a layer's change
  does through everything after it, first order (``derived-local``). These double count across
  layers (a change and its downstream response both appear) and do not sum to the native delta.
* ``interactions`` (P29 ``mobius``): native consumer values under joint edits of subsets of at
  most ``MAX_BINDINGS`` bindings (every subset up to ``order``); ``I(T) = sum_{U <= T}
  (-1)^{|T|-|U|} F(U)`` exactly, checked by ``mobius_inverse`` against the measured ``F``. A pair
  term ``I({A,B}) = F(AB) - F(A) - F(B) + F()`` is 0 when A and B act separately.
"""

from __future__ import annotations

import itertools
from typing import Any

from ..measure.reads import head_mix, layer_module
from ..numerics.finite import (
    EXACT,
    LOCAL,
    MEASURED,
    SUPPLIED,
    f64,
    mobius,
    mobius_inverse,
    num,
    swiglu_finite_split,
    transport_finite_split,
)
from ..predict.forecast import Margin, Refusal

MAX_BINDINGS = 12
_PORTS = ("k", "v")


def _torch():
    import torch

    return torch


def _tokens(run: Any, row: int) -> list[int]:
    from .table import _token_at

    return [_token_at(run, r) for r in range(row + 1)]


def binding_cells(binding: Any, row: int, layers: int, kv: int) -> dict[tuple, list[int]]:
    """``(layer, port, source row) -> KV heads`` of the binding's cells at rows ``<= row``."""
    out: dict[tuple, set] = {}
    for cell in binding.cells:
        if cell.row > row:
            continue
        for layer in cell.layers if cell.layers is not None else range(layers):
            for port in cell.ports or _PORTS:
                heads = cell.kv if cell.kv is not None else range(kv)
                out.setdefault((layer, port, cell.row), set()).update(heads)
    return {key: sorted(heads) for key, heads in sorted(out.items())}


def _donor_cell(donor: Any, layer: int, port: str, row: int, heads: list[int], *,
                own: bool = False) -> Any:
    """The donor's cell block ``(len(heads), d_h)`` as its reads see it (native dtype);
    ``own``: the reader row's port value instead (pre-RoPE for a key)."""
    cache = donor.read_cache(layer, port)[0]
    if cache.shape[1] > row and not own:
        return cache[heads, row]
    adapter = donor.adapter
    own = donor.read(f"t{row}.L{layer}.{_own_port(donor, port)}")
    return own.reshape(adapter.num_kv_heads, adapter.head_dim)[heads]


def _own_port(run: Any, port: str) -> str:
    """The reader row's port that writes its cache cell: ``v``; ``kn`` (Qwen3) or ``k`` (the
    RoPE that follows is linear and fixed by the position, so the edit reaches the key)."""
    return "v" if port == "v" else "kn" if "kn" in run.program.names else "k"


def edit_bindings(run: Any, bindings: list[Any], row: int, *, dose: float = 1.0,
                  donor: Any = None) -> Any:
    """A fresh run of ``run``'s tokens to ``t<row>.logits`` with every k/v cell of
    ``bindings`` at rows ``<= row`` moved to ``x + dose (target - x)`` (target 0, or the
    ``donor`` run's cell). Earlier rows are state-cell edits (``Run.set_cell``, op ``mix``);
    the reader row's own cells are port edits of ``v`` and ``k`` (``kn`` on Qwen3) at that
    row. The caller closes the returned run."""
    from mdb.engine import Run

    if run.edited:
        raise Refusal("a binding edit is measured against a native run; this run carries edits")
    adapter = run.adapter
    layers, kv = adapter.layers, adapter.num_kv_heads
    if row < run.first_row:
        raise Refusal(f"t{row} was prefilled: its reads were never stopped at")
    cells: dict[tuple, set] = {}
    for binding in bindings:
        for key, heads in binding_cells(binding, row, layers, kv).items():
            cells.setdefault(key, set()).update(heads)
    edited = Run(adapter, _tokens(run, row), prefill=min(run.prefill, row))
    names = edited.program.names
    edited.until(f"t{row}.L0.{names[0]}")
    if dose != 0.0:
        for (layer, port, s), heads in sorted(cells.items()):
            if s == row:
                continue
            heads = sorted(heads)
            value = 0.0 if donor is None else \
                _donor_cell(donor, layer, port, s, heads).clone()[None, :, None, :]
            edited.set_cell(layer, port, value, "mix", rows=[s], kv=heads, dose=float(dose))
        for layer in range(layers):
            for port in sorted(_PORTS, key=lambda p: names.index(_own_port(edited, p))):
                heads = sorted(cells.get((layer, port, row), ()))
                if heads:
                    _own_edit(edited, donor, layer, port, row, heads, dose)
    edited.until(f"t{row}.logits")
    return edited


def _own_edit(edited: Any, donor: Any, layer: int, port: str, row: int, heads: list[int],
              dose: float) -> None:
    torch = _torch()
    adapter = edited.adapter
    kv, dh = adapter.num_kv_heads, adapter.head_dim
    address = f"t{row}.L{layer}.{_own_port(edited, port)}"
    edited.until(address)
    native = edited.read(address)
    x = f64(native).reshape(kv, dh)
    target = torch.zeros(len(heads), dh, dtype=torch.float64) if donor is None else \
        f64(_donor_cell(donor, layer, port, row, heads, own=True))
    new = x.clone()
    new[heads] = x[heads] + dose * (target - x[heads])
    mask = torch.zeros(kv, dh, dtype=torch.bool)
    mask[heads] = True
    edited.set(address, new.reshape(native.shape).to(native.dtype), "replace",
               mask=mask.reshape(native.shape))


def _scalar(reader: Any) -> Any:
    if reader is None or not reader.scalar:
        raise Refusal("a finite split needs a scalar consumer (a margin or a logit)")
    return f64(reader.vector).reshape(-1)


def _value(run: Any, reader: Any) -> float:
    logits = run.read(f"t{reader.row}.logits").reshape(-1)
    t = reader.target
    if isinstance(t, Margin):
        return float(f64(logits[t.a]) - f64(logits[t.b]))
    return float(f64(logits[t.i]))


_CREDIT = ("routing", "routing_on_binding", "payload", "payload_on_binding", "interaction",
           "interaction_on_binding")


def credit(run: Any, edited: Any, reader: Any, binding: Any) -> dict[str, Any]:
    """Key-cell credit of ``binding`` at the reader row (module docstring), per layer and in
    total: the terms (derived-exact P07), ``remainder`` and ``native`` (measured; the terms plus
    the remainder are the native change at the attention output, read through
    ``W_O,h^T c``), and ``closure_max``, the largest float64 gap of one head's split against
    ``mix(p1, v1) - mix(p0, v0)`` (the identity's own check)."""
    torch = _torch()
    c = _scalar(reader)
    j, adapter = reader.row, run.adapter
    heads, kv, dh = adapter.num_heads, adapter.num_kv_heads, adapter.head_dim
    weights: dict[int, Any] = {}
    rows, closure = [], 0.0
    for layer in range(adapter.layers):
        m0 = head_mix(run, j, layer, weights, lazy=True)
        m1 = head_mix(edited, j, layer, weights, lazy=True)
        if m0.A is None or m1.A is None:
            raise Refusal(f"t{j}.L{layer}.A was not captured on both runs")
        back = torch.einsum("dhe,d->he", m0.weight.reshape(-1, heads, dh), c)    # (H, d_h)
        count = m0.p.shape[1]
        own = torch.tensor([[binding.covers(s, layer, g, "k") or binding.covers(s, layer, g, "v")
                             for s in range(count)] for g in range(kv)], dtype=torch.bool)
        total = dict.fromkeys((*_CREDIT, "remainder", "native"), 0.0)
        for h in range(heads):
            g = m0.kappa[h]
            split = transport_finite_split(m0.p[h], m1.p[h], m0.values[g], m1.values[g],
                                           native0=m0.A[h], native1=m1.A[h])
            closure = max(closure, float(split.closure))
            z0 = m0.values[g] @ back[h]                                          # (T,)
            dz, dp = m1.values[g] @ back[h] - z0, m1.p[h] - m0.p[h]
            for name, per in (("routing", dp * z0), ("payload", m0.p[h] * dz),
                              ("interaction", dp * dz)):
                total[name] += float(per.sum())
                total[name + "_on_binding"] += float(per[own[g]].sum())
            native = float(back[h] @ (m1.A[h] - m0.A[h]))
            total["native"] += native
            total["remainder"] += native - float(back[h] @ split.total)
        rows.append({"layer": layer, **total})
    sums = {k: sum(r[k] for r in rows) for k in rows[0] if k != "layer"}

    def label(entry):
        return {k: v if k == "layer" else num(v, MEASURED if k in ("remainder", "native") else
                                               EXACT, "P07") for k, v in entry.items()}
    return {"layers": [label(r) for r in rows], "total": label(sums),
            "closure_max": num(closure, EXACT, "P07")}


def adjoints(run: Any, reader: Any) -> list[Any]:
    """``lambda_l`` for ``l = 1..L``: the consumer's gradient at the reader row's residual
    entering layer ``l`` (``l = L``: the final state). ``explain.consumer_gradient`` (model-dtype
    autograd, past K/V fixed, on a fresh session of the same tokens) for ``l < L``; the float64
    RMS-readout gradient ``c - rho_0^2/d (c . h) h`` for ``l = L``. Margins only."""
    from ..predict.explain import consumer_gradient

    if not isinstance(reader.target, Margin):
        raise Refusal("the adjoint column needs a margin consumer M[a,b]")
    adapter, j, t = run.adapter, reader.row, reader.target
    session = adapter.session(_tokens(run, j))
    session.continue_()
    out = []
    for _ in range(1, adapter.layers):
        session.continue_()
        out.append(f64(consumer_gradient(session, int(t.a), int(t.b))[1]).reshape(-1))
    h = f64(run.read(f"t{j}.L{adapter.layers - 1}.h_out")).reshape(-1)
    c = _scalar(reader)
    out.append(c - (reader.rho ** 2 / h.numel()) * float(c @ h) * h)
    return out


def indirect(run: Any, edited: Any, reader: Any, binding: Any, *,
             found: dict[str, Any] | None = None, through: list[Any] | None = None
             ) -> dict[str, Any]:
    """The native consumer change split into the binding's direct reads and the indirect
    parts by layer (module docstring). ``found``: ``credit`` of the same runs when already
    computed; ``through``: ``adjoints(run, reader)`` to add the derived-local column.
    ``closure`` is the sum of every part minus the native delta (float64 summation only)."""
    c = _scalar(reader)
    j, adapter = reader.row, run.adapter
    last = adapter.layers - 1
    found = credit(run, edited, reader, binding) if found is None else found

    def port(r, layer, name):
        return f64(r.read(f"t{j}.L{layer}.{name}")).reshape(-1)

    native = _value(edited, reader) - _value(run, reader)
    direct = sum(found["total"][k]["value"] for k in _CREDIT if k.endswith("_on_binding"))
    layers, attn, mlp_sum = [], 0.0, 0.0
    for layer in range(adapter.layers):
        module = layer_module(adapter, layer)
        d_o = port(edited, layer, "o") - port(run, layer, "o")
        d_m = port(edited, layer, "m") - port(run, layer, "m")
        split = swiglu_finite_split(port(run, layer, "g"), port(edited, layer, "g"),
                                    port(run, layer, "u"), port(edited, layer, "u"),
                                    native0=port(run, layer, "f"), native1=port(edited, layer, "f"))
        down = f64(module.mlp.down_proj.weight)
        parts = {k: float((c @ down) @ v) for k, v in split.terms.items()}
        captured = float(c @ d_m)
        entry = {"layer": layer, "attention": num(float(c @ d_o), EXACT, "P07"),
                 **{k: num(v, EXACT, "P15") for k, v in parts.items()},
                 "mlp_remainder": num(captured - sum(parts.values()), MEASURED),
                 "swiglu_closure": num(float(split.closure), EXACT, "P15")}
        if through is not None:
            lam = through[layer]
            ld = lam @ down
            entry["through"] = {**{k: num(float(ld @ v), LOCAL, "P14")
                                   for k, v in split.terms.items()},
                                "mlp": num(float(lam @ d_m), LOCAL, "P14"),
                                "attention": num(float(_pullback(run, j, layer, ld, lam) @ d_o),
                                                 LOCAL, "P14")}
        del down
        attn += float(c @ d_o)
        mlp_sum += captured
        layers.append(entry)
    h0, h1 = port(run, last, "h_out"), port(edited, last, "h_out")
    eps = float(getattr(adapter.backbone, adapter.spec.final_norm).variance_epsilon)
    rho0, rho1 = (float((h.pow(2).mean() + eps) ** -0.5) for h in (h0, h1))
    norm_term = (rho1 - rho0) / rho0 * float(c @ h1)
    stream = float(c @ (h1 - h0)) - attn - mlp_sum
    rounding = native - float(c @ (h1 - h0)) - norm_term
    mlp = {k: sum(e[k]["value"] for e in layers) for k in ("gate", "up", "interaction",
                                                           "mlp_remainder")}
    total = direct + (attn - direct) + sum(mlp.values()) + norm_term + stream + rounding

    def share(x):
        return num(x / native, MEASURED) if native else {"state": "unresolved",
                                                         "reason": "native delta 0"}
    return {"native_delta": num(native, MEASURED), "direct": num(direct, EXACT, "P07"),
            "attention_rest": num(attn - direct, EXACT, "P07"),
            "mlp": {k: num(v, MEASURED if k == "mlp_remainder" else EXACT, "P15")
                    for k, v in mlp.items()},
            "norm": num(norm_term, EXACT), "stream_rounding": num(stream, MEASURED),
            "rounding": num(rounding, MEASURED), "closure": num(total - native, MEASURED),
            "indirect_share": share(native - direct),
            "shares": {"attention_rest": share(attn - direct), "gate": share(mlp["gate"]),
                       "up": share(mlp["up"]), "interaction": share(mlp["interaction"]),
                       "remainder": share(mlp["mlp_remainder"] + norm_term + stream
                                          + rounding)},
            "layers": layers}


def _pullback(run: Any, j: int, layer: int, ld: Any, lam: Any) -> Any:
    """``(I + J_M)^T lam`` at the native ``r`` of the layer (``finite.mlp_pullback``, P14) as
    a vector product: ``ld = W_down^T lam``, ``y = W_gate^T (u S'(g) ld) + W_up^T (S(g) ld)``,
    ``J_N^T y = rho gamma y - rho^3/d ((gamma r) . y) r``; the matrices are never formed."""
    from ..numerics.finite import silu, silu_d1

    module = layer_module(run.adapter, layer)
    norm = module.post_attention_layernorm

    def port(name):
        return f64(run.read(f"t{j}.L{layer}.{name}")).reshape(-1)

    r, g, u = port("r"), port("g"), port("u")
    y = f64(module.mlp.gate_proj.weight).T @ (u * silu_d1(g) * ld) + \
        f64(module.mlp.up_proj.weight).T @ (silu(g) * ld)
    gamma = f64(norm.weight).reshape(-1)
    rho = float((r.pow(2).mean() + float(norm.variance_epsilon)) ** -0.5)
    return lam + rho * gamma * y - (rho ** 3 / r.numel()) * float((gamma * r) @ y) * r


def split(run: Any, binding: Any, reader: Any, *, donor: Any = None, dose: float = 1.0,
          through: list[Any] | None = None) -> dict[str, Any]:
    """``credit`` and ``indirect`` of one binding under ``edit_bindings(run, [binding],
    reader.row, dose=dose, donor=donor)`` (the edited run is made and closed here)."""
    edited = edit_bindings(run, [binding], reader.row, dose=dose, donor=donor)
    try:
        found = credit(run, edited, reader, binding)
        return {"edit": {"dose": num(float(dose), SUPPLIED),
                         "target": "zero" if donor is None else f"donor {_name(donor)}"},
                "credit": found,
                "indirect": indirect(run, edited, reader, binding, found=found, through=through)}
    finally:
        edited.close()


def _name(run: Any) -> str:
    return str(getattr(run, "name", None) or "run")


def compact(found: dict[str, Any], *, store: Any = None, run: Any = None) -> dict[str, Any]:
    """A table cell of ``split``: credit totals, the indirect parts and shares, and the per-layer
    detail behind a sha256-checked pointer (``core.bounded``)."""
    from mdb.core.bounded import put_json

    ind = found["indirect"]
    return {"edit": found["edit"], "credit": found["credit"]["total"],
            "closure_max": found["credit"]["closure_max"],
            "indirect": {k: v for k, v in ind.items() if k not in ("layers", "shares")},
            "full": put_json(found, store=store, run=run)}


def interactions(run: Any, bindings: list[Any], reader: Any, *, order: int = 2,
                 dose: float = 1.0, donor: Any = None, min_effect: float = 0.0
                 ) -> dict[str, Any]:
    """Moebius interaction terms of joint edits (module docstring). ``F(S)``: the native
    consumer on ``edit_bindings(run, S, ...)``, measured for every subset ``S`` of at most
    ``order`` bindings (``order = len(bindings)``: the whole lattice, ``2^n`` runs). The terms
    are exact integer combinations of measured values (labelled measured); ``inverse_gap`` is
    ``max |F - mobius_inverse(I)|`` over the measured subsets (float64 summation only), and
    ``floor`` is ``|F() - the run's own consumer|`` (the null edit's run-to-run noise). A pair
    acts ``jointly`` when ``|I(AB)| > max(floor, min_effect)``."""
    if not 2 <= len(bindings) <= MAX_BINDINGS:
        raise Refusal(f"interactions take 2..{MAX_BINDINGS} bindings, not {len(bindings)}")
    names = [b.name for b in bindings]
    if len(set(names)) != len(names):
        raise Refusal("interaction bindings need distinct names")
    _scalar(reader)
    order = min(int(order), len(bindings))
    outcomes = {}
    for size in range(order + 1):
        for subset in itertools.combinations(range(len(bindings)), size):
            edited = edit_bindings(run, [bindings[i] for i in subset], reader.row, dose=dose,
                                   donor=donor)
            try:
                outcomes[frozenset(names[i] for i in subset)] = _value(edited, reader)
            finally:
                edited.close()
    terms = mobius(outcomes)
    back = mobius_inverse(terms)
    gap = max(abs(back[s] - outcomes[s]) for s in back)
    base = outcomes[frozenset()]
    floor = abs(base - _value(run, reader))

    def text(s):
        return "+".join(sorted(s, key=names.index)) or "none"
    pairs = []
    for a, b in itertools.combinations(names, 2):
        joint = frozenset((a, b))
        if joint not in terms:
            continue
        both = outcomes[joint] - base
        pairs.append({"pair": [a, b], "interaction": num(terms[joint], MEASURED, "P29"),
                      "joint_delta": num(both, MEASURED),
                      "separate_sum": num(both - terms[joint], MEASURED),
                      "acts": "jointly" if abs(terms[joint]) > max(floor, min_effect)
                      else "separately"})
    return {"bindings": names, "order": order, "runs": len(outcomes),
            "edit": {"dose": num(float(dose), SUPPLIED),
                     "target": "zero" if donor is None else f"donor {_name(donor)}"},
            "outcomes": {text(s): num(v, MEASURED) for s, v in outcomes.items()},
            "terms": {text(s): num(v, MEASURED, "P29") for s, v in terms.items() if s},
            "pairs": pairs, "floor": num(floor, MEASURED),
            "min_effect": num(float(min_effect), SUPPLIED),
            "inverse_gap": num(gap, MEASURED, "P29"),
            "meaning": "I(T) = sum over U <= T of (-1)^(|T|-|U|) F(U); a pair acts jointly "
                       "when |I(AB)| exceeds max(floor, min_effect)"}


__all__ = ["MAX_BINDINGS", "adjoints", "binding_cells", "compact", "credit", "edit_bindings",
           "indirect", "interactions", "split"]
