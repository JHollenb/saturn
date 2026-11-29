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
"""

from __future__ import annotations

from typing import Any

from .finite import EXACT, MEASURED, SUPPLIED, f64, num
from .finite import transport_finite_split
from .forecast import Refusal
from .reads import head_mix

_PORTS = ("k", "v")


def _torch():
    import torch

    return torch


def _tokens(run: Any, row: int) -> list[int]:
    from .symbols import _token_at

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


def split(run: Any, binding: Any, reader: Any, *, donor: Any = None, dose: float = 1.0
          ) -> dict[str, Any]:
    """``credit`` of one binding under ``edit_bindings(run, [binding], reader.row,
    dose=dose, donor=donor)`` (the edited run is made and closed here)."""
    edited = edit_bindings(run, [binding], reader.row, dose=dose, donor=donor)
    try:
        return {"edit": {"dose": num(float(dose), SUPPLIED),
                         "target": "zero" if donor is None else f"donor {_name(donor)}"},
                "credit": credit(run, edited, reader, binding)}
    finally:
        edited.close()


def _name(run: Any) -> str:
    return str(getattr(run, "name", None) or "run")


def compact(found: dict[str, Any], *, store: Any = None, run: Any = None) -> dict[str, Any]:
    """A table cell of ``split``: credit totals and the per-layer detail behind a
    sha256-checked pointer (``core.bounded``)."""
    from mdb.core.bounded import put_json

    return {"edit": found["edit"], "credit": found["credit"]["total"],
            "closure_max": found["credit"]["closure_max"],
            "full": put_json(found, store=store, run=run)}


__all__ = ["binding_cells", "compact", "credit", "edit_bindings", "split"]
