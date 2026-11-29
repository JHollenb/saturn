"""Readout primitives: the exact value mix and readout of a consumer, below every reads verb.

``layer_module`` resolves a decoder layer; ``readout``/``Readout`` is the consumer's readout
direction at a residual port; ``head_mix``/``HeadMix`` is the exact value mix of one head;
``head_mask`` and ``edited_block`` say which reads an edit reached; ``claim`` and its helpers
label the numbers; ``logit_lens`` ranks vocabulary rows for a direction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..numerics.accumulation import FP32_PREMISE, Accumulation, accumulation
from ..numerics.labels import f64, num
from ..predict.consumers import Logit, Margin, Refusal

RESIDUAL_PORTS = ("h", "r", "h_out")


_U32 = 2.0 ** -24


def _torch():
    import torch

    return torch


def _gamma(n: int, u: float) -> float:
    return n * u / (1.0 - n * u)


def unit_roundoff(dtype: Any) -> float:
    """Unit roundoff of a floating dtype (half its machine epsilon)."""
    return float(_torch().finfo(dtype).eps) / 2.0


def claim(value: Any, authority: str, proof: str | None = None) -> dict[str, Any]:
    """A labelled number for a scalar tensor; ``{max_abs, norm}`` (both labelled) for a vector."""
    value = f64(value)
    if value.dim() == 0:
        return num(float(value), authority, proof)
    flat = value.reshape(-1)
    return {"max_abs": num(float(flat.abs().max()), authority, proof),
            "norm": num(float(flat.norm()), authority, proof)}


def size(value: Any) -> float:
    """The magnitude used to rank contributions: ``|x|`` for a scalar, the norm for a vector."""
    value = f64(value)
    return float(value.abs()) if value.dim() == 0 else float(value.reshape(-1).norm())


def refused(reason: str) -> dict[str, Any]:
    return {"state": "refused", "reason": reason}


def unresolved(reason: str) -> dict[str, Any]:
    return {"state": "unresolved", "reason": reason}


def layer_module(adapter: Any, layer: int) -> Any:
    return getattr(adapter.backbone, adapter.spec.layers)[layer]


def computed(run: Any, address: str) -> bool:
    """Whether ``address`` (``t<row>.<stop>``) is at or before the cursor and inside this run."""
    key = run.parse(address)
    return key <= run.parse(run.where) and key[0] >= first_row(run)


def first_row(run: Any) -> int:
    """The first token row this run stepped (earlier rows were prefilled into the cache):
    ``Run.first_row``, the row of its root (``prefill=K`` steps rows from ``K``)."""
    return int(run.first_row)


# --------------------------------------------------------------------------- consumers


@dataclass
class Readout:
    """A consumer read through an exact linear map of residual-stream vectors.

    ``kind``: ``margin`` / ``logit`` (scalar: ``rho c . x`` plus ``bias``), ``residual`` (a
    residual port ``t<row>.L<L>.h|r|h_out``, read as itself) or ``o`` (``t<row>.L<L>.o``, read
    as itself). ``target`` is what ``propagate.whatif`` takes (``Margin``, ``Logit`` or a stop
    address). ``native`` is the consumer's native value (float64; None when not computed).
    """

    kind: str
    text: str
    row: int
    target: Any
    layer: int | None = None
    port: str | None = None
    vector: Any = None
    rho: float | None = None
    bias: float = 0.0
    native: Any = None
    native_authority: str | None = None
    premises: list[str] = field(default_factory=list)

    @property
    def scalar(self) -> bool:
        return self.kind in ("margin", "logit")

    def apply(self, x: Any) -> Any:
        """The consumer's share of a residual-stream vector ``x`` (float64)."""
        x = f64(x).reshape(-1)
        return self.vector @ x if self.scalar else x

    def reaches(self, layer: int, part: str) -> str | None:
        """None when the term ``part`` (``attn``/``mlp``) of ``layer`` at the consumer's row
        is an additive summand of the consumer, else why not."""
        if self.scalar:
            return None
        if self.kind == "o":
            if part == "attn" and layer == self.layer:
                return None
            return f"{self.text} is the attention output of L{self.layer} only"
        index = {"h": 0, "r": 1, "h_out": 2}[self.port]
        before = layer < self.layer or (layer == self.layer and (
            (part == "attn" and index >= 1) or (part == "mlp" and index >= 2)))
        if before:
            return None
        return f"L{layer}.{part} is not upstream of {self.text} in the residual stream"


def readout(run: Any, consumer: Any) -> Readout:
    """The ``Readout`` of a ``Margin``, a ``Logit`` or a stop address (``t<row>.L<L>.<port>``,
    a residual port or ``o``). A margin or logit needs the row's logits computed (the final
    state fixes ``rho``); ``Refusal`` otherwise and for any other port (no additive path)."""
    adapter = run.adapter
    if isinstance(consumer, (Margin, Logit)):
        row = consumer.row
        stop = f"t{row}.logits"
        if not computed(run, stop):
            raise Refusal(f"{stop} has not been computed at {run.where}: {consumer.text} needs "
                          f"it (the final state fixes the readout scale); run `until {stop}`")
        last = adapter.layers - 1
        h_last = f64(run.read(f"t{row}.L{last}.h_out")).reshape(-1)
        norm = getattr(adapter.backbone, adapter.spec.final_norm)
        gamma, eps = f64(norm.weight), float(norm.variance_epsilon)
        rho = float((h_last.pow(2).mean() + eps) ** -0.5)
        weight = adapter.model.lm_head.weight
        bias_vec = getattr(adapter.model.lm_head, "bias", None)
        logits = run.read(stop).reshape(-1)     # two entries are read: index, then cast
        info = run.read_info(stop)
        if isinstance(consumer, Margin):
            w = f64(weight[consumer.a]) - f64(weight[consumer.b])
            bias = 0.0 if bias_vec is None else float(f64(bias_vec[consumer.a])
                                                      - f64(bias_vec[consumer.b]))
            native = f64(logits[consumer.a]) - f64(logits[consumer.b])
            kind = "margin"
        else:
            w = f64(weight[consumer.i])
            bias = 0.0 if bias_vec is None else float(f64(bias_vec[consumer.i]))
            native = f64(logits[consumer.i])
            kind = "logit"
        return Readout(kind, consumer.text, row, consumer, vector=rho * gamma * w, rho=rho,
                       bias=bias, native=native, native_authority=info["authority"],
                       premises=["rho^F evaluated once at the native final state h_L (P19); "
                                 "not attributed to components"])
    if not isinstance(consumer, str):
        raise Refusal(f"unknown consumer {consumer!r}")
    key = run.parse(consumer)
    label = run.stops()[key[1]]
    match = re.fullmatch(r"L(?P<layer>\d+)\.(?P<port>\w+)", label)
    text = f"t{key[0]}.{label}"
    if match is None or match["port"] not in (*RESIDUAL_PORTS, "o"):
        raise Refusal(f"{text}: a consumer is a margin M[a,b], a logit, a residual port "
                      "(h, r, h_out) or o; other ports have no additive path from a head write")
    layer, port = int(match["layer"]), match["port"]
    native = authority = None
    if computed(run, text):
        native = f64(run.read(text)).reshape(-1)
        authority = run.read_info(text)["authority"]
    return Readout("o" if port == "o" else "residual", text, key[0], text, layer=layer,
                   port=port, native=native, native_authority=authority)


# --------------------------------------------------------------------------- the value mix


@dataclass
class HeadMix:
    """The value mix of reader row ``row`` at ``layer`` in float64 (P06/P07).

    ``p (H, T)`` native attention weights; ``values (H_KV, T, d_h)`` the value rows read
    (cache rows before ``row`` and the row's own ``v``); ``unit (H, T, d)`` is ``W_o,h
    v[kappa(h), s]`` so the part of ``o`` that source ``s`` sends through head ``h`` is ``p[h,
    s] unit[h, s]``. ``A`` (H, d_h) and ``o`` (d,) are the native captures when computed, else
    None. ``kappa`` maps a head to its KV head.
    """

    row: int
    layer: int
    p: Any
    values: Any
    unit: Any
    weight: Any
    kappa: list[int]
    A: Any = None
    o: Any = None
    dtype: Any = None
    info: dict[str, Any] = field(default_factory=dict)
    acc: Any = None          # accumulation.Accumulation of the run (None: float32 premise)

    def head_out(self) -> Any:
        """``A_h = sum_s p[h, s] v[kappa(h), s]`` in float64, shape (H, d_h)."""
        torch = _torch()
        v = self.values[self.kappa]                      # (H, T, d_h)
        return torch.einsum("hs,hse->he", self.p, v)

    def source_parts(self) -> Any:
        """``p[h, s] v[kappa(h), s]`` in float64, shape (H, T, d_h)."""
        return self.p[..., None] * self.values[self.kappa]

    def units(self) -> Any:
        """``W_o,h v[kappa(h), s]`` in float64, shape (H, T, d); built on first use when
        ``head_mix(..., lazy=True)`` left it out (it is the largest tensor of the mix)."""
        if self.unit is None:
            torch = _torch()
            heads = self.p.shape[0]
            dh = self.values.shape[-1]
            blocks = self.weight.reshape(self.weight.shape[0], heads, dh).permute(1, 0, 2)
            self.unit = torch.einsum("hde,hse->hsd", blocks, self.values[self.kappa])
        return self.unit

    def o_parts(self) -> Any:
        """``p[h, s] W_o,h v[kappa(h), s]`` in float64, shape (H, T, d)."""
        return self.p[..., None] * self.units()

    def scalar_parts(self, vector: Any) -> Any:
        """``vector . (p[h, s] W_o,h v[kappa(h), s])`` in float64, shape (H, T): the share of a
        scalar readout ``vector`` (d,) that each read carries. The same quantity as
        ``o_parts() @ vector``, summed in another order: ``W_o,h^T vector`` first (P07), so the
        (H, T, d) tensor is never built."""
        torch = _torch()
        heads = self.p.shape[0]
        dh = self.values.shape[-1]
        blocks = self.weight.reshape(self.weight.shape[0], heads, dh)     # (d, H, d_h)
        back = torch.einsum("dhe,d->he", blocks, f64(vector).reshape(-1))  # (H, d_h)
        return self.p * torch.einsum("hse,he->hs", self.values[self.kappa], back)

    def checks(self) -> dict[str, Any]:
        """Native ``A`` against the float64 mix and native ``o`` against ``sum_h W_o,h A_h``:
        ``eta`` (measured) and its rounding ``bound`` (round to nearest; matmul partial sums kept
        at the precision of ``acc``, float32 by default, in any order, then one rounding to the
        model dtype). ``bound`` is None, with ``refused`` the reason, when that premise fails
        (``accumulation``: reduced-precision reductions and ``n u >= 1``)."""
        out: dict[str, Any] = {}
        u = unit_roundoff(self.dtype)
        acc = self.acc if self.acc is not None else Accumulation(_U32, FP32_PREMISE)
        premises = ["round to nearest, no overflow or underflow",
                    f"{acc.premise}, then one rounding to the model dtype"]

        def check(eta: Any, n: int, spread: Any, exact: Any, proof: str) -> dict[str, Any]:
            gamma = acc.gamma(n)
            if gamma is None:
                return {"eta": eta, "bound": None, "refused": acc.refusal(n),
                        "premises": premises, "proof": proof}
            return {"eta": eta, "bound": gamma * spread * (1 + u) + u * exact.abs(),
                    "premises": premises, "proof": proof}

        if self.A is not None:
            exact = self.head_out()
            spread = (self.p.abs()[..., None] * self.values[self.kappa].abs()).sum(1)
            out["value_mix"] = check(self.A - exact, self.p.shape[1], spread, exact, "P06")
        if self.o is not None and self.A is not None:
            flat = self.A.reshape(-1)
            exact = self.weight @ flat
            spread = self.weight.abs() @ flat.abs()
            out["head_write"] = check(self.o - exact, flat.numel(), spread, exact, "P07")
        return out


def head_mix(run: Any, row: int, layer: int, weights: dict[int, Any] | None = None, *,
             lazy: bool = False) -> HeadMix:
    """The ``HeadMix`` of reader row ``row`` at ``layer``; ``Refusal`` when its ``p`` has not
    been computed in this run. ``weights``: a cache of float64 ``o_proj`` weights by layer,
    owned by the calling verb (each layer is cast once per verb, not once per reader row, and
    the cache is dropped when the verb returns). ``lazy``: leave ``unit`` (H, T, d) out until
    ``units()``/``o_parts()`` asks for it (long contexts: it is H T d float64 numbers)."""
    torch = _torch()
    adapter = run.adapter
    where = f"t{row}.L{layer}.p"
    if row < first_row(run):
        raise Refusal(f"t{row} was prefilled before this run started (first stepped row "
                      f"t{first_row(run)}): its attention weights were never stopped at")
    if not computed(run, where):
        raise Refusal(f"{where} has not been computed at {run.where}")
    heads, kv, dh = adapter.num_heads, adapter.num_kv_heads, adapter.head_dim
    p = run.read(where)
    native_dtype = p.dtype
    p64 = f64(p).reshape(heads, -1)
    cache = run.read_cache(layer, "v")[0]       # (H_KV, T_now, d_h): sliced, then cast
    if cache.shape[1] > row:
        values = f64(cache[:, : row + 1, :])
    else:
        own = f64(run.read(f"t{row}.L{layer}.v")).reshape(kv, 1, dh)
        values = torch.cat([f64(cache[:, :row, :]), own], 1)
    module = layer_module(adapter, layer).self_attn.o_proj
    if weights is None:
        weight = f64(module.weight)                      # (d, H d_h)
    else:
        if layer not in weights:
            weights[layer] = f64(module.weight)
        weight = weights[layer]
    blocks = weight.reshape(weight.shape[0], heads, dh).permute(1, 0, 2)   # (H, d, d_h)
    kappa = [h // (heads // kv) for h in range(heads)]
    unit = None if lazy else torch.einsum("hde,hse->hsd", blocks, values[kappa])
    mix = HeadMix(row, layer, p64, values, unit, weight, kappa, dtype=native_dtype,
                  acc=accumulation(run, native_dtype))
    mix.info["p"] = run.read_info(where)
    for port in ("A", "o"):
        address = f"t{row}.L{layer}.{port}"
        if computed(run, address):
            value = f64(run.read(address)).reshape(-1)
            setattr(mix, port, value.reshape(heads, dh) if port == "A" else value)
            mix.info[port] = run.read_info(address)
    if getattr(module, "bias", None) is not None and mix.o is not None:
        mix.o = mix.o - f64(module.bias)                 # the bias is not a read of a source
        mix.info["o_bias"] = True
    return mix


def head_mask(run: Any, row: int, layer: int, head: int, source: int | None = None) -> Any:
    """A bool mask over ``t<row>.L<layer>.p`` (source given) or ``.A`` (one head's block)."""
    torch = _torch()
    port = "p" if source is not None else "A"
    shape = tuple(run.address_shape(f"t{row}.L{layer}.{port}"))
    mask = torch.zeros(shape, dtype=torch.bool)
    if source is not None:
        mask[0, head, 0, source] = True
    else:
        dh = run.adapter.head_dim
        mask[..., head * dh:(head + 1) * dh] = True
    return mask


def edited_block(mix: HeadMix, run: Any, head: int) -> str | None:
    """Why head ``head``'s value mix does not reach ``o`` natively (an edit wrote its block of
    ``A``, or ``o`` itself), else None."""
    row, layer = mix.row, mix.layer
    address = f"t{row}.L{layer}.A"
    if "A" in mix.info:
        info = run.read_info(address, select=head_mask(run, row, layer, head))
        if info["edited"]:
            return f"{address}[h{head}] was written by an edit ({','.join(info['ops'])}): " \
                   "the value mix does not reach o"
    o = mix.info.get("o")
    if o is not None and o["kind"] != "native":
        return f"t{row}.L{layer}.o is {o['kind']} ({o['by']}): the head writes do not reach " \
               "the consumer as computed"
    return None


def logit_lens(run: Any, vector: Any, top: int = 5) -> list[int]:
    """Token ids whose readout ``W_U (gamma . v)`` is largest for direction ``v``: float32
    ranking on the head's device, head read in row chunks (sliced, then cast), never whole."""
    torch = _torch()
    adapter = run.adapter
    weight = adapter.model.lm_head.weight
    norm = getattr(adapter.backbone, adapter.spec.final_norm)
    v = (f64(norm.weight).reshape(-1) * f64(vector).reshape(-1)).to(torch.float32)
    v = v.to(weight.device)
    best_vals, best_ids = None, None
    chunk = 16384
    for start in range(0, int(weight.shape[0]), chunk):
        part = weight[start:start + chunk].to(torch.float32) @ v
        vals, ids = torch.topk(part, min(top, int(part.numel())))
        ids = ids + start
        if best_vals is None:
            best_vals, best_ids = vals, ids
        else:
            joined_v, joined_i = torch.cat((best_vals, vals)), torch.cat((best_ids, ids))
            order = torch.topk(joined_v, min(top, int(joined_v.numel()))).indices
            best_vals, best_ids = joined_v[order], joined_i[order]
    return [int(i) for i in best_ids.tolist()]


__all__ = ["HeadMix", "Readout", "claim", "edited_block", "first_row", "head_mask", "head_mix",
           "readout", "logit_lens"]
