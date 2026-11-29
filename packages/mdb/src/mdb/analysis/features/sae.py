"""Sparse-autoencoder feature bases on residual ports, with the error term always explicit.

A ``FeatureBasis`` is one SAE bound to one residual site of the port program: the output of
decoder layer ``L`` (``L<L>.h_out``; the same value is ``L<L+1>.h`` when no edit sits between
them). Qwen-Scope's ``hook_point: resid_post`` is that site. For a native value ``x`` at the
site the basis gives the exact identity

    x = b_dec + sum_{f in S} a_f d_f + e

where ``S`` is the set of active features (top-k of ``relu(W_enc x + b_enc)``, the published
selection rule, computed in float32 exactly as the published encoder does: Qwen-Scope's
``app.py`` ``topk_relu`` and SAELens ``TopK`` (top-k, then ReLU) give the same nonzero set; the
model-card snippet omits the ReLU; no ``b_dec`` is subtracted from the input and no input
normalisation is applied, as in SAELens's ``qwen_scope`` loader), ``a_f`` the
activations recomputed in float64 from the native bits (rows of ``W_enc`` sliced before the
cast), ``d_f = W_dec[:, f]`` the decoder directions (columns sliced before the cast) and
``e = x - b_dec - sum a_f d_f`` the error, defined as the remainder so the identity closes to
float64 roundoff by construction. The error is a listed term everywhere: never dropped.

Direct effects on a margin ``M[a,b]``: the residual at the site reaches the final state through
the skip path unchanged, so ``M = rho c.x + sum_{l>L} rho c.(o_l + m_l) + gaps`` with ``rho c``
the readout of ``reads.readout`` (P19). Splitting ``rho c.x`` over the identity above gives each
feature's, the bias's and the error's direct share; the rest of the margin is the later layers'
terms and the measured remainder. ``margin_split`` returns all of it with the closure.

Labels: the native value is ``measured``; activations, directions, reconstruction, error and
direct effects are ``derived-exact`` (float64 identities over the native value and the SAE's
stored float32 weights, which are ``supplied``); logit-lens token lists are ``derived-local``
(float32 ranking only, never a decomposition).

Memory: weights stay in their stored float32 on the host; nothing is cast whole. A set of
layers (``SaeSet``) loads one layer file when it is first used and keeps at most ``cache``
layers loaded (least recently used dropped).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from ..numerics.labels import EXACT, LOCAL, MEASURED, SUPPLIED, f64
from .basis import Decomposition, FeatureBasis, SaeError, _torch

SCHEMA = "mdb-sae-v1"


# --------------------------------------------------------------------------- sets of layers




# --------------------------------------------------------------------------- analysis


def margin_split(run: Any, reader: Any, basis: FeatureBasis, layer: int, port: str,
                 dec: Decomposition | None = None) -> dict[str, Any]:
    """Exact split of a scalar consumer (margin or logit of ``reader.row``) at the site value
    ``L<layer>.<port>`` of that row.

    ``consumer = rho c.x  +  sum over later residual terms  +  remainder``; ``rho c.x`` is split
    over ``b_dec``, every active feature and the error. Returns float64 numbers (``direct``,
    ``features`` (id, act, effect), ``bias``, ``error``, ``downstream`` list of
    ``(name, address, value)``, ``remainder``, ``native``) — the caller labels them."""
    torch = _torch()
    row = reader.row
    address = f"t{row}.L{layer}.{port}"
    x = run.read(address)
    dec = dec or basis.decompose(x)
    w = reader.vector
    direct = float(w @ dec.x)
    effects = (w @ dec.D) * dec.acts                         # per feature, float64
    bias = float(w @ dec.bias)
    error = float(w @ dec.error)
    last = run.adapter.layers - 1
    downstream = []
    first = layer + 1 if port == "h_out" else layer
    for l in range(first, last + 1):
        for part, name in (("o", "attn"), ("m", "mlp")):
            value = float(reader.apply(run.read(f"t{row}.L{l}.{part}")))
            downstream.append((f"L{l}.{name}", f"t{row}.L{l}.{part}", value))
    native = float(reader.native)
    listed = direct + sum(v for _, _, v in downstream) + float(reader.bias)
    remainder = native - listed
    return {"address": address, "decomposition": dec, "direct": direct,
            "features": [(int(i), float(a), float(e))
                         for i, a, e in zip(dec.ids, dec.acts.tolist(), effects.tolist())],
            "bias": bias, "error": error, "downstream": downstream,
            "head_bias": float(reader.bias), "remainder": remainder, "native": native,
            "identity_gap": direct - (bias + error + float(effects.sum())),
            "torch": torch.__version__}


def edit_vector(basis: FeatureBasis, terms: Sequence[tuple], values: Any) -> Any:
    """``sum_t scale_t * vector_t`` in float64. A term is ``(kind, feature, coef, scale,
    origin)``: ``feature`` (``d_f``; with ``coef`` times the feature's float64 activation at the
    site's value), ``error`` (``e``), ``recon`` (``b_dec + D a``) or ``bias`` (``b_dec``).
    ``values`` maps an origin (None: this run) to the site's value there (a bare tensor stands
    for ``{None: tensor}``); terms that need no value ignore it."""
    torch = _torch()
    if not isinstance(values, dict):
        values = {None: values}
    total = torch.zeros(basis.d_model, dtype=torch.float64)
    decs: dict[Any, Decomposition] = {}
    for term in terms:
        kind, feature, coef, scale = term[:4]
        origin = term[4] if len(term) > 4 else None
        needs = kind in ("error", "recon") or coef
        if needs and origin not in decs:
            if values.get(origin) is None:
                where = f"@{origin}" if origin else ""
                raise SaeError(f"{kind}{where}{'(coef)' if coef else ''} needs the value at the "
                               "site")
            decs[origin] = basis.decompose(values[origin])
        dec = decs.get(origin)
        if kind == "feature":
            vector = basis.direction(feature)
            if coef:
                acts = dict(zip(dec.ids, dec.acts.tolist()))
                vector = vector * float(acts.get(int(feature), 0.0))
        elif kind == "error":
            vector = dec.error
        elif kind == "recon":
            vector = dec.recon
        elif kind == "bias":
            vector = basis.bias()
        else:
            raise SaeError(f"unknown feature term {kind!r}")
        total = total + float(scale) * vector
    return total


_TERM = re.compile(
    r"(?P<sign>[+-]?)(?:(?P<pre>[0-9.eE+-]+)\*)?"
    r"(?:(?P<feat>feature)\[(?P<id>\d+)(?P<coef>,coef)?\]|(?P<word>error|recon|bias))"
    r"(?:@(?P<origin>[A-Za-z_]\w*))?"
    r"(?:\*(?P<post>[-+]?[0-9.]+(?:[eE][-+]?\d+)?))?")


def parse_terms(text: str) -> list[tuple]:
    """``feature[ID]``, ``feature[ID,coef]``, ``error``, ``recon``, ``bias``, each optionally
    ``@RUN`` (the value at the same address of the named run) and scaled ``X*`` / ``*X``,
    joined by ``+`` or ``-``; no spaces, never evaluated. ``feature[12,coef]*-1`` is minus the
    feature's own contribution ``a_12 d_12``; ``recon@rome-recon`` swaps in the other run's
    reconstruction and keeps this run's error."""
    text = text.strip()
    terms, at = [], 0
    while at < len(text):
        match = _TERM.match(text, at)
        if match is None or match.end() == at:
            raise SaeError(f"cannot read feature term at {text[at:]!r}: write feature[ID], "
                           "feature[ID,coef], error, recon or bias, [@RUN], with *X, joined by "
                           "+ or -")
        scale = 1.0
        for key in ("pre", "post"):
            if match[key]:
                try:
                    scale *= float(match[key])
                except ValueError:
                    raise SaeError(f"bad scale {match[key]!r}") from None
        if match["sign"] == "-":
            scale = -scale
        if not math.isfinite(scale):
            raise SaeError("a feature scale must be finite")
        kind = "feature" if match["feat"] else match["word"]
        if kind == "bias" and match["origin"]:
            raise SaeError("bias@RUN is the same b_dec: drop @RUN")
        terms.append((kind, int(match["id"]) if match["id"] else None, bool(match["coef"]),
                      scale, match["origin"]))
        at = match.end()
    if not terms:
        raise SaeError("empty feature expression")
    return terms


def is_expression(value: Any) -> bool:
    return isinstance(value, str) and bool(re.match(r"[+-]?([0-9.eE+-]+\*)?"
                                                     r"(feature\[|error\b|recon\b|bias\b)",
                                                     value.strip()))


def circuit(run: Any, reader: Any, split: dict[str, Any], basis: FeatureBasis, *, top: int = 4,
            session_id: str | None = None) -> Any:
    """A circuit record (kind ``circuit``, ``circuits.ledger``) of a scalar consumer with the
    site's residual expanded over the SAE: consumer -> [site residual -> features (top, ``+N
    more``), SAE bias, SAE error], the later layers' attn/mlp terms (top, ``+N more``), the
    head bias and the measured remainder. The error node is fixed: never folded or dropped."""
    from mdb.core.pointers import RecordError, check_bounded
    from mdb.core.records import num, seal_record

    from ..circuits import build as C
    from ..measure.readout import claim, size
    from ..predict.consumers import Refusal, run_session_id

    if not 1 <= top <= 8:
        raise Refusal("top must be in 1..8")
    address = split["address"]
    feats = [C.Node(f"f{i}", "feature", f"{address}{{sae={basis.name},feature={i}}}",
                    _scalar(e), EXACT, "P19",
                    note=f"a_f {a:.6g} x rho c.d_f (SAE {basis.name} L{basis.layer})")
             for i, a, e in split["features"]]
    children = C._group(feats, top, f"{address} features")
    children.append(C.Node("sae bias", "bias", f"{address}{{sae={basis.name},b_dec}}",
                           _scalar(split["bias"]), EXACT, "P19", note="rho c.b_dec"))
    children.append(C.Node("sae error", "error", f"{address}{{sae={basis.name},error}}",
                           _scalar(split["error"]), EXACT, "P19",
                           note="rho c.(native - reconstruction): what the SAE drops"))
    site = C.Node(f"{address.split('.', 1)[1]} via SAE", "residual", address,
                  _scalar(split["direct"]), EXACT, "P19", children=children,
                  note="the site's residual on the skip path: rho c.x")
    later = [C.Node(name, "attn" if name.endswith("attn") else "mlp", addr, _scalar(v), EXACT,
                    "P19", port=addr, index=()) for name, addr, v in split["downstream"]]
    nodes = [site] + C._group(later, top, f"after {address}")
    if split["head_bias"]:
        nodes.append(C.Node("head bias", "bias", "lm_head.bias", _scalar(split["head_bias"]),
                            EXACT, "P19"))
    nodes.append(C._remainder("remainder", reader.text, _scalar(split["remainder"]),
                              "native consumer minus the listed terms: rounding of the residual "
                              "adds after the site, final norm and head (not bounded here; "
                              "explain bounds them)"))
    native = _scalar(split["native"])
    root = C.Node(reader.text, "consumer", reader.text, native,
                  reader.native_authority or MEASURED, children=nodes)
    total = sum((n.value for n in nodes[1:]), nodes[0].value)
    closure = native - total
    scale = sum(size(n.value) for n in nodes) + size(native)
    entries = C.ledger(run)
    ident = max(entries, default=0) + 1
    ids = [0]
    tree = root.view(ids)
    body = {"schema": C.SCHEMA, "consumer": reader.text, "kind": reader.kind,
            "where": run.where, "k": top, "depth": 1, "count": ids[0], "root": tree,
            "sae": {"name": basis.name, "site": address,
                    "revision": basis.source.get("revision"),
                    "file_sha256": basis.source.get("sha256")
                    or basis.source.get("sha256_manifest")},
            "closure": {"value": claim(closure, EXACT, "P19"),
                        "bound": num(float(64 * 2.0 ** -53 * scale), "bound"),
                        "within": bool(size(closure) <= 64 * 2.0 ** -53 * scale),
                        "by_construction": True,
                        "meaning": "native consumer minus the sum of the depth-1 nodes (float64 "
                                   "summation only); the SAE identity closes by defining the "
                                   "error as native minus reconstruction"},
            "remainders_within": None,
            "edits": {"count": 0, "meaning": "edit displacements stay inside the terms that "
                                             "carry them in an SAE circuit"},
            "premises": list(reader.premises)}
    try:
        check_bounded(body, "circuit record")
        record = seal_record(session_id=session_id or run_session_id(run), kind="circuit",
                             model_identity=run.adapter.model_identity,
                             execution=dict(run.adapter.execution), authority=EXACT, body=body, run=run)
    except RecordError as error:
        raise Refusal(f"the SAE circuit record does not fit one record ({error})") from None
    built = C.Circuit(ident, record, root, reader.target, run.where, complement=None)
    entries[ident] = built
    return built


def _scalar(value: float) -> Any:
    return _torch().tensor(float(value), dtype=_torch().float64)


def unit_vector(run: Any, row: int, text: str) -> tuple[Any, str]:
    """The residual-stream write of one mdb unit, float64: ``L<l>.f[i=N]`` the neuron's
    ``W_down[:, N]`` (a weight column: per unit of ``f``), ``L<l>.A[hH]`` head ``H``'s write
    ``W_o,h A_h`` at ``row``, ``L<l>.A[hH,src=S]`` the part of it read from source row ``S``
    (``p[h,S] W_o,h v[kappa(h),S]``, P06/P07). Returns ``(vector, meaning)``."""
    from ..measure.readout import head_mix, layer_module

    torch = _torch()
    match = re.fullmatch(r"L(?P<l>\d+)\.(?:f\[i=(?P<i>\d+)\]|A\[h(?P<h>\d+)(?:,src=(?P<s>\d+))?\])",
                         text.strip())
    if match is None:
        raise SaeError(f"match= takes L<l>.f[i=N], L<l>.A[hH] or L<l>.A[hH,src=S], not {text!r}")
    layer = int(match["l"])
    if not 0 <= layer < run.adapter.layers:
        raise SaeError(f"no layer {layer}")
    module = layer_module(run.adapter, layer)
    if match["i"] is not None:
        weight = module.mlp.down_proj.weight
        i = int(match["i"])
        if not 0 <= i < int(weight.shape[1]):
            raise SaeError(f"neuron {i} is outside 0..{int(weight.shape[1]) - 1}")
        return weight[:, i].detach().to("cpu").to(torch.float64), \
            f"W_down[:, {i}] of L{layer} (the write per unit of f[i={i}])"
    mix = head_mix(run, row, layer)
    h = int(match["h"])
    if not 0 <= h < int(mix.p.shape[0]):
        raise SaeError(f"head {h} is outside 0..{int(mix.p.shape[0]) - 1}")
    if match["s"] is None:
        return mix.o_parts()[h].sum(dim=0).to("cpu"), f"W_o,h{h} A_h{h} of L{layer} at t{row}"
    s = int(match["s"])
    if not 0 <= s < int(mix.p.shape[1]):
        raise SaeError(f"source {s} is outside 0..{int(mix.p.shape[1]) - 1}")
    return mix.o_parts()[h, s].to("cpu"), \
        f"p[h{h},{s}] W_o,h{h} v[kv{mix.kappa[h]},{s}] of L{layer} at t{row}"


def match_unit(basis: FeatureBasis, vector: Any, top: int = 8) -> dict[str, Any]:
    """Decoder directions closest to ``vector``: float32 cosine ranking over all features, then
    float64 cosines of the top ones (columns sliced, then cast) and the fraction of ``vector``
    left outside their span (least squares, float64)."""
    torch = _torch()
    v = f64(vector).reshape(-1)
    v32 = v.to(torch.float32)
    norms = basis.W_dec.norm(dim=0)
    cos32 = (v32 @ basis.W_dec) / (norms * v32.norm()).clamp_min(1e-30)
    order = torch.topk(cos32.abs(), top).indices.tolist()
    D = basis.directions(order)                                  # (d, top) float64
    cos = (v @ D) / (D.norm(dim=0) * v.norm())
    coef = torch.linalg.lstsq(D, v.unsqueeze(1)).solution.reshape(-1)
    residual = v - D @ coef
    return {"ids": [int(i) for i in order], "cos": cos.tolist(), "coef": coef.tolist(),
            "outside_fraction": float(residual.norm() / v.norm()) if float(v.norm()) else 0.0,
            "norm": float(v.norm())}


def trace_feature(run: Any, basis: FeatureBasis, feature: int, row: int, *,
                  top: int = 4) -> dict[str, Any]:
    """A feature's life along one token row, read with its encoder row as a linear probe
    ``pre_f(x) = W_enc[f].x + b_enc[f]`` (float64; the row sliced, then cast) at every residual
    port ``h``, ``r``, ``h_out`` of every layer, and its writers: the exact linear shares
    ``W_enc[f].o_l`` (attention) and ``W_enc[f].m_l`` (MLP) of each layer, the top heads
    (``W_enc[f].W_o,h A_h``) of the strongest attention writer and the top neurons
    (``W_enc[f].W_down[:, i] f_i``) of the strongest MLP writer. ``cutoff`` is the smallest
    active pre-activation at the SAE's own site (the top-k threshold there): above it at the
    site means active. Off the site the probe is the same linear map on another layer's
    stream (no claim that the SAE is trained there)."""
    from ..measure.readout import head_mix, layer_module

    torch = _torch()
    w = basis.W_enc[int(feature)].to(torch.float64)
    b = float(basis.b_enc[int(feature)].to(torch.float64))
    layers = run.adapter.layers
    probe, writers = [], []
    for layer in range(layers):
        ports = {name: f64(run.read(f"t{row}.L{layer}.{name}")).reshape(-1)
                 for name in ("h", "r", "h_out", "o", "m")}
        probe.append({"layer": layer, **{name: float(w @ ports[name]) + b
                                         for name in ("h", "r", "h_out")}})
        writers.append({"layer": layer, "attn": float(w @ ports["o"]),
                        "mlp": float(w @ ports["m"])})
    site_x = run.read(f"t{row}.L{basis.layer}.{basis.port}")
    ids, pre32 = basis.select(site_x)
    cutoff = float(pre32[-1]) if len(ids) else 0.0
    active = int(feature) in ids
    order = ["h", "r", "h_out"]
    above = [(p["layer"], name) for p in probe for name in order if p[name] > cutoff]
    attn_layer = max(writers, key=lambda x: abs(x["attn"]))["layer"]
    mlp_layer = max(writers, key=lambda x: abs(x["mlp"]))["layer"]
    mix = head_mix(run, row, attn_layer)
    head_parts = mix.o_parts().sum(dim=1).to("cpu") @ w                  # (H,)
    heads = sorted(((int(h), float(v)) for h, v in enumerate(head_parts.tolist())),
                   key=lambda x: -abs(x[1]))[:top]
    down = layer_module(run.adapter, mlp_layer).mlp.down_proj.weight
    f_act = f64(run.read(f"t{row}.L{mlp_layer}.f")).reshape(-1)
    unit = (w.to(down.device).to(torch.float32) @ down.to(torch.float32)).to("cpu")   # ranking
    approx = unit.to(torch.float64) * f_act
    cand = torch.topk(approx.abs(), min(4 * top, approx.numel())).indices.tolist()
    exact = [(int(i), float(w @ down[:, i].detach().to("cpu").to(torch.float64)) * float(f_act[i]))
             for i in cand]
    neurons = sorted(exact, key=lambda x: -abs(x[1]))[:top]
    return {"feature": int(feature), "site": basis.site, "cutoff": cutoff, "active": active,
            "enc_bias": b, "probe": probe, "writers": writers,
            "first_above": above[0] if above else None,
            "last_above": above[-1] if above else None,
            "attn_layer": attn_layer, "heads": heads, "mlp_layer": mlp_layer,
            "neurons": neurons}


__all__ = ["circuit", "match_unit", "trace_feature", "unit_vector", "edit_vector", "is_expression",
           "margin_split", "parse_terms", "SCHEMA", "SUPPLIED", "LOCAL"]
