"""Hops: how an edit of one cache cell reaches a later reader, exactly, through one layer.

``CellTarget`` names a cell consumer (a key/value cell, or a token pair along a direction);
``cell_value``/``cell_readout`` read it. ``hop_edge`` splits the native change of a reader
under an edited write into its exact first-order parts (attention, MLP neurons, the rest),
and ``gate_switch_forecast`` forecasts which MLP gates switch. ``symbols.table`` does not use
these; ``symbol_finite`` builds on ``hop_edge``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from ..numerics.labels import EXACT, MEASURED, f64, num
from ..predict.consumers import Margin, Refusal
from .table import _torch


def _silu_prime(x: Any) -> Any:
    torch = _torch()
    sig = torch.sigmoid(x)
    return sig * (1 + x * (1 - sig))


def _rfft_parts(weight_rows: Any, delta: Any, gw: Any = None) -> Any:
    """Parseval split of ``weight_rows @ delta`` over channel-DFT bins: (rows, bins) float64 whose
    row sums equal ``weight_rows @ delta`` (real rfft, x.y = (1/d) sum_k s_k Re(conj(X_k) Y_k),
    s_k = 1 at DC and Nyquist, else 2). ``gw``: the rows' rfft when already taken."""
    torch = _torch()
    d = int(delta.numel())
    if gw is None:
        gw = torch.fft.rfft(weight_rows, dim=1)
    dn = torch.fft.rfft(delta.reshape(-1))
    scale = torch.full((gw.shape[1],), 2.0, dtype=torch.float64)
    scale[0] = 1.0
    if d % 2 == 0:
        scale[-1] = 1.0
    return (gw.conj() * dn[None, :]).real * (scale / d)[None, :]


@dataclass(frozen=True)
class CellTarget:
    """The content of one value cell (row ``row``, layer ``layer``, KV head ``kv``) as a scalar:
    ``C(v) = d . W_g v`` with ``W_g = sum_{h in kappa^-1(g)} W_O,h`` and
    ``d = gamma_F * (W_U[a] - W_U[b])`` (the cell's write at unit mass through the final-norm
    readout, per unit final rho; P06/P07, P19)."""

    row: int
    layer: int
    kv: int
    a: int
    b: int

    @property
    def text(self) -> str:
        return f"cell t{self.row}.L{self.layer}.v[kv{self.kv}] M[{self.a},{self.b}]"


def _cell_direction(run: Any, target: CellTarget) -> Any:
    """``W_g^T d`` (head_dim, float64)."""
    from .circuit_map import group_writers

    adapter = run.adapter
    final = getattr(adapter.backbone, adapter.spec.final_norm)
    w_u = adapter.model.lm_head.weight
    d = f64(final.weight).reshape(-1) * (f64(w_u[target.a]) - f64(w_u[target.b])).cpu()
    from ..measure.readout import layer_module
    o_weight = layer_module(adapter, target.layer).self_attn.o_proj.weight
    w_g = group_writers(o_weight, adapter.num_heads, adapter.num_kv_heads)[target.kv]
    return w_g.T @ d


def cell_value(run: Any, target: CellTarget, direction: Any = None) -> float:
    """``C(v)`` of the cell as the run's cache holds it (float64)."""
    direction = _cell_direction(run, target) if direction is None else direction
    v = f64(run.read_cache(target.layer, "v", staged=False))[0, target.kv, target.row]
    return float(direction @ v.reshape(-1))


def cell_readout(run: Any, target: CellTarget) -> Any:
    """A ``Readout`` (kind ``cell``) of ``C`` as an affine functional of the residual entering
    the cell's layer at its row: with no v norm, ``v_g = W_V^g (rho gamma_l * h) + b_V^g`` with
    ``h = t<row>.L<layer>.h`` and ``rho`` its input-norm scale, so
    ``C = c . h + bias`` with ``c = rho_0 gamma_l * (W_V^g)^T W_g^T d`` at the native rho_0 and
    ``bias = d . W_g b_V^g`` (0 without a V bias, e.g. Qwen3; Qwen2 has one). The bias cancels
    in every difference, so ``hop_edge`` uses ``c`` alone (derived-exact). ``native`` is ``C``
    read from the cache cell."""
    from ..measure.readout import Readout, layer_module

    module = layer_module(run.adapter, target.layer)
    if getattr(module.self_attn, "v_norm", None) is not None:
        raise Refusal("cell readout: the model normalises V (not an affine functional)")
    dh = run.adapter.head_dim
    direction = _cell_direction(run, target)
    rows = slice(target.kv * dh, (target.kv + 1) * dh)
    w_v = f64(module.self_attn.v_proj.weight)[rows]                                   # (dh, d)
    b_v = getattr(module.self_attn.v_proj, "bias", None)
    bias = 0.0 if b_v is None else float(direction @ f64(b_v)[rows])
    norm = module.input_layernorm
    gamma, eps = f64(norm.weight).reshape(-1), float(norm.variance_epsilon)
    h = f64(run.read(f"t{target.row}.L{target.layer}.h")).reshape(-1)
    rho = float((h.pow(2).mean() + eps) ** -0.5)
    vector = rho * gamma * (w_v.T @ direction)
    return Readout("cell", target.text, target.row, target, layer=target.layer, port="h",
                   vector=vector, rho=rho, bias=bias,
                   native=cell_value(run, target, direction), native_authority=MEASURED,
                   premises=["v = W_V^g n + b_V^g with n = rho gamma h: no v norm (checked); "
                             "the V bias enters only as the constant bias",
                             "rho of the cell layer's input norm at the native state"])


def hop_edge(run: Any, edited: Any, reader: Any, *, cell_layer: int, top_neurons: int = 8,
             spectral: bool = False, top_bins: int = 32, seed: int = 0,
             cache: dict | None = None, neurons: bool = True) -> dict[str, Any]:
    """The exact hop ladder of a finite cell edit at the consumer's row.

    With a ``cell`` reader (``cell_readout``) the consumer is a value cell's content at an
    intermediate row and layer: the ladder runs over layers ``cell_layer .. reader.layer - 1``
    at that row, the native delta is the change of ``C`` read from the two caches, and the
    norm term uses the cell layer's input norm.

    ``run`` is the native run and ``edited`` the same prompt with the cell edit staged and run
    natively to the consumer's logits; ``reader`` the native scalar ``Readout`` (``c``, native
    rho). ``Delta M_native = c.delta + sum_l c.Delta m_l + sum_{l>cell} c.Delta o_l + Delta_norm
    + Delta_round``: ``delta`` = the change of the cell layer's attention write at the row,
    ``Delta m_l`` / ``Delta o_l`` the captured MLP and attention-write changes (re-reads), the
    norm term ``(rho_1 - rho_0) w . h_out,1`` (exact finite RMS identity) and the rounding the
    measured remainder. Per neuron (finite SwiGLU identity, exact): ``Delta f_i = b0 Delta s +
    s0 Delta b + Delta s Delta b`` on the captured ``sg`` and ``u``; effect ``c . W_down[:, i]
    Delta f_i`` (P15); the top ``top_neurons`` by |effect| per layer are listed and the rest
    summed. ``linear`` is the one-layer Jacobian term on the layer's actual input change (P14,
    derived-local), never the effect; ``nonlinear = exact - linear``. With ``spectral`` the
    ``Delta a`` of every neuron is split over channel-DFT bins by Parseval and the top
    ``top_bins`` bins' share of the |effect|-weighted credit is reported against the same share
    under a random channel permutation and against the neuron basis at the same unit fraction.
    ``cache``: a dict the caller keeps across calls on the same model; it holds, per layer, the
    consumer's ``c . W_down`` (keyed by the bytes of ``c``) and the spectral permutation. The
    float64 gate/up weights (and their channel rfft) are cast for one layer at a time and
    dropped before the next, so the float64 peak is one layer's matrices, not every layer's
    (the same full-matrix float64 operations, so the same values).
    ``neurons=False``: the layer terms only (direct, captured MLP writes, re-reads, norm,
    rounding) from the two runs' ports; no MLP weight is read (no float64 weight copies), so the
    per-neuron split, ``exact``/``linear`` per layer and ``spectral`` are omitted.
    """
    torch = _torch()
    from ..measure.readout import layer_module

    if reader is None or not (reader.scalar or reader.kind == "cell"):
        raise Refusal("hop_edge needs a scalar consumer (a margin, a logit or a cell)")
    j, layers = reader.row, run.adapter.layers
    top_layer = reader.layer if reader.kind == "cell" else None
    end = layers if top_layer is None else top_layer
    if not 0 <= cell_layer < end:
        raise Refusal(f"cell layer {cell_layer} is not below the consumer's layer {end}")
    c = f64(reader.vector).reshape(-1)

    def port(r, layer, name):
        return f64(r.read(f"t{j}.L{layer}.{name}")).reshape(-1)

    def margin(r):
        if top_layer is not None:
            return cell_value(r, reader.target)
        logits = r.read(f"t{j}.logits").reshape(-1)
        t = reader.target
        return float(f64(logits[t.a]) - f64(logits[t.b])) if isinstance(t, Margin) else \
            float(f64(logits[t.i]))

    native_delta = margin(edited) - margin(run)
    direct = float(c @ (port(edited, cell_layer, "o") - port(run, cell_layer, "o")))
    upstream = float(c @ (port(edited, cell_layer, "h") - port(run, cell_layer, "h")))
    gen = torch.Generator().manual_seed(seed)
    cache = {} if cache is None else cache

    c_key = hashlib.sha256(c.contiguous().numpy().tobytes()).hexdigest()

    def consumer_down(layer, module):
        """``c @ W_down`` (float64, full matrix), the only use of ``W_down`` here."""
        key = ("cd", layer, c_key)
        if key not in cache:
            cache[key] = c @ f64(module.mlp.down_proj.weight)   # the cast is dropped here
        return cache[key]

    def spectra(layer, gate):
        key = ("perm", layer, seed)
        if key not in cache:
            cache[key] = torch.randperm(gate.shape[1], generator=gen)
        perm = cache[key]
        return torch.fft.rfft(gate, dim=1), perm, torch.fft.rfft(gate[:, perm], dim=1)
    mlp, reread, closure_sum = [], [], direct + upstream
    for layer in range(cell_layer, end):
        module = layer_module(run.adapter, layer)
        if layer > cell_layer:
            d_o = float(c @ (port(edited, layer, "o") - port(run, layer, "o")))
            reread.append({"layer": layer, "effect": num(d_o, EXACT, "P07"),
                           "meaning": "c . Delta o at the consumer row: later heads re-reading "
                                      "changed rows, not an MLP path"})
            closure_sum += d_o
        if not neurons:
            captured = float(c @ (port(edited, layer, "m") - port(run, layer, "m")))
            closure_sum += captured
            mlp.append({"layer": layer, "captured": num(captured, MEASURED)})
            continue
        g0, g1 = port(run, layer, "g"), port(edited, layer, "g")
        s0, s1 = port(run, layer, "sg"), port(edited, layer, "sg")
        b0, b1 = port(run, layer, "u"), port(edited, layer, "u")
        ds, db = s1 - s0, b1 - b0
        terms = torch.stack([b0 * ds, s0 * db, ds * db])           # (3, d_ff)
        df = terms.sum(0)
        gate, up = f64(module.mlp.gate_proj.weight), f64(module.mlp.up_proj.weight)
        cd = consumer_down(layer, module)                           # (d_ff,)
        effect = cd * df
        exact = float(effect.sum())
        captured = float(c @ (port(edited, layer, "m") - port(run, layer, "m")))
        closure_sum += captured
        # one-layer Jacobian on the actual input change (P14)
        r0, r1 = port(run, layer, "r"), port(edited, layer, "r")
        norm = module.post_attention_layernorm
        gamma_l, eps = f64(norm.weight).reshape(-1), float(norm.variance_epsilon)
        rho0 = float((r0.pow(2).mean() + eps) ** -0.5)
        dr = r1 - r0
        dn_lin = gamma_l * (rho0 * dr - (rho0 ** 3 / dr.numel()) * float(r0 @ dr) * r0)
        da_lin, db_lin = gate @ dn_lin, up @ dn_lin
        linear = float((cd * (b0 * _silu_prime(g0) * da_lin + s0 * db_lin)).sum())
        dn_true = port(edited, layer, "n") - port(run, layer, "n")
        den = float(dn_true.norm() * dn_lin.norm())
        da_true = g1 - g0
        da_den = float(da_true.norm() * da_lin.norm())
        order = effect.abs().argsort(descending=True)
        top = order[:top_neurons]
        rest = order[top_neurons:]
        listed = [{"name": f"L{layer}.f{int(i)}", "da": num(float(g1[i] - g0[i]), EXACT),
                   "db": num(float(db[i]), EXACT), "df": num(float(df[i]), EXACT),
                   "b0_ds": num(float(terms[0, i]), EXACT),
                   "s0_db": num(float(terms[1, i]), EXACT),
                   "ds_db": num(float(terms[2, i]), EXACT),
                   "effect": num(float(effect[i]), EXACT, "P15")} for i in top]
        entry = {"layer": layer,
                 "exact": num(exact, EXACT, "P15"),
                 "captured": num(captured, MEASURED),
                 "down_rounding": num(captured - exact, MEASURED),
                 "linear": num(linear, "derived-local", "P14"),
                 "nonlinear": num(exact - linear, EXACT),
                 "shared_gate": num(float((g1 - g0).mean()), EXACT),
                 "input_linearity": {
                     "cos_dn": num(float(dn_true @ dn_lin) / den if den else 0.0, EXACT),
                     "norm_ratio_dn": num(float(dn_lin.norm() / dn_true.norm())
                                          if float(dn_true.norm()) else 0.0, EXACT),
                     "cos_da": num(float(da_true @ da_lin) / da_den if da_den else 0.0, EXACT),
                     "meaning": "the Jacobian input change (J_RMS Delta r, G J_RMS Delta r) "
                                "against the captured Delta n and Delta a"},
                 "neurons": listed,
                 "omitted": {"count": int(rest.numel()),
                             "effect": num(float(effect[rest].sum()), EXACT, "P15")},
                 "top_share": num(float(effect[top].abs().sum() / effect.abs().sum())
                                  if float(effect.abs().sum()) else 0.0, EXACT)}
        if spectral:
            dn = dn_true
            wabs = effect.abs()
            gw, perm, pgw = spectra(layer, gate)
            parts = _rfft_parts(gate, dn, gw)                        # (d_ff, bins)
            credit = (wabs[:, None] * parts.abs()).sum(0)
            pparts = _rfft_parts(None, dn[perm], pgw)
            pcredit = (wabs[:, None] * pparts.abs()).sum(0)
            bins = credit.numel()
            k_neurons = max(1, round(top_bins / bins * effect.numel()))
            spec = torch.fft.rfft(dn).abs().pow(2)
            pspec = torch.fft.rfft(dn[perm]).abs().pow(2)

            def share(x, k):
                return float(x.sort(descending=True).values[:k].sum() / x.sum()) if float(
                    x.sum()) else 0.0
            entry["spectral"] = {
                "bins": bins, "top_bins": top_bins, "neurons_at_same_fraction": k_neurons,
                "parseval_max_error": num(float((parts.sum(1) - (gate @ dn)).abs().max()),
                                          MEASURED),
                "credit_top_bins_share": num(share(credit, top_bins), EXACT),
                "credit_top_bins_share_permuted": num(share(pcredit, top_bins), EXACT),
                "neuron_top_share_same_fraction": num(share(wabs, k_neurons), EXACT),
                "energy_top_bins_share": num(share(spec, top_bins), EXACT),
                "energy_top_bins_share_permuted": num(share(pspec, top_bins), EXACT),
                "meaning": "Parseval split of each neuron's Delta a over channel-rfft bins of "
                           "Delta n, weighted by |effect|; permuted = same with a random channel "
                           "order; neuron share = top neurons at the same unit fraction"}
        mlp.append(entry)
    if top_layer is None:
        last = layers - 1
        h1, h0 = port(edited, last, "h_out"), port(run, last, "h_out")
        final = getattr(run.adapter.backbone, run.adapter.spec.final_norm)
    else:
        h1, h0 = port(edited, top_layer, "h"), port(run, top_layer, "h")
        final = layer_module(run.adapter, top_layer).input_layernorm
    eps_f = float(final.variance_epsilon)
    rho_0 = float((h0.pow(2).mean() + eps_f) ** -0.5)
    rho_1 = float((h1.pow(2).mean() + eps_f) ** -0.5)
    norm_term = (rho_1 - rho_0) / rho_0 * float(c @ h1)
    residual_gap = float(c @ (h1 - h0)) - closure_sum
    total = closure_sum + norm_term
    mlp_total = sum(e["captured"]["value"] for e in mlp)
    reread_total = sum(e["effect"]["value"] for e in reread)

    def share_of(x):
        if not native_delta:
            return {"state": "unresolved", "reason": "native delta 0"}
        return num(x / native_delta, MEASURED)
    return {
        "consumer": {"native_delta": num(native_delta, MEASURED), "kind": reader.kind,
                     "text": reader.text},
        "direct": num(direct, EXACT, "P19"),
        "upstream": num(upstream, EXACT, "P07"),
        "mlp": mlp, "reread": reread,
        "norm": num(norm_term, EXACT),
        "residual_add_rounding": num(residual_gap, MEASURED),
        "rounding": num(native_delta - total - residual_gap, MEASURED),
        "closure": {"sum_of_terms": num(total + residual_gap, MEASURED),
                    "gap": num(native_delta - total - residual_gap, MEASURED)},
        "shares": {"direct": share_of(direct), "mlp": share_of(mlp_total),
                   "reread": share_of(reread_total), "norm": share_of(norm_term),
                   "meaning": "each exact term over the native delta; signed"},
        "totals": {"mlp": num(mlp_total, MEASURED), "reread": num(reread_total, EXACT),
                   "mlp_exact": num(sum(e["exact"]["value"] for e in mlp), EXACT) if neurons
                   else {"state": "not computed", "reason": "neurons=False"},
                   "mlp_linear": num(sum(e["linear"]["value"] for e in mlp), "derived-local")
                   if neurons else {"state": "not computed", "reason": "neurons=False"}},
    }


def gate_switch_forecast(run: Any, edited: Any, reader: Any, *, cell_layer: int,
                         ks: tuple[int, ...] = (8, 32, 128), switch_layers: Any = None,
                         cache: dict | None = None) -> dict[str, Any]:
    """First-order forecasts of a cell edit's consumer change, with and without exact gate
    switches (the ``hop_edge`` ladder's ``linear``).

    Same runs as ``hop_edge`` (``run`` native, ``edited`` with the cell edit, both run to the
    consumer's logits; ``reader`` a margin or logit ``Readout``). Per MLP layer ``l >= cell_layer``
    at the consumer row, from the base run's ports ``r0, g0, u0, sg0`` and the weights:

    * ``F1`` = ``direct + sum_l c . W_down df_lin``: ``df_lin = b0 silu'(g0) da + s0 db`` with
      ``(da, db) = (W_gate, W_up) J_RMS(r0) Delta r`` on the layer's ACTUAL input change (P14,
      derived-local): the hop-math first-order total (direct + linear MLP).
    * ``F2[k]`` = F1 with the ``k`` neurons per layer of largest ``|da|`` given the exact finite
      SwiGLU of their Jacobian-predicted input: ``silu(g0 + da)(b0 + db) - s0 b0`` (no residual
      recomputation; the inputs are still the actual ``Delta r``).
    * ``F3[k]`` = the chained, passive version: the residual change at the row starts as the
      cell layer's own attention write ``Delta o`` (exact, the direct term) and each layer's MLP
      forecast (``F2``-style with ``k`` exact gates) is fed forward into the next layer's input;
      later attention re-reads are not forecast (zero), so nothing native downstream of the edit
      is used. ``F3`` = ``c . (Delta o_cell + sum_l Delta m_l^F3)``.

    ``switch_layers`` (default every layer from ``cell_layer``) restricts where the exact gates
    are applied (elsewhere ``k = 0``). Returns the three forecasts, the native delta, the per-layer
    ``F1``/``F2`` MLP terms, and the per-layer count of base-run gate sign switches
    (``sign(g1) != sign(g0)``) as measured on the edited run."""
    torch = _torch()
    from ..measure.readout import layer_module

    if reader is None or not reader.scalar:
        raise Refusal("gate_switch_forecast needs a scalar consumer (a margin or a logit)")
    j, layers = reader.row, run.adapter.layers
    if not 0 <= cell_layer < layers:
        raise Refusal(f"cell layer {cell_layer} outside 0..{layers - 1}")
    c = f64(reader.vector).reshape(-1)
    t = reader.target
    del cache  # accepted for compatibility; nothing is cached (float64 weights per layer)

    def port(r, layer, name):
        return f64(r.read(f"t{j}.L{layer}.{name}")).reshape(-1)

    def margin(r):
        lg = r.read(f"t{j}.logits").reshape(-1)
        return float(f64(lg[t.a]) - f64(lg[t.b])) if isinstance(t, Margin) else float(f64(lg[t.i]))

    def weights(layer, module):
        """This layer's float64 gate/up/down (cast per layer, never kept across layers)."""
        return (f64(module.mlp.gate_proj.weight), f64(module.mlp.up_proj.weight),
                f64(module.mlp.down_proj.weight))

    allowed = set(range(cell_layer, layers) if switch_layers is None else switch_layers)
    native_delta = margin(edited) - margin(run)
    d_o = port(edited, cell_layer, "o") - port(run, cell_layer, "o")
    direct = float(c @ d_o)
    f1, f2 = direct, {k: direct for k in ks}
    chain = {k: d_o.clone() for k in (0, *ks)}          # Delta residual (F3), per k
    rows = []
    for layer in range(cell_layer, layers):
        module = layer_module(run.adapter, layer)
        gate, up, down = weights(layer, module)
        norm = module.post_attention_layernorm
        gamma_l, eps = f64(norm.weight).reshape(-1), float(norm.variance_epsilon)
        r0 = port(run, layer, "r")
        g0, b0, s0 = port(run, layer, "g"), port(run, layer, "u"), port(run, layer, "sg")
        rho0 = float((r0.pow(2).mean() + eps) ** -0.5)
        cd = c @ down

        def mlp_change(dr, k):
            dn = gamma_l * (rho0 * dr - (rho0 ** 3 / dr.numel()) * float(r0 @ dr) * r0)
            da, db = gate @ dn, up @ dn
            df = b0 * _silu_prime(g0) * da + s0 * db
            if k and layer in allowed:
                top = da.abs().argsort(descending=True)[:k]
                g1 = g0[top] + da[top]
                df[top] = torch.nn.functional.silu(g1) * (b0[top] + db[top]) - s0[top] * b0[top]
            return df

        dr = port(edited, layer, "r") - r0
        df1 = mlp_change(dr, 0)
        term1 = float(cd @ df1)
        f1 += term1
        entry = {"layer": layer, "F1": num(term1, "derived-local", "P14"), "F2": {}}
        for k in ks:
            term = float(cd @ mlp_change(dr, k))
            f2[k] += term
            entry["F2"][str(k)] = num(term, "derived-local")
        for k, vec in chain.items():                  # re-reads of later layers: not forecast
            chain[k] = vec + down @ mlp_change(vec, k)
        g1n = port(edited, layer, "g")
        entry["gate_sign_switches"] = int(((g1n > 0) != (g0 > 0)).sum())
        entry["captured"] = num(float(c @ (port(edited, layer, "m") - port(run, layer, "m"))),
                                MEASURED)
        rows.append(entry)

    def ratio(x):
        return num(x / native_delta, MEASURED) if native_delta else None
    f3 = {k: float(c @ v) for k, v in chain.items()}
    return {"consumer": {"native_delta": num(native_delta, MEASURED), "text": reader.text},
            "direct": num(direct, EXACT, "P19"),
            "F1": num(f1, "derived-local"), "F1_ratio": ratio(f1),
            "F2": {str(k): num(v, "derived-local") for k, v in f2.items()},
            "F2_ratio": {str(k): ratio(v) for k, v in f2.items()},
            "F3": {str(k): num(v, "derived-local") for k, v in f3.items()},
            "F3_ratio": {str(k): ratio(v) for k, v in f3.items()},
            "layers": rows,
            "meaning": "F1 first order on actual layer inputs (direct + linear MLP); F2[k] the k "
                       "largest |Jacobian Delta g| gates per layer exact; F3[k] chained from the "
                       "direct write, re-reads not forecast"}


__all__ = ["gate_switch_forecast", "hop_edge"]
