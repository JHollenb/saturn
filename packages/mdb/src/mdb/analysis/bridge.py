"""Bridge and channel instruments for a batched Llama-family forward (organism studies v1-v5, 2026-11-16/17).

These are the verbs that decided the organism results, lifted out of the study drivers so a session can call them
on any small Llama-type HF model (eager, MHA or GQA with equal heads), optionally under a structural attention mask.

Sites (strings):
    ``t{r}.h{lev}``      residual stream at row r entering layer lev (lev 0 = token embedding, lev L = after the last
                         layer); an edit there reaches layers >= lev.
    ``t{r}.L{l}.v{h}``   value vector of head h at layer l, row r (what other rows read from r at layer l through head h).

Verbs:
    ``Fwd(model, allow=None)``   batched functional forward over the model's weights with ``edit``/``hold``/``capture``;
                                 matches HF logits to ~1e-5 (fp32).
    ``capture(fwd, ids, sites)`` -> {site: [N, d]}.
    ``transplant(fwd, base, donor, site, rows, y, yd)``  donor value at one site into the base run. Per answer row:
                                 effect (|dM| >= 0.5), transfer (argmax becomes the donor's answer), median fraction of
                                 the margin moved, M = logit[y] - logit[y_donor]. Use many donors per base (16 by
                                 default in ``pairs``): one donor misses a large share of real uses (MEASURED .14-.25
                                 on binaries, .01-.10 on organisms, .50 on Qwen).
    ``paired(fwd, base, donor, site, rows, y, yd)``  total effect vs frozen-selection effect (every attention pattern
                                 from the first layer the edit reaches held at the base's). ``ratio`` = median
                                 frozen/total over items with an effect. Content-carried value ~1.0 (organisms
                                 .96-1.05); a value used as an address (it chooses where attention reads) ~0
                                 (.04-.05 on an organism built to use it so). ``channel`` turns the ratio into a word.
    ``class_swap(...)``          class mean-difference swap at a site: site += sum_k sign_k (mean over prompts of the
                                 donor's class_k - mean of the base's class_k), means excluding prompts of the same
                                 input. Swapping a *class* (b, or one answer) instead of the whole value separates
                                 what the readers use.
    ``bridge_verdict(...)``      per site, for a shared row read by several answer rows (consumers): b swap, null swap
                                 (b of a permuted input: same collision structure, unrelated to the computation),
                                 each answer's own swap, answer-sum swap and the gap b - answer-sum, and a verdict:
                                   not read        b swap joint < .5
                                   side by side    read, and each answer's own swap moves its consumer within .25 of
                                                   the b swap (the row holds the answers precomputed)
                                   abstract        read, own swaps fall >= .25 short of the b swap, and the answer-sum
                                                   swap falls >= .25 short of the b swap jointly (b beyond the answers
                                                   is read)
                                   joint answers   read, own swaps short, gap < .25 (the answers' subspace read jointly)
                                 ``unreliable`` is set when the null swap transfers > .05.
    ``pairs(groups, cls, n, rng, differ=())``  base/donor index pairs with different ``cls`` (and different values for
                                 every array in ``differ``), ``n`` donors per base.

Validated (MEASURED, single seed) on small trained organisms whose mechanism was fixed by design, one per verdict
(side by side, abstract, not read although b decodes at 1.0 and passes novelty, address-carried): each verdict
reproduced the study's label, and the paired ratio separated content (.96-1.05) from address (.04-.05). The
thresholds are the studies' sealed thresholds. Decodable != used: a probe or novelty pass alone never implies a read.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

RULE = ("not read: b swap joint < .5; side by side: read and every own-answer swap >= b swap - .25 on its consumer; "
        "abstract: read, every own swap < b swap - .25 and b joint - answer-sum joint >= .25; joint answers: read, own "
        "swaps short, gap < .25; unreliable: null swap > .05")
SITE = re.compile(r"^t(\d+)\.(?:h(\d+)|L(\d+)\.v(\d+))$")


def _torch():
    import torch

    return torch


def parse(site: str) -> tuple:
    m = SITE.match(site)
    if not m:
        raise ValueError(f"site {site!r}: use 't{{r}}.h{{lev}}' or 't{{r}}.L{{l}}.v{{h}}'")
    r, lev, l, h = m.groups()
    return ("h", int(r), int(lev), None) if lev is not None else ("v", int(r), int(l), int(h))


def _rms(x, w, eps):
    torch = _torch()
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _rot(x):
    torch = _torch()
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Fwd:
    """Batched functional forward of a Llama-family HF model. ``allow``: [L, T, T] or [T, T] bool structural mask
    (query row may attend to key row), None = causal."""

    def __init__(self, model: Any, allow: Any = None):
        torch = _torch()
        self.m = model
        c = model.config
        self.L, self.H = c.num_hidden_layers, c.num_attention_heads
        self.KV = getattr(c, "num_key_value_heads", self.H) or self.H
        self.hd = getattr(c, "head_dim", None) or c.hidden_size // self.H
        self.eps = c.rms_norm_eps
        self.layers = model.model.layers
        a = None if allow is None else torch.as_tensor(np.asarray(allow, bool))
        self.allow = None if a is None else (a if a.dim() == 3 else a[None].expand(self.L, *a.shape))
        self._cs: dict = {}

    def _mask(self, T, device):
        torch = _torch()
        a = (torch.ones(T, T, dtype=torch.bool).tril()[None].expand(self.L, T, T) if self.allow is None
             else self.allow[:, :T, :T])
        return torch.zeros(a.shape, device=device).masked_fill(~a.to(device), float("-inf"))

    def __call__(self, ids, edit=None, hold=None, capture=False):
        """ids [B, T] long. edit(kind, layer, t) -> t for kind in v [B,H,T,hd] / p [B,H,T,T] / h_in (residual entering
        the layer, [B,T,D]; layer L = final residual). hold {layer: p}. capture=True -> dict with h (list of L+1
        residuals), v, p, logits."""
        torch = _torch()
        with torch.no_grad():
            ids = torch.as_tensor(ids)
            B, T = ids.shape
            h = self.m.model.embed_tokens(ids)
            key = (T, str(h.device))
            if key not in self._cs:
                self._cs[key] = self.m.model.rotary_emb(h, torch.arange(T, device=h.device)[None])
            cos, sin = (t[:, None] for t in self._cs[key])
            mask = self._mask(T, h.device)
            cap = {"h": [], "v": [], "p": []} if capture else None
            rep = self.H // self.KV
            for l, lay in enumerate(self.layers):
                if edit is not None:
                    h = edit("h_in", l, h)
                if capture:
                    cap["h"].append(h)
                at = lay.self_attn
                x = _rms(h, lay.input_layernorm.weight, self.eps)
                q = at.q_proj(x).view(B, T, self.H, self.hd).transpose(1, 2)
                k = at.k_proj(x).view(B, T, self.KV, self.hd).transpose(1, 2)
                v = at.v_proj(x).view(B, T, self.KV, self.hd).transpose(1, 2)
                if hasattr(at, "q_norm"):
                    q, k = at.q_norm(q), at.k_norm(k)
                q, k = q * cos + _rot(q) * sin, k * cos + _rot(k) * sin
                if rep > 1:
                    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
                if edit is not None:
                    v = edit("v", l, v)
                s = (q @ k.transpose(-1, -2)) * self.hd ** -0.5 + mask[l]
                p = torch.softmax(s.float(), dim=-1).to(q.dtype)
                if hold is not None and l in hold:
                    p = hold[l]
                if edit is not None:
                    p = edit("p", l, p)
                if capture:
                    cap["v"].append(v)
                    cap["p"].append(p)
                h = h + at.o_proj((p @ v).transpose(1, 2).reshape(B, T, self.H * self.hd))
                x2 = _rms(h, lay.post_attention_layernorm.weight, self.eps)
                h = h + lay.mlp.down_proj(torch.nn.functional.silu(lay.mlp.gate_proj(x2)) * lay.mlp.up_proj(x2))
            if edit is not None:
                h = edit("h_in", self.L, h)
            if capture:
                cap["h"].append(h)
            logits = self.m.lm_head(_rms(h, self.m.model.norm.weight, self.eps))
            if capture:
                cap["logits"] = logits
                return cap
            return logits


def _value(cap, s):
    k, r, l, h = s
    return cap["h"][l][:, r] if k == "h" else cap["v"][l][:, h, r]


def _setter(s, value=None, delta=None):
    k, r, l, h = s

    def edit(kind, layer, t):
        if (k == "h" and (kind != "h_in" or layer != l)) or (k == "v" and (kind != "v" or layer != l)):
            return t
        t = t.clone()
        if k == "h":
            t[:, r] = value if delta is None else t[:, r] + delta
        else:
            t[:, h, r] = value if delta is None else t[:, h, r] + delta
        return t
    return edit


def capture(fwd: Fwd, ids, sites) -> dict:
    cap = fwd(ids, capture=True)
    return {s: _value(cap, parse(s)) for s in sites}


def _margin(lg, rows, y, yd):
    torch = _torch()
    y, yd = torch.as_tensor(np.asarray(y)), torch.as_tensor(np.asarray(yd))
    lr = lg[:, rows]                                                    # [B, C, V]
    return lr.gather(-1, y[..., None])[..., 0] - lr.gather(-1, yd[..., None])[..., 0], lr.argmax(-1)


def _summ(M0, M1, Md, top, yd):
    torch = _torch()
    dM, D = M1 - M0, Md - M0
    frac = dM / torch.where(D.abs() > 1e-6, D, torch.ones_like(D))
    tr = (top == torch.as_tensor(np.asarray(yd)))
    eff = dM.abs() >= 0.5
    return {"transfer": tr.float().mean(0).tolist(), "joint": float(tr.all(1).float().mean()),
            "effect": eff.float().mean(0).tolist(), "median_frac": frac.median(0).values.tolist(), "n": int(len(M0))}


def transplant(fwd: Fwd, base, donor, site: str, rows, y, yd) -> dict:
    """base/donor ids [N, T] (aligned rows); y/yd [N, C] correct answers of base and donor at ``rows``."""
    s = parse(site)
    cb, cd = fwd(base, capture=True), fwd(donor, capture=True)
    M0, _ = _margin(cb["logits"], rows, y, yd)
    Md, _ = _margin(cd["logits"], rows, y, yd)
    lg = fwd(base, edit=_setter(s, value=_value(cd, s)))
    M1, top = _margin(lg, rows, y, yd)
    return {"site": site, **_summ(M0, M1, Md, top, yd)}


def paired(fwd: Fwd, base, donor, site: str, rows, y, yd) -> dict:
    torch = _torch()
    s = parse(site)
    cb, cd = fwd(base, capture=True), fwd(donor, capture=True)
    M0, _ = _margin(cb["logits"], rows, y, yd)
    ed = _setter(s, value=_value(cd, s))
    Mt, top = _margin(fwd(base, edit=ed), rows, y, yd)
    first = s[2]
    hold = {l: cb["p"][l] for l in range(first, fwd.L)}
    Mf, _ = _margin(fwd(base, edit=ed, hold=hold), rows, y, yd)
    dt, df = Mt - M0, Mf - M0
    eff = dt.abs() >= 0.5
    ratio = (df[eff] / dt[eff]).median().item() if bool(eff.any()) else None
    return {"site": site, "total_dM_median": dt.median(0).values.tolist(),
            "frozen_dM_median": df.median(0).values.tolist(), "ratio": ratio, "n_effect": int(eff.sum()),
            "channel": channel(ratio), "transfer": (top == torch.as_tensor(np.asarray(yd))).float().mean(0).tolist()}


def channel(ratio) -> str:
    if ratio is None:
        return "no effect"
    if ratio >= 0.8:
        return "content (value carried; selections unchanged)"
    if ratio <= 0.2:
        return "address (the edit acts by moving attention selections)"
    return "mixed"


def pairs(groups, cls, n: int = 16, rng=None, differ=()) -> tuple[np.ndarray, np.ndarray]:
    """For each prompt i, up to n donor prompts j with groups[j] != groups[i], cls[j] != cls[i] and arr[j] != arr[i]
    for every arr in ``differ`` (arr [N] or [N, C]: every column must differ). Returns (base_idx, donor_idx)."""
    rng = np.random.default_rng(0) if rng is None else rng
    groups, cls = np.asarray(groups), np.asarray(cls)
    bi, di = [], []
    for i in range(len(cls)):
        ok = (groups != groups[i]) & (cls != cls[i])
        for arr in differ:
            arr = np.asarray(arr)
            d = arr != arr[i]
            ok &= d.all(1) if d.ndim == 2 else d
        cand = np.where(ok)[0]
        if len(cand):
            pick = rng.choice(cand, min(n, len(cand)), replace=False)
            bi += [i] * len(pick)
            di += pick.tolist()
    return np.asarray(bi), np.asarray(di)


def class_swap(fwd: Fwd, ids, groups, classes: dict, base_idx, donor_idx, site: str, combo, rows, cap=None):
    """Argmax at ``rows`` [P, C] after site += sum_k sign_k (mean_{classes[k] == class of donor} - mean_{... of base}),
    over the prompts ``ids`` (the grid), excluding prompts whose group equals the base's/donor's. combo: [(name, sign)].
    Also returns valid [P] (every class has other members and differs between base and donor)."""
    torch = _torch()
    s = parse(site)
    X = _value(cap if cap is not None else fwd(ids, capture=True), s)
    groups = np.asarray(groups)
    _, ginv = np.unique(groups, return_inverse=True)
    g = torch.as_tensor(ginv)
    bi, di = torch.as_tensor(base_idx), torch.as_tensor(donor_idx)
    delta = torch.zeros(len(bi), X.shape[1])
    valid = torch.ones(len(bi), dtype=torch.bool)
    for name, sign in combo:
        c = torch.as_tensor(np.unique(np.asarray(classes[name]), return_inverse=True)[1])
        Sc = torch.zeros(int(c.max()) + 1, X.shape[1]).index_add_(0, c, X)
        nc = torch.bincount(c).float()
        # same-class sums over the grid minus this input's own prompts (prompts of one group share a class)
        cb, cd = c[bi], c[di]
        gb, gd = g[bi], g[di]
        same_b = (c[None, :] == cb[:, None]) & (g[None, :] == gb[:, None])
        same_d = (c[None, :] == cd[:, None]) & (g[None, :] == gd[:, None])
        own_b, nb_own = same_b.float() @ X, same_b.float().sum(1)
        own_d, nd_own = same_d.float() @ X, same_d.float().sum(1)
        nb, nd = nc[cb] - nb_own, nc[cd] - nd_own
        valid &= (nb > 0) & (nd > 0) & (cb != cd)
        mu_b = (Sc[cb] - own_b) / nb.clamp(min=1)[:, None]
        mu_d = (Sc[cd] - own_d) / nd.clamp(min=1)[:, None]
        delta += sign * (mu_d - mu_b)
    delta = delta * valid[:, None]
    lg = fwd(torch.as_tensor(np.asarray(ids))[bi], edit=_setter(s, delta=delta))
    return lg[:, rows].argmax(-1), valid


def bridge_verdict(fwd: Fwd, ids, groups, b, answers, y_tok, rows, sites, n_donors: int = 4, seed: int = 0,
                   max_pairs: int = 2048) -> dict:
    """ids [N, T] grid prompts (several prompts per input, e.g. fillers); groups [N] input id (x); b [N] bridge class;
    answers [N, C] answer class per consumer; y_tok [N, C] correct answer token per consumer row (``rows``).
    Pairs: each prompt with ``n_donors`` donors of a different input, different b and every answer different."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    groups, b, answers, y_tok = (np.asarray(a) for a in (groups, b, answers, y_tok))
    C = answers.shape[1]
    perm = rng.permutation(int(groups.max()) + 1)
    bx = {int(gg): int(bb) for gg, bb in zip(groups, b)}
    null = np.array([bx.get(int(perm[gg]), -1) for gg in groups])
    classes = {"b": b, "null": null, **{f"a{c}": answers[:, c] for c in range(C)}}
    combos = {"b": [("b", 1)], "null": [("null", 1)], **{f"a{c}": [(f"a{c}", 1)] for c in range(C)}}
    if C >= 2:
        combos["asum"] = [(f"a{c}", 1) for c in range(C)]
    bi, di = pairs(groups, b, n_donors, rng, differ=(answers,))
    if len(bi) > max_pairs:
        keep = rng.choice(len(bi), max_pairs, replace=False)
        bi, di = bi[keep], di[keep]
    cap = fwd(ids, capture=True)
    yd = torch.as_tensor(y_tok[di])
    out = {}
    for site in sites:
        rec = {}
        for name, co in combos.items():
            top, valid = class_swap(fwd, ids, groups, classes, bi, di, site, co, rows, cap=cap)
            v = valid.numpy()
            tr = (top == yd).numpy()[v]
            rec[name] = {"transfer": tr.mean(0).round(3).tolist() if v.any() else None,
                         "joint": float(tr.all(1).mean().round(3)) if v.any() else None, "n": int(v.sum())}
        sb, sbj = rec["b"]["transfer"], rec["b"]["joint"]
        own = [rec[f"a{c}"]["transfer"][c] if rec[f"a{c}"]["transfer"] else None for c in range(C)]
        asum = rec.get("asum", {}).get("joint")
        nullmax = max(rec["null"]["transfer"]) if rec["null"]["transfer"] else None
        read = sbj is not None and sbj >= 0.5
        side = read and all(o is not None and o >= sb[c] - 0.25 for c, o in enumerate(own))
        short = read and all(o is not None and o < sb[c] - 0.25 for c, o in enumerate(own))
        gap = None if (asum is None or sbj is None) else round(sbj - asum, 3)
        if not read:
            verdict = "not read"
        elif side:
            verdict = "side by side"
        elif short and gap is not None and gap >= 0.25:
            verdict = "abstract"
        elif short:
            verdict = "joint answers"
        else:
            verdict = "mixed"
        out[site] = {"swaps": rec, "b_joint": sbj, "own": own, "answer_sum_joint": asum, "gap": gap,
                     "null_max": nullmax, "unreliable": nullmax is not None and nullmax > 0.05, "verdict": verdict}
    return {"n_pairs": int(len(bi)), "sites": out, "rule": RULE}


def attach_mask(model: Any, allow: Any) -> list:
    """Make an HF Llama-family model apply a structural attention mask ([L, T, T] or [T, T] bool) in every forward,
    including mdb's adapter, which steps decoder layers with ``attention_mask=None``: a forward pre-hook on every
    attention module replaces its ``attention_mask``. Query rows are [past, past + Tq). Returns the hook handles.
    (Organism v4 found mdb's adapter ignoring the HF mask; this hook is how v4/v5 crosschecked mdb to <= 9e-5.)"""
    torch = _torch()
    L = len(model.model.layers)
    a = torch.as_tensor(np.asarray(allow, bool))
    a = a if a.dim() == 3 else a[None].expand(L, *a.shape)
    adds = torch.zeros(a.shape).masked_fill(~a, float("-inf"))

    def make(i):
        add = adds[i]

        def pre(mod, args, kwargs):
            x = kwargs.get("hidden_states", args[0] if args else None)
            B, Tq = x.shape[0], x.shape[1]
            pkv = kwargs.get("past_key_values")
            past = int(pkv.get_seq_length(i)) if pkv is not None else 0
            m = add[past:past + Tq, :past + Tq].to(device=x.device, dtype=x.dtype)
            kwargs["attention_mask"] = m[None, None].expand(B, 1, Tq, past + Tq)
            return args, kwargs
        return pre
    return [lay.self_attn.register_forward_pre_hook(make(i), with_kwargs=True)
            for i, lay in enumerate(model.model.layers)]
