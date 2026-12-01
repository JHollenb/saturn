"""Row models: one token row computed from captured operands by the port identities.

``RowModel`` replays a row exactly (float64, with a per-stop rounding bound of the native
write); ``EmulatedRowModel`` replays it in the model dtype as the engine computes it.
``producers`` names the stops a stop's identity reads, and ``_readout_refusal``/``_rope_refusal``
refuse configurations the identities do not model. ``forecast`` seals predictions made with
these models and ``verify`` checks them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from ..numerics.accumulation import PREMISE_FAILS, accumulation
from ..numerics.finite import rope_inv_freq
from ..numerics.labels import f64
from .consumers import Refusal

U32 = 2.0 ** -24          # unit roundoff of float32, the accumulation precision
F32_SUBNORMAL = 2.0 ** -149   # spacing of float32 below its smallest normal (absolute underflow)
EXP_LIMIT = math.log(1.7976931348623157e308)   # exp() of more overflows float64 (709.78)
LIBRARY_ULPS = 4          # premise: float32 exp, rsqrt, sin, cos within 4 ulp
SILU_LIPSCHITZ = 1.1      # sup |silu'(g)| = 1.0998 (attained near g = 2.4)
F32_MAX = (2.0 - 2.0 ** -23) * 2.0 ** 127
# below g = -ln(F32_MAX) float32 exp(-g) is inf and SiLU's quotient -0, off by |g| e^g <=
# ln(F32_MAX) / F32_MAX = 2.6e-37 (doubled: the library's ulps move that edge a little)
SILU_OVERFLOW = 2 * math.log(F32_MAX) / F32_MAX
NOT_INFORMATIVE = "worst-case rounding interval not informative from"
NO_IDENTITY = {"start": "the token list is an input of the row, not a computed value"}


def _torch():
    import torch

    return torch


# Elements of a weight cast to float64 at one time by ``_affine`` (2^25 = 256 MiB). A larger
# weight (the unembedding: vocabulary x width) is multiplied a block of rows at a time, so a
# readout never holds a float64 copy of the whole matrix.
_CHUNK = 1 << 25


def _gamma(n: int, u: float) -> float:
    """``gamma_n = n u / (1 - n u)`` (Higham): relative error of an n-term float sum."""
    return n * u / (1.0 - n * u)


# --------------------------------------------------------------------------- row model


def producers(program: Any, layers: int, label: str) -> tuple[str, ...]:
    """Stops whose values the identity of stop ``label`` reads in its own token row (the key /
    value cache rows of earlier tokens aside)."""
    if label in ("start", "emb"):
        return ()
    if label == "fn":
        return (f"L{layers - 1}.h_out",)
    if label in ("logits", "sample"):
        return ("fn",) if label == "logits" else ("logits",)
    layer, port = _split(label)
    if port == "h":
        return ("emb",) if layer == 0 else (f"L{layer - 1}.h_out",)
    spec = program.spec(port)
    return tuple(f"L{layer}.{name}" for name in spec.inputs if name not in ("cache",
                                                                           "prev_layer"))


class RowModel:
    """Float64 values of the stops of one token row, each from the identity on its producers.

    ``known(label)`` returns the native tensor of a stop (``emb``, ``L<i>.<port>``, ``fn``,
    ``logits``, ``sample``) when it is to be taken as captured, else None; every other stop is
    computed from its producers. ``overrides`` maps a stop to a function ``(value, bound) ->
    (value, bound)`` applied to it (the edits of ``propagate``; bound None when unknown).
    ``past(layer, kind)`` supplies the earlier rows' cache ``(value, bound)`` (default: the run's
    cache, bound 0) and ``token()`` the row's token id ``(id, reason)`` (reason None when the id
    is certain; default: the run's token list). Both are generator functions: a value of
    another row model is read with ``yield from model.need(label)``. With ``bounds=True`` each
    value carries a per-element rounding bound (``bound(label)``; None with a reason in
    ``unbounded`` when it cannot be stated). Values use flat shapes: ``(d,)`` for residual
    ports, ``(H, d_h)`` for ``qn``/``qr``, ``(H_KV, T, d_h)`` for ``kr``, ``(H, T)`` for
    ``s``/``p``, ``()`` for ``sample``.

    Evaluation is iterative: every step is a generator that yields the ``(model, label)`` it
    needs, and ``get`` runs them from one explicit stack, in the order a recursive evaluation
    would. A chain of row models (``propagate``: each row reads the earlier rows' cache and
    sampled token) therefore has no depth limit.

    ``edits`` maps a stop to ``fn(model, label, value, bound) -> (value, bound)``: an edit that
    fired (or will fire) at that port natively, applied only when this model computes the stop
    (a captured value already carries it). ``propagate`` builds them from the run's staged and
    committed edits.

    The worst-case bound assumes every rounding error aligns. ``broken`` records the first
    stop where the bound cannot be carried on (not finite, would overflow, or a premise fails):
    ``{stage, cause, text}``, the cause with its numbers. The bound is not propagated past that
    stop (its descendants carry the reason); no inf or nan ever leaves the bound code. A finite
    bound is kept however wide (an intermediate element can have a wide interval while the bound
    at the consumer is useful): ``wide`` remembers the first stop where it became at least the
    value's magnitude (``cut``; ``{stage, cause, text}``), and the consumer decides whether the
    bound it ends with says anything (``consumer_note``). ``cut=False`` (the per-stage bounds on
    native operands, ``stage_checks``) records no wide stop.
    """

    def __init__(self, run: Any, row: int, known: Callable[[str], Any], *, bounds: bool = True,
                 overrides: dict[str, Callable[[Any, Any], tuple[Any, Any]]] | None = None,
                 past: Callable[[int, str], tuple[Any, Any]] | None = None,
                 token: Callable[[], tuple[int, str | None]] | None = None,
                 edits: dict[str, Callable[..., tuple[Any, Any]]] | None = None,
                 cut: bool = True):
        torch = _torch()
        adapter = run.adapter
        self.run, self.row, self.known = run, row, known
        self.program = run.program
        self.adapter = adapter
        self.config = adapter.model.config
        self.layers = adapter.layers
        self.heads, self.kv_heads, self.head_dim = (adapter.num_heads, adapter.num_kv_heads,
                                                    adapter.head_dim)
        dtype = adapter.dtype
        self.out16 = dtype in (torch.bfloat16, torch.float16)
        self.u = float(torch.finfo(dtype).eps) / 2.0
        self.acc = accumulation(run)   # matmul accumulation premise, from the numeric scope
        self._failed: str | None = None
        self._vague: str | None = None      # a step's numbers, named if its bound is uninformative
        self.broken: dict[str, str] | None = None
        self.wide: dict[str, str] | None = None
        self.cut = cut
        self.bounds = bounds
        self.overrides = dict(overrides or {})
        self.edits = dict(edits or {})
        self.past, self.token = past, token
        self.values: dict[str, Any] = {}
        self.bnds: dict[str, Any] = {}
        self.unbounded: dict[str, str] = {}
        self.captured: dict[str, Any] = {}
        self.computed: list[str] = []
        self.premises: set[str] = set()
        self.cache_reads: dict[str, Any] = {}

    # --- structure -----------------------------------------------------------------------

    def producers(self, label: str) -> tuple[str, ...]:
        return producers(self.program, self.layers, label)

    def shape(self, label: str) -> tuple[int, ...]:
        d, heads, kv, dh = self.adapter.hidden_size, self.heads, self.kv_heads, self.head_dim
        if label in ("emb", "fn"):
            return (d,)
        if label == "logits":
            return (int(self.config.vocab_size),)
        if label == "sample":
            return ()
        port = _split(label)[1]
        width = {"q": heads * dh, "A": heads * dh, "k": kv * dh, "v": kv * dh,
                 "g": self.config.intermediate_size, "u": self.config.intermediate_size,
                 "sg": self.config.intermediate_size, "f": self.config.intermediate_size}
        if port in ("qn", "qr"):
            return (heads, dh)
        if port == "kn":
            return (kv, dh)
        if port == "kr":
            return (kv, self.row + 1, dh)
        if port in ("s", "p"):
            return (heads, self.row + 1)
        return (int(width.get(port, d)),)

    # --- values ---------------------------------------------------------------------------

    def get(self, label: str) -> Any:
        if label not in self.values:
            _evaluate(self, label)
        return self.values[label]

    def bound(self, label: str) -> Any:
        self.get(label)
        return self.bnds.get(label)

    def need(self, label: str) -> Any:
        """Generator: ``(value, bound)`` of ``label`` once it is computed (``yield from`` it in
        a step, a ``past`` or a ``token``; the driver computes the stop first when needed)."""
        yield self, label
        return self.values[label], self.bnds.get(label) if self.bounds else None

    def _compute(self, label: str) -> Any:
        torch = _torch()
        native = self.known(label)
        if native is not None:
            value = f64(native)
            if value is native:     # already float64 on the CPU: keep the capture unshared
                value = value.clone()
            value = value.reshape(self.shape(label))
            self.captured[label] = native
            bound = torch.zeros_like(value) if self.bounds else None
        else:
            if label == "start":
                raise Refusal(NO_IDENTITY["start"])
            value, bound = yield from self._step(label)
            self.computed.append(label)
            edit = self.edits.get(label)
            if edit is not None:
                value, bound = edit(self, label, value, bound)
            if bound is None and self._failed is not None:
                self.unbounded[label] = self._failed     # a premise of this step's bound fails
            elif self.bounds and (bound is not None or self._vague is not None):
                broken = self._uninformative(label, value, bound)
                if broken is not None:
                    if self.wide is not None:   # it was already wide before it stopped here
                        broken = {"stage": self.wide["stage"], "cause": broken["cause"],
                                  "stopped_at": broken["stage"],
                                  "text": f"{self.wide['text']}; not carried past "
                                          f"{broken['stage']} ({broken['cause']})"}
                    bound = None
                    self.unbounded[label] = broken["text"]
                    if self.broken is None:
                        self.broken = broken
            self._failed = self._vague = None
        override = self.overrides.get(label)
        if override is not None:
            value, bound = override(value, bound)
            if bound is None:
                self.unbounded[label] = "value written by an edit with no stated bound"
        self.values[label] = value
        if bound is not None:
            self.bnds[label] = bound
        elif self.bounds and label not in self.unbounded:
            self.unbounded[label] = next(
                (self.unbounded[p] for p in self.producers(label) if p in self.unbounded),
                "no rounding bound for this step")

    def _uninformative(self, label: str, value: Any, bound: Any) -> dict[str, str] | None:
        """``{stage, cause, text}`` when the worst-case bound of a computed stop cannot be carried
        on: none with the step's numbers (``_vague``) or not finite. A finite bound is kept; the
        first stop where it is (``cut``) at least the largest ``|value|`` is remembered in
        ``wide`` (it does not fix any element's sign there) without cutting. None while the bound
        goes on."""
        torch = _torch()
        stage = f"t{self.row}.{label}"
        size = float(value.abs().max()) if value.numel() else 0.0
        if bound is None:
            cause = self._vague or "no interval"
        elif not bool((torch.isfinite(bound) & (bound >= 0)).all()):
            cause = self._vague or "the propagated interval is not finite"
        else:
            worst = float(bound.max()) if bound.numel() else 0.0
            if self.cut and worst != 0.0 and worst >= size and self.wide is None:
                cause = self._vague or f"interval {worst:.3g} >= |x| {size:.3g}"
                self.wide = {"stage": stage, "cause": cause,
                             "text": f"{NOT_INFORMATIVE} {stage} ({cause})"}
            return None
        return {"stage": stage, "cause": cause, "text": f"{NOT_INFORMATIVE} {stage} ({cause})"}

    def _weight(self, module: Any, name: str = "weight") -> Any:
        """A float64 copy of one weight, for the caller's one use. Nothing is kept: every stop
        is computed once per row model, so a kept copy would only hold memory (a whole layer is
        about 390 MB in float64 at d=1536, d_ff=8960)."""
        tensor = getattr(module, name, None)
        return None if tensor is None else f64(tensor)

    def _layer(self, layer: int) -> Any:
        return getattr(self.adapter.backbone, self.adapter.spec.layers)[layer]

    def _past(self, layer: int, kind: str) -> Any:
        """Generator: ``(value, bound)`` of cache rows ``0..row-1`` of ``layer`` (post-RoPE keys
        or values), ``(H_KV, row, d_h)``: from ``past`` when given, else as captured (bound
        0)."""
        if self.past is not None:
            value, bound = yield from self.past(layer, kind)
            return value, bound if self.bounds else None
        name = f"cache.L{layer}.{kind}"
        if name not in self.cache_reads:
            self.cache_reads[name] = self.run.read_cache(layer, kind)[..., : self.row, :]
        value = f64(self.cache_reads[name])[0]
        return value, _torch().zeros_like(value) if self.bounds else None

    # --- steps ----------------------------------------------------------------------------

    def _step(self, label: str) -> Any:
        """Generator: ``(value, bound)`` of ``label`` from the identity on its producers."""
        torch = _torch()
        if label == "emb":
            embed = getattr(self.adapter.backbone, self.adapter.spec.embed)
            if self.token is None:
                token, doubt = int(self.run.read(f"t{self.row}.start").reshape(-1)[-1]), None
            else:
                token, doubt = yield from self.token()
            value = f64(embed.weight[token])  # the one row, not the vocabulary
            if doubt is not None:
                self.unbounded["emb"] = doubt
                return value, None
            return value, torch.zeros_like(value) if self.bounds else None
        if label == "fn":
            norm = getattr(self.adapter.backbone, self.adapter.spec.final_norm)
            x, bx = yield from self.need(f"L{self.layers - 1}.h_out")
            return self._rms(x, bx, norm, self.adapter.hidden_size)
        if label == "logits":
            refusal = _readout_refusal(self.config)
            if refusal is not None:
                raise Refusal(refusal)
            head = self.adapter.model.lm_head
            x, bx = yield from self.need("fn")
            return self._affine(x, bx, head)
        if label == "sample":
            x, bx = yield from self.need("logits")
            return self._argmax(x, bx)
        layer, port = _split(label)
        module = self._layer(layer)
        attn, mlp = module.self_attn, module.mlp
        here = f"L{layer}."
        if port == "h":
            return (yield from self.need(self.producers(label)[0]))
        if port == "a":
            x, bx = yield from self.need(here + "h")
            return self._rms(x, bx, module.input_layernorm, self.adapter.hidden_size)
        if port in ("q", "k", "v"):
            x, bx = yield from self.need(here + "a")
            return self._affine(x, bx, getattr(attn, f"{port}_proj"))
        if port in ("qn", "kn"):
            source = getattr(attn, f"{port[0]}_norm")
            value, bound = yield from self.need(here + port[0])
            rows = self.heads if port == "qn" else self.kv_heads
            shaped = None if bound is None else bound.reshape(rows, self.head_dim)
            return self._rms(value.reshape(rows, self.head_dim), shaped, source, self.head_dim)
        if port == "qr":
            source = here + ("qn" if "qn" in self.program.names else "q")
            value, bound = yield from self.need(source)
            return self._rope(value.reshape(self.heads, self.head_dim),
                              None if bound is None else bound.reshape(self.heads, self.head_dim))
        if port == "kr":
            source = here + ("kn" if "kn" in self.program.names else "k")
            value, bound = yield from self.need(source)
            shape = (self.kv_heads, self.head_dim)
            new, new_bound = self._rope(value.reshape(shape),
                                        None if bound is None else bound.reshape(shape))
            past, past_bound = yield from self._past(layer, "k")
            out = torch.cat((past, new.unsqueeze(1)), dim=1)
            if new_bound is None or past_bound is None:
                return out, None
            return out, torch.cat((past_bound, new_bound.unsqueeze(1)), dim=1)
        if port == "s":
            self._attention_premises()
            q, bq = yield from self.need(here + "qr")
            k, bk = yield from self.need(here + "kr")
            return self._scores(q, bq, k, bk, float(attn.scaling))
        if port == "p":
            self._attention_premises()
            s, bs = yield from self.need(here + "s")
            return self._softmax(s, bs)
        if port == "A":
            v, bv = yield from self.need(here + "v")
            past, past_bound = yield from self._past(layer, "v")
            values = torch.cat((past, v.reshape(self.kv_heads, 1, self.head_dim)), dim=1)
            bound = None if bv is None or past_bound is None else torch.cat(
                (past_bound, bv.reshape(self.kv_heads, 1, self.head_dim)), dim=1)
            p, bp = yield from self.need(here + "p")
            return self._transport(p, bp, values, bound)
        if port == "o":
            x, bx = yield from self.need(here + "A")
            return self._affine(x, bx, attn.o_proj)
        if port in ("r", "h_out"):
            left, right = ("h", "o") if port == "r" else ("r", "m")
            x, bx = yield from self.need(here + left)
            y, by = yield from self.need(here + right)
            return self._add(x, bx, y, by)
        if port == "n":
            x, bx = yield from self.need(here + "r")
            return self._rms(x, bx, module.post_attention_layernorm, self.adapter.hidden_size)
        if port in ("g", "u"):
            x, bx = yield from self.need(here + "n")
            return self._affine(x, bx, mlp.gate_proj if port == "g" else mlp.up_proj)
        if port == "sg":
            x, bx = yield from self.need(here + "g")
            return self._silu(x, bx)
        if port == "f":
            x, bx = yield from self.need(here + "sg")
            y, by = yield from self.need(here + "u")
            return self._product(x, bx, y, by)
        if port == "m":
            x, bx = yield from self.need(here + "f")
            return self._affine(x, bx, mlp.down_proj)
        raise Refusal(f"no identity for port {port!r}")

    def _attention_premises(self) -> None:
        if getattr(self.config, "use_sliding_window", False):
            raise Refusal("sliding-window attention is not modelled")
        self.premises.add("single pending row: every cached source is visible and the "
                          "attention mask adds 0")

    # --- identities with their rounding bounds --------------------------------------------

    def _out_round(self) -> float:
        """Relative error of one rounding to the model dtype after a float32 computation."""
        return self.u if self.out16 else 0.0

    def _gamma(self, n: int) -> float | None:
        """``gamma_n`` of an ``n``-term native matmul sum under ``self.acc``; None (the reason
        kept for ``_compute``) when its premise fails."""
        gamma = self.acc.gamma(n)
        if gamma is None:
            self._failed = self.acc.refusal(n)
        else:
            self.premises.add(self.acc.premise)
        return gamma

    def _affine(self, x: Any, bx: Any, module: Any) -> tuple[Any, Any]:
        torch = _torch()
        native, bias = module.weight, self._weight(module, "bias")
        want = self.bounds and bx is not None
        step = max(1, _CHUNK // int(native.shape[1]))
        values, sizes, spreads = [], [], []
        for start in range(0, int(native.shape[0]), step):
            weight = f64(native[start:start + step])  # one block of output rows
            values.append(x @ weight.T)
            if want:
                absw = weight.abs()
                sizes.append((x.abs() + bx) @ absw.T)
                spreads.append(bx @ absw.T)
            del weight
        one = len(values) == 1
        value = (values[0] if one else torch.cat(values, -1)) + (0 if bias is None else bias)
        if not want:
            return value, None
        size = ((sizes[0] if one else torch.cat(sizes, -1))
                + (0 if bias is None else bias.abs()))
        spread = spreads[0] if one else torch.cat(spreads, -1)
        gamma = self._gamma(x.shape[-1] + (bias is not None))
        if gamma is None:
            return value, None
        rounds = (1 if self.out16 else 0) + (1 if bias is not None else 0)
        output = (1 + (self.u if self.out16 else U32)) ** rounds - 1
        rounding = gamma * size + output * (1 + gamma) * size
        return value, spread + rounding + torch.zeros_like(value)

    def _add(self, x: Any, bx: Any, y: Any, by: Any) -> tuple[Any, Any]:
        value = x + y
        if not self.bounds or bx is None or by is None:
            return value, None
        spread = bx + by
        rel = (1 + self.u) * (1 + (U32 if self.out16 else 0.0)) - 1
        return value, spread + rel * (value.abs() + spread)

    def _rms(self, x: Any, bx: Any, module: Any, width: int) -> tuple[Any, Any]:
        torch = _torch()
        gain, eps = self._weight(module), float(module.variance_epsilon)
        shape = x.shape
        rows = x.reshape(-1, width)
        rho = 1.0 / torch.sqrt(eps + (rows * rows).mean(-1, keepdim=True))
        value = (gain * rho * rows).reshape(shape)
        if not self.bounds or bx is None:
            return value, None
        brows = bx.reshape(-1, width)
        norm = rows.norm(dim=-1, keepdim=True)
        spread = brows.norm(dim=-1, keepdim=True)

        def rho_at(length):
            return 1.0 / torch.sqrt(eps + length * length / width)

        drho = torch.maximum(rho_at((norm - spread).clamp_min(0)) - rho,
                             rho - rho_at(norm + spread))
        prop = gain.abs() * (drho * (rows.abs() + brows) + rho * brows)
        cast = (1 + self.u) ** 2 if self.out16 else 1 + U32
        rel = (1 + _gamma(width + 2 + LIBRARY_ULPS, U32)) * (1 + U32) * cast - 1
        self.premises.add("RMSNorm in float32: mean of squares, rsqrt, scale, cast, gain")
        return value, (prop + rel * ((gain * rho * rows).abs() + prop)).reshape(shape)

    def _rope(self, x: Any, bx: Any) -> tuple[Any, Any]:
        """RoPE at the row's position on ``(heads, d_h)`` (half-split pairs), at the inverse
        frequencies the model runs with (default or llama3-scaled; ``_inv_freq``)."""
        torch = _torch()
        refusal = _rope_refusal(self.config)
        if refusal is not None:
            raise Refusal(refusal)
        half = x.shape[-1] // 2
        angle = self.row * self._inv_freq(x.shape[-1])
        cos, sin = torch.cos(angle), torch.sin(angle)
        first, second = x[..., :half], x[..., half:]
        value = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
        if not self.bounds or bx is None:
            return value, None
        bfirst, bsecond = bx[..., :half], bx[..., half:]
        trig = 32 * U32 * angle.abs() + LIBRARY_ULPS * U32
        cast = self.u if self.out16 else 0.0
        ec, es = trig + cast * (cos.abs() + trig), trig + cast * (sin.abs() + trig)
        mag_first, mag_second = first.abs() + bfirst, second.abs() + bsecond
        rel = (1 + self.u) ** 2 - 1

        def half_bound(own, own_b, other, other_b, c_abs, s_abs):
            prop = c_abs * own_b + s_abs * other_b
            size = own * (c_abs + ec) + other * (s_abs + es)
            return prop + own * ec + other * es + rel * size

        self.premises.add("RoPE: cos/sin of float32 angles (|angle error| <= 32 u32 |angle|), "
                          "cast to the model dtype, two products and one sum rounded")
        bound = torch.cat((
            half_bound(mag_first, bfirst, mag_second, bsecond, cos.abs(), sin.abs()),
            half_bound(mag_second, bsecond, mag_first, bfirst, cos.abs(), sin.abs()),
        ), dim=-1)
        return value, bound

    def _rotary(self) -> Any:
        return getattr(self.adapter.backbone, "rotary_emb", None)

    def _inv_freq(self, width: int) -> Any:
        """The RoPE inverse frequencies the model runs with: float64 of its float32
        ``rotary_emb.inv_freq`` buffer (the buffer, not ``theta^(-2i/d)`` recomputed in
        float64, which differs from it by the buffer's float32 rounding); the formula only for a
        model without the buffer (llama3 scaling included, ``finite.rope_inv_freq``)."""
        buffer = getattr(self._rotary(), "inv_freq", None)
        if buffer is not None:
            return f64(buffer)
        rope = getattr(self.config, "rope_parameters", None) or {}
        theta = float(rope.get("rope_theta", getattr(self.config, "rope_theta", 10000.0)))
        return rope_inv_freq(theta, width, llama3=_llama3_rope(self.config))

    def _kappa(self, tensor: Any) -> Any:
        groups = self.heads // self.kv_heads
        return tensor.repeat_interleave(groups, dim=0)

    def _scores(self, q: Any, bq: Any, k: Any, bk: Any, scaling: float) -> tuple[Any, Any]:
        torch = _torch()
        keys = self._kappa(k)
        value = scaling * torch.einsum("hd,htd->ht", q, keys)
        if not self.bounds or bq is None or bk is None:
            return value, None
        bkeys = self._kappa(bk)
        size = torch.einsum("hd,htd->ht", q.abs() + bq, keys.abs() + bkeys)
        prop = scaling * (size - torch.einsum("hd,htd->ht", q.abs(), keys.abs()))
        gamma = self._gamma(q.shape[-1])
        if gamma is None:
            return value, None
        dot = gamma * size + self._out_round() * (1 + gamma) * size
        product = (1 + U32) ** 2 * (1 + (self.u if self.out16 else U32))
        return value, prop + scaling * dot * product + (product - 1) * scaling * size * (
            1 + gamma) * (1 + self._out_round())

    def _softmax(self, s: Any, bs: Any) -> tuple[Any, Any]:
        torch = _torch()
        value = torch.softmax(s, dim=-1)
        if not self.bounds or bs is None:
            return value, None
        self.premises.add("softmax in float32: exp(s - max) / sum, cast to the model dtype; "
                          "float32 underflow and the cast's underflow bounded absolutely")
        spread = bs.max(dim=-1, keepdim=True).values
        top, size = float(spread.max()), float(s.abs().max())
        if not 2 * top <= EXP_LIMIT:        # exp(2 x interval) overflows float64 (or nan)
            self._vague = (f"score interval {top:.3g} at |s| {size:.3g}: the softmax worst "
                           f"case exp(2*{top:.3g}) is beyond float64")
            return value, None
        self._vague = (f"score interval {top:.3g} at |s| {size:.3g}, softmax worst case "
                       f"exp(2*{top:.3g}) = {math.exp(2 * top):.2g}")
        prop = value * torch.expm1(2 * spread)
        shift = (s - s.max(dim=-1, keepdim=True).values).abs() + 2 * spread
        each = torch.expm1(U32 * shift) + LIBRARY_ULPS * U32 * (1 + torch.expm1(U32 * shift))
        worst = each.max(dim=-1, keepdim=True).values
        n = s.shape[-1]
        gamma = _gamma(n, U32)
        # exp of a shifted score below float32's normal range is off by up to LIBRARY_ULPS
        # subnormal spacings (0 where the exact value is 1e-56); the n such errors in the sum
        # count against its lower end (the sum is >= 1: the top score contributes exp(0))
        under = LIBRARY_ULPS * F32_SUBNORMAL
        denominator = 1 - worst - gamma - n * under
        lowest = float(denominator.min())
        if not lowest > 0:
            self._failed = (f"{PREMISE_FAILS}softmax bound: 1 - worst - gamma = {lowest:.3g} <= 0 "
                            f"(score shift up to {float(shift.max()):.3g} over {n} sources)")
            return value, None
        out = self._out_round()
        rel = (1 + each) * (1 + gamma) * (1 + U32) ** 2 / denominator * (1 + out) - 1
        # absolute: exp underflow over the sum, the quotient's underflow (half a float32
        # subnormal spacing) and the cast's (half the model dtype's subnormal spacing)
        cast = 0.0
        if self.out16:
            info = torch.finfo(self.adapter.dtype)
            cast = float(info.tiny) * float(info.eps) / 2
        absolute = (under / denominator * (1 + U32) + F32_SUBNORMAL / 2) * (1 + out) + cast
        return value, prop + rel * value * torch.exp(2 * spread) + absolute

    def _transport(self, p: Any, bp: Any, values: Any, bv: Any) -> tuple[Any, Any]:
        torch = _torch()
        mix = self._kappa(values)
        value = torch.einsum("ht,htd->hd", p, mix).reshape(-1)
        if not self.bounds or bp is None or bv is None:
            return value, None
        bmix = self._kappa(bv)
        size = torch.einsum("ht,htd->hd", p.abs() + bp, mix.abs() + bmix).reshape(-1)
        prop = size - torch.einsum("ht,htd->hd", p.abs(), mix.abs()).reshape(-1)
        gamma = self._gamma(p.shape[-1])
        if gamma is None:
            return value, None
        return value, prop + gamma * size + self._out_round() * (1 + gamma) * size

    def _silu(self, g: Any, bg: Any) -> tuple[Any, Any]:
        torch = _torch()
        value = g * torch.sigmoid(g)
        if not self.bounds or bg is None:
            return value, None
        prop = SILU_LIPSCHITZ * bg
        rel = (1 + _gamma(3 + LIBRARY_ULPS, U32)) * (1 + self._out_round()) - 1
        self.premises.add("SiLU in float32 as g / (1 + exp(-g)), cast to the model dtype")
        # absolute: exp(-g) overflowing, the quotient's underflow (half a float32 subnormal
        # spacing) and the cast's (half the model dtype's subnormal spacing)
        cast = 0.0
        if self.out16:
            info = torch.finfo(self.adapter.dtype)
            cast = float(info.tiny) * float(info.eps) / 2
        absolute = SILU_OVERFLOW + F32_SUBNORMAL / 2 + cast
        return value, prop + rel * (value.abs() + prop) + absolute

    def _product(self, x: Any, bx: Any, y: Any, by: Any) -> tuple[Any, Any]:
        value = x * y
        if not self.bounds or bx is None or by is None:
            return value, None
        prop = x.abs() * by + bx * y.abs() + bx * by
        return value, prop + self.u * (value.abs() + prop)

    def _argmax(self, logits: Any, bl: Any) -> tuple[Any, Any]:
        torch = _torch()
        index = int(torch.argmax(logits))
        value = torch.tensor(float(index), dtype=torch.float64)
        if not self.bounds or bl is None:
            return value, None
        if float(bl.max()) == 0.0:
            return value, torch.zeros_like(value)  # captured logits: the same first-index argmax
        rest = torch.cat((logits[:index] + bl[:index], logits[index + 1:] + bl[index + 1:]))
        if float(logits[index] - bl[index]) > float(rest.max()):
            return value, torch.zeros_like(value)
        self._vague = "argmax not certified: the top logit's bound overlaps another"
        return value, None


EMULATION_PREMISE = "rounding points of eager HF attention/MLP on this backend"
EMULATION_PREMISES = (
    "every step runs as eager HF writes it, on the dtype values of its operands, with the "
    "torch kernels of the run's device: affine maps as F.linear (bias fused), scores as "
    "matmul(q, k^T) x scaling and the value mix as matmul(p, v) at the native call's batch-1 "
    "shapes, RMSNorm in float32 (cast, then gain), RoPE with float32 cos/sin of float32 angles "
    "from the model's inv_freq buffer, softmax in float32 cast to the dtype, SiLU, gate x up, "
    "residual adds",
    "the backend's kernels are deterministic at those shapes (the same operands give the same "
    "bits)",
    "single pending row: every cached source is visible and the attention mask adds 0",
)
EMULATION_SUMS = ("kernel", "round-once")


class EmulatedRowModel(RowModel):
    """The chain of ``RowModel`` with the run's dtype rounding at every point where eager HF
    rounds (``EMULATION_PREMISES``): a prediction of the native bits, not of the real-number
    value; ``derived-exact`` under ``EMULATION_PREMISE``, no rounding bound.

    ``sums="kernel"`` (default) runs each matmul with the backend's own kernel at the native
    shapes; ``"round-once"`` takes its exact float64 sum rounded once to the dtype (float32
    accumulation then one rounding). Measured, every stop from the sealing stop to the logits:
    tiny qwen2/qwen3/llama/mistral (CPU, 2-28 layers, 3 prompts) ``kernel`` bit-exact in bf16
    and fp32, ``round-once`` bit-exact in bf16 and 3-10.5 spacings off in fp32; Qwen2.5-1.5B
    on CUDA (3 prompts, sealed at L0.h and L14.h; bf16 28 layers and an fp32 2-layer cut)
    ``kernel`` bit-exact (100% of elements at every stop, M[a,b] equal), ``round-once`` 0-8
    spacings in bf16 (1-ulp sum differences carried forward) and 1-35 in fp32, where the
    exact chain is 35-78 spacings off at L0.m in bf16 (the rounded-score ties)."""

    def __init__(self, run: Any, row: int, known: Callable[[str], Any], *,
                 sums: str = "kernel", **options: Any):
        if sums not in EMULATION_SUMS:
            raise ValueError(f"sums must be one of {EMULATION_SUMS}")
        options["bounds"] = False
        super().__init__(run, row, known, **options)
        self.dtype = self.adapter.dtype
        self.sums = sums
        self.device = getattr(self.adapter, "device", None) or "cpu"

    def _on(self, tensor: Any, dtype: Any = None) -> Any:
        """``tensor`` on the run's device in ``dtype`` (default the model dtype): an exact cast
        for a value that is already a dtype value."""
        return tensor.to(self.device, self.dtype if dtype is None else dtype)

    def _back(self, tensor: Any) -> Any:
        return tensor.to("cpu", _torch().float64)

    def _param(self, module: Any, name: str = "weight") -> Any:
        tensor = getattr(module, name, None)
        return None if tensor is None else tensor.detach().to(self.device)

    def _affine(self, x: Any, bx: Any, module: Any) -> tuple[Any, Any]:
        if self.sums == "round-once":
            value, _ = RowModel._affine(self, x, None, module)
            return self._back(self._on(value)), None
        out = _torch().nn.functional.linear(self._on(x).reshape(1, 1, -1), self._param(module),
                                            self._param(module, "bias"))
        return self._back(out).reshape(-1), None

    def _add(self, x: Any, bx: Any, y: Any, by: Any) -> tuple[Any, Any]:
        return self._back(self._on(x) + self._on(y)), None

    def _rms(self, x: Any, bx: Any, module: Any, width: int) -> tuple[Any, Any]:
        torch = _torch()
        shape = x.shape
        rows = self._on(x).reshape(-1, width).to(torch.float32)
        variance = rows.pow(2).mean(-1, keepdim=True)
        rows = rows * torch.rsqrt(variance + float(module.variance_epsilon))
        return self._back(self._param(module) * rows.to(self.dtype)).reshape(shape), None

    def _rope(self, x: Any, bx: Any) -> tuple[Any, Any]:
        torch = _torch()
        refusal = _rope_refusal(self.config)
        if refusal is not None:
            raise Refusal(refusal)
        rotary = self._rotary()
        buffer = getattr(rotary, "inv_freq", None)
        inv = self._on(self._inv_freq(x.shape[-1]) if buffer is None else buffer.detach(),
                       torch.float32)
        freqs = inv * torch.tensor(float(self.row), dtype=torch.float32, device=inv.device)
        angles = torch.cat((freqs, freqs))
        scale = float(getattr(rotary, "attention_scaling", 1.0) or 1.0)
        cos = (angles.cos() * scale).to(self.dtype)
        sin = (angles.sin() * scale).to(self.dtype)
        q = self._on(x)
        half = q.shape[-1] // 2
        rotated = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
        return self._back(q * cos + rotated * sin), None

    def _scores(self, q: Any, bq: Any, k: Any, bk: Any, scaling: float) -> tuple[Any, Any]:
        torch = _torch()
        keys = self._kappa(k)                                     # (H, T, d_h)
        if self.sums == "round-once":
            raw = self._on(torch.einsum("hd,htd->ht", q, keys))
        else:
            raw = torch.matmul(self._on(q).unsqueeze(0).unsqueeze(2),       # (1, H, 1, d_h)
                               self._on(keys).unsqueeze(0).transpose(2, 3))  # (1, H, d_h, T)
        return self._back(raw * scaling).reshape(q.shape[0], -1), None

    def _softmax(self, s: Any, bs: Any) -> tuple[Any, Any]:
        torch = _torch()
        return self._back(torch.softmax(self._on(s), dim=-1, dtype=torch.float32)
                          .to(self.dtype)), None

    def _transport(self, p: Any, bp: Any, values: Any, bv: Any) -> tuple[Any, Any]:
        if self.sums == "round-once":
            value, _ = RowModel._transport(self, p, None, values, None)
            return self._back(self._on(value)), None
        out = _torch().matmul(self._on(p).unsqueeze(0).unsqueeze(2),         # (1, H, 1, T)
                              self._on(self._kappa(values)).unsqueeze(0))    # (1, H, T, d_h)
        return self._back(out).reshape(-1), None

    def _silu(self, g: Any, bg: Any) -> tuple[Any, Any]:
        return self._back(_torch().nn.functional.silu(self._on(g))), None

    def _product(self, x: Any, bx: Any, y: Any, by: Any) -> tuple[Any, Any]:
        return self._back(self._on(x) * self._on(y)), None


def _evaluate(model: RowModel, label: str) -> None:
    """Compute ``model``'s stop ``label`` and every stop it needs, in any row model, from one
    explicit stack of step generators (no recursion: a chain of rows has no depth limit)."""
    stack = [model._compute(label)]
    while stack:
        try:
            owner, wanted = stack[-1].send(None)
        except StopIteration:
            stack.pop()
            continue
        if wanted not in owner.values:
            stack.append(owner._compute(wanted))


def _split(label: str) -> tuple[int, str]:
    layer, port = label.split(".", 1)
    return int(layer[1:]), port


# Config attributes that change the logits after the head matmul. The margin identity models
# ``logits = W x + b`` only; a softcap or scale the code does not model is refused, not ignored.
_LOGIT_MODIFIERS = (("final_logit_softcapping", None), ("final_logit_softcap", None),
                    ("logit_scale", 1.0), ("logits_scaling", 1.0))


def _readout_refusal(config: Any) -> str | None:
    for name, neutral in _LOGIT_MODIFIERS:
        value = getattr(config, name, neutral)
        if value is not None and value != neutral:
            return f"config.{name} = {value!r} modifies the logits and is not modelled"
    return None


def _rope_sources(config: Any) -> list[Mapping]:
    params = getattr(config, "rope_parameters", None)
    scaling = getattr(config, "rope_scaling", None)
    return [x for x in (params, scaling) if isinstance(x, Mapping)]


def _llama3_rope(config: Any) -> Mapping | None:
    """The llama3 frequency-scaling parameters of ``config`` (None for any other RoPE)."""
    for source in _rope_sources(config):
        if source.get("rope_type", source.get("type")) == "llama3":
            return source
    return None


def _rope_refusal(config: Any) -> str | None:
    """RoPE ``rope_rotate`` does not model: a type other than default and llama3 (static
    frequencies, no cos/sin scaling), or a partial rotary width."""
    sources = _rope_sources(config)
    for source in sources:
        kind = source.get("rope_type", source.get("type"))
        if kind not in (None, "default", "llama3"):
            return f"rope type {kind!r} is not modelled (default or llama3 RoPE only)"
    factors = [source.get("partial_rotary_factor") for source in sources]
    factors.append(getattr(config, "partial_rotary_factor", None))
    for factor in factors:
        if factor not in (None, 1.0):
            return f"partial_rotary_factor {factor!r} is not modelled (full rotary width only)"
    return None


__all__ = ["NOT_INFORMATIVE", "NO_IDENTITY", "RowModel"]
