"""A binding across doses, across the tokens of a generation and across runs.

Doses. A binding edit (``symbol_finite.edit_bindings``: cells moved to ``x + dose (target -
x)``; ``liveness``: the reader row's reads of its value cells scaled by ``1 - dose``) is run
natively at the doses a ``DosePolicy`` picks. Shipped policies: ``EnvelopeDoses`` (the default),
``GridDoses`` and ``BisectDoses``; subclass ``DosePolicy`` for another.

The decision envelope (``decision_envelope``, exact rational arithmetic, ported from cmachine
``tools/decision_envelope.py``). For a final state ``h(alpha) = h_lo + (alpha - lo)/(hi - lo)
(h_hi - h_lo)`` on the straight line between the two endpoint captures, a bias-free head after
RMS gives ``logit_v(alpha) = rho(alpha) (a_v + alpha b_v)`` with ``a_v + alpha b_v = W_v gamma .
h(alpha)``; the common positive ``rho`` keeps the ranking, so the greedy winner on
``[lo, hi]`` is the upper hull of the lines ``a_v + alpha b_v``: the intervals where each token
wins and a binary64 dose inside each. Regime: the intervals are derived-exact for that
fixed-additive final-state path (exact over the float64 coefficients ``a``, ``b``; native
logit rounding can move a boundary by rounding). The native dose path (cells moved by
``alpha``, every later layer recomputed) is not affine in ``alpha``: there the intervals are a
derived-local forecast, every probe is a measured native run, and ``agrees`` says whether the
native winner at that dose is the envelope's. The endpoints are measured in both regimes and
coincide with the secant path's, so the envelope runs no probe in a segment that holds an
endpoint: a winner that holds or changes once on ``[lo, hi]`` costs no run beyond the two
endpoints; a token that wins only in the middle costs one run.

Default: ``EnvelopeDoses``. The endpoint runs are the ones a one-point test already makes
(``liveness``'s null arm and its full arm), the envelope itself is two matrix products with
the unembedding, and a probe is run only where a token is predicted to win strictly inside
``(lo, hi)`` (exactly what one operating point and a quarter grid can miss). It is not a
guarantee: a winner that exists on the native dose path but not on the secant is not probed.
``GridDoses`` costs ``n - 1`` runs whatever happens; ``BisectDoses`` runs only where the two
ends of an interval disagree, so it misses a middle winner whose ends agree.

Per-token lifetime (``lifetime_ledger``): per binding and reader row, the attention mass the
row's reads of its value cells receive, summed over heads and layers (``sum p``, derived-exact
from the native ``p``) and its largest single-head value. Only ``p`` is read, so it is cheap
across a whole generation.

Identity across runs (``interface_row``, ``interface_compare``, ``witnesses``; cmachine
``cm_interface_compare``): a binding's interface row is a scope (model identity, execution
profile, consumer, horizon, edits), its arguments and its result, each as canonical bytes.
Rows of different scopes or arguments are not compared; equal arguments with equal results
agree on that pair; equal arguments with different results are a witness: a counterexample to
the two bindings being one symbol over that interface. Agreement is not a certificate of
sufficiency, only the absence of a counterexample on the pairs given.
"""

from __future__ import annotations

import abc
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..numerics.labels import EXACT, LOCAL, MEASURED, SUPPLIED, f64, num
from ..predict.consumers import Margin, Refusal

SEGMENTS = 16          # envelope segments listed in a report (the rest counted)


def _torch():
    import torch

    return torch


# --------------------------------------------------------------------------- exact envelope


def rational(value: Any) -> Fraction:
    """A coefficient as an exact rational: an int, a finite float (its stored binary64
    value), or a decimal / rational string."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("coefficient must be an integer, finite float or rational string")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite coefficient")
    if isinstance(value, str) and len(value) > 8192:
        raise ValueError("coefficient text exceeds inspection bound")
    out = Fraction(value)
    if out.numerator.bit_length() > 4096 or out.denominator.bit_length() > 4096:
        raise ValueError("coefficient precision exceeds inspection bound")
    return out


def _probe(left: Fraction, right: Fraction) -> dict[str, Any]:
    """An interior dyadic binary64 dose of ``(left, right)``, or why there is none."""
    midpoint = (left + right) / 2
    for power in range(1075):
        scale = 1 << power
        point = Fraction((left * scale).__floor__() + 1, scale)
        if point >= right:
            continue
        try:
            value = float(point)
        except OverflowError:
            continue
        if math.isfinite(value) and left < Fraction(value) < right:
            return {"exact_midpoint": str(midpoint), "binary64_dose": value,
                    "binary64_exact": str(Fraction(value))}
    return {"exact_midpoint": str(midpoint), "binary64_dose": None,
            "reason": "no interior binary64 probe found"}


def decision_envelope(rows: list[dict[str, Any]], lower: Any = 0, upper: Any = 1, *,
                      vocabulary_size: int | None = None) -> dict[str, Any]:
    """The exact upper envelope of the lines ``intercept + dose * slope`` (``rows``:
    ``{token_id, intercept, slope}``) on ``[lower, upper]``: ``segments`` (positive-length
    winning intervals as exact rational strings, the winner, identical-line ties and a binary64
    probe inside) and ``points`` (the endpoints and every interior breakpoint with the tokens
    tied there). The lowest token id wins an exact tie. ``vocabulary_size``: every id
    ``0..V-1`` must be present (coverage ``all-supplied-vocabulary-rows``); else the coverage
    is ``provided-lines-only`` and no claim is made about omitted rows."""
    lower, upper = rational(lower), rational(upper)
    if lower > upper or not rows or len(rows) > 1_000_000:
        raise ValueError("invalid envelope extent")
    lines, ids = [], set()
    for row in rows:
        token = row["token_id"]
        if isinstance(token, bool) or not isinstance(token, int) or token < 0 or token in ids:
            raise ValueError("token IDs must be unique nonnegative integers")
        ids.add(token)
        lines.append({"a": rational(row["intercept"]), "b": rational(row["slope"]),
                      "ids": [token]})
    if vocabulary_size is not None:
        if isinstance(vocabulary_size, bool) or not isinstance(vocabulary_size, int) \
                or vocabulary_size < 1:
            raise ValueError("invalid vocabulary size")
        if ids != set(range(vocabulary_size)):
            raise ValueError("full-vocabulary declaration requires every vocabulary row")
    parallel: dict[Fraction, dict[str, Any]] = {}
    for line in lines:                  # dominated parallels never win; equal lines tie
        old = parallel.get(line["b"])
        if old is None or line["a"] > old["a"]:
            parallel[line["b"]] = {"a": line["a"], "b": line["b"], "ids": list(line["ids"])}
        elif line["a"] == old["a"]:
            old["ids"].extend(line["ids"])
    hull: list[tuple[dict[str, Any], Fraction | None]] = []
    touches: dict[Fraction, set] = {}
    for line in sorted(parallel.values(), key=lambda x: x["b"]):
        line["ids"].sort()
        start = None
        while hull:
            old, previous = hull[-1]
            start = (old["a"] - line["a"]) / (line["b"] - old["b"])
            if previous is None or start > previous:
                break
            if start == previous:
                touches.setdefault(start, set()).update(old["ids"])
            hull.pop()
        hull.append((line, start if hull else None))
    segments = []
    for i, (line, start) in enumerate(hull):
        stop = hull[i + 1][1] if i + 1 < len(hull) else None
        left = lower if start is None else max(lower, start)
        right = upper if stop is None else min(upper, stop)
        if left < right:
            segments.append({"left": str(left), "right": str(right), "winner": min(line["ids"]),
                             "tied_line_ids": line["ids"], "intercept": str(line["a"]),
                             "slope": str(line["b"]), "probe": _probe(left, right)})
    points: dict[Fraction, list[int]] = {}
    for point in {lower, upper}:        # endpoint ties include lines winning outside
        scores = [(line["a"] + point * line["b"], line["ids"][0]) for line in lines]
        best = max(score for score, _ in scores)
        points[point] = sorted(token for score, token in scores if score == best)
    for i in range(1, len(hull)):
        point = hull[i][1]
        if lower < point < upper:
            points[point] = sorted(set(hull[i - 1][0]["ids"]) | set(hull[i][0]["ids"])
                                   | touches.get(point, set()))
    return {"arithmetic": "exact-rational-supplied-coefficients",
            "coverage": ("all-supplied-vocabulary-rows" if vocabulary_size is not None
                         else "provided-lines-only"),
            "vocabulary_size": vocabulary_size, "input_rows": len(rows),
            "domain": [str(lower), str(upper)], "segments": segments,
            "points": [{"dose": str(p), "tied_token_ids": tied, "winner": min(tied)}
                       for p, tied in sorted(points.items())],
            "operator_contract": "fixed-additive-final-readout/common-positive-RMS/bias-free-head"}


def envelope_winner(found: dict[str, Any], dose: float) -> int | None:
    """The envelope's winner at ``dose`` (a breakpoint: its lowest tied id)."""
    x = Fraction(dose)
    for point in found["points"]:
        if Fraction(point["dose"]) == x:
            return point["winner"]
    for seg in found["segments"]:
        if Fraction(seg["left"]) < x < Fraction(seg["right"]):
            return seg["winner"]
    return None


def secant_lines(run: Any, h_lo: Any, h_hi: Any, lower: float = 0.0, upper: float = 1.0, *,
                 tokens: tuple[int, ...] | None = None, chunk: int = 32768
                 ) -> tuple[list[dict[str, Any]], str]:
    """``(rows, coverage)``: the readout lines ``W_v gamma . h(alpha)`` of the secant final
    state between ``h_lo`` (dose ``lower``) and ``h_hi`` (dose ``upper``), float64, over
    ``tokens`` or the whole vocabulary. Over the vocabulary, a row whose larger endpoint value
    is below ``max_v min(endpoint values)`` (less a float64 margin) can win nowhere on the
    interval (a line's maximum is at an endpoint) and is dropped before the exact hull.
    ``Refusal`` for a head with a bias (the common-scale argument fails)."""
    torch = _torch()
    adapter = run.adapter
    head = adapter.model.lm_head
    if getattr(head, "bias", None) is not None:
        raise Refusal("the decision envelope needs a bias-free head")
    weight = head.weight.detach()
    device = weight.device if weight.device.type != "mps" else torch.device("cpu")
    gamma = f64(getattr(adapter.backbone, adapter.spec.final_norm).weight).reshape(-1)
    x0 = (gamma * f64(h_lo).reshape(-1)).to(device)
    dx = (gamma * (f64(h_hi).reshape(-1) - f64(h_lo).reshape(-1)) / (upper - lower)).to(device)
    ids = range(weight.shape[0]) if tokens is None else tokens
    index = torch.tensor(list(ids), dtype=torch.long)
    a, b = [], []
    for start in range(0, index.numel(), chunk):      # float64 on the weight's device
        part = weight.index_select(0, index[start:start + chunk].to(weight.device)).to(
            device, torch.float64)
        a.append((part @ x0).cpu())
        b.append((part @ dx).cpu())
    a, b = torch.cat(a), torch.cat(b)
    intercept = a - lower * b
    keep = torch.ones_like(a, dtype=torch.bool)
    coverage = "provided-lines-only"
    if tokens is None:
        s_lo, s_hi = intercept + lower * b, intercept + upper * b
        floor = float(torch.minimum(s_lo, s_hi).max())
        margin = 1e-9 * (1.0 + float(torch.maximum(s_lo.abs(), s_hi.abs()).max()))
        keep = torch.maximum(s_lo, s_hi) >= floor - margin
        coverage = "all-vocabulary-rows (rows that win nowhere on the interval dropped first)"
    rows = [{"token_id": int(index[i]), "intercept": float(intercept[i]), "slope": float(b[i])}
            for i in keep.nonzero().reshape(-1).tolist()]
    return rows, coverage


# --------------------------------------------------------------------------- dose policies


class DoseProbe:
    """Native measurements of one edit at doses in ``[lower, upper]``.

    ``measure(dose)`` returns ``{"value": consumer, "winner": argmax token, "h": final state}``
    (a native run, cached by dose); ``envelope(tokens)`` the decision envelope of the secant
    between the two endpoint measurements (computed once per token set)."""

    def __init__(self, run: Any, measure: Callable[[float], dict[str, Any]], *,
                 lower: float = 0.0, upper: float = 1.0,
                 measured: dict[float, dict[str, Any]] | None = None):
        if not lower < upper:
            raise Refusal("a dose interval needs lower < upper")
        self.run, self._measure = run, measure
        self.lower, self.upper = float(lower), float(upper)
        self.measured: dict[float, dict[str, Any]] = dict(measured or {})
        self._envelopes: dict[Any, dict[str, Any]] = {}

    def measure(self, dose: float) -> dict[str, Any]:
        dose = float(dose)
        if dose not in self.measured:
            self.measured[dose] = self._measure(dose)
        return self.measured[dose]

    def envelope(self, tokens: tuple[int, ...] | None = None) -> dict[str, Any]:
        if tokens not in self._envelopes:
            lo, hi = self.measure(self.lower), self.measure(self.upper)
            rows, coverage = secant_lines(self.run, lo["h"], hi["h"], self.lower, self.upper,
                                          tokens=tokens)
            found = decision_envelope(rows, self.lower, self.upper)
            found["coverage"] = coverage
            self._envelopes[tokens] = found
        return self._envelopes[tokens]


class DosePolicy(abc.ABC):
    """Picks the doses at which an edit is measured natively. ``doses`` returns doses in
    ``[probe.lower, probe.upper]``; it may measure (``probe.measure``) or read the envelope
    (``probe.envelope``) to decide. Every returned dose is measured by ``sweep``."""

    name = "policy"

    @abc.abstractmethod
    def doses(self, probe: DoseProbe) -> list[float]:
        """The doses to measure."""

    def describe(self) -> dict[str, Any]:
        return {"name": self.name}


class EnvelopeDoses(DosePolicy):
    """The two endpoints plus the binary64 probe of every envelope segment that holds neither
    endpoint (module docstring). ``tokens``: compete these tokens only (coverage
    ``provided-lines-only``) instead of the whole vocabulary."""

    name = "envelope"

    def __init__(self, tokens: tuple[int, ...] | None = None):
        self.tokens = None if tokens is None else tuple(int(t) for t in tokens)

    def doses(self, probe: DoseProbe) -> list[float]:
        ends = (Fraction(probe.lower), Fraction(probe.upper))
        out = [probe.lower, probe.upper]
        for seg in probe.envelope(self.tokens)["segments"]:
            left, right = Fraction(seg["left"]), Fraction(seg["right"])
            dose = seg["probe"]["binary64_dose"]
            if dose is not None and not any(left <= e <= right for e in ends):
                out.append(dose)
        return sorted(out)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "tokens": None if self.tokens is None else len(self.tokens)}


class GridDoses(DosePolicy):
    """``n + 1`` evenly spaced doses from ``lower`` to ``upper``."""

    name = "grid"

    def __init__(self, n: int = 4):
        if n < 1:
            raise Refusal("a dose grid needs n >= 1")
        self.n = int(n)

    def doses(self, probe: DoseProbe) -> list[float]:
        step = (probe.upper - probe.lower) / self.n
        return [probe.lower + i * step for i in range(self.n)] + [probe.upper]

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "n": self.n}


class BisectDoses(DosePolicy):
    """Measure both ends; while an interval's two ends name different winners and it is wider
    than ``width``, measure its midpoint and recurse, at most ``budget`` runs in all. Finds
    every change between disagreeing ends to ``width``; misses a middle winner whose
    interval ends agree."""

    name = "bisect"

    def __init__(self, budget: int = 8, width: float = 2.0 ** -6):
        self.budget, self.width = int(budget), float(width)

    def doses(self, probe: DoseProbe) -> list[float]:
        out = {probe.lower, probe.upper}
        stack = [(probe.lower, probe.upper)]
        while stack and len(out) < self.budget:
            lo, hi = stack.pop()
            if hi - lo <= self.width or \
                    probe.measure(lo)["winner"] == probe.measure(hi)["winner"]:
                continue
            mid = (lo + hi) / 2
            probe.measure(mid)
            out.add(mid)
            stack += [(mid, hi), (lo, mid)]
        return sorted(out)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "budget": self.budget, "width": num(self.width, SUPPLIED)}


REGIME = ("envelope intervals: derived-exact for the secant final state between the endpoint "
          "captures (fixed additive final-state edit, bias-free head, common positive RMS); "
          "for the native dose path they are a derived-local forecast, each point is a "
          "measured native run and agrees says whether its winner is the envelope's")


def sweep(probe: DoseProbe, policy: DosePolicy | None = None, *,
          tokens: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Measure the doses ``policy`` picks (default ``EnvelopeDoses``) and report each with the
    envelope's predicted winner; ``tokens`` restricts the envelope's competition."""
    policy = EnvelopeDoses(tokens) if policy is None else policy
    if tokens is None and isinstance(policy, EnvelopeDoses):
        tokens = policy.tokens
    doses = policy.doses(probe)
    for dose in doses:
        probe.measure(dose)
    base = probe.measure(probe.lower)["value"]
    found = probe.envelope(tokens)
    points = []
    for dose in sorted(set(doses)):
        got = probe.measured[dose]
        predicted = envelope_winner(found, dose)
        points.append({"dose": num(dose, SUPPLIED), "value": num(got["value"], MEASURED),
                       "delta": num(got["value"] - base, MEASURED), "winner": got["winner"],
                       "predicted": predicted, "agrees": predicted == got["winner"]})
    segments = [{"left": s["left"], "right": s["right"],
                 "left_float": num(float(Fraction(s["left"])), EXACT),
                 "right_float": num(float(Fraction(s["right"])), EXACT),
                 "winner": s["winner"],
                 "probe": None if s["probe"]["binary64_dose"] is None else
                 num(s["probe"]["binary64_dose"], EXACT)}
                for s in found["segments"]]
    return {"policy": policy.describe(),
            "domain": [num(probe.lower, SUPPLIED), num(probe.upper, SUPPLIED)],
            "points": points, "runs": len(probe.measured),
            "winners": sorted({p["winner"] for p in points}),
            "envelope": {"segments": segments[:SEGMENTS],
                         "omitted": max(0, len(segments) - SEGMENTS),
                         "coverage": found["coverage"],
                         "operator_contract": found["operator_contract"]},
            "regime": REGIME,
            "forecast_authority": LOCAL}


def _winner(logits: Any) -> int:
    return int(logits.reshape(-1).double().argmax())


def dose_sweep(run: Any, binding: Any, reader: Any, *, policy: DosePolicy | None = None,
               donor: Any = None, lower: float = 0.0, upper: float = 1.0,
               tokens: tuple[int, ...] | None = None) -> dict[str, Any]:
    """``sweep`` of ``symbol_finite.edit_bindings(run, [binding], reader.row, dose=d,
    donor=donor)`` (k and v cells; dose 0 is ``run`` itself). Scalar consumer."""
    from .symbol_finite import _value, edit_bindings

    if reader is None or not reader.scalar:
        raise Refusal("a dose sweep needs a scalar consumer (a margin or a logit)")
    j, last = reader.row, run.adapter.layers - 1

    def read(r: Any) -> dict[str, Any]:
        return {"value": _value(r, reader), "winner": _winner(r.read(f"t{j}.logits")),
                "h": f64(r.read(f"t{j}.L{last}.h_out")).reshape(-1)}

    def measure(dose: float) -> dict[str, Any]:
        if dose == 0.0:
            return read(run)
        edited = edit_bindings(run, [binding], j, dose=dose, donor=donor)
        try:
            return read(edited)
        finally:
            edited.close()
    out = sweep(DoseProbe(run, measure, lower=lower, upper=upper), policy, tokens=tokens)
    out["edit"] = ("cells x + dose (target - x), target " +
                   ("zero" if donor is None else f"donor {getattr(donor, 'name', None) or 'run'}"))
    return out


# --------------------------------------------------------------------------- lifetime ledger


def lifetime_ledger(run: Any, bindings: list[Any] | None = None, *, rows: str | None = "all",
                    min_mass: float = 0.1) -> dict[str, Any]:
    """Per binding, one scalar per reader row (module docstring): ``mass`` ``[B, R]`` (sum of
    ``p`` over heads and layers of the row's reads of the binding's value cells, derived-exact)
    and ``peak`` ``[B, R]`` (the largest single-head sum), with ``first``/``last`` reader row
    whose peak reaches ``min_mass`` and a strip per binding (``#`` peak >= ``min_mass``, ``.``
    read below it, ``-`` no value cell read, ``?`` a layer's ``p`` not computed). ``rows``: the
    reader rows (``reads.reader_rows``: default every stepped row to the cursor).
    ``bindings``: default the table's (declared symbols, then token rows)."""
    from mdb.core.records import nums

    from ..measure.readout import computed
    from ..measure.reads import Source, reader_rows
    from .binding import declared
    from .table import _token_rows

    torch = _torch()
    if bindings is None:
        users = list(declared(run).values())
        bindings = users + _token_rows(run, run.parse(run.where)[0], users)
    found = reader_rows(run, Source(0), rows)
    adapter = run.adapter
    heads, kv, layers = adapter.num_heads, adapter.num_kv_heads, adapter.layers
    kappa = [h // (heads // kv) for h in range(heads)]
    n, width = len(bindings), max(found) + 1
    owner = torch.full((layers, kv, width), -1, dtype=torch.long)   # value cell -> binding
    for b, binding in enumerate(bindings):
        for row in {c.row for c in binding.cells}:
            if row < width:
                for layer in range(layers):
                    for g in range(kv):
                        if binding.covers(row, layer, g, "v"):
                            owner[layer, g, row] = b
    mass = torch.zeros(n, len(found), dtype=torch.float64)
    peak = torch.zeros(n, len(found), dtype=torch.float64)
    read = torch.zeros(n, len(found), dtype=torch.bool)
    pending = [False] * len(found)
    for i, j in enumerate(found):
        for layer in range(layers):
            address = f"t{j}.L{layer}.p"
            if j < run.first_row or not computed(run, address):
                pending[i] = True
                continue
            p = f64(run.read(address)).reshape(heads, -1)
            index = owner[layer][kappa, : p.shape[1]]                      # (H, T)
            held = index >= 0
            per = torch.zeros(n, heads, dtype=torch.float64)
            per.index_put_((index[held], held.nonzero()[:, 0]), p[held], accumulate=True)
            mass[:, i] += per.sum(1)
            peak[:, i] = torch.maximum(peak[:, i], per.max(1).values)
            read[:, i] |= torch.bincount(index[held], minlength=n) > 0
    out = []
    for b, binding in enumerate(bindings):
        live = [found[i] for i in range(len(found)) if peak[b, i] >= min_mass]
        strip = "".join("?" if pending[i] else "#" if peak[b, i] >= min_mass else
                        "." if read[b, i] else "-" for i in range(len(found)))
        entry = {"symbol": binding.name, "first": f"t{live[0]}" if live else None,
                 "last": f"t{live[-1]}" if live else None}
        if len(strip) <= 4096:
            entry["strip"] = strip
        out.append(entry)
    return {"rows": [found[0], found[-1] + 1], "count": len(found),
            "min_mass": num(float(min_mass), SUPPLIED), "bindings": out,
            "mass": nums(mass, EXACT), "peak": nums(peak, EXACT),
            "meaning": "per binding and reader row: sum over heads and layers of the native p of "
                       "the row's reads of the binding's value cells (mass) and the largest "
                       "one-head sum (peak); rows are a half-open range"}


# --------------------------------------------------------------------------- identity


RELATIONS = ("other-scope", "other-arguments", "agrees", "witness")


@dataclass(frozen=True)
class InterfaceRow:
    """One occurrence of a binding's interface: ``scope``, ``arguments`` and ``result`` as
    canonical bytes (compared bytewise); ``shown`` a readable form of each (not compared)."""

    scope: bytes
    occurrence: str
    arguments: bytes
    result: bytes
    shown: dict[str, Any] = field(default_factory=dict, compare=False)


def interface_compare(a: InterfaceRow, b: InterfaceRow) -> str:
    """``other-scope``, ``other-arguments``, ``agrees`` or ``witness`` (equal scope and
    arguments, different result)."""
    if a.scope != b.scope:
        return "other-scope"
    if a.arguments != b.arguments:
        return "other-arguments"
    return "agrees" if a.result == b.result else "witness"


def _canon(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _tensor_bytes(x: Any) -> bytes:
    x = x.detach().to("cpu").contiguous()
    return str(x.dtype).encode() + _canon(list(x.shape)) + x.reshape(-1).view(
        _torch().uint8).numpy().tobytes()


def cell_bytes(run: Any, binding: Any, row: int) -> bytes:
    """The binding's k/v cells at rows ``<= row`` as stored (native dtype, post-RoPE keys), in
    the order (layer, port, KV head, the cell's rank among the binding's rows): the bytes do
    not depend on the absolute row numbers, only on the values."""
    from .symbol_finite import binding_cells

    adapter = run.adapter
    cells = binding_cells(binding, row, adapter.layers, adapter.num_kv_heads)
    rank = {s: i for i, s in enumerate(sorted({key[2] for key in cells}))}
    parts = []
    for (layer, port, s), heads in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                                        rank[kv[0][2]])):
        cache = run.read_cache(layer, port)[0]
        if cache.shape[1] > s:
            block = cache[heads, s]
        elif port == "v":
            block = run.read(f"t{s}.L{layer}.v").reshape(adapter.num_kv_heads, -1)[heads]
        else:
            block = run.read(f"t{s}.L{layer}.kr")[0, heads, s]
        parts.append(_canon([layer, port, heads, rank[s]]) + _tensor_bytes(block))
    return b"".join(parts)


def binding_write(run: Any, binding: Any, row: int) -> Any:
    """The binding's write into reader row ``row``, summed over its reads (float64, ``(d,)``):
    ``sum p[h, s] W_O,h v[kappa(h), s]`` over the value cells it holds (P06/P07)."""
    from ..measure.readout import head_mix

    torch = _torch()
    total, weights = None, {}
    for layer in range(run.adapter.layers):
        mix = head_mix(run, row, layer, weights)
        own = torch.tensor([[binding.covers(s, layer, g, "v") for s in range(mix.p.shape[1])]
                            for g in range(run.adapter.num_kv_heads)], dtype=torch.bool)
        parts = mix.o_parts()[own[mix.kappa]].sum(0)
        total = parts if total is None else total + parts
    return total


def _consumer(consumer: Any) -> Any:
    if isinstance(consumer, Margin):
        return {"kind": "margin", "a": int(consumer.a), "b": int(consumer.b)}
    if consumer is None:
        return None
    return {"kind": type(consumer).__name__.lower(), "text": getattr(consumer, "text",
                                                                     str(consumer))}


def interface_row(run: Any, binding: Any, *, row: int | None = None,
                  arguments: Any = "cells", result: Any = None, sets: list[Any] | None = None,
                  consumer: Any = None, scope: dict[str, Any] | None = None) -> InterfaceRow:
    """The interface row of ``binding`` read at reader row ``row`` (default the cursor's).

    ``arguments``: ``"cells"`` (``cell_bytes``), a JSON-able value the caller supplies (the
    abstract argument, e.g. ``{"country": "France"}``) or a callable ``(run, binding) ->``
    JSON-able. ``result``: ``"content"`` (per candidate set of ``sets``, the best token of the
    binding's write; ``symbols.content``), ``"write"`` (the float64 bytes of ``binding_write``),
    ``"effect"`` (the float64 bytes of its exact contribution to the scalar ``consumer``) or a
    callable; default ``"content"`` with ``sets``, else ``"write"``. The scope binds the model
    identity, the execution profile, the consumer or sets, the result and argument kinds, the
    horizon (the cursor's stop, row-relative) and whether the run carries edits; ``scope`` adds
    caller entries (an intervention class, a task, the edit applied)."""
    from ..measure.readout import readout
    from .table import content, readout_basis

    torch = _torch()
    j = int(run.where.split(".")[0][1:]) if row is None else int(row)
    result = ("content" if sets else "write") if result is None else result
    if isinstance(arguments, str) and arguments == "cells":
        args = cell_bytes(run, binding, j)
        shown_args: Any = {"cells_sha256": _sha(args)}
    else:
        value = arguments(run, binding) if callable(arguments) else arguments
        args, shown_args = _canon(value), value
    if callable(result):
        value = result(run, binding)
        res, shown_res = _canon(value), value
    elif result == "content":
        if not sets:
            raise Refusal("a content result needs candidate sets")
        found = content(run, binding_write(run, binding, j), sets, readout_basis(run, j))
        shown_res = {c.name: found[c.name]["best"] for c in sets}
        res = _canon(shown_res)
    elif result == "write":
        res = binding_write(run, binding, j).numpy().tobytes()
        shown_res = {"write_sha256": _sha(res)}
    elif result == "effect":
        reader = readout(run, consumer)
        if not reader.scalar:
            raise Refusal("an effect result needs a scalar consumer")
        effect = float(f64(reader.vector) @ binding_write(run, binding, j))
        res = torch.tensor(effect, dtype=torch.float64).numpy().tobytes()
        shown_res = {"effect": effect}
    else:
        raise Refusal(f"result is content, write, effect or a callable, not {result!r}")
    stop = run.where.split(".", 1)[1]
    body = {"model": run.adapter.model_identity, "execution": dict(run.adapter.execution),
            "consumer": _consumer(consumer),
            "sets": None if not sets else [[c.name, list(c.tokens)] for c in sets],
            "arguments": arguments if isinstance(arguments, str) else
            "callable" if callable(arguments) else "supplied",
            "result": result if isinstance(result, str) else "callable",
            "horizon": stop, "edited": bool(run.edited), **(scope or {})}
    return InterfaceRow(_canon(body), f"{getattr(run, 'name', None) or 'run'}:{binding.name}"
                        f"@t{j}", args, res,
                        {"arguments": shown_args, "result": shown_res, "scope": _sha(_canon(body))})


def witnesses(rows: list[InterfaceRow], *, limit: int = 16) -> dict[str, Any]:
    """Compare every pair of interface rows; report the count of each relation and the
    witnesses (equal scope and arguments, different results), at most ``limit`` listed."""
    counts = dict.fromkeys(RELATIONS, 0)
    found = []
    for i in range(len(rows)):
        for k in range(i + 1, len(rows)):
            relation = interface_compare(rows[i], rows[k])
            counts[relation] += 1
            if relation == "witness":
                found.append({"a": rows[i].occurrence, "b": rows[k].occurrence,
                              "scope_sha256": _sha(rows[i].scope),
                              "arguments_sha256": _sha(rows[i].arguments),
                              "results": [rows[i].shown.get("result"),
                                          rows[k].shown.get("result")]})
    return {"rows": len(rows), "pairs": counts, "witnesses": found[:limit],
            "omitted": max(0, len(found) - limit),
            "verdict": ("counterexample: not one symbol over this interface" if found else
                        "no counterexample on these pairs (not a certificate)")}


__all__ = ["BisectDoses", "DosePolicy", "DoseProbe", "EnvelopeDoses", "GridDoses",
           "InterfaceRow", "RELATIONS", "REGIME", "binding_write", "cell_bytes",
           "decision_envelope", "dose_sweep", "envelope_winner", "interface_compare",
           "interface_row", "lifetime_ledger", "rational", "secant_lines", "sweep",
           "witnesses"]
