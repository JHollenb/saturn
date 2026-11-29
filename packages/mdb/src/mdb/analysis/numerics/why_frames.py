"""Grouped-unit frames for ``why`` on transformers (why v2): pure frame logic, no model code.

A transformer ``why`` walks residual-stream units u = (row, level): level l is the residual entering layer l
(level 0 = embedding, level L = final). The parents of (w, l+1) are (w, l) (own row: skip, attention to self, MLP)
and (r, l) for every row r that w attends to at layer l (a *read* of row r at level l). Every frame is one level.

Held effects (computed by the caller): inject a parent's donor delta, let only the child respond at l+1, let only
the units already in the walk respond above, hold everything else at base, and read the consumer margin change as a
share of D (median over the item's donors). For each child the caller supplies

    single[j]       held effect of parent j alone,
    prefix[s]       held effect of the top-(s+1) parents (by ``single``) injected together,
    own             held effect of the child's own donor delta.

``choose_set`` keeps a single parent when it explains >= 1 - eps of ``own`` (a chain frame), otherwise the shortest
prefix that does (an influence-set frame); parents below ``tau`` are never added. ``1 - prefix/own`` is the unit
remainder; it says whether a chain view is valid at that unit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DATA, ADDR, MIXED = "data", "addr", "mixed"


@dataclass(frozen=True)
class Edge:
    src: tuple            # (row, level) read
    dst: tuple            # (row, level written)
    share: float          # held effect of src alone through dst, / D
    channel: str = DATA   # data | addr | mixed (attention pattern frozen at base keeps >= hi of the edge -> data)

    @property
    def read(self) -> bool:
        return self.src[0] != self.dst[0]


@dataclass
class Frame:
    k: int
    level: int
    units: list                                   # rows kept at this level
    edges: list = field(default_factory=list)     # Edge into frame k-1 units
    unit_rem: dict = field(default_factory=dict)  # child row (frame k-1) -> remainder of its parent set
    mode: dict = field(default_factory=dict)      # child row -> chain | set | stall
    remainder: float | None = None                # 1 - joint(frame units, through the walk) / D


@dataclass
class Walk:
    """What a walk visited, in residual coordinates (any unit type converts to this for scoring)."""
    visited: set
    edges: list
    frames: int
    remainders: list = field(default_factory=list)  # frame / unit remainders seen on the walk


def med_ratio(x: np.ndarray, D: np.ndarray) -> np.ndarray:
    """x, D: [..., donors] -> median over donors of x / D (|D| <= 1e-6 ignored; all ignored -> nan)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.abs(D) > 1e-6, x / np.where(np.abs(D) > 1e-6, D, 1.0), np.nan)
    out = np.full(r.shape[:-1], np.nan)
    ok = ~np.isnan(r).all(-1)
    out[ok] = np.nanmedian(r[ok], -1)
    return out


def choose_set(single, prefix, own, tau: float, eps: float, chain_only: bool = False):
    """Parents to keep for one child. ``single``: effects in the order the prefixes were built (descending).
    Returns (n kept, remainder, mode). mode: chain (1 parent), set (> 1), stall (none >= tau)."""
    single = np.asarray(single, float)
    n_ok = int(np.sum(np.nan_to_num(single, nan=-np.inf) >= tau))
    if n_ok == 0:
        return 0, 1.0, "stall"
    if not np.isfinite(own) or abs(own) < 1e-9:
        own = 1.0
    if chain_only:
        n = 1
    else:
        n = n_ok
        for s in range(n_ok):
            if np.isfinite(prefix[s]) and prefix[s] / own >= 1 - eps:
                n = s + 1
                break
    rem = 1.0 - float(prefix[n - 1]) / own if np.isfinite(prefix[n - 1]) else 1.0
    return n, rem, "chain" if n == 1 else "set"


def channel(total: float, frozen: float, lo: float = .35, hi: float = .65) -> str:
    """Share of an edge kept with the attention pattern frozen at base: >= hi data, <= lo addr, else mixed."""
    if not np.isfinite(total) or abs(total) < 1e-9 or not np.isfinite(frozen):
        return MIXED
    s = frozen / total
    return DATA if s >= hi else ADDR if s <= lo else MIXED


def to_walk(frames: list) -> Walk:
    vis, edges, rems = set(), [], []
    for f in frames:
        vis |= {(r, f.level) for r in f.units}
        edges += list(f.edges)
        if f.remainder is not None:
            rems.append(f.remainder)
    return Walk(vis, edges, len(frames), rems)


@dataclass(frozen=True)
class Truth:
    """Sealed truth for one specimen. Read-site specimens: a read of ``bridge`` by the consumer at a level in
    ``read_levels`` (and, if given, a visit of one of ``site``). Address specimens: an own-row edge at ``own_row``
    with level in ``own_levels``. Control: no unit of ``bridge`` (level >= 1) on the walk."""
    bridge: int | None = None
    read_levels: tuple = ()
    site: tuple = ()
    channel: str = DATA
    wrong_levels: tuple = ()
    own_row: int | None = None
    own_levels: tuple = ()
    control: bool = False


def score(walk: Walk, truth: Truth, consumer: int) -> dict:
    reads = [e for e in walk.edges if e.read and e.src[0] == truth.bridge and e.dst[0] == consumer]
    dom = max(reads, key=lambda e: e.share).src[1] if reads else None
    out = {"frames": walk.frames, "dominant_read_level": dom, "n_reads": len(reads)}
    if truth.control:
        hit = any(e.src[0] == truth.bridge for e in walk.edges) or any(
            r == truth.bridge and l >= 1 for r, l in walk.visited)
        out.update(false_reach=bool(hit), reach=None, channel_ok=None)
        return out
    if truth.own_row is not None:
        tr = [e for e in walk.edges if e.src[0] == e.dst[0] == truth.own_row and e.src[1] in truth.own_levels]
        out.update(reach=bool(tr), channel_ok=any(e.channel == truth.channel for e in tr) if tr else False)
        return out
    tr = [e for e in reads if e.src[1] in truth.read_levels]
    site_ok = (not truth.site) or any(u in walk.visited for u in truth.site)
    out.update(reach=bool(tr) and site_ok, read_ok=bool(tr), site_ok=site_ok,
               channel_ok=any(e.channel == truth.channel for e in tr) if tr else False,
               wrong_level=any(e.src[1] in truth.wrong_levels for e in reads) if truth.wrong_levels else None,
               dominant_ok=dom in truth.read_levels if dom is not None else False)
    return out


def render(frames: list, consumer: int, *, names=None) -> str:
    """One line per frame: level, units, and the edges into the previous frame with share, channel, remainder."""
    nm = names or (lambda r: f"t{r}")
    out = [f"#0 M@{nm(consumer)}"]
    for f in frames:
        parts = []
        for e in f.edges:
            parts.append(f"{nm(e.src[0])}.h{e.src[1]}->{nm(e.dst[0])} {e.share:.2f} {e.channel}"
                         f"{' READ' if e.read else ''}")
        rem = "" if f.remainder is None else f" rem {f.remainder:.2f}"
        modes = ",".join(f"{nm(w)}:{m}" for w, m in sorted(f.mode.items()))
        out.append(f"#{f.k} h{f.level} [{' '.join(nm(r) for r in f.units)}]{rem} ({modes}) " + "; ".join(parts))
    return "\n".join(out)


__all__ = ["Edge", "Frame", "Walk", "Truth", "med_ratio", "choose_set", "channel", "to_walk", "score", "render",
           "DATA", "ADDR", "MIXED"]
