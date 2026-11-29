"""Bindings: named sets of cache cells, declared on a run, and candidate token sets.

``Binding`` names the key/value cells a symbol lives in (whole rows, single cells, a feature
of a component or a subspace); ``declare`` records one on a run and ``declared`` lists them.
``Candidates`` is a named set of tokens whose readout a table scores. ``symbols.table`` builds
the symbol table from these.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any

from ..measure.readout import computed, first_row
from ..measure.reads import Source, parse_source
from ..predict.consumers import Refusal

_PORTS = ("k", "v")


@dataclass
class Binding:
    """A named set of cache cells: ``cells`` are ``Source`` items (row, layers, KV heads,
    ports)."""

    name: str
    kind: str
    cells: list[Source]
    addresses: list[str]
    _by_row: dict[int, list[Source]] | None = field(default=None, repr=False, compare=False)
    # the circuit-map slot that bound it (``circuit_map.bind``), and labels:
    # ``labels[name] = (value, authority)``, supplied or derived
    role: str | None = field(default=None, compare=False)
    slot: str | None = field(default=None, compare=False)
    map_digest: str | None = field(default=None, compare=False)
    labels: dict[str, Any] = field(default_factory=dict, compare=False)

    def at(self, row: int) -> list[Source]:
        """The cells of source row ``row`` (indexed once: a symbol can hold thousands of rows)."""
        if self._by_row is None:
            index: dict[int, list[Source]] = {}
            for cell in self.cells:
                index.setdefault(cell.row, []).append(cell)
            self._by_row = index
        return self._by_row.get(row, [])

    def whole(self, row: int) -> bool:
        """Whether the binding holds every k/v cell of ``row`` (a whole-row cell ``t<row>``)."""
        return any(c.layers is None and c.kv is None and c.ports is None for c in self.at(row))

    def covers(self, row: int, layer: int, kv: int, port: str) -> bool:
        return any(c.covers(layer, kv, port) for c in self.at(row))

    @classmethod
    def component(cls, run: Any, name: str, cell: str, basis: Any, *,
                  features: list[int] | None = None) -> Any:
        """A sub-cell binding: the value cell ``cell`` split over a residual feature basis into
        per-feature components, the decoder bias and the error (``analysis.symbols.components``). It
        holds no cells of its own (the partition of value cells is unchanged); its components
        add up to the cell's float64 image exactly."""
        from .components import component_binding

        return component_binding(run, name, cell, basis, features=features)

    @classmethod
    def subspace(cls, name: str, layer: int, kv: int, basis: Any, *, authority: str = "supplied",
                 provenance: dict[str, Any] | None = None, row: int | None = None) -> Any:
        """A sub-cell binding: a named subspace of the value cell ``cache.L<layer>.v[kv<kv>]``
        with its basis authority (``fitted`` / ``derived-exact`` / ``supplied``) and provenance
        (``analysis.symbols.subspace``). It holds no cells of its own."""
        from .subspace import subspace_binding

        return subspace_binding(name, layer, kv, basis, authority=authority,
                                provenance=provenance, row=row)


_DECLARED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def declared(run: Any) -> dict[str, Binding]:
    """The user symbols declared on ``run`` in this process, by name."""
    if run not in _DECLARED:
        _DECLARED[run] = {}
    return _DECLARED[run]


def declare(run: Any, name: str, addresses: list[str]) -> Binding:
    """Declare (or redeclare) symbol ``name`` over ``addresses``; ``Refusal`` when it overlaps
    another declared symbol, names a row the cursor's row cannot read or is not a cache row."""
    if not name or not name.replace("_", "").replace("-", "").isalnum() or name == "Unbound":
        raise Refusal(f"a symbol name is letters, digits, '_' or '-' (and not Unbound), not "
                      f"{name!r}")
    if not addresses:
        raise Refusal("a symbol needs at least one address")
    here = int(run.where.split(".")[0][1:])
    cells = [parse_source(run, text) for text in addresses]
    late = [c for c in cells if c.row > here]
    if late:
        raise Refusal(f"t{late[0].row} has not been computed at {run.where}")
    for cell in cells:
        if cell.layers is None or cell.row < first_row(run):
            continue
        for layer in cell.layers:
            for port in cell.ports or _PORTS:
                address = f"t{cell.row}.L{layer}.{port}"
                if not computed(run, address):
                    raise Refusal(f"{address} has not been computed at {run.where}")
    binding = Binding(name, "declared", cells, [c.text for c in cells])
    layers, kv = run.adapter.layers, run.adapter.num_kv_heads
    for other in declared(run).values():
        if other.name == name:
            continue
        for cell in cells:
            for layer in range(layers):
                for k in range(kv):
                    for port in _PORTS:
                        if cell.covers(layer, k, port) and other.covers(cell.row, layer, k,
                                                                         port):
                            raise Refusal(f"{name} overlaps symbol {other.name} at "
                                          f"cache.L{layer}.{port}[kv{k},row={cell.row}]")
    declared(run)[name] = binding
    return binding


@dataclass(frozen=True)
class Candidates:
    """A declared candidate token set for content readouts; ``truth`` is the token the caller
    expects (its rank is reported), or None. ``info``: the ``candidates.CandidateSet`` it was
    built from (words, pieces, provenance), when it was built from words."""

    name: str
    tokens: tuple[int, ...]
    truth: int | None = None
    info: Any = field(default=None, compare=False, repr=False)


__all__ = ["Binding", "Candidates", "declare", "declared"]
