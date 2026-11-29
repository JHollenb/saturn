"""Symbols: the symbol table (``table``) and what builds on it: candidates, liveness, binding
kinds (``components``, ``subspace``), the cross-item circuit map, rows and probes, sealed maps
and traces, and the table's dataframe form (``frame``).

Sublayer above ``circuits`` (``numerics < predict < measure < circuits < symbols < features``):
module-level imports reach only the sublayers up to ``symbols``.
"""
