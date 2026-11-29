"""Predict: sealed forecasts of native values, their verification, and the predicted and
measured change an edit makes downstream (``explain``, ``forecast``, ``propagate``,
``supplied``).

Sublayer above ``numerics`` (``numerics < predict < measure < circuits < symbols < features``):
module-level imports reach only ``numerics`` and ``predict``.
"""
