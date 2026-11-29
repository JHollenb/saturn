"""Mathematical analysis layer: proof-series identities over captured ports.

Six sublayers, each importing only from the ones before it
(``numerics < predict < measure < circuits < symbols < features``):
``numerics`` holds the labelled numbers and one function per identity (``numerics.finite``,
proof IDs: docs/PROOF-IDS.md, and the ``IDENTITIES`` catalogue); ``predict`` explains a margin
(``predict.explain``), seals forecasts of native values and verifies them (``predict.forecast``,
``predict.verify``) and predicts the change an edit makes (``predict.whatif``); ``measure``
reads, compares and sweeps natively (``measure.reads`` lists who reads a source row);
``circuits`` builds and natively tests circuit records; ``symbols`` builds the symbol table
(``symbols.table``); ``features`` holds SAE and transcoder bases and feature watches.
Every number leaving ``IdentityResult.summary()``, ``explain_margin`` or ``explain_port`` is a
labelled number (authority ``measured | derived-exact | derived-local | bound | supplied``) and
every result has a state (``resolved | unresolved | refused``) with a reason when not resolved. A
refused or unresolved ``IdentityResult.summary()`` makes no claim: its top-level authority is
``None`` and its numbers are inspection-only records ``{value, authority: None, inspection_only}``.
Importing this package does not import torch; functions import it when called.
"""

from . import circuits, features, measure, numerics, predict, symbols
from .features.basis import open_set
from .measure.branches import edit
from .measure.readout import readout
from .numerics.finite import IDENTITIES, IdentityResult, list_identities
from .numerics.labels import f64
from .numerics.verdict import floors, margin_floor
from .predict.consumers import Logit, Margin, Refusal
from .symbols.binding import Binding, Candidates
from .symbols.components import component_binding, component_table

__all__ = ["IDENTITIES", "IdentityResult", "list_identities", "f64", "floors", "margin_floor",
           "Logit", "Margin", "Refusal", "edit", "readout", "Binding", "Candidates",
           "component_binding", "component_table", "open_set", "numerics", "predict", "measure",
           "circuits", "symbols", "features"]
