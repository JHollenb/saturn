"""Consumers and refusals shared by every predict, measure and symbols module.

``Margin`` (``M[a,b] = logits[a] - logits[b]`` of one token row) and ``Logit`` (one logit) are
the declared consumers, ``Refusal`` is raised when a premise fails, and ``run_session_id`` is the
record session id of an in-process run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mdb.core.pointers import seal_digest


class Refusal(ValueError):
    """A forecast or prediction whose premise fails; ``reason`` says which."""


@dataclass(frozen=True)
class Margin:
    """The declared margin ``M[a,b] = logits[a] - logits[b]`` of token row ``row``."""

    row: int
    a: int
    b: int

    @property
    def text(self) -> str:
        return f"t{self.row}.M[{self.a},{self.b}]"


@dataclass(frozen=True)
class Logit:
    """One logit ``logits[i]`` of token row ``row``."""

    row: int
    i: int

    @property
    def text(self) -> str:
        return f"t{self.row}.logits[i={self.i}]"


def run_session_id(run: Any) -> str:
    """The record session id of an in-process run: its model identity and prompt digest."""
    checkpoint = run.checkpoint()
    return "mdb-run:" + seal_digest({"model": checkpoint["model_identity"],
                                     "prompt": checkpoint["prompt_sha256"]})[:32]


__all__ = ["Logit", "Margin", "Refusal", "run_session_id"]
