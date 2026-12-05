"""Action side-effect classification (`READ`, `REVERSIBLE`, `IRREVERSIBLE`).

Separates classification of what an action does to the external world from the
gates that authorize it:
- `READ`: observes state and mutates nothing.
- `REVERSIBLE`: mutates state with a named, tested compensating undo action.
- `IRREVERSIBLE`: sending, posting, deleting, or spending — cannot be undone.
"""
from __future__ import annotations

from enum import Enum


class Effect(str, Enum):
    """Side-effect class of a tool or delegated action."""

    READ = "read"
    REVERSIBLE = "reversible"
    IRREVERSIBLE = "irreversible"


EFFECT_ORDER: tuple[Effect, ...] = (
    Effect.READ,
    Effect.REVERSIBLE,
    Effect.IRREVERSIBLE,
)


def is_write(effect: Effect) -> bool:
    """Return True when an effect mutates state outside the process."""
    return effect != Effect.READ


__all__ = ["EFFECT_ORDER", "Effect", "is_write"]
