"""Symbiosis Orchestrator #2 — Deterministic Role Allocation (CP8 §8, F2).

Chooses the operational role (`CALCULATE`, `RETRIEVE`, `TEACH`, `EXECUTE`,
`CONVERSE`, `ABSTAIN`) before any model call so deterministic engines handle
exact work, hint-mode (the Satella Core specification Tier F1) protects
independent judgment during learning/coursework, and effectful execution is
explicitly separated from conversation.

Stdlib-only by construction: obeys `tests/test_the_orchestrator_cannot_spend.py`
so it cannot import any network, process, or spend-capable module. Callers pass
open door names and turn signals as plain data.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class OrchestratorRole(str, Enum):
    """Closed role set from CP8 §8 / deterministic role allocation."""

    CALCULATE = "calculate"
    RETRIEVE = "retrieve"
    TEACH = "teach"
    EXECUTE = "execute"
    CONVERSE = "converse"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class RoleAllocation:
    """Deterministic role decision with structural rationale (never free user text)."""

    role: OrchestratorRole
    secondary_roles: tuple[OrchestratorRole, ...] = ()
    reason: str = ""
    hint_mode: bool = False
    requires_confirmation: bool = False
    deterministic_only: bool = False

    def to_dict(self) -> dict:
        return {
            "role": self.role.value,
            "secondary_roles": [r.value for r in self.secondary_roles],
            "reason": self.reason,
            "hint_mode": self.hint_mode,
            "requires_confirmation": self.requires_confirmation,
            "deterministic_only": self.deterministic_only,
        }


_CALC_ACTION_RE = re.compile(
    r"\b(?:calculate|compute|solve|simplify|factor|differentiate|integrate|"
    r"calcule[rz]?|r[ée]sou(?:dre|s))\b"
    r"|(?:\d+(?:\.\d+)?\s*[\+\-\*\/\^×÷]\s*\d+(?:\.\d+)?)",
    re.I,
)

_CALC_CONCEPT_RE = re.compile(
    r"\b(?:derivative|integral|mean|median|std(?:dev)?|variance|t-?test|p-?value|"
    r"chi-?square|z-?score|regression|correlation|"
    r"d[ée]riv[ée]e?|int[ée]grale?|moyenne|m[ée]diane|[ée]cart-?type)\b",
    re.I,
)

_TEACH_RE = re.compile(
    r"\b(?:explain|teach me|how does|why does|help me understand|walk me through|hint|don'?t give me the answer|"
    r"explique(?:-moi)?|apprends-moi|comment fonctionne|pourquoi|aide-moi [àa] comprendre|indice|sans me donner la r[ée]ponse)\b",
    re.I,
)

_RETRIEVE_RE = re.compile(
    r"\b(?:look up|search|find|check|what'?s due|grades?|deadline|paper|arxiv|wiki(?:pedia)?|strike|"
    r"cherche[rz]?|trouve[rz]?|v[ée]rifie[rz]?|notes?|devoirs?|gr[èe]ve|calendrier|agenda)\b",
    re.I,
)

_EXECUTE_RE = re.compile(
    r"\b(?:write a note|save a note|draft an? email|sign me up|withdraw me|run (?:the )?tests?|"
    r"[ée]cris une note|note[- ]?(?:le|la|ça)|brouillon|inscris-moi|d[ée]sinscris-moi|lance les tests)\b",
    re.I,
)

_ACTION_DOORS = frozenset({"write", "repo"})
_LOOKUP_DOORS = frozenset({"world", "school", "project", "screen"})


def allocate_role(
    text: str,
    *,
    open_doors: Iterable[str] = (),
    has_write_intent: bool = False,
    has_math_signal: bool = False,
    is_sealed: bool = False,
    model_available: bool = True,
) -> RoleAllocation:
    """Deterministically assign the turn's primary and secondary roles.

    Priority order:
    1. `EXECUTE` when a write/action intent or action door (`write`, `repo`) is active.
    2. `CALCULATE` when exact math/statistics is requested (`deterministic_only=True` when pure).
    3. `TEACH` when the user asks to understand/learn (defaults to `hint_mode=True` per Tier F1).
    4. `RETRIEVE` when lookup doors or search/coursework signals are present.
    5. `ABSTAIN` if `model_available=False` and no deterministic role handles the turn.
    6. `CONVERSE` otherwise (default personal/companion register).
    """
    line = " ".join((text or "").split())
    doors = frozenset(str(d).strip().lower() for d in open_doors if d)

    if not line:
        return RoleAllocation(
            role=OrchestratorRole.ABSTAIN,
            reason="empty_input",
            deterministic_only=True,
        )

    calc_action = bool(has_math_signal) or bool(_CALC_ACTION_RE.search(line))
    calc_concept = bool(_CALC_CONCEPT_RE.search(line))
    calc_hit = calc_action or calc_concept
    teach_hit = bool(_TEACH_RE.search(line))
    retrieve_hit = bool(doors & _LOOKUP_DOORS) or bool(_RETRIEVE_RE.search(line))
    execute_hit = bool(has_write_intent) or bool(doors & _ACTION_DOORS) or bool(_EXECUTE_RE.search(line))

    # Sealed turns never route to external execution/lookup; keep private conversation or local math.
    if is_sealed:
        if calc_action:
            return RoleAllocation(
                role=OrchestratorRole.CALCULATE,
                reason="sealed_local_calculation",
                deterministic_only=True,
            )
        return RoleAllocation(
            role=OrchestratorRole.CONVERSE if model_available else OrchestratorRole.ABSTAIN,
            reason="sealed_turn_converse" if model_available else "sealed_no_model",
            deterministic_only=not model_available,
        )

    if execute_hit:
        secondary = tuple(
            r for r, flag in (
                (OrchestratorRole.RETRIEVE, retrieve_hit),
                (OrchestratorRole.CALCULATE, calc_hit),
            ) if flag
        )
        return RoleAllocation(
            role=OrchestratorRole.EXECUTE,
            secondary_roles=secondary,
            reason="action_door_or_write_intent",
            requires_confirmation=True,
            deterministic_only=False,
        )

    # Conceptual teaching requests ("explain how variance works") route to TEACH (hint-mode)
    # unless an explicit numeric computation / solve verb is requested.
    if teach_hit and not calc_action:
        secondary = tuple(
            r for r, flag in (
                (OrchestratorRole.CALCULATE, calc_concept),
                (OrchestratorRole.RETRIEVE, retrieve_hit),
            ) if flag
        )
        return RoleAllocation(
            role=OrchestratorRole.TEACH,
            secondary_roles=secondary,
            reason="explanation_or_learning_request",
            hint_mode=True,  # Tier F1: preserve independent judgment by default
            deterministic_only=False,
        )

    if calc_hit:
        secondary = tuple(
            r for r, flag in (
                (OrchestratorRole.TEACH, teach_hit),
                (OrchestratorRole.RETRIEVE, retrieve_hit),
            ) if flag
        )
        return RoleAllocation(
            role=OrchestratorRole.CALCULATE,
            secondary_roles=secondary,
            reason="exact_math_or_statistics",
            hint_mode=teach_hit,
            deterministic_only=not teach_hit and not retrieve_hit,
        )

    if teach_hit:
        secondary = (OrchestratorRole.RETRIEVE,) if retrieve_hit else ()
        return RoleAllocation(
            role=OrchestratorRole.TEACH,
            secondary_roles=secondary,
            reason="explanation_or_learning_request",
            hint_mode=True,
            deterministic_only=False,
        )

    if retrieve_hit:
        return RoleAllocation(
            role=OrchestratorRole.RETRIEVE,
            reason="lookup_door_or_query_signal",
            deterministic_only=False,
        )

    if not model_available:
        return RoleAllocation(
            role=OrchestratorRole.ABSTAIN,
            reason="ind3_no_deterministic_route",
            deterministic_only=True,
        )

    return RoleAllocation(
        role=OrchestratorRole.CONVERSE,
        reason="default_companion_turn",
        deterministic_only=False,
    )


__all__ = [
    "OrchestratorRole",
    "RoleAllocation",
    "allocate_role",
]
