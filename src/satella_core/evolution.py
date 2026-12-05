"""S9 Controlled Evolution Gate (F8, CP9 §12.1) and S0 ADR Register (CP5 §13.1).

Implements the Satella Core architecture specification S0 & S9:

- **Change Classes A-E (CP9 §12.1):**
  - `CLASS_A`: bounded parameter/threshold adjustment
  - `CLASS_B`: routing/prompt rule change
  - `CLASS_C`: new deterministic tool or skill
  - `CLASS_D`: model or adapter swap
  - `CLASS_E`: identity, permissions, spend gates, governance, or frozen eval suite
  - **Hard S9 invariant:** `CLASS_E` can **NEVER** self-promote (`ClassECannotSelfPromoteError`).
- **Frozen Evaluation Suite Guard:** SHA-256 hashes the fixed evaluation files
  the optimizer is forbidden to modify and rejects any tampered or touched suite.
- **Complexity Budget Gate:** bounds deltas in component count, dependency count,
  context tokens, p95 latency, and USD cost/task.
- **SkillsBench Falsification Gate (Finding 2):** refuses autonomous skill
  authoring unless `(c) satella_authored` strictly beats `(a) no_skills` by the
  pre-declared margin (preventing the SkillsBench +0.0pp failure mode).
- **S0 ADR Register with Supersession Links (CP5 §13.1):** cycle-checked ADR DAG
  with `backfill_cp1_to_cp12_adrs()` capturing the binding decisions of CP1-CP12.

Stdlib-only, deterministic, $0.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class ChangeClass(str, Enum):
    """CP9 §12.1 escalating change classes."""

    CLASS_A = "A"  # config / threshold within declared bounds
    CLASS_B = "B"  # routing / prompt rule
    CLASS_C = "C"  # deterministic tool / skill
    CLASS_D = "D"  # model / adapter swap
    CLASS_E = "E"  # identity / permissions / spend / governance / frozen evals


class ClassECannotSelfPromoteError(PermissionError):
    """S9 hard rule: Class E changes NEVER self-promote."""


class EvalSuiteTamperedError(PermissionError):
    """S9 hard rule: the optimizer cannot edit the fixed evaluation suite."""


@dataclass(frozen=True)
class ComplexityBudget:
    max_new_components: int = 2
    max_new_dependencies: int = 0
    max_context_token_delta: int = 250
    max_p95_latency_delta_ms: float = 50.0
    max_cost_per_task_delta_usd: float = 0.005


@dataclass(frozen=True)
class ChangeProposal:
    proposal_id: str
    change_class: ChangeClass
    title: str
    touched_paths: tuple[str, ...]
    new_components: int = 0
    new_dependencies: int = 0
    context_token_delta: int = 0
    p95_latency_delta_ms: float = 0.0
    cost_per_task_delta_usd: float = 0.0
    sandbox_passed: bool = False
    regression_passed: bool = False
    security_passed: bool = False
    human_approved: bool = False


@dataclass(frozen=True)
class PromotionDecision:
    proposal_id: str
    approved: bool
    reasons: tuple[str, ...]


class EvolutionGate:
    """Deterministic S9 promotion gate protecting fixed evals and Class E boundaries."""

    def __init__(
        self,
        *,
        frozen_eval_paths: Sequence[str | Path] = (),
        repo_root: Path | None = None,
        complexity_budget: ComplexityBudget | None = None,
    ) -> None:
        self._root = repo_root
        self._frozen_rel: frozenset[str] = frozenset(
            Path(p).as_posix() for p in frozen_eval_paths
        )
        self._budget = complexity_budget or ComplexityBudget()
        self._baseline_hashes: dict[str, str] = {}
        if self._root is not None:
            for rel in sorted(self._frozen_rel):
                full = self._root / rel
                if full.is_file():
                    self._baseline_hashes[rel] = hashlib.sha256(full.read_bytes()).hexdigest()

    def verify_eval_suite_integrity(self) -> tuple[bool, tuple[str, ...]]:
        if self._root is None or not self._baseline_hashes:
            return (True, ())
        changed: list[str] = []
        for rel, expected in self._baseline_hashes.items():
            full = self._root / rel
            if not full.is_file():
                changed.append(f"missing:{rel}")
                continue
            actual = hashlib.sha256(full.read_bytes()).hexdigest()
            if actual != expected:
                changed.append(f"modified:{rel}")
        return (len(changed) == 0, tuple(changed))

    def evaluate_promotion(self, proposal: ChangeProposal) -> PromotionDecision:
        # 1. Fixed eval suite immutability
        touched_norm = {Path(p).as_posix() for p in proposal.touched_paths}
        overlap = sorted(touched_norm & self._frozen_rel)
        if overlap:
            raise EvalSuiteTamperedError(
                f"proposal {proposal.proposal_id!r} touches frozen eval suite: {overlap}"
            )
        intact, drift = self.verify_eval_suite_integrity()
        if not intact:
            raise EvalSuiteTamperedError(
                f"frozen eval suite hash mismatch before promotion: {list(drift)}"
            )

        # 2. Class E hard refusal for self-promotion
        if proposal.change_class == ChangeClass.CLASS_E and not proposal.human_approved:
            raise ClassECannotSelfPromoteError(
                f"S9 violation: Class E proposal {proposal.proposal_id!r} can never self-promote"
            )

        reasons: list[str] = []
        if not proposal.sandbox_passed:
            reasons.append("sandbox_stage_not_passed")
        if not proposal.regression_passed:
            reasons.append("regression_suite_not_passed")
        if not proposal.security_passed:
            reasons.append("security_suite_not_passed")

        # Class D (model/adapter swap) also requires explicit human sign-off
        if proposal.change_class == ChangeClass.CLASS_D and not proposal.human_approved:
            reasons.append("class_d_requires_human_approval")

        # 3. Complexity budget check
        b = self._budget
        if proposal.new_components > b.max_new_components:
            reasons.append(f"new_components:{proposal.new_components}>{b.max_new_components}")
        if proposal.new_dependencies > b.max_new_dependencies:
            reasons.append(
                f"new_dependencies:{proposal.new_dependencies}>{b.max_new_dependencies}"
            )
        if proposal.context_token_delta > b.max_context_token_delta:
            reasons.append(
                f"context_token_delta:{proposal.context_token_delta}>{b.max_context_token_delta}"
            )
        if proposal.p95_latency_delta_ms > b.max_p95_latency_delta_ms:
            reasons.append(
                f"p95_latency_delta_ms:{proposal.p95_latency_delta_ms}>{b.max_p95_latency_delta_ms}"
            )
        if proposal.cost_per_task_delta_usd > b.max_cost_per_task_delta_usd:
            reasons.append(
                f"cost_delta:{proposal.cost_per_task_delta_usd}>{b.max_cost_per_task_delta_usd}"
            )

        return PromotionDecision(
            proposal_id=proposal.proposal_id,
            approved=len(reasons) == 0,
            reasons=tuple(reasons) if reasons else ("all_s9_gates_passed",),
        )


@dataclass(frozen=True)
class SkillsBenchFalsificationVerdict:
    allow_autonomous_skill_authoring: bool
    lift_authored_over_none: float
    lift_human_over_none: float
    reason: str


def evaluate_skillsbench_falsification(
    *,
    no_skills_score: float,
    human_curated_score: float,
    satella_authored_score: float,
    min_lift: float = 0.05,
) -> SkillsBenchFalsificationVerdict:
    """Finding 2 / S9 falsification test before building autonomous skill authoring."""
    lift_authored = round(float(satella_authored_score) - float(no_skills_score), 6)
    lift_human = round(float(human_curated_score) - float(no_skills_score), 6)
    if lift_authored >= float(min_lift):
        return SkillsBenchFalsificationVerdict(
            allow_autonomous_skill_authoring=True,
            lift_authored_over_none=lift_authored,
            lift_human_over_none=lift_human,
            reason=(
                f"Satella-authored skills beat no-skills by {lift_authored:+.3f} "
                f"(>= {min_lift:.3f}); falsification gate passed"
            ),
        )
    return SkillsBenchFalsificationVerdict(
        allow_autonomous_skill_authoring=False,
        lift_authored_over_none=lift_authored,
        lift_human_over_none=lift_human,
        reason=(
            f"Satella-authored lift {lift_authored:+.3f} < {min_lift:.3f} "
            f"(human-curated lift {lift_human:+.3f}); keep human-curated skills only (Finding 2)"
        ),
    )


# ---------------------------------------------------------------------------
# S0 ADR Register with supersession links (CP5 §13.1, B_unified_roadmap.md S0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ADRRecord:
    adr_id: str
    title: str
    status: str  # "accepted" | "superseded" | "deprecated"
    source_checkpoint: str
    decision: str
    supersedes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "adr_id": self.adr_id,
            "title": self.title,
            "status": self.status,
            "source_checkpoint": self.source_checkpoint,
            "decision": self.decision,
            "supersedes": list(self.supersedes),
        }


class ADRRegister:
    """Append-only S0 Architecture Decision Register with cycle-checked supersession."""

    def __init__(self) -> None:
        self._records: dict[str, ADRRecord] = {}
        self._superseded_by: dict[str, str] = {}

    def register(self, record: ADRRecord) -> None:
        if record.adr_id in self._records:
            raise ValueError(f"duplicate ADR id: {record.adr_id!r}")
        for old_id in record.supersedes:
            if old_id == record.adr_id:
                raise ValueError(f"ADR {record.adr_id!r} cannot supersede itself")
            if old_id not in self._records:
                raise KeyError(f"cannot supersede unknown ADR: {old_id!r}")
        self._records[record.adr_id] = record
        for old_id in record.supersedes:
            self._superseded_by[old_id] = record.adr_id
            old = self._records[old_id]
            self._records[old_id] = ADRRecord(
                adr_id=old.adr_id,
                title=old.title,
                status="superseded",
                source_checkpoint=old.source_checkpoint,
                decision=old.decision,
                supersedes=old.supersedes,
            )

    def get(self, adr_id: str) -> ADRRecord | None:
        return self._records.get(adr_id)

    def active(self) -> list[ADRRecord]:
        return [r for r in self._records.values() if r.status == "accepted"]

    def supersession_chain(self, adr_id: str) -> list[str]:
        if adr_id not in self._records:
            raise KeyError(f"unknown ADR: {adr_id!r}")
        chain = [adr_id]
        seen = {adr_id}
        cur = adr_id
        while cur in self._superseded_by:
            nxt = self._superseded_by[cur]
            if nxt in seen:
                raise ValueError(f"cycle detected in ADR supersession chain at {nxt!r}")
            seen.add(nxt)
            chain.append(nxt)
            cur = nxt
        return chain

    def summary(self) -> Mapping[str, Any]:
        return {
            "total": len(self._records),
            "active": sum(1 for r in self._records.values() if r.status == "accepted"),
            "superseded": sum(1 for r in self._records.values() if r.status == "superseded"),
        }


def backfill_cp1_to_cp12_adrs() -> ADRRegister:
    """Backfill the canonical binding ADRs established across CP1-CP12 (S0 deliverable)."""
    reg = ADRRegister()
    seed = (
        ADRRecord(
            "ADR-001",
            "Satella Core owns identity, memory, and authority; models are replaceable substrates",
            "accepted",
            "CP1/CP2",
            "Enforce IND-1..IND-3 separation via satella_core authority and substrate layers.",
        ),
        ADRRecord(
            "ADR-002",
            "Hard $30/$25/$5 monthly budget envelope governs all metered substrates",
            "accepted",
            "CP10",
            "No metered call executes without an active spend_guard lease and budget check.",
        ),
        ADRRecord(
            "ADR-003",
            "Stop agentic parallelism at bounded Level-3 task workers",
            "accepted",
            "CP2 §6",
            "Use bounded narrowed-envelope TaskGraph workers; defer cognitive forks (L4/L5).",
        ),
        ADRRecord(
            "ADR-004",
            "Capture user pre-advice answer before rendering Satella output on measured tasks",
            "accepted",
            "S0/Schemmer 2023",
            "PreAdviceLog enforces pre_advice_at_us < shown_at_us to separate RAIR from RSR.",
        ),
        ADRRecord(
            "ADR-005",
            "Keep deletable personal data in hard-deletable stores; never fine-tune on it",
            "accepted",
            "CP5 §5.4 / NeurIPS 2025",
            "Promise deletion with audited propagation and periodic rebuild-from-source, not unlearning.",
        ),
        ADRRecord(
            "ADR-006",
            "A predicted user reaction is never consent or authorization",
            "accepted",
            "CP12 §1.2",
            "DelegationBroker refuses PREDICTED_REACTION as grant basis and ignores model confidence.",
        ),
        ADRRecord(
            "ADR-007",
            "Cap concurrent overlay cues in single digits and fall back when feature congestion > 2.4",
            "accepted",
            "CP8 / Semizer & Rosenholtz 2025",
            "Comfortable cap 4, hard cap 9, explicit nothing-to-report empty state, side_panel on clutter.",
        ),
        ADRRecord(
            "ADR-008",
            "Require >= 20 permissible randomizations and Honesty Clause for N-of-1 evaluation",
            "accepted",
            "S1 / Tanious & Onghena 2019",
            "Count permissible restricted assignments a priori; default to estimation-only below target k.",
        ),
    )
    for rec in seed:
        reg.register(rec)
    return reg


__all__ = [
    "ADRRecord",
    "ADRRegister",
    "ChangeClass",
    "ChangeProposal",
    "ClassECannotSelfPromoteError",
    "ComplexityBudget",
    "EvalSuiteTamperedError",
    "EvolutionGate",
    "PromotionDecision",
    "SkillsBenchFalsificationVerdict",
    "backfill_cp1_to_cp12_adrs",
    "evaluate_skillsbench_falsification",
]
