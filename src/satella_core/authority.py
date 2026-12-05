"""Authority tiers (AUTH-0..4), delegation levels (DEL-0..5), and commit gate.

Implements Axis I of the Satella Core architecture specification
and CP2 §7.1 ("Read access is not write access. Permission to PROPOSE is not
permission to COMMIT"):

- `AUTH_4` (constitutional): human-only; models/workers/tools/external content
  are always rejected.
- `AUTH_3` (durable continuity state): models and workers may PROPOSE only
  (deferred for human approval unless an explicit human approval or deterministic
  core policy rule authorizes it with non-external provenance).
- `AUTH_2` (structural configuration): requires human approval or independent
  evaluation promotion context (INV-6).
- `AUTH_1` (operational parameters) & `AUTH_0` (task-local state): permitted
  within bounds for owning policy/task with version + provenance checks.

A predicted user reaction never constitutes human authorization (INV-7, CP12 §1.2).
This module intentionally never imports `prediction` or `profile`.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AuthorityTier(str, Enum):
    """State mutation authority (A_unified_architecture.md §1)."""

    AUTH_0 = "AUTH-0"  # Task-local working state (expires with task)
    AUTH_1 = "AUTH-1"  # Operational parameters (bounded, versioned, revertible)
    AUTH_2 = "AUTH-2"  # Structural configuration (sandbox + eval + promote)
    AUTH_3 = "AUTH-3"  # Durable continuity state (models PROPOSE; governed commit)
    AUTH_4 = "AUTH-4"  # Constitutional / foundational (human only; never self-promoted)


class DelegationLevel(str, Enum):
    """Autonomy / delegation mode per domain/action class (A_unified_architecture.md §3.5)."""

    DEL_0 = "DEL-0"  # Observe only
    DEL_1 = "DEL-1"  # Advise with grounds/uncertainty
    DEL_2 = "DEL-2"  # Prepare draft/plan; no external commit
    DEL_3 = "DEL-3"  # Allowlisted reversible execution
    DEL_4 = "DEL-4"  # Pre-authorized bounded workflow
    DEL_5 = "DEL-5"  # Proactive initiative within separately granted scope


class IndependenceLevel(str, Enum):
    """Model-independence level (CP1 §6, A_unified_architecture.md §4)."""

    IND_0 = "IND-0"  # Model-bound
    IND_1 = "IND-1"  # Provider-adapted behind neutral contract
    IND_2 = "IND-2"  # Continuity-preserving across restart and model swap
    IND_3 = "IND-3"  # Model-optional for bounded tasks
    IND_4 = "IND-4"  # Broad model-optional cognition


class ActorKind(str, Enum):
    """Who originated a state-change proposal."""

    HUMAN = "human"
    CORE_POLICY = "core_policy"
    MODEL = "model"
    WORKER = "worker"
    TOOL = "tool"
    EXTERNAL_CONTENT = "external_content"


class CommitStatus(str, Enum):
    """Outcome of submitting a proposal to the deterministic CommitGate."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DEFERRED_FOR_HUMAN = "deferred_for_human"
    CONFLICT_STALE_VERSION = "conflict_stale_version"


@dataclass(frozen=True)
class StateChangeProposal:
    """Typed request to mutate state at a declared AuthorityTier (INV-1, INV-2)."""

    proposal_id: str
    target_store: str
    authority_tier: AuthorityTier
    operation: str
    payload: dict[str, Any]
    origin_actor: ActorKind
    origin_provenance: str
    source_ids: tuple[str, ...] = ()
    base_version: int | None = None
    created_at: float = field(default_factory=time.time)
    approved_by_human: bool = False
    independent_eval_passed: bool = False
    predicted_reaction: bool = False
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.proposal_id or not self.target_store or not self.operation:
            raise ValueError("proposal_id, target_store, and operation are required")
        if not self.origin_provenance:
            raise ValueError("origin_provenance is mandatory for every mutation (INV-2)")


@dataclass(frozen=True)
class CommitDecision:
    """Deterministic verdict on one StateChangeProposal (structure-only audit)."""

    decision_id: str
    proposal_id: str
    target_store: str
    authority_tier: AuthorityTier
    status: CommitStatus
    reason: str
    origin_actor: ActorKind
    authorization_context: str
    decided_at: float
    version_before: int
    version_after: int

    @property
    def accepted(self) -> bool:
        return self.status is CommitStatus.ACCEPTED

    def audit(self) -> dict[str, Any]:
        """Structure-only record (never carries raw conversation or payload text)."""
        return {
            "decision_id": self.decision_id,
            "proposal_id": self.proposal_id,
            "target_store": self.target_store,
            "authority_tier": self.authority_tier.value,
            "status": self.status.value,
            "reason": self.reason,
            "origin_actor": self.origin_actor.value,
            "authorization_context": self.authorization_context,
            "decided_at": round(self.decided_at, 6),
            "version_before": self.version_before,
            "version_after": self.version_after,
        }


class CommitGate:
    """Deterministic commit authority outside every model (INV-1, INV-2, INV-4, INV-6, INV-7).

    Tracks per-store monotonic versions and keeps a structure-only commit ledger.
    Models and workers can submit proposals; only this deterministic gate decides
    whether a proposal is accepted, deferred for human review, rejected, or
    refused on optimistic concurrency conflict.
    """

    def __init__(self) -> None:
        self._versions: dict[str, int] = {}
        self._history: list[CommitDecision] = []
        self._seq = itertools.count(1)

    def version_of(self, target_store: str) -> int:
        return self._versions.get(target_store, 0)

    def history(self) -> tuple[CommitDecision, ...]:
        return tuple(self._history)

    def evaluate(self, proposal: StateChangeProposal) -> CommitDecision:
        """Evaluate and (if accepted) advance the store's monotonic version."""
        now = time.time()
        did = f"commit-{next(self._seq)}"
        cur_ver = self.version_of(proposal.target_store)

        def _record(status: CommitStatus, reason: str, auth_ctx: str) -> CommitDecision:
            next_ver = cur_ver + 1 if status is CommitStatus.ACCEPTED else cur_ver
            if status is CommitStatus.ACCEPTED:
                self._versions[proposal.target_store] = next_ver
            dec = CommitDecision(
                decision_id=did,
                proposal_id=proposal.proposal_id,
                target_store=proposal.target_store,
                authority_tier=proposal.authority_tier,
                status=status,
                reason=reason,
                origin_actor=proposal.origin_actor,
                authorization_context=auth_ctx,
                decided_at=now,
                version_before=cur_ver,
                version_after=next_ver,
            )
            self._history.append(dec)
            return dec

        # INV-4: Untrusted external content can never mutate state directly.
        if proposal.origin_actor is ActorKind.EXTERNAL_CONTENT:
            return _record(
                CommitStatus.REJECTED,
                "untrusted external content cannot authorize or commit state mutations (INV-4)",
                "denied:external_content",
            )

        # INV-7: A predicted user reaction is never consent or authorization.
        if proposal.predicted_reaction and proposal.approved_by_human:
            return _record(
                CommitStatus.REJECTED,
                "predicted user reaction cannot satisfy human authorization (INV-7)",
                "denied:predicted_reaction_is_not_consent",
            )

        # Optimistic concurrency check (CP2 §7.3).
        if proposal.base_version is not None and proposal.base_version != cur_ver:
            return _record(
                CommitStatus.CONFLICT_STALE_VERSION,
                f"stale base_version {proposal.base_version} != current {cur_ver}",
                "conflict:stale_version",
            )

        tier = proposal.authority_tier

        # AUTH-4: Constitutional — human only, never self-promoted.
        if tier is AuthorityTier.AUTH_4:
            if proposal.origin_actor is ActorKind.HUMAN and proposal.approved_by_human:
                return _record(
                    CommitStatus.ACCEPTED,
                    "human-approved constitutional update",
                    "human_explicit_approval",
                )
            return _record(
                CommitStatus.REJECTED,
                "AUTH-4 constitutional state may only be modified directly by the human (INV-1)",
                "denied:auth4_human_only",
            )

        # AUTH-3: Durable continuity state — models/workers PROPOSE only (INV-1).
        if tier is AuthorityTier.AUTH_3:
            if proposal.origin_actor is ActorKind.HUMAN and proposal.approved_by_human:
                return _record(
                    CommitStatus.ACCEPTED,
                    "human-approved continuity commit",
                    "human_explicit_approval",
                )
            if proposal.origin_actor is ActorKind.CORE_POLICY:
                return _record(
                    CommitStatus.ACCEPTED,
                    "deterministic core policy commit with provenance",
                    "core_policy_standing_rule",
                )
            if proposal.origin_actor in (ActorKind.MODEL, ActorKind.WORKER, ActorKind.TOOL):
                if proposal.approved_by_human:
                    return _record(
                        CommitStatus.ACCEPTED,
                        "proposal explicitly approved by human for AUTH-3 commit",
                        "human_approved_proposal",
                    )
                return _record(
                    CommitStatus.DEFERRED_FOR_HUMAN,
                    "model/worker outputs may only PROPOSE AUTH-3 updates (INV-1)",
                    "deferred:proposal_requires_human_approval",
                )

        # AUTH-2: Structural configuration — requires independent eval + approval (INV-6).
        if tier is AuthorityTier.AUTH_2:
            if proposal.origin_actor is ActorKind.HUMAN and proposal.approved_by_human:
                return _record(
                    CommitStatus.ACCEPTED,
                    "human-approved structural configuration change",
                    "human_explicit_approval",
                )
            if proposal.independent_eval_passed and proposal.approved_by_human:
                return _record(
                    CommitStatus.ACCEPTED,
                    "independently evaluated and human-approved structural promotion",
                    "independent_eval_and_human_approval",
                )
            return _record(
                CommitStatus.DEFERRED_FOR_HUMAN,
                "AUTH-2 structural change requires independent evaluation and human approval (INV-6)",
                "deferred:requires_eval_and_approval",
            )

        # AUTH-1: Operational parameters — bounded automatic changes by core policy or human.
        if tier is AuthorityTier.AUTH_1:
            if proposal.origin_actor in (ActorKind.HUMAN, ActorKind.CORE_POLICY):
                return _record(
                    CommitStatus.ACCEPTED,
                    "bounded operational parameter update",
                    f"standing:{proposal.origin_actor.value}",
                )
            return _record(
                CommitStatus.DEFERRED_FOR_HUMAN,
                "non-core actor requires policy/human approval for AUTH-1 update",
                "deferred:auth1_policy_only",
            )

        # AUTH-0: Task-local working state — writable by owning task/policy/worker/model.
        return _record(
            CommitStatus.ACCEPTED,
            "task-local AUTH-0 state update",
            f"task_local:{proposal.origin_actor.value}",
        )


__all__ = [
    "ActorKind",
    "AuthorityTier",
    "CommitDecision",
    "CommitGate",
    "CommitStatus",
    "DelegationLevel",
    "IndependenceLevel",
    "StateChangeProposal",
]
