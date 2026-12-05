"""S8 Personal World & Values Model (PWVM) and Delegation & Authorization Broker (CP12).

Implements the Satella Core architecture specification S8 and CP12 §1.2:

- `PWVMStore` (SQLite WAL, `synchronous=FULL`, AUTH-3/AUTH-4): explicitly stores
  evidence-grounded, revisable records across CP12's five separated types:
  `VALUE`, `INTENTION`, `GOAL`, `PREFERENCE`, and `PREDICTED_REACTION`, each
  carrying confidence, provenance, and full append-only revision history.
- Hard CP12 §1.2 invariant: **a predicted reaction is NEVER consent or
  authorization.** Attempting to authorize or mint a delegation grant from a
  `PREDICTED_REACTION` raises `PredictedReactionCannotAuthorizeError`.
- `DelegationBroker`: deterministic, scoped, time-bounded, revocable grants
  enforced strictly outside the model. High model confidence (`0.9999`) grants
  ZERO authority on its own. Evaluates every candidate action into CP12's five
  distinct outputs: `ACT`, `PREPARE`, `ASK`, `DEFER`, `ABSTAIN`.

Stdlib-only, structure-only audit trail (zero user text), $0.
"""
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from satella_core.effect import Effect

_EFFECT_ORDER: dict[Effect, int] = {
    Effect.READ: 0,
    Effect.REVERSIBLE: 1,
    Effect.IRREVERSIBLE: 2,
}


class PWVMKind(str, Enum):
    """CP12 §1.2 strictly separated personal-model record types."""

    VALUE = "value"
    INTENTION = "intention"
    GOAL = "goal"
    PREFERENCE = "preference"
    PREDICTED_REACTION = "predicted_reaction"


class DelegationAction(str, Enum):
    """CP12 five distinct authorization/delegation outputs."""

    ACT = "act"
    PREPARE = "prepare"
    ASK = "ask"
    DEFER = "defer"
    ABSTAIN = "abstain"


class PredictedReactionCannotAuthorizeError(PermissionError):
    """CP12 §1.2: a predicted reaction is never consent or authorization."""


@dataclass(frozen=True)
class PWVMRecord:
    record_id: str
    kind: PWVMKind
    statement: str
    confidence: float
    provenance: str
    revision: int
    updated_at: float
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "kind": self.kind.value,
            "statement": self.statement,
            "confidence": self.confidence,
            "provenance": self.provenance,
            "revision": self.revision,
            "updated_at": self.updated_at,
            "active": self.active,
        }


class PWVMStore:
    """SQLite WAL store for CP12 PWVM with append-only revision history."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False, timeout=5.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pwvm_records (
                record_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                statement TEXT NOT NULL,
                confidence REAL NOT NULL,
                provenance TEXT NOT NULL,
                revision INTEGER NOT NULL,
                updated_at REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pwvm_revisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                kind TEXT NOT NULL,
                statement TEXT NOT NULL,
                confidence REAL NOT NULL,
                provenance TEXT NOT NULL,
                recorded_at REAL NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pwvm_rev_record ON pwvm_revisions(record_id, revision)"
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record(
        self,
        *,
        kind: PWVMKind,
        statement: str,
        confidence: float,
        provenance: str,
        record_id: str | None = None,
        reason: str = "initial",
        now: float | None = None,
    ) -> PWVMRecord:
        if not (0.0 <= float(confidence) <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")
        if not statement.strip():
            raise ValueError("statement must be non-empty")
        if not provenance.strip():
            raise ValueError("provenance must be non-empty")
        rid = record_id or f"pwvm-{uuid.uuid4().hex[:10]}"
        ts = time.time() if now is None else float(now)
        with self._lock:
            row = self._conn.execute(
                "SELECT revision, kind FROM pwvm_records WHERE record_id = ?",
                (rid,),
            ).fetchone()
            if row is not None:
                if row[1] != kind.value:
                    raise ValueError(
                        f"cannot silently change PWVMKind of {rid} from {row[1]!r} to {kind.value!r}"
                    )
                rev = int(row[0]) + 1
                self._conn.execute(
                    """
                    UPDATE pwvm_records
                    SET statement = ?, confidence = ?, provenance = ?, revision = ?, updated_at = ?, active = 1
                    WHERE record_id = ?
                    """,
                    (statement, float(confidence), provenance, rev, ts, rid),
                )
            else:
                rev = 1
                self._conn.execute(
                    """
                    INSERT INTO pwvm_records
                        (record_id, kind, statement, confidence, provenance, revision, updated_at, active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (rid, kind.value, statement, float(confidence), provenance, rev, ts),
                )
            self._conn.execute(
                """
                INSERT INTO pwvm_revisions
                    (record_id, revision, kind, statement, confidence, provenance, recorded_at, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, rev, kind.value, statement, float(confidence), provenance, ts, reason),
            )
            self._conn.commit()
        return PWVMRecord(
            record_id=rid,
            kind=kind,
            statement=statement,
            confidence=float(confidence),
            provenance=provenance,
            revision=rev,
            updated_at=ts,
            active=True,
        )

    def get(self, record_id: str) -> PWVMRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT record_id, kind, statement, confidence, provenance, revision, updated_at, active
                FROM pwvm_records WHERE record_id = ?
                """,
                (record_id,),
            ).fetchone()
        if row is None:
            return None
        return PWVMRecord(
            record_id=row[0],
            kind=PWVMKind(row[1]),
            statement=row[2],
            confidence=float(row[3]),
            provenance=row[4],
            revision=int(row[5]),
            updated_at=float(row[6]),
            active=bool(row[7]),
        )

    def history(self, record_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT revision, kind, statement, confidence, provenance, recorded_at, reason
                FROM pwvm_revisions WHERE record_id = ? ORDER BY revision ASC
                """,
                (record_id,),
            ).fetchall()
        return [
            {
                "revision": int(r[0]),
                "kind": r[1],
                "statement": r[2],
                "confidence": float(r[3]),
                "provenance": r[4],
                "recorded_at": float(r[5]),
                "reason": r[6],
            }
            for r in rows
        ]

    def summary(self) -> dict[str, Any]:
        """Structure-only counts per PWVMKind (zero personal statement text)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, COUNT(*) FROM pwvm_records WHERE active = 1 GROUP BY kind"
            ).fetchall()
            rev_total = int(
                self._conn.execute("SELECT COUNT(*) FROM pwvm_revisions").fetchone()[0]
            )
        by_kind = {k.value: 0 for k in PWVMKind}
        for kind_str, cnt in rows:
            by_kind[str(kind_str)] = int(cnt)
        return {
            "active_total": sum(by_kind.values()),
            "by_kind": by_kind,
            "revision_count": rev_total,
        }


@dataclass(frozen=True)
class DelegationGrant:
    grant_id: str
    granted_by: str
    allowed_tools: frozenset[str]
    allowed_targets: frozenset[str]
    max_effect: Effect
    expires_at: float
    basis_kind: PWVMKind | None = None
    revoked: bool = False

    def __post_init__(self) -> None:
        if self.basis_kind == PWVMKind.PREDICTED_REACTION:
            raise PredictedReactionCannotAuthorizeError(
                "CP12 §1.2 violation: PREDICTED_REACTION can never authorize a DelegationGrant"
            )
        if not self.grant_id.strip():
            raise ValueError("grant_id must be non-empty")
        if self.granted_by != "human":
            raise PermissionError(
                f"delegation grants must be issued by 'human', got {self.granted_by!r}"
            )


@dataclass(frozen=True)
class BrokerDecision:
    action: DelegationAction
    allowed_to_execute: bool
    reason: str
    grant_id: str | None = None


class DelegationBroker:
    """Deterministic S8 broker enforced strictly outside any model."""

    def __init__(self) -> None:
        self._grants: dict[str, DelegationGrant] = {}
        self._audit: list[dict[str, Any]] = []
        self._kill_switch: bool = False
        self._lock = threading.RLock()

    def set_kill_switch(self, active: bool) -> None:
        with self._lock:
            self._kill_switch = bool(active)

    def issue_grant(
        self,
        *,
        allowed_tools: frozenset[str],
        allowed_targets: frozenset[str],
        max_effect: Effect,
        expires_at: float,
        granted_by: str = "human",
        basis_record: PWVMRecord | None = None,
        grant_id: str | None = None,
    ) -> DelegationGrant:
        if basis_record is not None and basis_record.kind == PWVMKind.PREDICTED_REACTION:
            raise PredictedReactionCannotAuthorizeError(
                "CP12 §1.2 violation: cannot issue a grant from a PREDICTED_REACTION record"
            )
        gid = grant_id or f"grant-{uuid.uuid4().hex[:10]}"
        grant = DelegationGrant(
            grant_id=gid,
            granted_by=granted_by,
            allowed_tools=frozenset(allowed_tools),
            allowed_targets=frozenset(allowed_targets),
            max_effect=max_effect,
            expires_at=float(expires_at),
            basis_kind=basis_record.kind if basis_record is not None else None,
            revoked=False,
        )
        with self._lock:
            self._grants[gid] = grant
        return grant

    def revoke(self, grant_id: str) -> bool:
        with self._lock:
            g = self._grants.get(grant_id)
            if g is None:
                return False
            self._grants[grant_id] = DelegationGrant(
                grant_id=g.grant_id,
                granted_by=g.granted_by,
                allowed_tools=g.allowed_tools,
                allowed_targets=g.allowed_targets,
                max_effect=g.max_effect,
                expires_at=g.expires_at,
                basis_kind=g.basis_kind,
                revoked=True,
            )
            return True

    def evaluate_action(
        self,
        *,
        tool: str,
        target: str,
        effect: Effect,
        model_confidence: float = 0.0,
        grant_id: str | None = None,
        basis_record: PWVMRecord | None = None,
        can_prepare_draft: bool = False,
        uncertain_context: bool = False,
        now: float | None = None,
    ) -> BrokerDecision:
        """Evaluate an action deterministically. `model_confidence` grants ZERO authority."""
        _ = model_confidence  # Explicitly ignored for authorization per S8 gate
        ts = time.time() if now is None else float(now)

        if basis_record is not None and basis_record.kind == PWVMKind.PREDICTED_REACTION:
            raise PredictedReactionCannotAuthorizeError(
                "CP12 §1.2 violation: predicted user reaction is never consent or authorization"
            )

        with self._lock:
            if self._kill_switch:
                decision = BrokerDecision(
                    action=DelegationAction.ABSTAIN,
                    allowed_to_execute=False,
                    reason="kill_switch_active",
                    grant_id=grant_id,
                )
            elif uncertain_context:
                decision = BrokerDecision(
                    action=DelegationAction.DEFER,
                    allowed_to_execute=False,
                    reason="context_uncertain_defer_until_clarified",
                    grant_id=grant_id,
                )
            elif grant_id is None or grant_id not in self._grants:
                action = DelegationAction.PREPARE if can_prepare_draft else DelegationAction.ASK
                decision = BrokerDecision(
                    action=action,
                    allowed_to_execute=False,
                    reason="no_explicit_grant",
                    grant_id=grant_id,
                )
            else:
                g = self._grants[grant_id]
                if g.revoked:
                    decision = BrokerDecision(
                        action=DelegationAction.ABSTAIN,
                        allowed_to_execute=False,
                        reason="grant_revoked",
                        grant_id=grant_id,
                    )
                elif ts > g.expires_at:
                    decision = BrokerDecision(
                        action=DelegationAction.ASK,
                        allowed_to_execute=False,
                        reason="grant_expired",
                        grant_id=grant_id,
                    )
                elif tool not in g.allowed_tools:
                    decision = BrokerDecision(
                        action=DelegationAction.ASK,
                        allowed_to_execute=False,
                        reason=f"tool_not_in_grant:{tool}",
                        grant_id=grant_id,
                    )
                elif g.allowed_targets and target not in g.allowed_targets:
                    decision = BrokerDecision(
                        action=DelegationAction.ASK,
                        allowed_to_execute=False,
                        reason="target_not_in_grant",
                        grant_id=grant_id,
                    )
                elif _EFFECT_ORDER[effect] > _EFFECT_ORDER[g.max_effect]:
                    action = DelegationAction.PREPARE if can_prepare_draft else DelegationAction.ASK
                    decision = BrokerDecision(
                        action=action,
                        allowed_to_execute=False,
                        reason=f"effect_exceeds_grant:{effect.value}>{g.max_effect.value}",
                        grant_id=grant_id,
                    )
                else:
                    decision = BrokerDecision(
                        action=DelegationAction.ACT,
                        allowed_to_execute=True,
                        reason="explicit_grant_valid",
                        grant_id=grant_id,
                    )

            self._audit.append(
                {
                    "at": ts,
                    "tool": tool,
                    "effect": effect.value,
                    "action": decision.action.value,
                    "allowed": decision.allowed_to_execute,
                    "reason": decision.reason,
                    "grant_id": grant_id,
                }
            )
            return decision

    def summary(self) -> dict[str, Any]:
        with self._lock:
            active_grants = sum(1 for g in self._grants.values() if not g.revoked)
            revoked_grants = sum(1 for g in self._grants.values() if g.revoked)
            return {
                "active_grants": active_grants,
                "revoked_grants": revoked_grants,
                "kill_switch": self._kill_switch,
                "audit_entries": len(self._audit),
            }

    def audit_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._audit]


__all__ = [
    "BrokerDecision",
    "DelegationAction",
    "DelegationBroker",
    "DelegationGrant",
    "PWVMKind",
    "PWVMRecord",
    "PWVMStore",
    "PredictedReactionCannotAuthorizeError",
]
