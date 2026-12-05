"""ECGP S7 — Concord Grounding/Invalidation Graph, Incremental Sync Cursors, and Transactional Outbox.

Implements the Satella Core architecture specification S7 (CP11 ECGP) and the Satella Core invariant contract ECGP:
- **Source Registry & Incremental Sync Cursors (`SourceRegistry`, `SourceVersion`)**:
  tracks registered external/local sources, enforces cursor advance strictly AFTER
  durable apply, and flags expired/stale cursors for reconciliation re-bootstrap.
- **Concord Grounding / Invalidation Graph (`GroundingGraph`)**:
  binds every derived claim to `(source_id, source_version)` dependencies so that
  whenever a source updates to a new version, every dependent claim is atomically
  marked `STALE` instead of silently serving outdated context.
- **Transactional Outbox (`TransactionalOutbox`)**:
  SQLite WAL-backed, thread-safe, idempotent outbox (`PENDING` -> `DISPATCHED` /
  `FAILED`) eliminating the dual-write gap between local durable commit and
  downstream emission.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class ClaimFreshness(str, Enum):
    FRESH = "fresh"
    STALE = "stale"


@dataclass(frozen=True)
class SourceVersion:
    source_id: str
    kind: str
    version: str
    cursor: str = ""
    synced_at: float = field(default_factory=time.time)
    ttl_s: float = 3600.0

    def is_expired(self, *, now: float | None = None) -> bool:
        moment = time.time() if now is None else float(now)
        return (moment - self.synced_at) > self.ttl_s


@dataclass(frozen=True)
class GroundedClaim:
    claim_id: str
    dependencies: tuple[tuple[str, str], ...]  # ((source_id, source_version), ...)
    freshness: ClaimFreshness = ClaimFreshness.FRESH
    invalidated_by: tuple[str, ...] = ()
    updated_at: float = field(default_factory=time.time)


class SourceRegistry:
    """Tracks external sources and advances sync cursors strictly after durable apply."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sources: dict[str, SourceVersion] = {}

    def register(
        self,
        source_id: str,
        *,
        kind: str,
        version: str,
        cursor: str = "",
        ttl_s: float = 3600.0,
        now: float | None = None,
    ) -> SourceVersion:
        sid = source_id.strip()
        if not sid or not version.strip():
            raise ValueError("source_id and version are required")
        sv = SourceVersion(
            source_id=sid,
            kind=kind.strip() or "external",
            version=version.strip(),
            cursor=cursor,
            synced_at=time.time() if now is None else float(now),
            ttl_s=max(1.0, float(ttl_s)),
        )
        with self._lock:
            self._sources[sid] = sv
        return sv

    def get(self, source_id: str) -> SourceVersion | None:
        with self._lock:
            return self._sources.get(source_id)

    def sync_incremental(
        self,
        source_id: str,
        *,
        new_version: str,
        new_cursor: str,
        apply_fn: Callable[[], None],
        now: float | None = None,
    ) -> SourceVersion:
        """Apply delta durably FIRST; advance version & cursor ONLY if `apply_fn` succeeds."""
        with self._lock:
            existing = self._sources.get(source_id)
        if existing is None:
            raise KeyError(f"unregistered source {source_id!r}")
        # Durable apply runs BEFORE cursor/version advance: if it raises, cursor stays put.
        apply_fn()
        updated = SourceVersion(
            source_id=existing.source_id,
            kind=existing.kind,
            version=new_version.strip(),
            cursor=new_cursor,
            synced_at=time.time() if now is None else float(now),
            ttl_s=existing.ttl_s,
        )
        with self._lock:
            self._sources[source_id] = updated
        return updated

    def expired_sources(self, *, now: float | None = None) -> tuple[str, ...]:
        """Sources whose cursor TTL elapsed and require reconciliation re-bootstrap."""
        with self._lock:
            return tuple(
                sorted(sid for sid, sv in self._sources.items() if sv.is_expired(now=now))
            )


class GroundingGraph:
    """Concord dependency-invalidation graph linking claims to `(source_id, version)`."""

    def __init__(self, registry: SourceRegistry) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self._claims: dict[str, GroundedClaim] = {}

    def bind_claim(
        self,
        claim_id: str,
        source_ids: Sequence[str],
        *,
        now: float | None = None,
    ) -> GroundedClaim:
        cid = claim_id.strip()
        if not cid or not source_ids:
            raise ValueError("bind_claim requires non-empty claim_id and at least one source_id")
        deps: list[tuple[str, str]] = []
        for sid in source_ids:
            sv = self.registry.get(sid)
            if sv is None:
                raise KeyError(f"cannot ground claim {cid!r} on unregistered source {sid!r}")
            deps.append((sv.source_id, sv.version))
        claim = GroundedClaim(
            claim_id=cid,
            dependencies=tuple(deps),
            freshness=ClaimFreshness.FRESH,
            invalidated_by=(),
            updated_at=time.time() if now is None else float(now),
        )
        with self._lock:
            self._claims[cid] = claim
        return claim

    def reconcile_invalidations(self, *, now: float | None = None) -> tuple[str, ...]:
        """Mark any claim whose source version changed or expired as `STALE`."""
        ts = time.time() if now is None else float(now)
        newly_stale: list[str] = []
        with self._lock:
            for cid, claim in list(self._claims.items()):
                stale_sources: list[str] = []
                for sid, pinned_ver in claim.dependencies:
                    sv = self.registry.get(sid)
                    if sv is None or sv.version != pinned_ver or sv.is_expired(now=ts):
                        stale_sources.append(sid)
                if stale_sources:
                    if claim.freshness is ClaimFreshness.FRESH:
                        newly_stale.append(cid)
                    self._claims[cid] = GroundedClaim(
                        claim_id=claim.claim_id,
                        dependencies=claim.dependencies,
                        freshness=ClaimFreshness.STALE,
                        invalidated_by=tuple(sorted(stale_sources)),
                        updated_at=ts,
                    )
        return tuple(sorted(newly_stale))

    def advance_source_and_invalidate(
        self,
        source_id: str,
        *,
        new_version: str,
        new_cursor: str,
        apply_fn: Callable[[], None],
        now: float | None = None,
    ) -> tuple[SourceVersion, tuple[str, ...]]:
        """Atomically apply delta, advance source version, and invalidate dependent claims."""
        sv = self.registry.sync_incremental(
            source_id,
            new_version=new_version,
            new_cursor=new_cursor,
            apply_fn=apply_fn,
            now=now,
        )
        stale = self.reconcile_invalidations(now=now)
        return sv, stale

    def get_claim(self, claim_id: str) -> GroundedClaim | None:
        with self._lock:
            return self._claims.get(claim_id)

    def stale_claims(self) -> tuple[GroundedClaim, ...]:
        with self._lock:
            return tuple(c for c in self._claims.values() if c.freshness is ClaimFreshness.STALE)


# ---------------------------------------------------------------------------
# Transactional Outbox (SQLite WAL, idempotent, closes dual-write gap)
# ---------------------------------------------------------------------------

_OUTBOX_SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    topic TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outbox_status ON outbox_events(status, seq);
"""


@dataclass(frozen=True)
class OutboxRow:
    seq: int
    idempotency_key: str
    topic: str
    payload: dict[str, Any]
    status: str
    attempts: int
    last_error: str
    created_at: float
    updated_at: float


class TransactionalOutbox:
    """SQLite WAL-backed transactional outbox for crash-safe idempotent event dispatch."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=False,
        )
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=NORMAL")
        self._con.execute("PRAGMA busy_timeout=5000")
        self._con.executescript(_OUTBOX_SCHEMA)
        self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def enqueue(self, idempotency_key: str, topic: str, payload: dict[str, Any]) -> bool:
        """Insert a pending outbox row idempotently. Returns True if newly inserted, False if duplicate."""
        key = idempotency_key.strip()
        if not key or not topic.strip():
            raise ValueError("outbox enqueue requires idempotency_key and topic")
        now = time.time()
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        with self._lock:
            cur = self._con.execute(
                """
                INSERT OR IGNORE INTO outbox_events
                    (idempotency_key, topic, payload_json, status, attempts, last_error, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', 0, '', ?, ?)
                """,
                (key, topic.strip(), blob, now, now),
            )
            self._con.commit()
            return cur.rowcount == 1

    def pending(self, *, limit: int = 100) -> tuple[OutboxRow, ...]:
        with self._lock:
            rows = self._con.execute(
                """
                SELECT seq, idempotency_key, topic, payload_json, status, attempts, last_error, created_at, updated_at
                FROM outbox_events
                WHERE status = 'pending'
                ORDER BY seq ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        out: list[OutboxRow] = []
        for seq, key, topic, blob, status, attempts, err, c_at, u_at in rows:
            out.append(
                OutboxRow(
                    seq=seq,
                    idempotency_key=key,
                    topic=topic,
                    payload=json.loads(blob),
                    status=status,
                    attempts=attempts,
                    last_error=err,
                    created_at=c_at,
                    updated_at=u_at,
                )
            )
        return tuple(out)

    def mark_dispatched(self, idempotency_key: str) -> None:
        now = time.time()
        with self._lock:
            self._con.execute(
                """
                UPDATE outbox_events
                SET status = 'dispatched', attempts = attempts + 1, last_error = '', updated_at = ?
                WHERE idempotency_key = ?
                """,
                (now, idempotency_key.strip()),
            )
            self._con.commit()

    def mark_failed(self, idempotency_key: str, error: str) -> None:
        now = time.time()
        with self._lock:
            self._con.execute(
                """
                UPDATE outbox_events
                SET status = 'failed', attempts = attempts + 1, last_error = ?, updated_at = ?
                WHERE idempotency_key = ?
                """,
                (str(error)[:200], now, idempotency_key.strip()),
            )
            self._con.commit()

    def drain(self, dispatcher: Callable[[OutboxRow], None], *, limit: int = 100) -> dict[str, int]:
        """Dispatch pending rows in order; mark each `dispatched` or `failed` without losing state."""
        dispatched = 0
        failed = 0
        for row in self.pending(limit=limit):
            try:
                dispatcher(row)
            except Exception as exc:
                self.mark_failed(row.idempotency_key, type(exc).__name__)
                failed += 1
            else:
                self.mark_dispatched(row.idempotency_key)
                dispatched += 1
        return {"dispatched": dispatched, "failed": failed}


__all__ = [
    "ClaimFreshness",
    "GroundedClaim",
    "GroundingGraph",
    "OutboxRow",
    "SourceRegistry",
    "SourceVersion",
    "TransactionalOutbox",
]
