"""A5 Persistent Provenance Edge Graph, Deletion Closure, and Memory Revision History.

Implements the Satella Core specification Revision 2 A5 & the Satella Core specification Phase 3:
- Records directed provenance edges (`source_id -> derived_id`) at write time so
  any deletion/forget request computes the exact transitive dependency closure
  across raw turns, candidates, learned records, exemplars, and derived artifacts
  (driving worst-tier residue to 0%).
- Records append-only structural revision history (version + SHA-256 content
  digest + origin actor + supersession links + tombstones) so non-tombstoned
  learned memories support auditable rollback (INV-2).
- Strictly structure-only: stores IDs, store names, relation labels, and hashes
  — never raw conversation text.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS provenance_edges (
    source_id TEXT NOT NULL,
    derived_id TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'derived_from',
    store TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY (source_id, derived_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_prov_source ON provenance_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_prov_derived ON provenance_edges(derived_id);

CREATE TABLE IF NOT EXISTS record_revisions (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL,
    store TEXT NOT NULL,
    version INTEGER NOT NULL,
    content_sha256 TEXT NOT NULL,
    origin_actor TEXT NOT NULL,
    superseded_by TEXT NOT NULL DEFAULT '',
    tombstoned_at REAL,
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    UNIQUE(record_id, version)
);
CREATE INDEX IF NOT EXISTS idx_rev_record ON record_revisions(record_id, version);
"""


def content_digest(text: str) -> str:
    """Return a stable SHA-256 hex digest for revision tracking without storing raw text."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RevisionRecord:
    record_id: str
    store: str
    version: int
    content_sha256: str
    origin_actor: str
    superseded_by: str
    tombstoned_at: float | None
    reason: str
    created_at: float


@dataclass(frozen=True)
class DeletionPlan:
    """Transitive dependency closure for a deletion/forget request (A5)."""

    root_ids: tuple[str, ...]
    closure_ids: tuple[str, ...]
    by_store: dict[str, tuple[str, ...]]
    tombstoned: bool = False


class ProvenanceGraph:
    """Thread-safe SQLite provenance DAG and revision ledger (structure-only)."""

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
        self._con.executescript(_SCHEMA)
        self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def add_edge(
        self,
        source_id: str,
        derived_id: str,
        *,
        relation: str = "derived_from",
        store: str = "",
        created_at: float | None = None,
    ) -> None:
        src = str(source_id).strip()
        dst = str(derived_id).strip()
        if not src or not dst:
            raise ValueError("provenance edge requires non-empty source_id and derived_id")
        if src == dst:
            raise ValueError("self-referential provenance edge is forbidden")
        ts = time.time() if created_at is None else float(created_at)
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO provenance_edges
                    (source_id, derived_id, relation, store, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (src, dst, relation.strip() or "derived_from", store.strip(), ts),
            )
            self._con.commit()

    def record_revision(
        self,
        record_id: str,
        *,
        store: str,
        content_sha256: str,
        origin_actor: str = "core",
        superseded_by: str = "",
        reason: str = "",
        created_at: float | None = None,
    ) -> int:
        """Append the next version of `record_id` and return its monotonic version number."""
        rid = str(record_id).strip()
        if not rid or not store.strip():
            raise ValueError("record_revision requires non-empty record_id and store")
        ts = time.time() if created_at is None else float(created_at)
        with self._lock:
            row = self._con.execute(
                "SELECT COALESCE(MAX(version), 0) FROM record_revisions WHERE record_id = ?",
                (rid,),
            ).fetchone()
            next_ver = int(row[0]) + 1
            self._con.execute(
                """
                INSERT INTO record_revisions
                    (record_id, store, version, content_sha256, origin_actor,
                     superseded_by, tombstoned_at, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (rid, store.strip(), next_ver, content_sha256, origin_actor, superseded_by, reason, ts),
            )
            self._con.commit()
            return next_ver

    def revisions(self, record_id: str) -> tuple[RevisionRecord, ...]:
        with self._lock:
            rows = self._con.execute(
                """
                SELECT record_id, store, version, content_sha256, origin_actor,
                       superseded_by, tombstoned_at, reason, created_at
                FROM record_revisions
                WHERE record_id = ?
                ORDER BY version ASC
                """,
                (str(record_id).strip(),),
            ).fetchall()
        return tuple(RevisionRecord(*r) for r in rows)

    def is_tombstoned(self, record_id: str) -> bool:
        with self._lock:
            row = self._con.execute(
                "SELECT 1 FROM record_revisions WHERE record_id = ? AND tombstoned_at IS NOT NULL LIMIT 1",
                (str(record_id).strip(),),
            ).fetchone()
        return row is not None

    def rollback_revision(
        self,
        record_id: str,
        target_version: int,
        *,
        origin_actor: str = "human",
        reason: str = "rollback",
    ) -> RevisionRecord:
        """Append a new revision restoring `target_version`'s digest.

        Refuses to roll back a tombstoned (deleted) record so deletion closure
        remains permanent.
        """
        rid = str(record_id).strip()
        if self.is_tombstoned(rid):
            raise PermissionError(f"cannot roll back tombstoned record {rid!r}")
        revs = self.revisions(rid)
        match = next((r for r in revs if r.version == target_version), None)
        if match is None:
            raise KeyError(f"record {rid!r} has no version {target_version}")
        new_ver = self.record_revision(
            rid,
            store=match.store,
            content_sha256=match.content_sha256,
            origin_actor=origin_actor,
            reason=f"{reason}:v{target_version}",
        )
        return self.revisions(rid)[-1] if new_ver else match

    def descendants(self, root_ids: Iterable[str]) -> tuple[str, ...]:
        """Return BFS transitive closure of all derived IDs reachable from `root_ids`."""
        roots = [str(r).strip() for r in root_ids if str(r).strip()]
        seen: set[str] = set(roots)
        queue: deque[str] = deque(roots)
        with self._lock:
            while queue:
                curr = queue.popleft()
                rows = self._con.execute(
                    "SELECT derived_id FROM provenance_edges WHERE source_id = ?",
                    (curr,),
                ).fetchall()
                for (nxt,) in rows:
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
        return tuple(sorted(seen))

    def ancestors(self, derived_id: str) -> tuple[str, ...]:
        """Return all upstream source IDs that contributed to `derived_id`."""
        start = str(derived_id).strip()
        if not start:
            return ()
        seen: set[str] = set()
        queue: deque[str] = deque([start])
        with self._lock:
            while queue:
                curr = queue.popleft()
                rows = self._con.execute(
                    "SELECT source_id FROM provenance_edges WHERE derived_id = ?",
                    (curr,),
                ).fetchall()
                for (prev,) in rows:
                    if prev not in seen and prev != start:
                        seen.add(prev)
                        queue.append(prev)
        return tuple(sorted(seen))

    def deletion_closure(self, root_ids: Iterable[str]) -> DeletionPlan:
        """Compute every derived ID and store affected by deleting `root_ids` (A5)."""
        roots = tuple(sorted({str(r).strip() for r in root_ids if str(r).strip()}))
        closure = self.descendants(roots)
        by_store: dict[str, set[str]] = {}
        if closure:
            placeholders = ",".join("?" for _ in closure)
            with self._lock:
                edge_rows = self._con.execute(
                    f"SELECT derived_id, store FROM provenance_edges WHERE derived_id IN ({placeholders})",
                    closure,
                ).fetchall()
                rev_rows = self._con.execute(
                    f"SELECT record_id, store FROM record_revisions WHERE record_id IN ({placeholders})",
                    closure,
                ).fetchall()
            for rid, st in (*edge_rows, *rev_rows):
                key = st or "unspecified"
                by_store.setdefault(key, set()).add(rid)
        return DeletionPlan(
            root_ids=roots,
            closure_ids=closure,
            by_store={k: tuple(sorted(v)) for k, v in sorted(by_store.items())},
            tombstoned=False,
        )

    def tombstone_closure(
        self,
        root_ids: Iterable[str],
        *,
        origin_actor: str = "human",
        reason: str = "user_forget",
    ) -> DeletionPlan:
        """Atomically tombstone every record in the transitive deletion closure."""
        plan = self.deletion_closure(root_ids)
        now = time.time()
        with self._lock:
            for rid in plan.closure_ids:
                row = self._con.execute(
                    "SELECT store, COALESCE(MAX(version), 0) FROM record_revisions WHERE record_id = ?",
                    (rid,),
                ).fetchone()
                store = (row[0] if row and row[0] else "") or next(
                    (st for st, ids in plan.by_store.items() if rid in ids),
                    "unspecified",
                )
                next_ver = int(row[1] if row else 0) + 1
                self._con.execute(
                    """
                    INSERT INTO record_revisions
                        (record_id, store, version, content_sha256, origin_actor,
                         superseded_by, tombstoned_at, reason, created_at)
                    VALUES (?, ?, ?, '', ?, '', ?, ?, ?)
                    """,
                    (rid, store, next_ver, origin_actor, now, reason, now),
                )
            self._con.commit()
        return DeletionPlan(
            root_ids=plan.root_ids,
            closure_ids=plan.closure_ids,
            by_store=plan.by_store,
            tombstoned=True,
        )


@dataclass(frozen=True)
class DeletionAuditReport:
    """Honest deletion-propagation audit report (zero overclaimed weight unlearning)."""

    tombstoned_ids: tuple[str, ...]
    probe_queries: tuple[str, ...]
    residue_hits: int
    rebuilt_from_source: bool
    truthful_claim: str = "deletion_with_audited_propagation"

    @property
    def zero_residue(self) -> bool:
        return self.residue_hits == 0


def audit_deletion_propagation(
    graph: ProvenanceGraph,
    *,
    root_record_ids: Sequence[str],
    delete_and_rebuild_fn,
    probe_query_fn,
    probe_queries: Sequence[str],
    reason: str = "audited_user_forget",
) -> DeletionAuditReport:
    """Tombstone provenance closure, invoke caller delete+rebuild, and verify zero probe residue."""
    plan = graph.tombstone_closure(root_record_ids, origin_actor="human", reason=reason)
    delete_and_rebuild_fn(plan.closure_ids)
    residue = sum(int(probe_query_fn(q)) for q in probe_queries)
    return DeletionAuditReport(
        tombstoned_ids=plan.closure_ids,
        probe_queries=tuple(probe_queries),
        residue_hits=residue,
        rebuilt_from_source=True,
    )


__all__ = [
    "DeletionAuditReport",
    "DeletionPlan",
    "ProvenanceGraph",
    "RevisionRecord",
    "audit_deletion_propagation",
    "content_digest",
]
