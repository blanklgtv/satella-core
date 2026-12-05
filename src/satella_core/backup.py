"""Verified SQLite Online Backup and Tamper-Refusing Restore.

"A backup that has never been restored is an assumption, not proven recovery."

Provides:
- `create_sqlite_backup()`: uses `sqlite3.Connection.backup()` into a unique
  temporary file + `os.fsync()` + atomic `Path.replace()`, verifies
  `PRAGMA integrity_check == 'ok'`, computes SHA-256 and structure-only
  per-table row counts, and optionally writes an atomic JSON `BackupManifest`.
- `restore_and_verify_sqlite_backup()`: refuses any backup whose SHA-256 differs
  from the manifest before touching the destination path, restores online into a
  unique temp file + `os.fsync()`, proves `PRAGMA integrity_check == 'ok'` and
  exact table row-count parity, then atomically swaps into place.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BackupManifest:
    """Structure-only manifest for a verified SQLite backup (zero record text)."""

    backup_sha256: str
    size_bytes: int
    table_counts: dict[str, int]
    integrity_ok: bool
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "backup_sha256": self.backup_sha256,
            "size_bytes": self.size_bytes,
            "table_counts": dict(self.table_counts),
            "integrity_ok": self.integrity_ok,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BackupManifest:
        return cls(
            backup_sha256=str(data["backup_sha256"]),
            size_bytes=int(data["size_bytes"]),
            table_counts={str(k): int(v) for k, v in dict(data.get("table_counts") or {}).items()},
            integrity_ok=bool(data["integrity_ok"]),
            created_at=float(data["created_at"]),
        )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sqlite_inspect(db_path: Path) -> tuple[bool, dict[str, int]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    try:
        chk = con.execute("PRAGMA integrity_check").fetchone()
        integrity_ok = bool(chk and str(chk[0]).lower() == "ok")
        tables = [
            str(r[0])
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        counts: dict[str, int] = {}
        for tbl in tables:
            quoted = tbl.replace('"', '""')
            row = con.execute(f'SELECT COUNT(*) FROM "{quoted}"').fetchone()
            counts[tbl] = int(row[0]) if row else 0
        return integrity_ok, counts
    finally:
        con.close()


def create_sqlite_backup(
    source_db: Path | str,
    backup_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
) -> BackupManifest:
    """Create an atomic, fsync'd, integrity-verified online SQLite backup."""
    src = Path(source_db)
    dst = Path(backup_path)
    if not src.is_file():
        raise FileNotFoundError(f"source SQLite database not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    src_con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=5.0)
    dst_con = sqlite3.connect(str(tmp), timeout=5.0)
    try:
        src_con.backup(dst_con)
        dst_con.commit()
    except BaseException:
        dst_con.close()
        src_con.close()
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    else:
        dst_con.close()
        src_con.close()

    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    tmp.replace(dst)

    integrity_ok, counts = _sqlite_inspect(dst)
    if not integrity_ok:
        raise RuntimeError(f"backup failed PRAGMA integrity_check: {dst}")

    manifest = BackupManifest(
        backup_sha256=_file_sha256(dst),
        size_bytes=dst.stat().st_size,
        table_counts=counts,
        integrity_ok=integrity_ok,
        created_at=time.time(),
    )
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mtmp = mp.with_name(f".{mp.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with mtmp.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            mtmp.replace(mp)
        except BaseException:
            with contextlib.suppress(OSError):
                mtmp.unlink(missing_ok=True)
            raise
    return manifest


def restore_and_verify_sqlite_backup(
    backup_path: Path | str,
    target_db: Path | str,
    manifest: BackupManifest,
) -> dict[str, Any]:
    """Restore a SQLite backup atomically and verify SHA-256, integrity, and row counts."""
    src = Path(backup_path)
    dst = Path(target_db)
    if not src.is_file():
        raise FileNotFoundError(f"backup file not found: {src}")
    actual_sha = _file_sha256(src)
    if actual_sha != manifest.backup_sha256:
        raise ValueError("backup checksum mismatch; refusing tampered or corrupted restore")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    src_con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=5.0)
    dst_con = sqlite3.connect(str(tmp), timeout=5.0)
    try:
        src_con.backup(dst_con)
        dst_con.commit()
    except BaseException:
        dst_con.close()
        src_con.close()
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    else:
        dst_con.close()
        src_con.close()

    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())

    integrity_ok, counts = _sqlite_inspect(tmp)
    if not integrity_ok:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("restored database failed PRAGMA integrity_check")
    if counts != manifest.table_counts:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"restored row counts {counts} != manifest {manifest.table_counts}")

    tmp.replace(dst)
    return {
        "restored": True,
        "integrity_ok": integrity_ok,
        "table_counts": counts,
        "backup_sha256": actual_sha,
    }


__all__ = [
    "BackupManifest",
    "create_sqlite_backup",
    "restore_and_verify_sqlite_backup",
]
