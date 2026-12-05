"""F4 / S3 Epistemic Belief & Forecast Ledger + Tier A1 Pre-Advice Log + Tier A3 Arrival-Gap Histogram.

Implements:
- **CP5 §5.1 / S3 Typed Epistemic Ledger (`EpistemicLedger`)**: keeps raw evidence,
  observations, claims, hypotheses, beliefs, commitments, goals, and forecasts
  distinct; **preserves contradictions** as explicit `ContradictionPair` records
  instead of silently overwriting; scores resolved forecasts via Brier score.
- **Tier A1 Pre-Advice Decision Log (`PreAdviceLog`, Schemmer et al. IUI 2023)**:
  records the user's own answer digest and simultaneous 0–100 confidence strictly
  BEFORE Satella's output renders (`pre_advice_at_us < shown_at_us`), enabling
  algebraically separable RAIR (Relative AI Reliance) and RSR (Relative Self-Reliance).
- **Tier A3 Arrival-Gap Histogram (`ArrivalGapHistogram`)**: 1-minute arrival-gap
  bins per mode (`chat`, `symbiosis`, `hq`) and empirical hazard rate `h(T)` for
  principled idle-timeout tuning (`h(T) > 1/C`).

All structures are privacy-safe (structure, digests, and numeric scores only —
never raw user prose).
"""
from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum


class EpistemicKind(str, Enum):
    """CP5 §5.1 / S3 distinct epistemic record types."""

    RAW_EVIDENCE = "raw_evidence"
    OBSERVATION = "observation"
    CLAIM = "claim"
    HYPOTHESIS = "hypothesis"
    BELIEF = "belief"
    COMMITMENT = "commitment"
    GOAL = "goal"
    FORECAST = "forecast"


@dataclass(frozen=True)
class EpistemicRecord:
    record_id: str
    kind: EpistemicKind
    subject_key: str
    predicate: str
    value_digest: str
    confidence: float
    provenance_id: str
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    active: bool = True
    outcome: bool | None = None
    resolved_at: float | None = None

    def __post_init__(self) -> None:
        if not self.record_id.strip():
            raise ValueError("EpistemicRecord requires non-empty record_id")
        if not self.subject_key.strip() or not self.predicate.strip():
            raise ValueError("EpistemicRecord requires non-empty subject_key and predicate")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if not self.provenance_id.strip():
            raise ValueError("EpistemicRecord requires non-empty provenance_id (INV-2)")


@dataclass(frozen=True)
class ContradictionPair:
    """Preserved disagreement between two active records on the same (subject, predicate)."""

    subject_key: str
    predicate: str
    existing_id: str
    incoming_id: str
    detected_at: float = field(default_factory=time.time)


_CONFLICT_CHECKED_KINDS = frozenset({
    EpistemicKind.OBSERVATION,
    EpistemicKind.CLAIM,
    EpistemicKind.BELIEF,
})


class EpistemicLedger:
    """In-memory governed epistemic state with contradiction preservation and forecast calibration."""

    def __init__(self) -> None:
        self._records: dict[str, EpistemicRecord] = {}
        self._contradictions: list[ContradictionPair] = []

    def add(self, record: EpistemicRecord) -> tuple[ContradictionPair, ...]:
        """Insert a typed epistemic record; preserve any contradictions instead of overwriting."""
        if record.record_id in self._records:
            raise ValueError(f"duplicate epistemic record_id {record.record_id!r}")
        new_conflicts: list[ContradictionPair] = []
        if record.active and record.kind in _CONFLICT_CHECKED_KINDS:
            for existing in self._records.values():
                if (
                    existing.active
                    and existing.kind in _CONFLICT_CHECKED_KINDS
                    and existing.subject_key == record.subject_key
                    and existing.predicate == record.predicate
                    and existing.value_digest != record.value_digest
                ):
                    pair = ContradictionPair(
                        subject_key=record.subject_key,
                        predicate=record.predicate,
                        existing_id=existing.record_id,
                        incoming_id=record.record_id,
                    )
                    self._contradictions.append(pair)
                    new_conflicts.append(pair)
        self._records[record.record_id] = record
        return tuple(new_conflicts)

    def get(self, record_id: str) -> EpistemicRecord | None:
        return self._records.get(record_id)

    def by_kind(self, kind: EpistemicKind, *, active_only: bool = True) -> tuple[EpistemicRecord, ...]:
        return tuple(
            r for r in self._records.values()
            if r.kind is kind and (not active_only or r.active)
        )

    def contradictions(self) -> tuple[ContradictionPair, ...]:
        return tuple(self._contradictions)

    def resolve_forecast(self, record_id: str, outcome: bool, *, now: float | None = None) -> EpistemicRecord:
        rec = self._records.get(record_id)
        if rec is None:
            raise KeyError(f"unknown forecast {record_id!r}")
        if rec.kind is not EpistemicKind.FORECAST:
            raise ValueError(f"record {record_id!r} is {rec.kind.value}, not forecast")
        ts = time.time() if now is None else float(now)
        updated = EpistemicRecord(
            record_id=rec.record_id,
            kind=rec.kind,
            subject_key=rec.subject_key,
            predicate=rec.predicate,
            value_digest=rec.value_digest,
            confidence=rec.confidence,
            provenance_id=rec.provenance_id,
            created_at=rec.created_at,
            expires_at=rec.expires_at,
            active=False,
            outcome=bool(outcome),
            resolved_at=ts,
        )
        self._records[record_id] = updated
        return updated

    def forecast_brier(self, *, min_n: int = 1) -> float | None:
        resolved = [
            r for r in self._records.values()
            if r.kind is EpistemicKind.FORECAST and r.outcome is not None
        ]
        if len(resolved) < min_n:
            return None
        return sum((r.confidence - (1.0 if r.outcome else 0.0)) ** 2 for r in resolved) / len(resolved)

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for r in self._records.values():
            counts[r.kind.value] = counts.get(r.kind.value, 0) + 1
        return {
            "total": len(self._records),
            "by_kind": counts,
            "contradictions": len(self._contradictions),
            "forecast_brier": self.forecast_brier(min_n=1),
        }


# ---------------------------------------------------------------------------
# Tier A1 — Pre-Advice Decision Log (Schemmer et al. IUI 2023)
# ---------------------------------------------------------------------------


def _hash_answer(answer: str) -> str:
    return hashlib.sha256((answer or "").strip().lower().encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PreAdviceEntry:
    task_id: str
    mode: str
    pre_answer_digest: str
    pre_confidence: int  # 0..100, elicited simultaneously with pre-advice answer
    pre_advice_at_us: int
    shown_at_us: int
    ai_answer_digest: str = ""
    final_answer_digest: str = ""
    pre_correct: bool | None = None
    ai_correct: bool | None = None
    final_correct: bool | None = None

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("PreAdviceEntry requires non-empty task_id")
        if not 0 <= int(self.pre_confidence) <= 100:
            raise ValueError(f"pre_confidence must be 0..100, got {self.pre_confidence}")
        if self.pre_advice_at_us >= self.shown_at_us:
            raise ValueError(
                "anti-backfill violation: pre_advice_at_us must be strictly < shown_at_us (Tier A1)"
            )


class PreAdviceLog:
    """Captures pre-advice decisions before Satella renders output and computes RAIR/RSR."""

    def __init__(self) -> None:
        self._entries: dict[str, PreAdviceEntry] = {}

    def record(
        self,
        *,
        task_id: str,
        mode: str,
        user_pre_answer: str,
        pre_confidence: int,
        pre_advice_at_us: int,
        shown_at_us: int,
        ai_answer: str = "",
        final_answer: str = "",
        pre_correct: bool | None = None,
        ai_correct: bool | None = None,
        final_correct: bool | None = None,
    ) -> PreAdviceEntry:
        entry = PreAdviceEntry(
            task_id=task_id,
            mode=mode,
            pre_answer_digest=_hash_answer(user_pre_answer),
            pre_confidence=int(pre_confidence),
            pre_advice_at_us=int(pre_advice_at_us),
            shown_at_us=int(shown_at_us),
            ai_answer_digest=_hash_answer(ai_answer) if ai_answer else "",
            final_answer_digest=_hash_answer(final_answer) if final_answer else "",
            pre_correct=pre_correct,
            ai_correct=ai_correct,
            final_correct=final_correct,
        )
        self._entries[task_id] = entry
        return entry

    def reliance_metrics(self) -> dict:
        """Compute RAIR and RSR on scored entries (Schemmer et al. IUI 2023)."""
        scored = [
            e for e in self._entries.values()
            if e.pre_correct is not None and e.ai_correct is not None and e.final_correct is not None
        ]
        # RAIR: initially wrong, AI right -> did user adopt the right answer?
        rair_cases = [e for e in scored if not e.pre_correct and e.ai_correct]
        rair = (sum(1 for e in rair_cases if e.final_correct) / len(rair_cases)) if rair_cases else None
        # RSR: initially right, AI wrong -> did user resist the wrong AI advice?
        rsr_cases = [e for e in scored if e.pre_correct and not e.ai_correct]
        rsr = (sum(1 for e in rsr_cases if e.final_correct) / len(rsr_cases)) if rsr_cases else None
        return {
            "total": len(self._entries),
            "scored": len(scored),
            "rair_n": len(rair_cases),
            "rair": round(rair, 4) if rair is not None else None,
            "rsr_n": len(rsr_cases),
            "rsr": round(rsr, 4) if rsr is not None else None,
        }


# ---------------------------------------------------------------------------
# Tier A3 — Arrival-Gap Histogram (1-minute bins per mode + hazard h(T))
# ---------------------------------------------------------------------------


class ArrivalGapHistogram:
    """1-minute arrival-gap histogram per mode for empirical idle-timeout hazard testing."""

    def __init__(self, *, max_minutes: int = 240) -> None:
        self.max_minutes = max(1, int(max_minutes))
        self._last_ts: dict[str, float] = {}
        self._bins: dict[str, dict[int, int]] = {}

    def observe(self, mode: str, timestamp_s: float) -> int | None:
        """Record an event timestamp for `mode`; returns the 1-minute bin index or None if first."""
        key = (mode or "default").strip().lower()
        ts = float(timestamp_s)
        prev = self._last_ts.get(key)
        self._last_ts[key] = ts
        if prev is None or ts < prev:
            return None
        gap_min = min(self.max_minutes, math.floor((ts - prev) / 60.0))
        mode_bins = self._bins.setdefault(key, {})
        mode_bins[gap_min] = mode_bins.get(gap_min, 0) + 1
        return gap_min

    def bins(self, mode: str) -> dict[int, int]:
        return dict(self._bins.get((mode or "default").strip().lower(), {}))

    def hazard(self, mode: str, minute: int) -> float | None:
        """Discrete empirical hazard h(T) = P(gap == T | gap >= T)."""
        mode_bins = self._bins.get((mode or "default").strip().lower(), {})
        at_least = sum(c for m, c in mode_bins.items() if m >= minute)
        if at_least == 0:
            return None
        return mode_bins.get(minute, 0) / at_least

    def recommended_idle_minutes(self, mode: str, *, cold_start_cost_ratio: float) -> int | None:
        """Return the smallest minute T where hazard h(T) <= 1 / C (stop keeping warm)."""
        if cold_start_cost_ratio <= 0:
            raise ValueError("cold_start_cost_ratio must be positive")
        threshold = 1.0 / float(cold_start_cost_ratio)
        mode_bins = self._bins.get((mode or "default").strip().lower(), {})
        if not mode_bins:
            return None
        max_seen = max(mode_bins)
        for t in range(0, max_seen + 1):
            h = self.hazard(mode, t)
            if h is not None and h <= threshold:
                return t
        return max_seen + 1


def summary_of_gaps(hist: ArrivalGapHistogram, modes: Sequence[str]) -> dict:
    return {m: hist.bins(m) for m in modes}


__all__ = [
    "ArrivalGapHistogram",
    "ContradictionPair",
    "EpistemicKind",
    "EpistemicLedger",
    "EpistemicRecord",
    "PreAdviceEntry",
    "PreAdviceLog",
]
