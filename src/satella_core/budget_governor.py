"""S2 Resource Budget Governor, CP10 §2 Bill-Leak Guards, & Cost-per-Task Telemetry.

Implements the Satella Core architecture specification S2 (CP10 §2 & §9) and the Satella Core specification
§2e item 4 ("cost and latency per correctly completed task"):

- Enforces the hard CP10 monthly budget envelope ($30 total: $25 primary/remote
  inference + $5 auxiliary/evals) deterministically outside the retry envelope
  (INV-12).
- Explicitly guards against all seven CP10 §2 bill-leak failure modes:
  1. `crash_loop`: repeated rapid restarts/calls inside a short window
  2. `retry_amplification`: retries exceeding the per-request ceiling
  3. `unbounded_tool_loop`: tool rounds exceeding the per-turn cap
  4. `idle_warm_worker`: metered worker kept warm beyond idle timeout with 0 requests
  5. `stale_context_resend`: identical prompt digest re-sent repeatedly without progress
  6. `unbudgeted_background_poller`: background/detached caller attempting a paid pass
  7. `single_turn_token_explosion`: single request token budget exceeding hard ceiling
- Tracks structure-only **cost and latency per correctly completed task**
  (`CostPerTaskTracker`) with p50/p95 latency and accuracy-adjusted cost.

Stdlib-only, deterministic, $0.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any


class BillLeakMode(str, Enum):
    CRASH_LOOP = "crash_loop"
    RETRY_AMPLIFICATION = "retry_amplification"
    UNBOUNDED_TOOL_LOOP = "unbounded_tool_loop"
    IDLE_WARM_WORKER = "idle_warm_worker"
    STALE_CONTEXT_RESEND = "stale_context_resend"
    UNBUDGETED_BACKGROUND_POLLER = "unbudgeted_background_poller"
    SINGLE_TURN_CONTEXT_EXPLOSION = "single_turn_context_explosion"


@dataclass(frozen=True)
class BudgetEnvelope:
    """CP10 hard monthly budget envelope ($30 total = $25 primary + $5 aux)."""

    monthly_total_usd: float = 30.0
    monthly_primary_usd: float = 25.0
    monthly_aux_usd: float = 5.0
    max_retries_per_request: int = 2
    max_tool_rounds_per_turn: int = 6
    max_tokens_per_turn: int = 16_384
    max_idle_warm_seconds: float = 180.0
    crash_loop_window_s: float = 60.0
    crash_loop_max_starts: int = 5
    max_identical_prompt_repeats: int = 2

    def __post_init__(self) -> None:
        if self.monthly_primary_usd + self.monthly_aux_usd > self.monthly_total_usd + 1e-9:
            raise ValueError("primary + aux budget cannot exceed monthly_total_usd")


@dataclass(frozen=True)
class AdmissionRequest:
    lane: str  # "primary" | "aux"
    estimated_cost_usd: float
    prompt_digest: str
    estimated_tokens: int
    retry_attempt: int = 0
    tool_round: int = 0
    is_background_poller: bool = False
    has_explicit_budget_grant: bool = False
    idle_warm_seconds: float = 0.0


@dataclass(frozen=True)
class AdmissionVerdict:
    allowed: bool
    leak_modes_triggered: tuple[BillLeakMode, ...]
    reasons: tuple[str, ...]
    remaining_total_usd: float


class ResourceBudgetGovernor:
    """Deterministic CP10 §9 admission governor sitting outside retries (INV-12)."""

    def __init__(self, envelope: BudgetEnvelope | None = None) -> None:
        self.envelope = envelope or BudgetEnvelope()
        self._spent_primary: float = 0.0
        self._spent_aux: float = 0.0
        self._start_times: deque[float] = deque()
        self._recent_digests: deque[str] = deque(maxlen=16)
        self._lock = threading.Lock()

    def record_process_start(self, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._start_times.append(ts)
            cutoff = ts - self.envelope.crash_loop_window_s
            while self._start_times and self._start_times[0] < cutoff:
                self._start_times.popleft()

    def record_spend(self, *, lane: str, cost_usd: float) -> None:
        if cost_usd < 0:
            raise ValueError("cost_usd must be >= 0")
        with self._lock:
            if lane == "primary":
                self._spent_primary += float(cost_usd)
            elif lane == "aux":
                self._spent_aux += float(cost_usd)
            else:
                raise ValueError(f"unknown budget lane: {lane!r}")

    def admit(
        self,
        req: AdmissionRequest,
        *,
        now: float | None = None,
    ) -> AdmissionVerdict:
        ts = time.monotonic() if now is None else float(now)
        env = self.envelope
        leaks: list[BillLeakMode] = []
        reasons: list[str] = []

        with self._lock:
            cutoff = ts - env.crash_loop_window_s
            while self._start_times and self._start_times[0] < cutoff:
                self._start_times.popleft()

            # 1. Crash loop
            if len(self._start_times) > env.crash_loop_max_starts:
                leaks.append(BillLeakMode.CRASH_LOOP)
                reasons.append(
                    f"crash_loop:{len(self._start_times)}>{env.crash_loop_max_starts}_in_{env.crash_loop_window_s}s"
                )

            # 2. Retry amplification
            if req.retry_attempt > env.max_retries_per_request:
                leaks.append(BillLeakMode.RETRY_AMPLIFICATION)
                reasons.append(f"retry_attempt:{req.retry_attempt}>{env.max_retries_per_request}")

            # 3. Unbounded tool loop
            if req.tool_round > env.max_tool_rounds_per_turn:
                leaks.append(BillLeakMode.UNBOUNDED_TOOL_LOOP)
                reasons.append(f"tool_round:{req.tool_round}>{env.max_tool_rounds_per_turn}")

            # 4. Idle warm worker
            if req.idle_warm_seconds > env.max_idle_warm_seconds:
                leaks.append(BillLeakMode.IDLE_WARM_WORKER)
                reasons.append(
                    f"idle_warm_seconds:{req.idle_warm_seconds}>{env.max_idle_warm_seconds}"
                )

            # 5. Stale context resend
            repeat_count = sum(1 for d in self._recent_digests if d == req.prompt_digest)
            if req.prompt_digest and repeat_count >= env.max_identical_prompt_repeats:
                leaks.append(BillLeakMode.STALE_CONTEXT_RESEND)
                reasons.append(
                    f"stale_context_resend:digest_seen_{repeat_count}_times"
                )

            # 6. Unbudgeted background poller
            if req.is_background_poller and not req.has_explicit_budget_grant:
                leaks.append(BillLeakMode.UNBUDGETED_BACKGROUND_POLLER)
                reasons.append("unbudgeted_background_poller_refused")

            # 7. Single-turn token/context explosion
            if req.estimated_tokens > env.max_tokens_per_turn:
                leaks.append(BillLeakMode.SINGLE_TURN_CONTEXT_EXPLOSION)
                reasons.append(f"tokens:{req.estimated_tokens}>{env.max_tokens_per_turn}")

            # Hard CP10 monthly ceiling checks
            total_spent = self._spent_primary + self._spent_aux
            remaining_total = max(0.0, env.monthly_total_usd - total_spent)
            if total_spent + req.estimated_cost_usd > env.monthly_total_usd + 1e-9:
                reasons.append(
                    f"monthly_total_exceeded:{total_spent + req.estimated_cost_usd:.4f}>{env.monthly_total_usd:.2f}"
                )
            if req.lane == "primary" and (
                self._spent_primary + req.estimated_cost_usd > env.monthly_primary_usd + 1e-9
            ):
                reasons.append("monthly_primary_lane_exceeded")
            if req.lane == "aux" and (
                self._spent_aux + req.estimated_cost_usd > env.monthly_aux_usd + 1e-9
            ):
                reasons.append("monthly_aux_lane_exceeded")

            allowed = len(reasons) == 0
            if allowed and req.prompt_digest:
                self._recent_digests.append(req.prompt_digest)

        return AdmissionVerdict(
            allowed=allowed,
            leak_modes_triggered=tuple(leaks),
            reasons=tuple(reasons) if reasons else ("admitted",),
            remaining_total_usd=round(remaining_total, 6),
        )


@dataclass(frozen=True)
class TaskOutcomeMetric:
    task_id: str
    correct: bool
    cost_usd: float
    latency_ms: float
    route: str = "deterministic"


class CostPerTaskTracker:
    """Tracks §2e item 4: cost and latency per correctly completed task."""

    def __init__(self) -> None:
        self._rows: list[TaskOutcomeMetric] = []
        self._lock = threading.Lock()

    def record(self, metric: TaskOutcomeMetric) -> None:
        if metric.cost_usd < 0 or metric.latency_ms < 0:
            raise ValueError("cost_usd and latency_ms must be non-negative")
        with self._lock:
            self._rows.append(metric)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            rows = list(self._rows)
        n = len(rows)
        if n == 0:
            return {
                "total_tasks": 0,
                "correct_tasks": 0,
                "correct_rate": 0.0,
                "total_cost_usd": 0.0,
                "cost_per_correct_task_usd": None,
                "p50_latency_ms": None,
                "p95_latency_ms": None,
            }
        correct = sum(1 for r in rows if r.correct)
        total_cost = sum(r.cost_usd for r in rows)
        lats = sorted(r.latency_ms for r in rows)
        p50 = lats[int(0.50 * (n - 1))]
        p95 = lats[int(0.95 * (n - 1))]
        return {
            "total_tasks": n,
            "correct_tasks": correct,
            "correct_rate": round(correct / n, 6),
            "total_cost_usd": round(total_cost, 6),
            "cost_per_correct_task_usd": round(total_cost / correct, 6) if correct > 0 else None,
            "p50_latency_ms": round(p50, 3),
            "p95_latency_ms": round(p95, 3),
        }


__all__ = [
    "AdmissionRequest",
    "AdmissionVerdict",
    "BillLeakMode",
    "BudgetEnvelope",
    "CostPerTaskTracker",
    "ResourceBudgetGovernor",
    "TaskOutcomeMetric",
]
