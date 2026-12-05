"""S5 Quantitative Overlay Attention & Cue-Density Budget (Semizer & Rosenholtz 2025).

Implements the quantitative cue-density and visual-clutter gates derived from
Semizer & Rosenholtz (2025) and Warden et al. (2025):

- Feature congestion target <= 1.9 (blank gray), hard ceiling <= 2.4 (mock scene);
  above 2.4 (`3.22` degraded regime), overlay density is clamped and adjacent
  `side_panel` presentation is recommended (uniformity does NOT rescue density).
- Concurrent cues are strictly capped in single digits: comfortable band = 4,
  hard ceiling = 9 (16-25 is a measured degraded regime with up to 25% misses).
- Target-absent mitigation: because target-absent search costs far more than
  target-present (1,860 ms vs 1,010 ms), when zero live cues remain the budget
  emits an explicit `nothing_to_report = True` state with `status_line` rather
  than leaving the user searching for an absent cue.

Stdlib-only + `satella_core.cue`, zero network/spend capability.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from satella_core.cue import PRIORITIES, OverlayCue

#: Semizer & Rosenholtz (2025) feature-congestion thresholds.
FEATURE_CONGESTION_TARGET: float = 1.9
FEATURE_CONGESTION_CEILING: float = 2.4
#: Single-digit concurrent cue bounds (comfortable=4, hard ceiling=9; >=16 degraded).
COMFORTABLE_CUE_CAP: int = 4
HARD_SINGLE_DIGIT_CAP: int = 9
DEGRADED_SET_SIZE_FLOOR: int = 16
#: Explicit empty-state label so the user never searches for an absent cue.
NOTHING_TO_REPORT_LABEL: str = "nothing to report"


@dataclass(frozen=True)
class CueBudgetDecision:
    shown: tuple[OverlayCue, ...]
    deferred: tuple[OverlayCue, ...]
    expired_count: int
    effective_cap: int
    nothing_to_report: bool
    status_line: str
    congestion_band: str  # "target" | "acceptable" | "cluttered" | "unknown"
    recommended_surface: str  # "overlay" | "side_panel"
    reason: str

    def to_dict(self, *, now: float) -> dict[str, object]:
        return {
            "cues": [c.to_dict(now=now) for c in self.shown],
            "deferred_count": len(self.deferred),
            "expired_count": self.expired_count,
            "effective_cap": self.effective_cap,
            "nothing_to_report": self.nothing_to_report,
            "status_line": self.status_line,
            "congestion_band": self.congestion_band,
            "recommended_surface": self.recommended_surface,
            "reason": self.reason,
        }


def classify_feature_congestion(congestion: float | None) -> str:
    """Classify visual feature congestion per Semizer & Rosenholtz (2025)."""
    if congestion is None:
        return "unknown"
    val = float(congestion)
    if val <= FEATURE_CONGESTION_TARGET:
        return "target"
    if val <= FEATURE_CONGESTION_CEILING:
        return "acceptable"
    return "cluttered"


def _cue_sort_key(cue: OverlayCue) -> tuple[int, float, str]:
    return (
        -PRIORITIES.index(cue.priority_and_severity),
        -float(cue.source_observed_at),
        cue.cue_id,
    )


def enforce_cue_budget(
    cues: Sequence[OverlayCue],
    *,
    now: float,
    max_cues: int = COMFORTABLE_CUE_CAP,
    feature_congestion: float | None = None,
    prefer_side_panel_when_cluttered: bool = True,
) -> CueBudgetDecision:
    """Enforce S5 single-digit cue cap, congestion ceiling, and explicit empty state.

    Never widens `max_cues` beyond `HARD_SINGLE_DIGIT_CAP` (9). When measured
    `feature_congestion > 2.4`, clamps overlay concurrency to at most 2 cues and
    recommends `side_panel` presentation (Warden et al. 2025 + Semizer &
    Rosenholtz 2025).
    """
    if max_cues < 0:
        raise ValueError("max_cues must be >= 0")

    live: list[OverlayCue] = []
    expired = 0
    for cue in cues:
        if cue.is_live(now):
            live.append(cue)
        else:
            expired += 1

    band = classify_feature_congestion(feature_congestion)
    cap = min(int(max_cues), HARD_SINGLE_DIGIT_CAP)
    surface = "overlay"
    reason = "within cue density budget"

    if band == "cluttered":
        cap = min(cap, 2)
        if prefer_side_panel_when_cluttered:
            surface = "side_panel"
        reason = (
            f"feature congestion {float(feature_congestion):.2f} exceeds ceiling "
            f"{FEATURE_CONGESTION_CEILING:.1f}; clamped to {cap} cue(s) on {surface}"
        )
    elif max_cues >= DEGRADED_SET_SIZE_FLOOR:
        reason = (
            f"requested max_cues={max_cues} enters degraded regime (>={DEGRADED_SET_SIZE_FLOOR}); "
            f"clamped to single-digit ceiling {HARD_SINGLE_DIGIT_CAP}"
        )
    elif max_cues > HARD_SINGLE_DIGIT_CAP:
        reason = f"clamped max_cues={max_cues} to single-digit ceiling {HARD_SINGLE_DIGIT_CAP}"

    live.sort(key=_cue_sort_key)
    shown = tuple(live[:cap])
    deferred = tuple(live[cap:])

    if not shown:
        return CueBudgetDecision(
            shown=(),
            deferred=deferred,
            expired_count=expired,
            effective_cap=cap,
            nothing_to_report=True,
            status_line=NOTHING_TO_REPORT_LABEL,
            congestion_band=band,
            recommended_surface=surface,
            reason=reason,
        )

    return CueBudgetDecision(
        shown=shown,
        deferred=deferred,
        expired_count=expired,
        effective_cap=cap,
        nothing_to_report=False,
        status_line=f"{len(shown)} cue(s) active",
        congestion_band=band,
        recommended_surface=surface,
        reason=reason,
    )


__all__ = [
    "COMFORTABLE_CUE_CAP",
    "DEGRADED_SET_SIZE_FLOOR",
    "FEATURE_CONGESTION_CEILING",
    "FEATURE_CONGESTION_TARGET",
    "HARD_SINGLE_DIGIT_CAP",
    "NOTHING_TO_REPORT_LABEL",
    "CueBudgetDecision",
    "classify_feature_congestion",
    "enforce_cue_budget",
]
