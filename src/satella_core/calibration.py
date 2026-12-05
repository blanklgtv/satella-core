"""S2 Adaptive Conformal Escalation Gate & Tier D1 Calibration Measurement Harness.

Implements the Satella Core architecture specification S2 and the Satella Core specification Tier D1:
- **Adaptive Conformal Inference (`AdaptiveConformalGate`)**: maintains per-route
  `alpha_t` updated via `alpha_{t+1} = alpha_t + gamma * (target_alpha - err_t)`,
  surviving provider swaps without re-calibration. Emits a three-way action
  (`ANSWER`, `ESCALATE`, `DECLINE`) bounded by remaining budget state and raises
  a drift alarm when `alpha_t` drifts past its tolerance band.
  *Explicit contract*: a conformal decision is NOT a per-answer probability
  (`is_probability=False` always).
- **Tier D1 Measurement Harness**:
  - Risk-coverage curve + **AUGRC** (Area Under Generalized Risk-Coverage curve).
  - **SSC / FSC** worst-slice coverage across declared slices (surface, task type,
    time of day, session depth, turn index).
  - **Grouping-loss lower bound** (detects "right overall calibration rate, wrong
    items on specific slices" under distribution shift).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum


class EscalationAction(str, Enum):
    """S2 three-way escalation action space."""

    ANSWER = "answer"
    ESCALATE = "escalate"
    DECLINE = "decline"


@dataclass(frozen=True)
class GateDecision:
    route: str
    action: EscalationAction
    ordinal_score: float
    alpha_t: float
    threshold: float
    remaining_budget_usd: float
    drift_alarm: bool
    reason: str
    #: Explicit S2 caution: a conformal threshold is NEVER a per-answer probability.
    is_probability: bool = False


class AdaptiveConformalGate:
    """Per-route Adaptive Conformal Inference gate (Gibbs & Candes 2021; S2)."""

    def __init__(
        self,
        *,
        target_alpha: float = 0.10,
        gamma: float = 0.05,
        drift_band: float = 0.15,
        decline_floor: float = 0.25,
    ) -> None:
        if not 0.0 < target_alpha < 1.0:
            raise ValueError("target_alpha must be in (0, 1)")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.target_alpha = float(target_alpha)
        self.gamma = float(gamma)
        self.drift_band = float(drift_band)
        self.decline_floor = float(decline_floor)
        self._alpha: dict[str, float] = {}
        self._updates: dict[str, int] = {}

    def alpha_for(self, route: str) -> float:
        return self._alpha.get(route, self.target_alpha)

    def drift_alarm(self, route: str) -> bool:
        return abs(self.alpha_for(route) - self.target_alpha) > self.drift_band

    def threshold_for(self, route: str) -> float:
        """Conformal acceptance threshold derived monotonically from `1 - alpha_t`."""
        return max(0.0, min(1.0, 1.0 - self.alpha_for(route)))

    def decide(
        self,
        route: str,
        *,
        ordinal_score: float,
        remaining_budget_usd: float,
        escalation_cost_usd: float = 0.01,
    ) -> GateDecision:
        """Choose `ANSWER`, `ESCALATE`, or `DECLINE` given ordinal score & budget."""
        score = float(ordinal_score)
        alpha = self.alpha_for(route)
        thresh = self.threshold_for(route)
        alarm = self.drift_alarm(route)

        if score >= thresh:
            return GateDecision(
                route=route,
                action=EscalationAction.ANSWER,
                ordinal_score=score,
                alpha_t=round(alpha, 6),
                threshold=round(thresh, 6),
                remaining_budget_usd=float(remaining_budget_usd),
                drift_alarm=alarm,
                reason="clears_conformal_threshold",
            )

        if score < self.decline_floor:
            return GateDecision(
                route=route,
                action=EscalationAction.DECLINE,
                ordinal_score=score,
                alpha_t=round(alpha, 6),
                threshold=round(thresh, 6),
                remaining_budget_usd=float(remaining_budget_usd),
                drift_alarm=alarm,
                reason="below_decline_floor",
            )

        if remaining_budget_usd >= escalation_cost_usd and escalation_cost_usd >= 0.0:
            return GateDecision(
                route=route,
                action=EscalationAction.ESCALATE,
                ordinal_score=score,
                alpha_t=round(alpha, 6),
                threshold=round(thresh, 6),
                remaining_budget_usd=float(remaining_budget_usd),
                drift_alarm=alarm,
                reason="below_threshold_budget_permits_escalation",
            )

        return GateDecision(
            route=route,
            action=EscalationAction.DECLINE,
            ordinal_score=score,
            alpha_t=round(alpha, 6),
            threshold=round(thresh, 6),
            remaining_budget_usd=float(remaining_budget_usd),
            drift_alarm=alarm,
            reason="budget_insufficient_for_escalation",
        )

    def update(self, route: str, *, erred: bool) -> float:
        """ACI update: alpha_{t+1} = clamp(alpha_t + gamma * (target_alpha - err_t), 0, 1)."""
        curr = self.alpha_for(route)
        err_t = 1.0 if erred else 0.0
        nxt = max(0.0, min(1.0, curr + self.gamma * (self.target_alpha - err_t)))
        self._alpha[route] = nxt
        self._updates[route] = self._updates.get(route, 0) + 1
        return nxt

    def state(self) -> dict[str, dict]:
        return {
            route: {
                "alpha_t": round(alpha, 6),
                "threshold": round(self.threshold_for(route), 6),
                "updates": self._updates.get(route, 0),
                "drift_alarm": self.drift_alarm(route),
            }
            for route, alpha in sorted(self._alpha.items())
        }


# ---------------------------------------------------------------------------
# Tier D1 — Risk-Coverage / AUGRC / SSC / FSC / Grouping-Loss Lower Bound
# ---------------------------------------------------------------------------


def risk_coverage_curve(
    scores: Sequence[float],
    errors: Sequence[bool],
) -> list[dict[str, float]]:
    """Compute selective risk-coverage points sorted descending by confidence/ordinal score."""
    if len(scores) != len(errors):
        raise ValueError("scores and errors must have equal length")
    n = len(scores)
    if n == 0:
        return []
    ordered = sorted(zip(scores, errors, strict=True), key=lambda pair: -float(pair[0]))
    curve: list[dict[str, float]] = []
    cum_err = 0
    for idx, (sc, err) in enumerate(ordered, 1):
        cum_err += 1 if err else 0
        cov = idx / n
        selective_risk = cum_err / idx
        generalized_risk = cum_err / n
        curve.append({
            "score": float(sc),
            "coverage": cov,
            "selective_risk": selective_risk,
            "generalized_risk": generalized_risk,
        })
    return curve


def augrc(scores: Sequence[float], errors: Sequence[bool]) -> float:
    """Area Under the Generalized Risk-Coverage curve (lower is better; 0.0 is ideal)."""
    curve = risk_coverage_curve(scores, errors)
    if not curve:
        return 0.0
    area = 0.0
    prev_cov = 0.0
    prev_risk = 0.0
    for pt in curve:
        dc = pt["coverage"] - prev_cov
        area += 0.5 * (prev_risk + pt["generalized_risk"]) * dc
        prev_cov = pt["coverage"]
        prev_risk = pt["generalized_risk"]
    return round(area, 6)


def worst_slice_coverage(
    slices: Sequence[str],
    covered: Sequence[bool],
    *,
    min_slice_n: int = 1,
) -> dict:
    """Compute per-slice coverage and worst-slice coverage (SSC / FSC, Tier D1)."""
    if len(slices) != len(covered):
        raise ValueError("slices and covered must have equal length")
    buckets: dict[str, list[bool]] = {}
    for sl, cov in zip(slices, covered, strict=True):
        buckets.setdefault(str(sl), []).append(bool(cov))
    per_slice: dict[str, dict] = {}
    worst_name: str | None = None
    worst_val: float | None = None
    for name, vals in sorted(buckets.items()):
        rate = sum(1 for v in vals if v) / len(vals)
        per_slice[name] = {"n": len(vals), "coverage": round(rate, 4)}
        if len(vals) >= min_slice_n and (worst_val is None or rate < worst_val):
            worst_val = rate
            worst_name = name
    return {
        "worst_slice": worst_name,
        "worst_coverage": round(worst_val, 4) if worst_val is not None else None,
        "per_slice": per_slice,
    }


def grouping_loss_lower_bound(
    probs: Sequence[float],
    outcomes: Sequence[bool],
    slices: Sequence[str],
    *,
    bins: int = 5,
) -> float:
    """Lower bound on grouping loss across declared slices within equal-width confidence bins.

    Detects "right overall calibration rate, wrong items" under distribution shift:
    within each confidence bin b, sums n_{b,g}/N * (mean_y_{b,g} - mean_y_b)^2 across
    slices g. Zero when all slices agree within every bin; positive when a slice
    systematically deviates despite identical overall bin calibration.
    """
    if not (len(probs) == len(outcomes) == len(slices)):
        raise ValueError("probs, outcomes, and slices must have equal length")
    n = len(probs)
    if n == 0 or bins < 1:
        return 0.0
    gl = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [
            (1.0 if y else 0.0, str(s))
            for p, y, s in zip(probs, outcomes, slices, strict=True)
            if (lo <= p < hi) or (b == bins - 1 and p == 1.0)
        ]
        if not members:
            continue
        bin_mean = sum(y for y, _ in members) / len(members)
        by_slice: dict[str, list[float]] = {}
        for y, s in members:
            by_slice.setdefault(s, []).append(y)
        for vals in by_slice.values():
            slice_mean = sum(vals) / len(vals)
            gl += (len(vals) / n) * ((slice_mean - bin_mean) ** 2)
    return round(gl, 6)


def calibration_report(
    *,
    probs: Sequence[float],
    outcomes: Sequence[bool],
    slices: Sequence[str],
    covered: Sequence[bool] | None = None,
    min_slice_n: int = 1,
) -> Mapping[str, object]:
    """Unified Tier D1 diagnostic report."""
    errors = [not bool(y) for y in outcomes]
    cov_flags = list(covered) if covered is not None else [bool(y) for y in outcomes]
    return {
        "n": len(probs),
        "augrc": augrc(probs, errors),
        "grouping_loss_lower_bound": grouping_loss_lower_bound(probs, outcomes, slices),
        "slice_coverage": worst_slice_coverage(slices, cov_flags, min_slice_n=min_slice_n),
    }


# ---------------------------------------------------------------------------
# Tier D2 — Full-Sequence Logit Entropy with Length-Bias Correction
# (Chow-Sum + Chow-Quantile across multiple quantiles)
# ---------------------------------------------------------------------------

DEFAULT_CHOW_QUANTILES = (0.05, 0.10, 0.25, 0.50)


@dataclass(frozen=True)
class SequenceEntropyReport:
    """Tier D2 length-bias-corrected uncertainty summary over a generated sequence."""

    n_tokens: int
    chow_sum: float
    mean_logprob: float
    min_logprob: float
    chow_quantiles: dict[str, float]
    mean_token_entropy: float
    max_token_entropy: float
    p90_token_entropy: float
    ordinal_confidence: float

    def to_dict(self) -> dict:
        return {
            "n_tokens": self.n_tokens,
            "chow_sum": round(self.chow_sum, 6),
            "mean_logprob": round(self.mean_logprob, 6),
            "min_logprob": round(self.min_logprob, 6),
            "chow_quantiles": {k: round(v, 6) for k, v in self.chow_quantiles.items()},
            "mean_token_entropy": round(self.mean_token_entropy, 6),
            "max_token_entropy": round(self.max_token_entropy, 6),
            "p90_token_entropy": round(self.p90_token_entropy, 6),
            "ordinal_confidence": round(self.ordinal_confidence, 6),
        }


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _shannon_entropy_from_logprobs(pos_logprobs: Sequence[float]) -> float:
    """Shannon entropy H = -sum(p * log(p)) in nats over observed top-K logprobs at one position."""
    probs = [math.exp(min(0.0, float(lp))) for lp in pos_logprobs]
    total = sum(probs)
    if total <= 0.0:
        return 0.0
    # Renormalize truncated top-K mass cleanly so entropy stays well-defined
    h = 0.0
    for p in probs:
        pn = p / total
        if pn > 0.0:
            h -= pn * math.log(pn)
    return h


def sequence_entropy_metrics(
    token_logprobs: Sequence[float],
    *,
    top_logprobs_per_pos: Sequence[Sequence[float]] | None = None,
    quantiles: Sequence[float] = DEFAULT_CHOW_QUANTILES,
) -> SequenceEntropyReport:
    """Compute Tier D2 full-sequence uncertainty (Chow-Sum, Chow-Quantile, token entropy).

    Avoids the length bias of bare mean logprob by reporting multi-quantile
    tails (`chow_quantiles`) alongside cumulative `chow_sum` and per-position
    Shannon entropy. `ordinal_confidence = exp(chow_quantiles["q10"])` provides
    a bounded `[0, 1]` ordinal score suitable for `AdaptiveConformalGate`.
    """
    lps = [min(0.0, float(x)) for x in token_logprobs]
    if not lps:
        raise ValueError("token_logprobs must be non-empty")
    n = len(lps)
    chow_sum = sum(lps)
    mean_lp = chow_sum / n
    sorted_lps = sorted(lps)
    q_map = {f"q{round(q * 100):02d}": _quantile(sorted_lps, q) for q in quantiles}

    if top_logprobs_per_pos is not None:
        if len(top_logprobs_per_pos) != n:
            raise ValueError("top_logprobs_per_pos length must match token_logprobs")
        entropies = [_shannon_entropy_from_logprobs(pos) for pos in top_logprobs_per_pos]
    else:
        # Surprisal proxy (-logprob) when only chosen-token logprobs are available
        entropies = [-lp for lp in lps]

    sorted_ent = sorted(entropies)
    q10 = q_map.get("q10", _quantile(sorted_lps, 0.10))
    ordinal_conf = max(0.0, min(1.0, math.exp(q10)))

    return SequenceEntropyReport(
        n_tokens=n,
        chow_sum=chow_sum,
        mean_logprob=mean_lp,
        min_logprob=sorted_lps[0],
        chow_quantiles=q_map,
        mean_token_entropy=sum(entropies) / n,
        max_token_entropy=sorted_ent[-1],
        p90_token_entropy=_quantile(sorted_ent, 0.90),
        ordinal_confidence=ordinal_conf,
    )


__all__ = [
    "DEFAULT_CHOW_QUANTILES",
    "AdaptiveConformalGate",
    "EscalationAction",
    "GateDecision",
    "SequenceEntropyReport",
    "augrc",
    "calibration_report",
    "grouping_loss_lower_bound",
    "risk_coverage_curve",
    "sequence_entropy_metrics",
    "worst_slice_coverage",
]
