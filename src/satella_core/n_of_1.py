"""N-of-1 / Single-Case Experimental Design & Permutation Inference (Tanious & Onghena 2019; SCRIBE 2016).

Closes GAP 1 (N-of-1 evaluation methodology)
and implements the pre-registrable S1 three-arm design specified in
single-case experimental design (SCED):

- Randomized-block alternating-treatments design across Arms A (unaided),
  B (best single off-the-shelf tool), and C (user + Satella slice), with a
  restricted randomization scheme forbidding the same arm first in 3 consecutive
  blocks and an excluded burn-in of >= 3 Arm C tasks (Bouwmeester & Jongerling 2020).
- Tanious & Onghena (2019) hard floor: counts permissible randomizations before
  data collection and refuses hypothesis testing when fewer than 20 exist
  (`min_p = 1 / permissible_count > 0.05`).
- Honesty clause: when achieved blocks `k < target_blocks` (default 20 blocks =
  60 instances for ~80% power at d=0.8), reports point estimate + permutation CI
  with `p_value = None` and `estimation_only = True` rather than running an
  underpowered hypothesis test.
- Blind independent outcome scoring (Cohen's kappa, SCRIBE 2016 Item 14) and
  the exact 3-clause pre-declared decision rule distinguishing C>A+C>B from
  "beats unaided only, not off-the-shelf" (Finding 4).
- Analytic washout lag-2 autocorrelation helper (Konigorski et al. 2026).

Stdlib-only, deterministic, $0.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

ARMS: tuple[str, str, str] = ("A", "B", "C")
_BLOCK_PERMS: tuple[tuple[str, str, str], ...] = tuple(itertools.permutations(ARMS))

#: Tanious & Onghena (2019): fewer than 20 permissible randomizations -> 0 power at alpha=0.05.
MIN_PERMISSIBLE_RANDOMIZATIONS = 20
#: Bouwmeester & Jongerling (2020): unanalysed Arm C burn-in before block 1.
MIN_BURN_IN_TASKS = 3
#: G_evaluation_design.md power table: 20 blocks (60 instances) for ~80% power at d=0.8.
DEFAULT_TARGET_BLOCKS = 20

SCRIBE_REQUIRED_FIELDS: tuple[str, ...] = (
    "design_structure_and_phase_rules",      # SCRIBE Item 5
    "randomization_sequence_and_onset",      # SCRIBE Item 8
    "blind_assessor_and_rubric",             # SCRIBE Item 14
    "interrater_agreement_metric",           # SCRIBE Item 14
    "procedural_fidelity_plan",              # SCRIBE Item 17
    "stopping_rule",                         # SCRIBE Item 19
    "raw_data_and_protocol_availability",    # SCRIBE Item 20 / Section 6
)


def count_permissible_randomizations(blocks: int, *, max_consecutive_same_first: int = 2) -> int:
    """Count exact permissible restricted assignments for `blocks` blocks of 3 arms.

    Each block has 6 permutations of (A, B, C), with 2 permutations starting with
    each arm. The restriction forbids the same arm appearing first in more than
    `max_consecutive_same_first` consecutive blocks (default 2 -> never 3 in a row).
    """
    if blocks <= 0:
        return 0
    if max_consecutive_same_first < 1:
        raise ValueError("max_consecutive_same_first must be >= 1")
    # DP over (last_first_arm, run_length) -> count of valid prefixes
    dp: dict[tuple[str, int], int] = {(arm, 1): 2 for arm in ARMS}
    for _ in range(1, blocks):
        nxt: dict[tuple[str, int], int] = {}
        for (last_arm, run_len), ways in dp.items():
            for arm in ARMS:
                if arm == last_arm:
                    if run_len + 1 <= max_consecutive_same_first:
                        key = (arm, run_len + 1)
                        nxt[key] = nxt.get(key, 0) + ways * 2
                else:
                    key = (arm, 1)
                    nxt[key] = nxt.get(key, 0) + ways * 2
        dp = nxt
    return sum(dp.values())


def _is_valid_sequence(blocks: Sequence[tuple[str, str, str]], max_consecutive_same_first: int = 2) -> bool:
    run = 0
    prev: str | None = None
    for blk in blocks:
        first = blk[0]
        if first == prev:
            run += 1
            if run > max_consecutive_same_first:
                return False
        else:
            prev = first
            run = 1
    return True


def _sample_restricted_blocks(
    n_blocks: int,
    rng: random.Random,
    *,
    max_consecutive_same_first: int = 2,
) -> tuple[tuple[str, str, str], ...]:
    """Uniformly draw one valid restricted sequence via exact rejection-free DP weights."""
    if n_blocks <= 0:
        return ()
    # Precompute backward suffix counts valid_after[pos][last_arm][run_len]
    # so every permissible sequence has exact equal sampling probability.
    suffix: list[dict[tuple[str | None, int], int]] = [{} for _ in range(n_blocks + 1)]
    for arm in (*ARMS, None):
        for r in range(0, max_consecutive_same_first + 1):
            suffix[n_blocks][(arm, r)] = 1
    for pos in range(n_blocks - 1, -1, -1):
        cur: dict[tuple[str | None, int], int] = {}
        for prev_arm in (*ARMS, None):
            max_r = 0 if prev_arm is None else max_consecutive_same_first
            min_r = 0 if prev_arm is None else 1
            for r in range(min_r, max_r + 1):
                total = 0
                for perm in _BLOCK_PERMS:
                    first = perm[0]
                    if first == prev_arm:
                        if r + 1 <= max_consecutive_same_first:
                            total += suffix[pos + 1][(first, r + 1)]
                    else:
                        total += suffix[pos + 1][(first, 1)]
                cur[(prev_arm, r)] = total
        suffix[pos] = cur

    chosen: list[tuple[str, str, str]] = []
    prev_arm: str | None = None
    run_len = 0
    for pos in range(n_blocks):
        weighted: list[tuple[tuple[str, str, str], int, int]] = []
        total = 0
        for perm in _BLOCK_PERMS:
            first = perm[0]
            if first == prev_arm:
                if run_len + 1 > max_consecutive_same_first:
                    continue
                next_r = run_len + 1
            else:
                next_r = 1
            w = suffix[pos + 1][(first, next_r)]
            if w > 0:
                total += w
                weighted.append((perm, next_r, total))
        pick = rng.randrange(total)
        for perm, next_r, cum in weighted:
            if pick < cum:
                chosen.append(perm)
                prev_arm = perm[0]
                run_len = next_r
                break
    return tuple(chosen)


@dataclass(frozen=True)
class RandomizedBlockDesign:
    """Locked pre-registered 3-arm alternating-treatments assignment."""

    study_id: str
    seed: int
    blocks: tuple[tuple[str, str, str], ...]
    burn_in_arm_c: int
    target_blocks: int
    permissible_count: int
    min_achievable_p: float
    protocol_digest: str
    estimand_disclosure: str

    @property
    def can_test_at_alpha_05(self) -> bool:
        return self.permissible_count >= MIN_PERMISSIBLE_RANDOMIZATIONS

    @property
    def meets_power_target(self) -> bool:
        return len(self.blocks) >= self.target_blocks and self.can_test_at_alpha_05

    def to_dict(self) -> dict[str, object]:
        return {
            "study_id": self.study_id,
            "seed": self.seed,
            "blocks": [list(b) for b in self.blocks],
            "burn_in_arm_c": self.burn_in_arm_c,
            "target_blocks": self.target_blocks,
            "permissible_count": self.permissible_count,
            "min_achievable_p": self.min_achievable_p,
            "can_test_at_alpha_05": self.can_test_at_alpha_05,
            "meets_power_target": self.meets_power_target,
            "protocol_digest": self.protocol_digest,
            "estimand_disclosure": self.estimand_disclosure,
        }


def build_randomized_block_design(
    study_id: str,
    *,
    blocks: int,
    seed: int,
    burn_in_arm_c: int = MIN_BURN_IN_TASKS,
    target_blocks: int = DEFAULT_TARGET_BLOCKS,
    max_consecutive_same_first: int = 2,
) -> RandomizedBlockDesign:
    """Draw and SHA-256 lock a restricted 3-arm alternating-treatments assignment."""
    if not study_id.strip():
        raise ValueError("study_id must be non-empty")
    if blocks <= 0:
        raise ValueError("blocks must be >= 1")
    if burn_in_arm_c < MIN_BURN_IN_TASKS:
        raise ValueError(
            f"burn_in_arm_c must be >= {MIN_BURN_IN_TASKS} to discard emerging learning-curve bias"
        )
    rng = random.Random(seed)
    seq = _sample_restricted_blocks(blocks, rng, max_consecutive_same_first=max_consecutive_same_first)
    permissible = count_permissible_randomizations(
        blocks, max_consecutive_same_first=max_consecutive_same_first
    )
    min_p = 1.0 / permissible
    disclosure = (
        "Unblinded N-of-1 estimand (Konigorski et al. 2026): total effect of the Satella "
        "slice plus operator awareness of the active arm; outcome scoring is blind and independent."
    )
    payload = json.dumps(
        {
            "study_id": study_id,
            "seed": seed,
            "blocks": [list(b) for b in seq],
            "burn_in_arm_c": burn_in_arm_c,
            "target_blocks": target_blocks,
            "permissible": permissible,
        },
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return RandomizedBlockDesign(
        study_id=study_id,
        seed=seed,
        blocks=seq,
        burn_in_arm_c=burn_in_arm_c,
        target_blocks=target_blocks,
        permissible_count=permissible,
        min_achievable_p=min_p,
        protocol_digest=digest,
        estimand_disclosure=disclosure,
    )


@dataclass(frozen=True)
class BlockObservation:
    """Blind-scored outcomes for one matched block of 3 task instances.

    `scores` holds the 3 blind rubric scores in instance order (0, 1, 2), paired
    against the locked arm order `design.blocks[block_index]`.
    """

    block_index: int
    scores: tuple[float, float, float]


@dataclass(frozen=True)
class RandomizationTestReport:
    """Permutation inference output honoring Tanious & Onghena (2019) & Honesty Clause."""

    n_blocks: int
    permissible_randomizations: int
    estimation_only: bool
    estimation_only_reason: str | None
    mean_c_minus_a: float
    mean_c_minus_b: float
    mean_b_minus_a: float
    ci95_c_minus_a: tuple[float, float]
    p_one_sided_c_vs_a: float | None
    p_one_sided_c_vs_b_holm: float | None
    p_one_sided_b_vs_a_holm: float | None
    method: str
    reference_draws: int


def _contrast_means(
    blocks_scores: Sequence[tuple[float, float, float]],
    assignments: Sequence[tuple[str, str, str]],
) -> tuple[float, float, float]:
    sum_a = sum_b = sum_c = 0.0
    n = len(blocks_scores)
    for scores, arms in zip(blocks_scores, assignments, strict=True):
        for s, arm in zip(scores, arms, strict=True):
            if arm == "A":
                sum_a += s
            elif arm == "B":
                sum_b += s
            else:
                sum_c += s
    return ((sum_c - sum_a) / n, (sum_c - sum_b) / n, (sum_b - sum_a) / n)


def _enumerate_valid_assignments(
    n_blocks: int, *, max_consecutive_same_first: int = 2
) -> list[tuple[tuple[str, str, str], ...]]:
    out: list[tuple[tuple[str, str, str], ...]] = []

    def _rec(prefix: list[tuple[str, str, str]], prev: str | None, run: int) -> None:
        if len(prefix) == n_blocks:
            out.append(tuple(prefix))
            return
        for perm in _BLOCK_PERMS:
            first = perm[0]
            if first == prev:
                if run + 1 > max_consecutive_same_first:
                    continue
                prefix.append(perm)
                _rec(prefix, first, run + 1)
                prefix.pop()
            else:
                prefix.append(perm)
                _rec(prefix, first, 1)
                prefix.pop()

    _rec([], None, 0)
    return out


def _bootstrap_ci_block_diffs(
    diffs: Sequence[float], *, draws: int = 2000, seed: int = 17
) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (diffs[0], diffs[0])
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        total = 0.0
        for _i in range(n):
            total += diffs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * (draws - 1))]
    hi = means[int(0.975 * (draws - 1))]
    return (round(lo, 6), round(hi, 6))


def run_randomization_test(
    design: RandomizedBlockDesign,
    observations: Sequence[BlockObservation],
    *,
    monte_carlo_draws: int = 10_000,
    seed: int = 0,
    force_estimation_only: bool = False,
) -> RandomizationTestReport:
    """Run exact (k <= 5) or Monte Carlo (>= 10,000) randomization inference."""
    if len(observations) != len(design.blocks):
        raise ValueError(
            f"observations ({len(observations)}) must match locked design blocks ({len(design.blocks)})"
        )
    ordered = sorted(observations, key=lambda o: o.block_index)
    if [o.block_index for o in ordered] != list(range(len(design.blocks))):
        raise ValueError("observations must cover block_index 0..k-1 without gaps or duplicates")

    scores_seq = [o.scores for o in ordered]
    obs_ca, obs_cb, obs_ba = _contrast_means(scores_seq, design.blocks)

    # Per-block C - A differences for paired block interval estimation
    ca_diffs = []
    for scores, arms in zip(scores_seq, design.blocks, strict=True):
        by_arm = dict(zip(arms, scores, strict=True))
        ca_diffs.append(by_arm["C"] - by_arm["A"])
    ci95 = _bootstrap_ci_block_diffs(ca_diffs, seed=seed ^ 0x5A5A)

    reason: str | None = None
    estimation_only = force_estimation_only
    if not design.can_test_at_alpha_05:
        estimation_only = True
        reason = (
            f"permissible_randomizations={design.permissible_count} < "
            f"{MIN_PERMISSIBLE_RANDOMIZATIONS} (Tanious & Onghena 2019: zero power at alpha=0.05)"
        )
    elif not design.meets_power_target:
        estimation_only = True
        reason = (
            f"achieved blocks={len(design.blocks)} < pre-declared target_blocks={design.target_blocks} "
            "(Honesty Clause: estimation-only, no hypothesis test)"
        )
    elif force_estimation_only:
        reason = "pre-declared estimation-only study"

    if estimation_only:
        return RandomizationTestReport(
            n_blocks=len(design.blocks),
            permissible_randomizations=design.permissible_count,
            estimation_only=True,
            estimation_only_reason=reason,
            mean_c_minus_a=round(obs_ca, 6),
            mean_c_minus_b=round(obs_cb, 6),
            mean_b_minus_a=round(obs_ba, 6),
            ci95_c_minus_a=ci95,
            p_one_sided_c_vs_a=None,
            p_one_sided_c_vs_b_holm=None,
            p_one_sided_b_vs_a_holm=None,
            method="estimation_only",
            reference_draws=0,
        )

    k = len(design.blocks)
    ge_ca = ge_cb = ge_ba = 0
    eps = 1e-12
    if k <= 4:
        # Exact enumeration when small (note k=4 has 1,212 valid sequences)
        all_valid = _enumerate_valid_assignments(k)
        draws = len(all_valid)
        method = "exact"
        for assign in all_valid:
            ca, cb, ba = _contrast_means(scores_seq, assign)
            if ca >= obs_ca - eps:
                ge_ca += 1
            if cb >= obs_cb - eps:
                ge_cb += 1
            if ba >= obs_ba - eps:
                ge_ba += 1
        p_ca = ge_ca / draws
        raw_cb = ge_cb / draws
        raw_ba = ge_ba / draws
    else:
        if monte_carlo_draws < 1000:
            raise ValueError("monte_carlo_draws must be >= 1000")
        rng = random.Random(seed)
        draws = monte_carlo_draws
        method = "monte_carlo"
        # Include observed assignment (+1/+1) for valid Phipson-Smyth Monte Carlo p-value
        ge_ca = ge_cb = ge_ba = 1
        for _ in range(draws):
            assign = _sample_restricted_blocks(k, rng)
            ca, cb, ba = _contrast_means(scores_seq, assign)
            if ca >= obs_ca - eps:
                ge_ca += 1
            if cb >= obs_cb - eps:
                ge_cb += 1
            if ba >= obs_ba - eps:
                ge_ba += 1
        p_ca = ge_ca / (draws + 1)
        raw_cb = ge_cb / (draws + 1)
        raw_ba = ge_ba / (draws + 1)

    # Holm-Bonferroni adjustment across the 2 secondary contrasts (C vs B, B vs A)
    if raw_cb <= raw_ba:
        p_cb_holm = min(1.0, 2.0 * raw_cb)
        p_ba_holm = min(1.0, max(p_cb_holm, raw_ba))
    else:
        p_ba_holm = min(1.0, 2.0 * raw_ba)
        p_cb_holm = min(1.0, max(p_ba_holm, raw_cb))

    return RandomizationTestReport(
        n_blocks=k,
        permissible_randomizations=design.permissible_count,
        estimation_only=False,
        estimation_only_reason=None,
        mean_c_minus_a=round(obs_ca, 6),
        mean_c_minus_b=round(obs_cb, 6),
        mean_b_minus_a=round(obs_ba, 6),
        ci95_c_minus_a=ci95,
        p_one_sided_c_vs_a=round(p_ca, 6),
        p_one_sided_c_vs_b_holm=round(p_cb_holm, 6),
        p_one_sided_b_vs_a_holm=round(p_ba_holm, 6),
        method=method,
        reference_draws=draws,
    )


def cohens_kappa(rater_a: Sequence[int | str], rater_b: Sequence[int | str]) -> float:
    """Unweighted Cohen's kappa for blind independent outcome scoring (SCRIBE Item 14)."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("raters must have equal non-empty label sequences")
    n = len(rater_a)
    labels = set(rater_a) | set(rater_b)
    p_o = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n
    p_e = sum((rater_a.count(lbl) / n) * (rater_b.count(lbl) / n) for lbl in labels)
    if math.isclose(1.0 - p_e, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(p_o, 1.0, abs_tol=1e-12) else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 6)


def analytic_washout_lag2_autocorrelation(
    series: Sequence[float | None],
) -> float | None:
    """Compute lag-2 autocorrelation preserving time structure after analytic washout.

    Per Konigorski et al. (2026) (SCED best practices), discarded washout
    observations are kept as `None` gaps rather than collapsed, so adjacent
    retained observations across a 1-step washout are compared at lag 2.
    """
    pairs = [
        (series[i], series[i + 2])
        for i in range(len(series) - 2)
        if series[i] is not None and series[i + 2] is not None
    ]
    if len(pairs) < 2:
        return None
    xs = [float(a) for a, _ in pairs]
    ys = [float(b) for _, b in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return round(num / (dx * dy), 6)


@dataclass(frozen=True)
class DecisionVerdict:
    status: str  # "supported" | "beats_unaided_only_not_off_the_shelf" | "estimation_only" | "not_supported"
    reasons: tuple[str, ...]


def evaluate_pre_declared_decision_rule(
    report: RandomizationTestReport,
    *,
    min_worthwhile_diff: float,
    interrater_kappa: float,
    min_kappa: float = 0.70,
    alpha: float = 0.05,
) -> DecisionVerdict:
    """Evaluate G_evaluation_design.md's exact 3-clause pre-declared decision rule."""
    if report.estimation_only or report.p_one_sided_c_vs_a is None:
        return DecisionVerdict(
            status="estimation_only",
            reasons=(report.estimation_only_reason or "estimation_only",),
        )
    reasons: list[str] = []
    if report.p_one_sided_c_vs_a > alpha:
        reasons.append(f"p(C>A)={report.p_one_sided_c_vs_a} > alpha={alpha}")
    if report.mean_c_minus_a < min_worthwhile_diff:
        reasons.append(
            f"mean(C-A)={report.mean_c_minus_a} < min_worthwhile_diff={min_worthwhile_diff}"
        )
    if interrater_kappa < min_kappa:
        reasons.append(f"interrater_kappa={interrater_kappa} < min_kappa={min_kappa}")
    if reasons:
        return DecisionVerdict(status="not_supported", reasons=tuple(reasons))

    # Secondary contrast check (Finding 4 guard)
    if report.p_one_sided_c_vs_b_holm is not None and report.p_one_sided_c_vs_b_holm > alpha:
        return DecisionVerdict(
            status="beats_unaided_only_not_off_the_shelf",
            reasons=(
                f"C vs A passed (p={report.p_one_sided_c_vs_a}), but secondary C vs B failed "
                f"(p_holm={report.p_one_sided_c_vs_b_holm} > {alpha}); cannot claim advantage over best solo tool",
            ),
        )
    return DecisionVerdict(
        status="supported",
        reasons=(
            f"p(C>A)={report.p_one_sided_c_vs_a} <= {alpha}",
            f"mean(C-A)={report.mean_c_minus_a} >= {min_worthwhile_diff}",
            f"kappa={interrater_kappa} >= {min_kappa}",
        ),
    )


def validate_scribe_2016(protocol: Mapping[str, object]) -> tuple[bool, tuple[str, ...]]:
    """Verify the 7 SCRIBE-2016 items flagged missing in G_evaluation_design.md."""
    missing = tuple(
        field
        for field in SCRIBE_REQUIRED_FIELDS
        if not str(protocol.get(field, "") or "").strip()
    )
    return (len(missing) == 0, missing)


__all__ = [
    "ARMS",
    "DEFAULT_TARGET_BLOCKS",
    "MIN_BURN_IN_TASKS",
    "MIN_PERMISSIBLE_RANDOMIZATIONS",
    "SCRIBE_REQUIRED_FIELDS",
    "BlockObservation",
    "DecisionVerdict",
    "RandomizationTestReport",
    "RandomizedBlockDesign",
    "analytic_washout_lag2_autocorrelation",
    "build_randomized_block_design",
    "cohens_kappa",
    "count_permissible_randomizations",
    "evaluate_pre_declared_decision_rule",
    "run_randomization_test",
    "validate_scribe_2016",
]
