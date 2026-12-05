"""Tests for epistemic ledger, pre-advice anti-backfill, ACI calibration, entropy, and CP10 budget governor."""
from __future__ import annotations

import unittest

from satella_core import (
    AdaptiveConformalGate,
    AdmissionRequest,
    ArrivalGapHistogram,
    BillLeakMode,
    BudgetEnvelope,
    CostPerTaskTracker,
    EpistemicKind,
    EpistemicLedger,
    EpistemicRecord,
    EscalationAction,
    PreAdviceLog,
    ResourceBudgetGovernor,
    TaskOutcomeMetric,
    augrc,
    grouping_loss_lower_bound,
    risk_coverage_curve,
    sequence_entropy_metrics,
    worst_slice_coverage,
)


class EpistemicCalibrationAndBudgetTests(unittest.TestCase):
    def test_epistemic_ledger_preserves_contradictions_and_scores_brier(self) -> None:
        led = EpistemicLedger()
        r1 = EpistemicRecord("r1", EpistemicKind.BELIEF, "topic:x", "holds", "sha:aaa", 0.8, "src1")
        r2 = EpistemicRecord("r2", EpistemicKind.BELIEF, "topic:x", "holds", "sha:bbb", 0.7, "src2")
        led.add(r1)
        contradictions = led.add(r2)
        self.assertGreaterEqual(len(contradictions), 1)
        self.assertGreaterEqual(led.summary()["contradictions"], 1)

        f = EpistemicRecord("f1", EpistemicKind.FORECAST, "evt:rain", "will_occur", "sha:yes", 0.8, "model")
        led.add(f)
        led.resolve_forecast("f1", outcome=True)
        self.assertAlmostEqual(led.forecast_brier(), 0.04)

    def test_pre_advice_anti_backfill_and_arrival_hazard(self) -> None:
        log = PreAdviceLog()
        with self.assertRaises(ValueError):
            log.record(
                task_id="t-bad",
                mode="calc",
                user_pre_answer="A",
                pre_confidence=70,
                pre_advice_at_us=200,
                shown_at_us=100,
                ai_answer="B",
                final_answer="B",
            )

        log.record(
            task_id="t1",
            mode="calc",
            user_pre_answer="wrong",
            pre_confidence=40,
            pre_advice_at_us=100,
            shown_at_us=200,
            ai_answer="right",
            final_answer="right",
            pre_correct=False,
            ai_correct=True,
            final_correct=True,
        )
        log.record(
            task_id="t2",
            mode="calc",
            user_pre_answer="right",
            pre_confidence=80,
            pre_advice_at_us=100,
            shown_at_us=200,
            ai_answer="wrong",
            final_answer="right",
            pre_correct=True,
            ai_correct=False,
            final_correct=True,
        )
        m = log.reliance_metrics()
        self.assertEqual(m["rair"], 1.0)
        self.assertEqual(m["rsr"], 1.0)

        hist = ArrivalGapHistogram()
        t = 0.0
        for gap_min in (2.0, 2.5, 5.0, 12.0, 15.0):
            t += gap_min * 60.0
            hist.observe("desk", t)
        h = hist.hazard("desk", 2)
        self.assertIsNotNone(h)
        self.assertGreaterEqual(h, 0.0)

    def test_aci_gate_d1_metrics_and_d2_sequence_entropy(self) -> None:
        confident = sequence_entropy_metrics(
            [-0.02, -0.04, -0.03, -0.02],
            top_logprobs_per_pos=[[-0.02, -4.0], [-0.04, -3.5], [-0.03, -3.8], [-0.02, -4.2]],
        )
        uncertain = sequence_entropy_metrics(
            [-1.50, -2.20, -1.90, -2.10],
            top_logprobs_per_pos=[[-0.7, -0.7], [-1.1, -1.1, -1.1], [-0.9, -0.9], [-1.0, -1.0, -1.0]],
        )
        self.assertGreater(confident.ordinal_confidence, uncertain.ordinal_confidence)

        gate = AdaptiveConformalGate(target_alpha=0.10)
        d_ok = gate.decide("calc", ordinal_score=confident.ordinal_confidence, remaining_budget_usd=0.25)
        self.assertEqual(d_ok.action, EscalationAction.ANSWER)
        self.assertFalse(d_ok.is_probability)
        d_low = gate.decide("calc", ordinal_score=uncertain.ordinal_confidence, remaining_budget_usd=0.25)
        self.assertEqual(d_low.action, EscalationAction.DECLINE)

        scores = [0.95, 0.85, 0.60, 0.30]
        errors = [False, False, True, True]
        self.assertGreater(len(risk_coverage_curve(scores, errors)), 0)
        self.assertGreaterEqual(augrc(scores, errors), 0.0)
        wsc = worst_slice_coverage(["a", "a", "a", "b", "b", "b"], [True, True, False, True, True, True])
        self.assertAlmostEqual(wsc["worst_coverage"], 2 / 3, places=4)
        self.assertGreaterEqual(
            grouping_loss_lower_bound([0.8, 0.8, 0.2, 0.2], [True, False, False, False], ["a", "a", "b", "b"]),
            0.0,
        )

    def test_cp10_budget_governor_and_cost_per_task(self) -> None:
        env = BudgetEnvelope(
            monthly_total_usd=30.0,
            monthly_primary_usd=25.0,
            monthly_aux_usd=5.0,
            max_retries_per_request=2,
            max_tool_rounds_per_turn=4,
            max_tokens_per_turn=8192,
            max_idle_warm_seconds=180.0,
            crash_loop_max_starts=3,
            max_identical_prompt_repeats=2,
        )
        gov = ResourceBudgetGovernor(env)
        self.assertTrue(gov.admit(AdmissionRequest("primary", 0.02, "d1", 1024), now=1.0).allowed)
        self.assertTrue(gov.admit(AdmissionRequest("primary", 0.02, "d1", 1024), now=2.0).allowed)
        stale = gov.admit(AdmissionRequest("primary", 0.02, "d1", 1024), now=3.0)
        self.assertIn(BillLeakMode.STALE_CONTEXT_RESEND, stale.leak_modes_triggered)

        bad = gov.admit(
            AdmissionRequest(
                lane="primary",
                estimated_cost_usd=0.05,
                prompt_digest="d2",
                estimated_tokens=32_000,
                retry_attempt=4,
                tool_round=6,
                is_background_poller=True,
                idle_warm_seconds=250.0,
            ),
            now=4.0,
        )
        self.assertFalse(bad.allowed)
        self.assertEqual(len(bad.leak_modes_triggered), 5)

        tracker = CostPerTaskTracker()
        tracker.record(TaskOutcomeMetric("t1", True, 0.01, 100.0))
        tracker.record(TaskOutcomeMetric("t2", False, 0.03, 500.0))
        tracker.record(TaskOutcomeMetric("t3", True, 0.02, 200.0))
        self.assertAlmostEqual(tracker.summary()["cost_per_correct_task_usd"], 0.03)


if __name__ == "__main__":
    unittest.main()
