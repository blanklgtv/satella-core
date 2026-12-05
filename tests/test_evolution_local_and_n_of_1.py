"""Tests for S9 evolution gate, ADR register, GAP-3 local feasibility, and GAP-1 N-of-1 design."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from satella_core import (
    ADRRecord,
    BlockObservation,
    ChangeClass,
    ChangeProposal,
    ClassECannotSelfPromoteError,
    EvalSuiteTamperedError,
    EvolutionGate,
    LocalTaskClass,
    LocalTaskSpec,
    QuantConfig,
    analytic_washout_lag2_autocorrelation,
    backfill_cp1_to_cp12_adrs,
    build_randomized_block_design,
    cohens_kappa,
    count_permissible_randomizations,
    detect_local_hardware,
    evaluate_local_lane,
    evaluate_pre_declared_decision_rule,
    evaluate_skillsbench_falsification,
    run_randomization_test,
    validate_scribe_2016,
)
from satella_core.verify import run_all


class EvolutionLocalAndNOf1Tests(unittest.TestCase):
    def test_evolution_gate_class_e_tamper_skillsbench_and_adrs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frozen = root / "evals/scorer.py"
            frozen.parent.mkdir(parents=True)
            frozen.write_text("# frozen\n", encoding="utf-8")

            gate = EvolutionGate(frozen_eval_paths=["evals/scorer.py"], repo_root=root)
            with self.assertRaises(EvalSuiteTamperedError):
                gate.evaluate_promotion(
                    ChangeProposal("p1", ChangeClass.CLASS_A, "sneak", ("evals/scorer.py",), sandbox_passed=True, regression_passed=True, security_passed=True)
                )
            with self.assertRaises(ClassECannotSelfPromoteError):
                gate.evaluate_promotion(
                    ChangeProposal("p2", ChangeClass.CLASS_E, "widen", ("policy.py",), sandbox_passed=True, regression_passed=True, security_passed=True)
                )
            ok = gate.evaluate_promotion(
                ChangeProposal("p3", ChangeClass.CLASS_B, "route", ("router.py",), sandbox_passed=True, regression_passed=True, security_passed=True)
            )
            self.assertTrue(ok.approved)

        self.assertFalse(
            evaluate_skillsbench_falsification(
                no_skills_score=0.60, human_curated_score=0.76, satella_authored_score=0.60
            ).allow_autonomous_skill_authoring
        )
        reg = backfill_cp1_to_cp12_adrs()
        reg.register(ADRRecord("ADR-009", "Tighten cue cap", "accepted", "S5", "Cap at 3", supersedes=("ADR-007",)))
        self.assertEqual(reg.get("ADR-007").status, "superseded")
        self.assertEqual(reg.supersession_chain("ADR-007"), ["ADR-007", "ADR-009"])

    def test_local_feasibility_policy(self) -> None:
        self.assertGreaterEqual(detect_local_hardware().cpu_cores, 1)
        self.assertEqual(
            evaluate_local_lane(
                LocalTaskSpec(LocalTaskClass.CLASSIFICATION, context_tokens=512, label_cardinality=3),
                QuantConfig(model_params_b=3.0, weight_bits=4, activation_bits=16, kv_bits=8),
            ).route,
            "local",
        )
        self.assertEqual(
            evaluate_local_lane(
                LocalTaskSpec(LocalTaskClass.CLASSIFICATION, context_tokens=512),
                QuantConfig(model_params_b=7.0, weight_bits=4, activation_bits=4, kv_bits=8),
            ).route,
            "refuse_quant_collapse",
        )
        pwvm = evaluate_local_lane(
            LocalTaskSpec(LocalTaskClass.JUDGMENT_OR_PWVM, context_tokens=1024, stakes_judgment_bearing=True),
            QuantConfig(model_params_b=7.0, weight_bits=4, activation_bits=16, kv_bits=8),
        )
        self.assertEqual(pwvm.route, "escalate_remote")
        self.assertEqual(pwvm.recommended_weight_bits, 8)

    def test_n_of_1_design_permutation_test_and_cli_verify(self) -> None:
        self.assertEqual(count_permissible_randomizations(1), 6)
        self.assertEqual(count_permissible_randomizations(2), 36)

        # Honesty clause: pilot < target_blocks -> estimation_only
        pilot = build_randomized_block_design("pilot", blocks=6, seed=7, target_blocks=20)
        p_obs = [BlockObservation(i, tuple({"A": 4.0, "B": 6.0, "C": 8.0}[a] for a in blk)) for i, blk in enumerate(pilot.blocks)]
        p_rep = run_randomization_test(pilot, p_obs)
        self.assertTrue(p_rep.estimation_only)
        self.assertIsNone(p_rep.p_one_sided_c_vs_a)

        # Powered test distinguishing supported vs beats_unaided_only
        full = build_randomized_block_design("full", blocks=10, seed=11, target_blocks=10)
        obs = [BlockObservation(i, tuple({"A": 4.0, "B": 5.0, "C": 9.0}[a] for a in blk)) for i, blk in enumerate(full.blocks)]
        rep = run_randomization_test(full, obs, monte_carlo_draws=2000, seed=3)
        verdict = evaluate_pre_declared_decision_rule(
            rep, min_worthwhile_diff=1.0, interrater_kappa=cohens_kappa([1, 2, 1, 2], [1, 2, 1, 2])
        )
        self.assertEqual(verdict.status, "supported")
        self.assertEqual(analytic_washout_lag2_autocorrelation([1.0, None, 2.0, None, 3.0, None, 4.0]), 1.0)
        self.assertFalse(validate_scribe_2016({"stopping_rule": "k=20"})[0])

        # Verify CLI runner
        summary = run_all()
        self.assertTrue(summary["all_ok"], summary)


if __name__ == "__main__":
    unittest.main()
