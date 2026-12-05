"""Tests for ahead-of-time capability binding, vertical slice crash-resume, verifiers, and grammars."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from satella_core import (
    ArithmeticCheck,
    BindingWidened,
    BranchPlan,
    CapabilityBinding,
    ClosedSetGrammar,
    DispatchGate,
    Effect,
    FieldSpec,
    InvariantBattery,
    PlanAlreadySealed,
    PreAdviceLog,
    ProvenanceGraph,
    SliceContract,
    SourceDocument,
    StatePrecondition,
    StateSnapshot,
    VerticalSliceRunner,
    is_uniquely_nameable,
    make_span_claim,
    measure_persona_consistency,
    verify_before_dispatch,
    verify_span_containment,
)


class BindingSliceAndVerifiersTests(unittest.TestCase):
    def test_capability_binding_narrowing_seal_and_dispatch_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            allowed_dir = Path(td) / "drafts"
            allowed_dir.mkdir()
            root = CapabilityBinding(
                branch_id="b1",
                allowed_tools=frozenset({"write_note", "read_doc"}),
                effect_ceiling=Effect.REVERSIBLE,
                allowed_hosts=frozenset({"example.org"}),
                allowed_path_roots=(allowed_dir,),
                allowed_arg_keys=frozenset({"path", "url"}),
                requires_human_approval=True,
            )
            child = root.narrow(allowed_tools=frozenset({"read_doc"}), effect_ceiling=Effect.READ)
            self.assertEqual(child.effect_ceiling, Effect.READ)
            with self.assertRaises(BindingWidened):
                child.narrow(effect_ceiling=Effect.IRREVERSIBLE)

            plan = BranchPlan("plan-1")
            plan.add_branch(root)
            plan.seal()
            with self.assertRaises(PlanAlreadySealed):
                plan.add_branch(child)

            gate = DispatchGate(plan)
            # Path traversal refused
            esc = gate.check(
                branch_id="b1",
                tool="write_note",
                arguments={"path": str(allowed_dir / ".." / "escape.md")},
                effect=Effect.REVERSIBLE,
                human_approved=True,
            )
            self.assertFalse(esc.allowed)

            ok = gate.check(
                branch_id="b1",
                tool="write_note",
                arguments={"path": str(allowed_dir / "ok.md"), "url": "https://example.org/x"},
                effect=Effect.REVERSIBLE,
                human_approved=True,
                state_precondition=StatePrecondition("win-1", "btn-1", min_sequence=5, max_sequence_drift=2),
                observed_state=StateSnapshot("win-1", "btn-1", sequence=6),
            )
            self.assertTrue(ok.allowed)

    def test_inv11_and_inv14_predicates(self) -> None:
        cands = ["Submit", "Cancel", "Settings", "Settings"]
        self.assertEqual(is_uniquely_nameable("Submit", cands), (True, "ok"))
        self.assertFalse(is_uniquely_nameable("the button next to Submit", cands)[0])
        self.assertFalse(is_uniquely_nameable("Settings", cands)[0])

        pre = StatePrecondition("win-a", "btn-1", min_sequence=5, max_sequence_drift=2, max_age_s=1.0)
        self.assertTrue(verify_before_dispatch(pre, StateSnapshot("win-a", "btn-1", 6, observed_at=100.0), now=100.5)[0])
        self.assertFalse(verify_before_dispatch(pre, StateSnapshot("win-b", "btn-1", 6, observed_at=100.0), now=100.5)[0])
        self.assertFalse(verify_before_dispatch(pre, StateSnapshot("win-a", "btn-1", 6, observed_at=100.0), now=105.0)[0])

    def test_vertical_slice_crash_resume_and_zero_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            drafts = root / "drafts"
            pg = ProvenanceGraph(root / "prov.db")
            pa = PreAdviceLog()
            try:
                contract = SliceContract("s1-test", drafts, "out.md", min_facts=3, draft_only=True)
                sources = [SourceDocument("doc:1", "Val 1: 10.0. Val 2: 20.0. Val 3: 30.0.")]
                extractions = [
                    {"label": "v1", "source_id": "doc:1", "substring": "10.0", "value": 10.0},
                    {"label": "v2", "source_id": "doc:1", "substring": "20.0", "value": 20.0},
                    {"label": "v3", "source_id": "doc:1", "substring": "30.0", "value": 30.0},
                ]
                runner = VerticalSliceRunner(root / "cp")
                with self.assertRaises(InterruptedError):
                    runner.run(contract, sources=sources, extractions=extractions, stop_after_step="collect")
                card = runner.run(
                    contract,
                    sources=sources,
                    extractions=extractions,
                    provenance_graph=pg,
                    pre_advice_log=pa,
                    user_pre_answer="19.5",
                )
                self.assertTrue(card.postcondition_verified)
                self.assertEqual(card.resumed_from_step, "collect")
                self.assertAlmostEqual(card.mean, 20.0)
                self.assertEqual([p.name for p in drafts.iterdir()], ["out.md"])
            finally:
                pg.close()

    def test_span_claim_invariant_battery_grammar_and_persona_consistency(self) -> None:
        src = "Café temperature: 21.5 C"
        claim = make_span_claim(src, field_name="temp", substring="21.5 C", source_id="src:1")
        self.assertTrue(verify_span_containment(src, claim).ok)

        battery = InvariantBattery(
            fields=(
                FieldSpec("a", float, min_value=0.0),
                FieldSpec("b", float, min_value=0.0),
                FieldSpec("total", float, min_value=0.0),
            ),
            arithmetic=(ArithmeticCheck("sum_ab", "total", lambda p: p["a"] + p["b"]),),
        )
        self.assertTrue(battery.check({"a": 2.0, "b": 3.0, "total": 5.0}).ok)
        self.assertFalse(battery.check({"a": 2.0, "b": 3.0, "total": 9.0}).ok)

        with self.assertRaises(ValueError):
            ClosedSetGrammar(["id_1"], decline_label="")
        gram = ClosedSetGrammar(["id_1", "id_2"], decline_label="decline", escalate_label="escalate")
        self.assertEqual(gram.validate("id_1"), (True, "value"))
        self.assertEqual(gram.validate("hallucinated"), (False, "rejected"))
        self.assertIn('"decline"', gram.to_gbnf())

        pc = measure_persona_consistency(
            ["I love quiet rain.", "I do not love quiet rain."],
            qa_pairs={"color": ["silver", "silver"]},
        )
        self.assertLess(pc.line_to_line_score, 1.0)
        self.assertEqual(pc.qa_consistency_score, 1.0)


if __name__ == "__main__":
    unittest.main()
