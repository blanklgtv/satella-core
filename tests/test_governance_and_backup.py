"""Tests for authority, delegation/PWVM, provenance deletion closure, and verified SQLite backups."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from satella_core import (
    ActorKind,
    AuthorityTier,
    CommitGate,
    CommitStatus,
    DelegationAction,
    DelegationBroker,
    Effect,
    PredictedReactionCannotAuthorizeError,
    ProvenanceGraph,
    PWVMKind,
    PWVMStore,
    StateChangeProposal,
    audit_deletion_propagation,
    create_sqlite_backup,
    restore_and_verify_sqlite_backup,
)


class GovernanceAndBackupTests(unittest.TestCase):
    def test_commit_gate_enforces_auth_tiers(self) -> None:
        gate = CommitGate()
        # Model cannot directly commit AUTH-3 without human approval
        p_model = StateChangeProposal(
            proposal_id="p1",
            target_store="memory",
            authority_tier=AuthorityTier.AUTH_3,
            operation="upsert",
            payload={"fact": "example"},
            origin_actor=ActorKind.MODEL,
            origin_provenance="model:turn-1",
        )
        d_model = gate.evaluate(p_model)
        self.assertEqual(d_model.status, CommitStatus.DEFERRED_FOR_HUMAN)

        # Human can commit AUTH-3
        p_human = StateChangeProposal(
            proposal_id="p2",
            target_store="memory",
            authority_tier=AuthorityTier.AUTH_3,
            operation="upsert",
            payload={"fact": "example"},
            origin_actor=ActorKind.HUMAN,
            origin_provenance="human:confirm",
            approved_by_human=True,
        )
        d_human = gate.evaluate(p_human)
        self.assertEqual(d_human.status, CommitStatus.ACCEPTED)

    def test_pwvm_and_delegation_broker_refuse_predicted_reaction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pwvm = PWVMStore(Path(td) / "pwvm.db")
            try:
                val = pwvm.record(
                    kind=PWVMKind.VALUE,
                    statement="Keep local drafts unshared.",
                    confidence=0.95,
                    provenance="human:explicit",
                    record_id="v1",
                )
                val2 = pwvm.record(
                    kind=PWVMKind.VALUE,
                    statement="Keep local drafts and summaries unshared.",
                    confidence=0.98,
                    provenance="human:revision",
                    record_id="v1",
                    reason="expanded scope",
                )
                self.assertEqual(val.revision, 1)
                self.assertEqual(val2.revision, 2)
                self.assertEqual(len(pwvm.history("v1")), 2)

                pred = pwvm.record(
                    kind=PWVMKind.PREDICTED_REACTION,
                    statement="User likely approves sending.",
                    confidence=0.99,
                    provenance="model:guess",
                )
                broker = DelegationBroker()

                with self.assertRaises(PredictedReactionCannotAuthorizeError):
                    broker.issue_grant(
                        allowed_tools=frozenset({"send"}),
                        allowed_targets=frozenset({"ext"}),
                        max_effect=Effect.IRREVERSIBLE,
                        expires_at=9999.0,
                        basis_record=pred,
                    )

                # Confidence alone grants zero authority
                no_grant = broker.evaluate_action(
                    tool="write",
                    target="draft.md",
                    effect=Effect.REVERSIBLE,
                    model_confidence=0.9999,
                    can_prepare_draft=True,
                    now=10.0,
                )
                self.assertEqual(no_grant.action, DelegationAction.PREPARE)
                self.assertFalse(no_grant.allowed_to_execute)

                grant = broker.issue_grant(
                    allowed_tools=frozenset({"write"}),
                    allowed_targets=frozenset({"draft.md"}),
                    max_effect=Effect.REVERSIBLE,
                    expires_at=500.0,
                    basis_record=val2,
                )
                ok = broker.evaluate_action(
                    tool="write", target="draft.md", effect=Effect.REVERSIBLE, grant_id=grant.grant_id, now=20.0
                )
                self.assertEqual(ok.action, DelegationAction.ACT)
                self.assertTrue(ok.allowed_to_execute)

                broker.revoke(grant.grant_id)
                rev = broker.evaluate_action(
                    tool="write", target="draft.md", effect=Effect.REVERSIBLE, grant_id=grant.grant_id, now=21.0
                )
                self.assertEqual(rev.action, DelegationAction.ABSTAIN)
                self.assertFalse(rev.allowed_to_execute)
            finally:
                pwvm.close()

    def test_provenance_graph_closure_and_audited_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pg = ProvenanceGraph(Path(td) / "prov.db")
            try:
                pg.add_edge("src:1", "chunk:1", store="chunks")
                pg.add_edge("chunk:1", "summary:1", store="summaries")
                pg.record_revision("chunk:1", store="chunks", content_sha256="aaa", origin_actor="human")

                store_data = {"src:1": "token_xyz", "chunk:1": "token_xyz", "summary:1": "token_xyz", "keep:1": "hello"}

                def _delete_and_rebuild(ids: tuple[str, ...]) -> None:
                    for rid in ids:
                        store_data.pop(rid, None)

                report = audit_deletion_propagation(
                    pg,
                    root_record_ids=("src:1",),
                    delete_and_rebuild_fn=_delete_and_rebuild,
                    probe_query_fn=lambda q: sum(1 for v in store_data.values() if q in v),
                    probe_queries=("token_xyz",),
                )
                self.assertTrue(report.zero_residue)
                self.assertEqual(report.truthful_claim, "deletion_with_audited_propagation")
                self.assertIn("summary:1", report.tombstoned_ids)
                self.assertIn("keep:1", store_data)
            finally:
                pg.close()

    def test_sqlite_online_backup_and_tamper_refusing_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "app.db"
            bak = root / "backups" / "app.bak.db"
            man_file = root / "backups" / "app.bak.json"
            restored = root / "restored" / "app.db"

            con = sqlite3.connect(str(src))
            try:
                con.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, val TEXT)")
                con.execute("INSERT INTO records (val) VALUES ('one'), ('two')")
                con.commit()
            finally:
                con.close()

            manifest = create_sqlite_backup(src, bak, manifest_path=man_file)
            self.assertTrue(manifest.integrity_ok)
            self.assertEqual(manifest.table_counts["records"], 2)
            self.assertEqual(list(bak.parent.glob("*.tmp")), [])

            rep = restore_and_verify_sqlite_backup(bak, restored, manifest)
            self.assertTrue(rep["restored"])
            self.assertEqual(rep["table_counts"]["records"], 2)

            # Tamper 1 byte -> must refuse before creating destination
            buf = bytearray(bak.read_bytes())
            buf[-1] ^= 0xFF
            bak.write_bytes(bytes(buf))
            never_created = root / "should_not_exist.db"
            with self.assertRaises(ValueError):
                restore_and_verify_sqlite_backup(bak, never_created, manifest)
            self.assertFalse(never_created.exists())


if __name__ == "__main__":
    unittest.main()
