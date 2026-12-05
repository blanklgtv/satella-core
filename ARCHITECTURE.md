# Architecture Overview

`satella-core` implements a **model-independent, deterministic governance kernel** for local-first AI agents. Its central design rule is strict separation between:

1. **Core Authority & Continuity (owned by local deterministic code):** identity policy, authority tiers (`AUTH-0..4`), durable state commit gating, provenance/deletion closure, delegation grants, and verified backup/restore.
2. **Replaceable Computational Substrates (swappable local or remote models):** advisory engines that generate candidate plans, classifications, or text—never direct writers to durable state or authority.

## Core Invariants Enforced in Code

| Invariant | Module | Enforcement Mechanism |
|---|---|---|
| **Models propose; humans commit durable state** | `authority.py` | `CommitGate.evaluate()` defers model-originated `AUTH-3`/`AUTH-4` writes (`DEFERRED_FOR_HUMAN`) until explicit human approval. |
| **Untrusted input never grants authority** | `adversarial.py`, `binding.py` | `SanitizationReport.can_grant_authority` is pinned `False` at construction; `BranchPlan` seals capabilities ahead of capture. |
| **Capabilities only narrow downward** | `binding.py` | `CapabilityBinding.narrow()` enforces monotonic attenuation across tools, hosts, filesystem roots, arg keys, and `Effect` ceilings (`BindingWidened` on any expansion). |
| **Predicted user reaction is never consent** | `delegation.py` | `DelegationBroker` raises `PredictedReactionCannotAuthorizeError` if any grant or action references `PWVMKind.PREDICTED_REACTION`, and ignores `model_confidence`. |
| **Success claims require verified postconditions** | `vertical_slice.py`, `backup.py` | `VerticalSliceRunner` re-reads saved drafts on disk; `restore_and_verify_sqlite_backup()` verifies SHA-256, `PRAGMA integrity_check`, and exact table row counts before atomic swap. |
| **Conformal thresholds are not probabilities** | `calibration.py` | `GateDecision.is_probability` is pinned `False`; ACI updates per-route `alpha_t` online across provider swaps. |
| **Budget governance sits outside retries** | `budget_governor.py` | `ResourceBudgetGovernor` detects all 7 bill-leak failure modes (crash loop, retry amplification, tool loop, idle warm worker, stale resend, background poller, context explosion) before dispatch. |
| **No self-promotion of security/eval rules** | `evolution.py` | `EvolutionGate` refuses any `ChangeClass.CLASS_E` self-promotion and SHA-256 hashes frozen evaluation files against optimizer tampering. |
| **Honest deletion & honest N-of-1 inference** | `provenance.py`, `n_of_1.py` | Deletion audits claim `"deletion_with_audited_propagation"` with rebuild-from-source rather than unverified weight unlearning; N-of-1 refuses hypothesis tests below 20 permissible randomizations or target block power. |
