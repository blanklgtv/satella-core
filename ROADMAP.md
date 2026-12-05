# Open-Source Extraction Roadmap

Most of the Satella system currently lives in private host repositories (`brain`, `chat-client`, and `training-of-the-brain`) while personal data, local desktop workflows, and private fixtures remain decoupled from reusable library code.

Rather than publishing private git history, subsystems are audited and extracted into clean-room MIT packages in stages:

## Stage 1 — Published (`v0.1.0`, current)
- **`satella-core` (this repository):** 20 zero-dependency Python 3.11+ stdlib modules (19 core library modules + the `satella-core-verify` CLI) covering authority (`AUTH-0..4`), CP12 `PWVMStore`/`DelegationBroker`, ahead-of-time `CapabilityBinding` & crash-resumable `VerticalSliceRunner`, 6-surface adversarial defense & resilience primitives, SQLite WAL `ProvenanceGraph` & verified online backup/restore, `AdaptiveConformalGate` + D1/D2 metrics, CP10 7-leak `ResourceBudgetGovernor`, local-lane quantization/cardinality policy, `OverlayCue` + Semizer & Rosenholtz (2025) cue budget, bilingual deterministic `allocate_role()`, `EvolutionGate` + `ADRRegister`, and the N-of-1 SCED permutation + SCRIBE-2016 engine.
- Green GitHub Actions CI across Python 3.11, 3.12, and 3.13 with automated zero-dependency and zero-leak self-guards.

## Stage 2 — Next Public Extractions (In Progress in Private Host Repos)
1. **PyPI Publication & Full API Docs (`v0.2.0`):** publish `satella-core` to PyPI, add Sphinx/MkDocs reference documentation, property-based tests, and reproducible N-of-1 evaluation notebooks.
2. **Spend-Lease & Circuit-Breaker Package:** clean-room extraction of the file-backed CPU-side spend-lease, daily/monthly meter, and endpoint breaker layer for metered serverless GPUs.
3. **Model-Independence Substrate Pool & Shadow Router:** extract `SubstrateContract`, hot-swap `ProviderRegistry` with automatic rollback, and deterministic-first `SubstrateRouter` (including offline shadow-mode comparison).
4. **Bounded Level-3 Task-DAG Executor:** extract `CancelToken`, acyclic `TaskGraph`, and `ParallelSSMExecutor` with narrowed child envelopes reconciled through an optimistic-version blackboard.
5. **Privacy-Tiered Local Retrieval & FTS5 Index:** extract the accent-folded SQLite FTS5 BM25 + inverted-posting episodic retrieval module with fail-closed privacy tier exclusions.

## Stage 3 — Reference Local-First Host App (Post-Audit)
- Open-source a sanitized, personal-data-free reference template of the local desktop/web client and HUD once every personal fixture and host-specific secret boundary is decoupled.
