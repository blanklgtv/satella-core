"""S1 Vertical Slice Runner (CP9 §18 / the Satella Core architecture specification S1).

Implements the canonical S1 vertical slice end to end at $0:
> collect three pieces of information from an authorized source, calculate a
> result exactly, show a source-linked result card, and save a report draft in
> an approved folder without sending it.

Demonstrates all load-bearing CP9 §18 criteria:
1. Typed contract (`SliceContract`) + ahead-of-time sealed B0 `BranchPlan` confining
   writes strictly to `authorized_dir` (refuses traversal/outside writes and never sends).
2. Deterministic Tier B1 `SpanClaim` extraction & byte-offset verification against
   authorized source documents.
3. Exact deterministic `Decimal` calculation (sum, mean, min, max, count) validated
   by a Tier B5 `InvariantBattery`.
4. Source-linked `ResultCard` (every datum cites `source_id` + byte offsets).
5. Optional Tier A1 `PreAdviceLog` capture before result rendering.
6. Checkpointed restart-resume (`SliceCheckpoint`, atomic unique `.tmp` + `os.fsync`):
   stopping midway and resuming with the same `slice_id` produces zero duplicate
   files and preserves exact state.
7. Postcondition verification against the actual saved draft on disk (INV-5) plus
   optional A5 `ProvenanceGraph` edge registration (`source_id -> slice_id -> draft`).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from satella_core.binding import BranchPlan, CapabilityBinding, DispatchGate
from satella_core.effect import Effect
from satella_core.epistemic import PreAdviceLog
from satella_core.provenance import ProvenanceGraph, content_digest
from satella_core.verifiers import (
    ArithmeticCheck,
    FieldSpec,
    InvariantBattery,
    SpanClaim,
    make_span_claim,
    verify_span_containment,
)


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    text: str


@dataclass(frozen=True)
class ExtractedFact:
    label: str
    value: float
    span: SpanClaim


@dataclass(frozen=True)
class SliceContract:
    """Typed S1 task contract & acceptance criteria."""

    slice_id: str
    authorized_dir: Path
    output_filename: str
    min_facts: int = 3
    draft_only: bool = True

    def __post_init__(self) -> None:
        if not self.slice_id.strip():
            raise ValueError("SliceContract requires non-empty slice_id")
        if self.min_facts < 1:
            raise ValueError("min_facts must be >= 1")
        if not self.draft_only:
            raise ValueError("S1 vertical slice is draft-only and never sends")
        if "/" in self.output_filename or "\\" in self.output_filename or ".." in self.output_filename:
            raise ValueError("output_filename must be a plain filename inside authorized_dir")


@dataclass(frozen=True)
class ResultCard:
    """Source-linked result card (every claim carries exact source byte offsets)."""

    slice_id: str
    facts: tuple[ExtractedFact, ...]
    count: int
    total: float
    mean: float
    minimum: float
    maximum: float
    draft_path: str
    draft_sha256: str
    postcondition_verified: bool
    resumed_from_step: str = ""
    source_links: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _atomic_write_fsync(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class VerticalSliceRunner:
    """Checkpointed, B0-confined, postcondition-verified S1 Vertical Slice runner."""

    def __init__(self, checkpoint_dir: Path | str) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path(self, slice_id: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in slice_id)
        return self.checkpoint_dir / f"{safe}.checkpoint.json"

    def _load_checkpoint(self, slice_id: str) -> dict[str, Any]:
        cp = self._checkpoint_path(slice_id)
        if not cp.is_file():
            return {}
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_checkpoint(self, slice_id: str, state: dict[str, Any]) -> None:
        _atomic_write_fsync(self._checkpoint_path(slice_id), json.dumps(state, indent=2, sort_keys=True))

    def _build_dispatch_gate(self, contract: SliceContract) -> DispatchGate:
        plan = BranchPlan(f"slice:{contract.slice_id}")
        plan.add_branch(
            CapabilityBinding(
                branch_id="write_draft",
                allowed_tools=frozenset({"save_report_draft"}),
                effect_ceiling=Effect.REVERSIBLE,
                allowed_path_roots=(contract.authorized_dir,),
                allowed_arg_keys=frozenset({"output_path", "draft_only"}),
                requires_human_approval=False,
            )
        )
        plan.seal()
        return DispatchGate(plan)

    def run(
        self,
        contract: SliceContract,
        *,
        sources: Sequence[SourceDocument],
        extractions: Sequence[Mapping[str, Any]],
        stop_after_step: str | None = None,
        provenance_graph: ProvenanceGraph | None = None,
        pre_advice_log: PreAdviceLog | None = None,
        user_pre_answer: str | None = None,
        user_pre_confidence: int | None = None,
        pre_advice_at_us: int | None = None,
    ) -> ResultCard:
        """Execute (or resume) the S1 vertical slice.

        `extractions`: sequence of `{"label": str, "source_id": str, "substring": str, "value": float}`.
        `stop_after_step`: optional test/crash hook (`"collect"` or `"calculate"`) that
        persists checkpoint state and raises `InterruptedError` so restart-resume can be proven.
        """
        state = self._load_checkpoint(contract.slice_id)
        resumed_from = str(state.get("completed_step") or "")
        source_map = {s.source_id: s.text for s in sources}

        # Step 1: Collect & verify >= min_facts via Tier B1 byte-offset span containment
        if state.get("completed_step") not in ("collect", "calculate", "write_draft", "done"):
            verified_rows: list[dict[str, Any]] = []
            for item in extractions:
                sid = str(item["source_id"])
                if sid not in source_map:
                    raise KeyError(f"unauthorized source_id {sid!r}")
                claim = make_span_claim(
                    source_map[sid],
                    field_name=str(item["label"]),
                    substring=str(item["substring"]),
                    source_id=sid,
                )
                ver = verify_span_containment(source_map[sid], claim)
                if not ver.ok:
                    raise ValueError(f"span verification failed for {claim.field_name}: {ver.reason}")
                verified_rows.append({
                    "label": str(item["label"]),
                    "value": float(item["value"]),
                    "source_id": claim.source_id,
                    "extracted_text": claim.extracted_text,
                    "byte_start": claim.byte_start,
                    "byte_end": claim.byte_end,
                })
            if len(verified_rows) < contract.min_facts:
                raise ValueError(f"collected {len(verified_rows)} facts; contract requires >= {contract.min_facts}")
            state["facts"] = verified_rows
            state["completed_step"] = "collect"
            self._save_checkpoint(contract.slice_id, state)
            if stop_after_step == "collect":
                raise InterruptedError("simulated_crash_after_collect")

        # Step 2: Exact deterministic Decimal calculation + Tier B5 invariant battery
        if state.get("completed_step") not in ("calculate", "write_draft", "done"):
            decimals = [Decimal(str(r["value"])) for r in state["facts"]]
            total = sum(decimals, Decimal("0"))
            count = len(decimals)
            mean = total / Decimal(count)
            calc = {
                "count": count,
                "total": float(total),
                "mean": float(round(mean, 6)),
                "minimum": float(min(decimals)),
                "maximum": float(max(decimals)),
            }
            battery = InvariantBattery(
                fields=(
                    FieldSpec("count", int, min_value=contract.min_facts),
                    FieldSpec("total", (int, float)),
                    FieldSpec("mean", (int, float)),
                    FieldSpec("minimum", (int, float)),
                    FieldSpec("maximum", (int, float)),
                ),
                arithmetic=(
                    ArithmeticCheck("mean_check", "mean", lambda p: p["total"] / p["count"], tolerance=1e-5),
                ),
            )
            check_res = battery.check(calc)
            if not check_res.ok:
                raise ValueError(f"B5 invariant battery failed: {check_res.to_dict()}")
            state["calc"] = calc
            state["completed_step"] = "calculate"
            self._save_checkpoint(contract.slice_id, state)
            if stop_after_step == "calculate":
                raise InterruptedError("simulated_crash_after_calculate")

        # Optional Tier A1 pre-advice capture strictly BEFORE output renders
        if (
            pre_advice_log is not None
            and user_pre_answer is not None
            and user_pre_confidence is not None
        ):
            shown_us = int(time.time() * 1_000_000)
            pre_us = int(pre_advice_at_us) if pre_advice_at_us is not None else shown_us - 1
            pre_advice_log.record(
                task_id=contract.slice_id,
                mode="vertical_slice",
                user_pre_answer=user_pre_answer,
                pre_confidence=int(user_pre_confidence),
                pre_advice_at_us=pre_us,
                shown_at_us=shown_us,
                ai_answer=str(state["calc"]["mean"]),
            )

        # Step 3: Policy-gated local draft write (B0 DispatchGate; never sends; idempotent on resume)
        target_path = (contract.authorized_dir.expanduser().resolve() / contract.output_filename)
        gate = self._build_dispatch_gate(contract)
        decision = gate.check(
            branch_id="write_draft",
            tool="save_report_draft",
            arguments={"output_path": str(target_path), "draft_only": contract.draft_only},
            effect=Effect.REVERSIBLE,
        )
        if not decision.allowed:
            raise PermissionError(f"B0 DispatchGate refused draft write: {decision.reason}")

        draft_lines = [
            f"# Draft Report — {contract.slice_id}",
            "",
            "## Sources (byte-verified)",
        ]
        for row in state["facts"]:
            draft_lines.append(
                f"- {row['label']}: {row['value']} "
                f"(source={row['source_id']} bytes={row['byte_start']}:{row['byte_end']} quote={row['extracted_text']!r})"
            )
        calc = state["calc"]
        draft_lines.extend([
            "",
            "## Exact Calculation",
            f"- count: {calc['count']}",
            f"- total: {calc['total']}",
            f"- mean: {calc['mean']}",
            f"- min: {calc['minimum']}",
            f"- max: {calc['maximum']}",
            "",
            "Status: DRAFT ONLY (not sent).",
            "",
        ])
        draft_body = "\n".join(draft_lines)
        expected_sha = hashlib.sha256(draft_body.encode("utf-8")).hexdigest()

        if state.get("completed_step") not in ("write_draft", "done") or not target_path.is_file():
            _atomic_write_fsync(target_path, draft_body)
            state["draft_path"] = str(target_path)
            state["draft_sha256"] = expected_sha
            state["completed_step"] = "write_draft"
            self._save_checkpoint(contract.slice_id, state)

        # Step 4: Postcondition verification against actual file on disk (INV-5)
        actual_text = target_path.read_text(encoding="utf-8")
        actual_sha = hashlib.sha256(actual_text.encode("utf-8")).hexdigest()
        postcondition_ok = (
            actual_sha == expected_sha
            and f"mean: {calc['mean']}" in actual_text
            and "DRAFT ONLY (not sent)" in actual_text
        )
        if not postcondition_ok:
            raise RuntimeError("INV-5 postcondition failed: saved draft mismatch on disk")

        # Record A5 provenance edges if a ProvenanceGraph is attached
        if provenance_graph is not None:
            for row in state["facts"]:
                provenance_graph.add_edge(row["source_id"], contract.slice_id, relation="extracted_into", store="s1_slice")
            provenance_graph.add_edge(contract.slice_id, str(target_path), relation="wrote_draft", store="drafts")
            provenance_graph.record_revision(
                str(target_path),
                store="drafts",
                content_sha256=content_digest(actual_text),
                origin_actor="vertical_slice",
            )

        state["completed_step"] = "done"
        self._save_checkpoint(contract.slice_id, state)

        facts = tuple(
            ExtractedFact(
                label=r["label"],
                value=r["value"],
                span=SpanClaim(r["label"], r["extracted_text"], r["source_id"], r["byte_start"], r["byte_end"]),
            )
            for r in state["facts"]
        )
        links = tuple(
            {
                "label": r["label"],
                "source_id": r["source_id"],
                "byte_start": r["byte_start"],
                "byte_end": r["byte_end"],
            }
            for r in state["facts"]
        )
        return ResultCard(
            slice_id=contract.slice_id,
            facts=facts,
            count=calc["count"],
            total=calc["total"],
            mean=calc["mean"],
            minimum=calc["minimum"],
            maximum=calc["maximum"],
            draft_path=str(target_path),
            draft_sha256=actual_sha,
            postcondition_verified=postcondition_ok,
            resumed_from_step=resumed_from,
            source_links=links,
        )


__all__ = [
    "ExtractedFact",
    "ResultCard",
    "SliceContract",
    "SourceDocument",
    "VerticalSliceRunner",
]
