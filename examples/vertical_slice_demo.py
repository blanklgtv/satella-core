"""Crash-resumable vertical slice demo with B0 confinement, B1 spans, B5 invariants, and A5 provenance."""
from __future__ import annotations

import tempfile
from pathlib import Path

from satella_core import (
    PreAdviceLog,
    ProvenanceGraph,
    SliceContract,
    SourceDocument,
    VerticalSliceRunner,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        drafts = root / "approved_drafts"
        checkpoints = root / "checkpoints"
        pg = ProvenanceGraph(root / "prov.db")
        pa = PreAdviceLog()
        try:
            contract = SliceContract(
                slice_id="demo-vertical-slice",
                authorized_dir=drafts,
                output_filename="report_draft.md",
                min_facts=3,
                draft_only=True,
            )
            sources = [
                SourceDocument("src:alpha", "Batch 1 yield: 14.5%. Batch 2 yield: 16.5%."),
                SourceDocument("src:beta", "Batch 3 yield: 17.0%."),
            ]
            extractions = [
                {"label": "batch_1", "source_id": "src:alpha", "substring": "14.5%", "value": 14.5},
                {"label": "batch_2", "source_id": "src:alpha", "substring": "16.5%", "value": 16.5},
                {"label": "batch_3", "source_id": "src:beta", "substring": "17.0%", "value": 17.0},
            ]
            runner = VerticalSliceRunner(checkpoints)

            # Simulate crash after collect
            try:
                runner.run(contract, sources=sources, extractions=extractions, stop_after_step="collect")
            except InterruptedError:
                print("[slice] simulated crash after 'collect' checkpoint")

            # Resume cleanly with zero duplicate files
            card = runner.run(
                contract,
                sources=sources,
                extractions=extractions,
                provenance_graph=pg,
                pre_advice_log=pa,
                user_pre_answer="15.5",
                user_pre_confidence=75,
            )
            print(
                f"[slice] resumed_from={card.resumed_from_step} count={card.count} "
                f"mean={card.mean} verified={card.postcondition_verified}"
            )
            closure = pg.deletion_closure(["src:alpha"])
            print(f"[provenance] deletion closure of src:alpha -> {closure.closure_ids}")
            print(f"[drafts] files on disk -> {[p.name for p in drafts.iterdir()]}")
        finally:
            pg.close()


if __name__ == "__main__":
    main()
