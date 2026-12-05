"""GAP 3 Local-Lane Hardware Profile & Quantization/Cardinality Policy (Li et al. 2024; Lepagnol et al. 2024).

Implements the measured local-inference constraints established in
local inference and overlay attention research Part 1:

- **Hardware specification capture:** records local CPU cores, RAM MB, platform,
  and optional GPU VRAM MB cleanly without shelling out or spending money.
- **Li et al. (ICML 2024, arXiv:2402.18158v2) quantization rules:**
  - Refuses collapse regimes (`W4A4`, `W2`).
  - Enforces `>= W8` for judgment-bearing / PWVM / values-sensitive tasks on
    small models (`< 13B`) — contradicting the naive "small + Q4" instinct.
  - Refuses `KV4` at long contexts (`>= 8,192` tokens, where KV4 drops −20.80 pp
    on LongEval), requiring `KV8` or remote escalation.
- **Lepagnol et al. (LREC-COLING 2024, arXiv:2404.11122) label-cardinality gate:**
  - Routes crisp low-cardinality classification (`<= 4` labels, short context)
    to the local lane; escalates high cardinality (`> 6` labels) or open-ended
    generation.
  - Marks `ui_element_matching` as `unverified_local_evidence` until measured on
    Satella's own fixtures.
- **Dutta et al. (NeurIPS 2024, arXiv:2407.09141) flip-parity flag:**
  - Any precision change sets `require_fixture_parity_check = True` because
    benchmark parity does not imply behavioral parity.

Stdlib-only, deterministic, $0.
"""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class LocalTaskClass(str, Enum):
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    STRUCTURED_OUTPUT = "structured_output"
    SHORT_SUMMARIZATION = "short_summarization"
    UI_ELEMENT_MATCHING = "ui_element_matching"
    OPEN_ENDED_GENERATION = "open_ended_generation"
    JUDGMENT_OR_PWVM = "judgment_or_pwvm"


@dataclass(frozen=True)
class HardwareProfile:
    cpu_cores: int
    total_ram_mb: int
    gpu_vram_mb: int
    os_name: str
    arch: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_cores": self.cpu_cores,
            "total_ram_mb": self.total_ram_mb,
            "gpu_vram_mb": self.gpu_vram_mb,
            "os_name": self.os_name,
            "arch": self.arch,
        }


def detect_local_hardware(*, gpu_vram_mb: int = 0) -> HardwareProfile:
    """Capture local machine CPU/RAM spec without spawning subprocesses ($0)."""
    cores = os.cpu_count() or 1
    ram_mb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        ram_mb = int(parts[1]) // 1024
                    break
        except OSError:
            ram_mb = 0
    return HardwareProfile(
        cpu_cores=cores,
        total_ram_mb=ram_mb,
        gpu_vram_mb=max(0, int(gpu_vram_mb)),
        os_name=platform.system(),
        arch=platform.machine(),
    )


@dataclass(frozen=True)
class QuantConfig:
    model_params_b: float
    weight_bits: int = 4
    activation_bits: int = 16
    kv_bits: int = 8


@dataclass(frozen=True)
class LocalTaskSpec:
    task_class: LocalTaskClass
    context_tokens: int
    label_cardinality: int = 2
    stakes_judgment_bearing: bool = False
    precision_changed: bool = False


@dataclass(frozen=True)
class LocalFeasibilityVerdict:
    route: str  # "local" | "escalate_remote" | "refuse_quant_collapse"
    recommended_weight_bits: int
    recommended_kv_bits: int
    require_fixture_parity_check: bool
    unverified_local_evidence: bool
    reasons: tuple[str, ...]


def evaluate_local_lane(
    task: LocalTaskSpec,
    quant: QuantConfig,
    *,
    hardware: HardwareProfile | None = None,
) -> LocalFeasibilityVerdict:
    """Decide whether a task may safely run in the local lane per GAP 3 findings."""
    _ = hardware
    reasons: list[str] = []
    rec_w = quant.weight_bits
    rec_kv = quant.kv_bits
    unverified = task.task_class == LocalTaskClass.UI_ELEMENT_MATCHING

    # 1. Li et al. (ICML 2024): hard collapse regimes
    if quant.weight_bits <= 2:
        return LocalFeasibilityVerdict(
            route="refuse_quant_collapse",
            recommended_weight_bits=8,
            recommended_kv_bits=8,
            require_fixture_parity_check=True,
            unverified_local_evidence=unverified,
            reasons=("W2 weight quantization causes catastrophic collapse (Li et al. ICML 2024)",),
        )
    if quant.weight_bits <= 4 and quant.activation_bits <= 4:
        return LocalFeasibilityVerdict(
            route="refuse_quant_collapse",
            recommended_weight_bits=8,
            recommended_kv_bits=8,
            require_fixture_parity_check=True,
            unverified_local_evidence=unverified,
            reasons=("W4A4 causes activation-kurtosis collapse (Li et al. ICML 2024)",),
        )

    # 2. Small + judgment/PWVM -> budget Q8, not Q4
    if (
        task.stakes_judgment_bearing
        or task.task_class == LocalTaskClass.JUDGMENT_OR_PWVM
    ) and quant.model_params_b < 13.0 and quant.weight_bits < 8:
        rec_w = 8
        reasons.append(
            f"judgment/PWVM task on {quant.model_params_b}B model requires >=W8, not W{quant.weight_bits} (Li et al. 2024)"
        )

    # 3. KV4 degrades severely at long context (-20.80 pp at 16K)
    if task.context_tokens >= 8192 and quant.kv_bits <= 4:
        rec_kv = 8
        reasons.append(
            f"context_tokens={task.context_tokens} >= 8192 with KV4 risks severe LongEval drop; require KV8 or remote"
        )

    # 4. Lepagnol et al. (2024): label cardinality & task-class escalation
    if task.task_class == LocalTaskClass.OPEN_ENDED_GENERATION:
        reasons.append("open-ended generation routes to primary/remote substrate")
    if task.task_class == LocalTaskClass.CLASSIFICATION and task.label_cardinality > 6:
        reasons.append(
            f"label_cardinality={task.label_cardinality} > 6 degrades sub-1B/small classifiers (Lepagnol et al. 2024)"
        )
    if unverified:
        reasons.append(
            "ui_element_matching has zero local benchmark support in corpus; escalate until measured on own fixtures"
        )

    route = "escalate_remote" if reasons else "local"
    return LocalFeasibilityVerdict(
        route=route,
        recommended_weight_bits=rec_w,
        recommended_kv_bits=rec_kv,
        require_fixture_parity_check=bool(task.precision_changed or rec_w != quant.weight_bits),
        unverified_local_evidence=unverified,
        reasons=tuple(reasons) if reasons else ("crisp_low_cardinality_local_ok",),
    )


__all__ = [
    "HardwareProfile",
    "LocalFeasibilityVerdict",
    "LocalTaskClass",
    "LocalTaskSpec",
    "QuantConfig",
    "detect_local_hardware",
    "evaluate_local_lane",
]
