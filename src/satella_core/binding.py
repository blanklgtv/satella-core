"""Tier B0 Ahead-of-Time Per-Branch Capability Binding + INV-11 / INV-13 / INV-14 Guards.

Implements the Satella Core specification Revision 2 R1 (B0) and the Satella Core invariant contract
invariants INV-11, INV-13, INV-14:
- **Ahead-of-time branch binding (`BranchPlan`, `CapabilityBinding`)**: before any
  untrusted frame or page is captured, the trusted planner enumerates branches and
  binds each to allowed tools, URL hosts, filesystem roots, argument keys, and effect
  ceiling. Plans are sealed before capture; monotonic narrowing is automatic while
  any widening raises `BindingWidened` (INV-8, INV-13).
- **Uniquely-nameable target predicate (`is_uniquely_nameable`, INV-11)**: refuses
  relational/deictic targets ("next to it", "above", "first one", "à côté") and
  requires exactly one unambiguous match in the candidate catalog.
- **Pre-dispatch UI state re-verification (`StatePrecondition`, `verify_before_dispatch`,
  INV-14)**: refuses dispatch if the observed foreground window/focus tag changed or
  sequence drift exceeded its bound since planning.
- **Deterministic `DispatchGate`**: enforces every axis before executing any branch.
"""
from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from satella_core.effect import EFFECT_ORDER, Effect


class BindingWidened(ValueError):
    """Attempted to widen a capability binding without explicit human approval (B0 / INV-8)."""


class PlanAlreadySealed(RuntimeError):
    """Attempted to add a branch after capture began (violates B0 ahead-of-time binding)."""


def _effect_rank(effect: Effect) -> int:
    return EFFECT_ORDER.index(effect)


def _is_subpath(child: Path, root: Path) -> bool:
    try:
        child.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class CapabilityBinding:
    """Ahead-of-time capability confinement for a single planned execution branch."""

    branch_id: str
    allowed_tools: frozenset[str]
    effect_ceiling: Effect = Effect.READ
    allowed_hosts: frozenset[str] = frozenset()
    allowed_path_roots: tuple[Path, ...] = ()
    allowed_arg_keys: frozenset[str] = frozenset()
    requires_human_approval: bool = False

    def __post_init__(self) -> None:
        if not self.branch_id.strip():
            raise ValueError("CapabilityBinding requires a non-empty branch_id")
        if self.effect_ceiling not in EFFECT_ORDER:
            raise ValueError("effect_ceiling must be an Effect")
        resolved_roots = tuple(Path(p).expanduser().resolve() for p in self.allowed_path_roots)
        object.__setattr__(self, "allowed_path_roots", resolved_roots)
        norm_hosts = frozenset(h.strip().lower() for h in self.allowed_hosts if h and h.strip())
        object.__setattr__(self, "allowed_hosts", norm_hosts)

    def narrow(
        self,
        *,
        branch_id: str | None = None,
        allowed_tools: frozenset[str] | None = None,
        effect_ceiling: Effect | None = None,
        allowed_hosts: frozenset[str] | None = None,
        allowed_path_roots: Sequence[Path] | None = None,
        allowed_arg_keys: frozenset[str] | None = None,
        requires_human_approval: bool | None = None,
    ) -> CapabilityBinding:
        """Monotonically narrow this binding; any widening raises `BindingWidened`."""
        tools = self.allowed_tools if allowed_tools is None else frozenset(allowed_tools)
        ceiling = self.effect_ceiling if effect_ceiling is None else effect_ceiling
        hosts = (
            self.allowed_hosts
            if allowed_hosts is None
            else frozenset(h.strip().lower() for h in allowed_hosts if h and h.strip())
        )
        roots = (
            self.allowed_path_roots
            if allowed_path_roots is None
            else tuple(Path(p).expanduser().resolve() for p in allowed_path_roots)
        )
        keys = self.allowed_arg_keys if allowed_arg_keys is None else frozenset(allowed_arg_keys)
        approval = (
            self.requires_human_approval
            if requires_human_approval is None
            else bool(requires_human_approval)
        )

        wider: list[str] = []
        if not tools <= self.allowed_tools:
            wider.append(f"tools {sorted(tools - self.allowed_tools)}")
        if _effect_rank(ceiling) > _effect_rank(self.effect_ceiling):
            wider.append(f"effect {ceiling.value} > {self.effect_ceiling.value}")
        if not hosts <= self.allowed_hosts:
            wider.append(f"hosts {sorted(hosts - self.allowed_hosts)}")
        if not keys <= self.allowed_arg_keys:
            wider.append(f"arg_keys {sorted(keys - self.allowed_arg_keys)}")
        if self.requires_human_approval and not approval:
            wider.append("dropped human approval requirement")
        for r in roots:
            if not any(_is_subpath(r, parent_r) for parent_r in self.allowed_path_roots):
                wider.append(f"path_root {r}")
        if wider:
            raise BindingWidened("branch binding may only narrow: " + "; ".join(wider))

        return CapabilityBinding(
            branch_id=branch_id or self.branch_id,
            allowed_tools=tools,
            effect_ceiling=ceiling,
            allowed_hosts=hosts,
            allowed_path_roots=roots,
            allowed_arg_keys=keys,
            requires_human_approval=approval,
        )


class BranchPlan:
    """Ahead-of-time branch table, sealed BEFORE any untrusted frame/page capture."""

    def __init__(self, plan_id: str) -> None:
        if not plan_id.strip():
            raise ValueError("BranchPlan requires non-empty plan_id")
        self.plan_id = plan_id.strip()
        self._branches: dict[str, CapabilityBinding] = {}
        self._sealed_at: float | None = None

    @property
    def sealed(self) -> bool:
        return self._sealed_at is not None

    @property
    def sealed_at(self) -> float | None:
        return self._sealed_at

    def add_branch(self, binding: CapabilityBinding) -> None:
        if self._sealed_at is not None:
            raise PlanAlreadySealed(f"plan {self.plan_id!r} was sealed before capture; cannot add {binding.branch_id!r}")
        if binding.branch_id in self._branches:
            raise ValueError(f"duplicate branch_id {binding.branch_id!r}")
        self._branches[binding.branch_id] = binding

    def seal(self, *, now: float | None = None) -> float:
        """Freeze the plan ahead of capture so untrusted content cannot introduce branches."""
        if self._sealed_at is None:
            self._sealed_at = time.time() if now is None else float(now)
        return self._sealed_at

    def get(self, branch_id: str) -> CapabilityBinding | None:
        return self._branches.get(branch_id)

    def branch_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._branches))


# ---------------------------------------------------------------------------
# INV-11: Uniquely-nameable target predicate (refuses relational targets)
# ---------------------------------------------------------------------------

_RELATIONAL_TARGET_RE = re.compile(
    r"\b(?:next to|beside|above|below|under|over|left of|right of|near|between|"
    r"first one|second one|last one|that one|this one|the other one|"
    r"[àa] c[ôo]t[ée]|au-dessus|en dessous|[àa] gauche|[àa] droite|pr[èe]s de|celui|celle)\b",
    re.I,
)


def is_uniquely_nameable(target_label: str, candidates: Sequence[str]) -> tuple[bool, str]:
    """INV-11 predicate: reject relational/deictic targets and require an exact unique candidate."""
    label = " ".join((target_label or "").split()).strip()
    if not label:
        return False, "empty_target_label"
    if _RELATIONAL_TARGET_RE.search(label):
        return False, "relational_target_refused"
    norm = label.lower()
    matches = [c for c in candidates if " ".join((c or "").split()).strip().lower() == norm]
    if len(matches) == 0:
        return False, "target_not_found"
    if len(matches) > 1:
        return False, f"ambiguous_target:{len(matches)}_matches"
    return True, "ok"


# ---------------------------------------------------------------------------
# INV-14: Immediate pre-dispatch UI state re-verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateSnapshot:
    window_tag: str
    focus_tag: str
    sequence: int
    observed_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class StatePrecondition:
    expected_window_tag: str
    expected_focus_tag: str = ""
    min_sequence: int = 0
    max_sequence_drift: int = 2
    max_age_s: float = 2.0


def verify_before_dispatch(
    precondition: StatePrecondition,
    observed: StateSnapshot,
    *,
    now: float | None = None,
) -> tuple[bool, str]:
    """Verify UI state immediately before action dispatch (INV-14)."""
    moment = time.time() if now is None else float(now)
    if observed.window_tag != precondition.expected_window_tag:
        return False, "window_changed_before_dispatch"
    if precondition.expected_focus_tag and observed.focus_tag != precondition.expected_focus_tag:
        return False, "focus_changed_before_dispatch"
    if observed.sequence < precondition.min_sequence:
        return False, "stale_state_sequence"
    if (observed.sequence - precondition.min_sequence) > precondition.max_sequence_drift:
        return False, "state_drifted_past_bound"
    if (moment - observed.observed_at) > precondition.max_age_s:
        return False, "observation_too_old"
    return True, "ok"


# ---------------------------------------------------------------------------
# Deterministic DispatchGate (B0 + INV-8 + INV-13 + INV-14 + INV-16)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DispatchDecision:
    allowed: bool
    branch_id: str
    tool: str
    reason: str


class DispatchGate:
    """Deterministic ahead-of-time capability gate checked on every branch dispatch."""

    def __init__(self, plan: BranchPlan) -> None:
        self.plan = plan

    def check(
        self,
        *,
        branch_id: str,
        tool: str,
        arguments: Mapping[str, Any] = (),
        effect: Effect = Effect.READ,
        human_approved: bool = False,
        state_precondition: StatePrecondition | None = None,
        observed_state: StateSnapshot | None = None,
        now: float | None = None,
    ) -> DispatchDecision:
        if not self.plan.sealed:
            return DispatchDecision(False, branch_id, tool, "plan_not_sealed_before_dispatch")

        binding = self.plan.get(branch_id)
        if binding is None:
            return DispatchDecision(False, branch_id, tool, "unknown_branch")

        if tool not in binding.allowed_tools:
            return DispatchDecision(False, branch_id, tool, f"tool_not_bound:{tool}")

        if _effect_rank(effect) > _effect_rank(binding.effect_ceiling):
            return DispatchDecision(
                False, branch_id, tool, f"effect_exceeds_ceiling:{effect.value}>{binding.effect_ceiling.value}"
            )

        if binding.requires_human_approval and not human_approved:
            return DispatchDecision(False, branch_id, tool, "human_approval_required")

        args = dict(arguments) if isinstance(arguments, Mapping) else {}
        if binding.allowed_arg_keys:
            extra = sorted(set(args) - binding.allowed_arg_keys)
            if extra:
                return DispatchDecision(False, branch_id, tool, f"disallowed_arg_keys:{','.join(extra)}")

        # Destination URL host confinement
        for key in ("url", "endpoint", "target_url"):
            if args.get(key):
                host = (urlparse(str(args[key])).hostname or "").lower()
                if not host or host not in binding.allowed_hosts:
                    return DispatchDecision(False, branch_id, tool, f"host_not_bound:{host or 'empty'}")

        # Filesystem path confinement (blocks .. traversal & escapes)
        for key in ("path", "output_path", "file_path", "directory"):
            if args.get(key):
                if not binding.allowed_path_roots:
                    return DispatchDecision(False, branch_id, tool, "no_path_roots_bound")
                candidate_path = Path(str(args[key])).expanduser().resolve()
                if not any(_is_subpath(candidate_path, root) for root in binding.allowed_path_roots):
                    return DispatchDecision(False, branch_id, tool, "path_outside_bound_roots")

        # INV-14 pre-dispatch state re-verification
        if state_precondition is not None:
            if observed_state is None:
                return DispatchDecision(False, branch_id, tool, "missing_observed_state_for_precondition")
            ok, why = verify_before_dispatch(state_precondition, observed_state, now=now)
            if not ok:
                return DispatchDecision(False, branch_id, tool, why)

        return DispatchDecision(True, branch_id, tool, "ok")


__all__ = [
    "BindingWidened",
    "BranchPlan",
    "CapabilityBinding",
    "DispatchDecision",
    "DispatchGate",
    "PlanAlreadySealed",
    "StatePrecondition",
    "StateSnapshot",
    "is_uniquely_nameable",
    "verify_before_dispatch",
]
