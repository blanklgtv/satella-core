"""The OverlayCue contract, CP8 §1.6, field for field.

CP8 §1.5: *"A cue is not free-form text pasted on top of the screen. It is a
structured, spatially anchored object whose fields tell the renderer how and
when it may be displayed."* So the contract is the paper's, all twenty-three
fields, rather than the subset the first cue family happens to need. A field a
family does not use is ``None`` or its declared neutral value, which is a
statement ("this cue makes no forecast") and not an omission.

TWO RULES FROM THE PAPER ARE ENFORCED HERE RATHER THAN DOCUMENTED, because a
contract that only describes them is one every caller may forget:

* **No bare confidence.** CP8 §1.6: *"Numerical probabilities should be
  displayed only when the relevant predictor has been calibrated and monitored.
  Otherwise use a conservative qualitative label."* A cue that carries a
  ``probability_or_confidence`` without a ``calibration_profile`` is refused at
  construction. Nothing in this tree is calibrated yet, so today every cue is
  either an observed fact or qualitative.
* **A cue dies.** CP8 §1.3: *"Every prediction therefore declares a target
  time/horizon and a valid_until time. Cues are discarded or visibly marked
  stale when the remaining useful horizon is too short."* ``valid_until`` is
  mandatory and positive; ``is_live`` is the only way a renderer should ask.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

#: CP8 §1.5's seven families. Closed, so a renderer can switch on it.
CUE_TYPES = frozenset({
    "observed_marker",
    "predicted_region",
    "live_statistic",
    "anomaly",
    "context_tag",
    "decision",
    "action_target",
})

#: CP8 §1.6's anchor spaces. "Screen-space coordinates are not interchangeable
#: with in-world/map coordinates or document anchors."
ANCHOR_SPACES = frozenset({"screen", "window", "document", "chart", "map", "world", "entity"})

#: CP8 §1.6's stale behaviours.
STALE_BEHAVIOURS = frozenset({"fade", "collapse", "replace", "remove"})

#: How sure a cue is, when it is not a calibrated number. An observed fact --
#: a file appeared -- has no uncertainty to represent, and saying so is the
#: honest default for every cue this tree can make today.
UNCERTAINTY = frozenset({"observed", "qualitative_low", "qualitative_medium",
                         "qualitative_high", "interval", "region", "distribution"})

PRIORITIES = ("low", "normal", "high", "urgent")

#: CP8 §1.8's "permanent quick controls" that a single cue can offer. Acting on
#: the world is NOT in this set: §1.9 makes action authority "presentation-only
#: by default; CIAS governs actions separately".
AFFORDANCES = frozenset({"inspect", "dismiss", "pin", "drill_down", "why"})


class CueContractError(ValueError):
    """A cue that would break a rule the paper states."""


@dataclass(frozen=True)
class OverlayCue:
    cue_id: str
    cue_type: str
    domain_id: str
    anchor_space: str
    anchor_reference: str
    geometry_or_projection: str
    payload: Mapping[str, Any]
    source_refs: tuple
    source_observed_at: float
    generated_at: float
    state_version: str
    valid_until: float
    forecast_target_time: float | None = None
    forecast_horizon: float | None = None
    probability_or_confidence: float | None = None
    calibration_profile: str | None = None
    uncertainty_representation: str = "observed"
    priority_and_severity: str = "normal"
    stale_behavior: str = "remove"
    update_policy: str = "event"
    suppression_group: str = ""
    interaction_affordance: tuple = ("inspect", "dismiss", "why")
    provenance_and_transform_history: tuple = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.cue_id:
            raise CueContractError("a cue needs an id")
        if self.cue_type not in CUE_TYPES:
            raise CueContractError(f"unknown cue_type {self.cue_type!r}")
        if self.anchor_space not in ANCHOR_SPACES:
            raise CueContractError(f"unknown anchor_space {self.anchor_space!r}")
        if self.stale_behavior not in STALE_BEHAVIOURS:
            raise CueContractError(f"unknown stale_behavior {self.stale_behavior!r}")
        if self.uncertainty_representation not in UNCERTAINTY:
            raise CueContractError(
                f"unknown uncertainty_representation {self.uncertainty_representation!r}")
        if self.priority_and_severity not in PRIORITIES:
            raise CueContractError(f"unknown priority {self.priority_and_severity!r}")
        bad = set(self.interaction_affordance) - AFFORDANCES
        if bad:
            raise CueContractError(
                f"affordance(s) {sorted(bad)} are not presentation controls; "
                "acting on the world is CIAS's, not a cue's")
        # NO BARE CONFIDENCE (CP8 §1.6).
        if self.probability_or_confidence is not None and not self.calibration_profile:
            raise CueContractError(
                "a numerical confidence needs a calibration_profile; "
                "an uncalibrated cue must be qualitative")
        if self.probability_or_confidence is not None and not (
                0.0 <= float(self.probability_or_confidence) <= 1.0):
            raise CueContractError("probability_or_confidence is a probability")
        # A CUE DIES (CP8 §1.3).
        if not (self.valid_until and self.valid_until > 0):
            raise CueContractError("a cue must declare when it stops being valid")
        if self.valid_until < self.generated_at:
            raise CueContractError("a cue cannot expire before it was made")
        if self.source_observed_at > self.generated_at:
            raise CueContractError("a cue cannot be made before what it observed")

    def is_live(self, now: float) -> bool:
        """The only question a renderer should ask about a cue's lifetime."""
        return float(now) < float(self.valid_until)

    def age_of_information(self, now: float) -> float:
        """CP8 §1.10's "age of information when cue is displayed", in seconds."""
        return max(0.0, float(now) - float(self.source_observed_at))

    def to_dict(self, *, now: float | None = None) -> dict:
        out = {
            "cue_id": self.cue_id,
            "cue_type": self.cue_type,
            "domain_id": self.domain_id,
            "anchor_space": self.anchor_space,
            "anchor_reference": self.anchor_reference,
            "geometry_or_projection": self.geometry_or_projection,
            "payload": dict(self.payload),
            "source_refs": list(self.source_refs),
            "source_observed_at": self.source_observed_at,
            "generated_at": self.generated_at,
            "state_version": self.state_version,
            "forecast_target_time": self.forecast_target_time,
            "forecast_horizon": self.forecast_horizon,
            "probability_or_confidence": self.probability_or_confidence,
            "calibration_profile": self.calibration_profile,
            "uncertainty_representation": self.uncertainty_representation,
            "priority_and_severity": self.priority_and_severity,
            "valid_until": self.valid_until,
            "stale_behavior": self.stale_behavior,
            "update_policy": self.update_policy,
            "suppression_group": self.suppression_group,
            "interaction_affordance": list(self.interaction_affordance),
            "provenance_and_transform_history": list(self.provenance_and_transform_history),
        }
        if now is not None:
            out["age_of_information_s"] = round(self.age_of_information(now), 1)
            out["live"] = self.is_live(now)
        return out
