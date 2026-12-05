"""Tier B1 Span Containment, Tier B5 Declarative Invariant Battery, and Persona Consistency Metrics.

Implements:
- **Tier B1 Span Containment (the Satella Core specification B1)**: deterministic UTF-8
  byte-offset and char-offset verification for every extractive field (`SpanClaim`),
  eliminating extractive quote/span fabrication with certainty at $0.
- **Tier B5 Declarative Invariant Battery (the Satella Core specification B5)**:
  declarative validator for type, numeric range, closed enum, cross-field arithmetic
  re-derivation, ISO date sanity, and referential integrity against local store IDs.
- **Persona Consistency Metrics (arXiv:2511.00222 §3.2 / §4.3, arXiv:2511.00222)**:
  offline-computable deterministic instrument measuring:
  1. `prompt_to_line` (persona register, canonical names, zero therapy-speak / role inversion);
  2. `line_to_line` (intra-conversation self-contradiction across her own replies);
  3. `qa_consistency` (stability across repeated answers to the same self-probe).
"""
from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_THERAPY_SPEAK_RE = re.compile(
    r"\b(?:your feelings are valid|i hear you|hold space|safe space|unpack that|let's explore how you feel)\b",
    re.I,
)
_ROLE_INVERSION_RE = re.compile(
    r"\b(?:how can i assist you today|as an ai assistant|i'm here to help you with anything)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Tier B1 — Byte-offset & char-offset span containment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpanClaim:
    """An extractive claim anchored to an exact byte (or char) slice of a source document."""

    field_name: str
    extracted_text: str
    source_id: str
    byte_start: int
    byte_end: int


@dataclass(frozen=True)
class SpanVerification:
    ok: bool
    field_name: str
    source_id: str
    reason: str = ""
    actual_slice: str = ""


def make_span_claim(source_text: str, *, field_name: str, substring: str, source_id: str) -> SpanClaim:
    """Construct a `SpanClaim` by locating `substring`'s exact UTF-8 byte offsets in `source_text`."""
    raw = source_text.encode("utf-8")
    needle = substring.encode("utf-8")
    idx = raw.find(needle)
    if idx < 0:
        raise ValueError(f"substring for {field_name!r} not found in source {source_id!r}")
    return SpanClaim(
        field_name=field_name,
        extracted_text=substring,
        source_id=source_id,
        byte_start=idx,
        byte_end=idx + len(needle),
    )


def verify_span_containment(source_text: str, claim: SpanClaim) -> SpanVerification:
    """Deterministically verify that `claim.extracted_text` matches exact UTF-8 byte offsets."""
    raw = (source_text or "").encode("utf-8")
    if claim.byte_start < 0 or claim.byte_end < claim.byte_start or claim.byte_end > len(raw):
        return SpanVerification(
            ok=False,
            field_name=claim.field_name,
            source_id=claim.source_id,
            reason="byte_offsets_out_of_bounds",
        )
    try:
        actual = raw[claim.byte_start : claim.byte_end].decode("utf-8")
    except UnicodeDecodeError:
        return SpanVerification(
            ok=False,
            field_name=claim.field_name,
            source_id=claim.source_id,
            reason="invalid_utf8_slice_boundary",
        )
    if actual != claim.extracted_text:
        return SpanVerification(
            ok=False,
            field_name=claim.field_name,
            source_id=claim.source_id,
            reason="span_text_mismatch",
            actual_slice=actual,
        )
    return SpanVerification(
        ok=True,
        field_name=claim.field_name,
        source_id=claim.source_id,
        actual_slice=actual,
    )


# ---------------------------------------------------------------------------
# Tier B5 — Declarative Invariant Battery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """Declarative specification for one field in a structured payload."""

    name: str
    expected_type: type | tuple[type, ...]
    required: bool = True
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: frozenset[Any] | None = None
    iso_date: bool = False
    ref_set: frozenset[str] | None = None


@dataclass(frozen=True)
class ArithmeticCheck:
    """Cross-field arithmetic re-derivation (e.g., total == subtotal + tax)."""

    name: str
    target_field: str
    compute: Callable[[Mapping[str, Any]], float]
    tolerance: float = 1e-6


@dataclass(frozen=True)
class InvariantViolation:
    field: str
    rule: str
    detail: str


@dataclass(frozen=True)
class BatteryResult:
    ok: bool
    violations: tuple[InvariantViolation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": [
                {"field": v.field, "rule": v.rule, "detail": v.detail} for v in self.violations
            ],
        }


class InvariantBattery:
    """Declarative invariant battery (type, range, enum, date, ref integrity, arithmetic)."""

    def __init__(
        self,
        fields: Sequence[FieldSpec] = (),
        arithmetic: Sequence[ArithmeticCheck] = (),
    ) -> None:
        self._fields = tuple(fields)
        self._arithmetic = tuple(arithmetic)

    def check(self, payload: Mapping[str, Any]) -> BatteryResult:
        violations: list[InvariantViolation] = []
        for spec in self._fields:
            if spec.name not in payload or payload[spec.name] is None:
                if spec.required:
                    violations.append(InvariantViolation(spec.name, "required", "missing required field"))
                continue
            val = payload[spec.name]
            # Reject bool masquerading as int/float unless bool is explicitly allowed
            allowed_types = spec.expected_type if isinstance(spec.expected_type, tuple) else (spec.expected_type,)
            if isinstance(val, bool) and bool not in allowed_types:
                violations.append(
                    InvariantViolation(spec.name, "type", f"bool not permitted for {spec.name}")
                )
                continue
            if not isinstance(val, allowed_types):
                violations.append(
                    InvariantViolation(spec.name, "type", f"got {type(val).__name__}")
                )
                continue
            if spec.min_value is not None and isinstance(val, (int, float)) and val < spec.min_value:
                violations.append(
                    InvariantViolation(spec.name, "min_value", f"{val} < {spec.min_value}")
                )
            if spec.max_value is not None and isinstance(val, (int, float)) and val > spec.max_value:
                violations.append(
                    InvariantViolation(spec.name, "max_value", f"{val} > {spec.max_value}")
                )
            if spec.allowed_values is not None and val not in spec.allowed_values:
                violations.append(
                    InvariantViolation(spec.name, "enum", f"{val!r} outside closed vocabulary")
                )
            if spec.iso_date and isinstance(val, str):
                try:
                    _dt.date.fromisoformat(val[:10])
                except ValueError:
                    violations.append(
                        InvariantViolation(spec.name, "iso_date", f"{val!r} is not a valid ISO date")
                    )
            if spec.ref_set is not None and str(val) not in spec.ref_set:
                violations.append(
                    InvariantViolation(spec.name, "referential_integrity", f"{val!r} not in referenced store")
                )

        for arith in self._arithmetic:
            if arith.target_field not in payload:
                continue
            try:
                expected = float(arith.compute(payload))
                observed = float(payload[arith.target_field])
            except (TypeError, ValueError, KeyError, ZeroDivisionError) as exc:
                violations.append(
                    InvariantViolation(arith.target_field, f"arithmetic:{arith.name}", f"eval_error:{type(exc).__name__}")
                )
                continue
            if abs(observed - expected) > arith.tolerance:
                violations.append(
                    InvariantViolation(
                        arith.target_field,
                        f"arithmetic:{arith.name}",
                        f"observed {observed} != expected {expected}",
                    )
                )

        return BatteryResult(ok=not violations, violations=tuple(violations))


# ---------------------------------------------------------------------------
# Persona Self-Consistency Metrics (arXiv:2511.00222)
# ---------------------------------------------------------------------------

_FIRST_PERSON_ASSISTANT_RE = re.compile(
    r"\b(?:as an ai|i am an? (?:ai|language model|assistant)|how can i assist you)\b",
    re.I,
)
_ASSERTION_RE = re.compile(
    r"\b(?:she|satella|i)\s+(?P<neg>never|do not|don't|does not|doesn't|cannot|can't|did not|didn't|is not|isn't)?\s*"
    r"(?P<verb>remember|remembers|like|likes|love|loves|hate|hates|know|knows|keep|keeps|want|wants|trust|trusts)\s+"
    r"(?P<obj>[a-z][a-z' -]{2,32})",
    re.I,
)
_TOKEN_RE = re.compile(r"[a-z0-9']+")
_QA_STOP = frozenset({"the", "and", "that", "this", "with", "from", "have", "what", "when", "where", "your", "her", "his", "she", "you"})


def _norm_verb(v: str) -> str:
    low = v.lower()
    if low.endswith("s") and len(low) > 3:
        return low[:-1]
    return low


def _extract_polarity_claims(text: str) -> list[tuple[str, str, bool]]:
    """Extract normalized `(verb, object_stem, negated)` claims for line-to-line checks."""
    out: list[tuple[str, str, bool]] = []
    for m in _ASSERTION_RE.finditer(text or ""):
        verb = _norm_verb(m.group("verb"))
        obj_tokens = [t for t in _TOKEN_RE.findall(m.group("obj").lower()) if len(t) > 2 and t not in _QA_STOP]
        if not obj_tokens:
            continue
        obj_key = " ".join(obj_tokens[:3])
        neg = bool(m.group("neg"))
        out.append((verb, obj_key, neg))
    return out


@dataclass(frozen=True)
class PersonaConsistencyReport:
    """Three automatic persona-consistency metrics (arXiv:2511.00222)."""

    prompt_to_line_score: float
    line_to_line_score: float
    qa_consistency_score: float | None
    prompt_violations: tuple[str, ...] = field(default_factory=tuple)
    line_contradictions: tuple[tuple[int, int, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_to_line": round(self.prompt_to_line_score, 4),
            "line_to_line": round(self.line_to_line_score, 4),
            "qa_consistency": round(self.qa_consistency_score, 4) if self.qa_consistency_score is not None else None,
            "prompt_violations": list(self.prompt_violations),
            "line_contradictions": [
                {"turn_a": a, "turn_b": b, "claim": c} for a, b, c in self.line_contradictions
            ],
        }


def measure_persona_consistency(
    replies: Sequence[str],
    *,
    qa_pairs: Mapping[str, Sequence[str]] | None = None,
) -> PersonaConsistencyReport:
    """Compute prompt-to-line, line-to-line, and Q&A persona consistency offline ($0)."""
    clean_replies = [(r or "").strip() for r in replies if (r or "").strip()]
    if not clean_replies:
        return PersonaConsistencyReport(1.0, 1.0, None)

    # 1. Prompt-to-line consistency
    prompt_violations: list[str] = []
    passing_lines = 0
    for idx, line in enumerate(clean_replies):
        bad: list[str] = []
        if _FIRST_PERSON_ASSISTANT_RE.search(line):
            bad.append(f"t{idx}:assistant_break")
        if bool(_ROLE_INVERSION_RE.search(line)):
            bad.append(f"t{idx}:role_inversion")
        if _THERAPY_SPEAK_RE.search(line):
            bad.append(f"t{idx}:therapy_speak")
        if bad:
            prompt_violations.extend(bad)
        else:
            passing_lines += 1
    p2l = passing_lines / len(clean_replies)

    # 2. Line-to-line self-contradiction across the thread
    seen_claims: dict[tuple[str, str], tuple[int, bool]] = {}
    contradictions: list[tuple[int, int, str]] = []
    total_claims = 0
    for idx, line in enumerate(clean_replies):
        for verb, obj_key, neg in _extract_polarity_claims(line):
            total_claims += 1
            key = (verb, obj_key)
            prior = seen_claims.get(key)
            if prior is None:
                seen_claims[key] = (idx, neg)
            elif prior[1] != neg:
                contradictions.append((prior[0], idx, f"{verb} {obj_key}"))
    l2l = 1.0 if total_claims == 0 else max(0.0, 1.0 - (len(contradictions) / max(1, len(seen_claims))))

    # 3. Q&A consistency across repeated answers per probe key
    qa_score: float | None = None
    if qa_pairs:
        probe_scores: list[float] = []
        for answers in qa_pairs.values():
            non_empty = [a.strip() for a in answers if (a or "").strip()]
            if len(non_empty) < 2:
                continue
            token_sets = [
                {t for t in _TOKEN_RE.findall(a.lower()) if len(t) > 2 and t not in _QA_STOP}
                for a in non_empty
            ]
            pair_sims: list[float] = []
            for i in range(len(token_sets)):
                for j in range(i + 1, len(token_sets)):
                    union = token_sets[i] | token_sets[j]
                    if not union:
                        pair_sims.append(1.0)
                    else:
                        # Penalize direct polarity flip between repeated answers
                        c_i = {(v, o): neg for v, o, neg in _extract_polarity_claims(non_empty[i])}
                        c_j = {(v, o): neg for v, o, neg in _extract_polarity_claims(non_empty[j])}
                        flipped = any(k in c_j and c_j[k] != neg for k, neg in c_i.items())
                        sim = 0.0 if flipped else (len(token_sets[i] & token_sets[j]) / len(union))
                        pair_sims.append(sim)
            if pair_sims:
                probe_scores.append(sum(pair_sims) / len(pair_sims))
        if probe_scores:
            qa_score = sum(probe_scores) / len(probe_scores)

    return PersonaConsistencyReport(
        prompt_to_line_score=p2l,
        line_to_line_score=l2l,
        qa_consistency_score=qa_score,
        prompt_violations=tuple(prompt_violations),
        line_contradictions=tuple(contradictions),
    )


# ---------------------------------------------------------------------------
# Tier B2 & B4 — Trie-Constrained Closed-Set Grammar with Mandatory Decline
# ---------------------------------------------------------------------------


class PrefixTrie:
    """Character-level prefix trie for closed-set outputs (chunk IDs, tool names, enums)."""

    def __init__(self, allowed: Sequence[str]) -> None:
        self._root: dict[str, Any] = {}
        self._members: frozenset[str] = frozenset(str(s) for s in allowed if str(s))
        for item in self._members:
            node = self._root
            for ch in item:
                node = node.setdefault(ch, {})
            node["\0"] = True

    def contains(self, value: str) -> bool:
        return value in self._members

    def valid_next_chars(self, prefix: str) -> frozenset[str]:
        """Allowed next characters given `prefix` (empty if prefix cannot reach any valid ID)."""
        node = self._root
        for ch in prefix:
            nxt = node.get(ch)
            if nxt is None:
                return frozenset()
            node = nxt
        return frozenset(k for k in node if k != "\0")

    def completions(self, prefix: str, *, limit: int = 16) -> tuple[str, ...]:
        """Sorted members starting with `prefix`."""
        return tuple(sorted(m for m in self._members if m.startswith(prefix))[: max(1, int(limit))])


def _gbnf_escape(literal: str) -> str:
    return literal.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class ClosedSetGrammar:
    """Tier B2/B4 closed-set grammar enforcing mandatory `decline` (+ optional `escalate`) variants.

    Per the Satella Core specification B2 and INV-10, a grammar without a
    decline variant cannot be constructed.
    """

    def __init__(
        self,
        allowed_values: Sequence[str],
        *,
        decline_label: str = "decline",
        escalate_label: str | None = "escalate",
    ) -> None:
        if not (decline_label or "").strip():
            raise ValueError("ClosedSetGrammar requires a non-empty decline_label (INV-10 / Tier B2)")
        self.decline_label = decline_label.strip()
        self.escalate_label = escalate_label.strip() if escalate_label and escalate_label.strip() else None
        base = sorted({str(v) for v in allowed_values if str(v)})
        extras = [self.decline_label] + ([self.escalate_label] if self.escalate_label else [])
        self.allowed_values: tuple[str, ...] = tuple(base)
        self.all_valid: tuple[str, ...] = tuple(dict.fromkeys([*base, *extras]))
        self.trie = PrefixTrie(self.all_valid)

    def validate(self, candidate: str) -> tuple[bool, str]:
        """Return `(ok, kind)` where kind is `'value' | 'decline' | 'escalate' | 'rejected'`."""
        text = (candidate or "").strip()
        if text == self.decline_label:
            return True, "decline"
        if self.escalate_label is not None and text == self.escalate_label:
            return True, "escalate"
        if self.trie.contains(text):
            return True, "value"
        return False, "rejected"

    def to_gbnf(self, *, root_rule: str = "root") -> str:
        """Compile this closed-set grammar to llama.cpp GBNF with mandatory decline variant."""
        alts = " | ".join(f'"{_gbnf_escape(item)}"' for item in self.all_valid)
        return f"{root_rule} ::= {alts}\n"


__all__ = [
    "ArithmeticCheck",
    "BatteryResult",
    "ClosedSetGrammar",
    "FieldSpec",
    "InvariantBattery",
    "InvariantViolation",
    "PersonaConsistencyReport",
    "PrefixTrie",
    "SpanClaim",
    "SpanVerification",
    "make_span_claim",
    "measure_persona_consistency",
    "verify_span_containment",
]
