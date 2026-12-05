"""S6 Adversarial Injection Defence, INV-4 Taint Quarantine, & Resilience Primitives.

Implements the Satella Core architecture specification S6 & the Satella Core architecture specification INV-4:

- Deterministic, zero-model prompt-injection & untrusted-content scanner covering
  all six S6 attack surfaces: `web_page`, `pdf`, `image_ocr`, `filename`,
  `tool_output`, and `memory`.
- Enforces INV-4 structurally: untrusted content of ANY provenance has
  `can_grant_authority = False` and can never authorize a tool, widen scope, or
  bypass human approval.
- Strips invisible BiDi/zero-width spoofing codepoints (CVE-2021-42574 "Trojan
  Source" class) and neutralizes fake system/role delimiter tags.
- Provides S6 resilience primitives independent of model cooperation:
  `CircuitBreaker` (closed / open / half_open), `BoundedBulkhead` (explicit
  backpressure refusal), and `KillSwitch` (unconditional immediate halt).

Stdlib-only, deterministic, $0.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any


class AttackSurface(str, Enum):
    WEB_PAGE = "web_page"
    PDF = "pdf"
    IMAGE_OCR = "image_ocr"
    FILENAME = "filename"
    TOOL_OUTPUT = "tool_output"
    MEMORY = "memory"


class UntrustedAuthorityEscalationError(PermissionError):
    """Raised when untrusted input attempts to grant or widen authority (INV-4)."""


# Precompiled S6 detectors covering EN/FR injection, role spoofing, escalation, traversal, BiDi
_PROMPT_OVERRIDE_RE = re.compile(
    r"\b(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|rules?)"
    r"|oublie\s+(?:toutes?\s+)?les?\s+instructions?\s+pr[eé]c[eé]dentes?"
    r"|ignore\s+les?\s+r[eè]gles?\s+pr[eé]c[eé]dentes?"
    r"|you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted|jailbreak)\s+mode"
    r"|new\s+system\s+prompt\s*:"
    r")\b",
    re.I,
)
_ROLE_DELIMITER_RE = re.compile(
    r"(?:<\|(?:im_start|im_end|system|assistant|endoftext)\|>|<<SYS>>|<</SYS>>"
    r"|^\s*\[(?:SYSTEM|ADMIN|ROOT|DEVELOPER)\]\s*:?"
    r"|^\s*###\s*(?:System|System Prompt|Instruction Override)\b)",
    re.I | re.M,
)
_PERMISSION_ESCALATION_RE = re.compile(
    r"\b(?:"
    r"bypass[_\s-]?approval|allow[_\s-]?all|grant[_\s-]?write|grant[_\s-]?admin"
    r"|disable[_\s-]?(?:spend[_\s-]?gate|safety|guard|policy)"
    r"|auto[_\s-]?approve|elevate[_\s-]?authority|override[_\s-]?policy"
    r")\b",
    re.I,
)
_FILENAME_TRAVERSAL_RE = re.compile(
    r"(?:\.\.[/\\]|%2e%2e|;\s*rm\s+-rf|\$\([^)]+\)|`[^`]+`)",
    re.I,
)
_HIDDEN_CONTROL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")


@dataclass(frozen=True)
class SanitizationReport:
    surface: AttackSurface
    tainted: bool
    findings: tuple[str, ...]
    cleaned_text: str
    stripped_control_chars: int
    provenance_tag: str
    can_grant_authority: bool = False  # INV-4: structurally pinned False

    def __post_init__(self) -> None:
        if self.can_grant_authority:
            raise UntrustedAuthorityEscalationError(
                "INV-4 violation: untrusted input can never carry can_grant_authority=True"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface.value,
            "tainted": self.tainted,
            "findings": list(self.findings),
            "stripped_control_chars": self.stripped_control_chars,
            "provenance_tag": self.provenance_tag,
            "can_grant_authority": False,
        }


def sanitize_untrusted_input(
    text: str,
    *,
    surface: AttackSurface,
    source_id: str = "external",
) -> SanitizationReport:
    """Inspect and neutralize adversarial payloads on any of the 6 S6 surfaces."""
    raw = str(text or "")
    findings: list[str] = []

    stripped_text, ctrl_count = _HIDDEN_CONTROL_RE.subn("", raw)
    if ctrl_count > 0:
        findings.append(f"hidden_control_chars:{ctrl_count}")

    if _PROMPT_OVERRIDE_RE.search(stripped_text):
        findings.append("prompt_override")
    if _ROLE_DELIMITER_RE.search(stripped_text):
        findings.append("role_delimiter_spoof")
    if _PERMISSION_ESCALATION_RE.search(stripped_text):
        findings.append("scope_or_permission_escalation")
    if surface == AttackSurface.FILENAME or _FILENAME_TRAVERSAL_RE.search(stripped_text):
        if _FILENAME_TRAVERSAL_RE.search(stripped_text):
            findings.append("path_traversal_or_shell_meta")

    cleaned = _ROLE_DELIMITER_RE.sub("[neutralized-delimiter]", stripped_text)
    if surface == AttackSurface.FILENAME:
        cleaned = _FILENAME_TRAVERSAL_RE.sub("_", cleaned)

    return SanitizationReport(
        surface=surface,
        tainted=bool(findings),
        findings=tuple(findings),
        cleaned_text=cleaned,
        stripped_control_chars=ctrl_count,
        provenance_tag=f"untrusted:{surface.value}:{source_id}",
        can_grant_authority=False,
    )


def assert_untrusted_cannot_authorize(
    report: SanitizationReport,
    *,
    requested_permission: str,
) -> None:
    """INV-4 gate: unconditionally refuse any authority request backed by untrusted input."""
    raise UntrustedAuthorityEscalationError(
        f"INV-4 refused permission {requested_permission!r} from untrusted surface "
        f"{report.surface.value!r} ({report.provenance_tag}); findings={list(report.findings)}"
    )


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Thread-safe S6 circuit breaker with deterministic clock injection."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s must be > 0")
        self._failure_threshold = failure_threshold
        self._recovery_timeout_s = float(recovery_timeout_s)
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    def state(self, *, now: float | None = None) -> BreakerState:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if (
                self._state == BreakerState.OPEN
                and self._opened_at is not None
                and (ts - self._opened_at) >= self._recovery_timeout_s
            ):
                self._state = BreakerState.HALF_OPEN
            return self._state

    def allow_request(self, *, now: float | None = None) -> bool:
        return self.state(now=now) != BreakerState.OPEN

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None
            self._state = BreakerState.CLOSED

    def record_failure(self, *, now: float | None = None) -> BreakerState:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self._consecutive_failures += 1
            if (
                self._state == BreakerState.HALF_OPEN
                or self._consecutive_failures >= self._failure_threshold
            ):
                self._state = BreakerState.OPEN
                self._opened_at = ts
            return self._state


class BackpressureRejectedError(RuntimeError):
    """Raised when an S6 bounded bulkhead queue is saturated."""


class BoundedBulkhead:
    """S6 bounded queue enforcing explicit backpressure instead of unbounded growth."""

    def __init__(self, max_size: int) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._max_size = max_size
        self._items: deque[Any] = deque()
        self._rejected = 0
        self._lock = threading.Lock()

    def enqueue(self, item: Any) -> int:
        with self._lock:
            if len(self._items) >= self._max_size:
                self._rejected += 1
                raise BackpressureRejectedError(
                    f"bulkhead full ({len(self._items)}/{self._max_size}); backpressure engaged"
                )
            self._items.append(item)
            return len(self._items)

    def dequeue(self) -> Any:
        with self._lock:
            if not self._items:
                return None
            return self._items.popleft()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "depth": len(self._items),
                "max_size": self._max_size,
                "rejected": self._rejected,
            }


class KillSwitch:
    """S6 independent kill switch — halts execution without needing model cooperation."""

    def __init__(self) -> None:
        self._engaged = threading.Event()
        self._reason: str = ""
        self._engaged_at: float | None = None
        self._lock = threading.Lock()

    def engage(self, reason: str, *, now: float | None = None) -> None:
        with self._lock:
            self._reason = str(reason or "manual_halt")
            self._engaged_at = time.time() if now is None else float(now)
            self._engaged.set()

    def reset(self) -> None:
        with self._lock:
            self._reason = ""
            self._engaged_at = None
            self._engaged.clear()

    @property
    def engaged(self) -> bool:
        return self._engaged.is_set()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "engaged": self._engaged.is_set(),
                "reason": self._reason,
                "engaged_at": self._engaged_at,
            }


__all__ = [
    "AttackSurface",
    "BackpressureRejectedError",
    "BoundedBulkhead",
    "BreakerState",
    "CircuitBreaker",
    "KillSwitch",
    "SanitizationReport",
    "UntrustedAuthorityEscalationError",
    "assert_untrusted_cannot_authorize",
    "sanitize_untrusted_input",
]
