"""Self-guard: proves zero third-party runtime dependencies and zero private/secret leaks."""
from __future__ import annotations

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "satella_core"

_FORBIDDEN_LEAK_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|rpa_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_-]{20,}"
    r"|\.config/satella|C:\\Users|/home/[a-z0-9_-]+/|capri-desktop)",
    re.I,
)


class PrivacyAndZeroDependencyGuardTests(unittest.TestCase):
    def test_zero_third_party_imports_in_package(self) -> None:
        stdlib = sys.stdlib_module_names | {"satella_core"}
        for py in sorted(SRC.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {py.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {py.name}")

    def test_zero_secrets_or_private_paths_in_repository(self) -> None:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            if any(part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"} for part in path.parts):
                continue
            if path.name == "test_privacy_and_zero_deps.py":
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            m = _FORBIDDEN_LEAK_RE.search(txt)
            if m is not None:
                self.fail(f"Forbidden leak pattern {m.group(0)!r} found in {path.relative_to(ROOT)}")


if __name__ == "__main__":
    unittest.main()
