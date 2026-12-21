"""
Stage R2.2 — Cross-platform test portability & fixture provenance tests.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from tests.fixture_paths import (
    EXPECTED_VERIFY_SQLITE_SHA256,
    get_repo_root,
    get_verify_sqlite_path,
)

WIN_ABS_RE = re.compile(r"[A-Za-z]:\\+Users\\", re.IGNORECASE)


def test_no_hardcoded_windows_user_paths_in_agent_tests():
    root = get_repo_root()
    test_dirs = [
        root / "technical_agent_v2" / "tests",
        root / "technical_agent_v21" / "tests",
        root / "technical_agent_v22" / "tests",
        root / "technical_agent_v221" / "tests",
    ]
    offenders = []
    for d in test_dirs:
        for fp in sorted(d.glob("*.py")):
            txt = fp.read_text(encoding="utf-8")
            for idx, line in enumerate(txt.splitlines(), 1):
                if WIN_ABS_RE.search(line):
                    offenders.append(f"{fp.relative_to(root)}:{idx}: {line.strip()}")
    assert offenders == [], f"Hardcoded Windows user paths remain: {offenders}"


def test_portable_repo_root_and_sqlite_fixture_provenance():
    root = get_repo_root()
    assert (root / "technical_agent_v221" / "agent.py").exists()
    sq = get_verify_sqlite_path()
    assert sq.exists(), f"SQLite fixture missing at {sq}"
    actual_sha = hashlib.sha256(sq.read_bytes()).hexdigest().lower()
    assert actual_sha == EXPECTED_VERIFY_SQLITE_SHA256
