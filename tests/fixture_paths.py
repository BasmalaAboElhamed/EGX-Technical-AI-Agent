"""
Portable cross-platform fixture & repository path resolver for Technical Agent tests.
Supports Windows and Linux, arbitrary checkout locations, and explicit override via
`EGX_VERIFY_SQLITE_PATH`. Never falls back to a production database.
"""
from __future__ import annotations

import os
from pathlib import Path

EXPECTED_VERIFY_SQLITE_SHA256 = "3f02c4996053c334917dbefd5453824e65f6fe2283d83a3fd63cdfb04d5aa50f"


def get_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def get_verify_sqlite_path() -> Path:
    """Resolve the read-only verification SQLite fixture path portably."""
    env_override = (os.environ.get("EGX_VERIFY_SQLITE_PATH") or "").strip()
    if env_override:
        return Path(env_override)
    return get_repo_root() / "ml_research" / "live_verification" / "fixtures" / "egx_remediation_verify.sqlite3"
