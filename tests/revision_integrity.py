"""
Strict non-circular revision-aware integrity verifier for protected historical manifests.

Rules enforced:
- Historical manifest file itself must match the ledger's recorded `historical_manifest_sha256`.
- Every unchanged entry in the historical manifest must exist and match its exact SHA-256.
- Every authorized revision entry in the ledger MUST:
  1. Reference a path that ACTUALLY EXISTS in the historical manifest (no unknown substitutions).
  2. Have unique path (no duplicates).
  3. Match the historical manifest's exact `original_sha256`.
  4. Reference an existing backup file whose SHA-256 equals `original_sha256`.
  5. Match the current workspace file's exact `revised_sha256`.
  6. Include non-empty `revision_id` and `authorization_ref`.
- Rejects missing files, unauthorized edits, unauthorized revision entries,
  unexpected substitutions, tampered backups, and unapproved post-revision changes.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

# Reviewed hardened Linux container mount policy (`docker-compose.agent-verify.r2.yml`).
HARDENED_CONTAINER_MOUNTED_PREFIXES: tuple[str, ...] = (
    "technical_agent_v2/",
    "technical_agent_v21/",
    "technical_agent_v22/",
    "technical_agent_v221/",
    "app/",
    "ml_research/src/",
    "ml_research/live_verification/",
    "ml_research/v1_optimization/manifests/",
    "csv_output/",
    "tests/",
    "pytest.ini",
)

HARDENED_CONTAINER_EXCLUDED_PATHS: tuple[str, ...] = (
    ".env",
    "Dockerfile",
    "docker-compose.yml",
    "egx.sqlite3",
    "data/egx.sqlite3",
    "Historical Data collector/",
    "technical_agent_pack/",
    "ml_research/models/",
    "ml_research/reports/",
)

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


class IntegrityVerificationError(AssertionError):
    """Raised when any revision-aware integrity check fails."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _norm_rel(raw: str) -> str:
    s = raw.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _validate_rel_path(raw: str) -> str:
    """Normalize and strictly validate a repository-relative POSIX path (rejects absolute/traversal)."""
    if not isinstance(raw, str) or not raw.strip():
        raise IntegrityVerificationError(f"Invalid empty relative path: {raw!r}")
    if "\x00" in raw:
        raise IntegrityVerificationError(f"Invalid NUL byte in path: {raw!r}")
    s = _norm_rel(raw.strip())
    if s.startswith("/") or _DRIVE_PREFIX_RE.match(s):
        raise IntegrityVerificationError(f"Absolute path rejected: {raw!r}")
    parts = s.split("/")
    if any(part in ("..", "") for part in parts):
        raise IntegrityVerificationError(f"Traversal or non-canonical path rejected: {raw!r}")
    return s


def _matches_prefix(rel_path: str, prefixes: tuple[str, ...]) -> bool:
    for p in prefixes:
        if p.endswith("/"):
            if rel_path.startswith(p):
                return True
        elif rel_path == p:
            return True
    return False


def get_hardened_container_unmounted_allowlist(historical_manifest_path: Path) -> frozenset[str]:
    """
    Derive the exact allowlist of intentionally unmounted protected files for the
    reviewed hardened Linux container (`docker-compose.agent-verify.r2.yml`).
    Fails closed if any historical manifest entry falls outside both the reviewed
    mounted and excluded policy sets.
    """
    if not historical_manifest_path.exists():
        raise IntegrityVerificationError(f"Historical manifest missing: {historical_manifest_path}")
    hist_data = json.loads(historical_manifest_path.read_text(encoding="utf-8"))
    unmounted: set[str] = set()
    unclassified: list[str] = []
    for _, items in hist_data.get("files", {}).items():
        for it in items:
            rel = _validate_rel_path(str(it["path"]))
            is_mounted = _matches_prefix(rel, HARDENED_CONTAINER_MOUNTED_PREFIXES)
            is_excluded = _matches_prefix(rel, HARDENED_CONTAINER_EXCLUDED_PATHS)
            if is_mounted and is_excluded:
                raise IntegrityVerificationError(f"Conflicting mount policy classification: {rel}")
            if is_excluded:
                unmounted.add(rel)
            elif not is_mounted:
                unclassified.append(rel)
    if unclassified:
        raise IntegrityVerificationError(
            f"Unclassified historical manifest entries outside hardened container policy: {unclassified}"
        )
    return frozenset(unmounted)


def verify_revision_aware_integrity(
    root: Path,
    historical_manifest_path: Path,
    ledger_path: Path,
    *,
    allowed_unmounted_paths: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    root = Path(root)
    if not historical_manifest_path.exists():
        raise IntegrityVerificationError(f"Historical manifest missing: {historical_manifest_path}")
    if not ledger_path.exists():
        raise IntegrityVerificationError(f"Authorized revision ledger missing: {ledger_path}")

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    hist_actual_sha = sha256_file(historical_manifest_path)
    hist_expected_sha = str(ledger.get("historical_manifest_sha256") or "").lower()
    if not hist_expected_sha or hist_actual_sha != hist_expected_sha:
        raise IntegrityVerificationError(
            f"Historical manifest SHA-256 mismatch: expected {hist_expected_sha}, got {hist_actual_sha}"
        )

    hist_data = json.loads(historical_manifest_path.read_text(encoding="utf-8"))
    hist_entries: dict[str, str] = {}
    for _, items in hist_data.get("files", {}).items():
        for it in items:
            rel = _validate_rel_path(str(it["path"]))
            hist_entries[rel] = str(it["sha256"]).lower()

    # Validate explicit unmounted exclusion allowlist (strictly reject traversal & unknown paths!)
    allow_unmounted: set[str] = set()
    if allowed_unmounted_paths is not None:
        for raw in allowed_unmounted_paths:
            rel = _validate_rel_path(str(raw))
            if rel not in hist_entries:
                raise IntegrityVerificationError(
                    f"Unauthorized exclusion path not present in historical manifest: {rel}"
                )
            if rel in allow_unmounted:
                continue
            allow_unmounted.add(rel)

    revisions = ledger.get("authorized_revisions")
    if not isinstance(revisions, list):
        raise IntegrityVerificationError("Ledger `authorized_revisions` must be a list.")

    rev_map: dict[str, dict[str, Any]] = {}
    for rev in revisions:
        rel = _norm_rel(str(rev.get("path") or ""))
        if not rel or rel in rev_map:
            raise IntegrityVerificationError(f"Invalid or duplicate revision path in ledger: {rel!r}")
        if rel not in hist_entries:
            raise IntegrityVerificationError(
                f"Unauthorized revision entry: {rel} is not present in historical manifest."
            )
        if not (rev.get("revision_id") or "").strip() or not (rev.get("authorization_ref") or "").strip():
            raise IntegrityVerificationError(f"Revision entry missing revision_id/authorization_ref: {rel}")
        orig_sha = str(rev.get("original_sha256") or "").lower()
        rev_sha = str(rev.get("revised_sha256") or "").lower()
        if orig_sha != hist_entries[rel]:
            raise IntegrityVerificationError(
                f"Revision entry original_sha256 mismatch for {rel}: ledger={orig_sha}, historical={hist_entries[rel]}"
            )
        bak_rel = str(rev.get("backup_path") or "")
        bak_p = root / _norm_rel(bak_rel) if bak_rel else None
        if bak_p is None or not bak_p.exists():
            raise IntegrityVerificationError(f"Missing backup for authorized revision {rel}: {bak_rel}")
        bak_sha = sha256_file(bak_p)
        if bak_sha != orig_sha:
            raise IntegrityVerificationError(
                f"Tampered backup for {rel}: expected {orig_sha}, got {bak_sha}"
            )
        rev_map[rel] = rev

    unchanged_checked = 0
    revised_checked = 0
    authorized_unmounted_missing: list[str] = []
    unexpected_missing_files: list[str] = []
    unauthorized_modifications: list[str] = []
    revision_hash_mismatches: list[str] = []

    for rel, hist_sha in sorted(hist_entries.items()):
        fp = root / rel
        if not fp.exists():
            if rel in allow_unmounted:
                authorized_unmounted_missing.append(rel)
            else:
                unexpected_missing_files.append(rel)
            continue
        # Every PRESENT protected file is verified — including files in allow_unmounted!
        actual_sha = sha256_file(fp)
        if rel in rev_map:
            exp_rev_sha = str(rev_map[rel]["revised_sha256"]).lower()
            if actual_sha != exp_rev_sha:
                revision_hash_mismatches.append(rel)
            else:
                revised_checked += 1
        else:
            if actual_sha != hist_sha:
                unauthorized_modifications.append(rel)
            else:
                unchanged_checked += 1

    if unexpected_missing_files or unauthorized_modifications or revision_hash_mismatches:
        raise IntegrityVerificationError(
            f"Integrity check failed: missing={unexpected_missing_files}, "
            f"unauthorized_modifications={unauthorized_modifications}, "
            f"revision_hash_mismatches={revision_hash_mismatches}"
        )

    return {
        "ok": True,
        "total_historical_entries": len(hist_entries),
        "unchanged_verified": unchanged_checked,
        "authorized_revisions_verified": revised_checked,
        "authorized_unmounted_missing": len(authorized_unmounted_missing),
        "authorized_revision_paths": sorted(rev_map.keys()),
    }


def verify_flat_manifest_integrity(
    root: Path,
    manifest_path: Path,
    manifest_key: str,
    expected_manifest_sha256: str,
    authorized_revisions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify a flat `[{path, sha256}]` secondary implementation manifest against authorized revisions."""
    root = Path(root)
    if not manifest_path.exists():
        raise IntegrityVerificationError(f"Secondary manifest missing: {manifest_path}")
    actual_manifest_sha = sha256_file(manifest_path)
    exp_manifest_sha = str(expected_manifest_sha256 or "").lower()
    if not exp_manifest_sha or actual_manifest_sha != exp_manifest_sha:
        raise IntegrityVerificationError(
            f"Secondary manifest SHA-256 mismatch ({manifest_path.name}): "
            f"expected {exp_manifest_sha}, got {actual_manifest_sha}"
        )

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = data.get(manifest_key)
    if not isinstance(items, list):
        raise IntegrityVerificationError(f"Key {manifest_key!r} missing or not a list in {manifest_path.name}")

    entries: dict[str, str] = {}
    for it in items:
        rel = _norm_rel(it["path"])
        entries[rel] = str(it["sha256"]).lower()

    rev_map: dict[str, dict[str, Any]] = {}
    for rev in authorized_revisions:
        rel = _norm_rel(str(rev.get("path") or ""))
        if not rel or rel in rev_map:
            raise IntegrityVerificationError(f"Invalid or duplicate revision path: {rel!r}")
        if rel not in entries:
            raise IntegrityVerificationError(
                f"Unauthorized revision entry: {rel} is not present in {manifest_path.name}."
            )
        if not (rev.get("revision_id") or "").strip() or not (rev.get("authorization_ref") or "").strip():
            raise IntegrityVerificationError(f"Revision entry missing revision_id/authorization_ref: {rel}")
        orig_sha = str(rev.get("original_sha256") or "").lower()
        if orig_sha != entries[rel]:
            raise IntegrityVerificationError(
                f"Revision original_sha256 mismatch for {rel}: ledger={orig_sha}, manifest={entries[rel]}"
            )
        bak_rel = str(rev.get("backup_path") or "")
        bak_p = root / _norm_rel(bak_rel) if bak_rel else None
        if bak_p is None or not bak_p.exists():
            raise IntegrityVerificationError(f"Missing backup for {rel}: {bak_rel}")
        bak_sha = sha256_file(bak_p)
        if bak_sha != orig_sha:
            raise IntegrityVerificationError(f"Tampered backup for {rel}: expected {orig_sha}, got {bak_sha}")
        rev_map[rel] = rev

    unchanged_checked = 0
    revised_checked = 0
    missing_files: list[str] = []
    unauthorized_modifications: list[str] = []
    revision_hash_mismatches: list[str] = []

    for rel, m_sha in sorted(entries.items()):
        fp = root / rel
        if not fp.exists():
            missing_files.append(rel)
            continue
        actual_sha = sha256_file(fp)
        if rel in rev_map:
            if actual_sha != str(rev_map[rel]["revised_sha256"]).lower():
                revision_hash_mismatches.append(rel)
            else:
                revised_checked += 1
        else:
            if actual_sha != m_sha:
                unauthorized_modifications.append(rel)
            else:
                unchanged_checked += 1

    if missing_files or unauthorized_modifications or revision_hash_mismatches:
        raise IntegrityVerificationError(
            f"Secondary integrity check failed ({manifest_path.name}): missing={missing_files}, "
            f"unauthorized_modifications={unauthorized_modifications}, "
            f"revision_hash_mismatches={revision_hash_mismatches}"
        )

    return {
        "ok": True,
        "manifest": manifest_path.name,
        "total_entries": len(entries),
        "unchanged_verified": unchanged_checked,
        "authorized_revisions_verified": revised_checked,
        "authorized_revision_paths": sorted(rev_map.keys()),
    }


def verify_secondary_manifest_ledger(root: Path, secondary_ledger_path: Path) -> list[dict[str, Any]]:
    """Verify all secondary manifests recorded in `authorized_revision_ledger_secondary.json`."""
    root = Path(root)
    if not secondary_ledger_path.exists():
        raise IntegrityVerificationError(f"Secondary revision ledger missing: {secondary_ledger_path}")
    ledger = json.loads(secondary_ledger_path.read_text(encoding="utf-8"))
    results = []
    for entry in ledger.get("manifests", []):
        results.append(
            verify_flat_manifest_integrity(
                root,
                root / _norm_rel(entry["manifest_path"]),
                entry["manifest_key"],
                entry["manifest_sha256"],
                entry.get("authorized_revisions", []),
            )
        )
    return results
