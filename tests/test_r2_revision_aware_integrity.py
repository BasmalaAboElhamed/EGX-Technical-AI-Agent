"""
Stage R2.1 — Positive and negative tests for revision-aware integrity verification.
All negative tests operate exclusively inside `tmp_path` fixtures and NEVER tamper
with real protected workspace files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.fixture_paths import get_repo_root
from tests.revision_integrity import IntegrityVerificationError, verify_revision_aware_integrity


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest().lower()


def _make_fixture(tmp_path: Path):
    f1 = tmp_path / "pkg" / "a.py"
    f2 = tmp_path / "pkg" / "b.py"
    bak = tmp_path / "backups" / "b.py.orig"
    f1.parent.mkdir(parents=True, exist_ok=True)
    bak.parent.mkdir(parents=True, exist_ok=True)

    b_a = b"alpha = 1\n"
    b_b_orig = b"beta = 1\n"
    b_b_new = b"beta = 2\n"
    f1.write_bytes(b_a)
    f2.write_bytes(b_b_new)
    bak.write_bytes(b_b_orig)

    hist = {
        "total_files": 2,
        "files": {
            "core": [
                {"path": "pkg/a.py", "sha256": _sha(b_a)},
                {"path": "pkg/b.py", "sha256": _sha(b_b_orig)},
            ]
        },
    }
    hist_p = tmp_path / "historical_manifest.json"
    hist_bytes = json.dumps(hist, indent=2).encode("utf-8")
    hist_p.write_bytes(hist_bytes)

    ledger = {
        "historical_manifest_sha256": _sha(hist_bytes),
        "authorized_revisions": [
            {
                "path": "pkg/b.py",
                "revision_id": "rev-1",
                "authorization_ref": "test-auth",
                "original_sha256": _sha(b_b_orig),
                "revised_sha256": _sha(b_b_new),
                "backup_path": "backups/b.py.orig",
            }
        ],
    }
    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return hist_p, ledger_p, ledger, f1, f2, bak


def test_real_workspace_passes_revision_aware_integrity():
    import os
    from tests.revision_integrity import get_hardened_container_unmounted_allowlist

    root = get_repo_root()
    hist_p = root / "ml_research" / "v1_optimization" / "manifests" / "approved_current_state_manifest.json"
    ledger_p = root / "ml_research" / "live_verification" / "manifests" / "authorized_revision_ledger.json"
    if os.environ.get("EGX_MINIMAL_CONTAINER_MOUNTS") == "1":
        allow_unmounted = get_hardened_container_unmounted_allowlist(hist_p)
        res = verify_revision_aware_integrity(root, hist_p, ledger_p, allowed_unmounted_paths=allow_unmounted)
        assert res["ok"] is True
        assert res["total_historical_entries"] == 361
        assert res["unchanged_verified"] + res["authorized_revisions_verified"] + res["authorized_unmounted_missing"] == 361
        assert res["authorized_unmounted_missing"] == len(allow_unmounted)
        return

    res = verify_revision_aware_integrity(root, hist_p, ledger_p, allowed_unmounted_paths=None)
    assert res["ok"] is True
    assert res["total_historical_entries"] == 361
    assert res["authorized_unmounted_missing"] == 0
    assert res["unchanged_verified"] + res["authorized_revisions_verified"] == 361


def test_tmp_valid_revision_passes(tmp_path: Path):
    hist_p, ledger_p, *_ = _make_fixture(tmp_path)
    res = verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)
    assert res["ok"] is True
    assert res["unchanged_verified"] == 1
    assert res["authorized_revisions_verified"] == 1


def test_rejects_unauthorized_modification(tmp_path: Path):
    hist_p, ledger_p, _, f1, _, _ = _make_fixture(tmp_path)
    f1.write_bytes(b"alpha = 999\n")
    with pytest.raises(IntegrityVerificationError, match="unauthorized_modifications"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_rejects_missing_protected_file(tmp_path: Path):
    hist_p, ledger_p, _, f1, _, _ = _make_fixture(tmp_path)
    f1.unlink()
    with pytest.raises(IntegrityVerificationError, match="missing="):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_rejects_unauthorized_revision_entry_unknown_path(tmp_path: Path):
    hist_p, ledger_p, ledger, *_ = _make_fixture(tmp_path)
    ledger["authorized_revisions"].append({
        "path": "pkg/evil.py",
        "revision_id": "rev-bad",
        "authorization_ref": "none",
        "original_sha256": "0" * 64,
        "revised_sha256": "1" * 64,
        "backup_path": "backups/b.py.orig",
    })
    ledger_p.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    with pytest.raises(IntegrityVerificationError, match="not present in historical manifest"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_rejects_wrong_original_hash_in_ledger(tmp_path: Path):
    hist_p, ledger_p, ledger, *_ = _make_fixture(tmp_path)
    ledger["authorized_revisions"][0]["original_sha256"] = "f" * 64
    ledger_p.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    with pytest.raises(IntegrityVerificationError, match="original_sha256 mismatch"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_rejects_tampered_backup(tmp_path: Path):
    hist_p, ledger_p, _, _, _, bak = _make_fixture(tmp_path)
    bak.write_bytes(b"tampered backup\n")
    with pytest.raises(IntegrityVerificationError, match="Tampered backup"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_rejects_modified_revised_file(tmp_path: Path):
    hist_p, ledger_p, _, _, f2, _ = _make_fixture(tmp_path)
    f2.write_bytes(b"beta = 3\n")
    with pytest.raises(IntegrityVerificationError, match="revision_hash_mismatches"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_rejects_tampered_historical_manifest(tmp_path: Path):
    hist_p, ledger_p, *_ = _make_fixture(tmp_path)
    hist_p.write_text(hist_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(IntegrityVerificationError, match="Historical manifest SHA-256 mismatch"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


def test_real_secondary_manifests_pass_revision_aware_integrity():
    from tests.revision_integrity import verify_secondary_manifest_ledger

    root = get_repo_root()
    results = verify_secondary_manifest_ledger(
        root,
        root / "ml_research" / "live_verification" / "manifests" / "authorized_revision_ledger_secondary.json",
    )
    assert len(results) == 2
    by_name = {r["manifest"]: r for r in results}
    assert by_name["v22_implementation_manifest.json"]["total_entries"] == 12
    assert by_name["v221_rev3_implementation_manifest.json"]["total_entries"] == 9
    assert all(r["ok"] is True for r in results)


def test_secondary_flat_manifest_rejects_unauthorized_edit(tmp_path: Path):
    from tests.revision_integrity import verify_flat_manifest_integrity

    f1 = tmp_path / "m" / "x.py"
    f1.parent.mkdir(parents=True, exist_ok=True)
    orig = b"x = 1\n"
    f1.write_bytes(orig)
    mp = tmp_path / "sec.json"
    mb = json.dumps({"files": [{"path": "m/x.py", "sha256": _sha(orig)}]}).encode("utf-8")
    mp.write_bytes(mb)

    # Unauthorized modification detected
    f1.write_bytes(b"x = 2\n")
    with pytest.raises(IntegrityVerificationError, match="unauthorized_modifications"):
        verify_flat_manifest_integrity(tmp_path, mp, "files", _sha(mb), [])


# --- Stage R5.1 B2 Strict Minimal-Container Integrity Tests (9 required cases) ---

def _make_105_file_fixture(tmp_path: Path):
    """Build a 105-file protected fixture (103 mounted + 2 unmounted-eligible) with no revisions."""
    items = []
    for i in range(105):
        rel = f"mounted/f_{i:03d}.py" if i < 103 else f"excl/secret_{i:03d}.env"
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        data = f"val = {i}\n".encode("utf-8")
        fp.write_bytes(data)
        items.append({"path": rel, "sha256": _sha(data)})
    hist_p = tmp_path / "hist105.json"
    hist_bytes = json.dumps({"total_files": 105, "files": {"all": items}}, indent=2).encode("utf-8")
    hist_p.write_bytes(hist_bytes)
    ledger_p = tmp_path / "ledger105.json"
    ledger_p.write_text(json.dumps({
        "historical_manifest_sha256": _sha(hist_bytes),
        "authorized_revisions": [],
    }, indent=2), encoding="utf-8")
    return hist_p, ledger_p, items


def test_b2_1_authorized_unmounted_files_pass_and_present_excluded_still_verified(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    (tmp_path / "excl/secret_103.env").unlink()
    # secret_104.env is PRESENT and in allowlist -> MUST STILL be verified
    res = verify_revision_aware_integrity(
        tmp_path, hist_p, ledger_p,
        allowed_unmounted_paths=["excl/secret_103.env", "excl/secret_104.env"],
    )
    assert res["ok"] is True
    assert res["authorized_unmounted_missing"] == 1
    assert res["unchanged_verified"] == 104

    # Tampering a PRESENT excluded file must FAIL!
    (tmp_path / "excl/secret_104.env").write_bytes(b"TAMPERED=1\n")
    with pytest.raises(IntegrityVerificationError, match="unauthorized_modifications"):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=["excl/secret_103.env", "excl/secret_104.env"],
        )


def test_b2_2_unexpected_missing_protected_file_fails(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    (tmp_path / "mounted/f_005.py").unlink()
    with pytest.raises(IntegrityVerificationError, match="mounted/f_005.py"):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=["excl/secret_103.env"],
        )


def test_b2_3_missing_required_mounted_file_fails_even_with_unmounted_allowlist(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    (tmp_path / "excl/secret_103.env").unlink()
    (tmp_path / "mounted/f_000.py").unlink()
    with pytest.raises(IntegrityVerificationError, match="mounted/f_000.py"):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=["excl/secret_103.env", "excl/secret_104.env"],
        )


def test_b2_4_arbitrary_exclusion_not_in_manifest_rejected(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    with pytest.raises(IntegrityVerificationError, match="Unauthorized exclusion path"):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=["mounted/not_in_manifest.py"],
        )


def test_b2_5_tampered_mounted_file_rejected(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    (tmp_path / "mounted/f_010.py").write_bytes(b"evil = True\n")
    with pytest.raises(IntegrityVerificationError, match="unauthorized_modifications"):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=["excl/secret_103.env"],
        )


def test_b2_6_incorrect_sha256_in_manifest_rejected(tmp_path: Path):
    hist_p, ledger_p, items = _make_105_file_fixture(tmp_path)
    items[0]["sha256"] = "a" * 64
    hb = json.dumps({"total_files": 105, "files": {"all": items}}, indent=2).encode("utf-8")
    hist_p.write_bytes(hb)
    ledger_p.write_text(json.dumps({
        "historical_manifest_sha256": _sha(hb),
        "authorized_revisions": [],
    }, indent=2), encoding="utf-8")
    with pytest.raises(IntegrityVerificationError, match="unauthorized_modifications"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p)


@pytest.mark.parametrize("bad_path", ["../.env", "excl/../mounted/f_000.py", "/etc/passwd", "C:\\Windows\\win.ini", ""])
def test_b2_7_path_normalization_and_traversal_rejected(tmp_path: Path, bad_path: str):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    with pytest.raises(IntegrityVerificationError):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=[bad_path],
        )


def test_b2_8_full_workspace_verification_without_exclusions_rejects_any_missing(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    (tmp_path / "excl/secret_103.env").unlink()
    with pytest.raises(IntegrityVerificationError, match="excl/secret_103.env"):
        verify_revision_aware_integrity(tmp_path, hist_p, ledger_p, allowed_unmounted_paths=None)


def test_b2_9_fails_on_single_missing_even_when_over_100_protected_files_pass(tmp_path: Path):
    hist_p, ledger_p, _ = _make_105_file_fixture(tmp_path)
    # 104 of 105 files exist and match SHA-256; 1 single file is missing with no allowlist entry
    (tmp_path / "mounted/f_102.py").unlink()
    with pytest.raises(IntegrityVerificationError, match="mounted/f_102.py"):
        verify_revision_aware_integrity(
            tmp_path, hist_p, ledger_p,
            allowed_unmounted_paths=[],
        )
