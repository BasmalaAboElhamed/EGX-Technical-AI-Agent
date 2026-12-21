"""
Regression tests for the authorized minimal CatBoost lazy-import remediation
in `technical_agent_v2/tools/inference_v2.py`.

All CatBoost unavailability checks mock `builtins.__import__` / `sys.modules`
and NEVER attempt to load the host-blocked `_catboost` native DLL.
"""
from __future__ import annotations

import builtins
import hashlib
import importlib
import json
import shutil
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL_DIR = ROOT / "technical_agent_v2" / "models" / "v2_0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _block_catboost(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Block any import of `catboost` (or submodules) and record attempted names."""
    attempted: list[str] = []
    real_import = builtins.__import__

    for key in list(sys.modules.keys()):
        if key == "catboost" or key.startswith("catboost."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "catboost" or name.startswith("catboost."):
            attempted.append(name)
            raise ImportError(
                "Mocked DLL load failed while importing _catboost: "
                "Application Control policy blocked this file."
            )
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    return attempted


def _make_manifest_override_dir(tmp_path: Path, active_members: list[str], member_weights: dict[str, float]) -> Path:
    """Create a temp model_dir symlinking/copying frozen artifacts with overridden manifest."""
    out = tmp_path / "model_dir"
    out.mkdir()
    for p in DEFAULT_MODEL_DIR.iterdir():
        if p.name == "model_manifest.json":
            data = json.loads(p.read_text(encoding="utf-8"))
            data["active_serving_members"] = active_members
            data["member_weights"] = member_weights
            (out / p.name).write_text(json.dumps(data, indent=2), encoding="utf-8")
        elif p.is_file():
            shutil.copy2(p, out / p.name)
    return out


def test_1_import_inference_v2_succeeds_when_catboost_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted = _block_catboost(monkeypatch)
    sys.modules.pop("technical_agent_v2.tools.inference_v2", None)
    mod = importlib.import_module("technical_agent_v2.tools.inference_v2")
    assert hasattr(mod, "V2ModelBundle")
    assert attempted == []


def test_2_default_bundle_init_skips_catboost_and_preserves_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted = _block_catboost(monkeypatch)
    from technical_agent_v2.tools.inference_v2 import V2ModelBundle

    bundle = V2ModelBundle()
    assert attempted == []
    assert bundle.cat_model is None
    assert bundle.active_members == ["lightgbm", "lightgbm_t3"]
    assert bundle.member_weights == {"lightgbm": 0.5, "lightgbm_t3": 0.5}
    assert len(bundle.feature_cols) == 71


def test_3_v221_agent_import_and_init_succeed_when_catboost_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted = _block_catboost(monkeypatch)
    from technical_agent_v221.agent import TechnicalAgentV221

    agent = TechnicalAgentV221(llm_client_override=None)
    assert agent is not None
    assert attempted == []


def test_4_default_predict_batch_runs_without_catboost(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted = _block_catboost(monkeypatch)
    from technical_agent_v2.tools.inference_v2 import V2ModelBundle

    bundle = V2ModelBundle()
    row = {col: 0.0 for col in bundle.feature_cols}
    preds = bundle.predict_batch([row, row])
    assert attempted == []
    assert len(preds) == 2
    for p in preds:
        assert 0.0 <= p["prob_up_calibrated"] <= 1.0
        assert abs((p["prob_up_calibrated"] + p["prob_down_calibrated"]) - 1.0) <= 1e-5
        assert p["prediction"] in ("UP", "DOWN")
        assert p["calibration_passes"] == 1
        assert p["probability_semantics"] == "P(UP | non-flat)"
        assert "prob_flat_raw_diag" in p


def test_5_init_fails_explicitly_when_catboost_active_and_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attempted = _block_catboost(monkeypatch)
    override_dir = _make_manifest_override_dir(
        tmp_path,
        active_members=["lightgbm", "catboost"],
        member_weights={"lightgbm": 0.5, "catboost": 0.5},
    )
    from technical_agent_v2.tools.inference_v2 import V2ModelBundle

    with pytest.raises(RuntimeError, match="CatBoost is required by active_serving_members"):
        V2ModelBundle(model_dir=override_dir)
    assert "catboost" in attempted


def test_6_predict_batch_fails_explicitly_when_catboost_active_but_not_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_catboost(monkeypatch)
    from technical_agent_v2.tools.inference_v2 import V2ModelBundle

    bundle = V2ModelBundle()
    bundle.active_members = ["lightgbm", "catboost"]
    bundle.member_weights = {"lightgbm": 0.5, "catboost": 0.5}
    bundle.cat_model = None
    row = {col: 0.0 for col in bundle.feature_cols}

    with pytest.raises(RuntimeError, match="CatBoost model is required by active_serving_members but not loaded"):
        bundle.predict_batch([row])


def test_7_catboost_loaded_and_weighted_when_active_and_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded_paths: list[str] = []

    class FakeCatBoostClassifier:
        def load_model(self, path: str) -> None:
            loaded_paths.append(path)

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            p1 = np.full((len(X),), 0.9, dtype=np.float64)
            return np.column_stack([1.0 - p1, p1])

    fake_mod = types.ModuleType("catboost")
    fake_mod.CatBoostClassifier = FakeCatBoostClassifier
    monkeypatch.setitem(sys.modules, "catboost", fake_mod)

    override_dir = _make_manifest_override_dir(
        tmp_path,
        active_members=["catboost"],
        member_weights={"catboost": 1.0},
    )
    from technical_agent_v2.tools.inference_v2 import V2ModelBundle

    bundle = V2ModelBundle(model_dir=override_dir)
    assert bundle.cat_model is not None
    assert len(loaded_paths) == 1
    assert loaded_paths[0].endswith("catboost_v2.cbm")

    row = {col: 0.0 for col in bundle.feature_cols}
    preds = bundle.predict_batch([row])
    assert len(preds) == 1
    assert abs(preds[0]["prob_raw"] - 0.9) <= 1e-6


def test_8_catboost_artifact_and_manifest_preserved() -> None:
    manifest = json.loads((DEFAULT_MODEL_DIR / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected_winner_pre_quarantine"] == "E1b_optuna_t3_equal"
    assert manifest["active_serving_members"] == ["lightgbm", "lightgbm_t3"]
    assert manifest["member_weights"] == {"lightgbm": 0.5, "lightgbm_t3": 0.5}

    cbm = DEFAULT_MODEL_DIR / "catboost_v2.cbm"
    assert cbm.exists()
    assert _sha256_file(cbm) == manifest["files_sha256"]["catboost_v2.cbm"].lower()
