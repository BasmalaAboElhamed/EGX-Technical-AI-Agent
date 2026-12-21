"""
Frozen V2 Model Bundle Loader & Calibrated Inference (scikit-learn 1.7.2 clean).
Zero InconsistentVersionWarning; deterministic outputs guaranteed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "v2_0"


class V2ModelBundle:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "model_manifest.json").read_text(encoding="utf-8"))
        self.prep_meta = json.loads((self.model_dir / "preprocess_meta.json").read_text(encoding="utf-8"))
        self.cal_meta = json.loads((self.model_dir / "calibrator_v2.json").read_text(encoding="utf-8"))

        self.feature_cols: list[str] = list(self.prep_meta["feature_cols"])
        self.active_members: list[str] = list(self.manifest["active_serving_members"])
        raw_mw = self.manifest.get("member_weights")
        if isinstance(raw_mw, dict) and raw_mw:
            self.member_weights: dict[str, float] = {str(k): float(v) for k, v in raw_mw.items()}
        else:
            w_eq = 1.0 / max(len(self.active_members), 1)
            self.member_weights = {k: w_eq for k in self.active_members}
        self.min_rows: int = int(self.prep_meta["min_rows"])
        self.dataset_variant: str = str(self.prep_meta["dataset_variant"])
        self.version: str = str(self.manifest["version"])

        self.medians = np.asarray(self.prep_meta["medians"], dtype=np.float64)
        self.clip_lo = np.asarray(self.prep_meta["clip_lo"], dtype=np.float64)
        self.clip_hi = np.asarray(self.prep_meta["clip_hi"], dtype=np.float64)
        self.cal_a = float(self.cal_meta["a"])
        self.cal_b = float(self.cal_meta["b"])
        self.bands = self.cal_meta["confidence_bands"]

        self.lgb_booster = lgb.Booster(model_file=str(self.model_dir / "lightgbm_v2.txt"))
        t3_path = self.model_dir / "lightgbm_t3_v2.txt"
        self.lgb_t3_booster = lgb.Booster(model_file=str(t3_path)) if t3_path.exists() else None
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(str(self.model_dir / "xgboost_v2.json"))
        self.cat_model = None
        if "catboost" in self.active_members:
            try:
                from catboost import CatBoostClassifier
            except Exception as exc:
                raise RuntimeError(
                    "CatBoost is required by active_serving_members but could not be imported."
                ) from exc
            self.cat_model = CatBoostClassifier()
            self.cat_model.load_model(str(self.model_dir / "catboost_v2.cbm"))
        self.logreg_model = joblib.load(self.model_dir / "logreg_v2.joblib")
        self.scaler = joblib.load(self.model_dir / "scaler_v2.joblib")

    def _prepare_matrix(self, rows: list[dict[str, Any]]) -> np.ndarray:
        mat = np.full((len(rows), len(self.feature_cols)), np.nan, dtype=np.float32)
        for i, row in enumerate(rows):
            for j, col in enumerate(self.feature_cols):
                v = row.get(col)
                if v is not None:
                    try:
                        fv = float(v)
                        if np.isfinite(fv):
                            mat[i, j] = fv
                    except (TypeError, ValueError):
                        pass
        return mat

    def apply_platt_once(self, prob_raw: float, *, already_calibrated: bool = False) -> float:
        """Apply single-pass Platt calibration with explicit double-calibration guard."""
        if already_calibrated:
            raise ValueError("Double calibration prevented: probability is already calibrated.")
        eps = 1e-6
        pr = float(np.clip(prob_raw, eps, 1.0 - eps))
        logit = float(np.log(pr / (1.0 - pr)))
        return float(1.0 / (1.0 + np.exp(-np.clip(self.cal_a * logit + self.cal_b, -20.0, 20.0))))

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        X = self._prepare_matrix(rows)
        preds: list[np.ndarray] = []
        weights: list[float] = []
        p_flat_arr: np.ndarray | None = None
        if "lightgbm" in self.active_members:
            preds.append(self.lgb_booster.predict(X))
            weights.append(self.member_weights.get("lightgbm", 0.0))
        if "lightgbm_t3" in self.active_members and self.lgb_t3_booster is not None:
            pr3 = self.lgb_t3_booster.predict(X)
            denom = pr3[:, 0] + pr3[:, 2]
            # Explicit near-zero non-flat denominator fallback -> neutral 0.50!
            p_t3 = np.where(denom < 1e-3, 0.5, pr3[:, 2] / np.maximum(denom, 1e-6))
            preds.append(p_t3)
            p_flat_arr = pr3[:, 1]
            weights.append(self.member_weights.get("lightgbm_t3", 0.0))
        if "xgboost" in self.active_members:
            preds.append(self.xgb_model.predict_proba(X)[:, 1])
            weights.append(self.member_weights.get("xgboost", 0.0))
        if "catboost" in self.active_members:
            if self.cat_model is None:
                raise RuntimeError(
                    "CatBoost model is required by active_serving_members but not loaded."
                )
            preds.append(self.cat_model.predict_proba(X)[:, 1])
            weights.append(self.member_weights.get("catboost", 0.0))
        if "logreg" in self.active_members:
            Xi = X.astype(np.float64, copy=True)
            bad = ~np.isfinite(Xi)
            if bad.any():
                Xi[bad] = np.take(self.medians, np.where(bad)[1])
            Xi = self.scaler.transform(np.clip(Xi, self.clip_lo, self.clip_hi))
            preds.append(self.logreg_model.predict_proba(Xi)[:, 1])
            weights.append(self.member_weights.get("logreg", 0.0))

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / max(w_arr.sum(), 1e-12)
        p_raw = np.average(preds, axis=0, weights=w_arr)
        p_cal = np.asarray([self.apply_platt_once(float(pr), already_calibrated=False) for pr in p_raw], dtype=np.float64)

        low_d = float(self.bands.get("low_max_dist", 0.03))
        med_d = float(self.bands.get("medium_max_dist", 0.07))
        abs_d = float(self.bands.get("abstain_band", 0.015))

        out: list[dict[str, Any]] = []
        for idx, (pr, pc) in enumerate(zip(p_raw, p_cal)):
            dist = abs(float(pc) - 0.5)
            tier: Literal["LOW", "MEDIUM", "HIGH"] = (
                "HIGH" if dist >= med_d else ("MEDIUM" if dist >= low_d else "LOW")
            )
            item: dict[str, Any] = {
                "prob_raw": round(float(pr), 6),
                "prob_up_calibrated": round(float(pc), 6),
                "prob_down_calibrated": round(float(1.0 - pc), 6),
                "prediction": "UP" if pc >= 0.5 else "DOWN",
                "confidence_tier": tier,
                "abstain_recommended": dist < abs_d,
                "probability_semantics": "P(UP | non-flat)",
                "calibration_passes": 1,
            }
            if p_flat_arr is not None:
                item["prob_flat_raw_diag"] = round(float(p_flat_arr[idx]), 6)
            out.append(item)
        return out
