"""
Read-only V2.1 Inference Wrapper over the Frozen V2.0 Predictive Model Bundle.

Does NOT retrain, reserialize, or modify any artifact in `technical_agent_v2/models/v2_0/`.
Adds exact diagnostic outputs required by V2.1's 6-dim risk engine:
  - prob_lgb_member_raw
  - prob_t3_cond_member_raw
  - member_disagreement_abs
  - prob_flat_raw_diag (explicitly prob_flat_is_calibrated=False)
Guarantees bit-for-bit identical `prob_raw`, `prob_up_calibrated`, `prediction`,
`confidence_tier`, and `abstain_recommended` vs frozen V2.0!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from technical_agent_v2.tools.inference_v2 import DEFAULT_MODEL_DIR, V2ModelBundle


class V21InferenceAdapter:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        self.bundle = V2ModelBundle(model_dir=model_dir)
        self.min_rows = self.bundle.min_rows
        self.dataset_variant = self.bundle.dataset_variant
        self.version = self.bundle.version
        self.feature_cols = self.bundle.feature_cols

    def apply_platt_once(self, prob_raw: float, *, already_calibrated: bool = False) -> float:
        return self.bundle.apply_platt_once(prob_raw, already_calibrated=already_calibrated)

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        X = self.bundle._prepare_matrix(rows)

        p_lgb = self.bundle.lgb_booster.predict(X)
        pr3 = self.bundle.lgb_t3_booster.predict(X) if self.bundle.lgb_t3_booster is not None else None
        if pr3 is not None:
            denom = pr3[:, 0] + pr3[:, 2]
            p_t3 = np.where(denom < 1e-3, 0.5, pr3[:, 2] / np.maximum(denom, 1e-6))
            p_flat = pr3[:, 1]
        else:
            p_t3 = None
            p_flat = None

        w_lgb = float(self.bundle.member_weights.get("lightgbm", 0.5))
        w_t3 = float(self.bundle.member_weights.get("lightgbm_t3", 0.5))
        if p_t3 is not None:
            wt = max(w_lgb + w_t3, 1e-12)
            p_raw = (w_lgb * p_lgb + w_t3 * p_t3) / wt
        else:
            p_raw = p_lgb

        p_cal = np.asarray([self.apply_platt_once(float(pr), already_calibrated=False) for pr in p_raw], dtype=np.float64)
        low_d = float(self.bundle.bands.get("low_max_dist", 0.03))
        med_d = float(self.bundle.bands.get("medium_max_dist", 0.07))
        abs_d = float(self.bundle.bands.get("abstain_band", 0.015))

        out: list[dict[str, Any]] = []
        for idx, (pr, pc) in enumerate(zip(p_raw, p_cal)):
            dist = abs(float(pc) - 0.5)
            tier: Literal["LOW", "MEDIUM", "HIGH"] = (
                "HIGH" if dist >= med_d else ("MEDIUM" if dist >= low_d else "LOW")
            )
            pl_i = float(p_lgb[idx])
            pt3_i = None if p_t3 is None else float(p_t3[idx])
            pf_i = None if p_flat is None else float(p_flat[idx])
            dis = None if pt3_i is None else round(abs(pl_i - pt3_i), 6)
            out.append({
                "prob_raw": round(float(pr), 6),
                "prob_up_calibrated": round(float(pc), 6),
                "prob_down_calibrated": round(float(1.0 - pc), 6),
                "prediction": "UP" if pc >= 0.5 else "DOWN",
                "confidence_tier": tier,
                "abstain_recommended": dist < abs_d,
                "probability_semantics": "P(UP | non-flat)",
                "calibration_passes": 1,
                "prob_lgb_member_raw": round(pl_i, 6),
                "prob_t3_cond_member_raw": None if pt3_i is None else round(pt3_i, 6),
                "member_disagreement_abs": dis,
                "prob_flat_raw_diag": None if pf_i is None else round(pf_i, 6),
                "prob_flat_is_calibrated": False,
            })
        return out
