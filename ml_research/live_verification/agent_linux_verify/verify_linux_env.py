"""
Offline Linux environment verification & Windows-vs-Linux deterministic parity replay
for TechnicalAgentV221 Rev3 (Stage R1-B).
Runs strictly offline (network_mode=none), use_llm=False, zero GEMINI_API_KEY,
read-only workspace mount at /workspace. Outputs JSON to stdout.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/workspace")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FRESH_DIR = ROOT / "ml_research" / "live_verification" / "v221_fresh_2026-12-21"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest().lower()


def try_import(mod_name: str) -> dict:
    t0 = time.perf_counter()
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", None)
        return {"ok": True, "version": str(ver) if ver is not None else None, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


def main() -> None:
    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    pip_list = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True)
    installed = json.loads(pip_list.stdout) if pip_list.returncode == 0 else []

    # 1. Native imports
    imports = {
        m: try_import(m)
        for m in [
            "cryptography",
            "cryptography.hazmat.bindings._rust",
            "google.genai",
            "google.auth",
            "pydantic",
            "pydantic_core",
            "lightgbm",
            "xgboost",
            "sklearn",
            "langgraph",
        ]
    }
    catboost_present = "catboost" in sys.modules or try_import("catboost")["ok"]

    # 2. Gemini response schema construction (zero network / zero API key)
    gemini_schema_check = {}
    try:
        from technical_agent_v221.llm.interpreter_v221 import build_gemini_response_schema_v221
        s_obj = build_gemini_response_schema_v221()
        dumped = s_obj.model_dump(exclude_none=True)
        gemini_schema_check = {
            "ok": True,
            "top_level_keys": sorted(dumped.keys()),
            "required_fields": list(dumped.get("required") or []),
            "has_additional_properties": "additional_properties" in json.dumps(dumped),
        }
    except Exception as exc:
        gemini_schema_check = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # 3. Frozen model loading + CatBoost lazy-import check
    from technical_agent_v2.tools.inference_v2 import DEFAULT_MODEL_DIR, V2ModelBundle
    t_load0 = time.perf_counter()
    bundle = V2ModelBundle(DEFAULT_MODEL_DIR)
    bundle_load_sec = round(time.perf_counter() - t_load0, 3)
    model_check = {
        "ok": True,
        "version": bundle.version,
        "active_members": bundle.active_members,
        "member_weights": bundle.member_weights,
        "n_features": len(bundle.feature_cols),
        "cat_model_is_none": bundle.cat_model is None,
        "catboost_installed_or_loaded": catboost_present,
        "lgb_loaded": bundle.lgb_booster is not None,
        "lgb_t3_loaded": bundle.lgb_t3_booster is not None,
        "bundle_load_sec": bundle_load_sec,
    }

    # 4. Deterministic Dec 21 Phase C replay vs accepted Windows outputs
    from technical_agent_v2.adapters.unified_loader import load_csv_history_context
    from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
    from technical_agent_v221.agent import TechnicalAgentV221

    snap_meta = json.loads((FRESH_DIR / "phaseC_snapshot_meta.json").read_text(encoding="utf-8"))
    snap_p = FRESH_DIR / "snapshots" / snap_meta["snapshot_file"]
    snap_sha_ok = sha256_file(snap_p) == snap_meta["raw_sha256"]
    snap = json.loads(snap_p.read_text(encoding="utf-8"))
    win_ref = json.loads((FRESH_DIR / "phaseC_v221_per_symbol_outputs.json").read_text(encoding="utf-8"))

    bars = {}
    for r in snap["latest_rows"]:
        sym = str(r.get("symbol", "")).upper().strip()
        if not sym:
            continue
        bars[sym] = enrich_bar_provenance_v22({
            "symbol": sym,
            "trade_date": str(r.get("trade_date") or "")[:10],
            "open": r.get("open"),
            "open_observed": r.get("open_observed"),
            "high": r.get("high"),
            "low": r.get("low"),
            "close": r.get("close"),
            "last_price": r.get("last_price"),
            "previous_close": r.get("previous_close"),
            "volume": r.get("volume"),
            "traded_value": r.get("traded_value"),
            "number_of_trades": r.get("number_of_trades"),
            "currency": str(r.get("currency") or "UNKNOWN").upper(),
            "is_final": r.get("is_final"),
            "source_timestamp": r.get("source_timestamp"),
            "source": "egx_beta_fastapi",
        })

    hist = load_csv_history_context(max_trade_date=snap["latest_trade_date"])

    t_ag0 = time.perf_counter()
    agent = TechnicalAgentV221(llm_client_override=None)
    agent_cold_load_sec = round(time.perf_counter() - t_ag0, 3)

    t_rp0 = time.perf_counter()
    res = agent.analyze_snapshot(
        as_of_date=snap["latest_trade_date"],
        expected_universe=snap["universe"]["expected_registry_symbols"],
        hist_by_symbol=hist,
        live_bars_by_symbol=bars,
        status_meta=snap["status"],
        captured_at_utc=snap["captured_at_utc"],
        evaluation_datetime_utc=snap["captured_at_utc"],
        use_llm=False,
        llm_provider="deterministic",
    )
    replay_elapsed_sec = round(time.perf_counter() - t_rp0, 3)

    outs = res["outputs_by_symbol"]
    lin_per_sym = {s: o.model_dump() for s, o in sorted(outs.items())}
    sc = dict(Counter(o.processing_status for o in outs.values()))
    dirs = dict(Counter(o.prediction for o in outs.values() if o.processing_status == "PREDICTED"))

    # Exhaustive parity comparison vs Windows Phase C outputs
    cat_mismatches = []
    num_diffs: dict[str, float] = {}
    num_nonzero_fields = []
    expl_mismatches = []
    prov_mismatches = []
    max_abs_diff = 0.0

    cat_fields = [
        "symbol", "as_of_date", "processing_status", "exclusion_reason",
        "prediction_eligibility", "production_decision_eligible",
        "prediction", "confidence_tier", "abstain_recommended",
        "cross_sectional_rank", "cross_sectional_cohort_size",
        "calibration_passes", "prob_flat_is_calibrated",
    ]
    num_fields = [
        "prob_raw", "prob_up_calibrated", "prob_down_calibrated",
        "prob_lgb_member_raw", "prob_t3_cond_member_raw",
        "member_disagreement_abs", "prob_flat_raw_diag",
    ]

    for sym in sorted(win_ref.keys()):
        w = win_ref[sym]
        l = lin_per_sym[sym]
        for f in cat_fields:
            if w.get(f) != l.get(f):
                cat_mismatches.append({"symbol": sym, "field": f, "win": w.get(f), "lin": l.get(f)})
        if w["finality_provenance"] != l["finality_provenance"]:
            prov_mismatches.append({"symbol": sym, "field": "finality_provenance"})
        if w["price_provenance"] != l["price_provenance"]:
            prov_mismatches.append({"symbol": sym, "field": "price_provenance"})
        if w["processing_status"] != "PREDICTED":
            continue
        for f in num_fields:
            d = abs(float(l[f]) - float(w[f]))
            num_diffs[f] = max(num_diffs.get(f, 0.0), d)
            if d > max_abs_diff:
                max_abs_diff = d
            if d != 0.0:
                num_nonzero_fields.append({"symbol": sym, "field": f, "win": w[f], "lin": l[f], "diff": d})
        for ik, wv in w["indicators"].items():
            lv = l["indicators"].get(ik)
            if wv is None and lv is None:
                continue
            d = abs(float(lv) - float(wv))
            key = f"indicators.{ik}"
            num_diffs[key] = max(num_diffs.get(key, 0.0), d)
            if d > max_abs_diff:
                max_abs_diff = d
            if d != 0.0:
                num_nonzero_fields.append({"symbol": sym, "field": key, "win": wv, "lin": lv, "diff": d})
        # Risk
        wr, lr = w["risk"], l["risk"]
        if wr["category"] != lr["category"]:
            cat_mismatches.append({"symbol": sym, "field": "risk.category", "win": wr["category"], "lin": lr["category"]})
        rd = abs(float(lr["total_score"]) - float(wr["total_score"]))
        num_diffs["risk.total_score"] = max(num_diffs.get("risk.total_score", 0.0), rd)
        if rd > max_abs_diff:
            max_abs_diff = rd
        if rd != 0.0:
            num_nonzero_fields.append({"symbol": sym, "field": "risk.total_score", "win": wr["total_score"], "lin": lr["total_score"], "diff": rd})
        wdims = {d["name"]: d for d in wr["dimensions"]}
        ldims = {d["name"]: d for d in lr["dimensions"]}
        for dname, wd in wdims.items():
            ld = ldims[dname]
            for dk in ("raw_score", "weight", "weighted_contribution"):
                d = abs(float(ld[dk]) - float(wd[dk]))
                key = f"risk.{dname}.{dk}"
                num_diffs[key] = max(num_diffs.get(key, 0.0), d)
                if d > max_abs_diff:
                    max_abs_diff = d
                if d != 0.0:
                    num_nonzero_fields.append({"symbol": sym, "field": key, "win": wd[dk], "lin": ld[dk], "diff": d})
        # Explanations
        if (w["interpretation"]["summary_en"] != l["interpretation"]["summary_en"]
                or w["interpretation"]["summary_ar"] != l["interpretation"]["summary_ar"]):
            expl_mismatches.append(sym)

    out = {
        "environment": {
            "python_version": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "uid": os.getuid() if hasattr(os, "getuid") else None,
            "gemini_api_key_set": bool(os.environ.get("GEMINI_API_KEY")),
            "pip_check_rc": pip_check.returncode,
            "pip_check_stdout": pip_check.stdout.strip(),
            "pip_check_stderr": pip_check.stderr.strip(),
            "installed_count": len(installed),
            "installed_packages": installed,
        },
        "native_imports": imports,
        "gemini_schema_check": gemini_schema_check,
        "model_check": model_check,
        "replay_summary": {
            "snapshot_file": snap_meta["snapshot_file"],
            "snapshot_sha_verified": snap_sha_ok,
            "agent_cold_load_sec": agent_cold_load_sec,
            "replay_elapsed_sec": replay_elapsed_sec,
            "output_count": len(lin_per_sym),
            "predicted_count": sc.get("PREDICTED", 0),
            "excluded_count": len(lin_per_sym) - sc.get("PREDICTED", 0),
            "production_eligible_count": sum(1 for v in lin_per_sym.values() if v["production_decision_eligible"]),
            "direction_counts": dirs,
            "status_counts": sc,
        },
        "windows_vs_linux_parity": {
            "exact_categorical_match": len(cat_mismatches) == 0,
            "categorical_mismatch_count": len(cat_mismatches),
            "categorical_mismatches_sample": cat_mismatches[:20],
            "provenance_mismatch_count": len(prov_mismatches),
            "explanation_mismatch_count": len(expl_mismatches),
            "explanation_mismatches_sample": expl_mismatches[:20],
            "max_abs_diff": max_abs_diff,
            "nonzero_diff_count": len(num_nonzero_fields),
            "nonzero_diffs_sample": num_nonzero_fields[:20],
            "per_field_max_abs_diff": {k: v for k, v in sorted(num_diffs.items()) if v > 0.0},
        },
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
