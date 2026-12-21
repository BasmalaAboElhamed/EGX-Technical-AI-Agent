"""
Strengthened R2/R4 offline Linux environment verification & Windows-vs-Linux parity script.
Preserves original `verify_linux_env.py` untouched as R1-B evidence.

Enforces nonzero exit status on any mandatory failure:
- `pip check` must succeed
- Required native imports (incl. cryptography._rust, google.genai) must succeed
- Active model members, equal weights, 71 features, CatBoost lazy-import checked
- Snapshot SHA-256 verified BEFORE inference
- Exact symbol-set equality (detects missing & extra outputs)
- Complete indicator key sets & 6-dimension risk key sets
- Non-finite value detection across all numeric outputs
- Full authoritative, provenance, feed_completeness, and bilingual explanation checks
- Explicitly supports `--expect-r3-calibration-semantics` flag for R4 post-R3 runs
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-r3-calibration-semantics", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []

    pip_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    if pip_check.returncode != 0:
        errors.append(f"pip check failed: {pip_check.stdout} {pip_check.stderr}")
    pip_list = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True)
    installed = json.loads(pip_list.stdout) if pip_list.returncode == 0 else []

    libgomp = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "libgomp1"], capture_output=True, text=True)
    libgomp_version = libgomp.stdout.strip() if libgomp.returncode == 0 else "unknown"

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
            "fastapi",
            "starlette",
        ]
    }
    for m, info in imports.items():
        if not info["ok"]:
            errors.append(f"Required import failed: {m} ({info.get('error')})")

    # Verify isolation: .env and prod DBs must NOT be mounted in hardened compose
    isolation = {
        "dotenv_mounted": (ROOT / ".env").exists(),
        "root_prod_db_mounted": (ROOT / "egx.sqlite3").exists(),
        "data_dir_mounted": (ROOT / "data").exists(),
        "git_dir_mounted": (ROOT / ".git").exists(),
        "win_venv_mounted": (ROOT / "ml_research" / "venv_ml_research").exists(),
    }

    from technical_agent_v221.llm.interpreter_v221 import build_gemini_response_schema_v221
    s_obj = build_gemini_response_schema_v221()
    dumped = s_obj.model_dump(exclude_none=True)
    gemini_schema_ok = (not ("additional_properties" in json.dumps(dumped))) and len(dumped.get("required") or []) == 6
    if not gemini_schema_ok:
        errors.append("Gemini response schema check failed.")

    from technical_agent_v2.tools.inference_v2 import DEFAULT_MODEL_DIR, V2ModelBundle
    t_load0 = time.perf_counter()
    bundle = V2ModelBundle(DEFAULT_MODEL_DIR)
    bundle_load_sec = round(time.perf_counter() - t_load0, 3)
    if bundle.active_members != ["lightgbm", "lightgbm_t3"]:
        errors.append(f"Unexpected active_members: {bundle.active_members}")
    if bundle.member_weights != {"lightgbm": 0.5, "lightgbm_t3": 0.5}:
        errors.append(f"Unexpected member_weights: {bundle.member_weights}")
    if len(bundle.feature_cols) != 71:
        errors.append(f"Unexpected feature count: {len(bundle.feature_cols)}")
    if bundle.cat_model is not None or "catboost" in sys.modules:
        errors.append("CatBoost unexpectedly loaded on inactive serving branch!")

    # Verify snapshot SHA-256 BEFORE inference
    snap_meta = json.loads((FRESH_DIR / "phaseC_snapshot_meta.json").read_text(encoding="utf-8"))
    snap_p = FRESH_DIR / "snapshots" / snap_meta["snapshot_file"]
    snap_sha_actual = sha256_file(snap_p)
    if snap_sha_actual != snap_meta["raw_sha256"]:
        errors.append(f"Snapshot SHA-256 mismatch: expected {snap_meta['raw_sha256']}, got {snap_sha_actual}")
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        sys.exit(1)

    snap = json.loads(snap_p.read_text(encoding="utf-8"))
    win_ref = json.loads((FRESH_DIR / "phaseC_v221_per_symbol_outputs.json").read_text(encoding="utf-8"))

    from technical_agent_v2.adapters.unified_loader import load_csv_history_context
    from technical_agent_v22.adapters.live_client_v22 import enrich_bar_provenance_v22
    from technical_agent_v221.agent import TechnicalAgentV221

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
    cold_load_sec = round(time.perf_counter() - t_ag0, 3)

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
    expected_syms = set(snap["universe"]["expected_registry_symbols"])
    ref_syms = set(win_ref.keys())
    lin_syms = set(lin_per_sym.keys())

    missing_syms = sorted((expected_syms | ref_syms) - lin_syms)
    extra_syms = sorted(lin_syms - (expected_syms | ref_syms))
    if missing_syms or extra_syms:
        errors.append(f"Symbol set mismatch: missing={missing_syms}, extra={extra_syms}")

    cat_mismatches = []
    prov_mismatches = []
    fc_mismatches = []
    expl_mismatches = []
    ind_key_mismatches = []
    risk_key_mismatches = []
    non_finite_hits = []
    num_diffs: dict[str, float] = {}
    max_abs_diff = 0.0
    authorized_cal_deltas = 0

    cat_fields = [
        "symbol", "as_of_date", "processing_status", "exclusion_reason",
        "prediction_eligibility", "production_decision_eligible",
        "prediction", "confidence_tier", "abstain_recommended",
        "cross_sectional_rank", "cross_sectional_cohort_size",
        "prob_flat_is_calibrated",
    ]
    num_fields = [
        "prob_raw", "prob_up_calibrated", "prob_down_calibrated",
        "prob_lgb_member_raw", "prob_t3_cond_member_raw",
        "member_disagreement_abs", "prob_flat_raw_diag",
    ]

    for sym in sorted(ref_syms & lin_syms):
        w, l = win_ref[sym], lin_per_sym[sym]
        for f in cat_fields:
            if w.get(f) != l.get(f):
                cat_mismatches.append({"symbol": sym, "field": f, "win": w.get(f), "lin": l.get(f)})
        # calibration_passes check (R3-aware!)
        if args.expect_r3_calibration_semantics:
            exp_cp = 1 if l["processing_status"] == "PREDICTED" else 0
            if l.get("calibration_passes") != exp_cp:
                cat_mismatches.append({"symbol": sym, "field": "calibration_passes", "exp": exp_cp, "lin": l.get("calibration_passes")})
            elif l.get("calibration_passes") != w.get("calibration_passes"):
                authorized_cal_deltas += 1
        else:
            if l.get("calibration_passes") != w.get("calibration_passes"):
                cat_mismatches.append({"symbol": sym, "field": "calibration_passes", "win": w.get("calibration_passes"), "lin": l.get("calibration_passes")})
        if w["finality_provenance"] != l["finality_provenance"] or w["price_provenance"] != l["price_provenance"]:
            prov_mismatches.append(sym)
        if w["feed_completeness"] != l["feed_completeness"]:
            fc_mismatches.append(sym)
        if w["processing_status"] != "PREDICTED":
            continue
        for f in num_fields:
            lv = l[f]
            if lv is None or not math.isfinite(float(lv)):
                non_finite_hits.append({"symbol": sym, "field": f, "val": lv})
                continue
            d = abs(float(lv) - float(w[f]))
            num_diffs[f] = max(num_diffs.get(f, 0.0), d)
            max_abs_diff = max(max_abs_diff, d)
        if set(w["indicators"].keys()) != set(l["indicators"].keys()):
            ind_key_mismatches.append(sym)
        else:
            for ik, wv in w["indicators"].items():
                lv = l["indicators"][ik]
                if wv is None and lv is None:
                    continue
                if lv is None or not math.isfinite(float(lv)):
                    non_finite_hits.append({"symbol": sym, "field": f"indicators.{ik}", "val": lv})
                    continue
                d = abs(float(lv) - float(wv))
                num_diffs[f"indicators.{ik}"] = max(num_diffs.get(f"indicators.{ik}", 0.0), d)
                max_abs_diff = max(max_abs_diff, d)
        wr, lr = w["risk"], l["risk"]
        if wr["category"] != lr["category"]:
            cat_mismatches.append({"symbol": sym, "field": "risk.category", "win": wr["category"], "lin": lr["category"]})
        wdims = {d["name"]: d for d in wr["dimensions"]}
        ldims = {d["name"]: d for d in lr["dimensions"]}
        if set(wdims.keys()) != set(ldims.keys()) or len(ldims) != 6:
            risk_key_mismatches.append(sym)
        else:
            for dn in wdims:
                for dk in ("raw_score", "weight", "weighted_contribution"):
                    lv = ldims[dn][dk]
                    if lv is None or not math.isfinite(float(lv)):
                        non_finite_hits.append({"symbol": sym, "field": f"risk.{dn}.{dk}", "val": lv})
                        continue
                    d = abs(float(lv) - float(wdims[dn][dk]))
                    num_diffs[f"risk.{dn}.{dk}"] = max(num_diffs.get(f"risk.{dn}.{dk}", 0.0), d)
                    max_abs_diff = max(max_abs_diff, d)
        rd = abs(float(lr["total_score"]) - float(wr["total_score"]))
        num_diffs["risk.total_score"] = max(num_diffs.get("risk.total_score", 0.0), rd)
        max_abs_diff = max(max_abs_diff, rd)
        if (w["interpretation"]["summary_en"] != l["interpretation"]["summary_en"]
                or w["interpretation"]["summary_ar"] != l["interpretation"]["summary_ar"]):
            expl_mismatches.append(sym)

    if cat_mismatches:
        errors.append(f"Categorical mismatches: {len(cat_mismatches)}")
    if prov_mismatches or fc_mismatches:
        errors.append(f"Provenance/feed_completeness mismatches: prov={len(prov_mismatches)}, fc={len(fc_mismatches)}")
    if ind_key_mismatches or risk_key_mismatches:
        errors.append(f"Key set mismatches: ind={len(ind_key_mismatches)}, risk={len(risk_key_mismatches)}")
    if expl_mismatches:
        errors.append(f"Explanation mismatches: {len(expl_mismatches)}")
    if non_finite_hits:
        errors.append(f"Non-finite values detected: {len(non_finite_hits)}")
    if max_abs_diff != 0.0:
        errors.append(f"Nonzero numerical difference detected: max_abs_diff={max_abs_diff}")

    sc = dict(Counter(o.processing_status for o in outs.values()))
    dirs = dict(Counter(o.prediction for o in outs.values() if o.processing_status == "PREDICTED"))
    out = {
        "ok": len(errors) == 0,
        "errors": errors,
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "libgomp1_version": libgomp_version,
            "uid": os.getuid(),
            "gemini_api_key_set": bool(os.environ.get("GEMINI_API_KEY")),
            "pip_check_rc": pip_check.returncode,
            "pip_check_stdout": pip_check.stdout.strip(),
            "installed_count": len(installed),
        },
        "isolation": isolation,
        "native_imports": imports,
        "gemini_schema_ok": gemini_schema_ok,
        "model_check": {
            "active_members": bundle.active_members,
            "member_weights": bundle.member_weights,
            "n_features": len(bundle.feature_cols),
            "cat_model_is_none": bundle.cat_model is None,
            "bundle_load_sec": bundle_load_sec,
        },
        "replay_summary": {
            "snapshot_file": snap_meta["snapshot_file"],
            "snapshot_sha_verified": True,
            "cold_load_sec": cold_load_sec,
            "replay_elapsed_sec": replay_elapsed_sec,
            "output_count": len(lin_per_sym),
            "missing_symbols": missing_syms,
            "extra_symbols": extra_syms,
            "predicted_count": sc.get("PREDICTED", 0),
            "excluded_count": len(lin_per_sym) - sc.get("PREDICTED", 0),
            "production_eligible_count": sum(1 for v in lin_per_sym.values() if v["production_decision_eligible"]),
            "direction_counts": dirs,
            "status_counts": sc,
            "calibration_passes_dist_predicted": dict(Counter(v["calibration_passes"] for v in lin_per_sym.values() if v["processing_status"] == "PREDICTED")),
            "calibration_passes_dist_excluded": dict(Counter(v["calibration_passes"] for v in lin_per_sym.values() if v["processing_status"] != "PREDICTED")),
            "authorized_r3_calibration_deltas": authorized_cal_deltas,
        },
        "parity": {
            "exact_categorical_match": len(cat_mismatches) == 0,
            "categorical_mismatch_count": len(cat_mismatches),
            "provenance_mismatch_count": len(prov_mismatches),
            "feed_completeness_mismatch_count": len(fc_mismatches),
            "indicator_key_mismatch_count": len(ind_key_mismatches),
            "risk_key_mismatch_count": len(risk_key_mismatches),
            "explanation_mismatch_count": len(expl_mismatches),
            "non_finite_count": len(non_finite_hits),
            "max_abs_diff": max_abs_diff,
            "nonzero_fields": {k: v for k, v in sorted(num_diffs.items()) if v > 0.0},
        },
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
