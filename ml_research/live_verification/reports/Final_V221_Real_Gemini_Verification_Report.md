# Final Technical Agent V2.2.1 — Real Gemini Verification Report (Stage C)

**Generated:** `2026-12-20T21:47:23.301559+02:00` | **Rev3 Result:** **`PASS` (`source="llm"`, `grounding_passed=True`)**

## Revision History (Both Results Preserved Unmodified)
| Revision | Output File | Result | `source` | `fallback_reason` | Latency | Attempts / Retries |
|---|---|---|---|---|---:|---|
| `v2.2.1-rev2` | `final_v221_gemini_smoke_result.json` | **`FAIL`** (fallback `PASS`) | `deterministic_fallback` | `PROVIDER_ERROR:ClientError` | `347.8 ms` | `1 / 0` |
| `v2.2.1-rev3` | `final_v221_rev3_gemini_smoke_result.json` | **`PASS`** | **`llm`** | `None` | **`2542.47 ms`** | **`1 / 0`** |

> Note: Rev2's `additional_properties`/`default` schema incompatibility is a strongly supported hypothesis rather than a conclusively proven HTTP `400` diagnosis because rev2 did not retain the HTTP status code. Rev3 fixed schema compatibility with an explicit Gemini Developer API-compatible `types.Schema` and added sanitized HTTP/API status classification.

## Rev3 Real Gemini 2.5 Flash Output (`COMI`, `2026-12-20`, `client_override=None`)
- `request_started_utc`: `2026-12-20T19:43:42.993676+00:00` | `request_completed_utc`: `2026-12-20T19:43:48.792399+00:00`
- `e2e_elapsed_sec`: `5.797 s` | `det_elapsed_sec`: `2.756 s`
- `numerical_invariance_ok`: **`True`** | `sdk_timeout_ms`: `30000` | `sdk_retry_attempts`: `0` | `attempts_used`: `1`
- **EN:** Mixed technical signals frame COMI on 2026-12-20: Technical Agent v2.2.1 indicates DOWN (conditional P(UP | non-flat) 47.06%, direction probability 52.94%, confidence tier LOW), with notable offsetting evidence. Conflicting evidence: CONF:ret_1 (ret_1: 0.0101); CONF:ret_5 (ret_5: 0.0039). Supporting evidence: SUP:close_sma_20_ratio (close_sma_20_ratio: -0.0117). Heuristic 6-dim technical risk is 27.85/100 (LOW, policy=v2.2_conservative_temporal_dq10, finality_penalty=+10.0), NOT a probability of financial loss. Directional probabilities are conditional P(UP | non-flat), not unconditional forecasts. Raw uncalibrated P(FLAT) diagnostic is 6.63% (not calibrated). Price quality: VALID_UNVERIFIED_SEMANTICS (official close semantics are unverified). Finality source is REPO_TEMPORAL_RULE (eligibility=PROVISIONAL_DEV_ONLY; official exchange finality is NOT verified). Independent exchange-feed completeness is unverified (feed_complete=None).
- **AR:** تُظهر إشارات التحليل الفني تبايناً لسهم COMI بتاريخ 2026-12-20: يشير الوكيل الفني v2.2.1 إلى اتجاه DOWN (احتمال الصعود الشرطي P(UP | non-flat) المعاير 47.06%، واحتمال الاتجاه 52.94%، ومستوى الثقة LOW) مع وجود عوامل معارضة مؤثرة. الأدلة المعارضة: CONF:ret_1 (ret_1: 0.0101)؛ CONF:ret_5 (ret_5: 0.0039). الأدلة الداعمة: SUP:close_sma_20_ratio (close_sma_20_ratio: -0.0117). درجة المخاطر الفنية الاسترشادية السداسية 27.85/100 (LOW، السياسة=v2.2_conservative_temporal_dq10، عقوبة النهائية=+10.0)، وليست احتمال خسارة مالية. الاحتمالات الاتجاهية شرطية P(UP | non-flat) وليست توقعات غير مشروطة. تشخيص احتمال الثبات الخام غير المعاير 6.63% (غير معاير). جودة السعر: VALID_UNVERIFIED_SEMANTICS (دلالة سعر الإغلاق الرسمي غير موثقة). مصدر النهائية هو REPO_TEMPORAL_RULE (الأهلية=PROVISIONAL_DEV_ONLY؛ النهائية الرسمية للبورصة غير موثقة). اكتمال التغذية المستقلة للبورصة غير موثق.

This is historical snapshot numerical replay with **one** real external Gemini request — NOT fresh live market-data verification or proof of universal provider reliability.
