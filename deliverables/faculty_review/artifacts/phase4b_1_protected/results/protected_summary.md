# Phase-4B.1 — Protected Test Result (one-time, locked)

**Phase:** Phase-4B.1
**Kind:** PROTECTED_TEST_EVALUATION
**Dataset:** FinQA test split (`data/finqa_test.json`)
**Records:** n = 1147 (valid-program gate: 1144)
**Policy:** frozen before the test was opened (thresholds from calibration-fit only)
**Runner:** `tools/phase4b1_protected_eval.py evaluate --attest-locked-protocol`
**Frozen model SHA-256:** `1415ed044d15f978da1d4200b9d36637622b78adfb74902ca90b57ec37204301`
**Claim status:** `REQUIRES_METHODOLOGY_SIGNOFF` (runner sets `new_superiority_claim_justified = false`)

No training, no feature re-selection, and no threshold change were performed. Protected inputs were
produced by re-running the frozen E5 model through its exact Phase-3 inference path (4-bit base +
E5 LoRA adapter; validated 20/20 against frozen E5 outputs with mean-logprob difference 0.0) and
applying the Phase-4A feature pipeline.

## Primary comparison

| Method | ROC-AUC ↑ | Brier ↓ | ECE-10 ↓ | AURC ↓ | Sel. risk @80 ↓ | Coverage @80 |
|---|---:|---:|---:|---:|---:|---:|
| B1 raw likelihood | 0.5779 | 0.2860 | 0.2519 | 0.2571 | 0.3148 | 0.8003 |
| **I5_combined_sigmoid (frozen)** | **0.6397** | **0.2118** | **0.0282** | **0.2493** | **0.2898** | 0.8003 |
| Difference | +0.0618 | −0.0742 | −0.2238 | −0.0077 | **−0.0251 (−2.51 pp)** | — |

- **Pre-declared engineering gate** (≥ 2 pp lower selective risk @80 **and** lower AURC): **PASS**.
- **Descriptive paired bootstrap** (B1 − candidate selective risk @80): mean **+0.0250**, 95% CI
  **[+0.0076, +0.0425]** (positive favors candidate; descriptive, not confirmatory).

## Fixed-threshold operational policy (native operating points)

Thresholds frozen on calibration-fit, applied unchanged to the protected test.

| Method | Frozen threshold | Accepted | Realized coverage | Selective risk |
|---|---:|---:|---:|---:|
| B1 | 0.8464 | 922 | 80.4% | 0.3156 |
| I5 candidate | 0.6328 | 863 | 75.2% | 0.2839 |

**Nuance:** at the native frozen thresholds the candidate accepts ~5 pp fewer records (75.2% vs
80.4% coverage) at lower risk (0.2839 vs 0.3156). The coverage-matched @80 comparison is the primary,
pre-declared metric; the operating-point trade-off is reported so it is not hidden.

## Risk–coverage (requested coverage)

| Requested coverage | B1 selective risk | I5 selective risk |
|---:|---:|---:|
| 0.5 | 0.3258 | 0.2578 |
| 0.7 | 0.3250 | 0.2765 |
| 0.8 | 0.3148 | 0.2898 |
| 0.9 | 0.3214 | 0.3137 |
| 1.0 | 0.3409 | 0.3409 |

## Interpretation and limits

- Genuine protected-test evidence: policy frozen before the test, frozen model checksum verified,
  evaluator performed no fitting.
- The runner intentionally withholds the superiority claim; a separate methodology sign-off must
  review this result before manuscript "superiority"/"verifier-aware" language is used.
- Scope is **FinQA test only** (1147). This frozen risk model is FinQA-specific; FiQA is out of scope.
- Environment: model serialized with scikit-learn **1.9.1**, evaluated with **1.8.0**
  (`InconsistentVersionWarning`). On the dev holdout this reproduced saved scores to **5.6e-17**, so
  the drift is benign; the version is recorded in `provenance.json`.

## Files

- `protected_eval_summary.json` — full machine-readable result and provenance
- `protected_comparison.csv` — primary metrics per method
- `protected_risk_coverage.csv` — risk–coverage curve
- `protected_fixed_threshold_policy.csv` — native fixed-threshold operating points
- `protected_paired_bootstrap.csv` — descriptive paired bootstrap
- `provenance.json` — input/model checksums and environment
