# Experiment 4B.1 — Evidence-Grounded Verifier-Aware Risk Ranking

**Status:** `PASS_RESEARCH_AUDIT` + `PROTECTED_TEST_RUN` (engineering gate met; superiority
claim still `REQUIRES_METHODOLOGY_SIGNOFF`)
**Run mode:** `full` (698 calibration-fit / 185 reserved holdout) + one-time protected FinQA test (1147)
**Frozen candidate:** `I5_combined_sigmoid`
**Frozen model:** `artifacts/phase4b_1/models/I9_fit_only_selected.joblib`
**Model SHA-256:** `1415ed044d15f978da1d4200b9d36637622b78adfb74902ca90b57ec37204301`
**Freeze manifest:** `artifacts/phase4b_1/manifests/phase4b1_fit_only_freeze.json`
**Protected results:** `artifacts/phase4b_1_protected/results/`
**Review package:** `artifacts/phase4b_1/Phase4B_1_Review_Package.zip`

> This document records the Phase-4B.1 fit-only study **and** the subsequent one-time protected
> test. The protected test was opened **only after** the policy was frozen; it cleared the
> pre-declared engineering gate (see §8). The runner deliberately sets
> `new_superiority_claim_justified = false`, so a separate methodology sign-off is still required
> before any manuscript uses "superiority"/"verifier-aware" language. No semantic financial
> grounding is claimed (features are lexical/structural heuristics).

---

## 1. Objective

Test whether lightweight, **inference-available** financial grounding / program-verification
features improve the **ranking of erroneous-but-executable FinQA programs** relative to the
frozen likelihood-only method (B1) and the earlier grounding-aware method (B4).

- No SLM retraining. Only a small, low-capacity logistic risk estimator.
- Selection uses **calibration-fit only** (698 records); the 185-record validation holdout is
  **secondary and descriptive only** because it was already inspected in Phase-4B/4C.
- Primary metric: selective error at 80% target coverage with a valid-program gate.
  Tie-breakers: fit AURC, then fit Brier.

## 2. Inputs and provenance

| Input | Path | SHA-256 |
|---|---|---|
| Phase-4A package | `artifacts/phase4a/Phase4A_Review_Package.zip` | `9b792fcf0824d8b7e02f63e4588064411883da15a6dc5a611aa0b2c50c300b66` |
| Phase-4B package | `artifacts/phase4b_full/Phase4B_Review_Package.zip` | `5aa8e9ff550865655b13c42c98f2d92186e710143242e5589d52f3c8f0802cd7` |
| Optional Phase-3 deliverable | `deliverables/Phase3_TrustFin_Deliverable.zip` | used only for provenance |
| Question text (I3 heuristic) | Phase-2.1 validation JSONL | status: `OPTIONAL_KEYWORD_HEURISTIC_NOT_SEMANTIC_VERIFIER` |

Record counts: 883 FinQA (698 fit / 185 holdout), labels kept separate, `protected_tests_used: false`.

## 3. Fit-only results (698, nested-CV OOF)

Source: `artifacts/phase4b_1/tables/I5_I8_fit_oof_comparison.csv`

| Method | ROC-AUC ↑ | Brier ↓ | AURC ↓ | Sel. risk @80 ↓ | Cov. @80 |
|---|---:|---:|---:|---:|---:|
| **I5_combined** | 0.6686 | 0.1999 | 0.2176 | **0.2594** | 0.8009 |
| I8_no_provenance | 0.6671 | 0.2001 | 0.2208 | 0.2594 | 0.8009 |
| I8_no_truncation | 0.6680 | 0.2009 | **0.2149** | 0.2612 | 0.8009 |
| I8_no_relevance | 0.6412 | 0.2013 | 0.2379 | 0.2612 | 0.8009 |
| I3_operations | 0.6353 | 0.2045 | 0.2361 | 0.2665 | 0.8009 |
| I1_provenance | 0.6176 | 0.2061 | 0.2558 | 0.2683 | 0.8009 |
| I8_no_operations | 0.6469 | 0.2031 | 0.2213 | 0.2719 | 0.8009 |
| I2_relevance | 0.6109 | 0.2104 | 0.2353 | 0.2880 | 0.8009 |
| **I0_likelihood (B1 raw)** | 0.5845 | 0.2646 | 0.2390 | 0.2880 | 0.8009 |
| I4_truncation | 0.5715 | 0.2126 | 0.2730 | 0.2916 | 0.8009 |

**Fit engineering gate (2 pp lower selective risk and lower AURC): PASS.**
- Raw likelihood (B1) selective risk@80: **0.2880**
- `I5_combined` selective risk@80: **0.2594** → **−2.86 pp**
- AURC: **0.2390 → 0.2176**
- Fit paired bootstrap (B1 − candidate): **+0.0286**, 95% CI **[+0.0072, +0.0537]** (positive favors candidate).

## 4. Calibration (fit-only, reported separately)

Source: `artifacts/phase4b_1/tables/I6_calibration_comparison.csv`

| Method | Brier ↓ | ECE-10 ↓ | AURC ↓ | Sel. risk @80 ↓ |
|---|---:|---:|---:|---:|
| I0_likelihood | 0.2646 | 0.2270 | 0.2390 | 0.2880 |
| I5_combined | 0.1999 | 0.0362 | 0.2176 | 0.2594 |
| **I5_combined_sigmoid** | 0.2002 | 0.0462 | **0.2170** | **0.2594** |
| I1_provenance | 0.2061 | **0.0174** | 0.2558 | 0.2683 |
| I2_relevance_sigmoid | 0.2097 | 0.0133 | 0.2355 | 0.2844 |

Calibration and selection are **not** interchangeable: `I1_provenance` is the best-calibrated
family (ECE 0.017) yet ranks worse (AURC 0.256) than `I5_combined` (AURC 0.218). This mirrors
the Phase-4B finding that aggregate calibration ≠ risk ranking. Report the two separately.

## 5. Component ablations (fit-only)

Source: `artifacts/phase4b_1/tables/I8_feature_ablation.csv`

- Dropping **provenance** barely changes selective risk (0.2594) but worsens AURC (0.2176→0.2208).
- Dropping **truncation** slightly improves AURC (0.2149) but slightly worsens risk@80 (0.2612).
- Dropping **relevance** or **operations** degrades ranking more clearly (AURC 0.2379 / 0.2213).
- Interpretation is **correlational**; small observational data cannot establish causality or
  "semantic financial grounding". The I3 question features are keyword heuristics
  (`q_percent_word`, etc.), **not** a semantic verifier.

Fit subgroup audit (`analysis/I1_I4_fit_subgroup_audit.csv`) — descriptive only:
- `any_literal_unmatched=1` (n=16): exec accuracy **0.125** vs **0.695** when 0.
- `prompt_truncation_observed=1` (n=365): **0.649** vs **0.718** when 0.
- `has_division=1`: 0.697 vs 0.647 when 0; `has_table_operation=1` (n=21): 0.905.

## 6. Secondary holdout (185) — descriptive only, NOT a new test

Source: `artifacts/phase4b_1/tables/I9_secondary_holdout_comparison.csv`

| Method | ROC-AUC ↑ | Brier ↓ | AURC ↓ | Sel. risk @80 ↓ |
|---|---:|---:|---:|---:|
| B1_prior | 0.5456 | 0.2996 | 0.2847 | 0.3581 |
| B4_prior | 0.5510 | 0.2228 | 0.3244 | 0.3243 |
| **I9 candidate** | 0.7038 | 0.2085 | 0.2325 | **0.2838** |

Fixed-threshold operational policy (thresholds frozen on fit **before** holdout scores):
`tables/I9_secondary_fixed_threshold_policy.csv`

| Method | Frozen threshold | Holdout accepted | Realized coverage | Selective risk |
|---|---:|---:|---:|---:|
| B1_prior | 0.8464 | 152 | 82.16% | 0.3487 |
| I9 candidate | 0.6328 | 142 | 76.76% | **0.2676** |

Descriptive paired bootstrap (B1/B4 − candidate, fit 80% coverage):
`tables/I9_secondary_paired_bootstrap.csv`
- B1 − candidate = **0.0696**, 95% CI **[0.0203, 0.1149]**
- B4 − candidate = **0.0461**, 95% CI **[0.0000, 0.0878]**

> **These holdout numbers are descriptive only.** The 185-record holdout was inspected during
> Phase-4B/4C, so it is **not** an independent confirmation. It is recorded to show the direction
> of effect, not to support a claim.

## 7. Frozen policy

From `manifests/phase4b1_fit_only_freeze.json`:

- Candidate: `I5_combined_sigmoid` (32 features, sigmoid-calibrated logistic).
- Candidate threshold (fit-OOF): **0.6328**; B1 threshold (fit): **0.8464**.
- `new_superiority_claim_justified: false` — by design.
- `prior_B1_policy_remains_frozen: true`.
- `holdout_used_for_selection: false`, `protected_test_used: false` (this last field records the
  manifest's freeze-time state; the protected test was run **after** freezing and its own outputs
  live in `artifacts/phase4b_1_protected/results/`).

## 8. Protected test result (one-time, locked) — primary evidence

Run **once**, after the policy was frozen, via
`tools/phase4b1_protected_eval.py evaluate --attest-locked-protocol` on the protected FinQA test
split (`data/finqa_test.json`, 1147 records). Inputs were produced by re-running the frozen E5 model
through its exact Phase-3 inference path (**4-bit base + E5 LoRA adapter**) and applying the
Phase-4A feature pipeline. No training, no feature re-selection, no threshold change.

Source: `artifacts/phase4b_1_protected/results/protected_eval_summary.json`

| Method (protected FinQA test, n = 1147 / valid 1144) | ROC-AUC ↑ | Brier ↓ | ECE-10 ↓ | AURC ↓ | Sel. risk @80 ↓ |
|---|---:|---:|---:|---:|---:|
| B1 raw likelihood | 0.5779 | 0.2860 | 0.2519 | 0.2571 | 0.3148 |
| **I5_combined_sigmoid (frozen)** | **0.6397** | **0.2118** | **0.0282** | **0.2493** | **0.2898** |
| Difference | +0.0618 | −0.0742 | −0.2238 | −0.0077 | **−0.0251 (−2.51 pp)** |

- Pre-declared engineering gate (≥ 2 pp lower selective risk @80 **and** lower AURC): **PASS**.
- Descriptive paired bootstrap (B1 − candidate selective risk @80): **+0.0250**, 95% CI
  **[+0.0076, +0.0425]** (positive favors candidate). Source: `protected_paired_bootstrap.csv`.

Fixed-threshold operational policy (thresholds frozen on fit; **native** operating points):

| Method | Frozen threshold | Accepted | Realized coverage | Selective risk |
|---|---:|---:|---:|---:|
| B1 | 0.8464 | 922 | 80.4% | 0.3156 |
| I5 candidate | 0.6328 | 863 | 75.2% | 0.2839 |

**Nuance:** at the *native* frozen thresholds the candidate accepts ~5 pp fewer records
(75.2% vs 80.4% coverage) at lower risk (0.2839 vs 0.3156). The coverage-matched @80 comparison above
is the primary, pre-declared metric; the coverage trade-off is reported so the operating-point
difference is not hidden.

**Interpretation and limits**

- This is genuine protected-test evidence: policy frozen before the test was opened, frozen model
  checksum verified, evaluator performed no fitting.
- The evaluator deliberately records `new_superiority_claim_justified: false` /
  `claim_status: REQUIRES_METHODOLOGY_SIGNOFF`. The outcome is a **recorded positive result on the
  pre-declared engineering gate**, not an auto-ratified superiority claim.
- Scope is **FinQA test only** (1147). This frozen risk model is FinQA-specific; FiQA is out of
  scope for it.
- Environment caveat: model serialized with scikit-learn **1.9.1**, evaluated with **1.8.0**
  (`InconsistentVersionWarning`). On the dev holdout this reproduced saved scores to **5.6e-17**, so
  the drift is benign; the version is recorded in `results/provenance.json`.
- E5 reproduction fidelity: validated on a 20-record sample — the 4-bit base + adapter matched the
  frozen E5 outputs **20/20** with mean-logprob difference **0.0** (the merged bf16 export did *not*:
  7/20), so the protected `source_likelihood` is on the frozen scale.

## 9. Decision

- **Phase-4B.1 is complete through the one-time protected test.** On the protected FinQA test the
  frozen candidate cleared the pre-declared engineering gate (−2.51 pp selective risk @80 and lower
  AURC; descriptive bootstrap CI excludes 0).
- The result **supports** carrying `I5_combined_sigmoid` forward, but the *superiority claim* stays
  `REQUIRES_METHODOLOGY_SIGNOFF` — the runner intentionally withholds it pending review.
- **Do not** retune on the protected results; the one-time test has now been used.
- **Do not** claim semantic financial grounding was verified; full semantic grounding is `false`
  (features are lexical/structural heuristics).
- FinTrust 7-dimension protocol: `PENDING_SEPARATE_EVALUATOR_VALIDATION` (narrow the paper scope
  unless a separate evaluator validates it).

## 10. Reproducibility note (verified)

The frozen model was serialized with **scikit-learn 1.9.1**; the current environment reports
**1.8.0** and emits `InconsistentVersionWarning` on load. To check whether this matters, the locked
evaluator (`tools/phase4b1_protected_eval.py`) rebuilt the dev features from the Phase-4A package
with the real question file (`artifacts/phase2_1/datasets/validation.jsonl`) and re-scored the 185
holdout records with the frozen model:

- **Max absolute difference vs the notebook's saved holdout scores: 5.6e-17 (machine precision).**
- Correlation 1.0; the feature rebuild is byte-faithful.

So the version warning is **benign for this model today**, but the pinned version should still be
recorded for the protected run. `tools/phase4b1_protected_eval.py` records the environment and can
enforce the version with `--strict-sklearn` (requires `scikit-learn==1.9.1`).

## 11. Remaining work (post-protected-test)

The one-time protected test has now been **run** (see §8). Remaining items are review and
publication, not new inference:

1. **Methodology sign-off** on `artifacts/phase4b_1_protected/results/protected_eval_summary.json`
   before the manuscript uses "superiority"/"verifier-aware" language — the runner intentionally
   withholds the claim.
2. **Pinned-environment rerun** (scikit-learn 1.9.1) is optional; the current 1.8.0 run reproduces
   dev scores to machine precision, so this is a provenance nicety, not a correctness blocker.
3. **FiQA** is out of scope for this frozen FinQA risk model (would need its own features/model).
4. **Finalize or narrow FinTrust scope**, then update the manuscript Results section with the
   protected numbers (positive outcome, reported with uncertainty and the coverage-trade-off caveat).

## 12. Artifacts

```
artifacts/phase4b_1/
  manifests/  source_fingerprints.json  feature_contract.json  phase4b1_fit_only_freeze.json
              phase4b1_readiness.json  phase4c_candidate_handoff.json  I5_inner_regularization_choices.json
              I9_fit_bootstrap.json
  tables/     I5_I8_fit_oof_comparison.csv  I6_calibration_comparison.csv
              I7_risk_coverage_fit.csv  I8_feature_ablation.csv
              I9_secondary_holdout_comparison.csv  I9_secondary_fixed_threshold_policy.csv
              I9_secondary_holdout_risk_coverage.csv  I9_secondary_paired_bootstrap.csv
  analysis/   I1_I4_fit_subgroup_audit.csv
  predictions/ I5_fit_oof_scores.csv  I9_secondary_holdout_scores.csv
  models/     I9_fit_only_selected.joblib
  plots/      I7_risk_coverage_fit.png
  Phase4B_1_Review_Package.zip

artifacts/phase3_test/predictions/
  E5_test.csv               protected FinQA E5 predictions (4-bit base + adapter, frozen path)
  E5_test.log

artifacts/phase4b_1_protected/
  package.zip               protected Phase-4A/4B interface (features/labels/A3/A4/questions)
  results/                  protected_comparison.csv  protected_risk_coverage.csv
                            protected_fixed_threshold_policy.csv  protected_paired_bootstrap.csv
                            protected_eval_summary.json  provenance.json
```

Locked runner: `tools/phase4b1_protected_eval.py` (tests: `tools/test_phase4b1_protected_eval.py`).
Protected-input producers: `tools/phase3_e5_predict.py`, `tools/phase4a_features.py`,
`tools/build_phase4a_package.py` (tests: `tools/test_phase4a_features.py`).
