# TrustFin-SLM — Results Summary for Faculty Review

**Project:** TrustFin-SLM — Execution-Verified and Confidence-Aware Small Language Models for Financial Tasks
**Team:** Mehta Heet Hitesh (24CE064) · Patel Krish Hiteshkumar (24CE084) · Patel Aryan D (D25CE158)
**Department:** U & P U. Patel Department of Computer Engineering, CSPIT, CHARUSAT
**Prepared:** 2026-12-07

> This summary is written to be accurate rather than flattering. It states what is established,
> what is development-only, and what is still pending. The one-time protected test has now been run
> and is reported with its caveats; "superiority" wording still awaits a separate methodology sign-off.

---

## 1. One-paragraph summary

We fine-tuned a small open model (Qwen3-1.7B) to emit **executable financial programs** and answers
for FinQA, and continuous sentiment for FiQA (Phase 3, frozen as **E5**). Under a required
`PROGRAM:` / `ANSWER:` contract, E5 executes correctly on **67.5%** of FinQA validation examples
versus **0%** for the base model, with far better calibration (ECE **0.235** vs **0.943**). We then
built a **risk / abstention layer** (Phase 4B/4C) that ranks which executed answers to trust, and a
**Phase-4B.1** evidence-and-verification risk model that improves fit-only ranking over raw
likelihood. A deterministic wrapper supplies the actual safety (injection, PII, units, grounding).
The honest claim is about **verifiability, calibration, grounding and gated abstention — not raw
intelligence**. The one-time **protected test is now run** on FinQA (n = 1147): the frozen candidate
lowers selective risk @80 by **2.51 pp** with lower AURC, meeting the pre-declared engineering gate;
a methodology sign-off is still required before any "superiority" wording.

---

## 2. Frozen headline results (Phase 3, validation n = 883 FinQA)

| Metric | Base zero-shot | Base few-shot | **E5 (frozen)** |
|---|---:|---:|---:|
| Parse success | 1.36% | 0.00% | **100.00%** |
| Written-answer accuracy | 0.45% | 0.00% | **37.60%** |
| Program accuracy | 0.00% | 0.00% | **61.16%** |
| Execution accuracy | 0.00% | 0.00% | **67.50%** |
| Invalid-program rate | n/a | n/a | **0.34%** |
| ECE (calibration) | 0.943 | 0.942 | **0.235** |
| Brier (execution correctness) | 0.890 | 0.888 | **0.272** |
| Selective risk @ 80% coverage | 1.000 | 1.000 | **0.303** |
| AURC | 0.999 | 0.999 | **0.249** |

FiQA sentiment (validation, n = 117): MAE **0.130** (base zero-shot 0.501), R² **0.730** (base −1.787).

Efficiency: E5 mean latency **1.18 s** vs base **3.40 s** (~2.9× faster end-to-end), because it
emits a compact program instead of prose.

Key nuance: the **written answer is not the same as the executed answer** — execution is right but
the written prose is wrong on ~30% of rows. Trust comes from executing the program, not reading the
sentence. This is why the system reports the executed value.

---

## 3. Phase-4B / 4C — risk selection and protocol (frozen)

- **Phase-4B:** `PASS_FROZEN`. Fit-only selection on 698 FinQA chose **B1 raw likelihood** by the
  pre-declared primary metric (AURC). B4 had the best aggregate calibration (lowest Brier/ECE) but
  the weakest risk–coverage ranking — a clean example that *calibration ≠ selection*.
- **Phase-4C:** `PASS_METHODOLOGY_FROZEN`. C1–C10 artifacts and gates were produced. This freezes the
  **methodology/protocol**, not a scientific superiority claim. The frozen full system matches B1 on
  the already-inspected holdout.
- The 185-record FinQA holdout and 25-record FiQA holdout are **already inspected**; they are not
  independent confirmation. The unbiased evaluation is the **protected test with policy fixed in
  advance**, which has now been run (FinQA, §4).

---

## 4. Phase-4B.1 — evidence-grounded risk ranking (fit-only + protected test)

**Status:** `PASS_RESEARCH_AUDIT` + `PROTECTED_TEST_RUN` — candidate `I5_combined_sigmoid` selected on
**calibration-fit only** (698 records), frozen before the holdout was scored; the frozen policy was
then evaluated once on the protected FinQA test (§ below).

| Method (fit-only, 698) | ROC-AUC ↑ | Brier ↓ | AURC ↓ | Sel. risk @80 ↓ |
|---|---:|---:|---:|---:|
| Raw likelihood (B1) | 0.5845 | 0.2646 | 0.2390 | 0.2880 |
| **I5 combined (selected)** | **0.6733** | **0.2002** | **0.2170** | **0.2594** |
| Difference | +0.0888 | −0.0644 | −0.0220 | **−0.0286** |

Fit-only bootstrap 95% interval on the selective-risk gain: **[+0.0072, +0.0537]**.

On the **previously inspected** 185-record holdout (descriptive only, not a new test): candidate AUC
**0.704**, Brier **0.208**, selective risk @80 **0.284** vs B1 **0.358** and B4 **0.324**.

**What this means:** the candidate clears the pre-declared fit-only engineering gate.

#### Protected test (one-time, locked) — run

The frozen policy was evaluated **once** on the protected FinQA test split (n = 1147, valid 1144)
after freezing; no training, no threshold change, no feature re-selection.

| Method (protected FinQA test) | ROC-AUC ↑ | Brier ↓ | ECE-10 ↓ | AURC ↓ | Sel. risk @80 ↓ |
|---|---:|---:|---:|---:|---:|
| B1 raw likelihood | 0.5779 | 0.2860 | 0.2519 | 0.2571 | 0.3148 |
| **I5_combined_sigmoid (frozen)** | **0.6397** | **0.2118** | **0.0282** | **0.2493** | **0.2898** |
| Difference | +0.0618 | −0.0742 | −0.2238 | −0.0077 | **−2.51 pp** |

- Pre-declared engineering gate (≥ 2 pp lower selective risk @80 **and** lower AURC): **PASS**.
- Descriptive paired bootstrap (B1 − candidate): **+0.0250**, 95% CI **[+0.0076, +0.0425]**.
- **Nuance:** at the *native* frozen thresholds the candidate accepts ~75.2% coverage (vs B1 80.4%)
  at lower risk (0.2839 vs 0.3156); the coverage-matched @80 metric above is the primary comparison.
- The runner still sets `new_superiority_claim_justified: false`; a methodology sign-off is required
  before manuscript "superiority" language. Scope is FinQA only (FinQA-specific model).

---

## 5. Phase-6 — safety adapter (measured, not release-grade)

A separate S1 safety adapter learns the decision contract (parse **1.000**) and passes **4 of 6**
safety gates; it **fails** action accuracy (**0.837** vs 0.95 target) and unit accuracy (**0.033**
vs 0.90) on held-out templates. The deterministic **wrapper** catches those failures. Correct claim:
the **pipeline** is gated, not that the adapter is safe.

---

## 6. What we can and cannot claim

| Claim | Supported? | Evidence |
|---|---|---|
| E5 turns uncheckable prose into an executable, auditable contract | ✅ Yes | 100% contract, 67.5% execution (validation) |
| Execution reporting beats trusting the written answer | ✅ Yes | ~30 pp gap, execution-vs-written analysis |
| The risk layer enables gated abstention | ✅ Yes (validation/fit-only) | risk–coverage curves, selective risk @80 |
| Phase-4B.1 candidate improves ranking | ✅ Yes (protected) | −2.51 pp selective risk @80, lower AURC, on frozen one-time protected test |
| The pipeline resists injection / PII / bad units | ✅ Yes (wrapper) | live probe + wrapper replay |
| "Verifier-aware / confidence-aware is superior" | ⚠️ Protected gate met | protection test passed; claim pending methodology sign-off |
| FinTrust 7 dimensions evaluated | ❌ Not verified | protocol pending / narrow scope |
| Protected-test performance | ✅ Run (FinQA n = 1147) | gate PASS; FiQA out of scope for this model |

---

## 7. Honest limitations

1. Protected test is now evaluated on **FinQA only**; the frozen risk model is FinQA-specific and FiQA
   is out of scope. At the native frozen thresholds the candidate trades ~5 pp coverage for lower risk.
2. Risk layer is not deployment-calibrated; threshold frozen on 698 records, coverage can drift.
3. E5 is a task adapter, not safety-tuned; the Phase-6 adapter is measured but not release-grade.
4. Percentage/unit handling is the biggest model weakness (wrapper gate only).
5. Live probe is small (n = 22) and synthetic — diagnostic, not a benchmark.
6. Lexical provenance features are heuristics, not a semantic financial verifier.
7. No causal claim — fine-tuning + pipeline gains are associations on this evidence set.
8. FinTrust multi-dimension scope remains `PENDING` unless a separate evaluator validates it.

---

## 8. Evidence / deliverables index

| Item | Location |
|---|---|
| Trust report (consolidated) | `trust.md` |
| Full experiment report | `docs/REPORT.md` |
| Phase-3 freeze | `artifacts/phase3/manifests/phase3_freeze.json` |
| Phase-4B/4C verification guide + results | `docs/TrustFin_Phase4B_Phase4C_Verification_and_Student_Research_Guide (1).docx` |
| Phase-4B.1 experiment record | `docs/exp_4B1.md` |
| Phase-4B.1 review package | `artifacts/phase4b_1/Phase4B_1_Review_Package.zip` |
| Phase-4B.1 locked protected runner | `tools/phase4b1_protected_eval.py` (+ tests) |
| Phase-2.1 deliverable | `deliverables/Phase2_1_TrustFin_Deliverable.zip` |
| Phase-3 deliverable | `deliverables/Phase3_TrustFin_Deliverable.zip` |
| Phase-4 deliverables | `deliverables/phase4_final_deliverables.zip` |
| Phase-6 safety adapter | `deliverables/phase6/` |
| Conference paper drafts | `paper/` |
| Semester / SGP reports | `deliverables/TrustFin_8th_Semester_Report.docx`, `deliverables/TrustFin_SGP_REPORT.pdf` |
| Internship certificates (team) | `~/Downloads/{24ce064,24ce084,D25CE158}_summer_internship_certificate.{docx,pdf}` |

Integrity anchors (SHA-256): E5 adapter `c7e6273e…7167b`, merged model `0955689a…1219`,
risk checkpoint `1415ed04…4301`.

---

## 9. What remains before a defensible "final" claim

The one-time protected test is **done** (FinQA, §4). Remaining items are review and publication:

1. **Methodology sign-off** on `artifacts/phase4b_1_protected/results/protected_eval_summary.json`
   before the manuscript uses "superiority"/"verifier-aware" language (the runner withholds it).
2. **Pinned-environment rerun** (scikit-learn 1.9.1) is optional — the 1.8.0 run reproduces dev
   scores to machine precision, so this is provenance, not correctness.
3. **FiQA** is out of scope for this FinQA risk model (would need its own features/model).
4. **Finalize or narrow FinTrust scope**, then update the manuscript Results with the protected
   numbers (positive outcome, with uncertainty and the coverage-trade-off caveat).

---

## 10. Internship certificates (for faculty material)

The three certificates (same project/dates/signatories) are in `~/Downloads/`:

- **Mehta Heet Hitesh (24CE064)** — `24ce064_summer_internship_certificate.docx/.pdf`
- **Patel Krish Hiteshkumar (24CE084)** — `24ce084_summer_internship_certificate.docx/.pdf`
- **Patel Aryan D (D25CE158)** — `D25CE158_summer_internship_certificate.docx/.pdf`

Certificate text: *"Summer Internship Completion Certificate … successfully completed his/her
summer internship on **SQUAD-EQAS Sentence-Level Extractive Question Answering System** during
**15th May 2026 to 15th July 2026**"*, U & P U. Patel Department of Computer Engineering, CSPIT,
CHARUSAT. Signatories: **Prof. Mrugendra Rahevar** and **Dr. Nikita Bhatt** (Head).

> Note: the certificate names the internship project as **SQUAD-EQAS**, which is a different title
> from **TrustFin-SLM**. If faculty are being asked to credit this TrustFin-SLM work against the
> internship, state that relationship explicitly; the certificates themselves do not mention
> TrustFin-SLM.
