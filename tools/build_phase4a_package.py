#!/usr/bin/env python3
"""Build a Phase-4A/4B-interface package from E5 predictions + original inputs.

This is the exact Phase-4A feature construction (A1–A4 + interface JSONL) applied
to an arbitrary prediction file. It is used twice:

  1. `--mode dev`   : regenerate the 883-record development package and assert it
                      matches `artifacts/phase4a/Phase4A_Review_Package.zip`
                      (validation of the port; see tools/test_phase4a_features.py)
  2. `--mode protected`: build the protected-test package consumed by
                      `tools/phase4b1_protected_eval.py`

No training, no threshold selection, no use of gold labels as predictors.

Output layout (mirrors the Phase-4A package):
  phase4b_interface/phase4b_finqa_features.jsonl
  labels/phase4b_finqa_labels.jsonl
  analysis/A3_program_structure_cases.csv
  analysis/A4_operand_evidence_cases.csv
  analysis/A1_A2_reconciliation.json
  questions/questions.jsonl        (dataset, record_id, input; question heuristic input)
  <out>.zip
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import phase4a_features as F  # noqa: E402


def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf8")


def dump_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def load_records(path: Path):
    recs = [json.loads(line) for line in path.open(encoding="utf8") if line.strip()]
    return {r["record_id"]: r for r in recs}


def build(predictions_csv: Path, records_jsonl: Path, out: Path,
          dataset: str = "FinQA", folds_path: Path | None = None) -> dict:
    pred = pd.read_csv(predictions_csv)
    pred = pred[pred.dataset == dataset].copy()
    records = load_records(records_jsonl)

    missing = [rid for rid in pred.record_id if rid not in records]
    if missing:
        raise SystemExit(f"{len(missing)} prediction rows have no input text; e.g. {missing[:3]}")

    if folds_path is not None:
        folds = pd.DataFrame([json.loads(line) for line in
                              Path(folds_path).open(encoding="utf8") if line.strip()])
        folds = folds[folds.dataset == dataset][["record_id", "calibration_fold"]]
        pred = pred.merge(folds, on="record_id", how="left", validate="one_to_one")
        if pred.calibration_fold.isna().any():
            raise SystemExit("Missing calibration_fold for some records")
    else:
        pred["calibration_fold"] = "protected_test"

    # ---- A1/A2: written vs executed ---------------------------------------------------
    pred["written_correct"] = pred.answer_correct.map(F.as_bool)
    pred["exec_correct"] = pred.execution_correct.map(F.as_bool)
    pred["is_executable"] = pred.program_executable.map(F.as_bool)
    pred["answer_agrees_with_execution"] = [
        F.near_equal(a, b) if ok else False
        for a, b, ok in zip(pred.pred_answer, pred.executed_answer, pred.is_executable)
    ]
    pred["corrected_answer"] = [
        e if ok else p for p, e, ok in
        zip(pred.pred_answer, pred.executed_answer, pred.is_executable)
    ]
    pred["corrected_correct"] = [
        F.near_equal(p, g) for p, g in zip(pred.corrected_answer, pred.gold_answer)
    ]
    pred["reconciliation_category"] = np.select(
        [pred.written_correct & pred.exec_correct,
         ~pred.written_correct & pred.exec_correct,
         pred.written_correct & ~pred.exec_correct],
        ['both_correct', 'execution_only_correct', 'written_only_correct'],
        default='both_wrong')

    a1_a2 = {
        "n": int(len(pred)),
        "written_answer_accuracy": float(pred.written_correct.mean()),
        "executed_program_answer_accuracy": float(pred.exec_correct.mean()),
        "corrected_output_accuracy": float(pred.corrected_correct.mean()),
        "execution_validity": float(pred.is_executable.mean()),
        "answer_execution_agreement": float(pred.answer_agrees_with_execution.mean()),
        "execution_minus_written_gain_pp": float(
            100 * (pred.exec_correct.mean() - pred.written_correct.mean())),
        "reconciliation_outcomes": {k: int(v) for k, v in
                                    pred.reconciliation_category.value_counts().items()},
    }

    # ---- A3: program structure --------------------------------------------------------
    pfields = pd.DataFrame([
        {"record_id": r.record_id, **F.program_features(r.pred_program)}
        for r in pred.itertuples(index=False)])
    assert pfields.record_id.is_unique
    pred = pred.merge(pfields, on="record_id", validate="one_to_one")

    struct_cases = [{
        "record_id": r.record_id,
        "program_step_count": r.program_step_count,
        "program_operators": r.program_operators,
        "program_structural_valid": r.program_structural_valid,
        "issues": "|".join(r.issues),
        "program_executable": r.is_executable,
        "execution_correct_validation_label": r.exec_correct,
    } for r in pred.itertuples(index=False)]
    struct_df = pd.DataFrame(struct_cases)

    # ---- A4: operand provenance -------------------------------------------------------
    evidence_rows = []
    for r in pred.itertuples(index=False):
        ev = F.financial_evidence_features(r.pred_program, records[r.record_id]["input"])
        evidence_rows.append({"record_id": r.record_id, **ev})
    evidence_df = pd.DataFrame(evidence_rows)
    # Descriptive provenance tag only (not a model feature). The frozen Phase-4A
    # package carries RECOMPUTED_FULL_ORIGINAL_VALIDATION for the 883-record dev set.
    provenance = ("RECOMPUTED_FULL_ORIGINAL_VALIDATION" if dataset == "FinQA" and len(pred) == 883
                  else "RECOMPUTED_PROTECTED_TEST")
    evidence_df.insert(1, "evidence_provenance", provenance)
    assert evidence_df.record_id.is_unique
    pred = pred.merge(
        evidence_df.drop(columns=["missing_literals", "literal_source_matches"]),
        on="record_id", validate="one_to_one")

    # ---- Phase-4A/4B interface features ----------------------------------------------
    pred["parse_ok"] = pred.parse_success.map(F.as_bool).astype(int)
    pred["official_executable_feature"] = pred.is_executable.astype(int)
    pred["answer_execution_agreement_feature"] = pred.answer_agrees_with_execution.astype(int)
    pred["prompt_truncation_observed"] = pred.prompt_tokens.fillna(0).astype(int).ge(1024).astype(int)
    # Phase-3.1 defined sequence_likelihood_score = exp(mean token logprob) = confidence.
    pred["source_likelihood"] = pd.to_numeric(pred.confidence, errors="coerce")
    pred["mean_token_logprob"] = pd.to_numeric(pred.mean_logprob, errors="coerce")

    feature_names = list(F.FINQA_FEATURE_NAMES) + list(F.OPTIONAL_ORIGINAL_ONLY)
    feature_rows = []
    for r in pred.to_dict(orient="records"):
        d = {"record_id": r["record_id"], "dataset": dataset,
             "calibration_fold": r.get("calibration_fold", "protected_test")}
        for k in feature_names:
            v = r.get(k)
            d[k] = None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v
        feature_rows.append(d)

    label_rows = [{
        "record_id": r.record_id,
        "calibration_fold": r.calibration_fold,
        "execution_correct": bool(r.exec_correct),
        "written_correct": bool(r.written_correct),
        "corrected_correct": bool(r.corrected_correct),
    } for r in pred.itertuples(index=False)]

    prohibited = {"execution_correct", "written_correct", "corrected_correct", "gold_answer",
                  "gold_program", "source_id", "target_answer", "pred_answer", "answer_correct"}
    for row in feature_rows:
        bad = prohibited & set(row)
        if bad:
            raise SystemExit(f"Label leakage in feature row: {bad}")

    question_rows = [{"dataset": dataset, "record_id": rid,
                      "input": records[rid]["input"]} for rid in pred.record_id]

    # ---- write ------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("phase4b_interface", "labels", "questions", "analysis"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    dump_jsonl(out / "phase4b_interface/phase4b_finqa_features.jsonl", feature_rows)
    dump_jsonl(out / "labels/phase4b_finqa_labels.jsonl", label_rows)
    dump_jsonl(out / "questions/questions.jsonl", question_rows)
    struct_df.to_csv(out / "analysis/A3_program_structure_cases.csv", index=False)
    evidence_df.to_csv(out / "analysis/A4_operand_evidence_cases.csv", index=False)
    dump_json(out / "analysis/A1_A2_reconciliation.json", a1_a2)
    dump_json(out / "analysis/A3_program_structure_summary.json", {
        "n": len(struct_df),
        "structural_valid_n": int(struct_df.program_structural_valid.sum()),
        "program_executable_n": int(struct_df.program_executable.sum()),
        "issue_counts": dict(Counter(i for arr in pred.issues for i in arr)),
        "step_count_distribution": {str(k): int(v) for k, v in
                                    pred.program_step_count.value_counts().sort_index().items()},
        "mismatch_structural_to_official": int(
            (pred.program_structural_valid.astype(bool) != pred.is_executable).sum()),
    })
    dump_json(out / "analysis/A4_operand_evidence_summary.json", {
        "n": len(evidence_df),
        "unmatched_any_n": int(evidence_df.any_literal_unmatched.sum()),
        "unmatched_literals_total": int(evidence_df.unmatched_literal_count.sum()),
        "document_literal_presence_is_not_semantic_grounding": True,
    })

    zip_path = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p != zip_path:
                z.write(p, p.relative_to(out))

    summary = {"n": len(pred), "dataset": dataset, "package": str(zip_path),
               "features": len(feature_names), "a1_a2": a1_a2}
    print(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="FinQA")
    p.add_argument("--folds", default="",
                   help="optional JSONL with record_id/calibration_fold (dev validation only)")
    a = p.parse_args(argv)
    build(Path(a.predictions), Path(a.records), Path(a.out), a.dataset,
          Path(a.folds) if a.folds else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
