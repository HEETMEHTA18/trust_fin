#!/usr/bin/env python3
"""Phase-4B.1 — locked protected-test evaluator.

This script is the P0 "fully locked protected-test inference/evaluation" gate from the
Phase-4B/4C verification guide. It evaluates the ALREADY-FROZEN Phase-4B.1 risk model on a
protected test set. It never trains, never re-selects features, never re-tunes a threshold,
and never overwrites an existing output directory.

Frozen system (must match `artifacts/phase4b_1/manifests/phase4b1_fit_only_freeze.json`):
  * model      : artifacts/phase4b_1/models/I9_fit_only_selected.joblib
  * candidate  : I5_combined_sigmoid
  * threshold  : fixed on calibration-fit OOF (no holdout/protected tuning)
  * baseline   : B1 raw likelihood at a fit-frozen threshold

Inputs: a protected evaluation package (zip or directory) containing the SAME interface files
used for the 883-record dev set, but for the protected records:
  * features        : phase4b_interface/phase4b_finqa_features.jsonl
  * labels          : labels/phase4b_finqa_labels.jsonl          (opened only here)
  * operand cases   : analysis/A4_operand_evidence_cases.csv
  * structure cases : analysis/A3_program_structure_cases.csv
  * questions       : a JSONL with `dataset`, `record_id`, `input` (for the I3 keyword heuristic)

Subcommands
  verify     check the frozen model checksum against the freeze manifest
  selfcheck  rebuild dev features, confirm schema/score pipeline (no labels, no claims)
  evaluate   run the one-time protected evaluation into a NEW output directory

`evaluate` requires `--attest-locked-protocol`, an explicit operator confirmation that the policy
was frozen before the protected test was opened. The script records the result but always leaves
`new_superiority_claim_justified = false`; a separate methodology sign-off must promote it.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FREEZE = ROOT / "artifacts/phase4b_1/manifests/phase4b1_fit_only_freeze.json"
DEFAULT_MODEL = ROOT / "artifacts/phase4b_1/models/I9_fit_only_selected.joblib"
DEFAULT_DEV_A = ROOT / "artifacts/phase4a/Phase4A_Review_Package.zip"

RANDOM_SEED = 42
TARGET_COVERAGE = 0.80
RISK_COVERAGES = [0.5, 0.7, 0.8, 0.9, 1.0]
PINNED_SKLEARN = "1.9.1"


# --------------------------------------------------------------------------------------
# Provenance helpers
# --------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def load_freeze(freeze_path: Path) -> dict:
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Freeze manifest missing: {freeze_path}")
    return json.loads(freeze_path.read_text(encoding="utf-8"))


def verify_freeze(freeze_path: Path, model_path: Path) -> dict:
    freeze = load_freeze(freeze_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Frozen model missing: {model_path}")
    expected = freeze.get("checkpoint_sha256")
    actual = sha256_file(model_path)
    if expected is None:
        raise ValueError("Freeze manifest has no checkpoint_sha256")
    if expected != actual:
        raise SystemExit(
            f"FROZEN MODEL CHECKSUM MISMATCH\n  expected {expected}\n  actual   {actual}\n"
            "Refusing to evaluate an unverified model."
        )
    if freeze.get("protected_test_used") is True:
        raise SystemExit("Freeze manifest unexpectedly reports protected_test_used=true.")
    return freeze


# --------------------------------------------------------------------------------------
# Feature construction — byte-for-byte the notebook transforms (no fitting)
# --------------------------------------------------------------------------------------
def safe_list(value):
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        v = ast.literal_eval(value)
        return v if isinstance(v, list) else []
    except (SyntaxError, ValueError, TypeError):
        try:
            v = json.loads(value)
            return v if isinstance(v, list) else []
        except Exception:
            return []


def enrich_provenance(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    mat = d.literal_source_matches.map(safe_list)
    d["operand_sources_count_mean"] = mat.map(
        lambda xs: float(np.mean([len(x.get("sources", [])) for x in xs])) if xs else 0.0)
    d["operand_sources_multi_fraction"] = mat.map(
        lambda xs: float(np.mean([len(x.get("sources", [])) > 1 for x in xs])) if xs else 0.0)
    d["operand_question_overlap_mean"] = mat.map(
        lambda xs: float(np.mean([float(x.get("question_local_overlap", 0)) for x in xs])) if xs else 0.0)
    d["operand_question_overlap_min"] = mat.map(
        lambda xs: float(np.min([float(x.get("question_local_overlap", 0)) for x in xs])) if xs else 0.0)
    d["operand_low_relevance_fraction"] = mat.map(
        lambda xs: float(np.mean([float(x.get("question_local_overlap", 0)) < 0.10 for x in xs])) if xs else 0.0)
    d["has_zero_question_overlap"] = mat.map(
        lambda xs: int(any(float(x.get("question_local_overlap", 0)) == 0 for x in xs)))
    d["table_literal_ratio"] = d.literal_in_table_count / np.maximum(d.literal_count, 1)
    d["narrative_literal_ratio"] = d.literal_in_narrative_count / np.maximum(d.literal_count, 1)
    d["question_literal_ratio"] = d.literal_in_question_count / np.maximum(d.literal_count, 1)
    d["literal_count_total"] = d.literal_count
    return d[[
        "record_id", "operand_sources_count_mean", "operand_sources_multi_fraction",
        "operand_question_overlap_mean", "operand_question_overlap_min",
        "operand_low_relevance_fraction", "has_zero_question_overlap",
        "table_literal_ratio", "narrative_literal_ratio", "question_literal_ratio",
        "literal_count_total",
    ]]


def build_operation_features(operation_cases: pd.DataFrame) -> pd.DataFrame:
    ops = operation_cases.drop(
        columns=[c for c in operation_cases.columns if "label" in c.lower() or "correct" in c.lower()],
        errors="ignore").copy()
    ops["operation_divide_count"] = ops.program_operators.fillna("").str.split("|", regex=False).map(
        lambda xs: sum(x == "divide" for x in xs))
    ops["operation_subtract_count"] = ops.program_operators.fillna("").str.split("|", regex=False).map(
        lambda xs: sum(x == "subtract" for x in xs))
    ops["operation_multiply_count"] = ops.program_operators.fillna("").str.split("|", regex=False).map(
        lambda xs: sum(x == "multiply" for x in xs))
    ops["operation_add_count"] = ops.program_operators.fillna("").str.split("|", regex=False).map(
        lambda xs: sum(x == "add" for x in xs))
    ops["operation_unique_count"] = ops.program_operators.fillna("").map(
        lambda x: len(set(x.split("|"))) if x else 0)
    return ops[[
        "record_id", "operation_divide_count", "operation_subtract_count",
        "operation_multiply_count", "operation_add_count", "operation_unique_count",
    ]].copy()


def build_question_features(record_ids: pd.Series, questions_path: Path) -> pd.DataFrame:
    if not questions_path.is_file():
        raise FileNotFoundError(
            f"Question text required for the I3 keyword heuristic: {questions_path}")
    records = [json.loads(line) for line in questions_path.open(encoding="utf-8") if line.strip()]
    records = [r for r in records if r.get("dataset") == "FinQA"]
    qmap = {str(r["record_id"]): str(r.get("input", "")) for r in records}
    missing = set(record_ids.astype(str)) - set(qmap)
    if missing:
        raise SystemExit(
            f"{len(missing)} protected record_ids are missing question text; first few: "
            f"{sorted(missing)[:5]}")
    qs = record_ids.map(qmap).fillna("").map(
        lambda s: re.split(r"\b(?:Context|Table|Evidence)\s*:", s, flags=re.I)[0][-700:])
    qf = pd.DataFrame({"record_id": record_ids.copy()})
    qf["q_percent_word"] = qs.str.contains(r"percent|percentage|%|ratio|proportion", case=False, regex=True).astype(int)
    qf["q_difference_word"] = qs.str.contains(r"difference|increase|decrease|change|more than|less than", case=False, regex=True).astype(int)
    qf["q_total_word"] = qs.str.contains(r"\btotal\b|\bsum\b|combined", case=False, regex=True).astype(int)
    qf["question_length_heuristic"] = qs.str.len().astype(float)
    return qf


def build_feature_frame(features_df, operand_cases, operation_cases, questions_path: Path) -> pd.DataFrame:
    provenance = enrich_provenance(operand_cases)
    operation_features = build_operation_features(operation_cases)
    feat = features_df.merge(provenance, on="record_id", validate="one_to_one")
    feat = feat.merge(operation_features, on="record_id", validate="one_to_one")
    qf = build_question_features(feat.record_id, questions_path)
    feat = feat.merge(qf, on="record_id", validate="one_to_one")
    if not feat.record_id.is_unique:
        raise SystemExit("record_id not unique after feature merge")
    return feat


# --------------------------------------------------------------------------------------
# Metrics — identical definitions to the notebook (no fitting)
# --------------------------------------------------------------------------------------
def valid_ranking(scores, valid):
    s = np.asarray(scores, float).copy()
    s[~np.isfinite(s)] = -np.inf
    s[~np.asarray(valid, bool)] = -np.inf
    order = np.argsort(-s, kind="mergesort")
    return [int(i) for i in order if np.isfinite(s[i])]


def selective_at(y, score, valid, coverage=0.8):
    order = valid_ranking(score, valid)
    k_req = int(np.ceil(len(y) * coverage))
    take = np.asarray(order[:min(k_req, len(order))], dtype=int)
    if len(take) == 0:
        return {"requested_coverage": float(coverage), "accepted": 0,
                "realized_coverage": 0.0, "selective_risk": None}
    return {"requested_coverage": float(coverage), "accepted": len(take),
            "realized_coverage": len(take) / len(y),
            "selective_risk": float(np.mean(1 - np.asarray(y)[take]))}


def aurc(y, score, valid):
    order = valid_ranking(score, valid)
    if not len(order):
        return 1.0
    error = (1 - np.asarray(y)[order]).astype(float)
    prefix = error.cumsum() / np.arange(1, len(order) + 1)
    return float(np.mean(prefix))


def ece_equal_width(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for j in range(bins):
        mask = (p >= edges[j]) & (p < edges[j + 1] if j < bins - 1 else p <= edges[j + 1])
        if mask.any():
            out += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(out)


def basic_metrics(y, score, valid, method, source):
    from sklearn.metrics import roc_auc_score, brier_score_loss
    clipped = np.clip(np.asarray(score, float), 1e-6, 1 - 1e-6)
    sel = selective_at(y, score, valid, TARGET_COVERAGE)
    return {"method": method, "source": source, "n": int(len(y)),
            "n_valid": int(np.sum(valid)),
            "roc_auc": float(roc_auc_score(y, score)) if len(set(y)) > 1 else None,
            "brier": float(brier_score_loss(y, clipped)),
            "ece10": ece_equal_width(y, score),
            "aurc": aurc(y, score, valid),
            "selective_risk_80": sel["selective_risk"],
            "coverage_80": sel["realized_coverage"],
            "accepted_80": sel["accepted"]}


def fixed_threshold_policy(y, score, valid, threshold, method):
    acc = np.asarray(valid, bool) & np.isfinite(score) & (np.asarray(score) >= threshold)
    return {"method": method, "threshold_frozen_on_fit": float(threshold),
            "accepted": int(acc.sum()),
            "realized_coverage": float(acc.mean()),
            "selective_risk": float(np.mean(1 - np.asarray(y)[acc])) if acc.any() else None}


# --------------------------------------------------------------------------------------
# Package loading (zip or directory)
# --------------------------------------------------------------------------------------
class Package:
    def __init__(self, path: Path):
        self.path = path
        self._zip = zipfile.ZipFile(path) if path.is_file() and path.suffix == ".zip" else None
        self._dir = path if path.is_dir() else None
        if self._zip is None and self._dir is None:
            raise SystemExit(f"Package must be a .zip or directory: {path}")

    def _candidates(self, names):
        return names

    def _resolve(self, names):
        if self._zip is not None:
            have = set(self._zip.namelist())
            for n in names:
                if n in have:
                    return n
            raise FileNotFoundError(f"None of {names} in {self.path}")
        for n in names:
            p = self._dir / n
            if p.is_file():
                return str(p)
        raise FileNotFoundError(f"None of {names} in {self.path}")

    def read_bytes(self, names) -> bytes:
        target = self._resolve(names)
        if self._zip is not None:
            return self._zip.read(target)
        return Path(target).read_bytes()

    def jsonl(self, names) -> pd.DataFrame:
        raw = self.read_bytes(names).decode("utf-8")
        return pd.DataFrame([json.loads(t) for t in raw.splitlines() if t.strip()])

    def csv(self, names) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.read_bytes(names)))


FEATURE_NAMES = [
    "phase4b_interface/phase4b_finqa_features.jsonl",
    "features.jsonl",
]
LABEL_NAMES = [
    "labels/phase4b_finqa_labels.jsonl",
    "labels.jsonl",
]
OPERAND_NAMES = [
    "analysis/A4_operand_evidence_cases.csv",
    "operand_cases.csv",
]
STRUCTURE_NAMES = [
    "analysis/A3_program_structure_cases.csv",
    "structure_cases.csv",
]


def load_package(package_path: Path):
    pkg = Package(package_path)
    features = pkg.jsonl(FEATURE_NAMES)
    operand = pkg.csv(OPERAND_NAMES)
    structure = pkg.csv(STRUCTURE_NAMES)
    return pkg, features, operand, structure


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------
def cmd_verify(args):
    freeze = verify_freeze(Path(args.freeze), Path(args.model))
    import sklearn
    print("Frozen model checksum: OK")
    print("  model     :", Path(args.model).resolve())
    print("  sha256    :", freeze["checkpoint_sha256"])
    print("  candidate :", freeze["selected_candidate"])
    print("  threshold :", freeze["fixed_threshold_fitted_from_oof"])
    print("  sklearn   :", sklearn.__version__, f"(frozen expected {PINNED_SKLEARN})")
    if sklearn.__version__ != PINNED_SKLEARN:
        print(f"  WARNING: sklearn mismatch; use --strict-sklearn to enforce {PINNED_SKLEARN}.")
    return 0


def cmd_selfcheck(args):
    import sklearn
    verify_freeze(Path(args.freeze), Path(args.model))
    pkg, features, operand, structure = load_package(Path(args.dev_package))
    if args.questions and Path(args.questions).is_file():
        questions = Path(args.questions)
    else:
        # Build questions from the dev Phase-4A package is not included; require explicit path.
        raise SystemExit("selfcheck needs --questions pointing at the dev question JSONL "
                         "(same file used for the original notebook run).")
    feat = build_feature_frame(features, operand, structure, questions)
    import joblib
    model = joblib.load(args.model)
    needed = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else None
    if needed is None:
        raise SystemExit("Frozen model has no feature_names_in_; cannot self-check schema.")
    missing = [c for c in needed if c not in feat.columns]
    if missing:
        raise SystemExit(f"Self-check FAILED: missing features {missing}")
    X = feat[needed]
    proba = model.predict_proba(X)[:, 1]
    if not np.isfinite(proba).all():
        raise SystemExit("Self-check FAILED: non-finite predictions")
    print("SELF-CHECK OK")
    print("  rows          :", len(feat))
    print("  model features:", len(needed))
    print("  score range   :", float(proba.min()), "..", float(proba.max()))
    print("  fit threshold :", load_freeze(Path(args.freeze))["fixed_threshold_fitted_from_oof"])
    print("  sklearn       :", sklearn.__version__)
    print("  NO fitting was performed.")
    return 0


def cmd_evaluate(args):
    import sklearn
    import joblib

    if not args.attest_locked_protocol:
        raise SystemExit(
            "Refusing to open the protected test without --attest-locked-protocol.\n"
            "This flag confirms the policy/threshold was frozen BEFORE the protected test was opened."
        )
    if args.strict_sklearn and sklearn.__version__ != PINNED_SKLEARN:
        raise SystemExit(
            f"--strict-sklearn requires scikit-learn=={PINNED_SKLEARN}, found {sklearn.__version__}.")

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Output directory not empty; refusing to overwrite: {out}")
    out.mkdir(parents=True, exist_ok=True)

    freeze = verify_freeze(Path(args.freeze), Path(args.model))
    model = joblib.load(args.model)
    needed = list(model.feature_names_in_)

    package_path = Path(args.package)
    pkg, features, operand, structure = load_package(package_path)
    questions = Path(args.questions)
    feat = build_feature_frame(features, operand, structure, questions)

    # Labels live in a separate file by design; join explicitly here, only after features exist.
    labels = pkg.jsonl(LABEL_NAMES)
    if "execution_correct" not in labels.columns:
        raise SystemExit("labels file has no execution_correct column")
    labels = labels[["record_id", "execution_correct"]].copy()
    labels["execution_correct"] = labels["execution_correct"].astype(int)
    if not labels.execution_correct.isin([0, 1]).all():
        raise SystemExit("execution_correct must be binary 0/1")
    feat = feat.drop(columns=[c for c in ["execution_correct"] if c in feat.columns], errors="ignore")
    feat = feat.merge(labels, on="record_id", validate="one_to_one", how="left")
    if feat.execution_correct.isna().any():
        raise SystemExit("Some protected records have no label")

    missing = [c for c in needed if c not in feat.columns]
    if missing:
        raise SystemExit(f"Protected package missing features: {missing}")

    y = feat.execution_correct.astype(int).to_numpy()
    valid = (feat.official_executable_feature.astype(bool)
             & feat.program_structural_valid.astype(bool)
             & feat.parse_ok.astype(bool)).to_numpy()

    candidate_score = model.predict_proba(feat[needed])[:, 1]
    baseline_score = feat.source_likelihood.to_numpy(float)

    comparisons = {
        "B1_prior_likelihood": baseline_score,
        "I5_combined_sigmoid_frozen": candidate_score,
    }
    rows, curve = [], []
    for name, score in comparisons.items():
        rows.append(basic_metrics(y, score, valid, name, "protected_test"))
        for cov in RISK_COVERAGES:
            curve.append({"method": name, **selective_at(y, score, valid, cov)})

    candidate_thr = float(freeze["fixed_threshold_fitted_from_oof"])
    baseline_thr = float(freeze["baseline_b1_threshold_fitted_from_fit"])
    policy = pd.DataFrame([
        fixed_threshold_policy(y, baseline_score, valid, baseline_thr, "B1_prior_likelihood"),
        fixed_threshold_policy(y, candidate_score, valid, candidate_thr, "I5_combined_sigmoid_frozen"),
    ])

    # Descriptive paired bootstrap (fit 80% coverage) — NOT a confirmatory test.
    rng = np.random.default_rng(RANDOM_SEED)
    boot = []
    for _ in range(1200):
        idx = rng.integers(0, len(y), size=len(y))
        b = selective_at(y[idx], baseline_score[idx], valid[idx], TARGET_COVERAGE)["selective_risk"]
        c = selective_at(y[idx], candidate_score[idx], valid[idx], TARGET_COVERAGE)["selective_risk"]
        if b is not None and c is not None:
            boot.append(b - c)
    boot_ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else [None, None]

    comp = pd.DataFrame(rows)
    base = comp.loc[comp.method == "B1_prior_likelihood"].iloc[0]
    cand = comp.loc[comp.method == "I5_combined_sigmoid_frozen"].iloc[0]
    gate = bool(cand.selective_risk_80 is not None and base.selective_risk_80 is not None
                and cand.selective_risk_80 <= base.selective_risk_80 - 0.02
                and cand.aurc < base.aurc)

    summary = {
        "phase": "Phase-4B.1",
        "kind": "PROTECTED_TEST_EVALUATION",
        "protected_test_used": True,
        "policy_frozen_before_test": True,
        "candidate": freeze["selected_candidate"],
        "n": int(len(feat)),
        "n_valid": int(valid.sum()),
        "baseline": base.to_dict(),
        "candidate_metrics": cand.to_dict(),
        "protected_engineering_gate_2pp_and_lower_aurc": gate,
        "paired_bootstrap_baseline_minus_candidate": {"mean": float(np.mean(boot)) if boot else None,
                                                      "ci95": boot_ci},
        "new_superiority_claim_justified": False,
        "claim_status": "REQUIRES_METHODOLOGY_SIGNOFF",
        "note": ("Protected result recorded. Superiority is NOT auto-claimed; a separate "
                 "methodology sign-off must review this summary before any manuscript claim."),
        "sklearn_version": sklearn.__version__,
        "pinned_sklearn": PINNED_SKLEARN,
        "model_sha256": freeze["checkpoint_sha256"],
        "freeze_manifest": str(Path(args.freeze).resolve()),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
    }

    comp.to_csv(out / "protected_comparison.csv", index=False)
    pd.DataFrame(curve).to_csv(out / "protected_risk_coverage.csv", index=False)
    policy.to_csv(out / "protected_fixed_threshold_policy.csv", index=False)
    pd.DataFrame([{"baseline": "B1_prior_likelihood", "candidate": freeze["selected_candidate"],
                   "n_bootstrap": len(boot), "difference_baseline_minus_candidate":
                   summary["paired_bootstrap_baseline_minus_candidate"]["mean"],
                   "ci_low": boot_ci[0], "ci_high": boot_ci[1],
                   "interpretation": "descriptive; requires methodology sign-off"}
                  ]).to_csv(out / "protected_paired_bootstrap.csv", index=False)
    (out / "protected_eval_summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)),
        encoding="utf-8")

    inputs = {}
    if package_path.is_file():
        inputs["package_sha256"] = sha256_file(package_path)
    inputs["questions"] = str(questions.resolve())
    if questions.is_file():
        inputs["questions_sha256"] = sha256_file(questions)
    (out / "provenance.json").write_text(json.dumps(
        {"inputs": inputs, "model_sha256": freeze["checkpoint_sha256"],
         "freeze_manifest": str(Path(args.freeze).resolve()),
         "sklearn_version": sklearn.__version__, "git_commit": git_commit(),
         "python": platform.python_version(),
         "generated_utc": summary["generated_utc"]}, indent=2), encoding="utf-8")

    print("PROTECTED EVALUATION WRITTEN:", out)
    print("  n =", summary["n"], "| valid =", summary["n_valid"])
    print("  B1   risk@80:", base.selective_risk_80, "| AURC:", base.aurc)
    print("  cand risk@80:", cand.selective_risk_80, "| AURC:", cand.aurc)
    print("  engineering gate:", gate, "(claim still requires sign-off)")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--freeze", default=str(DEFAULT_FREEZE))
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="verify frozen model checksum")
    v.set_defaults(func=cmd_verify)

    s = sub.add_parser("selfcheck", help="rebuild dev features and confirm the frozen pipeline")
    s.add_argument("--dev-package", default=str(DEFAULT_DEV_A))
    s.add_argument("--questions", default="")
    s.set_defaults(func=cmd_selfcheck)

    e = sub.add_parser("evaluate", help="run the one-time locked protected evaluation")
    e.add_argument("--package", required=True, help="protected package .zip or directory")
    e.add_argument("--questions", required=True, help="protected question JSONL (dataset/record_id/input)")
    e.add_argument("--out", required=True, help="NEW output directory (must be empty/absent)")
    e.add_argument("--attest-locked-protocol", action="store_true",
                   help="confirm the policy was frozen before opening the protected test")
    e.add_argument("--strict-sklearn", action="store_true",
                   help=f"require scikit-learn=={PINNED_SKLEARN}")
    e.set_defaults(func=cmd_evaluate)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
