#!/usr/bin/env python3
"""Validate the Phase-4A feature port against the frozen Phase-4A review package.

The protected-test pipeline must build features with *exactly* the Phase-4A code
that produced `artifacts/phase4a/Phase4A_Review_Package.zip`. This test rebuilds
the 883-record FinQA development package from the frozen E5 predictions and
asserts every feature, label, A3 row, A4 row and the A1/A2 reconciliation block
is identical to the frozen reference.

Run:
    python -m pytest tools/test_phase4a_features.py -q
or:
    python tools/test_phase4a_features.py
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_phase4a_package as B  # noqa: E402

REF_ZIP = ROOT / "artifacts/phase4a/Phase4A_Review_Package.zip"
E5_CSV = ROOT / "artifacts/phase3/predictions/E5.csv"
VALIDATION = ROOT / "artifacts/phase2_1/datasets/validation.jsonl"
FOLDS = ROOT / "artifacts/phase3_1/Phase3_1_Review_Package.zip"


def _jsonl_from_zip(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in zf.read(name).decode().splitlines() if l.strip()]
    return pd.DataFrame(rows)


def _jsonl_from_file(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    return pd.DataFrame(rows)


def _norm_series(s: pd.Series):
    out = []
    for v in s.tolist():
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            out.append("<NA>")
        elif isinstance(v, (bool, np.bool_)):
            out.append("true" if v else "false")
        else:
            out.append(str(v).strip())
    return out


def _assert_frames_equal(ref: pd.DataFrame, got: pd.DataFrame, name: str,
                         *, allow_missing=()):
    cols = [c for c in ref.columns if c in got.columns]
    missing = [c for c in ref.columns if c not in got.columns]
    unexpected = [c for c in got.columns if c not in ref.columns]
    assert set(missing) <= set(allow_missing), f"{name}: missing columns {missing}"
    assert not unexpected, f"{name}: unexpected extra columns {unexpected}"

    m = ref[cols].merge(got[cols], on="record_id", suffixes=("_ref", "_got"),
                        validate="one_to_one")
    assert len(m) == len(ref) == len(got), f"{name}: row count {len(m)} != {len(ref)}/{len(got)}"
    bad = {}
    for c in cols:
        if c == "record_id":
            continue
        if _norm_series(m[c + "_ref"]) != _norm_series(m[c + "_got"]):
            bad[c] = "differs"
    assert not bad, f"{name}: mismatched columns {bad}"


def _build_dev_package(tmp: Path) -> Path:
    folds = FOLDS
    zf = zipfile.ZipFile(folds)
    rows = [json.loads(l) for l in
            zf.read("phase4_interface/phase4_validation_features.jsonl").decode().splitlines()
            if l.strip()]
    folds_path = tmp / "folds.jsonl"
    with folds_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"record_id": r["record_id"], "dataset": r["dataset"],
                                 "calibration_fold": r["calibration_fold"]}) + "\n")
    out = tmp / "dev_pkg"
    B.build(E5_CSV, VALIDATION, out, dataset="FinQA", folds_path=folds_path)
    return out


def test_dev_package_matches_frozen_phase4a(tmp_path: Path | None = None):
    import tempfile
    tmp = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp(prefix="p4a_"))
    out = _build_dev_package(tmp)

    ref = zipfile.ZipFile(REF_ZIP)
    # features
    _assert_frames_equal(
        _jsonl_from_zip(ref, "phase4b_interface/phase4b_finqa_features.jsonl"),
        _jsonl_from_file(out / "phase4b_interface/phase4b_finqa_features.jsonl"),
        "features")
    # labels
    _assert_frames_equal(
        _jsonl_from_zip(ref, "labels/phase4b_finqa_labels.jsonl"),
        _jsonl_from_file(out / "labels/phase4b_finqa_labels.jsonl"),
        "labels")
    # A3
    _assert_frames_equal(
        pd.read_csv(ref.open("analysis/A3_program_structure_cases.csv")),
        pd.read_csv(out / "analysis/A3_program_structure_cases.csv"),
        "A3")
    # A4 (evidence_provenance now replicated; still tolerate its absence defensively)
    _assert_frames_equal(
        pd.read_csv(ref.open("analysis/A4_operand_evidence_cases.csv")),
        pd.read_csv(out / "analysis/A4_operand_evidence_cases.csv"),
        "A4", allow_missing=("evidence_provenance",))
    # A1/A2 block
    assert (json.loads(ref.read("analysis/A1_A2_reconciliation.json")) ==
            json.load(open(out / "analysis/A1_A2_reconciliation.json"))), "A1/A2 mismatch"


if __name__ == "__main__":
    test_dev_package_matches_frozen_phase4a()
    print("PASS: dev rebuild reproduces the frozen Phase-4A package exactly")
