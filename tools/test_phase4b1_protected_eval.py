"""Tests for the Phase-4B.1 locked protected-test evaluator.

These tests assert the safety properties that make the runner trustworthy:
  * the frozen model checksum matches the freeze manifest;
  * the module never trains (no `.fit(` call anywhere in its source);
  * feature construction on the dev package reproduces the frozen model schema;
  * the output-directory and attestation guards refuse unsafe runs.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools/phase4b1_protected_eval.py"
DEV_PACKAGE = ROOT / "artifacts/phase4a/Phase4A_Review_Package.zip"
FREEZE = ROOT / "artifacts/phase4b_1/manifests/phase4b1_fit_only_freeze.json"
MODEL = ROOT / "artifacts/phase4b_1/models/I9_fit_only_selected.joblib"


def _load_module():
    spec = importlib.util.spec_from_file_location("phase4b1_protected_eval", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["phase4b1_protected_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _dev_questions(tmp_path: Path, record_ids) -> Path:
    p = tmp_path / "questions.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for rid in record_ids:
            f.write(json.dumps({"dataset": "FinQA", "record_id": rid,
                                "input": "What was the total percent difference?"}) + "\n")
    return p


def test_frozen_model_checksum(mod):
    freeze = mod.verify_freeze(FREEZE, MODEL)
    assert freeze["selected_candidate"] == "I5_combined_sigmoid"
    assert freeze["protected_test_used"] is False
    assert freeze["new_superiority_claim_justified"] is False


def test_module_never_fits(mod):
    src = MODULE_PATH.read_text(encoding="utf-8")
    # The evaluator must never train. Guard against accidental future edits.
    assert ".fit(" not in src, "locked evaluator must not call .fit("


def test_dev_feature_contract_reproduces_model_schema(mod, tmp_path):
    import joblib
    pkg, features, operand, structure = mod.load_package(DEV_PACKAGE)
    assert len(features) == 883
    questions = _dev_questions(tmp_path, features.record_id.tolist())
    feat = mod.build_feature_frame(features, operand, structure, questions)
    assert len(feat) == 883
    assert feat.record_id.is_unique

    model = joblib.load(MODEL)
    needed = list(model.feature_names_in_)
    missing = [c for c in needed if c not in feat.columns]
    assert not missing, f"missing frozen features: {missing}"
    for c in needed:
        assert np.issubdtype(feat[c].dtype, np.number), f"{c} is not numeric"


def test_attestation_required(mod):
    with pytest.raises(SystemExit):
        mod.cmd_evaluate(argparse_ns(
            package=str(DEV_PACKAGE), questions="/nonexistent.jsonl",
            out="/tmp/should-not-be-created", attest_locked_protocol=False,
            strict_sklearn=False, freeze=str(FREEZE), model=str(MODEL)))


def test_output_dir_guard_refuses_nonempty(mod, tmp_path):
    nonempty = tmp_path / "out"
    nonempty.mkdir()
    (nonempty / "existing.txt").write_text("x")
    with pytest.raises(SystemExit):
        mod.cmd_evaluate(argparse_ns(
            package=str(DEV_PACKAGE), questions="/nonexistent.jsonl",
            out=str(nonempty), attest_locked_protocol=True,
            strict_sklearn=False, freeze=str(FREEZE), model=str(MODEL)))


REAL_QUESTIONS = ROOT / "artifacts/phase2_1/datasets/validation.jsonl"
SAVED_HOLDOUT = ROOT / "artifacts/phase4b_1/predictions/I9_secondary_holdout_scores.csv"


def test_reproduces_notebook_holdout_scores(mod):
    """The frozen model + rebuilt features must reproduce the notebook's saved holdout scores."""
    if not REAL_QUESTIONS.is_file() or not SAVED_HOLDOUT.is_file():
        pytest.skip("real question file or saved holdout scores not present")
    import joblib
    import pandas as pd
    pkg, features, operand, structure = mod.load_package(DEV_PACKAGE)
    feat = mod.build_feature_frame(features, operand, structure, REAL_QUESTIONS)
    model = joblib.load(MODEL)
    needed = list(model.feature_names_in_)
    hold = feat[feat.calibration_fold == "calibration_holdout"].reset_index(drop=True)
    score = model.predict_proba(hold[needed])[:, 1]
    saved = (pd.read_csv(SAVED_HOLDOUT).set_index("record_id")
             .reindex(hold.record_id)["I9_new_candidate"].to_numpy())
    max_diff = float(np.nanmax(np.abs(score - saved)))
    assert max_diff < 1e-9, f"frozen model drift vs saved scores: {max_diff}"


def test_metrics_definitions():
    m = _load_module()
    y = np.array([1, 1, 0, 1, 0, 0, 1, 1, 0, 1])
    score = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .05])
    valid = np.ones(len(y), bool)
    sel = m.selective_at(y, score, valid, 0.8)
    assert sel["accepted"] == 8
    assert sel["realized_coverage"] == pytest.approx(0.8)
    # top-8 by score are indices 0..7 -> y = [1,1,0,1,0,0,1,1] -> 3 errors
    assert sel["selective_risk"] == pytest.approx(3 / 8)
    assert m.aurc(y, score, valid) >= 0.0


class argparse_ns:
    """Tiny namespace so tests can call command functions directly."""
    def __init__(self, **kw):
        self.__dict__.update(kw)
