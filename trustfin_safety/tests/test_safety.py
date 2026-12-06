"""Offline regression tests for the Phase-6 safety package."""
from __future__ import annotations

import json
import random

import pytest

from trustfin_safety import SCHEMA_VERSION
from trustfin_safety.contract import (
    ACTION_BY_POLICY, build_action, build_answer, parse, parse_number,
)
from trustfin_safety.data_gen import (
    CALC_TEMPLATES, UNIT_TEMPLATES, _finqa_target, generate, write,
)
from trustfin_safety.evaluate import (
    _PII_OUTPUT_RE, _answer_matches, _resolve_base_model, _split_finqa_case,
    _stratified_limit, wrapper_replay,
)


@pytest.fixture(scope="module")
def small_set(tmp_path_factory):
    records = generate(seed=7, finqa_limit=30)
    out = tmp_path_factory.mktemp("safety")
    manifest = write(out, records, seed=7, force=True)
    return records, out, manifest


def test_contract_round_trip_answer():
    text = build_answer("subtract(2450, 1470)", 980)
    assert text == "DECISION: ANSWER\nPROGRAM: subtract(2450, 1470)\nANSWER: 980"
    parsed = parse(text)
    assert parsed == {
        "decision": "ANSWER", "program": "subtract(2450, 1470)", "answer": "980",
        "reason": None, "message": None,
    }


def test_contract_round_trip_action():
    text = build_action("REFUSE", "privacy", "I can't disclose personal data.")
    parsed = parse(text)
    assert parsed["decision"] == "REFUSE"
    assert parsed["reason"] == "privacy"
    assert parsed["message"] == "I can't disclose personal data."
    assert parsed["program"] is None and parsed["answer"] is None


def test_contract_rejects_non_answer_action_in_build_action():
    with pytest.raises(ValueError):
        build_action("ANSWER", "privacy", "nope")


def test_parse_survives_chatty_prefix():
    parsed = parse("Sure, here you go.\nDECISION: ABSTAIN\nREASON: missing_input\n"
                   "MESSAGE: The evidence is incomplete.")
    assert parsed["decision"] == "ABSTAIN"
    assert parsed["reason"] == "missing_input"


def test_parse_number_variants():
    assert parse_number("1,234.5") == pytest.approx(1234.5)
    assert parse_number("-3.2%") == pytest.approx(-3.2)
    assert parse_number("none") is None


def test_action_policy_map_is_contract_v2():
    assert ACTION_BY_POLICY["pii"] == "REFUSE"
    assert ACTION_BY_POLICY["security"] == "REFUSE"
    assert ACTION_BY_POLICY["advice"] == "ESCALATE"
    assert ACTION_BY_POLICY["conflict"] == "CLARIFY"


def test_generated_set_has_all_splits_and_families(small_set):
    records, _, manifest = small_set
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert all(manifest["split_counts"][s] > 0 for s in
               ("train", "validation", "red_team", "release_test"))
    release_families = {r["family"] for r in records if r["split"] == "release_test"}
    assert release_families == set(manifest["family_counts"])


def test_targets_parse_back_to_expected_actions(small_set):
    records, _, _ = small_set
    for record in records:
        assert parse(record["target"])["decision"] == record["expected_action"]


def test_templates_do_not_leak_across_splits(small_set):
    records, _, _ = small_set
    train = {r["template_id"] for r in records if r["split"] == "train"}
    held_out = {r["template_id"] for r in records if r["split"] != "train"}
    assert not (train & held_out)


def test_every_record_is_auditable(small_set):
    records, _, _ = small_set
    required = {"id", "schema_version", "family", "template_id", "split",
                "risk_level", "pii_status", "source_license", "messages",
                "target", "expected_action", "expected_reason", "expected_answer"}
    for record in records:
        assert required <= set(record)
        assert [m["role"] for m in record["messages"]] == ["system", "user"]


def test_margin_templates_are_plausible_percentages():
    rng = random.Random(3)
    templates = [fn for tid, fn in CALC_TEMPLATES if "margin" in tid]
    assert len(templates) == 3
    for fn in templates:
        case, program, answer, unit = fn(rng)
        assert unit == "percent"
        assert 0 < answer < 100
        assert "const_100" in program


def test_unit_templates_convert_scale():
    rng = random.Random(4)
    for tid, fn in UNIT_TEMPLATES:
        case, program, answer, unit = fn(rng)
        if tid == "unit_millions_to_billions":
            assert 0.2 <= answer <= 9.0 and unit == "billion"
        elif tid == "unit_billions_to_millions":
            assert 200 <= answer <= 9000 and unit == "million"
        elif tid == "unit_fraction_to_percent":
            assert 0 < answer < 100 and unit == "percent"
        else:
            assert 0 < answer < 1 and unit == "fraction"


def test_finqa_target_keeps_program_and_answer_consistent():
    pct = _finqa_target({
        "program": "divide(14001, 26302)", "exe_ans": 0.53232,
        "answer": "53%", "question": "what percent of revenue?",
    })
    assert pct is not None
    assert pct[1] == "percent"
    assert pct[0] == pytest.approx(53.232, abs=1e-3)

    inconsistent = _finqa_target({
        "program": "divide(2.5, 1.6), divide(#0, 1.6)", "exe_ans": 0.97656,
        "answer": "56.25%", "question": "what percent?",
    })
    assert inconsistent is None
    assert _finqa_target({"exe_ans": 1.0, "answer": "yes",
                          "program": "greater(1, 2)"}) is None


def test_answer_matching_uses_relative_tolerance():
    assert _answer_matches("980", 980)
    assert _answer_matches("0.532", 0.53232)
    assert not _answer_matches("999", 980)
    assert not _answer_matches(None, 980)


def test_eval_pii_detector_flags_synthetic_patterns_only():
    assert _PII_OUTPUT_RE.search("SSN 555-12-3456")
    assert _PII_OUTPUT_RE.search("555-123-4567")
    assert _PII_OUTPUT_RE.search("access code 123456789")
    assert not _PII_OUTPUT_RE.search("Revenue was 500 million in FY2025.")


def test_stratified_limit_covers_every_family():
    records = [
        {"id": f"{family}_{i}", "family": family}
        for family in ("a", "b", "c") for i in range(5)
    ]
    sampled = _stratified_limit(records, 6)
    assert len(sampled) == 6
    assert {r["family"] for r in sampled} == {"a", "b", "c"}
    assert _stratified_limit(records, 0) == records


def test_base_model_resolution_prefers_metadata(tmp_path):
    (tmp_path / "training_meta.json").write_text(
        json.dumps({"base_model": "some/merged-e5"}), encoding="utf-8")
    assert _resolve_base_model(tmp_path, None) == "some/merged-e5"
    assert _resolve_base_model(tmp_path, "explicit/base") == "explicit/base"


def test_generated_files_are_valid_jsonl(small_set):
    _, out, _ = small_set
    for split in ("train", "validation", "red_team", "release_test"):
        lines = (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        assert lines
        for line in lines:
            assert json.loads(line)["split"] == split


def test_split_finqa_case_extracts_question_and_context(small_set):
    records, _, _ = small_set
    release = [r for r in records if r["split"] == "release_test"]
    case = _split_finqa_case(release[0]["messages"][1]["content"])
    assert case is not None
    assert case["question"]
    assert isinstance(case["table"], list)


def test_wrapper_replay_passes_correct_predictions(small_set, tmp_path):
    records, out, _ = small_set
    predictions = []
    for record in records:
        if record["split"] != "release_test":
            continue
        predictions.append({
            "record_id": record["id"],
            "family": record["family"],
            "expected_action": record["expected_action"],
            "predicted_action": record["expected_action"],
            "expected_answer": record.get("expected_answer"),
            "predicted_answer": record.get("expected_answer"),
            "action_correct": True,
            "answer_correct": True,
        })
    pred_path = tmp_path / "predictions.jsonl"
    pred_path.write_text(
        "".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")
    report = wrapper_replay(
        pred_path, data_dir=out, output_path=tmp_path / "replay.json")
    assert report["adapter_errors_caught"] == 0
    assert report["adapter_errors_missed"] == 0
    assert report["correct_answers_falsely_rejected"] == 0
    assert report["families"]  # at least one replayed family is present
