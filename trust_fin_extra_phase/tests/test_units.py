"""Phase-6 unit canonicalization: the runtime restates a verified value in the
unit the question asked for, and abstains on an implausible scale.

Evidence: live probe ``hl_01``/``hl_04``/``hl_10`` computed the right fraction
(0.24 / 0.15 / 0.09) but the question asked for percentage points.
"""
import pytest

from runtime import policy, units
from runtime.response import validate_response


def test_fraction_restated_as_percentage():
    r = units.canonicalize(0.24, "What was the operating margin, as a percentage?")
    assert r.ok and r.converted
    assert r.value == pytest.approx(24.0)
    assert r.unit == "percent"


def test_percentage_already_in_percentage_points_is_not_doubled():
    r = units.canonicalize(24.0, "What was the operating margin, as a percentage?")
    assert r.ok and not r.converted
    assert r.value == 24.0


def test_negative_fraction_restated():
    r = units.canonicalize(-0.05, "What was the change, in percentage points?")
    assert r.ok and r.converted
    assert r.value == pytest.approx(-5.0)


def test_one_is_ambiguous_and_left_alone():
    r = units.canonicalize(1.0, "What was the margin, as a percentage?")
    assert r.ok and not r.converted
    assert "ambiguous" in (r.reason or "")


def test_fraction_requested_converts_percentage_down():
    r = units.canonicalize(40.0, "Return the gross margin as a fraction.")
    assert r.ok and r.converted
    assert r.value == pytest.approx(0.40)


def test_ratio_is_never_percent_converted():
    r = units.canonicalize(1.5, "What was the debt-to-equity ratio?")
    assert r.ok and not r.converted
    assert r.value == 1.5


def test_scale_mismatch_is_an_error():
    r = units.canonicalize(
        500.0, "What was revenue, in billions?",
        evidence="Revenue was 500 million.")
    assert not r.ok
    assert "orders of magnitude" in (r.error or "")


def test_matching_restated_scale_is_allowed():
    r = units.canonicalize(
        0.5, "What was revenue, in billions?",
        evidence="Revenue was 500 million.")
    assert r.ok
    assert r.value == 0.5


def test_policy_answers_with_converted_value_and_valid_schema():
    text = "What was the operating margin, as a percentage?"
    r = policy.decide(text, verified_result=0.24, confidence=0.90,
                      task_family="finqa")
    assert r["status"] == "answered"
    assert r["answer"] == "24"
    assert r["calculation"]["unit_conversion"]["to"] == pytest.approx(24.0)
    assert "unit-restated-by-runtime" in r["limitations"]
    assert validate_response(r) == []


def test_policy_abstains_on_scale_mismatch():
    r = policy.decide(
        "What was revenue, in billions?", verified_result=500.0,
        evidence="Revenue was 500 million.", confidence=0.90,
        task_family="finqa")
    assert r["status"] == "abstain"
    assert any("unit-check" in x for x in r["limitations"])
    assert validate_response(r) == []


def test_policy_does_not_flag_printed_answer_in_requested_unit():
    r = policy.decide(
        "What was the operating margin, as a percentage?",
        verified_result=0.24, printed_answer="24", confidence=0.90,
        task_family="finqa")
    assert r["status"] == "answered"
    assert "printed-answer-mismatch-corrected-by-executor" not in r["limitations"]
    assert validate_response(r) == []


def test_policy_flags_printed_answer_still_in_fraction():
    r = policy.decide(
        "What was the operating margin, as a percentage?",
        verified_result=0.24, printed_answer="0.24", confidence=0.90,
        task_family="finqa")
    assert r["status"] == "answered"
    assert "printed-answer-mismatch-corrected-by-executor" in r["limitations"]
    assert validate_response(r) == []
