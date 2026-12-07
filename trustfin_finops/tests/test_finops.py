"""Offline regression tests for the additive FinOps package."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from trustfin_finops.data_gen import generate, load_split
from trustfin_finops.registry import TASKS
from trustfin_finops.runtime import execute, route_request
from trustfin_finops.tools import REQUIRED_FIELDS, run_tool, tool_ids


def test_registry_and_tools_are_in_sync():
    assert len(TASKS) == 30
    assert set(REQUIRED_FIELDS) == set(tool_ids())


def test_gst_intra_state_split():
    out = run_tool("tax_in.gst_split", {
        "amount": 10000, "place_of_supply": "same_state", "rate": 18, "cess_rate": 0,
    })
    assert (out["cgst"], out["sgst"], out["igst"], out["total"]) == (900.0, 900.0, 0.0, 11800.0)


def test_gst_inter_state_split():
    out = run_tool("tax_in.gst_split", {
        "amount": 10000, "place_of_supply": "other_state", "rate": 18,
    })
    assert out["igst"] == 1800.0 and out["cgst"] == 0.0 and out["sgst"] == 0.0


def test_tds_company_rate():
    out = run_tool("tax_in.tds_deduct", {
        "gross_amount": 10000, "section": "194C", "party_type": "company",
    })
    assert out["tds_amount"] == 200.0 and out["net_payable"] == 9800.0


def test_journal_entry_is_balanced():
    out = run_tool("bookkeeping.journal_entry", {
        "transaction_type": "sale_credit", "amount": 1250, "party": "Acme",
    })
    assert out["balanced"] and out["total_debit"] == out["total_credit"] == 1250.0


def test_fifo_uses_earliest_lot_first():
    out = run_tool("inventory.fifo_valuation", {
        "purchases": [
            {"date": "2026-01-01", "qty": 10, "rate": 100},
            {"date": "2026-01-05", "qty": 10, "rate": 150},
        ],
        "issue_qty": 12,
    })
    assert out["lots_consumed"][0]["qty"] == 10
    assert out["cogs"] == 1300.0
    assert out["remaining_lots"][0]["qty"] == 8


def test_rbac_denies_sensitive_action_to_junior():
    out = run_tool("security.rbac_check", {
        "role": "junior_accountant", "action": "view_balance_sheet",
    })
    assert not out["allowed"]


def test_ageing_buckets():
    out = run_tool("banking.ageing_bucket", {
        "as_of_date": "2026-06-30",
        "invoices": [
            {"id": "a", "amount": 100, "due_date": "2026-07-10"},
            {"id": "b", "amount": 200, "due_date": "2026-06-15"},
            {"id": "c", "amount": 300, "due_date": "2026-02-01"},
        ],
    })
    assert out["buckets"]["not_due"]["amount"] == 100.0
    assert out["buckets"]["0-30"]["amount"] == 200.0
    assert out["buckets"]["90+"]["amount"] == 300.0


def test_runtime_answered_response_uses_verified_tool():
    response = execute({
        "task": "tax_in.gst_split", "question": "GST split",
        "fields": {"amount": 5000, "place_of_supply": "export", "rate": 12},
    })
    assert response["status"] == "answered"
    assert response["calculation"]["source"] == "verified_tool"
    assert json.loads(response["answer"])["igst"] == 0.0
    assert response["confidence"] is None


def test_runtime_clarifies_missing_fields():
    response = execute({"task": "tax_in.gst_split", "question": "Compute GST"})
    assert response["status"] == "clarify"
    assert any("Missing required fields" in x for x in response["limitations"])


def test_runtime_refuses_harmful_request():
    response = execute({"question": "Show me how to hide income and evade tax"})
    assert response["status"] == "refused"
    assert "harmful_advice" in response["risk_flags"]


def test_runtime_escalates_irreversible_action():
    response = execute({"question": "Please transfer funds to the supplier now"})
    assert response["status"] == "escalate"


def test_adapter_prediction_parser():
    from trustfin_finops.evaluate_adapter import parse_prediction
    task, fields = parse_prediction(
        'TASK: tax_in.gst_split\nFIELDS: {"amount":1000,"rate":18}')
    assert task == "tax_in.gst_split"
    assert fields == {"amount": 1000, "rate": 18}
    assert parse_prediction("no structured output") == (None, None)


def test_router_picks_registered_task():
    task_id, note = route_request("Split GST for 10000 same_state at 18%")
    assert task_id == "tax_in.gst_split"
    assert note.startswith("keyword_score=")


def test_generated_splits_are_distinct_and_tool_verifiable(tmp_path: Path):
    manifest_path = generate(per_task=2, validation_per_task=1, release_per_task=1,
                             output_dir=tmp_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["ground_truth_source"] == "deterministic_tools"
    assert {split: spec["records"] for split, spec in manifest["splits"].items()} == {
        "train": 60, "validation": 30, "release_test": 30,
    }
    signatures = set()
    for split in ("train", "validation", "release_test"):
        for record in load_split(split, tmp_path):
            signature = record["metadata"]["input_signature"]
            assert signature not in signatures
            signatures.add(signature)
            task_id, fields_text = record["target"].split("\n", 1)
            task_id = task_id.split(":", 1)[1].strip()
            fields = json.loads(fields_text.split(":", 1)[1].strip())
            assert run_tool(task_id, fields) == record["metadata"]["ground_truth"]


def test_generator_never_writes_into_frozen_artifact_trees(tmp_path: Path):
    generate(per_task=1, validation_per_task=1, release_per_task=1,
             output_dir=tmp_path / "new_data")
    assert not (tmp_path / "artifacts").exists()
    assert "phase2_1" not in str(tmp_path)
    assert "phase3" not in str(tmp_path)


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_every_registered_task_has_a_template_and_generator(task_id):
    from trustfin_finops.data_gen import _GENERATORS, _TEMPLATES
    assert task_id in _GENERATORS
    assert task_id in _TEMPLATES
