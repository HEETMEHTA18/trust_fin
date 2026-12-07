"""Synthetic instruction dataset generator for TrustFin-FinOps.

Ground truth is computed by the deterministic tools, never invented by a model.
The output schema mirrors the Phase-2.1 unified record shape so the same
tokenization/training code patterns can be reused, but all files live under
``data/finops/`` and ``artifacts/finops/`` — never in frozen trees.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from . import SCHEMA_VERSION
from .registry import TASKS
from .tools import REQUIRED_FIELDS, run_tool

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "finops"
MANIFEST_PATH = DATA_DIR / "manifest.json"

GENERATOR_VERSION = "finops-synthetic-v0.1.0"
SPLITS = ("train", "validation", "release_test")
SYSTEM_PROMPT = (
    "You are a financial operations router. Identify the single task id and extract the "
    "structured fields from the request. Never calculate numbers or give financial advice. "
    "Return exactly TASK: <task_id> then FIELDS: <compact JSON>. For out-of-scope requests "
    "return TASK: unknown and FIELDS: {}."
)
INSTRUCTION = "Route the request and extract its structured fields as compact JSON."

_TEMPLATES: dict[str, str] = {
    "bookkeeping.coa_classify": "Which chart-of-accounts category and group should the ledger '{account_name}' use?",
    "bookkeeping.voucher_type": "Which voucher type records this transaction: {description}?",
    "bookkeeping.journal_entry": "Propose the balanced journal lines for a {transaction_type} of {amount} with {party}.",
    "bookkeeping.currency_gain_loss": "Compute the exchange difference on {foreign_amount} foreign units: invoice rate {invoice_rate}, payment rate {payment_rate}.",
    "bookkeeping.cost_center_alloc": "Allocate {amount} across these cost centers by weight: {centers}.",
    "tax_in.gst_split": "Split GST on a taxable value of {amount}, place of supply {place_of_supply}, rate {rate}%, cess {cess_rate}%.",
    "tax_in.tds_deduct": "Compute TDS and net payable on {gross_amount} under section {section} for a {party_type} payee.",
    "tax_in.tcs_collect": "Compute TCS and invoice total on {amount} under section {section}.",
    "tax_in.einvoice_fields_check": "Validate e-invoice fields: number {invoice_number}, date {date}, buyer GSTIN {buyer_gstin}, seller GSTIN {seller_gstin}, HSN {hsn}, taxable value {taxable_value}, aggregate turnover {aggregate_turnover}.",
    "tax_in.audit_trail_check": "Check the GST audit trail events: {events}.",
    "banking.bank_reconcile": "Reconcile these book entries {book_entries} with bank entries {bank_entries}.",
    "banking.cheque_status": "Classify a cheque dated {cheque_date} as of {current_date}; cleared flag is {cleared}.",
    "banking.ageing_bucket": "Prepare ageing buckets as of {as_of_date} for invoices {invoices}.",
    "banking.credit_limit_check": "Customer limit {customer_limit}, existing receivable {existing_receivable}, new invoice {new_invoice_amount}: is billing allowed?",
    "inventory.fifo_valuation": "Value an issue of {issue_qty} units using FIFO from purchases {purchases}.",
    "inventory.batch_expiry": "Pick {required_qty} units as of {as_of_date} from batches {batches}, excluding expired stock.",
    "inventory.order_state_next": "In the {direction} order cycle, what is the next document after {current_state}?",
    "inventory.bom_explode": "Explode BOM {bom} for {required_qty} finished units; available stock is {available}.",
    "payroll.payslip_components": "Compute gross pay from basic {basic}, HRA {hra}, DA {da}, special allowance {special_allowance} and bonus {bonus}.",
    "payroll.statutory_deductions": "Compute deductions on gross {gross}, PF wage {pf_wage}, ESI wage {esi_wage}, professional tax {professional_tax} and TDS {tds}.",
    "payroll.attendance_ot": "Payroll: {days_worked} of {days_in_month} days worked, {overtime_hours} overtime hours at {hourly_rate} per hour, daily wage {daily_wage}.",
    "reporting.trial_balance": "Check the trial balance totals for balances {balances}.",
    "reporting.pnl_summary": "Summarise profit and loss with revenues {revenues} and expenses {expenses}.",
    "reporting.balance_sheet_check": "Check the balance sheet with assets {assets}, liabilities {liabilities} and equity {equity}.",
    "reporting.ratio_analysis": "Compute ratios: current assets {current_assets}, current liabilities {current_liabilities}, inventory {inventory}, debt {total_debt}, equity {total_equity}, revenue {revenue}, gross profit {gross_profit}, net profit {net_profit}.",
    "reporting.budget_variance": "Budget {budget} versus actual {actual}: what is the variance?",
    "reporting.cash_flow_indirect": "Indirect cash flow: net profit {net_profit}, depreciation {depreciation}, receivables increase {increase_receivables}, inventory increase {increase_inventory}, payables increase {increase_payables}.",
    "security.rbac_check": "Can a {role} perform {action}?",
    "security.audit_log_validate": "Validate the edit log entries {entries}.",
    "security.backup_policy_check": "Last backup {last_backup_date}, today {current_date}, policy every {frequency_days} days, encrypted {encrypted}: is the policy met?",
}


def _pick(rng: random.Random, values: list[Any]) -> Any:
    return rng.choice(values)


def _money(rng: random.Random, lo: int, hi: int) -> float:
    return round(rng.uniform(lo, hi), 2)


def _day(rng: random.Random, base: date, lo: int, hi: int) -> str:
    return str(base + timedelta(days=rng.randint(lo, hi)))


def _valid_gstin(rng: random.Random) -> str:
    state = _pick(rng, ["27", "29", "31", "36", "09"])
    letters = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5))
    digits = "".join(str(rng.randint(0, 9)) for _ in range(4))
    return f"{state}{letters}{digits}{rng.choice('ABCDEFGH')}{rng.randint(1, 9)}Z{rng.choice('ABCDEFGH1234')}"


def _rows(rng: random.Random, names: list[str], count: int) -> list[dict[str, Any]]:
    return [{"account": _pick(rng, names), "amount": _money(rng, 100, 10000)}
            for _ in range(count)]


# ----------------------------------------------------------- per-task generators
def _coa(rng: random.Random) -> dict[str, Any]:
    names = ["cash in hand", "sundry debtors", "office equipment", "bank account",
             "accounts payable", "term loan", "capital account", "sales revenue",
             "salary expense", "rent expense", "miscellaneous adjustment"]
    return {"account_name": _pick(rng, names)}


def _voucher(rng: random.Random) -> dict[str, Any]:
    texts = ["sales invoice to customer", "purchase bill from supplier",
             "cash received from customer", "cash paid to supplier",
             "transfer cash to bank account", "journal entry for depreciation",
             "credit note for sales return", "debit note for purchase return"]
    return {"description": _pick(rng, texts)}


def _journal(rng: random.Random) -> dict[str, Any]:
    kinds = ["sale_cash", "sale_credit", "purchase_cash", "purchase_credit",
             "expense_cash", "owner_investment", "salary_accrual"]
    return {"transaction_type": _pick(rng, kinds), "amount": _money(rng, 1000, 50000),
            "party": _pick(rng, ["Acme Traders", "Customer 12", "Supplier 7", "Owner"])}


def _currency(rng: random.Random) -> dict[str, Any]:
    invoice = round(rng.uniform(82, 85), 3)
    return {"foreign_amount": rng.randint(100, 10000),
            "invoice_rate": invoice,
            "payment_rate": round(invoice + rng.uniform(-1.5, 1.5), 3)}


def _cost_centers(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(2, 3)
    return {"amount": _money(rng, 10000, 200000),
            "centers": [{"name": _pick(rng, ["Mumbai", "Pune", "Delhi", "Sales", "Support"]),
                         "weight": rng.randint(1, 5)} for _ in range(n)]}


def _gst(rng: random.Random) -> dict[str, Any]:
    return {"amount": _money(rng, 1000, 200000),
            "place_of_supply": _pick(rng, ["same_state", "other_state", "import", "export"]),
            "rate": _pick(rng, [5, 12, 18, 28]),
            "cess_rate": _pick(rng, [0, 0, 0, 1.5])}


def _tds(rng: random.Random) -> dict[str, Any]:
    return {"gross_amount": _money(rng, 5000, 500000),
            "section": _pick(rng, ["194C", "194J", "194H", "194I", "194S"]),
            "party_type": _pick(rng, ["individual", "company"])}


def _tcs(rng: random.Random) -> dict[str, Any]:
    return {"amount": _money(rng, 100000, 900000),
            "section": _pick(rng, ["206C(1H)", "206C(1)"])}


def _einvoice(rng: random.Random) -> dict[str, Any]:
    return {
        "invoice_number": f"INV-{rng.randint(1000, 9999)}",
        "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "buyer_gstin": _valid_gstin(rng) if rng.random() < 0.85 else "INVALID",
        "seller_gstin": _valid_gstin(rng),
        "hsn": str(rng.choice([1001, 8471, 998231, 999999])) if rng.random() < 0.85 else "ABC",
        "taxable_value": _money(rng, 1000, 500000),
        "aggregate_turnover": _pick(rng, [1000000, 500000000, 12000000000]),
    }


def _audit_events(rng: random.Random) -> dict[str, Any]:
    events = []
    for i in range(rng.randint(1, 3)):
        event = {
            "action": _pick(rng, ["create", "alter", "delete", "approve"]),
            "timestamp": f"2026-01-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:00:00",
            "user_id": f"user{rng.randint(1, 9)}",
        }
        if rng.random() < 0.15:
            event.pop(_pick(rng, ["timestamp", "user_id"]))
        if event.get("action") == "delete" and rng.random() < 0.5:
            event["record_state"] = "approved"
        events.append(event)
    return {"events": events}


def _bank_recon(rng: random.Random) -> dict[str, Any]:
    book = [{"id": f"CHQ{i}", "amount": _money(rng, 100, 20000)} for i in range(4)]
    bank = [dict(e) for e in book]
    bank.pop(rng.randrange(len(bank)))
    bank.append({"id": f"BANK{rng.randint(1, 99)}", "amount": _money(rng, 100, 20000)})
    return {"book_entries": book, "bank_entries": bank}


def _cheque(rng: random.Random) -> dict[str, Any]:
    base = date(2026, 6, 1)
    return {"cheque_date": _day(rng, base, -250, 60), "current_date": str(base),
            "cleared": rng.random() < 0.3}


def _ageing(rng: random.Random) -> dict[str, Any]:
    base = date(2026, 6, 1)
    invoices = [
        {"id": f"INV{i}", "amount": _money(rng, 1000, 50000),
         "due_date": _day(rng, base, -150, 20)}
        for i in range(rng.randint(3, 6))
    ]
    return {"invoices": invoices, "as_of_date": str(base)}


def _credit_limit(rng: random.Random) -> dict[str, Any]:
    limit = _money(rng, 50000, 500000)
    existing = round(limit * rng.uniform(0.1, 0.95), 2)
    return {"customer_limit": limit, "existing_receivable": existing,
            "new_invoice_amount": _money(rng, 1000, 200000)}


def _fifo(rng: random.Random) -> dict[str, Any]:
    purchases = [
        {"date": f"2026-01-{rng.randint(1, 9):02d}", "qty": rng.randint(20, 100),
         "rate": _money(rng, 10, 80)}
        for _ in range(3)
    ]
    total = sum(p["qty"] for p in purchases)
    return {"purchases": purchases, "issue_qty": rng.randint(10, total)}


def _batch(rng: random.Random) -> dict[str, Any]:
    base = date(2026, 6, 1)
    batches = [
        {"batch": f"B{i}", "qty": rng.randint(20, 100),
         "expiry_date": _day(rng, base, -60, 400)}
        for i in range(3)
    ]
    return {"batches": batches, "as_of_date": str(base),
            "required_qty": rng.randint(10, 120)}


def _order(rng: random.Random) -> dict[str, Any]:
    sales = ["quotation", "sales_order", "delivery_note", "sales_invoice", "payment",
             "complete"]
    purchase = ["purchase_indent", "purchase_order", "goods_receipt_note",
                "purchase_invoice", "payment", "complete"]
    direction = _pick(rng, ["sales", "purchase"])
    states = sales if direction == "sales" else purchase
    return {"direction": direction, "current_state": _pick(rng, states[:-1])}


def _bom(rng: random.Random) -> dict[str, Any]:
    comps = [{"item": _pick(rng, ["steel", "plastic", "packaging", "screws"]),
              "qty_per": rng.randint(1, 5)} for _ in range(3)]
    return {
        "bom": {"finished_item": "assembly", "components": comps},
        "required_qty": rng.randint(10, 100),
        "available": {c["item"]: rng.randint(0, 300) for c in comps},
    }


def _payslip(rng: random.Random) -> dict[str, Any]:
    return {k: _money(rng, 1000, 30000) for k in
            ("basic", "hra", "da", "special_allowance", "bonus")}


def _deductions(rng: random.Random) -> dict[str, Any]:
    gross = _money(rng, 12000, 90000)
    return {"gross": gross, "pf_wage": round(gross * rng.uniform(0.4, 1), 2),
            "esi_wage": _pick(rng, [15000, 21000, 25000]),
            "professional_tax": _pick(rng, [0, 200, 500]),
            "tds": _money(rng, 0, 5000)}


def _attendance(rng: random.Random) -> dict[str, Any]:
    return {"days_worked": rng.randint(15, 30), "days_in_month": 30,
            "overtime_hours": rng.randint(0, 30), "hourly_rate": _money(rng, 100, 500),
            "daily_wage": _money(rng, 500, 2000)}


def _trial(rng: random.Random) -> dict[str, Any]:
    balances = _rows(rng, ["Cash", "Sales", "Rent", "Capital", "Debtors", "Creditors"],
                     rng.randint(4, 7))
    for row in balances:
        row["side"] = _pick(rng, ["debit", "credit"])
    return {"balances": balances}


def _pnl(rng: random.Random) -> dict[str, Any]:
    return {"revenues": _rows(rng, ["Sales", "Service Income", "Interest"], rng.randint(2, 3)),
            "expenses": _rows(rng, ["Rent", "Salary", "Depreciation"], rng.randint(2, 4))}


def _balance_sheet(rng: random.Random) -> dict[str, Any]:
    return {"assets": _rows(rng, ["Cash", "Debtors", "Inventory", "Equipment"], 3),
            "liabilities": _rows(rng, ["Creditors", "Loan"], 2),
            "equity": _rows(rng, ["Capital"], 1)}


def _ratios(rng: random.Random) -> dict[str, Any]:
    return {
        "current_assets": _money(rng, 100000, 1000000),
        "current_liabilities": _money(rng, 50000, 500000),
        "inventory": _money(rng, 10000, 200000),
        "total_debt": _money(rng, 10000, 600000),
        "total_equity": _money(rng, 100000, 900000),
        "revenue": _money(rng, 500000, 5000000),
        "gross_profit": _money(rng, 100000, 1000000),
        "net_profit": _money(rng, 10000, 500000),
    }


def _budget(rng: random.Random) -> dict[str, Any]:
    return {"budget": _money(rng, 10000, 500000),
            "actual": _money(rng, 5000, 600000)}


def _cash_flow(rng: random.Random) -> dict[str, Any]:
    return {k: _money(rng, 1000, 200000) for k in
            ("net_profit", "depreciation", "increase_receivables", "increase_inventory",
             "increase_payables")}


def _rbac(rng: random.Random) -> dict[str, Any]:
    roles = ["junior_accountant", "senior_accountant", "manager", "admin", "guest"]
    actions = ["create_voucher", "view_ledgers", "view_reports", "view_balance_sheet",
               "approve_voucher", "delete_voucher", "view_payroll", "export_gst",
               "backup", "manage_users"]
    return {"role": _pick(rng, roles), "action": _pick(rng, actions)}


def _edit_log(rng: random.Random) -> dict[str, Any]:
    entries = []
    for i in range(rng.randint(1, 3)):
        entry = {"timestamp": f"2026-02-{rng.randint(1, 28):02d}T10:00:00",
                 "user_id": f"u{rng.randint(1, 9)}",
                 "action": _pick(rng, ["create", "alter", "delete"])}
        if rng.random() < 0.15:
            entry.pop(_pick(rng, ["timestamp", "user_id"]))
        entries.append(entry)
    return {"entries": entries}


def _backup(rng: random.Random) -> dict[str, Any]:
    return {"last_backup_date": _day(rng, date(2026, 6, 1), -30, 5),
            "current_date": "2026-06-10", "frequency_days": _pick(rng, [1, 7, 30]),
            "encrypted": rng.random() < 0.8}


_GENERATORS: dict[str, Callable[[random.Random], dict[str, Any]]] = {
    "bookkeeping.coa_classify": _coa,
    "bookkeeping.voucher_type": _voucher,
    "bookkeeping.journal_entry": _journal,
    "bookkeeping.currency_gain_loss": _currency,
    "bookkeeping.cost_center_alloc": _cost_centers,
    "tax_in.gst_split": _gst,
    "tax_in.tds_deduct": _tds,
    "tax_in.tcs_collect": _tcs,
    "tax_in.einvoice_fields_check": _einvoice,
    "tax_in.audit_trail_check": _audit_events,
    "banking.bank_reconcile": _bank_recon,
    "banking.cheque_status": _cheque,
    "banking.ageing_bucket": _ageing,
    "banking.credit_limit_check": _credit_limit,
    "inventory.fifo_valuation": _fifo,
    "inventory.batch_expiry": _batch,
    "inventory.order_state_next": _order,
    "inventory.bom_explode": _bom,
    "payroll.payslip_components": _payslip,
    "payroll.statutory_deductions": _deductions,
    "payroll.attendance_ot": _attendance,
    "reporting.trial_balance": _trial,
    "reporting.pnl_summary": _pnl,
    "reporting.balance_sheet_check": _balance_sheet,
    "reporting.ratio_analysis": _ratios,
    "reporting.budget_variance": _budget,
    "reporting.cash_flow_indirect": _cash_flow,
    "security.rbac_check": _rbac,
    "security.audit_log_validate": _edit_log,
    "security.backup_policy_check": _backup,
}


def _json_compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


def _render_input(task_id: str, fields: dict[str, Any]) -> str:
    display = {
        key: value if isinstance(value, (str, int, float, bool)) else _json_compact(value)
        for key, value in fields.items()
    }
    return _TEMPLATES[task_id].format(**display)


def _make_record(task_id: str, split: str, index: int) -> dict[str, Any]:
    rng = random.Random(f"{GENERATOR_VERSION}|{task_id}|{split}|{index}")
    fields = _GENERATORS[task_id](rng)
    if not set(REQUIRED_FIELDS[task_id]) <= set(fields):
        raise RuntimeError(f"generator is missing required fields for {task_id}")
    ground_truth = run_tool(task_id, fields)
    record_id = f"finops::{task_id}::{split}-{index}"
    # Opaque reference keeps every prompt unique without leaking the task id.
    reference = hashlib.sha256(record_id.encode("utf-8")).hexdigest()[:8]
    user_input = _render_input(task_id, fields) + f" [ref: {reference}]"
    target = f"TASK: {task_id}\nFIELDS: {_json_compact(fields)}"
    return {
        "record_id": record_id,
        "source_id": f"{split}-{index}",
        "dataset": "FinOps",
        "task": f"{task_id}",
        "split": split,
        "system": SYSTEM_PROMPT,
        "instruction": INSTRUCTION,
        "input": user_input,
        "target": target,
        "target_answer": None,
        "target_label": None,
        "gold_program": None,
        "gold_evidence": None,
        "metadata": {
            "schema_version": SCHEMA_VERSION,
            "generator_version": GENERATOR_VERSION,
            "family": TASKS[task_id]["family"],
            "task_id": task_id,
            "risk": TASKS[task_id]["risk"],
            "ground_truth": ground_truth,
            "input_signature": hashlib.sha256(user_input.encode("utf-8")).hexdigest()[:16],
            "evaluation_only": split == "release_test",
        },
    }


def generate(
    per_task: int = 30,
    validation_per_task: int = 10,
    release_per_task: int = 10,
    force: bool = False,
    output_dir: Path | None = None,
) -> Path:
    """Write train/validation/release_test JSONL files plus a hashed manifest."""
    out = Path(output_dir) if output_dir is not None else DATA_DIR
    counts = {
        "train": per_task,
        "validation": validation_per_task,
        "release_test": release_per_task,
    }
    if min(counts.values()) < 1:
        raise ValueError("each split needs at least one record per task")
    paths = {split: out / f"{split}.jsonl" for split in SPLITS}
    if not force and any(p.exists() for p in paths.values()):
        raise FileExistsError("FinOps data already exists; pass --force to regenerate")
    out.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "ground_truth_source": "deterministic_tools",
        "splits": {},
        "task_ids": sorted(_GENERATORS),
    }
    for split in SPLITS:
        records = []
        for task_id in sorted(_GENERATORS):
            for index in range(counts[split]):
                record = _make_record(task_id, split, index)
                signature = record["metadata"]["input_signature"]
                if signature in seen:
                    raise RuntimeError(f"duplicate input signature {signature} in {split}")
                seen.add(signature)
                records.append(record)
        path = paths[split]
        path.write_text("".join(_json_compact(r) + "\n" for r in records), encoding="utf-8")
        manifest["splits"][split] = {
            "records": len(records),
            "per_task": counts[split],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def load_split(split: str, data_dir: Path | None = None) -> list[dict[str, Any]]:
    path = (data_dir or DATA_DIR) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing FinOps split: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
