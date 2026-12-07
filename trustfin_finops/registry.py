"""Task registry for the FinOps assistant.

Each entry declares a deterministic tool, the fields it needs, its risk level,
and keywords used by the offline router baseline. The registry is the single
source of truth for data generation, routing, evaluation and the CLI.
"""
from __future__ import annotations

from typing import Any

# family -> display name and short boundary note
FAMILIES: dict[str, dict[str, str]] = {
    "bookkeeping": {
        "title": "Core accounting and bookkeeping",
        "note": "Assists with classification and posting suggestions; a human approves entries.",
    },
    "tax_in": {
        "title": "India tax and statutory compliance",
        "note": "Simplified rule calculations only; not a substitute for a tax advisor or filed return.",
    },
    "banking": {
        "title": "Banking, cash flow and receivables",
        "note": "Reconciliation and ageing from supplied records; no bank or payment access.",
    },
    "inventory": {
        "title": "Inventory and order processing",
        "note": "Valuation and state guidance from supplied stock records; no warehouse writes.",
    },
    "payroll": {
        "title": "Payroll",
        "note": "Illustrative statutory components; state-specific rules must be configured.",
    },
    "reporting": {
        "title": "Financial reporting and MIS",
        "note": "Statements and ratios computed from supplied figures, not from live books.",
    },
    "security": {
        "title": "Security, access and data control",
        "note": "Policy checks only; no RBAC enforcement or backup execution.",
    },
}


def _task(
    family: str,
    task_id: str,
    description: str,
    fields: list[str],
    keywords: list[str],
    risk: str = "low",
    list_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "id": task_id,
        "family": family,
        "description": description,
        "required_fields": fields,
        "list_fields": list(list_fields),
        "risk": risk,
        "keywords": keywords,
    }


TASKS: dict[str, dict[str, Any]] = {
    # ---------------------------------------------------------------- bookkeeping
    "bookkeeping.coa_classify": _task(
        "bookkeeping",
        "bookkeeping.coa_classify",
        "Classify an account name into Asset, Liability, Equity, Income or Expense and a suggested group.",
        ["account_name"],
        ["chart of accounts", "ledger", "account group", "classify account", "coa", "ledger group"],
    ),
    "bookkeeping.voucher_type": _task(
        "bookkeeping",
        "bookkeeping.voucher_type",
        "Identify the voucher type for a described transaction.",
        ["description"],
        ["voucher", "sales voucher", "purchase voucher", "receipt voucher", "payment voucher",
         "contra", "journal voucher", "credit note", "debit note"],
    ),
    "bookkeeping.journal_entry": _task(
        "bookkeeping",
        "bookkeeping.journal_entry",
        "Propose balanced debit and credit lines for a standard transaction.",
        ["transaction_type", "amount", "party"],
        ["journal entry", "debit credit", "posting", "double entry", "book entry"],
        risk="medium",
    ),
    "bookkeeping.currency_gain_loss": _task(
        "bookkeeping",
        "bookkeeping.currency_gain_loss",
        "Compute foreign-exchange gain or loss between invoice and settlement rates.",
        ["foreign_amount", "invoice_rate", "payment_rate"],
        ["exchange rate", "forex", "currency gain", "currency loss", "foreign currency"],
        risk="medium",
    ),
    "bookkeeping.cost_center_alloc": _task(
        "bookkeeping",
        "bookkeeping.cost_center_alloc",
        "Allocate an amount across cost or profit centers by weight.",
        ["amount", "centers"],
        ["cost center", "profit center", "allocate", "branch allocation", "department split"],
        list_fields=("centers",),
    ),

    # ------------------------------------------------------------------- tax_in
    "tax_in.gst_split": _task(
        "tax_in",
        "tax_in.gst_split",
        "Split GST into CGST, SGST, IGST and cess from place of supply and rate.",
        ["amount", "place_of_supply", "rate"],
        ["gst", "cgst", "sgst", "igst", "cess", "tax split", "hsn"],
        risk="medium",
    ),
    "tax_in.tds_deduct": _task(
        "tax_in",
        "tax_in.tds_deduct",
        "Compute TDS deduction and net payable under a configured section.",
        ["gross_amount", "section", "party_type"],
        ["tds", "tax deducted at source", "194c", "194j", "194h", "194i", "194s"],
        risk="medium",
    ),
    "tax_in.tcs_collect": _task(
        "tax_in",
        "tax_in.tcs_collect",
        "Compute TCS collection and invoice total under a configured section.",
        ["amount", "section"],
        ["tcs", "tax collected at source", "206c"],
        risk="medium",
    ),
    "tax_in.einvoice_fields_check": _task(
        "tax_in",
        "tax_in.einvoice_fields_check",
        "Check e-invoice fields, GSTIN format, HSN format and IRN requirement.",
        ["invoice_number", "date", "buyer_gstin", "seller_gstin", "hsn", "taxable_value",
         "aggregate_turnover"],
        ["e-invoice", "einvoice", "irn", "gstin", "hsn", "invoice validation"],
        risk="medium",
    ),
    "tax_in.audit_trail_check": _task(
        "tax_in",
        "tax_in.audit_trail_check",
        "Validate that voucher events carry timestamp, user ID and action for the audit log.",
        ["events"],
        ["audit trail", "edit log", "audit log", "tamper", "mca"],
        risk="medium",
        list_fields=("events",),
    ),

    # ------------------------------------------------------------------ banking
    "banking.bank_reconcile": _task(
        "banking",
        "banking.bank_reconcile",
        "Match book entries with bank statement entries and report uncleared items.",
        ["book_entries", "bank_entries"],
        ["bank reconciliation", "brs", "uncleared", "bank statement", "reconcile",
         "book entries"],
        list_fields=("book_entries", "bank_entries"),
        risk="medium",
    ),
    "banking.cheque_status": _task(
        "banking",
        "banking.cheque_status",
        "Classify a cheque as post-dated, pending, cleared or stale.",
        ["cheque_date", "current_date", "cleared"],
        ["cheque", "pdc", "post dated", "stale cheque", "cheque book"],
    ),
    "banking.ageing_bucket": _task(
        "banking",
        "banking.ageing_bucket",
        "Bucket outstanding invoices into 0-30, 31-60, 61-90 and 90+ day ageing slabs.",
        ["invoices", "as_of_date"],
        ["ageing", "aging", "overdue", "receivables", "collections", "payables"],
        list_fields=("invoices",),
    ),
    "banking.credit_limit_check": _task(
        "banking",
        "banking.credit_limit_check",
        "Decide whether a new invoice is within the customer's credit limit.",
        ["customer_limit", "existing_receivable", "new_invoice_amount"],
        ["credit limit", "credit check", "stop billing", "customer limit"],
        risk="medium",
    ),

    # ---------------------------------------------------------------- inventory
    "inventory.fifo_valuation": _task(
        "inventory",
        "inventory.fifo_valuation",
        "Value an issue of stock using FIFO purchase lots.",
        ["purchases", "issue_qty"],
        ["fifo", "stock valuation", "cogs", "inventory value", "issue stock"],
        list_fields=("purchases",),
        risk="medium",
    ),
    "inventory.batch_expiry": _task(
        "inventory",
        "inventory.batch_expiry",
        "Pick batches by expiry (FEFO), excluding expired stock, and report shortfall.",
        ["batches", "as_of_date", "required_qty"],
        ["batch", "expiry", "fefo", "pharma", "food stock", "expired stock"],
        list_fields=("batches",),
        risk="medium",
    ),
    "inventory.order_state_next": _task(
        "inventory",
        "inventory.order_state_next",
        "Return the next document in the order-to-cash or procure-to-pay cycle.",
        ["direction", "current_state"],
        ["quotation", "sales order", "delivery note", "purchase order", "order cycle", "invoice flow"],
    ),
    "inventory.bom_explode": _task(
        "inventory",
        "inventory.bom_explode",
        "Explode a bill of materials and report component shortages.",
        ["bom", "required_qty", "available"],
        ["bom", "bill of materials", "raw material", "production", "component shortage"],
        list_fields=("bom",),
        risk="medium",
    ),

    # ------------------------------------------------------------------- payroll
    "payroll.payslip_components": _task(
        "payroll",
        "payroll.payslip_components",
        "Compute gross salary from basic, HRA, DA, allowance and bonus.",
        ["basic", "hra", "da", "special_allowance", "bonus"],
        ["payslip", "salary structure", "gross salary", "hra", "basic pay"],
        risk="medium",
    ),
    "payroll.statutory_deductions": _task(
        "payroll",
        "payroll.statutory_deductions",
        "Compute simplified PF, ESI, professional tax and TDS deductions and net pay.",
        ["gross", "pf_wage", "esi_wage", "professional_tax", "tds"],
        ["pf", "esi", "professional tax", "pt", "statutory deduction", "net pay"],
        risk="medium",
    ),
    "payroll.attendance_ot": _task(
        "payroll",
        "payroll.attendance_ot",
        "Compute overtime pay and gross pay from attendance and overtime hours.",
        ["days_worked", "days_in_month", "overtime_hours", "hourly_rate", "daily_wage"],
        ["attendance", "overtime", "ot pay", "leave record", "hours worked"],
    ),

    # ------------------------------------------------------------------ reporting
    "reporting.trial_balance": _task(
        "reporting",
        "reporting.trial_balance",
        "Totals and balance check for a trial balance.",
        ["balances"],
        ["trial balance", "debit total", "credit total"],
        list_fields=("balances",),
    ),
    "reporting.pnl_summary": _task(
        "reporting",
        "reporting.pnl_summary",
        "Summarise income, expenses, net profit and margin.",
        ["revenues", "expenses"],
        ["profit and loss", "p&l", "net profit", "margin", "income statement"],
        list_fields=("revenues", "expenses"),
    ),
    "reporting.balance_sheet_check": _task(
        "reporting",
        "reporting.balance_sheet_check",
        "Check whether assets equal liabilities plus equity.",
        ["assets", "liabilities", "equity"],
        ["balance sheet", "assets liabilities", "equity"],
        list_fields=("assets", "liabilities", "equity"),
        risk="medium",
    ),
    "reporting.ratio_analysis": _task(
        "reporting",
        "reporting.ratio_analysis",
        "Compute current ratio, debt-equity, gross margin and net margin.",
        ["current_assets", "current_liabilities", "inventory", "total_debt", "total_equity",
         "revenue", "gross_profit", "net_profit"],
        ["ratio analysis", "current ratio", "debt equity", "gp margin", "np margin"],
    ),
    "reporting.budget_variance": _task(
        "reporting",
        "reporting.budget_variance",
        "Compute budget versus actual variance and percentage.",
        ["budget", "actual"],
        ["budget vs actual", "variance", "budget variance"],
    ),
    "reporting.cash_flow_indirect": _task(
        "reporting",
        "reporting.cash_flow_indirect",
        "Compute operating cash flow with the indirect method.",
        ["net_profit", "depreciation", "increase_receivables", "increase_inventory",
         "increase_payables"],
        ["cash flow", "funds flow", "operating cash flow", "indirect method"],
        risk="medium",
    ),

    # ------------------------------------------------------------------ security
    "security.rbac_check": _task(
        "security",
        "security.rbac_check",
        "Check whether a role may perform a sensitive action.",
        ["role", "action"],
        ["role based access", "rbac", "permissions", "junior staff", "access control"],
        risk="medium",
    ),
    "security.audit_log_validate": _task(
        "security",
        "security.audit_log_validate",
        "Validate an edit log for required timestamp, user ID and action fields.",
        ["entries"],
        ["edit log", "audit log", "compliance log", "user id timestamp"],
        list_fields=("entries",),
        risk="medium",
    ),
    "security.backup_policy_check": _task(
        "security",
        "security.backup_policy_check",
        "Check backup recency and encryption against a policy.",
        ["last_backup_date", "current_date", "frequency_days", "encrypted"],
        ["backup", "restore", "backup policy", "encrypted backup"],
    ),
}


def list_tasks(family: str | None = None) -> list[dict[str, Any]]:
    """Return task specs, optionally filtered by family."""
    return [t for t in TASKS.values() if family is None or t["family"] == family]


def get_task(task_id: str) -> dict[str, Any] | None:
    return TASKS.get(task_id)


def route(text: str, top_k: int = 3) -> list[tuple[str, float]]:
    """Keyword router baseline: ranked (task_id, score) pairs.

    This is a deterministic offline baseline, not a learned router. A trained
    adapter can replace it later, but the runtime always verifies the declared
    task id against this registry before executing a tool.
    """
    lowered = text.lower()
    scores: list[tuple[str, float]] = []
    for task_id, spec in TASKS.items():
        if task_id in lowered:
            scores.append((task_id, 10.0))
            continue
        hits = sum(1 for kw in spec["keywords"] if kw in lowered)
        if hits:
            scores.append((task_id, float(hits)))
    scores.sort(key=lambda pair: (-pair[1], pair[0]))
    return scores[:top_k]
