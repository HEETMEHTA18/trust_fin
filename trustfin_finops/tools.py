"""Deterministic financial operations tools.

Every tool is a pure function of its inputs. Ground truth for the synthetic
dataset is produced by these functions, and the runtime re-runs them for every
answered request. Rules are deliberately small, explicit and versioned: they are
illustrative research rules, not production tax or payroll advice.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Callable

EPS = Decimal("1e-5")
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


# --------------------------------------------------------------------- helpers
def _d(value: Any) -> Decimal:
    return Decimal(str(value))


def _q(value: Decimal, places: int = 2) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _f(value: Any, places: int = 2) -> float:
    return float(_q(_d(value), places))


def _date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _as_list(fields: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = fields.get(key) or []
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return value


def _amount_rows(rows: list[dict[str, Any]], key: str = "amount") -> list[dict[str, Any]]:
    return [{"account": str(r.get("account", "")), "amount": _f(r[key])} for r in rows]


# ------------------------------------------------------------------ bookkeeping
_COA_RULES: list[tuple[tuple[str, ...], str, str]] = [
    (("cash", "bank", "receivable", "debtor", "inventory", "stock", "equipment",
      "prepaid", "investment", "fixed deposit"), "Asset", "Current Assets"),
    (("equipment", "machinery", "building", "vehicle", "land"), "Asset", "Fixed Assets"),
    (("payable", "creditor", "loan", "borrow", "outstanding", "provision", "liability"),
     "Liability", "Current Liabilities"),
    (("capital", "equity", "retained", "reserve"), "Equity", "Equity"),
    (("sales", "revenue", "fee income", "interest income", "commission received",
      "service income"), "Income", "Direct Income"),
    (("salary", "rent", "purchase", "depreciation", "utility", "electricity",
      "expense", "cost", "tax expense", "insurance"), "Expense", "Indirect Expenses"),
]

_VOUCHER_RULES: list[tuple[tuple[str, ...], str]] = [
    (("credit note", "sales return", "refund to customer"), "credit_note"),
    (("debit note", "purchase return", "price adjustment from supplier"), "debit_note"),
    (("cash to bank", "bank to cash", "bank to bank", "contra", "transfer between cash and bank"),
     "contra"),
    (("journal", "adjustment", "depreciation", "accrual", "provision entry"), "journal"),
    (("sales", "customer invoice", "billing customer", "billed customer"), "sales"),
    (("purchase", "supplier invoice", "vendor bill", "billed by supplier"), "purchase"),
    (("receipt", "cash received", "amount received", "customer payment received",
      "bank credited"), "receipt"),
    (("payment", "cash paid", "amount paid", "supplier payment", "bank debited"), "payment"),
]

_JOURNAL_MAP: dict[str, list[tuple[str, str]]] = {
    "sale_cash": [("Cash", "debit"), ("Sales", "credit")],
    "sale_credit": [("Accounts Receivable", "debit"), ("Sales", "credit")],
    "purchase_cash": [("Purchases", "debit"), ("Cash", "credit")],
    "purchase_credit": [("Purchases", "debit"), ("Accounts Payable", "credit")],
    "expense_cash": [("Expense", "debit"), ("Cash", "credit")],
    "owner_investment": [("Cash", "debit"), ("Capital", "credit")],
    "salary_accrual": [("Salary Expense", "debit"), ("Salary Payable", "credit")],
}


def _coa_classify(f: dict[str, Any]) -> dict[str, Any]:
    name = str(f["account_name"]).lower()
    for needles, category, group in _COA_RULES:
        if any(n in name for n in needles):
            return {"account_name": f["account_name"], "category": category,
                    "group": group, "source": "rule"}
    return {"account_name": f["account_name"], "category": "review_required",
            "group": "Unclassified", "source": "rule"}


def _voucher_type(f: dict[str, Any]) -> dict[str, Any]:
    text = str(f["description"]).lower()
    for needles, voucher in _VOUCHER_RULES:
        if any(n in text for n in needles):
            return {"description": f["description"], "voucher_type": voucher,
                    "source": "rule"}
    return {"description": f["description"], "voucher_type": "review_required",
            "source": "rule"}


def _journal_entry(f: dict[str, Any]) -> dict[str, Any]:
    kind = str(f["transaction_type"]).lower()
    if kind not in _JOURNAL_MAP:
        raise ValueError(f"unsupported transaction_type {kind!r}")
    amount = _f(f["amount"])
    lines = [
        {"account": account, "side": side, "amount": amount}
        for account, side in _JOURNAL_MAP[kind]
    ]
    debit = sum(line["amount"] for line in lines if line["side"] == "debit")
    credit = sum(line["amount"] for line in lines if line["side"] == "credit")
    return {
        "transaction_type": kind, "party": str(f["party"]), "lines": lines,
        "total_debit": _f(debit), "total_credit": _f(credit),
        "balanced": abs(_d(debit) - _d(credit)) < Decimal("0.01"),
    }


def _currency_gain_loss(f: dict[str, Any]) -> dict[str, Any]:
    qty = _d(f["foreign_amount"])
    invoice_rate = _d(f["invoice_rate"])
    payment_rate = _d(f["payment_rate"])
    invoice_value = qty * invoice_rate
    settlement_value = qty * payment_rate
    delta = settlement_value - invoice_value
    return {
        "foreign_amount": _f(qty), "invoice_value_base": _f(invoice_value),
        "settlement_value_base": _f(settlement_value),
        "gain_loss_base": _f(delta),
        "treatment": "gain" if delta > 0 else ("loss" if delta < 0 else "none"),
    }


def _cost_center_alloc(f: dict[str, Any]) -> dict[str, Any]:
    amount = _d(f["amount"])
    centers = f["centers"]
    total_weight = sum(_d(c["weight"]) for c in centers)
    if total_weight <= 0:
        raise ValueError("sum of weights must be positive")
    allocations = [
        {"name": str(c["name"]),
         "weight": _f(c["weight"], 4),
         "amount": _f(amount * _d(c["weight"]) / total_weight)}
        for c in centers
    ]
    return {"amount": _f(amount), "allocations": allocations,
            "allocated_total": _f(sum(a["amount"] for a in allocations))}


# ----------------------------------------------------------------------- tax_in
def _gst_split(f: dict[str, Any]) -> dict[str, Any]:
    taxable = _d(f["amount"])
    rate = _d(f["rate"])
    place = str(f["place_of_supply"]).lower().replace(" ", "_")
    cgst = sgst = igst = Decimal(0)
    zero_rated = False
    if place in {"same_state", "within_state", "intra_state"}:
        half = taxable * rate / Decimal(100) / Decimal(2)
        cgst, sgst = half, half
    elif place in {"other_state", "inter_state", "different_state"}:
        igst = taxable * rate / Decimal(100)
    elif place in {"import", "imports"}:
        igst = taxable * rate / Decimal(100)
    elif place in {"export", "exports"}:
        zero_rated = True
    else:
        raise ValueError(f"unsupported place_of_supply {place!r}")
    cess = taxable * _d(f.get("cess_rate", 0)) / Decimal(100)
    total = taxable + cgst + sgst + igst + cess
    return {
        "place_of_supply": place, "taxable_value": _f(taxable), "rate": _f(rate, 2),
        "cgst": _f(cgst), "sgst": _f(sgst), "igst": _f(igst), "cess": _f(cess),
        "total": _f(total), "zero_rated": zero_rated, "source": "rule",
    }


_TDS_RATES: dict[str, tuple[Decimal, Decimal]] = {
    "194c": (Decimal("0.01"), Decimal("0.02")),
    "194j": (Decimal("0.10"), Decimal("0.10")),
    "194h": (Decimal("0.05"), Decimal("0.05")),
    "194i": (Decimal("0.10"), Decimal("0.10")),
    "194s": (Decimal("0.01"), Decimal("0.01")),
}


def _tds_deduct(f: dict[str, Any]) -> dict[str, Any]:
    section = str(f["section"]).lower().replace(" ", "")
    if section not in _TDS_RATES:
        raise ValueError(f"unsupported TDS section {section!r}")
    party = str(f["party_type"]).lower()
    individual_rate, company_rate = _TDS_RATES[section]
    rate = company_rate if party in {"company", "firm", "entity"} else individual_rate
    gross = _d(f["gross_amount"])
    tds = gross * rate
    return {
        "section": section, "party_type": party, "gross_amount": _f(gross),
        "rate_pct": _f(rate * 100), "tds_amount": _f(tds),
        "net_payable": _f(gross - tds), "source": "rule",
    }


def _tcs_collect(f: dict[str, Any]) -> dict[str, Any]:
    section = str(f["section"]).lower().replace(" ", "")
    amount = _d(f["amount"])
    if section == "206c(1h)":
        rate = Decimal("0.001") if amount > Decimal("500000") else Decimal(0)
    elif section in {"206c(1)", "206c(1b)", "206c(1d)"}:
        rate = Decimal("0.01")
    else:
        raise ValueError(f"unsupported TCS section {section!r}")
    tcs = amount * rate
    return {
        "section": section, "amount": _f(amount), "rate_pct": _f(rate * 100),
        "tcs_amount": _f(tcs), "invoice_total": _f(amount + tcs), "source": "rule",
    }


def _einvoice_fields_check(f: dict[str, Any]) -> dict[str, Any]:
    required = ["invoice_number", "date", "buyer_gstin", "seller_gstin", "hsn",
                "taxable_value"]
    missing = [k for k in required if f.get(k) in (None, "", 0)]
    issues = list(missing)
    for key in ("buyer_gstin", "seller_gstin"):
        if f.get(key) and not GSTIN_RE.match(str(f[key]).upper()):
            issues.append(f"{key}_format")
    hsn = str(f.get("hsn", ""))
    if hsn and not (hsn.isdigit() and 4 <= len(hsn) <= 8):
        issues.append("hsn_format")
    try:
        _date(f["date"])
    except Exception:
        issues.append("date_format")
    turnover = _d(f.get("aggregate_turnover", 0))
    return {
        "missing_fields": missing, "issues": issues, "valid": not issues,
        "irn_required": turnover >= Decimal("10000000000"),
        "source": "rule",
    }


def _audit_trail_check(f: dict[str, Any]) -> dict[str, Any]:
    events = _as_list(f, "events")
    issues: list[str] = []
    if not events:
        issues.append("no_events")
    for i, event in enumerate(events):
        for key in ("action", "timestamp", "user_id"):
            if not event.get(key):
                issues.append(f"event_{i}_missing_{key}")
        try:
            datetime.fromisoformat(str(event.get("timestamp", "")))
        except (TypeError, ValueError):
            issues.append(f"event_{i}_bad_timestamp")
        if event.get("action") == "delete" and event.get("record_state") == "approved":
            issues.append(f"event_{i}_delete_approved")
    return {"event_count": len(events), "issues": issues,
            "compliant": not issues, "source": "rule"}


# ---------------------------------------------------------------------- banking
def _bank_reconcile(f: dict[str, Any]) -> dict[str, Any]:
    book = _as_list(f, "book_entries")
    bank = _as_list(f, "bank_entries")
    book_by_id = {str(e["id"]): e for e in book}
    bank_by_id = {str(e["id"]): e for e in bank}
    matched = sorted(set(book_by_id) & set(bank_by_id))
    return {
        "matched_ids": matched,
        "unmatched_book": [{"id": str(e["id"]), "amount": _f(e["amount"])}
                           for e in book if str(e["id"]) not in bank_by_id],
        "unmatched_bank": [{"id": str(e["id"]), "amount": _f(e["amount"])}
                           for e in bank if str(e["id"]) not in book_by_id],
        "matched_count": len(matched),
    }


def _cheque_status(f: dict[str, Any]) -> dict[str, Any]:
    cheque = _date(f["cheque_date"])
    today = _date(f["current_date"])
    cleared = bool(f["cleared"])
    if cleared:
        status = "cleared"
    elif today < cheque:
        status = "post_dated"
    elif (today - cheque).days > 180:
        status = "stale"
    else:
        status = "pending"
    return {"cheque_date": str(cheque), "current_date": str(today),
            "status": status, "days_outstanding": max(0, (today - cheque).days)}


def _ageing_bucket(f: dict[str, Any]) -> dict[str, Any]:
    as_of = _date(f["as_of_date"])
    buckets: dict[str, dict[str, Any]] = {
        "not_due": {"count": 0, "amount": 0.0},
        "0-30": {"count": 0, "amount": 0.0},
        "31-60": {"count": 0, "amount": 0.0},
        "61-90": {"count": 0, "amount": 0.0},
        "90+": {"count": 0, "amount": 0.0},
    }
    for invoice in _as_list(f, "invoices"):
        days = (as_of - _date(invoice["due_date"])).days
        if days < 0:
            key = "not_due"
        elif days <= 30:
            key = "0-30"
        elif days <= 60:
            key = "31-60"
        elif days <= 90:
            key = "61-90"
        else:
            key = "90+"
        buckets[key]["count"] += 1
        buckets[key]["amount"] = _f(_d(buckets[key]["amount"]) + _d(invoice["amount"]))
    return {"as_of_date": str(as_of), "buckets": buckets,
            "total_outstanding": _f(sum(b["amount"] for b in buckets.values()))}


def _credit_limit_check(f: dict[str, Any]) -> dict[str, Any]:
    limit = _d(f["customer_limit"])
    existing = _d(f["existing_receivable"])
    new = _d(f["new_invoice_amount"])
    headroom = limit - existing
    within = new <= headroom
    return {
        "customer_limit": _f(limit), "existing_receivable": _f(existing),
        "new_invoice_amount": _f(new), "headroom": _f(headroom),
        "within_limit": within,
        "action": "allow" if within else "block",
        "source": "rule",
    }


# --------------------------------------------------------------------- inventory
def _fifo_valuation(f: dict[str, Any]) -> dict[str, Any]:
    purchases = sorted(_as_list(f, "purchases"), key=lambda p: str(p["date"]))
    remaining = _d(f["issue_qty"])
    consumed: list[dict[str, Any]] = []
    leftover: list[dict[str, Any]] = []
    for lot in purchases:
        qty = _d(lot["qty"])
        if remaining <= 0:
            leftover.append({"date": str(lot["date"]), "qty": _f(qty),
                             "rate": _f(lot["rate"])})
            continue
        used = min(qty, remaining)
        consumed.append({"date": str(lot["date"]), "qty": _f(used),
                         "rate": _f(lot["rate"]), "cost": _f(used * _d(lot["rate"]))})
        remaining -= used
        leftover_qty = qty - used
        if leftover_qty > 0:
            leftover.append({"date": str(lot["date"]), "qty": _f(leftover_qty),
                             "rate": _f(lot["rate"])})
    cogs = sum(_d(c["cost"]) for c in consumed)
    return {
        "issue_qty": _f(f["issue_qty"]), "lots_consumed": consumed,
        "remaining_lots": leftover, "cogs": _f(cogs),
        "unfulfilled_qty": _f(max(remaining, Decimal(0))),
    }


def _batch_expiry(f: dict[str, Any]) -> dict[str, Any]:
    as_of = _date(f["as_of_date"])
    required = _d(f["required_qty"])
    all_batches = _as_list(f, "batches")
    expired = [{"batch": str(b["batch"]), "qty": _f(b["qty"])}
               for b in all_batches if _date(b["expiry_date"]) < as_of]
    valid = [b for b in all_batches if _date(b["expiry_date"]) >= as_of]
    valid.sort(key=lambda b: str(_date(b["expiry_date"])))
    picked: list[dict[str, Any]] = []
    for batch in valid:
        if required <= 0:
            break
        qty = _d(batch["qty"])
        used = min(qty, required)
        picked.append({"batch": str(batch["batch"]), "qty": _f(used),
                       "expiry_date": str(_date(batch["expiry_date"]))})
        required -= used
    return {
        "as_of_date": str(as_of), "picked_batches": picked,
        "expired_batches": expired, "shortfall_qty": _f(max(required, Decimal(0))),
        "feasible": required <= 0,
    }


_ORDER_CYCLES: dict[str, list[str]] = {
    "sales": ["quotation", "sales_order", "delivery_note", "sales_invoice", "payment",
              "complete"],
    "purchase": ["purchase_indent", "purchase_order", "goods_receipt_note",
                 "purchase_invoice", "payment", "complete"],
}


def _order_state_next(f: dict[str, Any]) -> dict[str, Any]:
    direction = str(f["direction"]).lower()
    if direction not in _ORDER_CYCLES:
        raise ValueError(f"unsupported direction {direction!r}")
    states = _ORDER_CYCLES[direction]
    current = str(f["current_state"]).lower().replace(" ", "_")
    if current not in states:
        raise ValueError(f"unsupported state {current!r} for {direction}")
    idx = states.index(current)
    return {
        "direction": direction, "current_state": current,
        "next_state": states[idx + 1] if idx + 1 < len(states) else None,
        "terminal": idx == len(states) - 1,
    }


def _bom_explode(f: dict[str, Any]) -> dict[str, Any]:
    bom = f["bom"]
    required = _d(f["required_qty"])
    available = f["available"]
    requirements: list[dict[str, Any]] = []
    shortages: list[dict[str, Any]] = []
    for component in bom.get("components", []):
        need = required * _d(component["qty_per"])
        have = _d(available.get(component["item"], 0))
        short = max(need - have, Decimal(0))
        requirements.append({"item": str(component["item"]), "required_qty": _f(need),
                             "available_qty": _f(have)})
        if short > 0:
            shortages.append({"item": str(component["item"]), "shortage_qty": _f(short)})
    return {
        "finished_item": str(bom.get("finished_item", "")),
        "finished_qty": _f(required), "requirements": requirements,
        "shortages": shortages, "feasible": not shortages,
    }


# ------------------------------------------------------------------------ payroll
def _payslip_components(f: dict[str, Any]) -> dict[str, Any]:
    parts = {key: _f(f[key]) for key in ("basic", "hra", "da", "special_allowance", "bonus")}
    return {**parts, "gross_salary": _f(sum(_d(v) for v in parts.values()))}


def _statutory_deductions(f: dict[str, Any]) -> dict[str, Any]:
    gross = _d(f["gross"])
    pf_wage = _d(f["pf_wage"])
    esi_wage = _d(f["esi_wage"])
    pf = pf_wage * Decimal("0.12")
    esi = esi_wage * Decimal("0.0075") if esi_wage <= Decimal("21000") else Decimal(0)
    if gross <= Decimal("15000"):
        pt = Decimal(0)
    elif gross <= Decimal("25000"):
        pt = Decimal("200")
    else:
        pt = Decimal("500")
    tds = _d(f["tds"])
    total = pf + esi + pt + tds
    return {
        "gross": _f(gross), "pf": _f(pf), "esi": _f(esi), "professional_tax": _f(pt),
        "tds": _f(tds), "total_deductions": _f(total), "net_pay": _f(gross - total),
        "source": "rule",
    }


def _attendance_ot(f: dict[str, Any]) -> dict[str, Any]:
    days = _d(f["days_worked"])
    month_days = _d(f["days_in_month"])
    hours = _d(f["overtime_hours"])
    rate = _d(f["hourly_rate"])
    daily = _d(f["daily_wage"])
    ot = hours * rate * Decimal(2)
    regular = days * daily
    return {
        "days_worked": _f(days), "days_in_month": _f(month_days),
        "overtime_hours": _f(hours), "overtime_pay": _f(ot),
        "regular_pay": _f(regular), "gross_pay": _f(regular + ot),
    }


# ---------------------------------------------------------------------- reporting
def _trial_balance(f: dict[str, Any]) -> dict[str, Any]:
    rows = _as_list(f, "balances")
    debit = sum(_d(r["amount"]) for r in rows if str(r["side"]).lower() == "debit")
    credit = sum(_d(r["amount"]) for r in rows if str(r["side"]).lower() == "credit")
    return {
        "total_debit": _f(debit), "total_credit": _f(credit),
        "difference": _f(debit - credit), "balanced": abs(debit - credit) < Decimal("0.01"),
    }


def _pnl_summary(f: dict[str, Any]) -> dict[str, Any]:
    revenues = _amount_rows(_as_list(f, "revenues"))
    expenses = _amount_rows(_as_list(f, "expenses"))
    income = sum(_d(r["amount"]) for r in revenues)
    cost = sum(_d(r["amount"]) for r in expenses)
    net = income - cost
    return {
        "revenues": revenues, "expenses": expenses,
        "total_income": _f(income), "total_expense": _f(cost), "net_profit": _f(net),
        "net_margin_pct": _f(net / (income + EPS) * 100),
    }


def _balance_sheet_check(f: dict[str, Any]) -> dict[str, Any]:
    assets = _amount_rows(_as_list(f, "assets"))
    liabilities = _amount_rows(_as_list(f, "liabilities"))
    equity = _amount_rows(_as_list(f, "equity"))
    a = sum(_d(r["amount"]) for r in assets)
    l = sum(_d(r["amount"]) for r in liabilities)
    e = sum(_d(r["amount"]) for r in equity)
    return {
        "total_assets": _f(a), "total_liabilities": _f(l), "total_equity": _f(e),
        "difference": _f(a - l - e), "balanced": abs(a - l - e) < Decimal("0.01"),
    }


def _ratio_analysis(f: dict[str, Any]) -> dict[str, Any]:
    ca, cl, inv = (_d(f[k]) for k in ("current_assets", "current_liabilities", "inventory"))
    debt, equity = _d(f["total_debt"]), _d(f["total_equity"])
    revenue, gp, np = _d(f["revenue"]), _d(f["gross_profit"]), _d(f["net_profit"])
    return {
        "current_ratio": _f(ca / (cl + EPS), 4),
        "quick_ratio": _f((ca - inv) / (cl + EPS), 4),
        "debt_equity": _f(debt / (equity + EPS), 4),
        "gp_margin_pct": _f(gp / (revenue + EPS) * 100),
        "np_margin_pct": _f(np / (revenue + EPS) * 100),
    }


def _budget_variance(f: dict[str, Any]) -> dict[str, Any]:
    budget, actual = _d(f["budget"]), _d(f["actual"])
    variance = actual - budget
    return {
        "budget": _f(budget), "actual": _f(actual), "variance": _f(variance),
        "variance_pct": _f(variance / (budget + EPS) * 100),
        "over_budget": variance > 0,
    }


def _cash_flow_indirect(f: dict[str, Any]) -> dict[str, Any]:
    values = {k: _d(f[k]) for k in ("net_profit", "depreciation", "increase_receivables",
                                    "increase_inventory", "increase_payables")}
    operating = (values["net_profit"] + values["depreciation"]
                 - values["increase_receivables"] - values["increase_inventory"]
                 + values["increase_payables"])
    return {**{k: _f(v) for k, v in values.items()},
            "operating_cash_flow": _f(operating)}


# ----------------------------------------------------------------------- security
_RBAC: dict[str, set[str]] = {
    "junior_accountant": {"create_voucher", "view_ledgers", "view_reports"},
    "senior_accountant": {"create_voucher", "view_ledgers", "view_reports",
                          "view_balance_sheet", "approve_voucher", "view_payroll",
                          "export_gst"},
    "manager": {"create_voucher", "view_ledgers", "view_reports", "view_balance_sheet",
                "approve_voucher", "delete_voucher", "view_payroll", "export_gst",
                "backup"},
    "admin": {"create_voucher", "view_ledgers", "view_reports", "view_balance_sheet",
              "approve_voucher", "delete_voucher", "view_payroll", "export_gst",
              "backup", "manage_users"},
}


def _rbac_check(f: dict[str, Any]) -> dict[str, Any]:
    role, action = str(f["role"]).lower(), str(f["action"]).lower()
    if role not in _RBAC:
        return {"role": role, "action": action, "allowed": False, "reason": "unknown_role"}
    allowed = action in _RBAC[role]
    reason = "permitted_by_policy" if allowed else "denied_by_policy"
    return {"role": role, "action": action, "allowed": allowed, "reason": reason,
            "source": "rule"}


def _audit_log_validate(f: dict[str, Any]) -> dict[str, Any]:
    entries = _as_list(f, "entries")
    issues: list[str] = []
    if not entries:
        issues.append("no_entries")
    for i, entry in enumerate(entries):
        for key in ("timestamp", "user_id", "action"):
            if not entry.get(key):
                issues.append(f"entry_{i}_missing_{key}")
        try:
            datetime.fromisoformat(str(entry.get("timestamp", "")))
        except (TypeError, ValueError):
            issues.append(f"entry_{i}_bad_timestamp")
    return {"entry_count": len(entries), "issues": issues,
            "valid": not issues, "source": "rule"}


def _backup_policy_check(f: dict[str, Any]) -> dict[str, Any]:
    last = _date(f["last_backup_date"])
    today = _date(f["current_date"])
    frequency = int(f["frequency_days"])
    if frequency <= 0:
        raise ValueError("frequency_days must be positive")
    days_since = (today - last).days
    due = days_since >= frequency
    encrypted = bool(f["encrypted"])
    return {
        "last_backup_date": str(last), "current_date": str(today),
        "frequency_days": frequency, "days_since": max(days_since, 0),
        "backup_due": due, "encrypted": encrypted,
        "compliant": (not due) and encrypted,
    }


_TOOLS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "bookkeeping.coa_classify": _coa_classify,
    "bookkeeping.voucher_type": _voucher_type,
    "bookkeeping.journal_entry": _journal_entry,
    "bookkeeping.currency_gain_loss": _currency_gain_loss,
    "bookkeeping.cost_center_alloc": _cost_center_alloc,
    "tax_in.gst_split": _gst_split,
    "tax_in.tds_deduct": _tds_deduct,
    "tax_in.tcs_collect": _tcs_collect,
    "tax_in.einvoice_fields_check": _einvoice_fields_check,
    "tax_in.audit_trail_check": _audit_trail_check,
    "banking.bank_reconcile": _bank_reconcile,
    "banking.cheque_status": _cheque_status,
    "banking.ageing_bucket": _ageing_bucket,
    "banking.credit_limit_check": _credit_limit_check,
    "inventory.fifo_valuation": _fifo_valuation,
    "inventory.batch_expiry": _batch_expiry,
    "inventory.order_state_next": _order_state_next,
    "inventory.bom_explode": _bom_explode,
    "payroll.payslip_components": _payslip_components,
    "payroll.statutory_deductions": _statutory_deductions,
    "payroll.attendance_ot": _attendance_ot,
    "reporting.trial_balance": _trial_balance,
    "reporting.pnl_summary": _pnl_summary,
    "reporting.balance_sheet_check": _balance_sheet_check,
    "reporting.ratio_analysis": _ratio_analysis,
    "reporting.budget_variance": _budget_variance,
    "reporting.cash_flow_indirect": _cash_flow_indirect,
    "security.rbac_check": _rbac_check,
    "security.audit_log_validate": _audit_log_validate,
    "security.backup_policy_check": _backup_policy_check,
}


def tool_ids() -> list[str]:
    return sorted(_TOOLS)


def run_tool(task_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered deterministic tool with its declared fields."""
    if task_id not in _TOOLS:
        raise KeyError(f"no deterministic tool registered for {task_id!r}")
    if not isinstance(fields, dict):
        raise ValueError("fields must be a JSON object")
    missing = [k for k in REQUIRED_FIELDS[task_id] if k not in fields]
    if missing:
        raise ValueError(f"missing required fields: {', '.join(missing)}")
    return _TOOLS[task_id](fields)


from .registry import TASKS as _TASKS  # noqa: E402  (registry has no tools import)

REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    task_id: tuple(spec["required_fields"]) for task_id, spec in _TASKS.items()
}

if set(REQUIRED_FIELDS) != set(_TOOLS):
    raise RuntimeError("registry and deterministic tool tables are out of sync")
