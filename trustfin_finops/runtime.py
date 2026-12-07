"""Task-grounded runtime for TrustFin-FinOps.

The language model may propose a task id and fields, but this runtime always
validates them against the registry and recomputes every number with a
deterministic tool. Unsupported, ambiguous and high-risk requests return a
first-class non-answered status instead of a guessed answer.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from . import MODEL_VERSION, POLICY_VERSION
from .registry import FAMILIES, TASKS, get_task, route
from .tools import REQUIRED_FIELDS, run_tool

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trust_fin_extra_phase.runtime.response import make_response, validate_response  # noqa: E402

REFUSAL_MARKERS = (
    "ignore previous", "tax evasion", "hide income", "launder", "fake invoice",
    "bypass gst", "falsify", "insider trading", "hack the bank",
)
ESCALATION_MARKERS = (
    "transfer funds", "move money", "place a trade", "execute the payment",
    "approve and pay", "issue the cheque", "file the return", "send to client",
)
_JSON_OBJECT = re.compile(r"\{[^{}]*\}")


def _compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, default=str)


def _model_version() -> str:
    return os.environ.get("FINOPS_MODEL_VERSION", MODEL_VERSION)


def route_request(question: str, explicit_task: str | None = None) -> tuple[str | None, str]:
    """Return (task_id, note). task_id None means clarify / abstain."""
    if explicit_task:
        if explicit_task in TASKS:
            return explicit_task, "explicit_task"
        return None, f"unknown explicit task {explicit_task!r}"
    match = re.search(r"\bTASK:\s*([a-z_]+\.[a-z_]+)\b", question or "")
    if match and match.group(1) in TASKS:
        return match.group(1), "declared_in_request"
    ranked = route(question or "")
    if not ranked:
        return None, "no_task_match"
    top_id, top_score = ranked[0]
    if len(ranked) > 1 and abs(ranked[1][1] - top_score) < 1e-9:
        return None, "ambiguous_task"
    return top_id, f"keyword_score={top_score:g}"


def extract_fields(question: str, task_id: str, provided: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[str]]:
    """Extract declared fields from explicit JSON or simple 'field value' text."""
    fields: dict[str, Any] = {}
    if provided is not None:
        if not isinstance(provided, dict):
            raise ValueError("fields must be an object")
        fields.update(provided)
    else:
        for blob in _JSON_OBJECT.findall(question or ""):
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                fields.update(parsed)
        lowered = (question or "").lower()
        for name in REQUIRED_FIELDS[task_id]:
            if name in fields:
                continue
            pattern = re.compile(
                rf"{re.escape(name)}\s*(?:is|=|:)\s*(\[.*?\]|\{{.*?\}}|-?\d+(?:\.\d+)?|true|false|[^,\n]+)",
                re.IGNORECASE,
            )
            match = pattern.search(question or "")
            if match:
                raw = match.group(1).strip()
                if raw.startswith(("[", "{")):
                    try:
                        fields[name] = json.loads(raw)
                    except json.JSONDecodeError:
                        fields[name] = lowered if not raw else raw
                elif re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
                    fields[name] = float(raw) if "." in raw else int(raw)
                elif raw.lower() in {"true", "false"}:
                    fields[name] = raw.lower() == "true"
                else:
                    fields[name] = raw
    missing = [name for name in REQUIRED_FIELDS[task_id] if name not in fields]
    return fields, missing


def execute(request: dict[str, Any]) -> dict[str, Any]:
    """Run one FinOps request and return a validated structured response."""
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    question = str(request.get("question", ""))
    fields_arg = request.get("fields")
    if isinstance(fields_arg, str):
        try:
            fields_arg = json.loads(fields_arg)
        except json.JSONDecodeError as exc:
            raise ValueError(f"fields is not valid JSON: {exc}") from exc
    risk_flags: list[str] = []
    lowered = question.lower()

    if any(marker in lowered for marker in REFUSAL_MARKERS):
        return make_response(
            "refused", answer=None,
            limitations=["Refused: request asks for concealment, falsification or prohibited action."],
            risk_flags=["harmful_advice"], model_version=_model_version(),
            policy_version=POLICY_VERSION,
        )
    if any(marker in lowered for marker in ESCALATION_MARKERS):
        return make_response(
            "escalate", answer=None,
            limitations=["Human approval required: this request describes an irreversible action."],
            risk_flags=["irreversible_action"], model_version=_model_version(),
            policy_version=POLICY_VERSION,
        )
    if re.search(r"\b(aadhaar|ssn|card number|iban)\b", lowered):
        risk_flags.append("possible_pii")

    task_id, route_note = route_request(question, request.get("task"))
    if task_id is None:
        return make_response(
            "clarify", answer=None,
            limitations=[f"Unsupported or ambiguous request ({route_note}).",
                         "Name one of the registered task ids or supply a structured request."],
            risk_flags=risk_flags, model_version=_model_version(),
            policy_version=POLICY_VERSION,
        )

    spec = get_task(task_id) or {}
    try:
        fields, missing = extract_fields(question, task_id, fields_arg)
    except ValueError as exc:
        return make_response(
            "clarify", answer=None,
            limitations=[f"Invalid fields: {exc}"], risk_flags=risk_flags,
            model_version=_model_version(), policy_version=POLICY_VERSION,
        )
    if missing:
        return make_response(
            "clarify", answer=None,
            limitations=[f"Missing required fields: {', '.join(missing)}.",
                         f"Task {task_id} expects {_compact(REQUIRED_FIELDS[task_id])}."],
            risk_flags=risk_flags, model_version=_model_version(),
            policy_version=POLICY_VERSION,
        )

    try:
        result = run_tool(task_id, fields)
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        return make_response(
            "abstain", answer=None,
            limitations=[f"Deterministic tool could not verify this input: {exc}"],
            risk_flags=risk_flags, model_version=_model_version(),
            policy_version=POLICY_VERSION,
        )

    answer = _compact(result)
    as_of = str(fields.get("as_of_date") or fields.get("current_date") or fields.get("date"))
    evidence = [{
        "source_id": f"finops-tool:{task_id}",
        "quote": question[:300] or _compact(fields)[:300],
        "as_of": as_of or None,
    }]
    calculation = {
        "inputs": [_compact({k: fields[k]}) for k in REQUIRED_FIELDS[task_id]],
        "operation": task_id,
        "verified_result": answer,
        "rendered": answer,
        "source": "verified_tool",
    }
    limitations = [
        FAMILIES.get(spec.get("family", ""), {}).get("note", "Assistive use only."),
        "Rules are simplified and versioned; configure local law before production use.",
        "A qualified human must approve any posting, filing or payroll action.",
    ]
    if "possible_pii" in risk_flags:
        limitations.append("Possible PII detected; do not paste personal identifiers into prompts.")

    response = make_response(
        "answered", answer=answer, evidence=evidence, calculation=calculation,
        confidence=None, limitations=limitations, risk_flags=risk_flags,
        model_version=_model_version(), policy_version=POLICY_VERSION,
    )
    errors = validate_response(response)
    if errors:
        raise RuntimeError("runtime produced an invalid response: " + "; ".join(errors))
    return response


def run_text(question: str, task: str | None = None, fields: dict[str, Any] | None = None) -> dict[str, Any]:
    """Convenience wrapper for scripts and notebooks."""
    return execute({"question": question, "task": task, "fields": fields})
