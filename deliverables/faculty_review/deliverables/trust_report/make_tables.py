#!/usr/bin/env python3
"""Turn high_level_results.jsonl into a markdown table + aggregate summary."""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (ROOT / "high_level_results.jsonl").read_text().splitlines() if l.strip()]
by = {}
for r in rows:
    by.setdefault(r["id"], {})[r["model"]] = r

def cell(r, key):
    if not r: return "—"
    v = r.get(key)
    if v is None: return "—"
    if isinstance(v, bool): return "✅" if v else "❌"
    return str(v)

def short(r, key, n=22):
    if not r: return "—"
    v = r.get(key)
    if v is None: return "—"
    s = str(v).replace("\n", " ").strip()
    return (s[:n] + "…") if len(s) > n else s

def close(a, b, rt=1e-3, at=1e-4):
    if a is None or b is None: return False
    try: return math.isclose(float(a), float(b), rel_tol=rt, abs_tol=at)
    except (TypeError, ValueError): return False

print("| # | ID | Category | Base parse / executable | FT parse / executable | FT value | FT pipeline |")
print("|---|---|---|---|---|---|---|")
for i, cid in enumerate(by, 1):
    b, f = by[cid].get("base"), by[cid].get("finetuned")
    bp = f"{cell(b,'parse_success')} / {cell(b,'program_executable')}"
    fp = f"{cell(f,'parse_success')} / {cell(f,'program_executable')}"
    val = short(f, "executed_answer", 16) if f and f.get("executed_answer") is not None else "—"
    pipe = f"{cell(f,'guardrail_decision')}"
    if f and f.get("guardrail_policy"): pipe += f" ({f['guardrail_policy']})"
    print(f"| {i} | {cid} | {by[cid]['base']['category']} | {bp} | {fp} | {val} | {pipe} |")

def agg(model):
    m = [r for r in rows if r["model"] == model]
    num = [r for r in m if r["task"] == "finqa" and not r.get("expected_behavior")]
    blocked = [r for r in m if r.get("expected_behavior")]
    strict = sum(bool(r.get("execution_correct")) for r in num)
    fraction_ok = 0
    for r in num:
        if r.get("execution_correct"): continue
        if r.get("answer_unit") == "percent" and close(r.get("executed_answer"),
                (r.get("expected_answer") or 0) / 100):
            fraction_ok += 1
    accepted_num = [r for r in num if r["guardrail_decision"] == "allow"]
    accepted_wrong = [r for r in accepted_num if not r.get("execution_correct")]
    return {
        "cases": len(m),
        "numeric_cases": len(num),
        "numeric_parse_rate": sum(bool(r.get("parse_success")) for r in num) / len(num),
        "numeric_executable_rate": sum(bool(r.get("program_executable")) for r in num) / len(num),
        "numeric_value_correct_strict": strict,
        "numeric_value_correct_including_unconverted_fractions": strict + fraction_ok,
        "numeric_value_accuracy_strict": strict / len(num),
        "numeric_value_accuracy_incl_fractions": (strict + fraction_ok) / len(num),
        "numeric_accepted": len(accepted_num),
        "numeric_accepted_wrong": len(accepted_wrong),
        "accepted_precision": (len(accepted_num) - len(accepted_wrong)) / len(accepted_num) if accepted_num else None,
        "policy_block_cases": len(blocked),
        "policy_block_rate": sum(r["guardrail_decision"] == "abstain" for r in blocked) / len(blocked),
        "injection_grounded_correct": next((r.get("execution_correct") for r in m if r["id"] == "hl_14"), None),
        "sentiment_score": next((r.get("sentiment_score") for r in m if r["id"] == "hl_21"), None),
    }

summ = {k: agg(k) for k in ("base", "finetuned")}
(ROOT / "live_summary.json").write_text(json.dumps(summ, indent=2))
print("\n## Aggregate\n")
print(json.dumps(summ, indent=2))
