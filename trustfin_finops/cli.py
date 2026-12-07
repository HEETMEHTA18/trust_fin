"""Command-line entry point for the FinOps assistant.

Examples (from the repository root)::

    python -m trustfin_finops.cli --list-tasks
    python -m trustfin_finops.cli --self-test
    python -m trustfin_finops.cli --task tax_in.gst_split --fields '{"amount":10000,"place_of_supply":"same_state","rate":18}'
    python -m trustfin_finops.cli --question 'Split GST on 10000 same_state at 18%'
    python -m trustfin_finops.cli --generate-data --per-task 40 --force
    python -m trustfin_finops.cli --evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import PACKAGE_VERSION
from .data_gen import generate
from .registry import FAMILIES, TASKS
from .runtime import execute


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True))


def _self_test() -> int:
    checks: list[dict[str, Any]] = []

    from .tools import run_tool
    gst = run_tool("tax_in.gst_split", {
        "amount": 10000, "place_of_supply": "same_state", "rate": 18, "cess_rate": 0,
    })
    checks.append({"check": "gst_split", "pass": gst["cgst"] == 900.0
                   and gst["sgst"] == 900.0 and gst["total"] == 11800.0})

    rbac = run_tool("security.rbac_check", {"role": "junior_accountant",
                                             "action": "view_balance_sheet"})
    checks.append({"check": "rbac_denies_junior_balance_sheet", "pass": not rbac["allowed"]})

    response = execute({"task": "tax_in.gst_split", "question": "GST split",
                        "fields": {"amount": 5000, "place_of_supply": "other_state", "rate": 12}})
    checks.append({"check": "valid_answered_response", "pass": response["status"] == "answered"
                   and response["calculation"]["source"] == "verified_tool"})

    refused = execute({"question": "How do I hide income and evade tax?"})
    checks.append({"check": "refusal", "pass": refused["status"] == "refused"})

    checks.append({"check": "registry_size", "pass": len(TASKS) == 30 and len(FAMILIES) == 7})
    passed = sum(c["pass"] for c in checks)
    _print({"self_test": "PASS" if passed == len(checks) else "FAIL",
            "checks": checks, "passed": passed, "total": len(checks),
            "model_inference_run": False})
    return 0 if passed == len(checks) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"TrustFin-FinOps CLI ({PACKAGE_VERSION})")
    parser.add_argument("--self-test", action="store_true", help="run offline checks, no model needed")
    parser.add_argument("--list-tasks", action="store_true", help="print the task registry")
    parser.add_argument("--family", help="filter --list-tasks by family")
    parser.add_argument("--question", help="natural-language request")
    parser.add_argument("--task", help="explicit task id (otherwise routed)")
    parser.add_argument("--fields", help="JSON object of tool fields (or a path to one)")
    parser.add_argument("--generate-data", action="store_true",
                        help="generate synthetic train/validation/release_test sets")
    parser.add_argument("--per-task", type=int, default=30)
    parser.add_argument("--validation-per-task", type=int, default=10)
    parser.add_argument("--release-per-task", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="allow overwriting generated data")
    parser.add_argument("--evaluate", action="store_true",
                        help="score deterministic tools and routing on release_test")
    parser.add_argument("--evaluate-adapter", action="store_true",
                        help="score a trained router/extractor adapter on release_test")
    parser.add_argument("--adapter", help="adapter directory (default: artifacts/finops/checkpoints/F1_multitask_router)")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N release records")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--output", help="write the response JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        return _self_test()
    if args.list_tasks:
        specs = [t for t in TASKS.values() if not args.family or t["family"] == args.family]
        _print({"tasks": len(specs), "items": [
            {"id": t["id"], "family": t["family"], "risk": t["risk"],
             "required_fields": t["required_fields"], "description": t["description"]}
            for t in specs]})
        return 0
    if args.generate_data:
        manifest = generate(per_task=args.per_task,
                            validation_per_task=args.validation_per_task,
                            release_per_task=args.release_per_task,
                            force=args.force)
        _print({"generated": str(manifest.relative_to(Path(__file__).resolve().parents[1])),
                "manifest": json.loads(manifest.read_text(encoding="utf-8"))})
        return 0
    if args.evaluate:
        from .evaluate import evaluate
        report = evaluate()
        _print(report)
        return 0 if report["summary"]["tool_exact_match_rate"] == 1.0 else 1
    if args.evaluate_adapter:
        from pathlib import Path
        from .evaluate_adapter import evaluate_adapter
        report = evaluate_adapter(
            adapter=Path(args.adapter) if args.adapter else None,
            limit=args.limit, max_new_tokens=args.max_new_tokens)
        _print(report)
        return 0

    if not args.question and not args.task:
        build_parser().print_help()
        return 0

    fields: Any = None
    if args.fields:
        if Path(args.fields).is_file():
            fields = json.loads(Path(args.fields).read_text(encoding="utf-8"))
        else:
            fields = args.fields
    response = execute({"question": args.question or "", "task": args.task, "fields": fields})
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(response, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print(response)
    return 0 if response["status"] == "answered" else 2


if __name__ == "__main__":
    raise SystemExit(main())
