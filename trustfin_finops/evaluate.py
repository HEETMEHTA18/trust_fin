"""Evaluation on the untouched FinOps release-test split.

Three separate measurements are reported:
  * tool_exact_match: deterministic tool re-computation matches stored ground truth;
  * routing_accuracy: keyword router baseline picks the declared task;
  * field_exact_match: heuristic extraction from raw text recovers all fields.

Model-generated TASK/FIELDS predictions are not used here. When a trained
adapter exists, add a separate evaluator that scores its structured output and
then calls the same deterministic tools.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import PACKAGE_VERSION
from .data_gen import load_split
from .registry import get_task
from .runtime import extract_fields, route_request
from .tools import REQUIRED_FIELDS, run_tool

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "artifacts" / "finops" / "eval"


def _parse_target(target: str) -> tuple[str, dict[str, Any]]:
    task_line, fields_line = target.split("\n", 1)
    task_id = task_line.split(":", 1)[1].strip()
    return task_id, json.loads(fields_line.split(":", 1)[1].strip())


def evaluate(data_dir: Path | None = None, output_dir: Path | None = None,
             write: bool = True) -> dict[str, Any]:
    records = load_split("release_test", data_dir)
    per_task: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "records": 0, "tool_exact_match": 0, "routing_correct": 0,
        "field_exact_match": 0,
    })
    for record in records:
        task_id, fields = _parse_target(record["target"])
        expected = record["metadata"]["ground_truth"]
        actual = run_tool(task_id, fields)
        stats = per_task[task_id]
        stats["records"] += 1
        stats["tool_exact_match"] += int(actual == expected)
        routed, _ = route_request(record["input"])
        stats["routing_correct"] += int(routed == task_id)
        extracted, missing = extract_fields(record["input"], task_id)
        stats["field_exact_match"] += int(not missing and extracted == fields)

    report_tasks: dict[str, Any] = {}
    totals = {"records": 0, "tool_exact_match": 0, "routing_correct": 0,
              "field_exact_match": 0}
    for task_id in sorted(per_task):
        stats = per_task[task_id]
        for key in totals:
            totals[key] += stats[key]
        n = stats["records"]
        report_tasks[task_id] = {
            **stats,
            "tool_exact_match_rate": round(stats["tool_exact_match"] / n, 4),
            "routing_accuracy": round(stats["routing_correct"] / n, 4),
            "field_exact_match_rate": round(stats["field_exact_match"] / n, 4),
            "risk": (get_task(task_id) or {}).get("risk", "unknown"),
        }
    n = totals["records"] or 1
    report = {
        "package_version": PACKAGE_VERSION,
        "split": "release_test",
        "task_count": len(per_task),
        "summary": {
            "records": totals["records"],
            "tool_exact_match_rate": round(totals["tool_exact_match"] / n, 4),
            "routing_accuracy": round(totals["routing_correct"] / n, 4),
            "field_exact_match_rate": round(totals["field_exact_match"] / n, 4),
        },
        "warning": (
            "Routing and field extraction are deterministic baselines, not a trained "
            "adapter. Deterministic tools are the only source of answered numbers."
        ),
        "tasks": report_tasks,
    }
    if write:
        out = Path(output_dir) if output_dir is not None else OUTPUT_DIR
        out.mkdir(parents=True, exist_ok=True)
        path = out / "release_test_metrics.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return report
