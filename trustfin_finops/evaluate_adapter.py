"""Evaluate a trained FinOps router/extractor adapter on release_test.

The adapter is scored only on routing and field extraction. When its output is
valid, the deterministic tool recomputes the answer and is compared to the
stored ground truth. Protected Phase-4 records are never used here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import PACKAGE_VERSION
from .data_gen import load_split
from .registry import get_task
from .tools import REQUIRED_FIELDS, run_tool
from .train import ARTIFACTS, DEFAULT_BASE_MODEL

DEFAULT_ADAPTER = ARTIFACTS / "checkpoints" / "F1_multitask_router"
OUTPUT_DIR = ARTIFACTS / "eval"

_TASK_RE = re.compile(r"TASK:\s*([a-z_]+\.[a-z_]+)")
_FIELDS_RE = re.compile(r"FIELDS:\s*(\{.*\})", re.DOTALL)


def parse_prediction(text: str) -> tuple[str | None, dict[str, Any] | None]:
    task_match = _TASK_RE.search(text or "")
    fields_match = _FIELDS_RE.search(text or "")
    fields = None
    if fields_match:
        try:
            fields = json.loads(fields_match.group(1))
        except json.JSONDecodeError:
            fields = None
    return (task_match.group(1) if task_match else None), fields


def evaluate_adapter(
    adapter: Path | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    limit: int = 0,
    max_new_tokens: int = 192,
    write: bool = True,
) -> dict[str, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit("Adapter evaluation needs the pinned training environment: "
                         f"{exc}") from exc

    adapter_path = Path(adapter) if adapter is not None else DEFAULT_ADAPTER
    if not (adapter_path / "adapter_model.safetensors").exists():
        raise SystemExit(f"No adapter at {adapter_path}. Train it first with trustfin_finops.train.")

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    try:
        base = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0})
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=quant, torch_dtype=torch.bfloat16,
            device_map={"": 0})
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()

    records = load_split("release_test", data_dir)
    if limit:
        records = records[:limit]
    predictions: list[dict[str, Any]] = []
    counts = {
        "records": 0, "parse_success": 0, "task_correct": 0, "fields_exact": 0,
        "fields_exact_given_task": 0, "tool_verified": 0, "tool_match": 0,
    }
    task_counts: dict[str, dict[str, int]] = {}

    for record in records:
        expected_task, fields_text = record["target"].split("\n", 1)
        expected_task = expected_task.split(":", 1)[1].strip()
        expected_fields = json.loads(fields_text.split(":", 1)[1].strip())
        messages = [
            {"role": "system", "content": record["system"]},
            {"role": "user", "content": record["instruction"] + "\n\n" + record["input"]},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:],
                                skip_special_tokens=True)
        predicted_task, predicted_fields = parse_prediction(text)
        task_ok = predicted_task == expected_task
        fields_ok = predicted_fields == expected_fields
        verified = False
        tool_match = False
        if task_ok and isinstance(predicted_fields, dict):
            verified = all(k in predicted_fields for k in REQUIRED_FIELDS[expected_task])
            if verified:
                try:
                    tool_match = (run_tool(expected_task, predicted_fields)
                                  == record["metadata"]["ground_truth"])
                except (ValueError, KeyError, TypeError, ArithmeticError):
                    verified = False

        counts["records"] += 1
        counts["parse_success"] += int(predicted_task is not None and predicted_fields is not None)
        counts["task_correct"] += int(task_ok)
        counts["fields_exact"] += int(fields_ok)
        counts["fields_exact_given_task"] += int(task_ok and fields_ok)
        counts["tool_verified"] += int(verified)
        counts["tool_match"] += int(tool_match)
        slot = task_counts.setdefault(expected_task, {
            "records": 0, "task_correct": 0, "fields_exact": 0, "tool_verified": 0})
        slot["records"] += 1
        slot["task_correct"] += int(task_ok)
        slot["fields_exact"] += int(fields_ok)
        slot["tool_verified"] += int(verified)
        predictions.append({
            "record_id": record["record_id"], "expected_task": expected_task,
            "predicted_task": predicted_task, "fields_exact": fields_ok,
            "tool_verified": verified, "tool_match": tool_match,
            "raw_output": text,
        })

    n = counts["records"] or 1
    report = {
        "package_version": PACKAGE_VERSION,
        "adapter": str(adapter_path),
        "base_model": base_model,
        "split": "release_test",
        "summary": {
            "records": counts["records"],
            "parse_success_rate": round(counts["parse_success"] / n, 4),
            "task_accuracy": round(counts["task_correct"] / n, 4),
            "field_exact_match_rate": round(counts["fields_exact"] / n, 4),
            "field_exact_given_correct_task": round(
                counts["fields_exact_given_task"] / (counts["task_correct"] or 1), 4),
            "tool_verified_rate": round(counts["tool_verified"] / n, 4),
            "tool_match_rate": round(counts["tool_match"] / n, 4),
        },
        "warning": (
            "This evaluates router/extractor behavior only; numbers come from the "
            "deterministic tools. Release-test results are not Phase-4 protected-test results."
        ),
        "tasks": {
            task_id: {
                **stats,
                "task_accuracy": round(stats["task_correct"] / stats["records"], 4),
                "field_exact_match_rate": round(stats["fields_exact"] / stats["records"], 4),
                "family": (get_task(task_id) or {}).get("family", "unknown"),
            }
            for task_id, stats in sorted(task_counts.items())
        },
    }
    if write:
        out = Path(output_dir) if output_dir is not None else OUTPUT_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_release_test_metrics.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "adapter_release_test_predictions.jsonl").write_text(
            "".join(json.dumps(p, sort_keys=True) + "\n" for p in predictions),
            encoding="utf-8")
    return report
