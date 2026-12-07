"""Local QLoRA training for the FinOps router/extractor adapter.

This script follows the Phase-3 training pattern (4-bit NF4 base, LoRA r=16,
masked prompt labels, greedy balanced data) but writes only to
``artifacts/finops/``. It never reads or modifies frozen Phase-2.1/3/4
artifacts, and the released E5 adapter remains the frozen research baseline.

Usage::

    python -m trustfin_finops.train --smoke
    python -m trustfin_finops.train --name F1_multitask_router --epochs 2

The trained model is a router/extractor: it produces ``TASK:`` and ``FIELDS:``.
All numbers are recomputed by ``trustfin_finops.tools`` at runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from . import PACKAGE_VERSION
from .data_gen import DATA_DIR, load_split

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "finops"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a FinOps router/extractor QLoRA adapter")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--name", default="F1_multitask_router")
    parser.add_argument("--smoke", action="store_true", help="tiny run to validate the pipeline")
    parser.add_argument("--per-task-limit", type=int, default=0,
                        help="0 means use the full generated training split")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _encode(record: dict[str, Any], tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    messages = [
        {"role": "system", "content": record["system"]},
        {"role": "user", "content": record["instruction"] + "\n\n" + record["input"]},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(
        record["target"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(target_ids) > max_length:
        keep = max_length - len(target_ids)
        if keep <= 0:
            raise ValueError("target longer than max_seq_length")
        prompt_ids = prompt_ids[-keep:]
    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [-100] * len(prompt_ids) + target_ids,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
            DataCollatorForSeq2Seq, Trainer, TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Activate the pinned environment:\n"
            "  python -m pip install -r trust_fin_extra_phase/requirements.txt\n"
            f"Original error: {exc}") from exc

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training requires a CUDA GPU; use the CLI/runtime on CPU instead.")

    train_path = DATA_DIR / "train.jsonl"
    if not train_path.exists():
        raise SystemExit("No FinOps training data. Run: python -m trustfin_finops.cli --generate-data")
    records = load_split("train")
    rng = random.Random(args.seed)
    rng.shuffle(records)
    if args.smoke:
        by_task: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            by_task.setdefault(rec["task"], []).append(rec)
        records = [r for group in by_task.values() for r in group[:2]]
    elif args.per_task_limit:
        by_task = {}
        for rec in records:
            by_task.setdefault(rec["task"], []).append(rec)
        records = [r for group in by_task.values() for r in group[:args.per_task_limit]]
        rng.shuffle(records)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = [_encode(rec, tokenizer, args.max_seq_length) for rec in records]

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    dtype = torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, quantization_config=quant, dtype=dtype, device_map={"": 0})
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, quantization_config=quant, torch_dtype=dtype, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                        "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)

    name = args.name + ("_smoke" if args.smoke else "")
    output = ARTIFACTS / "checkpoints" / name
    metrics_dir = ARTIFACTS / "metrics"
    output.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not args.smoke:
        raise SystemExit(f"Checkpoint directory is not empty: {output}")

    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        optim="paged_adamw_8bit",
        bf16=True,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=encoded,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))

    counts = Counter(rec["task"] for rec in records)
    metrics = {
        "package_version": PACKAGE_VERSION,
        "experiment": name,
        "status": "SMOKE" if args.smoke else "TRAINED",
        "base_model": args.base_model,
        "quantization": "4bit-nf4-double",
        "lora": {"r": 16, "alpha": 32, "dropout": 0.05},
        "epochs": args.epochs,
        "max_seq_length": args.max_seq_length,
        "seed": args.seed,
        "records": len(records),
        "records_per_task": dict(sorted(counts.items())),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "checkpoint": str(output.relative_to(ROOT)),
        "frozen_artifacts_written": False,
        "note": "Router/extractor only; numbers are recomputed by deterministic tools.",
    }
    metrics_path = metrics_dir / f"{name}_training.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
