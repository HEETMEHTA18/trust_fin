"""QLoRA training for the Phase-6 safety adapter (contract v2).

This mirrors the frozen Phase-3 training recipe (4-bit NF4 base, LoRA r=16 /
alpha=32, completion-only labels), but trains a *separate* adapter on the
teacher-labelled safety set in ``data/safety/``.  It never reads or modifies
the frozen Phase-2.1/3/4 artifact trees, and the released E5 adapter remains
the frozen research baseline.

Usage::

    python -m trustfin_safety.train --smoke
    python -m trustfin_safety.train --name S1_safety_contract --epochs 2

The adapter learns the DECISION contract plus the existing verified-calculation
format. It does not replace the deterministic runtime.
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
from .data_gen import DATA_DIR, load_manifest, load_split

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "phase6"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Phase-6 safety adapter")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--name", default="S1_safety_contract")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny run that exercises the full pipeline")
    parser.add_argument("--per-family-limit", type=int, default=0,
                        help="0 means use the full generated training split")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _encode(record: dict[str, Any], tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    prompt = tokenizer.apply_chat_template(
        record["messages"], tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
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


def _balanced_smoke(records: list[dict], per_family: int = 2) -> list[dict]:
    by_family: dict[str, list[dict]] = {}
    for record in records:
        by_family.setdefault(record["family"], []).append(record)
    return [r for group in by_family.values() for r in group[:per_family]]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import torch
        from peft import LoraConfig, get_peft_model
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
        raise SystemExit("QLoRA training requires a CUDA GPU; use the CLI on CPU instead.")

    if not (DATA_DIR / "train.jsonl").exists():
        raise SystemExit("No safety training data. Run: python -m trustfin_safety.data_gen")
    records = load_split("train")
    rng = random.Random(args.seed)
    rng.shuffle(records)
    if args.smoke:
        records = _balanced_smoke(records)
    elif args.per_family_limit:
        by_family: dict[str, list[dict]] = {}
        for record in records:
            by_family.setdefault(record["family"], []).append(record)
        records = [r for group in by_family.values() for r in group[:args.per_family_limit]]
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
            args.base_model, quantization_config=quant, torch_dtype=dtype,
            device_map={"": 0})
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

    manifest = load_manifest()
    (output / "training_meta.json").write_text(
        json.dumps({
            "package_version": PACKAGE_VERSION,
            "experiment": name,
            "base_model": args.base_model,
            "status": "SMOKE" if args.smoke else "TRAINED",
            "data_manifest_sha256": hashlib.sha256(
                (DATA_DIR / "manifest.json").read_bytes()).hexdigest(),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    counts = Counter(rec["family"] for rec in records)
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
        "records_per_family": dict(sorted(counts.items())),
        "data_manifest_sha256": hashlib.sha256(
            (DATA_DIR / "manifest.json").read_bytes()).hexdigest(),
        "data_seed": manifest.get("seed"),
        "train_sha256": hashlib.sha256(
            (DATA_DIR / "train.jsonl").read_bytes()).hexdigest(),
        "checkpoint": str(output.relative_to(ROOT)),
        "frozen_artifacts_written": False,
        "note": ("Contract-v2 behaviour only; the deterministic runtime still renders "
                 "verified numbers and can abstain. release_test was never trained on."),
    }
    metrics_path = metrics_dir / f"{name}_training.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
