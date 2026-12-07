#!/usr/bin/env python3
"""Frozen Phase-3 E5 inference, reproduced exactly (for the protected test).

This script re-runs the FROZEN Phase-3 winner (E5 = Qwen/Qwen3-1.7B + joint balanced
QLoRA) on an arbitrary evaluation JSONL, using the *same* prompt construction,
generation settings, likelihood computation and program execution as the Phase-3
notebook (`Phase3_TrustFin_SLM_Baselines_and_Failure_Analysis.ipynb`).

It never trains and never touches labels for feature construction: it only
records the model's own output plus gold fields for scoring (as Phase-3 did).

Fidelity contract
-----------------
The script is validated by `tools/validate_e5_reproduction.py`, which re-runs a
sample of the 883 validation records and compares the produced rows against
`artifacts/phase3/predictions/E5.csv`. If raw outputs do not match, the
reproduction is NOT faithful and its protected predictions must not be used.

Usage
-----
  python tools/phase3_e5_predict.py \
    --records artifacts/phase2_1/eval/finqa_test.jsonl \
    --tables  data/finqa_test.json \
    --evaluator data/raw/finqa_official_evaluator/evaluate.py \
    --model-dir deliverables/export/TrustFin-E5-merged \
    --out artifacts/phase3_test/predictions/E5_test.csv \
    --offset 0 --limit 0
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# ---- frozen Phase-3 constants (verbatim from the notebook config cell) ----------------
PRIMARY_MODEL = "Qwen/Qwen3-1.7B"
MAX_SEQ_LENGTH = 1024          # full mode
FINQA_MAX_NEW_TOKENS = 192
FIQA_MAX_NEW_TOKENS = 24
USE_4BIT = False               # merged weights are bf16; 4-bit only changes numerics
COMPUTE_CONFIDENCE = True
TASK_TAG = {"FinQA": "<FINQA>", "FiQA": "<FIQA>"}

THINK_RE = re.compile(r"<think>.*?</think>", flags=re.I | re.S)


# ---- verbatim Phase-3 helpers ---------------------------------------------------------
def clean_generation(text: str) -> str:
    text = THINK_RE.sub("", text or "")
    return text.strip()


def normalize_program(p: Any) -> str:
    return re.sub(r"\s+", "", str(p or "")).lower()


def parse_number_loose(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip().lower().replace(",", "").replace("$", "")
    if not s or s in {"none", "nan", "n/a"}:
        return None
    percent = s.endswith("%")
    if percent:
        s = s[:-1].strip()
    try:
        v = float(s)
        return v / 100.0 if percent else v
    except Exception:
        return None


def loose_equal(a: Any, b: Any, atol=1e-4, rtol=1e-3) -> bool:
    if str(a).strip().lower() == str(b).strip().lower():
        return True
    na, nb = parse_number_loose(a), parse_number_loose(b)
    if na is None or nb is None:
        return False
    return bool(np.isclose(na, nb, atol=atol, rtol=rtol))


def parse_finqa_output(text: str) -> Dict[str, Any]:
    t = clean_generation(text)
    m_prog = re.search(r"PROGRAM\s*:\s*(.+?)(?=\n\s*ANSWER\s*:|$)", t, flags=re.I | re.S)
    m_ans = re.search(r"ANSWER\s*:\s*([^\n]+)", t, flags=re.I)
    program = m_prog.group(1).strip() if m_prog else None
    answer = m_ans.group(1).strip() if m_ans else None
    return {"program": program, "answer": answer, "parse_success": bool(program and answer)}


def user_content(record: Mapping[str, Any], variant: str = "canonical") -> str:
    ds = record["dataset"]
    instruction = str(record["instruction"]).strip()
    inp = str(record["input"]).strip()
    if ds == "FinQA":
        schema = "Return exactly two fields:\nPROGRAM: <valid FinQA program>\nANSWER: <final answer>"
    else:
        schema = "Return exactly:\nSENTIMENT_SCORE: <number from -1 to +1>"
    if variant == "canonical":
        return f"{TASK_TAG[ds]}\n{instruction}\n\n{inp}"
    if variant == "no_task_token":
        return f"{instruction}\n\n{inp}"
    if variant == "explicit_schema":
        return f"{TASK_TAG[ds]}\n{instruction}\n\n{schema}\n\n{inp}"
    raise ValueError(f"Unknown prompt variant: {variant}")


def chat_messages(record, variant="canonical", exemplars=None):
    messages = [{"role": "system", "content": record["system"]}]
    if exemplars:
        for ex in exemplars:
            messages.append({"role": "user", "content": user_content(ex, variant)})
            messages.append({"role": "assistant", "content": ex["target"]})
    messages.append({"role": "user", "content": user_content(record, variant)})
    return messages


def render_chat(tokenizer, messages, add_generation_prompt=True) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except Exception:
        parts = [f"{m['role'].upper()}:\n{m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("ASSISTANT:\n")
        return "\n\n".join(parts)


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tables(raw_path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    tables = {}
    for item in raw:
        tables[str(item["id"])] = item["table"]
    return tables


def execute_finqa_program(program, source_id, tables, official) -> Tuple[bool, Any]:
    if not program:
        return False, None
    table = tables.get(str(source_id))
    if table is None:
        return False, None
    try:
        tokens = official.program_tokenization(program)
        invalid_flag, executed = official.eval_program(tokens, table)
        return bool(invalid_flag == 0), executed
    except Exception:
        return False, None


def clear_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ---- model loading --------------------------------------------------------------------
def load_model(model_dir: Path, dtype: str, adapter: Optional[Path] = None):
    """Load either the merged export, or (preferred) base 4-bit + the frozen E5 adapter.

    The original Phase-3 inference path is `load_base_model(PRIMARY_MODEL, 4-bit)` followed by
    `PeftModel.from_pretrained(adapter)`. Reproducing that path is the only way to match the
    frozen predictions; the merged bf16 export is a *derived* artifact and drifts numerically.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = str(model_dir)
    if adapter is not None:
        model_path = str(model_dir)  # base model, e.g. Qwen/Qwen3-1.7B
        dtype = "4bit"

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    tok.truncation_side = "left"          # matches Phase-3 load_tokenizer

    kwargs = dict(trust_remote_code=False, device_map="auto")
    if dtype == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=(
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16),
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.config.use_cache = True
    model.eval()
    return model, tok


def generate_one(model, tokenizer, record, variant="canonical", exemplars=None) -> Dict[str, Any]:
    import torch

    with torch.inference_mode():
        return _generate_one_impl(model, tokenizer, record, variant, exemplars)


def _generate_one_impl(model, tokenizer, record, variant="canonical", exemplars=None) -> Dict[str, Any]:
    import torch

    messages = chat_messages(record, variant=variant, exemplars=exemplars)
    prompt_text = render_chat(tokenizer, messages, add_generation_prompt=True)
    batch = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LENGTH)
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}

    max_new = FINQA_MAX_NEW_TOKENS if record["dataset"] == "FinQA" else FIQA_MAX_NEW_TOKENS
    t0 = time.perf_counter()
    out = model.generate(
        **batch,
        max_new_tokens=max_new,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=COMPUTE_CONFIDENCE,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    elapsed = time.perf_counter() - t0

    prompt_len = int(batch["input_ids"].shape[1])
    gen_ids = out.sequences[:, prompt_len:]
    text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    n_gen = int(gen_ids.shape[1])

    mean_logprob = float("nan")
    confidence = float("nan")
    if COMPUTE_CONFIDENCE and n_gen > 0 and getattr(out, "scores", None):
        try:
            trans = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
            vals = trans[0, -n_gen:].detach().float().cpu().numpy()
            vals = vals[np.isfinite(vals)]
            if len(vals):
                mean_logprob = float(np.mean(vals))
                confidence = float(np.exp(np.clip(mean_logprob, -50, 0)))
        except Exception:
            pass

    return {
        "raw_output": clean_generation(text),
        "prompt_tokens": prompt_len,
        "generated_tokens": n_gen,
        "latency_seconds": float(elapsed),
        "tokens_per_second": float(n_gen / elapsed) if elapsed > 0 else float("nan"),
        "mean_logprob": mean_logprob,
        "confidence": confidence,
    }


def run(records_path: Path, tables_path: Path, evaluator_path: Path, model_dir: Path,
        out_path: Path, offset: int = 0, limit: int = 0, dtype: str = "bf16",
        skip_fiqa: bool = True, adapter: Optional[Path] = None) -> pd.DataFrame:
    from torch import inference_mode  # noqa: F401  (import check)

    records = [json.loads(line) for line in Path(records_path).open(encoding="utf-8") if line.strip()]
    if skip_fiqa:
        records = [r for r in records if r.get("dataset") == "FinQA"]
    records = records[offset: offset + limit if limit else None]
    if not records:
        raise SystemExit("No records selected")

    official = load_module_from_path("trustfin_finqa_official_predict", Path(evaluator_path))
    tables = load_tables(Path(tables_path))

    model, tokenizer = load_model(Path(model_dir), dtype=dtype, adapter=adapter)
    print(f"Loaded {model_dir} ({dtype})"
          f"{' + adapter ' + str(adapter) if adapter else ''} | records={len(records)}", flush=True)

    rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(records, 1):
        g = generate_one(model, tokenizer, r, variant="canonical")
        base = {
            "experiment": "E5_test",
            "record_id": r["record_id"],
            "source_id": r["source_id"],
            "dataset": r["dataset"],
            "task": r["task"],
            "shot_mode": "zero",
            "prompt_variant": "canonical",
            **g,
        }
        if r["dataset"] == "FinQA":
            parsed = parse_finqa_output(g["raw_output"])
            executable, executed = execute_finqa_program(
                parsed["program"], str(r["source_id"]), tables, official)
            base.update({
                "pred_program": parsed["program"],
                "pred_answer": parsed["answer"],
                "parse_success": parsed["parse_success"],
                "gold_program": r["gold_program"],
                "gold_answer": r["target_answer"],
                "program_correct": normalize_program(parsed["program"]) == normalize_program(r["gold_program"]),
                "answer_correct": loose_equal(parsed["answer"], r["target_answer"]),
                "program_executable": bool(executable),
                "executed_answer": executed,
                "execution_correct": bool(executable and loose_equal(executed, r["target_answer"])),
            })
        rows.append(base)
        if idx % 25 == 0 or idx == len(records):
            print(f"[{idx}/{len(records)}] mean_logprob(last)={g['mean_logprob']:.4f}", flush=True)
            # incremental checkpoint so a crash does not lose hours of GPU time
            pd.DataFrame(rows).to_csv(out_path, index=False)

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print("Wrote", out_path, df.shape, flush=True)
    clear_memory()
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True)
    p.add_argument("--tables", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--model-dir", default=str(ROOT / "deliverables/export/TrustFin-E5-merged"))
    p.add_argument("--adapter", default="",
                   help="optional frozen LoRA adapter; when set, --model-dir is the base model "
                        "and the original 4-bit + adapter path is reproduced")
    p.add_argument("--out", required=True)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "4bit"])
    p.add_argument("--keep-fiqa", action="store_true")
    a = p.parse_args(argv)
    run(Path(a.records), Path(a.tables), Path(a.evaluator), Path(a.model_dir),
        Path(a.out), a.offset, a.limit, a.dtype, skip_fiqa=not a.keep_fiqa,
        adapter=Path(a.adapter) if a.adapter else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
