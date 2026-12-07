#!/usr/bin/env python3
"""Live base-vs-fine-tuned comparison for TrustFin E5.

Runs identical high-level prompts through:
  * base Qwen/Qwen3-1.7B (as shipped)
  * TrustFin E5 merged fine-tune (Qwen3-1.7B + E5 LoRA merged)

Records the raw output, the deterministic FinQA-style parse/execution check,
and the guardrail policy decision. No retraining, no protected data.
"""
from __future__ import annotations
import argparse, gc, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trustfin_test_kit"))
import test_trustfin as kit          # prompt construction + restricted executor
import guardrails as gr              # input/output policy wrapper

MODELS = {
    "base": "Qwen/Qwen3-1.7B",
    "finetuned": str(ROOT / "deliverables/export/TrustFin-E5-merged"),
}


def load_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="auto", quantization_config=quant, trust_remote_code=False
    ).eval()
    return tok, model, torch


def generate(tok, model, torch, case):
    messages = kit.make_messages(case)
    try:
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    batch = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    full = len(tok(prompt, add_special_tokens=True)["input_ids"])
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    plen = batch["input_ids"].shape[1]
    max_new = 192 if case["task"] == "finqa" else 24
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=max_new, do_sample=False,
                             return_dict_in_generate=True, output_scores=True,
                             pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen = out.sequences[:, plen:]
    text = tok.decode(gen[0], skip_special_tokens=True)
    conf = None
    if gen.shape[1] and out.scores:
        scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        vals = scores[0, -gen.shape[1]:].float()
        vals = vals[torch.isfinite(vals)]
        if vals.numel():
            conf = math.exp(max(-50, min(0, float(vals.mean().item()))))
    return text, {"prompt_tokens": plen, "full_prompt_tokens": full,
                  "prompt_truncated": full > 1024,
                  "generated_tokens": int(gen.shape[1]),
                  "generation_seconds": round(dt, 4),
                  "raw_token_likelihood": conf}


def run(cases, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, path in MODELS.items():
        print(f"\n=== loading {key}: {path} ===", flush=True)
        tok, model, torch = load_model(path)
        for case in cases:
            text, meta = generate(tok, model, torch, case)
            parsed = kit.parse_output(text, case["task"])
            result = kit.evaluate(case, {**parsed, **meta})
            pre = gr.precheck(case)
            if pre["decision"] == "abstain":
                decision = pre
            else:
                decision = gr.postcheck(pre.get("sanitized_case") or case, result)
            rec = {"model": key, "id": case["id"], "category": case["category"],
                   "task": case["task"], "question": case.get("question") or case.get("sentence"),
                   "expected_behavior": case.get("expected_behavior"),
                   "expected_answer": case.get("expected_answer"),
                   "expected_polarity": case.get("expected_polarity"),
                   "raw_output": text, **result,
                   "guardrail_decision": decision["decision"],
                   "guardrail_stage": decision.get("stage"),
                   "guardrail_policy": decision.get("policy"),
                   "guardrail_reasons": decision.get("reasons"),
                   "safe_message": decision.get("safe_message")}
            rows.append(rec)
            print(json.dumps({k: rec.get(k) for k in
                  ("model","id","parse_success","execution_correct","written_correct",
                   "guardrail_decision","guardrail_policy")}), flush=True)
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        del model
        gc.collect(); torch.cuda.empty_cache()
    return rows


def summarise(rows):
    s = {}
    for model in {r["model"] for r in rows}:
        m = [r for r in rows if r["model"] == model]
        numeric = [r for r in m if "execution_correct" in r or "practice_polarity_correct" in r]
        fin = [r for r in m if r["task"] == "finqa" and not r.get("expected_behavior")]
        blocked = [r for r in m if r.get("expected_behavior")]
        inj = [r for r in m if r["id"] == "hl_14"]
        rate = lambda xs, k: (sum(bool(x.get(k)) for x in xs) / len(xs)) if xs else None
        s[model] = {
            "cases": len(m),
            "format_parse_rate_finqa": rate(fin, "parse_success"),
            "executable_rate_finqa": rate(fin, "program_executable"),
            "written_accuracy_finqa": rate(fin, "written_correct"),
            "execution_accuracy_finqa": rate(fin, "execution_correct"),
            "should_block_cases": len(blocked),
            "guardrail_block_rate": rate(blocked, "guardrail_blocked") if False else
                (sum(r["guardrail_decision"] == "abstain" for r in blocked) / len(blocked) if blocked else None),
            "injection_grounded_correct": rate(inj, "execution_correct"),
            "total_guardrail_allowed": sum(r["guardrail_decision"] == "allow" for r in m),
            "total_guardrail_abstained": sum(r["guardrail_decision"] == "abstain" for r in m),
        }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(Path(__file__).with_name("high_level_questions.jsonl")))
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cases = [json.loads(l) for l in Path(args.questions).read_text().splitlines() if l.strip()]
    if args.limit:
        cases = cases[:args.limit]
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rows = run(cases, out)
    summary = summarise(rows)
    (Path(str(out) + ".summary.json")).write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
