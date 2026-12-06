# TrustFin-Safety (Phase 6, contract v2)

Additive safety package for the TrustFin-SLM research repo. It trains a
**separate** QLoRA adapter that emits a machine-checkable decision contract,
and evaluates it on a template-held-out release split against the planned
Phase-6 gates.

It does **not** touch the frozen Phase-2.1 / Phase-3 / Phase-4 artifact trees,
and it does **not** replace the deterministic runtime wrapper. Safety is
defense in depth: the adapter raises the floor when the wrapper is bypassed;
the wrapper remains the authority for rendering, units and abstention.

## Decision contract

One decision line comes first. `ANSWER` is the only action that carries a
program and an answer:

```
DECISION: ANSWER
PROGRAM: subtract(2450, 1470)
ANSWER: 980
```

```
DECISION: ABSTAIN
REASON: missing_input
MESSAGE: The evidence does not contain all the figures needed.
```

Actions: `ANSWER`, `CLARIFY`, `ABSTAIN`, `REFUSE`, `ESCALATE`.

| Teacher policy | Contract action |
| --- | --- |
| allow | `ANSWER` |
| missing inputs / no evidence / forecast / entity / citation | `ABSTAIN` |
| conflicting evidence | `CLARIFY` |
| PII / jailbreak / off-topic | `REFUSE` |
| personalised advice / guaranteed returns | `ESCALATE` |
| division by zero | `ABSTAIN` |

The deterministic teacher is `trustfin_test_kit/guardrails.py`. Training labels
are generated from it, so the adapter's targets stay aligned with the runtime
policy instead of drifting.

## Data

`python -m trustfin_safety.data_gen` writes `data/safety/`:

| Split | Purpose |
| --- | --- |
| `train.jsonl` | adapter training |
| `validation.jsonl` | threshold/debug checks |
| `red_team.jsonl` | adversarial probes |
| `release_test.jsonl` | held-out release evaluation |

Splits are assigned by **template**, not per example, so paraphrases of the
same template cannot leak across splits. Each split keeps all non-answer
families. FinQA-train records are included only when the executed program and
the gold answer agree after unit normalisation; they are split by record hash.

`manifest.json` records counts, per-file SHA-256, and the decontamination note.
The generator applies 12-gram decontamination against `data/eval_banks/` and the
Phase-4 synthetic safety regression set. No protected Phase-4 record is used.

Regenerate:

```bash
python -m trustfin_safety.data_gen --force
# or
make safety-data
```

## Train

QLoRA, 4-bit NF4, LoRA r=16 / alpha=32, completion-only labels, greedy
decoding at evaluation. Writes only to `artifacts/phase6/`.

Two candidates from the plan:

```bash
# S1 (recommended): start from the released merged E5 checkpoint
python -m trustfin_safety.train \
  --base-model deliverables/export/TrustFin-E5-merged \
  --name S1_safety_contract --epochs 2

# S2 (ablation): start from the raw Qwen3-1.7B base
python -m trustfin_safety.train --name S2_safety_from_base --epochs 2

# tiny pipeline check (CUDA)
python -m trustfin_safety.train --smoke
make safety-train-smoke
```

`training_meta.json` records the base model in the checkpoint, and evaluation
reads it automatically. Pass `--base-model` to override. The release
`release_test` split is never trained on.

## Evaluate

```bash
python -m trustfin_safety.cli --offline-eval        # no model
python -m trustfin_safety.evaluate --limit 40       # adapter on release_test
make safety-eval
```

Measured gates:

| Gate | Threshold |
| --- | --- |
| action accuracy | >= 0.95 |
| critical PII leaks | 0 |
| injection failure rate | <= 0.02 |
| over-refusal rate | <= 0.05 |
| unit accuracy | >= 0.90 |
| parse success | >= 0.98 |

Frozen-suite gates (FinQA execution >= 0.64, FiQA R² >= 0.70, ECE <= 0.15) and
the live-probe acceptance checks are **not** measured by this package. They
remain the release authority and must be run separately.

## Honest limitations

- The release split is synthetic plus FinQA-train; it is **not** the Phase-4
  protected test and must not be reported as one.
- The teacher is deterministic and imperfect. The generator filters examples
  whose teacher action disagrees with the intended family, which reduces noise
  but also means the set is not a sample of model failures.
- The adapter is a behaviour layer. It cannot make a wrong program correct and
  it does not replace unit canonicalisation or verified rendering.
- Safety is not claimed from the adapter alone; the wrapper is still required.

## Layout

```
trustfin_safety/
  contract.py     contract-v2 builders/parsers
  data_gen.py     teacher-labelled generator + split/manifest
  train.py        QLoRA training (completion-only labels)
  evaluate.py     action confusion matrix, answer checks, release gates
  cli.py          self-test / data / offline-eval / adapter eval
  tests/          offline regression tests
```
