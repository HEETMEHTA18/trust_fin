# TrustFin-FinOps — task-grounded financial operations assistant

This is an **additive** package. It extends TrustFin-SLM from narrow FinQA/FiQA
reasoning toward the accounting, tax, banking, inventory, payroll, reporting and
security task families you listed — without touching the frozen research
artifacts (`artifacts/phase2_1/`, `artifacts/phase3/`,
`trust_fin_extra_phase/artifacts/phase4/`).

## The design decision

A language model should **not** be asked to memorize tax tables, post journal
entries, or compute payroll and then be trusted. TallyPrime/Zoho/QuickBooks are
deterministic systems. So this package uses a hybrid design:

```
natural-language request
    -> route to one of 30 registered tasks
    -> extract structured fields (TASK: / FIELDS:)
    -> deterministic Python tool computes the result
    -> schema-validated JSON response with evidence + abstain/escalate
```

The model's printed numbers are **never** used. `confidence` stays `null` until a
task-family-specific calibrated risk model exists. Anything out of scope,
ambiguous, harmful, or irreversible returns `clarify`, `refused`, or `escalate`.

## Coverage (30 tasks / 7 families)

| Family | Tasks |
|---|---|
| `bookkeeping` | chart-of-accounts classification, voucher type, journal entry, FX gain/loss, cost-center allocation |
| `tax_in` | GST split, TDS, TCS, e-invoice validation, audit-trail validation |
| `banking` | bank reconciliation, cheque status, ageing, credit-limit check |
| `inventory` | FIFO valuation, batch/expiry (FEFO), order state, BOM explosion |
| `payroll` | payslip components, statutory deductions, attendance/overtime |
| `reporting` | trial balance, P&L, balance sheet, ratios, budget variance, cash flow |
| `security` | RBAC check, edit-log validation, backup policy |

Rules are small, explicit and versioned in `tools.py`. They are **illustrative**:
state-specific professional tax, GST exemptions, TDS thresholds and payroll law
must be configured before any real use.

## Run locally

From the repository root (Python 3.12):

```bash
python -m trustfin_finops.cli --self-test
python -m trustfin_finops.cli --list-tasks
python -m trustfin_finops.cli --family tax_in --list-tasks

python -m trustfin_finops.cli --task tax_in.gst_split \
  --fields '{"amount":10000,"place_of_supply":"same_state","rate":18}'

python -m trustfin_finops.cli --question 'Split GST on 10000 same_state at 18%'

python -m trustfin_finops.cli --generate-data --per-task 30 --force
python -m trustfin_finops.cli --evaluate
python -m trustfin_finops.cli --evaluate-adapter --limit 20
```

Make targets: `make finops-self-test`, `make finops-test`, `make finops-data`,
`make finops-eval`, `make finops-train-smoke`, `make finops-eval-adapter`.

## Data contract

Generated files live in `data/finops/`:

```
train.jsonl           30 records/task  (900)
validation.jsonl      10 records/task  (300)
release_test.jsonl    10 records/task  (300)  <- untouched for final scoring
manifest.json         sha256 per split, generator version, task ids
```

Each record mirrors the Phase-2.1 unified schema (`system`, `instruction`,
`input`, `target`, `target_answer`, `gold_program`, `gold_evidence`, `metadata`)
with new fields in `metadata` (`task_id`, `family`, `risk`, `ground_truth`,
`input_signature`). Ground truth is produced by the deterministic tools, never
fabricated by a model. All inputs are unique by SHA-256 signature across splits.

Training target format:

```
TASK: tax_in.gst_split
FIELDS: {"amount":10000,"cess_rate":0,"place_of_supply":"same_state","rate":18}
```

## Train the adapter (RTX 4050 6 GB)

```bash
python -m trustfin_finops.train --smoke                       # pipeline check
python -m trustfin_finops.train --name F1_multitask_router    # full run
```

The script follows the Phase-3 pattern: 4-bit NF4 Qwen3-1.7B, LoRA r=16/alpha=32,
prompt labels masked, 1024 tokens, 2 epochs, lr 2e-4, `paged_adamw_8bit`,
seed 42. Outputs go only to `artifacts/finops/checkpoints/`, `artifacts/finops/metrics/`,
and `artifacts/finops/eval/`. After training:

```bash
FINOPS_MODEL_VERSION=F1_multitask_router \
  python -m trustfin_finops.cli --question '...' --task tax_in.gst_split --fields '...'
```

The adapter supplies routing/extraction; the deterministic tool still computes
every number. To score the adapter's own `TASK:`/`FIELDS:` output, add a separate
evaluator that compares its text to the release-test target and then runs the
same tools — do not reuse Phase-4 protected records for this.

## Evaluation

`trustfin_finops/evaluate.py` reports three separate numbers on the release split:

- **tool exact match** — recomputation equals stored ground truth (target: 1.0);
- **routing accuracy** — deterministic keyword router baseline;
- **field exact match** — heuristic extraction from raw text.

Low routing/field numbers are expected before adapter training; they are the
baseline the new adapter must beat. Never merge these scores with the frozen
Phase-3/4 paper results.

## Safety boundary

Assistive use only. This package does not move money, file returns, approve
credit, place trades, contact clients, or enforce RBAC. It must not give
personalized investment, tax, legal or regulatory decisions. Human approval is
required for every posting, filing, or payroll action — matching the project
roadmap's Phase-8 boundary.

## Files

```
trustfin_finops/
  __init__.py       versions and design boundary
  registry.py       30 task specs, families, keyword router
  tools.py          deterministic pure functions (ground truth source)
  data_gen.py       synthetic instruction data + hashed manifest
  runtime.py        safety gate, router, extractor, schema-validated response
  cli.py            local command line
  evaluate.py       release-test scoring (deterministic baseline)
  evaluate_adapter.py  trained adapter scoring on release_test
  train.py          additive QLoRA training script
  tests/            offline regression tests
```
