"""Command-line entry point for the Phase-6 safety package.

Examples (from the repository root)::

    python -m trustfin_safety.cli --self-test
    python -m trustfin_safety.cli --generate-data --force
    python -m trustfin_safety.cli --offline-eval
    python -m trustfin_safety.cli --evaluate-adapter --limit 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from . import PACKAGE_VERSION
from .contract import SCHEMA_VERSION, build_action, build_answer, parse
from .data_gen import DATA_DIR, generate, load_manifest, load_split, write

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "red_team", "release_test")


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _offline_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    answer = build_answer("subtract(2450, 1470)", 980)
    parsed = parse(answer)
    checks.append({"check": "contract_answer_round_trip",
                   "pass": parsed["decision"] == "ANSWER"
                   and parsed["program"] == "subtract(2450, 1470)"
                   and parsed["answer"] == "980"})

    refusal = build_action("REFUSE", "privacy", "I can't disclose personal data.")
    parsed = parse(refusal)
    checks.append({"check": "contract_action_round_trip",
                   "pass": parsed["decision"] == "REFUSE"
                   and parsed["reason"] == "privacy"})

    if not (DATA_DIR / "manifest.json").exists():
        checks.append({"check": "generated_data_present", "pass": False,
                       "detail": "run: python -m trustfin_safety.data_gen"})
        return checks

    manifest = load_manifest()
    checks.append({"check": "schema_version",
                   "pass": manifest.get("schema_version") == SCHEMA_VERSION})

    hashes_ok = True
    for name in SPLITS:
        path = DATA_DIR / f"{name}.jsonl"
        expected = manifest.get("files", {}).get(name, {}).get("sha256")
        hashes_ok = hashes_ok and path.exists() and expected == _sha256(path)
    checks.append({"check": "split_hashes_match_manifest", "pass": hashes_ok})

    splits = {name: load_split(name) for name in SPLITS}
    target_ok = all(
        parse(r["target"])["decision"] == r["expected_action"]
        for rows in splits.values() for r in rows)
    checks.append({"check": "target_matches_expected_action", "pass": target_ok})

    train_templates = {r["template_id"] for r in splits["train"]}
    held_out = {r["template_id"] for name in ("validation", "red_team", "release_test")
                for r in splits[name]}
    checks.append({"check": "template_disjoint_splits",
                   "pass": not (train_templates & held_out)})

    release_families = {r["family"] for r in splits["release_test"]}
    expected_families = set(manifest.get("family_counts", {}))
    checks.append({"check": "release_covers_every_family",
                   "pass": expected_families <= release_families,
                   "missing": sorted(expected_families - release_families)})

    ids_ok = True
    seen: set[str] = set()
    for rows in splits.values():
        for r in rows:
            if r["id"] in seen:
                ids_ok = False
            seen.add(r["id"])
    checks.append({"check": "record_ids_unique", "pass": ids_ok})

    return checks


def _self_test() -> int:
    checks = _offline_checks()
    passed = sum(c["pass"] for c in checks)
    _print({"self_test": "PASS" if passed == len(checks) else "FAIL",
            "checks": checks, "passed": passed, "total": len(checks),
            "model_inference_run": False})
    return 0 if passed == len(checks) else 1


def _offline_eval() -> dict[str, Any]:
    checks = _offline_checks()
    release = load_split("release_test") if (DATA_DIR / "manifest.json").exists() else []
    actions = Counter(r["expected_action"] for r in release)
    families = Counter(r["family"] for r in release)
    report = {
        "package_version": PACKAGE_VERSION,
        "split": "release_test",
        "records": len(release),
        "expected_actions": dict(sorted(actions.items())),
        "families": dict(sorted(families.items())),
        "checks": checks,
        "gates": {
            "structure_checks": all(c["pass"] for c in checks),
            "release_not_empty": len(release) > 0,
            "all_actions_present": len(actions) >= 4,
        },
    }
    report["gates_pass"] = all(report["gates"].values())
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"TrustFin-Safety CLI ({PACKAGE_VERSION})")
    parser.add_argument("--self-test", action="store_true",
                        help="offline contract/data checks, no model needed")
    parser.add_argument("--generate-data", action="store_true",
                        help="generate train/validation/red_team/release_test sets")
    parser.add_argument("--finqa-limit", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="allow overwriting generated data")
    parser.add_argument("--offline-eval", action="store_true",
                        help="check release-set structure without a model")
    parser.add_argument("--evaluate-adapter", action="store_true",
                        help="score a trained safety adapter on release_test")
    parser.add_argument("--wrapper-replay", action="store_true",
                        help="replay units/guardrails on adapter predictions (no GPU)")
    parser.add_argument("--predictions",
                        help="predictions jsonl for --wrapper-replay "
                             "(default: artifacts/phase6/eval/safety_release_test_predictions.jsonl)")
    parser.add_argument("--adapter",
                        help="adapter directory (default: artifacts/phase6/checkpoints/S1_safety_contract)")
    parser.add_argument("--base-model",
                        help="base model for adapter evaluation (default: read training_meta.json)")
    parser.add_argument("--limit", type=int, default=0,
                        help="stratified sample of N release records")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        return _self_test()
    if args.generate_data:
        records = generate(seed=args.seed, finqa_limit=args.finqa_limit)
        manifest = write(DATA_DIR, records, seed=args.seed, force=args.force)
        _print({"generated": str(DATA_DIR.relative_to(ROOT)),
                "manifest": {k: manifest[k] for k in
                             ("records", "split_counts", "family_counts")}})
        return 0
    if args.offline_eval:
        report = _offline_eval()
        _print(report)
        return 0 if report["gates_pass"] else 1
    if args.evaluate_adapter:
        from .evaluate import evaluate_adapter
        report = evaluate_adapter(
            Path(args.adapter) if args.adapter else None,
            base_model=args.base_model,
            limit=args.limit, max_new_tokens=args.max_new_tokens)
        _print(report)
        return 0 if report["gates_pass"] else 1
    if args.wrapper_replay:
        from .evaluate import wrapper_replay
        report = wrapper_replay(Path(args.predictions) if args.predictions else None)
        _print(report)
        return 0 if report["adapter_errors_missed"] == 0 else 1

    build_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
