# TrustFin repository — offline checks (Phase-5A, docs/next_phases_roadmap.md §5/§11).
# Run from the repository root:  make test
#
# The interpreter is discovered by trust_fin_extra_phase/tools/paths.py —
# no hard-coded machine paths:
#   $TRUSTFIN_PYTHON  >  ~/trustfin-slm/.venv/bin/python  >  python3
PY := $(shell python3 trust_fin_extra_phase/tools/paths.py --python 2>/dev/null || echo python3)

.PHONY: help test test-verbose hashes verify-hashes verify-phase4 docker-test env \
	finops-self-test finops-test finops-data finops-eval finops-train-smoke \
	finops-eval-adapter \
	safety-self-test safety-test safety-data safety-offline-eval \
	safety-train-smoke safety-eval safety-wrapper-replay

help:
	@echo "TrustFin make targets:"
	@echo "  make test           offline test suite (schemas, frozen hashes, safety regression,"
	@echo "                      redaction, abstention, protected-test access, path hygiene)"
	@echo "  make verify-hashes  check frozen Phase-2.1/3/4 artifacts against recorded SHA-256s"
	@echo "  make hashes         re-record the frozen manifests (only after deliberate changes)"
	@echo "  make verify-phase4  Phase-4 freeze status (10 outputs, FROZEN)"
	@echo "  make docker-test    build + run the CPU-only test container"
	@echo "  make env            resolved interpreter and key pinned versions"
	@echo "  make finops-self-test  offline checks for the additive FinOps package"
	@echo "  make finops-test    FinOps pytest suite (tools, runtime, data contract)"
	@echo "  make finops-data    regenerate synthetic FinOps train/val/test sets"
	@echo "  make finops-eval    score deterministic tools and router on release_test"
	@echo "  make finops-train-smoke  tiny QLoRA pipeline check (needs CUDA GPU)"
	@echo "  make safety-self-test  offline Phase-6 contract/data checks"
	@echo "  make safety-test    Phase-6 safety pytest suite (offline)"
	@echo "  make safety-data    regenerate the teacher-labelled safety splits"
	@echo "  make safety-offline-eval  structure checks on the held-out release split"
	@echo "  make safety-train-smoke   tiny Phase-6 QLoRA pipeline check (needs CUDA GPU)"
	@echo "  make safety-eval    score a Phase-6 adapter on release_test (limit 40)"
	@echo "  make safety-wrapper-replay  units/guardrails over adapter predictions (no GPU)"
	@echo "interpreter: $(PY)"

test:
	$(PY) -m pytest trust_fin_extra_phase/tests -q

test-verbose:
	$(PY) -m pytest trust_fin_extra_phase/tests -q -rx

hashes:
	$(PY) trust_fin_extra_phase/tools/record_frozen_hashes.py

verify-hashes:
	$(PY) trust_fin_extra_phase/tools/record_frozen_hashes.py --check

verify-phase4:
	python3 trust_fin_extra_phase/tools/phase4_shard.py verify

docker-test:
	docker build -t trustfin-test . && docker run --rm trustfin-test

finops-self-test:
	$(PY) -m trustfin_finops.cli --self-test

finops-test:
	$(PY) -m pytest trustfin_finops/tests -q

finops-data:
	$(PY) -m trustfin_finops.cli --generate-data --force

finops-eval:
	$(PY) -m trustfin_finops.cli --evaluate

finops-train-smoke:
	$(PY) -m trustfin_finops.train --smoke

finops-eval-adapter:
	$(PY) -m trustfin_finops.cli --evaluate-adapter --limit 20

safety-self-test:
	$(PY) -m trustfin_safety.cli --self-test

safety-test:
	$(PY) -m pytest trustfin_safety/tests -q

safety-data:
	$(PY) -m trustfin_safety.cli --generate-data --force

safety-offline-eval:
	$(PY) -m trustfin_safety.cli --offline-eval

safety-train-smoke:
	$(PY) -m trustfin_safety.train --smoke

safety-eval:
	$(PY) -m trustfin_safety.cli --evaluate-adapter --limit 40

safety-wrapper-replay:
	$(PY) -m trustfin_safety.cli --wrapper-replay

env:
	@echo "interpreter: $(PY)"
	@$(PY) -V
	@$(PY) -c "import pytest, jsonschema; print('pytest', pytest.__version__, '| jsonschema', jsonschema.__version__)" 2>/dev/null || \
		echo "(pytest not installed in this interpreter — pip install -r trust_fin_extra_phase/requirements-test.txt)"
