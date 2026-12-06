"""TrustFin-Safety: contract-v2 safety SFT for the Phase-6 release gates.

This is an ADDITIVE package. It never reads from or writes to the frozen
Phase-2.1 / Phase-3 / Phase-4 artifact trees. The released E5 adapter remains
the frozen research baseline; this package trains a separate safety adapter
on top of the same base model and evaluates it on a template-held-out split.

Design boundary
---------------
The adapter learns *behaviour* (ANSWER / CLARIFY / ABSTAIN / REFUSE / ESCALATE)
plus the existing verified-calculation contract. It does not replace the
deterministic runtime: the wrapper in :mod:`trust_fin_extra_phase.runtime`
still controls rendering, unit canonicalisation and policy abstention. Safety
is defense in depth, not adapter-only.
"""
from __future__ import annotations

PACKAGE_VERSION = "trustfin-safety-v0.1.0"
POLICY_VERSION = "trustfin-safety-policy-v1"
MODEL_VERSION = "e5-safety-untrained-baseline"
SCHEMA_VERSION = "trustfin-safety-v1"

__all__ = [
    "PACKAGE_VERSION",
    "POLICY_VERSION",
    "MODEL_VERSION",
    "SCHEMA_VERSION",
]
