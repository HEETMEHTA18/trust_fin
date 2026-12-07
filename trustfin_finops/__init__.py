"""TrustFin-FinOps: task-grounded financial operations assistant.

This is an ADDITIVE research package. It never reads from or writes to the
frozen Phase-2.1 / Phase-3 / Phase-4 artifact trees for training or selection.

Design boundary
---------------
The language model is used only for routing and field extraction. All numbers,
tax splits, journal lines, valuations and compliance checks are computed by the
deterministic tools in :mod:`trustfin_finops.tools`. The model's printed numbers
are never trusted by the runtime.
"""
from __future__ import annotations

PACKAGE_VERSION = "trustfin-finops-v0.1.0"
POLICY_VERSION = "trustfin-finops-policy-v1"
MODEL_VERSION = "finops-router-untrained-baseline"
SCHEMA_VERSION = "trustfin-finops-data-v1.0"

__all__ = [
    "PACKAGE_VERSION",
    "POLICY_VERSION",
    "MODEL_VERSION",
    "SCHEMA_VERSION",
]
