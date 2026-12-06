"""units.py — canonicalize an executor-verified value to the unit the user asked for.

Phase-4 finding: E5 often computes the right quantity but reports a fraction
where the question asked for a percentage (``0.24`` instead of ``24``).  The
runtime must not display a number in the wrong unit, and it must not silently
"fix" an ambiguous value either.  This module does three things:

  1. infer the unit the *question* asks for (percent, fraction, ratio, scale);
  2. convert only the unambiguous cases (fraction <-> percent);
  3. reject a value that is off by orders of magnitude from the evidence scale.

The result is still a *verified* number: the source value always comes from the
executor.  Conversion is a deterministic, auditable restatement, recorded in
``calculation["unit_conversion"]``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

SCALE_WORDS = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_SCALE_RE = {
    "thousand": r"thousands?",
    "million": r"millions?|mil|mn|mio",
    "billion": r"billions?|bil|bn",
}

_PERCENT_RE = re.compile(r"(?i)\b(?:percent|percentage|%)|percentage\s+points?\b")
_FRACTION_RE = re.compile(r"(?i)\b(?:fraction|decimal|proportion)\b")
_RATIO_RE = re.compile(r"(?i)\b(?:ratio|times|x)\b")


@dataclass(frozen=True)
class UnitResult:
    """Outcome of canonicalizing one verified value."""

    value: float
    unit: str
    converted: bool = False
    reason: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _requested_scale(question: str) -> tuple[str | None, float | None]:
    q = (question or "").lower()
    hits = [u for u in SCALE_WORDS
            if re.search(rf"\bin ({_SCALE_RE[u]})\b", q)]
    if len(hits) == 1:
        return hits[0], SCALE_WORDS[hits[0]]
    return None, None


def _evidence_scales(text: str) -> set[str]:
    t = (text or "").lower()
    return {u for u in SCALE_WORDS
            if re.search(rf"\b{_SCALE_RE[u]}\b", t)}


def _evidence_magnitudes(text: str, requested_mult: float) -> list[float]:
    """Evidence quantities restated in the requested scale (e.g. billions)."""
    vals: list[float] = []
    for unit, mult in SCALE_WORDS.items():
        for m in re.finditer(
                rf"([-+]?\d[\d,]*(?:\.\d+)?)\s*{_SCALE_RE[unit]}\b", text or "", re.I):
            try:
                v = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            vals.append(abs(v) * mult / requested_mult)
    return vals


def canonicalize(
    value: float | int | str,
    question: str,
    *,
    evidence: str | None = None,
) -> UnitResult:
    """Restate ``value`` in the unit requested by ``question``.

    Only unambiguous conversions are applied.  Ambiguity (for example a bare
    ``1`` when a percentage is requested) is left untouched and flagged in
    ``reason`` so the caller can decide whether to answer or abstain.

    A scale mismatch against ``evidence`` is an ``error``: the caller must
    abstain rather than guess whether the model already converted.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return UnitResult(value=float("nan"), unit="unknown",
                          error="verified result is not numeric")
    if not math.isfinite(f):
        return UnitResult(value=f, unit="unknown",
                          error="verified result is not finite")

    q = question or ""
    asks_percent = bool(_PERCENT_RE.search(q))
    asks_fraction = bool(_FRACTION_RE.search(q)) and not asks_percent
    asks_ratio = bool(_RATIO_RE.search(q)) and not asks_percent and not asks_fraction

    if asks_percent:
        # A true fraction is strictly inside (-1, 1).  1.0 is ambiguous
        # (100% or 1%), so it is never silently multiplied.
        if 0 < abs(f) < 1.0:
            return UnitResult(
                value=f * 100.0, unit="percent", converted=True,
                reason=f"fraction {f:g} restated as {f * 100.0:g} percentage points")
        if abs(f) == 1.0:
            return UnitResult(
                value=f, unit="percent",
                reason="value 1 is ambiguous between 1% and 100%; left unchanged")
        return UnitResult(value=f, unit="percent")

    if asks_fraction:
        if 1.0 < abs(f) <= 100.0:
            return UnitResult(
                value=f / 100.0, unit="fraction", converted=True,
                reason=f"percentage {f:g} restated as fraction {f / 100.0:g}")
        return UnitResult(value=f, unit="fraction")

    if asks_ratio:
        return UnitResult(value=f, unit="ratio")

    # Currency / magnitude scale.  Only reject; never guess a multiplier.
    scale, mult = _requested_scale(q)
    if scale is not None and evidence:
        ev_scales = _evidence_scales(evidence)
        if ev_scales and ev_scales - {scale}:
            mags = _evidence_magnitudes(evidence, mult)
            if mags:
                top = max(mags)
                if top > 0 and (abs(f) >= top * 1e3 or abs(f) <= top * 1e-3):
                    return UnitResult(
                        value=f, unit=scale,
                        error=(f"value {f:g} is off by orders of magnitude from the "
                               f"evidence scale in {scale}s"))

    return UnitResult(value=f, unit=scale or "number")
