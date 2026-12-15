"""Validation and classification of individual benchmark probes."""

import math
from dataclasses import dataclass, field
from typing import Any

from .ompcli import collapse

PROBES = 5
# omp 19.6.0's stream watchdog is 900 s; the remainder covers start-up.
PROBE_TIMEOUT = 960
MAX_CONSECUTIVE_STALLS = 2
E2E_TOKENS = (800, 2000)
# generationTps / tokensPerSecond == durationMs / generationMs.
INFLATED_RATIO = 2.0
STALLED = "stalled"


@dataclass
class Sample:
    ttft: float
    tps: float
    decode: float | None  # None when the decode rate is not trustworthy
    e2e: tuple[float, ...]


@dataclass
class ProbeRecord:
    status: str
    sample: Sample | None = None
    output_tokens: int | None = None
    error: str = ""
    reason: str = ""


@dataclass
class Outcome:
    samples: list[Sample] = field(default_factory=list)
    records: list[ProbeRecord] = field(default_factory=list)
    failed: int = 0
    stalled: int = 0
    buffered: int = 0
    inflated: int = 0
    invalid: int = 0
    missing: int = 0
    not_run: int = 0
    error: str = ""
    invalid_reason: str = ""

    @property
    def valid(self) -> int:
        return len(self.samples)


def number(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def token_count(run: dict[str, Any]) -> int | None:
    value = run.get("outputTokens")
    return value if type(value) is int and value >= 0 else None


def problem(run: dict[str, Any]) -> str:
    """Explain why a successful probe cannot be used, or return an empty string."""
    fields = ("ttftMs", "durationMs", "tokensPerSecond", "generationTps")
    for name in fields:
        if not number(run.get(name)):
            return f"{name} missing or not a finite number"
    if run["ttftMs"] <= 0:
        return "ttftMs 0: first token time not measured"
    if run["durationMs"] <= 0:
        return "durationMs 0: request time not measured"
    if run["tokensPerSecond"] <= 0:
        return "tokensPerSecond 0: no output tokens counted"
    if run["generationTps"] < 0:
        return "negative generationTps"
    return ""


def classify(runs: list[dict[str, Any]], probes: int = PROBES) -> Outcome:
    outcome = Outcome(missing=max(0, probes - len(runs)))
    for run in runs:
        if not run.get("ok"):
            status = STALLED if run.get(STALLED) else "failed"
            if status == STALLED:
                outcome.stalled += 1
            else:
                outcome.failed += 1
            outcome.error = outcome.error or collapse(run.get("error"))
            outcome.records.append(ProbeRecord(status, output_tokens=token_count(run), error=collapse(run.get("error"))))
            continue
        reason = problem(run)
        if reason:
            outcome.invalid += 1
            outcome.invalid_reason = outcome.invalid_reason or reason
            outcome.records.append(ProbeRecord("invalid", output_tokens=token_count(run), reason=reason))
            continue
        ttft, tps, decode = run["ttftMs"] / 1000, run["tokensPerSecond"], run["generationTps"]
        status = "valid"
        if decode == 0:
            outcome.buffered += 1
            status = "buffered"
        elif decode >= INFLATED_RATIO * tps:
            outcome.inflated += 1
            status = "inflated"
        else:
            sample = Sample(ttft, tps, decode, tuple(ttft + count / decode for count in E2E_TOKENS))
            outcome.samples.append(sample)
            outcome.records.append(ProbeRecord(status, sample, token_count(run)))
            continue
        sample = Sample(ttft, tps, None, tuple(count / tps for count in E2E_TOKENS))
        outcome.samples.append(sample)
        outcome.records.append(ProbeRecord(status, sample, token_count(run)))
    return outcome
