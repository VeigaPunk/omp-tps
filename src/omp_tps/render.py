"""Markdown and JSON rendering for benchmark results."""

import statistics
from dataclasses import dataclass, field
from typing import Any

from .metrics import (
    E2E_TOKENS,
    INFLATED_RATIO,
    MAX_CONSECUTIVE_STALLS,
    PROBE_TIMEOUT,
    PROBES,
    Outcome,
    ProbeRecord,
    Sample,
)
from .probe import Measurement, Served, ServedSample
from .scope import Model

_FIELD_LABELS = {
    "endpoint": "endpoint",
    "wire_model": "wire model",
    "reported_model": "reported model",
    "system_fingerprint": "system fingerprint",
    "effort": "wire effort",
    "reasoning_tokens": "reasoning tokens",
}


@dataclass
class Row:
    key: str
    model: Model
    effort: str
    outcome: Outcome
    served: Served
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_measurement(cls, key: str, model: Model, measurement: Measurement) -> "Row":
        return cls(key, model, measurement.effort, measurement.outcome, measurement.served)


def format_ctx(model: Model) -> str:
    ctx = model.get("contextWindow")
    if type(ctx) is not int or ctx <= 0:
        return "—"
    if ctx >= 1_000_000:
        return f"{ctx / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    if ctx >= 1_000:
        return f"{ctx / 1_000:.0f}K"
    return str(ctx)


def median(values: list[float]) -> str:
    return f"{statistics.median(values):.2f}" if values else "—"


def _median_number(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def cells(outcome: Outcome) -> list[str]:
    samples = outcome.samples
    return [
        median([sample.ttft for sample in samples]),
        median([sample.tps for sample in samples]),
        median([sample.decode for sample in samples if sample.decode is not None]),
        *(median([sample.e2e[index] for sample in samples]) for index in range(len(E2E_TOKENS))),
    ]


def status(outcome: Outcome, probes: int = PROBES) -> str:
    flags = [name for name, count in (("buffered", outcome.buffered), ("inflated", outcome.inflated)) if count]
    return f"{outcome.valid}/{probes}" + (f" {', '.join(flags)}" if flags else "")


def note(key: str, outcome: Outcome, probes: int = PROBES) -> str | None:
    if outcome.valid == probes and not outcome.buffered and not outcome.inflated:
        return None
    causes = [
        (outcome.failed, "failed"),
        (outcome.stalled, f"stalled (no result within {PROBE_TIMEOUT} s, abandoned)"),
        (outcome.not_run, f"not run after {MAX_CONSECUTIVE_STALLS} consecutive stalls"),
        (outcome.buffered, "buffered (nothing streamed: TTFT is the whole response, E2E uses TPS)"),
        (
            outcome.inflated,
            (
                f"inflated (decode rate at least {INFLATED_RATIO:g}× TPS, likely hidden reasoning: "
                "decode rate not used, E2E uses TPS)"
            ),
        ),
        (outcome.invalid, f"invalid ({outcome.invalid_reason})"),
        (outcome.missing, "missing"),
    ]
    text = f"- `{key}`: {outcome.valid}/{probes} valid; " + ", ".join(
        f"{count} {what}" for count, what in causes if count
    )
    return text + (f"; first error: {outcome.error}" if outcome.error else "")


def run_line(metadata: dict[str, Any]) -> str:
    return (
        f"Run: {metadata['timestamp']} | omp: {metadata['ompVersion']} | "
        f"Probes per model: {metadata['probes']} | Max output tokens: {metadata['maxTokens']}"
    )


def throughput_header() -> str:
    e2e = " | ".join(f"E2E {count} toks (s, est.)" for count in E2E_TOKENS)
    return (
        f"| Model | Ctx | Reasoning | TTFT (s) | TPS | Decode TPS | {e2e} | OK |\n"
        "|---|---|---" + "|---:" * (4 + len(E2E_TOKENS)) + "|"
    )


def throughput_row(row: Row, probes: int = PROBES) -> str:
    return (
        f"| `{row.key}` | {format_ctx(row.model)} | {row.effort} | {' | '.join(cells(row.outcome))} | "
        f"{status(row.outcome, probes)} |"
    )


def _text(value: object) -> str:
    if value is None or value == "" or value == []:
        return "—"
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(item) for item in value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _served_value(served: Served, name: str) -> str:
    if name in served.disagreements():
        return "varies"
    captured = served.available
    if not captured:
        return "—"
    value = served.common(name)
    if name == "effort" and value is None:
        return "not sent"
    if name == "reasoning_tokens" and value is not None:
        return "yes" if value else "no"
    return _text(value)


def served_notes(row: Row) -> list[str]:
    served = row.served
    if not served.enabled:
        return []
    notes = []
    if served.capture_unavailable:
        notes.append(f"- `{row.key}`: served capture was unavailable for one or more probes; missing cells show —")
    if served.model_mismatch:
        notes.append(f"- `{row.key}`: reported model differs from the requested wire model")
    disagreements = served.disagreements()
    if disagreements:
        fields = ", ".join(_FIELD_LABELS[name] for name in disagreements)
        notes.append(f"- `{row.key}`: probes disagree on {fields}")
    return notes


def served_table(rows: list[Row]) -> str:
    lines = [
        (
            "| Model | Disclosed name | Ctx | Max tokens | Thinking | Input | Endpoint | Wire model | "
            "Reported model | System fingerprint | Wire effort | Reasoning tokens | Output tokens (median) | Flags |"
        ),
        "|---|---|---:|---:|---|---|---|---|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        served = row.served
        flags = []
        if served.model_mismatch:
            flags.append("model mismatch")
        if served.disagreements():
            flags.append("probe disagreement")
        if served.capture_unavailable:
            flags.append("capture unavailable")
        output = served.output_tokens
        values = [
            f"`{row.key}`",
            _text(row.model.get("name")),
            format_ctx(row.model),
            _text(row.model.get("maxTokens")),
            _text(row.model.get("thinking")),
            _text(row.model.get("input")),
            *(_served_value(served, name) for name in _FIELD_LABELS),
            _text(output),
            ", ".join(flags) or "—",
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _sample_json(sample: Sample | None) -> dict[str, Any]:
    return {
        "ttftSeconds": sample.ttft if sample else None,
        "tps": sample.tps if sample else None,
        "decodeTps": sample.decode if sample else None,
        "e2eSeconds": (
            {str(count): sample.e2e[index] for index, count in enumerate(E2E_TOKENS)} if sample else None
        ),
    }


def _served_sample_json(sample: ServedSample | None) -> dict[str, Any] | None:
    if sample is None:
        return None
    return {
        "available": sample.available,
        "endpoint": sample.endpoint,
        "wireModel": sample.wire_model,
        "reportedModel": sample.reported_model,
        "systemFingerprint": sample.system_fingerprint,
        "effort": sample.effort,
        "effortSent": sample.available and sample.effort is not None if sample.available else None,
        "reasoningTokens": sample.reasoning_tokens,
        "outputTokens": sample.output_tokens,
    }


def _records(outcome: Outcome) -> list[ProbeRecord]:
    return (
        outcome.records
        + [ProbeRecord("not_run") for _ in range(outcome.not_run)]
        + [ProbeRecord("missing") for _ in range(outcome.missing)]
    )


def _served_json(served: Served) -> dict[str, Any] | None:
    if not served.enabled:
        return None
    disagreements = served.disagreements()
    captured = served.available
    effort_sent = None
    if captured and "effort" not in disagreements:
        effort_sent = served.common("effort") is not None
    return {
        "endpoint": served.common("endpoint"),
        "wireModel": served.common("wire_model"),
        "reportedModel": served.common("reported_model"),
        "systemFingerprint": served.common("system_fingerprint"),
        "effort": served.common("effort"),
        "effortSent": effort_sent,
        "reasoningTokens": served.common("reasoning_tokens"),
        "outputTokens": served.output_tokens,
        "capturedProbes": len(captured),
        "captureUnavailable": served.capture_unavailable,
        "modelMismatch": served.model_mismatch,
        "probeDisagreement": bool(disagreements),
        "disagreements": [_FIELD_LABELS[name] for name in disagreements],
    }


def json_document(metadata: dict[str, Any], rows: list[Row], notes: list[str]) -> dict[str, Any]:
    models = []
    for row in rows:
        records = _records(row.outcome)
        samples = []
        for index, record in enumerate(records):
            served_sample = row.served.samples[index] if index < len(row.served.samples) else None
            samples.append(
                {
                    "probe": index + 1,
                    "status": record.status,
                    **_sample_json(record.sample),
                    "outputTokens": record.output_tokens,
                    "error": record.error or None,
                    "problem": record.reason or None,
                    "served": _served_sample_json(served_sample) if row.served.enabled else None,
                }
            )
        valid = row.outcome.samples
        models.append(
            {
                "selector": row.key,
                "disclosed": {
                    "name": row.model.get("name"),
                    "contextWindow": row.model.get("contextWindow"),
                    "maxTokens": row.model.get("maxTokens"),
                    "thinking": row.model.get("thinking"),
                    "input": row.model.get("input"),
                },
                "effort": row.effort,
                "valid": row.outcome.valid,
                "status": status(row.outcome, metadata["probes"]),
                "medians": {
                    "ttftSeconds": _median_number([sample.ttft for sample in valid]),
                    "tps": _median_number([sample.tps for sample in valid]),
                    "decodeTps": _median_number(
                        [sample.decode for sample in valid if sample.decode is not None]
                    ),
                    "e2eSeconds": {
                        str(count): _median_number([sample.e2e[index] for sample in valid])
                        for index, count in enumerate(E2E_TOKENS)
                    },
                },
                "served": _served_json(row.served),
                "samples": samples,
                "notes": row.notes,
            }
        )
    return {"schemaVersion": 1, "run": metadata, "models": models, "notes": notes}
