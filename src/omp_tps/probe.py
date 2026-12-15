"""Run benchmark probes and capture only the fields served by the endpoint."""

import json
import re
import shutil
import statistics
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .metrics import (
    MAX_CONSECUTIVE_STALLS,
    PROBE_TIMEOUT,
    PROBES,
    STALLED,
    Outcome,
    classify,
    token_count,
)
from .ompcli import OmpTimeout, omp
from .scope import DEFAULT

PROMPT = (
    "Explain, in plain prose with no lists and no headings, how insertion into a B-tree works, "
    "including node splitting and how the root grows. Write about 600 words."
)
MAX_TOKENS = 2048

_MODEL_RE = re.compile(r'"model"\s*:\s*"((?:\\.|[^"\\])*)"')
_FINGERPRINT_RE = re.compile(r'"system_fingerprint"\s*:\s*"((?:\\.|[^"\\])*)"')
_REASONING_RE = re.compile(r'"reasoning_tokens"\s*:\s*(\d+)')
_SERVED_FIELDS = ("endpoint", "wire_model", "reported_model", "system_fingerprint", "effort", "reasoning_tokens")


def endpoint(url: object) -> str | None:
    """Reduce a captured URL to scheme, host (plus port), and path."""
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None
    if not parts.scheme or not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    if port is not None:
        host = f"{host}:{port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _last_string(pattern: re.Pattern[str], text: str) -> str | None:
    matches = list(pattern.finditer(text))
    return json.loads(f'"{matches[-1].group(1)}"') if matches else None


@dataclass
class ServedSample:
    available: bool = False
    endpoint: str | None = None
    wire_model: str | None = None
    reported_model: str | None = None
    system_fingerprint: str | None = None
    effort: str | None = None
    reasoning_tokens: bool | None = None
    output_tokens: int | None = None


@dataclass
class Served:
    enabled: bool = True
    samples: list[ServedSample] = field(default_factory=list)

    @property
    def available(self) -> list[ServedSample]:
        return [sample for sample in self.samples if sample.available]

    @property
    def unavailable(self) -> int:
        return len(self.samples) - len(self.available)

    @property
    def capture_unavailable(self) -> bool:
        return self.enabled and (not self.samples or bool(self.unavailable))

    def disagreements(self) -> list[str]:
        captured = self.available
        return [
            name
            for name in _SERVED_FIELDS
            if len({getattr(sample, name) for sample in captured}) > 1
        ]

    def common(self, name: str) -> Any:
        captured = self.available
        if not captured or name in self.disagreements():
            return None
        return getattr(captured[0], name)

    @property
    def model_mismatch(self) -> bool:
        return any(
            sample.wire_model is not None
            and sample.reported_model is not None
            and sample.reported_model != sample.wire_model
            for sample in self.available
        )

    @property
    def output_tokens(self) -> int | float | None:
        values = [sample.output_tokens for sample in self.available if sample.output_tokens is not None]
        return statistics.median(values) if values else None


@dataclass
class Measurement:
    effort: str
    outcome: Outcome
    served: Served


def capture_sample(directory: Path, output_tokens: int | None = None) -> ServedSample:
    """Parse the allow-listed request/response fields, without retaining either body."""
    try:
        requests = sorted(directory.glob("rr-session-*.json"))
        if not requests:
            return ServedSample()
        request_path = requests[-1]
        response_path = request_path.with_suffix(".res.log")
        request = json.loads(request_path.read_text(encoding="utf-8"))
        body = request.get("body") if isinstance(request, dict) else None
        if not isinstance(body, dict):
            return ServedSample()
        response = response_path.read_text(encoding="utf-8", errors="replace")
        reported = _last_string(_MODEL_RE, response)
        if reported is None:
            return ServedSample()
        fingerprint = _last_string(_FINGERPRINT_RE, response)
        reasoning_values = [int(value) for value in _REASONING_RE.findall(response)]
        reasoning_tokens = any(value > 0 for value in reasoning_values) if reasoning_values else None
        effort = body.get("reasoning_effort")
        if effort is None and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")
        wire_model = body.get("model")
        return ServedSample(
            available=True,
            endpoint=endpoint(request.get("url")),
            wire_model=wire_model if isinstance(wire_model, str) else None,
            reported_model=reported,
            system_fingerprint=fingerprint,
            effort=effort if isinstance(effort, str) else None,
            reasoning_tokens=reasoning_tokens,
            output_tokens=output_tokens,
        )
    except (OSError, ValueError, TypeError, AttributeError):
        # Parse failures are deliberately generic: captured contents are never surfaced.
        return ServedSample()


@contextmanager
def private_capture(enabled: bool) -> Iterator[Path | None]:
    if not enabled:
        yield None
        return
    directory = Path(tempfile.mkdtemp(prefix="omp-tps-"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def measure(key: str, effort: str, probes: int = PROBES, served: bool = True) -> Measurement:
    """Run sequential single-probe bench calls, isolating failures to their own probe."""
    selector = key if effort == DEFAULT else f"{key}:{'off' if effort == 'none' else effort}"
    runs: list[dict[str, Any]] = []
    captures = Served(enabled=served)
    actual = None
    stalls = calls = 0
    while calls < probes and stalls < MAX_CONSECUTIVE_STALLS:
        calls += 1
        output_tokens = None
        with private_capture(served) as directory:
            try:
                try:
                    payload = omp(
                        "bench",
                        selector,
                        "--runs",
                        "1",
                        "--par",
                        "1",
                        "--profile",
                        "chat",
                        "--prompt",
                        PROMPT,
                        "--max-tokens",
                        str(MAX_TOKENS),
                        "--service-tier",
                        "none",
                        timeout=PROBE_TIMEOUT,
                        cwd=directory,
                        capture=served,
                    )
                except OmpTimeout as exc:
                    runs.append({"ok": False, STALLED: True, "error": str(exc)})
                    stalls += 1
                    continue
                except (OSError, RuntimeError, TypeError) as exc:
                    runs.append({"ok": False, "error": str(exc)})
                    stalls = 0
                    continue
                stalls = 0
                reports = payload.get("models") or []
                if len(reports) != 1:
                    raise RuntimeError(f"bench report has {len(reports)} model entries, expected 1")
                report = reports[0]
                resolved = report.get("model") or ""
                if resolved != key and not resolved.startswith(key + "@"):
                    raise RuntimeError(f"bench report resolved {resolved or 'no model'}, expected {key}")
                results = report["results"]
                if len(results) > 1:
                    raise RuntimeError(f"unexpected extra probes: {len(results)} results for 1 run")
                runs.extend(results)
                if results:
                    output_tokens = token_count(results[0])
                # OMP can clamp a requested effort to the model's supported ladder.
                actual = actual or report.get("thinking") or (DEFAULT if effort == DEFAULT else "none")
            finally:
                if served and directory is not None:
                    captures.samples.append(capture_sample(directory, output_tokens))
    actual = actual or effort
    outcome = classify(runs, probes)
    outcome.not_run = probes - calls
    outcome.missing -= outcome.not_run
    return Measurement("none" if actual == "off" else actual, outcome, captures)
