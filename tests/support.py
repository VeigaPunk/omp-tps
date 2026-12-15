"""Shared offline fixtures: no network and no real ``omp`` process."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def model(selector, *, name=None, ctx=200_000, thinking=("low", "high"), kind="chat"):
    provider, _, ident = selector.partition("/")
    return {
        "provider": provider,
        "kind": kind,
        "id": ident,
        "selector": selector,
        "name": name or ident,
        "contextWindow": ctx,
        "maxTokens": 8192,
        "input": ["text"],
        "reasoning": bool(thinking),
        "thinking": list(thinking) if thinking else None,
    }


# IDs may contain "/", and duplicate bare IDs may exist on two providers.
MATCH_CATALOG = {
    item["selector"]: item
    for item in map(
        model,
        [
            "amr/deepseek-v4.1-flash",
            "opencode-go/deepseek-v4.1-flash",
            "commandcode/moonshotai/Kimi-K3",
            "commandcode/meta/muse-ember-1.1:free",
            "opencode-go/muse-ember-1.1-free",
            "amr/glm-5.4",
            "opencode-go/glm-5.4",
            "opencode-go/hy4",
            "opencode-go/hy4-flash",
            "mistral/deepseek-v4-1-flash-1017",
        ],
    )
}


def streamed(ttft=1000.0, duration=17_000.0, output=800):
    """A streamed probe: decode window = duration - TTFT."""
    return {
        "ok": True,
        "ttftMs": ttft,
        "durationMs": duration,
        "outputTokens": output,
        "tokensPerSecond": output * 1000 / duration,
        "generationTps": output * 1000 / (duration - ttft),
    }


def buffered(duration=20_000.0, output=800):
    """No streamed token: TTFT equals duration and generationTps is zero."""
    return {
        "ok": True,
        "ttftMs": duration,
        "durationMs": duration,
        "outputTokens": output,
        "tokensPerSecond": output * 1000 / duration,
        "generationTps": 0,
    }


def failed(error="HTTP 529 overloaded"):
    return {"ok": False, "challenge": "chat", "error": error}


def bench_payload(key, runs, thinking="high", resolved=None):
    return {
        "models": [
            {"selector": key, "model": resolved or key, "thinking": thinking, "results": runs},
        ],
        "failures": sum(not run.get("ok") for run in runs),
    }


def probes(key, runs, **report):
    """One ``omp bench --runs 1`` answer per probe; exceptions are raised by that call."""
    return [
        run if isinstance(run, BaseException) else bench_payload(key, [run], **report)
        for run in runs
    ]


class FakeOmp:
    """Stand-in for the OMP wrapper; any unexpected command fails the test."""

    def __init__(self, catalog, scope=(), roles=None, bench=None):
        self.catalog, self.scope, self.roles, self.bench = list(catalog), list(scope), roles, bench or {}
        self.calls = []
        self.kwargs = []

    def __call__(self, *args, timeout=60, **kwargs):
        self.calls.append(args)
        self.kwargs.append({"timeout": timeout, **kwargs})
        if args == ("models",):
            return {"models": self.catalog}
        if args == ("config", "get", "enabledModels"):
            return {"value": self.scope}
        if args == ("config", "get", "modelRoles"):
            return {"value": self.roles}
        if args[0] == "bench":
            outcome = self.bench[args[1]]
            if isinstance(outcome, list):
                outcome = outcome.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        raise AssertionError(f"unexpected omp call {args}")

    def bench_calls(self):
        return [call for call in self.calls if call[0] == "bench"]


def ns(models=(), all_=False, dry_run=True):
    return argparse.Namespace(models=list(models), all=all_, dry_run=dry_run)
