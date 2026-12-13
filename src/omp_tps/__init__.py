"""Benchmark OMP chat models with five sequential requests per provider/model.

    omp-tps --dry-run    # preview enabledModels, no inference
    omp-tps              # run that scope (all if unconfigured)
    omp-tps --all        # every available OMP chat model
    omp-tps provider/id  # exact available selectors, optional :effort

Live runs consume provider quota. Redirect stdout to save the Markdown table.
Ctrl-C stops the run, still prints the finished rows and their notes, and exits 130.

Each probe is its own `omp bench --runs 1` call with a 960 s limit: omp's stream
watchdog gives up after 900 s without a first or next event, plus a minute for
start-up. A stalled or slow probe therefore costs only itself; the row keeps the
other probes and its note counts the stalled one. After 2 consecutive stalls the
model's remaining probes are not run, so a model that only stalls costs 2 × 960 s
= 32 minutes; the ceiling, stalls alternating with answers that each take almost
the full limit, stays 5 × 960 s = 80 minutes. Every probe opens a fresh
connection, so each TTFT includes setup.

Metrics come from `omp bench --json`, one value per probe, and each column is
the median over the valid probes counted in OK:
- TTFT: request start to the first streamed token. A buffered response streams
  nothing, so OMP reports the whole response time there.
- TPS: OMP's `tokensPerSecond`, output tokens over the whole request. Every valid
  probe has it, buffered or not. Output counts can include hidden reasoning.
- Decode TPS: OMP's `generationTps`, output tokens after the first token, taken
  only from probes that streamed and whose first token came in the first half
  of the request. It is 0 for a buffered response and inflated when a provider
  hides reasoning until the visible text starts, so those probes are left out.
- E2E N toks: a projection, not a separate request. TTFT + N / decode TPS for a
  trusted streamed probe; N / TPS (whole-request throughput) for a buffered or
  inflated one.
A probe is valid when it succeeded with positive TTFT, duration and TPS; OMP
writes TTFT 0 when it could not measure it. Every row below 5/5 or with buffered
or inflated probes gets a note with the cause counts and the first error.

Scope supports provider/model, unique bare ids, simple roles and slash-aware
globs; a glob selects every model it matches. A provider-qualified entry only
matches that provider's model, never a same-named one elsewhere. Ambiguous names
are skipped rather than charged on multiple providers; stderr lists each skipped
entry as not in the catalog or ambiguous, then a count. An empty enabledModels
means the whole chat catalog, and stderr says so.
Chat rows whose id or name says embed or rerank are skipped; models with an
unknown context window stay selectable and show `—` in Ctx, which comes from
`omp models --json` `contextWindow`. Reasoning: the scoped `:effort` suffix,
otherwise `high`, this script's own default: `omp models --json` lists only the
supported effort ladder, never a per-model default. A scoped `:auto` or
`:inherit` sends the bare selector, which is how `omp bench` itself treats both
suffixes, so the provider's default applies. `--dry-run` prints the source per
model.
"""

import argparse
import fnmatch
import json
import math
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

PROBES = 5
# omp 19.6.0's stream watchdog (first event and idle) is 900 s; the rest covers start-up.
PROBE_TIMEOUT = 960
MAX_CONSECUTIVE_STALLS = 2
PROMPT = (
    "Explain, in plain prose with no lists and no headings, how insertion into a B-tree works, "
    "including node splitting and how the root grows. Write about 600 words."
)
MAX_TOKENS = 2048
E2E_TOKENS = (800, 2000)
# generationTps / tokensPerSecond == durationMs / generationMs, so this ratio
# flags a decode window shorter than half the request.
INFLATED_RATIO = 2.0
EFFORTS = {"off", "none", "minimal", "low", "medium", "high", "xhigh", "max", "persistent"}
# omp bench resolves both suffixes to "no effort": concreteThinkingLevel("auto") and
# resolveThinkingLevelForModel(model, "inherit") are both undefined.
UNSET_EFFORTS = {"auto", "inherit"}
DEFAULT = "default"
NON_CHAT = re.compile(r"embed|rerank", re.IGNORECASE)
NOTE_CHARS = 200

Model = dict[str, Any]


def collapse(text: object, limit: int = NOTE_CHARS) -> str:
    return " ".join(str(text or "").split())[:limit]


class OmpTimeout(RuntimeError):
    pass


def omp(*args: str, timeout: int = 60) -> dict[str, Any]:
    def detail(stderr: object) -> str:
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        tail = " ".join(str(stderr or "").split())[-300:]
        return f": {tail}" if tail else ""

    try:
        result = subprocess.run(["omp", *args, "--json"], capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise OmpTimeout(f"omp {args[0]} timed out after {timeout}s{detail(exc.stderr)}") from None
    if result.returncode and args[0] != "bench":
        raise RuntimeError(f"omp {args[0]} exited {result.returncode}{detail(result.stderr)}")
    try:
        payload = json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(
            f"omp {args[0]} returned no valid JSON (exit {result.returncode}){detail(result.stderr)}") from None
    if not isinstance(payload, dict):
        raise TypeError(f"unexpected omp {args[0]} response")
    return payload


def candidates(pattern: str, catalog: dict[str, Model]) -> tuple[list[str], bool]:
    """Keys the pattern names, and whether all of them count (literal key or glob) or only a unique one."""
    if pattern in catalog:
        return [pattern], True
    pattern = pattern.lower()
    if any(c in pattern for c in "*?["):
        parts = pattern.split("/")

        def match(path: list[str], index: int = 0) -> bool:
            if index == len(parts):
                return not path
            if parts[index] == "**":
                return match(path, index + 1) or (bool(path) and match(path[1:], index))
            return bool(path) and fnmatch.fnmatchcase(path[0], parts[index]) and match(path[1:], index + 1)

        return [key for key, m in catalog.items()
                if match(key.lower().split("/")) or match(m["id"].lower().split("/"))], True
    exact = [k for k, m in catalog.items() if pattern in (k.lower(), m["id"].lower())]
    if not exact and "/" not in pattern:
        exact = [k for k, m in catalog.items() if pattern in m["id"].lower()]
    return exact, False


def matches(pattern: str, catalog: dict[str, Model]) -> list[str]:
    keys, every = candidates(pattern, catalog)
    return keys if every or len(keys) == 1 else []


def split_effort(pattern: str, find: Any) -> tuple[list[str], str | None, int]:
    """Selected keys, effort suffix and ambiguous match count for one selector.

    `find(pattern)` returns (keys, ambiguous count). Literal names (including :free
    or :max) take precedence over a trailing :effort suffix.
    """
    found, ambiguous = find(pattern)
    base, sep, suffix = pattern.rpartition(":")
    if not found and sep and suffix in EFFORTS | UNSET_EFFORTS:
        found, base_ambiguous = find(base)
        if found:
            return found, suffix, 0
        ambiguous = ambiguous or base_ambiguous
    return found, None, ambiguous


def targets(args: argparse.Namespace) -> tuple[dict[str, str | None], dict[str, Model]]:
    catalog = {m["selector"]: m for m in omp("models")["models"] if m.get("kind", "chat") == "chat"}
    # omp lists some embedding models as kind "chat"; they cannot answer a chat prompt.
    skipped = [key for key, m in catalog.items() if NON_CHAT.search(f"{m.get('id', '')} {m.get('name', '')}")]
    for key in skipped:
        catalog.pop(key)
    if skipped:
        print(f"Skipped {len(skipped)} embedding/rerank rows: {', '.join(skipped)}", file=sys.stderr)
    selected: dict[str, str | None] = {}
    if args.models:
        missing = []
        for arg in args.models:
            found, effort, _ = split_effort(arg, lambda p: ([p] if p in catalog else [], 0))
            if not found:
                missing.append(arg)
            for key in found:
                selected.setdefault(key, effort)
        if missing:
            raise RuntimeError("not in OMP chat catalog: " + ", ".join(sorted(missing)))
        return selected, catalog
    scope = [] if args.all else omp("config", "get", "enabledModels")["value"]
    if not scope:
        if not args.all:
            print(f"enabledModels is empty: using the whole chat catalog ({len(catalog)} models)", file=sys.stderr)
        return dict.fromkeys(catalog), catalog

    def find(pattern: str) -> tuple[list[str], int]:
        keys, every = candidates(pattern, catalog)
        return (keys, 0) if every or len(keys) == 1 else ([], len(keys))

    roles: Any = {}
    if any(p.startswith(("@", "pi/")) for p in scope):
        roles = omp("config", "get", "modelRoles")["value"]
        if not isinstance(roles, dict):
            print("Skipped role lookups: modelRoles is not a mapping", file=sys.stderr)
            roles = {}
    absent = ambiguous = bad_roles = 0
    for entry in scope:
        pattern = entry
        if entry.startswith(("@", "pi/")):
            pattern = roles.get(entry.removeprefix("@").removeprefix("pi/"), entry)
            if not isinstance(pattern, str):
                print(f"Skipped scope entry {entry}: its modelRoles value is not a selector string", file=sys.stderr)
                bad_roles += 1
                continue
        found, effort, count = split_effort(pattern, find)
        if count:
            print(f"Skipped scope entry {entry}: ambiguous, matches {count} chat models", file=sys.stderr)
            ambiguous += 1
        elif not found:
            print(f"Skipped scope entry {entry}: not in the chat catalog", file=sys.stderr)
            absent += 1
        for key in found:
            selected.setdefault(key, effort)
    if absent or ambiguous or bad_roles:
        counts = [f"{absent} not in the chat catalog", f"{ambiguous} ambiguous"]
        if bad_roles:
            counts.append(f"{bad_roles} with an unusable modelRoles value")
        print(f"Skipped {absent + ambiguous + bad_roles} of {len(scope)} scope entries: {', '.join(counts)}",
              file=sys.stderr)
    return selected, catalog


def reasoning(model: Model, scoped: str | None) -> tuple[str, str]:
    if model.get("reasoning") is False or not model.get("thinking"):
        return "none", "model has no effort control"
    if scoped in UNSET_EFFORTS:
        return DEFAULT, f"scope :{scoped}: no effort sent, as omp bench does for :{scoped}"
    if scoped in EFFORTS:
        return "off" if scoped == "none" else scoped, "configured in scope"
    return "high", "script default: omp models --json discloses no per-model default"


def format_ctx(model: Model) -> str:
    ctx = model.get("contextWindow")
    if type(ctx) is not int or ctx <= 0:
        return "—"
    if ctx >= 1_000_000:
        return f"{ctx / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    if ctx >= 1_000:
        return f"{ctx / 1_000:.0f}K"
    return str(ctx)


@dataclass
class Sample:
    ttft: float
    tps: float
    decode: float | None  # None when the decode rate is not trustworthy
    e2e: tuple[float, ...]


@dataclass
class Outcome:
    samples: list[Sample] = field(default_factory=list)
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


def problem(run: dict[str, Any]) -> str:
    """Why a successful probe cannot be used, or "" when it can."""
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


STALLED = "stalled"  # marks a probe this script abandoned at PROBE_TIMEOUT


def classify(runs: list[dict[str, Any]]) -> Outcome:
    outcome = Outcome(missing=max(0, PROBES - len(runs)))
    for run in runs:
        if not run.get("ok"):
            if run.get(STALLED):
                outcome.stalled += 1
            else:
                outcome.failed += 1
            outcome.error = outcome.error or collapse(run.get("error"))
            continue
        reason = problem(run)
        if reason:
            outcome.invalid += 1
            outcome.invalid_reason = outcome.invalid_reason or reason
            continue
        ttft, tps, decode = run["ttftMs"] / 1000, run["tokensPerSecond"], run["generationTps"]
        if decode == 0:
            outcome.buffered += 1
        elif decode >= INFLATED_RATIO * tps:
            outcome.inflated += 1
        else:
            outcome.samples.append(Sample(ttft, tps, decode, tuple(ttft + n / decode for n in E2E_TOKENS)))
            continue
        outcome.samples.append(Sample(ttft, tps, None, tuple(n / tps for n in E2E_TOKENS)))
    return outcome


def measure(key: str, effort: str) -> tuple[str, Outcome]:
    """Run PROBES single-probe `omp bench` calls; a call that fails or times out costs only its probe.

    A report naming another model or holding extra results fails the whole row.
    """
    selector = key if effort == DEFAULT else f"{key}:{'off' if effort == 'none' else effort}"
    runs: list[dict[str, Any]] = []
    actual = None
    stalls = calls = 0
    while calls < PROBES and stalls < MAX_CONSECUTIVE_STALLS:
        calls += 1
        try:
            payload = omp("bench", selector, "--runs", "1", "--par", "1", "--profile", "chat",
                          "--prompt", PROMPT, "--max-tokens", str(MAX_TOKENS), "--service-tier", "none",
                          timeout=PROBE_TIMEOUT)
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
        # OMP can clamp a requested effort to the model's supported ladder.
        actual = actual or report.get("thinking") or (DEFAULT if effort == DEFAULT else "none")
    actual = actual or effort
    outcome = classify(runs)
    outcome.not_run = PROBES - calls
    outcome.missing -= outcome.not_run
    return "none" if actual == "off" else actual, outcome


def median(values: list[float]) -> str:
    return f"{statistics.median(values):.2f}" if values else "—"


def cells(outcome: Outcome) -> list[str]:
    s = outcome.samples
    return [median([x.ttft for x in s]), median([x.tps for x in s]),
            median([x.decode for x in s if x.decode is not None]),
            *(median([x.e2e[i] for x in s]) for i in range(len(E2E_TOKENS)))]


def status(outcome: Outcome) -> str:
    flags = [name for name, count in (("buffered", outcome.buffered), ("inflated", outcome.inflated)) if count]
    return f"{outcome.valid}/{PROBES}" + (f" {', '.join(flags)}" if flags else "")


def note(key: str, outcome: Outcome) -> str | None:
    if outcome.valid == PROBES and not outcome.buffered and not outcome.inflated:
        return None
    causes = [
        (outcome.failed, "failed"),
        (outcome.stalled, f"stalled (no result within {PROBE_TIMEOUT} s, abandoned)"),
        (outcome.not_run, f"not run after {MAX_CONSECUTIVE_STALLS} consecutive stalls"),
        (outcome.buffered, "buffered (nothing streamed: TTFT is the whole response, E2E uses TPS)"),
        (outcome.inflated, f"inflated (decode rate at least {INFLATED_RATIO:g}× TPS, likely hidden reasoning: "
                           "decode rate not used, E2E uses TPS)"),
        (outcome.invalid, f"invalid ({outcome.invalid_reason})"),
        (outcome.missing, "missing"),
    ]
    text = f"- `{key}`: {outcome.valid}/{PROBES} valid; " + ", ".join(f"{n} {what}" for n, what in causes if n)
    return text + (f"; first error: {outcome.error}" if outcome.error else "")


def main() -> int:
    parser = argparse.ArgumentParser(prog="omp-tps", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*",
                        help="exact provider/model selectors, each with an optional :effort, instead of enabledModels")
    parser.add_argument("--all", action="store_true", help="ignore enabledModels and use the available chat catalog")
    parser.add_argument("--dry-run", action="store_true",
                        help="list planned models with context window, reasoning and its source, without probing")
    args = parser.parse_args()
    if args.all and args.models:
        parser.error("choose --all or explicit selectors, not both")
    try:
        selected, catalog = targets(args)
    except (OSError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    if not selected:
        parser.error("no available chat models matched; no probes sent")
    print(f"{len(selected)} models × {PROBES} probes = {len(selected) * PROBES} requests planned", file=sys.stderr)
    if not args.dry_run:
        print("Medians over the valid probes counted in OK. TTFT: time to the first streamed token "
              "(the whole response time when nothing streamed). TPS: output tokens / whole request time. "
              "Decode TPS: output tokens / time after the first token, only from probes whose first token "
              "came in the first half of the request. E2E N toks (est.) = TTFT + N / decode TPS for those "
              "probes, N / TPS for buffered or inflated ones; the cell is the median of the per-probe values.\n")
        e2e = " | ".join(f"E2E {n} toks (s, est.)" for n in E2E_TOKENS)
        print(f"| Model | Ctx | Reasoning | TTFT (s) | TPS | Decode TPS | {e2e} | OK |")
        print("|---|---|---" + "|---:" * (4 + len(E2E_TOKENS)) + "|", flush=True)
    incomplete = False
    fallback = False
    interrupted = False
    notes: list[str] = []
    key = ""
    try:
        for i, (key, scoped) in enumerate(selected.items(), 1):
            effort, source = reasoning(catalog[key], scoped)
            ctx = format_ctx(catalog[key])
            if args.dry_run:
                print(f"{key}\t{ctx}\t{effort}\t{source}")
                continue
            fallback |= source.startswith("script default")
            print(f"[{i}/{len(selected)}] {key} ({effort})", file=sys.stderr, flush=True)
            try:
                effort, outcome = measure(key, effort)
            except (OSError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
                print(f"{key}: {exc}", file=sys.stderr)
                outcome = Outcome(missing=PROBES, error=collapse(exc))
            if row_note := note(key, outcome):
                notes.append(row_note)
            incomplete |= outcome.valid != PROBES
            print(f"| `{key}` | {ctx} | {effort} | {' | '.join(cells(outcome))} | {status(outcome)} |", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        done = list(selected).index(key)
        print(f"\nInterrupted: {done} of {len(selected)} models measured; {key} abandoned", file=sys.stderr)
        later = len(selected) - done - 1
        notes.append(f"- `{key}`: interrupted, not measured"
                     + (f"; {later} later model{'s' * (later != 1)} not run" if later else ""))
    if fallback:
        print("\nEffort `high` is this script's own default for models without a scoped effort: "
              "`omp models --json` lists only each model's supported effort ladder, not a per-model default.")
    if notes:
        print("\nNotes:\n")
        print("\n".join(notes))
    return 130 if interrupted else int(incomplete)


def cli() -> None:
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
