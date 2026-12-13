"""Offline tests for omp-tps: no network, no `omp` process."""

import argparse
import importlib.util
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("omp_tps", ROOT / "src" / "omp_tps" / "__init__.py")
omp_tps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(omp_tps)

PROBES = omp_tps.PROBES


def model(selector, *, name=None, ctx=200_000, thinking=("low", "high"), kind="chat"):
    provider, _, ident = selector.partition("/")
    return {"provider": provider, "kind": kind, "id": ident, "selector": selector, "name": name or ident,
            "contextWindow": ctx, "reasoning": bool(thinking), "thinking": list(thinking) if thinking else None}


# R06 fixture: ids may contain "/", duplicate bare ids exist on two providers.
MATCH_CATALOG = {m["selector"]: m for m in map(model, [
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
])}


def streamed(ttft=1000.0, duration=17_000.0, output=800):
    """A streamed probe: decode window = duration - ttft."""
    return {"ok": True, "ttftMs": ttft, "durationMs": duration, "outputTokens": output,
            "tokensPerSecond": output * 1000 / duration, "generationTps": output * 1000 / (duration - ttft)}


def buffered(duration=20_000.0, output=800):
    """omp 19.6.0 with no streamed token: ttftMs = durationMs, generationTps = 0."""
    return {"ok": True, "ttftMs": duration, "durationMs": duration, "outputTokens": output,
            "tokensPerSecond": output * 1000 / duration, "generationTps": 0}


def failed(error="HTTP 529 overloaded"):
    return {"ok": False, "challenge": "chat", "error": error}


def bench_payload(key, runs, thinking="high", resolved=None):
    return {"models": [{"selector": key, "model": resolved or key, "thinking": thinking, "results": runs}],
            "failures": sum(not r.get("ok") for r in runs)}


def probes(key, runs, **report):
    """One `omp bench --runs 1` answer per probe; exceptions are raised by that call."""
    return [run if isinstance(run, BaseException) else bench_payload(key, [run], **report) for run in runs]


class FakeOmp:
    """Stands in for omp_tps.omp; any unexpected call fails the test."""

    def __init__(self, catalog, scope=(), roles=None, bench=None):
        self.catalog, self.scope, self.roles, self.bench = list(catalog), list(scope), roles, bench or {}
        self.calls = []

    def __call__(self, *args, timeout=60):
        self.calls.append(args)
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
        return [c for c in self.calls if c[0] == "bench"]


def ns(models=(), all_=False, dry_run=True):
    return argparse.Namespace(models=list(models), all=all_, dry_run=dry_run)


class MatchesTest(unittest.TestCase):
    def check(self, pattern, expected):
        self.assertEqual(omp_tps.matches(pattern, MATCH_CATALOG), expected, pattern)

    def test_exact_and_case_insensitive(self):
        self.check("amr/deepseek-v4.1-flash", ["amr/deepseek-v4.1-flash"])
        self.check("AMR/DeepSeek-V4.1-Flash", ["amr/deepseek-v4.1-flash"])
        self.check("moonshotai/Kimi-K3", ["commandcode/moonshotai/Kimi-K3"])
        self.check("commandcode/meta/muse-ember-1.1:free", ["commandcode/meta/muse-ember-1.1:free"])
        self.check("meta/muse-ember-1.1:free", ["commandcode/meta/muse-ember-1.1:free"])

    def test_bare_id_and_substring(self):
        self.check("hy4", ["opencode-go/hy4"])
        self.check("hy4-flas", ["opencode-go/hy4-flash"])

    def test_ambiguity_guard(self):
        self.check("glm-5.4", [])
        self.check("muse-ember-1.1", [])
        self.check("opencode-go/kimi-k2.6", [])
        self.check("amr/deepseek-v4.1-flash:high", [])

    def test_provider_qualified_never_falls_back_to_bare_id(self):
        self.check("opencode-go/kimi-k3", [])
        self.check("amr/hy4", [])
        self.check("opencode-go/hy4-flas", [])
        self.check("amr/muse-ember-1.1-free", [])

    def test_globs(self):
        self.check("**/glm-5.4", ["amr/glm-5.4", "opencode-go/glm-5.4"])
        self.check("commandcode/**", ["commandcode/moonshotai/Kimi-K3", "commandcode/meta/muse-ember-1.1:free"])
        self.check("**", list(MATCH_CATALOG))
        self.check("*-flash", ["amr/deepseek-v4.1-flash", "opencode-go/deepseek-v4.1-flash", "opencode-go/hy4-flash"])
        self.check("amr/deepseek-v4.1-flas?", ["amr/deepseek-v4.1-flash"])
        self.check("opencode-go/*", [k for k in MATCH_CATALOG if k.startswith("opencode-go/")])


class TargetsTest(unittest.TestCase):
    CATALOG = [
        model("p/alpha"),
        model("p/beta", ctx=None),
        model("q/flash-one"),
        model("q/flash-two"),
        model("q/gemini-embedding-2", ctx=None),
        model("q/rr", name="Cohere Rerank 4"),
        model("q/speech", kind="stt"),
    ]

    def run_targets(self, args, scope=(), roles=None, catalog=None):
        fake = FakeOmp(catalog or self.CATALOG, scope, roles)
        err = io.StringIO()
        with mock.patch.object(omp_tps, "omp", fake), redirect_stderr(err):
            selected, catalog = omp_tps.targets(args)
        return selected, catalog, err.getvalue(), fake.calls

    def test_embedding_filter_is_by_name_not_context(self):
        selected, catalog, err, calls = self.run_targets(ns(all_=True))
        self.assertEqual(list(selected), ["p/alpha", "p/beta", "q/flash-one", "q/flash-two"])
        self.assertIn("Skipped 2 embedding/rerank rows: q/gemini-embedding-2, q/rr", err)
        self.assertEqual(calls, [("models",)])
        self.assertEqual(omp_tps.format_ctx(catalog["p/beta"]), "—")

    def test_scope_suffixes(self):
        selected, *_ = self.run_targets(ns(), ["p/alpha:medium", "q/flash-*:high", "p/alpha:low", "p/beta"])
        self.assertEqual(selected, {"p/alpha": "medium", "q/flash-one": "high", "q/flash-two": "high", "p/beta": None})

    def test_auto_and_inherit_are_kept(self):
        selected, *_ = self.run_targets(ns(), ["p/alpha:auto", "p/beta:inherit"])
        self.assertEqual(selected, {"p/alpha": "auto", "p/beta": "inherit"})

    def test_unknown_suffix_and_missing_entry_are_skipped(self):
        selected, _, err, _ = self.run_targets(ns(), ["p/alpha:bogus", "p/gamma"])
        self.assertEqual(selected, {})
        self.assertIn("Skipped scope entry p/alpha:bogus: not in the chat catalog\n", err)
        self.assertIn("Skipped scope entry p/gamma: not in the chat catalog\n", err)
        self.assertIn("Skipped 2 of 2 scope entries: 2 not in the chat catalog, 0 ambiguous\n", err)

    def test_skips_split_missing_from_ambiguous(self):
        selected, _, err, _ = self.run_targets(ns(), ["p/alpha", "flash", "flash:high", "p/gamma", "@none"], {})
        self.assertEqual(selected, {"p/alpha": None})
        self.assertIn("Skipped scope entry flash: ambiguous, matches 2 chat models\n", err)
        self.assertIn("Skipped scope entry flash:high: ambiguous, matches 2 chat models\n", err)
        self.assertIn("Skipped scope entry p/gamma: not in the chat catalog\n", err)
        self.assertIn("Skipped scope entry @none: not in the chat catalog\n", err)
        self.assertTrue(err.endswith("Skipped 4 of 5 scope entries: 2 not in the chat catalog, 2 ambiguous\n"), err)

    def test_no_skip_summary_when_everything_matches(self):
        _, _, err, _ = self.run_targets(ns(), ["p/alpha", "q/flash-*"])
        self.assertNotIn("scope entries", err)

    def test_provider_qualified_entry_is_missing_not_ambiguous(self):
        catalog = list(MATCH_CATALOG.values())
        selected, _, err, _ = self.run_targets(
            ns(), ["opencode-go/kimi-k3", "amr/hy4:high", "opencode-go/glm-5.4"], catalog=catalog)
        self.assertEqual(selected, {"opencode-go/glm-5.4": None})
        self.assertIn("Skipped scope entry opencode-go/kimi-k3: not in the chat catalog\n", err)
        self.assertIn("Skipped scope entry amr/hy4:high: not in the chat catalog\n", err)
        self.assertNotIn("commandcode", err)

    def test_globs_expand_without_uniqueness_guard(self):
        catalog = list(MATCH_CATALOG.values())
        selected, _, err, _ = self.run_targets(ns(), ["**/glm-5.4", "*-flash:high"], catalog=catalog)
        self.assertEqual(selected, {"amr/glm-5.4": None, "opencode-go/glm-5.4": None,
                                    "amr/deepseek-v4.1-flash": "high", "opencode-go/deepseek-v4.1-flash": "high",
                                    "opencode-go/hy4-flash": "high"})
        self.assertNotIn("Skipped scope entry", err)

    def test_empty_scope_selects_all_and_says_so(self):
        selected, _, err, _ = self.run_targets(ns(), [])
        self.assertEqual(list(selected), ["p/alpha", "p/beta", "q/flash-one", "q/flash-two"])
        self.assertIn("enabledModels is empty: using the whole chat catalog (4 models)\n", err)
        _, _, err, _ = self.run_targets(ns(all_=True))
        self.assertNotIn("enabledModels", err)

    def test_roles(self):
        roles = {"fast": "q/flash-one:low", "main": "p/alpha", "broken": None, "num": 42, "many": ["p/alpha"]}
        selected, _, err, calls = self.run_targets(ns(), ["@fast", "pi/main", "@broken", "@num", "@many"], roles)
        self.assertEqual(selected, {"q/flash-one": "low", "p/alpha": None})
        for entry in ("@broken", "@num", "@many"):
            self.assertIn(f"Skipped scope entry {entry}: its modelRoles value is not a selector string", err)
        self.assertIn(("config", "get", "modelRoles"), calls)

    def test_roles_not_a_mapping(self):
        selected, _, err, _ = self.run_targets(ns(), ["@fast", "p/alpha"], None)
        self.assertEqual(selected, {"p/alpha": None})
        self.assertIn("modelRoles is not a mapping", err)

    def test_explicit_models(self):
        selected, *_ = self.run_targets(ns(["p/beta"]))
        self.assertEqual(selected, {"p/beta": None})
        with self.assertRaisesRegex(RuntimeError, "not in OMP chat catalog: q/gemini-embedding-2, zz/nope"):
            self.run_targets(ns(["zz/nope", "q/gemini-embedding-2"]))

    def test_explicit_models_take_effort_suffix(self):
        catalog = [model("p/x"), model("p/x:free"), model("p/y")]
        selected, *_ = self.run_targets(ns(["p/x:free", "p/x:none", "p/y:auto", "p/x:free:max"]), catalog=catalog)
        self.assertEqual(selected, {"p/x:free": None, "p/x": "none", "p/y": "auto"})
        for bad in ("p/x:bogus", "x:high", "y"):
            with self.assertRaisesRegex(RuntimeError, f"not in OMP chat catalog: {bad}$"):
                self.run_targets(ns([bad]), catalog=catalog)


class ReasoningAndCtxTest(unittest.TestCase):
    def test_reasoning(self):
        m = model("p/a")
        self.assertEqual(omp_tps.reasoning(m, None),
                         ("high", "script default: omp models --json discloses no per-model default"))
        self.assertEqual(omp_tps.reasoning(m, "medium"), ("medium", "configured in scope"))
        self.assertEqual(omp_tps.reasoning(m, "none"), ("off", "configured in scope"))
        self.assertEqual(omp_tps.reasoning(m, "auto")[0], "default")
        self.assertEqual(omp_tps.reasoning(m, "inherit")[0], "default")
        self.assertEqual(omp_tps.reasoning(model("p/b", thinking=()), "high"),
                         ("none", "model has no effort control"))

    def test_format_ctx(self):
        cases = {1_000_000: "1M", 1_048_576: "1.05M", 2_000_000: "2M", 200_000: "200K", 131_072: "131K",
                 999: "999", None: "—", 0: "—", -5: "—", 1.5e6: "—", True: "—"}
        for ctx, text in cases.items():
            self.assertEqual(omp_tps.format_ctx({"contextWindow": ctx}), text, ctx)


class MeasureTest(unittest.TestCase):
    def measure(self, runs, effort="high", key="p/m", calls=PROBES, **report):
        """`runs` holds one entry per probe: a result, None for an empty report, or an exception."""
        fake = FakeOmp([], bench={})
        selector = key if effort == "default" else f"{key}:{'off' if effort == 'none' else effort}"
        fake.bench[selector] = [run if isinstance(run, BaseException) else
                                bench_payload(key, [] if run is None else [run], **report) for run in runs]
        with mock.patch.object(omp_tps, "omp", fake):
            result = omp_tps.measure(key, effort)
        self.assertEqual(len(fake.bench_calls()), calls)
        return result

    def test_happy_path(self):
        effort, out = self.measure([streamed() for _ in range(PROBES)])
        self.assertEqual((effort, out.valid, out.failed, out.buffered, out.inflated, out.invalid, out.missing),
                         ("high", 5, 0, 0, 0, 0, 0))
        self.assertIsNone(omp_tps.note("p/m", out))
        self.assertEqual(omp_tps.status(out), "5/5")
        # TTFT 1 s, TPS 800/17 s, decode 800/16 s = 50, E2E = 1 + 800/50 and 1 + 2000/50.
        self.assertEqual(omp_tps.cells(out), ["1.00", "47.06", "50.00", "17.00", "41.00"])

    def test_bench_arguments(self):
        fake = FakeOmp([], bench={"p/m:off": probes("p/m", [streamed()] * PROBES, thinking="off")})
        with mock.patch.object(omp_tps, "omp", wraps=fake) as spy:
            effort, _ = omp_tps.measure("p/m", "none")
        self.assertEqual(effort, "none")
        self.assertEqual(spy.call_count, PROBES)
        for args, kwargs in spy.call_args_list:
            self.assertEqual(args[:2], ("bench", "p/m:off"))
            for flag, value in (("--runs", "1"), ("--par", "1"), ("--profile", "chat"), ("--max-tokens", "2048"),
                                ("--service-tier", "none")):
                self.assertEqual(args[args.index(flag) + 1], value)
            # Above omp's own 900 s stream watchdog, so a stalled request normally comes back as ok:false.
            self.assertEqual(kwargs["timeout"], omp_tps.PROBE_TIMEOUT)
            self.assertGreater(kwargs["timeout"], 900)

    def test_stalled_probe_costs_only_itself(self):
        stall = omp_tps.OmpTimeout("omp bench timed out after 960s")
        _, out = self.measure([streamed(), stall, streamed(), streamed(), streamed()])
        self.assertEqual((out.valid, out.stalled, out.failed, out.missing), (4, 1, 0, 0))
        self.assertEqual(omp_tps.status(out), "4/5")
        self.assertEqual(omp_tps.cells(out), ["1.00", "47.06", "50.00", "17.00", "41.00"])
        self.assertEqual(omp_tps.note("p/m", out),
                         "- `p/m`: 4/5 valid; 1 stalled (no result within 960 s, abandoned); "
                         "first error: omp bench timed out after 960s")

    def test_call_errors_cost_only_their_probe(self):
        _, out = self.measure([RuntimeError("omp bench returned no valid JSON (exit 1)"), streamed(),
                               FileNotFoundError(2, "No such file or directory", "omp"), TypeError("bad"), None])
        self.assertEqual((out.valid, out.failed, out.missing), (1, 3, 1))
        self.assertEqual(out.error, "omp bench returned no valid JSON (exit 1)")

    def test_two_consecutive_stalls_abandon_the_model(self):
        stall = omp_tps.OmpTimeout("omp bench timed out after 960s")
        _, out = self.measure([streamed(), stall, stall, streamed(), streamed()], calls=3)
        self.assertEqual((out.valid, out.stalled, out.not_run, out.missing), (1, 2, 2, 0))
        self.assertEqual(omp_tps.note("p/m", out),
                         "- `p/m`: 1/5 valid; 2 stalled (no result within 960 s, abandoned), "
                         "2 not run after 2 consecutive stalls; first error: omp bench timed out after 960s")
        _, out = self.measure([stall, stall, streamed()], calls=2)
        self.assertEqual((out.valid, out.stalled, out.not_run), (0, 2, 3))

    def test_alternating_stalls_run_every_probe(self):
        stall = omp_tps.OmpTimeout("t")
        _, out = self.measure([stall, streamed(), stall, streamed(), streamed()])
        self.assertEqual((out.valid, out.stalled, out.not_run, out.missing), (3, 2, 0, 0))
        _, out = self.measure([stall, RuntimeError("bad json"), stall, None, stall])
        self.assertEqual((out.stalled, out.failed, out.missing, out.not_run), (3, 1, 1, 0))

    def test_requested_effort_kept_when_no_report(self):
        stall = omp_tps.OmpTimeout("t")
        effort, out = self.measure([stall] * 2, effort="off", calls=2)
        self.assertEqual((effort, out.stalled), ("none", 2))
        effort, _ = self.measure([stall] * 2, effort="low", calls=2)
        self.assertEqual(effort, "low")

    def test_default_effort_sends_bare_selector(self):
        effort, out = self.measure([streamed()] * PROBES, effort="default", thinking=None)
        self.assertEqual((effort, out.valid), ("default", 5))

    def test_clamped_effort_is_reported(self):
        self.assertEqual(self.measure([streamed()] * PROBES, thinking="medium")[0], "medium")

    def test_route_suffix_accepted(self):
        self.assertEqual(self.measure([streamed()] * PROBES, resolved="p/m@eu")[1].valid, 5)

    def test_mismatch_names_resolved_model(self):
        with self.assertRaisesRegex(RuntimeError, "resolved q/other, expected p/m"):
            self.measure([streamed()] * PROBES, resolved="q/other")
        fake = FakeOmp([], bench={"p/m:high": {"models": [], "failures": 0}})
        with mock.patch.object(omp_tps, "omp", fake), self.assertRaisesRegex(RuntimeError, "0 model entries"):
            omp_tps.measure("p/m", "high")

    def test_extra_probes(self):
        fake = FakeOmp([], bench={"p/m:high": [bench_payload("p/m", [streamed(), streamed()])]})
        with mock.patch.object(omp_tps, "omp", fake), self.assertRaisesRegex(RuntimeError, "extra probes"):
            omp_tps.measure("p/m", "high")

    def test_failed_and_ok_mix(self):
        long_error = "boom\n\t " + "x" * 300
        _, out = self.measure([streamed(), failed(long_error), streamed(), failed("second"), streamed()])
        self.assertEqual((out.valid, out.failed), (3, 2))
        self.assertEqual(out.error, ("boom " + "x" * 300)[:200])
        self.assertEqual(omp_tps.status(out), "3/5")
        self.assertEqual(omp_tps.note("p/m", out), f"- `p/m`: 3/5 valid; 2 failed; first error: {out.error}")

    def test_buffered(self):
        _, out = self.measure([buffered()] * PROBES)
        self.assertEqual((out.valid, out.buffered), (5, 5))
        self.assertEqual(omp_tps.status(out), "5/5 buffered")
        # TTFT = whole response 20 s, TPS 40, no decode rate, E2E = N / TPS.
        self.assertEqual(omp_tps.cells(out), ["20.00", "40.00", "—", "20.00", "50.00"])
        self.assertIn("5/5 valid; 5 buffered (nothing streamed", omp_tps.note("p/m", out))

    def test_inflated(self):
        # First visible token at 15 s of 17 s: decode rate 400 vs 47 total.
        _, out = self.measure([streamed(ttft=15_000.0)] + [streamed()] * 4)
        self.assertEqual((out.valid, out.inflated), (5, 1))
        self.assertEqual(omp_tps.status(out), "5/5 inflated")
        self.assertEqual(omp_tps.cells(out)[2], "50.00")
        inflated = [s for s in out.samples if s.decode is None][0]
        self.assertAlmostEqual(inflated.e2e[0], 800 / (800 / 17))
        self.assertIn("1 inflated (decode rate at least 2× TPS", omp_tps.note("p/m", out))

    def test_invalid_values(self):
        bad = [dict(streamed(), ttftMs=0), dict(streamed(), generationTps=None), dict(streamed(), tokensPerSecond=0),
               dict(streamed(), durationMs=float("nan")), dict(streamed(), generationTps=-1)]
        _, out = self.measure(bad)
        self.assertEqual((out.valid, out.invalid), (0, 5))
        self.assertEqual(out.invalid_reason, "ttftMs 0: first token time not measured")
        self.assertEqual(omp_tps.cells(out), ["—"] * 5)
        self.assertEqual(omp_tps.note("p/m", out),
                         "- `p/m`: 0/5 valid; 5 invalid (ttftMs 0: first token time not measured)")

    def test_missing_results_and_cause_order(self):
        _, out = self.measure([failed(""), buffered(), dict(streamed(), ttftMs=True), None, None])
        self.assertEqual((out.valid, out.failed, out.buffered, out.invalid, out.missing), (1, 1, 1, 1, 2))
        note = omp_tps.note("p/m", out)
        order = [note.index(word) for word in ("1 failed", "1 buffered", "1 invalid", "2 missing")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("first error", note)


class OmpTest(unittest.TestCase):
    def run_omp(self, *args, result=None, raises=None, **kwargs):
        with mock.patch.object(omp_tps.subprocess, "run", return_value=result, side_effect=raises) as run:
            try:
                return omp_tps.omp(*args, **kwargs)
            finally:
                self.assertEqual(run.call_args.args[0][0], "omp")
                self.assertEqual(run.call_args.args[0][-1], "--json")

    def done(self, code, stdout, stderr=""):
        return subprocess.CompletedProcess(["omp"], code, stdout, stderr)

    def test_timeout_includes_stderr_tail(self):
        exc = subprocess.TimeoutExpired(["omp"], 960, output=b'{"partial": 1}', stderr=b"warn: slow\nprovider")
        with self.assertRaisesRegex(omp_tps.OmpTimeout, r"^omp bench timed out after 960s: warn: slow provider$"):
            self.run_omp("bench", "p/m", raises=exc, timeout=960)

    def test_bench_nonzero_with_json_is_returned(self):
        self.assertEqual(self.run_omp("bench", "p/m", result=self.done(1, '{"models": [], "failures": 5}')),
                         {"models": [], "failures": 5})

    def test_non_json(self):
        with self.assertRaisesRegex(RuntimeError, r"omp bench returned no valid JSON \(exit 1\): fatal: bad flag"):
            self.run_omp("bench", "p/m", result=self.done(1, "", "fatal:\n bad flag"))
        with self.assertRaisesRegex(RuntimeError, r"no valid JSON \(exit 0\)$"):
            self.run_omp("models", result=self.done(0, "boom"))

    def test_non_dict(self):
        for stdout in ("[]", "null"):
            with self.assertRaisesRegex(TypeError, "unexpected omp models response"):
                self.run_omp("models", result=self.done(0, stdout))

    def test_non_bench_nonzero_exit(self):
        with self.assertRaisesRegex(RuntimeError, r"^omp models exited 2: no config$"):
            self.run_omp("models", result=self.done(2, '{"models": []}', "no config"))
        with self.assertRaisesRegex(RuntimeError, r"^omp models exited 2$"):
            self.run_omp("models", result=self.done(2, '{"models": []}'))

    def test_stderr_tail_is_bounded(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_omp("models", result=self.done(3, "", "a" * 1000 + " end"))
        self.assertTrue(str(ctx.exception).endswith(" end"))
        self.assertLess(len(str(ctx.exception)), 340)


class MainTest(unittest.TestCase):
    CATALOG = [model("p/full"), model("p/part", ctx=1_000_000), model("p/buf", ctx=None),
               model("p/plain", thinking=())]

    def run_main(self, argv, scope=(), bench=None):
        fake = FakeOmp(self.CATALOG, scope, bench=bench)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(omp_tps, "omp", fake), mock.patch.object(sys, "argv", ["omp-tps", *argv]), \
                redirect_stdout(out), redirect_stderr(err):
            try:
                code = omp_tps.main()
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue(), fake

    def test_complete_run_exits_0(self):
        code, out, err, fake = self.run_main(["p/full", "p/plain"], bench={
            "p/full:high": probes("p/full", [streamed()] * PROBES),
            "p/plain:off": probes("p/plain", [streamed()] * PROBES, thinking=None),
        })
        self.assertEqual(code, 0, err)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 5/5 |", out)
        self.assertIn("| `p/plain` | 200K | none | 1.00 |", out)
        self.assertIn("| Model | Ctx | Reasoning | TTFT (s) | TPS | Decode TPS | E2E 800 toks (s, est.) | "
                      "E2E 2000 toks (s, est.) | OK |", out)
        self.assertIn("Effort `high` is this script's own default", out)
        self.assertNotIn("OMP uses", out)
        self.assertNotIn("Notes:", out)

    def test_partial_and_buffered_rows_get_notes_and_exit_1(self):
        code, out, err, _ = self.run_main([], scope=["p/full", "p/part", "p/buf:low"], bench={
            "p/full:high": probes("p/full", [streamed()] * PROBES),
            "p/part:high": probes("p/part", [streamed(), failed("HTTP  529\noverloaded")] + [streamed()] * 3),
            "p/buf:low": probes("p/buf", [buffered()] * PROBES, thinking="low"),
        })
        self.assertEqual(code, 1, err)
        self.assertIn("| `p/part` | 1M | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 4/5 |", out)
        self.assertIn("| `p/buf` | — | low | 20.00 | 40.00 | — | 20.00 | 50.00 | 5/5 buffered |", out)
        notes = out.split("Notes:\n\n", 1)[1].splitlines()
        self.assertEqual(notes[0], "- `p/part`: 4/5 valid; 1 failed; first error: HTTP 529 overloaded")
        self.assertTrue(notes[1].startswith("- `p/buf`: 5/5 valid; 5 buffered"))
        self.assertEqual(len(notes), 2)

    def test_buffered_only_run_exits_0(self):
        code, out, _, _ = self.run_main(["p/buf"], bench={"p/buf:high": probes("p/buf", [buffered()] * 5)})
        self.assertEqual(code, 0)
        self.assertIn("- `p/buf`: 5/5 valid; 5 buffered", out)

    def test_per_row_errors_do_not_stop_the_table(self):
        missing = FileNotFoundError(2, "No such file or directory", "omp")
        code, out, err, fake = self.run_main(["p/full", "p/part:low", "p/buf"], bench={
            "p/full:high": [missing] * PROBES,
            "p/part:low": probes("p/part", [streamed()] * PROBES, thinking="low"),
            "p/buf:high": [bench_payload("p/buf", [streamed()], resolved="q/other")],
        })
        self.assertEqual(code, 1)
        self.assertIn("| `p/full` | 200K | high | — | — | — | — | — | 0/5 |", out)
        self.assertIn("- `p/full`: 0/5 valid; 5 failed; first error: [Errno 2] No such file or directory: 'omp'", out)
        self.assertIn("| `p/part` | 1M | low | 1.00 |", out)
        self.assertIn("- `p/buf`: 0/5 valid; 5 missing; first error: bench report resolved q/other, expected p/buf", out)
        self.assertIn("p/buf: bench report resolved q/other, expected p/buf", err)
        self.assertEqual(len(fake.bench_calls()), 2 * PROBES + 1)

    def test_stalled_probe_through_subprocess_keeps_the_row(self):
        """subprocess.run stubbed: the second probe hits the outer timeout, the other four answer."""
        catalog = json.dumps({"models": [model("p/full")]})
        answers = iter([json.dumps(bench_payload("p/full", [streamed()])) if i != 1 else None for i in range(5)])

        def run(cmd, timeout, **kwargs):
            if cmd[1] == "models":
                return subprocess.CompletedProcess(cmd, 0, catalog, "")
            self.assertEqual(cmd[1:3], ["bench", "p/full:high"])
            answer = next(answers)
            if answer is None:
                raise subprocess.TimeoutExpired(cmd, timeout, output=b"", stderr=b"")
            return subprocess.CompletedProcess(cmd, 0, answer, "")

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(omp_tps.subprocess, "run", side_effect=run) as stub, \
                mock.patch.object(sys, "argv", ["omp-tps", "p/full"]), redirect_stdout(out), redirect_stderr(err):
            code = omp_tps.main()
        self.assertEqual(code, 1)
        self.assertEqual(stub.call_count, 1 + PROBES)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 4/5 |", out.getvalue())
        self.assertIn("- `p/full`: 4/5 valid; 1 stalled (no result within 960 s, abandoned); "
                      "first error: omp bench timed out after 960s", out.getvalue())

    def test_keyboard_interrupt_prints_rows_and_notes(self):
        code, out, err, fake = self.run_main(["p/full", "p/part", "p/buf"], bench={
            "p/full:high": probes("p/full", [streamed(), failed("overloaded")] + [streamed()] * 3),
            "p/part:high": probes("p/part", [streamed(), KeyboardInterrupt()]),
        })
        self.assertEqual(code, 130)
        self.assertIn("| `p/full` | 200K | high |", out)
        self.assertNotIn("| `p/part`", out)
        notes = out.split("Notes:\n\n", 1)[1].splitlines()
        self.assertEqual(notes, ["- `p/full`: 4/5 valid; 1 failed; first error: overloaded",
                                 "- `p/part`: interrupted, not measured; 1 later model not run"])
        self.assertIn("Effort `high` is this script's own default", out)
        self.assertIn("Interrupted: 1 of 3 models measured; p/part abandoned", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(len(fake.bench_calls()), PROBES + 2)

    def test_dry_run_calls_no_bench(self):
        code, out, err, fake = self.run_main(["--dry-run"], scope=["p/full:auto", "p/plain"])
        self.assertEqual(code, 0)
        self.assertEqual(fake.bench_calls(), [])
        lines = out.splitlines()
        self.assertEqual(lines[0].split("\t")[:3], ["p/full", "200K", "default"])
        self.assertEqual(lines[1], "p/plain\t200K\tnone\tmodel has no effort control")
        self.assertIn("2 models × 5 probes = 10 requests planned", err)

    def test_usage_errors_exit_2_without_bench(self):
        for argv in (["--all", "p/full"], ["p/missing"]):
            code, _, err, fake = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertEqual(fake.bench_calls(), [])
        code, _, err, _ = self.run_main([], scope=["nothing/here"])
        self.assertEqual(code, 2)
        self.assertIn("no available chat models matched", err)

    def test_catalog_failure_exits_2(self):
        def broken(*args, timeout=60):
            raise RuntimeError("omp models timed out after 60s")

        err = io.StringIO()
        with mock.patch.object(omp_tps, "omp", broken), mock.patch.object(sys, "argv", ["omp-tps"]), \
                redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            omp_tps.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("omp models timed out after 60s", err.getvalue())


if __name__ == "__main__":
    unittest.main()
