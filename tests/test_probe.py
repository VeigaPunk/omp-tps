"""Offline tests for omp_tps.probe: probing workflow and served capture parsing."""

import json
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import FakeOmp, bench_payload, buffered, failed, probes, streamed
from omp_tps import ompcli, probe
from omp_tps.metrics import PROBES
from omp_tps.ompcli import OmpTimeout
from omp_tps.probe import (
    Measurement,
    Served,
    ServedSample,
    capture_sample,
    endpoint,
    private_capture,
)
from omp_tps.render import cells, note, status

TMP_ROOT = Path("/fast/scratch/omp-tps-public/tmp")
TMP_ROOT.mkdir(parents=True, exist_ok=True)
_REAL_MKDTEMP = tempfile.mkdtemp


def mkdtemp_under_root(prefix=None, suffix=None, dir=None):
    return _REAL_MKDTEMP(prefix=prefix, suffix=suffix, dir=str(TMP_ROOT))


def write_capture(directory, *, request, response, name="rr-session-1.json"):
    (directory / name).write_text(json.dumps(request), encoding="utf-8")
    if response is not None:
        (directory / name).with_suffix(".res.log").write_text(response, encoding="utf-8")


class MeasureTest(unittest.TestCase):
    def measure(self, runs, effort="high", key="p/m", calls=PROBES, **report):
        """`runs` holds one entry per probe: a result, None for an empty report, or an exception."""
        fake = FakeOmp([], bench={})
        selector = key if effort == "default" else f"{key}:{'off' if effort == 'none' else effort}"
        fake.bench[selector] = [
            run
            if isinstance(run, BaseException)
            else bench_payload(key, [] if run is None else [run], **report)
            for run in runs
        ]
        with mock.patch.object(probe, "omp", fake):
            result = probe.measure(key, effort, served=False)
        self.assertIsInstance(result, Measurement)
        self.assertEqual(len(fake.bench_calls()), calls)
        for call in fake.bench_calls():
            self.assertEqual(call[1], selector)
        self.assertFalse(result.served.enabled)
        self.assertEqual(result.served.samples, [])
        return result

    def test_happy_path(self):
        result = self.measure([streamed() for _ in range(PROBES)])
        effort, out = result.effort, result.outcome
        self.assertEqual(
            (effort, out.valid, out.failed, out.buffered, out.inflated, out.invalid, out.missing),
            ("high", 5, 0, 0, 0, 0, 0),
        )
        self.assertIsNone(note("p/m", out))
        self.assertEqual(status(out), "5/5")
        self.assertEqual(cells(out), ["1.00", "47.06", "50.00", "17.00", "41.00"])

    def test_bench_arguments(self):
        fake = FakeOmp([], bench={"p/m:off": probes("p/m", [streamed()] * PROBES, thinking="off")})
        with mock.patch.object(probe, "omp", wraps=fake) as spy:
            result = probe.measure("p/m", "none", served=False)
        self.assertEqual(result.effort, "none")
        self.assertEqual(spy.call_count, PROBES)
        for args, kwargs in spy.call_args_list:
            self.assertEqual(args[:2], ("bench", "p/m:off"))
            for flag, value in (
                ("--runs", "1"),
                ("--par", "1"),
                ("--profile", "chat"),
                ("--max-tokens", "2048"),
                ("--service-tier", "none"),
            ):
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertEqual(args[args.index("--prompt") + 1], probe.PROMPT)
            # Above omp's own 900 s stream watchdog, so a stalled request normally comes back as ok:false.
            self.assertEqual(kwargs["timeout"], probe.PROBE_TIMEOUT)
            self.assertGreater(kwargs["timeout"], 900)
            self.assertIsNone(kwargs["cwd"])
            self.assertIs(kwargs["capture"], False)

    def test_stalled_probe_costs_only_itself(self):
        stall = OmpTimeout("omp bench timed out after 960s")
        result = self.measure([streamed(), stall, streamed(), streamed(), streamed()])
        out = result.outcome
        self.assertEqual((out.valid, out.stalled, out.failed, out.missing), (4, 1, 0, 0))
        self.assertEqual(status(out), "4/5")
        self.assertEqual(cells(out), ["1.00", "47.06", "50.00", "17.00", "41.00"])
        self.assertEqual(
            note("p/m", out),
            "- `p/m`: 4/5 valid; 1 stalled (no result within 960 s, abandoned); "
            "first error: omp bench timed out after 960s",
        )

    def test_call_errors_cost_only_their_probe(self):
        result = self.measure(
            [
                RuntimeError("omp bench returned no valid JSON (exit 1)"),
                streamed(),
                FileNotFoundError(2, "No such file or directory", "omp"),
                TypeError("bad"),
                None,
            ]
        )
        out = result.outcome
        self.assertEqual((out.valid, out.failed, out.missing), (1, 3, 1))
        self.assertEqual(out.error, "omp bench returned no valid JSON (exit 1)")

    def test_two_consecutive_stalls_abandon_the_model(self):
        stall = OmpTimeout("omp bench timed out after 960s")
        result = self.measure([streamed(), stall, stall, streamed(), streamed()], calls=3)
        out = result.outcome
        self.assertEqual((out.valid, out.stalled, out.not_run, out.missing), (1, 2, 2, 0))
        self.assertEqual(
            note("p/m", out),
            "- `p/m`: 1/5 valid; 2 stalled (no result within 960 s, abandoned), "
            "2 not run after 2 consecutive stalls; first error: omp bench timed out after 960s",
        )
        result = self.measure([stall, stall, streamed()], calls=2)
        out = result.outcome
        self.assertEqual((out.valid, out.stalled, out.not_run), (0, 2, 3))

    def test_alternating_stalls_run_every_probe(self):
        stall = OmpTimeout("t")
        result = self.measure([stall, streamed(), stall, streamed(), streamed()])
        out = result.outcome
        self.assertEqual((out.valid, out.stalled, out.not_run, out.missing), (3, 2, 0, 0))
        result = self.measure([stall, RuntimeError("bad json"), stall, None, stall])
        out = result.outcome
        self.assertEqual((out.stalled, out.failed, out.missing, out.not_run), (3, 1, 1, 0))

    def test_requested_effort_kept_when_no_report(self):
        stall = OmpTimeout("t")
        result = self.measure([stall] * 2, effort="off", calls=2)
        self.assertEqual((result.effort, result.outcome.stalled), ("none", 2))
        result = self.measure([stall] * 2, effort="low", calls=2)
        self.assertEqual(result.effort, "low")

    def test_default_effort_sends_bare_selector(self):
        result = self.measure([streamed()] * PROBES, effort="default", thinking=None)
        self.assertEqual((result.effort, result.outcome.valid), ("default", 5))

    def test_clamped_effort_is_reported(self):
        result = self.measure([streamed()] * PROBES, thinking="medium")
        self.assertEqual(result.effort, "medium")

    def test_route_suffix_accepted(self):
        result = self.measure([streamed()] * PROBES, resolved="p/m@eu")
        self.assertEqual(result.outcome.valid, 5)

    def test_mismatch_names_resolved_model(self):
        with self.assertRaisesRegex(RuntimeError, "resolved q/other, expected p/m"):
            self.measure([streamed()] * PROBES, resolved="q/other")
        fake = FakeOmp([], bench={"p/m:high": {"models": [], "failures": 0}})
        with mock.patch.object(probe, "omp", fake), self.assertRaisesRegex(RuntimeError, "0 model entries"):
            probe.measure("p/m", "high", served=False)

    def test_extra_probes(self):
        fake = FakeOmp([], bench={"p/m:high": [bench_payload("p/m", [streamed(), streamed()])]})
        with mock.patch.object(probe, "omp", fake), self.assertRaisesRegex(RuntimeError, "extra probes"):
            probe.measure("p/m", "high", served=False)

    def test_failed_and_ok_mix(self):
        long_error = "boom\n\t " + "x" * 300
        result = self.measure([streamed(), failed(long_error), streamed(), failed("second"), streamed()])
        out = result.outcome
        self.assertEqual((out.valid, out.failed), (3, 2))
        self.assertEqual(out.error, ("boom " + "x" * 300)[:200])
        self.assertEqual(status(out), "3/5")
        self.assertEqual(note("p/m", out), f"- `p/m`: 3/5 valid; 2 failed; first error: {out.error}")

    def test_buffered(self):
        result = self.measure([buffered()] * PROBES)
        out = result.outcome
        self.assertEqual((out.valid, out.buffered), (5, 5))
        self.assertEqual(status(out), "5/5 buffered")
        # TTFT = whole response 20 s, TPS 40, no decode rate, E2E = N / TPS.
        self.assertEqual(cells(out), ["20.00", "40.00", "—", "20.00", "50.00"])
        self.assertIn("5/5 valid; 5 buffered (nothing streamed", note("p/m", out))

    def test_inflated(self):
        # First visible token at 15 s of 17 s: decode rate 400 vs 47 total.
        result = self.measure([streamed(ttft=15_000.0)] + [streamed()] * 4)
        out = result.outcome
        self.assertEqual((out.valid, out.inflated), (5, 1))
        self.assertEqual(status(out), "5/5 inflated")
        self.assertEqual(cells(out)[2], "50.00")
        inflated = [s for s in out.samples if s.decode is None][0]
        self.assertAlmostEqual(inflated.e2e[0], 800 / (800 / 17))
        self.assertIn("1 inflated (decode rate at least 2× TPS", note("p/m", out))

    def test_invalid_values(self):
        bad = [
            dict(streamed(), ttftMs=0),
            dict(streamed(), generationTps=None),
            dict(streamed(), tokensPerSecond=0),
            dict(streamed(), durationMs=float("nan")),
            dict(streamed(), generationTps=-1),
        ]
        result = self.measure(bad)
        out = result.outcome
        self.assertEqual((out.valid, out.invalid), (0, 5))
        self.assertEqual(out.invalid_reason, "ttftMs 0: first token time not measured")
        self.assertEqual(cells(out), ["—"] * 5)
        self.assertEqual(
            note("p/m", out),
            "- `p/m`: 0/5 valid; 5 invalid (ttftMs 0: first token time not measured)",
        )

    def test_missing_results_and_cause_order(self):
        result = self.measure([failed(""), buffered(), dict(streamed(), ttftMs=True), None, None])
        out = result.outcome
        self.assertEqual((out.valid, out.failed, out.buffered, out.invalid, out.missing), (1, 1, 1, 1, 2))
        text = note("p/m", out)
        order = [text.index(word) for word in ("1 failed", "1 buffered", "1 invalid", "2 missing")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("first error", text)


class CaptureParseTest(unittest.TestCase):
    def make_dir(self):
        self._tmp = tempfile.TemporaryDirectory(dir=TMP_ROOT)
        self.addCleanup(self._tmp.cleanup)
        return Path(self._tmp.name)

    def test_chat_completions_reasoning_effort_and_response_fields(self):
        directory = self.make_dir()
        write_capture(
            directory,
            request={
                "url": "https://user:secret@api.example.com:8443/v1/chat/completions?api_key=hidden#frag",
                "body": {
                    "model": "wire/chat-model",
                    "reasoning_effort": "high",
                    "messages": [{"role": "user", "content": "ignored"}],
                },
            },
            response=(
                '{"model":"served/chat-model","system_fingerprint":"fp_chat",'
                '"usage":{"reasoning_tokens":42}}'
            ),
        )
        sample = capture_sample(directory, output_tokens=800)
        self.assertTrue(sample.available)
        self.assertEqual(sample.endpoint, "https://api.example.com:8443/v1/chat/completions")
        self.assertEqual(sample.wire_model, "wire/chat-model")
        self.assertEqual(sample.reported_model, "served/chat-model")
        self.assertEqual(sample.system_fingerprint, "fp_chat")
        self.assertEqual(sample.effort, "high")
        self.assertIs(sample.reasoning_tokens, True)
        self.assertEqual(sample.output_tokens, 800)

    def test_responses_reasoning_effort(self):
        directory = self.make_dir()
        write_capture(
            directory,
            request={
                "url": "https://api.example.com/v1/responses",
                "body": {"model": "wire/resp", "reasoning": {"effort": "medium"}},
            },
            response='{"model":"served/resp","usage":{"reasoning_tokens":0}}',
        )
        sample = capture_sample(directory, output_tokens=321)
        self.assertTrue(sample.available)
        self.assertEqual(sample.endpoint, "https://api.example.com/v1/responses")
        self.assertEqual(sample.wire_model, "wire/resp")
        self.assertEqual(sample.reported_model, "served/resp")
        self.assertIsNone(sample.system_fingerprint)
        self.assertEqual(sample.effort, "medium")
        self.assertIs(sample.reasoning_tokens, False)
        self.assertEqual(sample.output_tokens, 321)

    def test_last_response_fields_win_and_escaped_json_strings(self):
        directory = self.make_dir()
        write_capture(
            directory,
            request={"url": "https://api.example.com/v1", "body": {"model": "wire/m"}},
            response=(
                '{"model":"first/m","system_fingerprint":"fp_first",'
                '"usage":{"reasoning_tokens":0}}\n'
                '{"model":"served\\/last","system_fingerprint":"fp_last",'
                '"usage":{"reasoning_tokens":12}}\n'
            ),
        )
        sample = capture_sample(directory)
        self.assertTrue(sample.available)
        self.assertEqual(sample.reported_model, "served/last")
        self.assertEqual(sample.system_fingerprint, "fp_last")
        self.assertIs(sample.reasoning_tokens, True)
        self.assertIsNone(sample.output_tokens)

    def test_missing_files_and_malformed_capture(self):
        empty = self.make_dir()
        self.assertEqual(capture_sample(empty), ServedSample())

        missing_response = self.make_dir()
        missing_response.joinpath("rr-session-1.json").write_text(
            json.dumps({"url": "https://api.example.com/v1", "body": {"model": "wire/m"}}),
            encoding="utf-8",
        )
        self.assertEqual(capture_sample(missing_response), ServedSample())

        malformed_json = self.make_dir()
        malformed_json.joinpath("rr-session-1.json").write_text("{not json", encoding="utf-8")
        malformed_json.joinpath("rr-session-1.res.log").write_text(
            '{"model":"served/m"}', encoding="utf-8"
        )
        self.assertEqual(capture_sample(malformed_json), ServedSample())

        not_dict = self.make_dir()
        write_capture(not_dict, request=["not", "a", "dict"], response='{"model":"served/m"}')
        self.assertEqual(capture_sample(not_dict), ServedSample())

        bad_body = self.make_dir()
        write_capture(bad_body, request={"url": "https://api.example.com/v1", "body": []},
                      response='{"model":"served/m"}')
        self.assertEqual(capture_sample(bad_body), ServedSample())

        no_model = self.make_dir()
        write_capture(
            no_model,
            request={"url": "https://api.example.com/v1", "body": {"model": "wire/m"}},
            response='{"usage":{"reasoning_tokens":3}}',
        )
        self.assertEqual(capture_sample(no_model), ServedSample())

    def test_request_url_and_body_failures_are_handled(self):
        directory = self.make_dir()
        write_capture(
            directory,
            request={"url": "https://user:pass@api.example.com/v1?token=secret#frag",
                     "body": {"model": "wire/m"}},
            response='{"model":"served/m"}',
        )
        sample = capture_sample(directory)
        self.assertTrue(sample.available)
        self.assertEqual(sample.endpoint, "https://api.example.com/v1")

        invalid_url = self.make_dir()
        write_capture(
            invalid_url,
            request={"url": 42, "body": {"model": "wire/m"}},
            response='{"model":"served/m"}',
        )
        sample = capture_sample(invalid_url)
        self.assertTrue(sample.available)
        self.assertIsNone(sample.endpoint)
        self.assertEqual(sample.reported_model, "served/m")


class ServedTest(unittest.TestCase):
    def sample(self, **overrides):
        values = dict(
            available=True,
            endpoint="https://api.example.com/v1",
            wire_model="wire/m",
            reported_model="wire/m",
            system_fingerprint="fp",
            effort="high",
            reasoning_tokens=True,
            output_tokens=800,
        )
        values.update(overrides)
        return ServedSample(**values)

    def test_available_unavailable_and_capture_status(self):
        available = self.sample()
        unavailable = ServedSample()
        served = Served(enabled=True, samples=[available, unavailable])
        self.assertEqual(served.available, [available])
        self.assertEqual(served.unavailable, 1)
        self.assertTrue(served.capture_unavailable)

        self.assertFalse(Served(enabled=True, samples=[available]).capture_unavailable)
        self.assertTrue(Served(enabled=True, samples=[]).capture_unavailable)
        self.assertFalse(Served(enabled=False, samples=[]).capture_unavailable)

    def test_model_mismatch(self):
        same = self.sample(wire_model="wire/m", reported_model="wire/m")
        self.assertFalse(Served(enabled=True, samples=[same]).model_mismatch)
        mismatch = self.sample(wire_model="wire/m", reported_model="served/other")
        self.assertTrue(Served(enabled=True, samples=[mismatch]).model_mismatch)
        unknown_wire = self.sample(wire_model=None, reported_model="served/other")
        unknown_reported = self.sample(wire_model="wire/m", reported_model=None)
        self.assertFalse(Served(enabled=True, samples=[unknown_wire]).model_mismatch)
        self.assertFalse(Served(enabled=True, samples=[unknown_reported]).model_mismatch)
        unavailable = ServedSample(wire_model="wire/m", reported_model="served/other")
        self.assertFalse(Served(enabled=True, samples=[unavailable]).model_mismatch)

    def test_disagreements_common_and_output_tokens_median(self):
        first = self.sample()
        second = self.sample(
            endpoint="https://other.example.com/v2",
            wire_model="wire/other",
            reported_model="served/other",
            system_fingerprint="fp2",
            effort="low",
            reasoning_tokens=False,
            output_tokens=1000,
        )
        served = Served(enabled=True, samples=[first, second])
        self.assertEqual(
            served.disagreements(),
            ["endpoint", "wire_model", "reported_model", "system_fingerprint", "effort", "reasoning_tokens"],
        )
        self.assertIsNone(served.common("endpoint"))
        self.assertIsNone(served.common("wire_model"))
        self.assertIsNone(served.common("effort"))
        self.assertEqual(served.output_tokens, 900)
        self.assertTrue(served.model_mismatch)

        only_first = Served(enabled=True, samples=[first])
        self.assertEqual(only_first.disagreements(), [])
        self.assertEqual(only_first.common("endpoint"), "https://api.example.com/v1")
        self.assertEqual(only_first.common("effort"), "high")
        self.assertEqual(only_first.output_tokens, 800)
        self.assertIsNone(Served(enabled=True, samples=[]).output_tokens)
        self.assertIsNone(Served(enabled=True, samples=[ServedSample()]).common("endpoint"))


class EndpointTest(unittest.TestCase):
    def test_keeps_scheme_host_port_path_without_query_fragment_userinfo(self):
        cases = [
            (
                "https://user:pass@api.example.com:8443/v1/chat/completions?api_key=secret#frag",
                "https://api.example.com:8443/v1/chat/completions",
            ),
            ("http://example.com/v1", "http://example.com/v1"),
            ("https://example.com/path?x=1#f", "https://example.com/path"),
            ("https://example.com?x=1", "https://example.com"),
            ("https://user@example.com/v1", "https://example.com/v1"),
            ("https://[2001:db8::1]:9443/v1/responses?k=v", "https://[2001:db8::1]:9443/v1/responses"),
            ("https://[2001:db8::1]/v1", "https://[2001:db8::1]/v1"),
        ]
        for url, expected in cases:
            self.assertEqual(endpoint(url), expected, url)

    def test_invalid_urls(self):
        for url in (
            None,
            123,
            "",
            "not-a-url",
            "/relative/path?x=1",
            "//example.com/v1",
            "https://example.com:bad/v1",
            "https://example.com:70000/v1",
        ):
            self.assertIsNone(endpoint(url), url)


class PrivateCaptureTest(unittest.TestCase):
    def test_disabled_does_not_create_directory(self):
        with mock.patch.object(probe.tempfile, "mkdtemp", side_effect=AssertionError("must not create")):
            with private_capture(False) as directory:
                self.assertIsNone(directory)

    def test_mode_0700_and_cleanup_after_success_and_exceptions(self):
        with mock.patch.object(probe.tempfile, "mkdtemp", side_effect=mkdtemp_under_root):
            for exc in (None, OmpTimeout("t"), RuntimeError("boom"), KeyboardInterrupt()):
                directory = None
                try:
                    with private_capture(True) as directory:
                        self.assertIsInstance(directory, Path)
                        self.assertEqual(directory.parent, TMP_ROOT)
                        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
                        (directory / "rr-session-1.json").write_text("{}", encoding="utf-8")
                        if exc is not None:
                            raise exc
                except BaseException as caught:
                    if exc is None:
                        self.fail(f"unexpected exception {caught!r}")
                    self.assertIs(caught, exc)
                self.assertIsNotNone(directory)
                self.assertFalse(directory.exists())

    def test_measure_served_false_never_creates_capture_directory(self):
        fake = FakeOmp([], bench={"p/m:high": probes("p/m", [streamed()], thinking="high")})
        with mock.patch.object(probe, "omp", fake), \
                mock.patch.object(probe.tempfile, "mkdtemp", side_effect=AssertionError("must not create")):
            result = probe.measure("p/m", "high", probes=1, served=False)
        self.assertEqual(result.outcome.valid, 1)
        self.assertFalse(result.served.enabled)
        self.assertEqual(result.served.samples, [])
        kwargs = fake.kwargs[-1]
        self.assertIsNone(kwargs["cwd"])
        self.assertIs(kwargs["capture"], False)

    def test_measure_served_false_does_not_set_capture_environment(self):
        payload = bench_payload("p/m", [streamed()])
        completed = subprocess.CompletedProcess(["omp"], 0, json.dumps(payload), "")
        with mock.patch.object(ompcli.subprocess, "run", return_value=completed) as run, \
                mock.patch.object(probe.tempfile, "mkdtemp", side_effect=AssertionError("must not create")):
            result = probe.measure("p/m", "high", probes=1, served=False)
        self.assertEqual(result.outcome.valid, 1)
        self.assertEqual(run.call_count, 1)
        self.assertIsNone(run.call_args.kwargs["env"])
        self.assertIsNone(run.call_args.kwargs["cwd"])

    def test_measure_served_true_sets_capture_environment_and_cleans_up(self):
        payload = bench_payload("p/m", [streamed()])
        completed = subprocess.CompletedProcess(["omp"], 0, json.dumps(payload), "")
        with mock.patch.object(ompcli.subprocess, "run", return_value=completed) as run, \
                mock.patch.object(probe.tempfile, "mkdtemp", side_effect=mkdtemp_under_root):
            result = probe.measure("p/m", "high", probes=1, served=True)
        self.assertEqual(result.outcome.valid, 1)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["env"]["PI_REQ_DEBUG"], "1")
        directory = kwargs["cwd"]
        self.assertIsInstance(directory, Path)
        self.assertEqual(directory.parent, TMP_ROOT)
        self.assertFalse(directory.exists())
        self.assertTrue(result.served.enabled)
        self.assertEqual(len(result.served.samples), 1)
        self.assertFalse(result.served.samples[0].available)

    def test_measure_parses_capture_and_cleans_directory(self):
        directories = []
        modes = []
        fake = FakeOmp([], bench={"p/m:high": [bench_payload("p/m", [streamed()], thinking="high")]})
        original = fake.__call__

        def recording_call(*args, **kwargs):
            directory = kwargs.get("cwd")
            directories.append(directory)
            modes.append(stat.S_IMODE(directory.stat().st_mode))
            write_capture(
                directory,
                request={
                    "url": "https://api.example.com/v1/chat/completions?key=secret",
                    "body": {"model": "wire/m", "reasoning_effort": "high"},
                },
                response='{"model":"served/m","system_fingerprint":"fp","usage":{"reasoning_tokens":7}}',
            )
            return original(*args, **kwargs)

        with mock.patch.object(probe, "omp", side_effect=recording_call), \
                mock.patch.object(probe.tempfile, "mkdtemp", side_effect=mkdtemp_under_root):
            result = probe.measure("p/m", "high", probes=1, served=True)
        self.assertEqual(result.outcome.valid, 1)
        self.assertEqual(len(directories), 1)
        self.assertEqual(directories[0].parent, TMP_ROOT)
        self.assertEqual(modes, [0o700])
        self.assertFalse(directories[0].exists())
        self.assertEqual(len(result.served.samples), 1)
        sample = result.served.samples[0]
        self.assertTrue(sample.available)
        self.assertEqual(sample.endpoint, "https://api.example.com/v1/chat/completions")
        self.assertEqual(sample.wire_model, "wire/m")
        self.assertEqual(sample.reported_model, "served/m")
        self.assertEqual(sample.system_fingerprint, "fp")
        self.assertEqual(sample.effort, "high")
        self.assertIs(sample.reasoning_tokens, True)
        self.assertEqual(sample.output_tokens, 800)

    def test_measure_cleans_capture_directory_on_timeout_error_and_interrupt(self):
        for exc, expected in (
            (OmpTimeout("t"), "stalled"),
            (RuntimeError("boom"), "failed"),
        ):
            directories = []

            def failing_call(*args, **kwargs):
                directories.append(kwargs.get("cwd"))
                raise exc

            with mock.patch.object(probe, "omp", side_effect=failing_call), \
                    mock.patch.object(probe.tempfile, "mkdtemp", side_effect=mkdtemp_under_root):
                result = probe.measure("p/m", "high", probes=1, served=True)
            self.assertEqual(getattr(result.outcome, expected), 1)
            self.assertEqual(len(directories), 1)
            self.assertEqual(directories[0].parent, TMP_ROOT)
            self.assertFalse(directories[0].exists())
            self.assertEqual(len(result.served.samples), 1)
            self.assertFalse(result.served.samples[0].available)

        directories = []

        def interrupt_call(*args, **kwargs):
            directories.append(kwargs.get("cwd"))
            raise KeyboardInterrupt()

        with mock.patch.object(probe, "omp", side_effect=interrupt_call), \
                mock.patch.object(probe.tempfile, "mkdtemp", side_effect=mkdtemp_under_root):
            with self.assertRaises(KeyboardInterrupt):
                probe.measure("p/m", "high", probes=1, served=True)
        self.assertEqual(len(directories), 1)
        self.assertEqual(directories[0].parent, TMP_ROOT)
        self.assertFalse(directories[0].exists())


if __name__ == "__main__":
    unittest.main()
