"""Offline tests for omp_tps.metrics: probe validation and classification."""

import unittest

from support import buffered, failed, streamed
from omp_tps import metrics
from omp_tps.metrics import PROBES, STALLED, classify, problem


def stalled(error="omp bench timed out after 960s"):
    return {"ok": False, STALLED: True, "error": error}


class ProblemTest(unittest.TestCase):
    def test_valid_probes_have_no_problem(self):
        self.assertEqual(problem(streamed()), "")
        self.assertEqual(problem(buffered()), "")
        self.assertEqual(
            problem({"ttftMs": 1, "durationMs": 2, "tokensPerSecond": 3, "generationTps": 0}),
            "",
        )

    def test_invalid_fields_and_values(self):
        missing_ttft = {key: value for key, value in streamed().items() if key != "ttftMs"}
        cases = [
            (missing_ttft, "ttftMs missing or not a finite number"),
            (dict(streamed(), ttftMs=True), "ttftMs missing or not a finite number"),
            (dict(streamed(), ttftMs="1"), "ttftMs missing or not a finite number"),
            (dict(streamed(), durationMs=float("nan")), "durationMs missing or not a finite number"),
            (dict(streamed(), tokensPerSecond=float("inf")), "tokensPerSecond missing or not a finite number"),
            (dict(streamed(), generationTps=None), "generationTps missing or not a finite number"),
            (dict(streamed(), ttftMs=0), "ttftMs 0: first token time not measured"),
            (dict(streamed(), ttftMs=-1), "ttftMs 0: first token time not measured"),
            (dict(streamed(), durationMs=0), "durationMs 0: request time not measured"),
            (dict(streamed(), durationMs=-5), "durationMs 0: request time not measured"),
            (dict(streamed(), tokensPerSecond=0), "tokensPerSecond 0: no output tokens counted"),
            (dict(streamed(), tokensPerSecond=-1), "tokensPerSecond 0: no output tokens counted"),
            (dict(streamed(), generationTps=-1), "negative generationTps"),
            (dict(streamed(), ttftMs=0, durationMs=0), "ttftMs 0: first token time not measured"),
        ]
        for run, reason in cases:
            with self.subTest(run=run):
                self.assertEqual(problem(run), reason)


class ClassifyTest(unittest.TestCase):
    def test_happy_path(self):
        out = classify([streamed()] * PROBES)
        self.assertEqual(
            (out.valid, out.failed, out.stalled, out.buffered, out.inflated, out.invalid, out.missing, out.not_run),
            (5, 0, 0, 0, 0, 0, 0, 0),
        )
        self.assertEqual([record.status for record in out.records], ["valid"] * PROBES)
        self.assertEqual(out.error, "")
        self.assertEqual(out.invalid_reason, "")
        sample = out.samples[0]
        self.assertAlmostEqual(sample.ttft, 1.0)
        self.assertAlmostEqual(sample.tps, 800 / 17)
        self.assertAlmostEqual(sample.decode, 50.0)
        self.assertAlmostEqual(sample.e2e[0], 1 + 800 / 50)
        self.assertAlmostEqual(sample.e2e[1], 1 + 2000 / 50)
        self.assertEqual(out.records[0].output_tokens, 800)
        self.assertEqual(out.records[0].sample, sample)

    def test_failed_probes_and_first_error(self):
        long_error = "boom\n\t " + "x" * 300
        out = classify([streamed(), failed(long_error), streamed(), failed("second"), streamed()])
        self.assertEqual((out.valid, out.failed, out.stalled, out.missing), (3, 2, 0, 0))
        self.assertEqual(out.error, ("boom " + "x" * 300)[:200])
        self.assertEqual([record.status for record in out.records],
                         ["valid", "failed", "valid", "failed", "valid"])
        self.assertEqual(out.records[1].error, ("boom " + "x" * 300)[:200])
        self.assertEqual(out.records[3].error, "second")
        self.assertIsNone(out.records[1].output_tokens)

    def test_stalled_probe_costs_only_itself(self):
        out = classify([streamed(), stalled(), streamed(), streamed(), streamed()])
        self.assertEqual((out.valid, out.stalled, out.failed, out.missing), (4, 1, 0, 0))
        self.assertEqual(out.error, "omp bench timed out after 960s")
        self.assertEqual([record.status for record in out.records],
                         ["valid", "stalled", "valid", "valid", "valid"])
        self.assertEqual(out.records[1].error, "omp bench timed out after 960s")

    def test_alternating_stalls_run_every_probe(self):
        stall = stalled()
        out = classify([stall, streamed(), stall, streamed(), streamed()])
        self.assertEqual((out.valid, out.stalled, out.failed, out.missing), (3, 2, 0, 0))
        out = classify([stall, failed("bad json"), stall, stall], probes=PROBES)
        self.assertEqual((out.valid, out.stalled, out.failed, out.missing), (0, 3, 1, 1))
        self.assertEqual(out.error, "omp bench timed out after 960s")

    def test_call_errors_cost_only_their_probe(self):
        runs = [
            failed("omp bench returned no valid JSON (exit 1)"),
            streamed(),
            failed("[Errno 2] No such file or directory: 'omp'"),
            failed("bad"),
        ]
        out = classify(runs, probes=PROBES)
        self.assertEqual((out.valid, out.failed, out.missing), (1, 3, 1))
        self.assertEqual(out.error, "omp bench returned no valid JSON (exit 1)")

    def test_buffered(self):
        out = classify([buffered()] * PROBES)
        self.assertEqual((out.valid, out.buffered, out.invalid, out.missing), (5, 5, 0, 0))
        self.assertEqual([record.status for record in out.records], ["buffered"] * PROBES)
        sample = out.samples[0]
        self.assertAlmostEqual(sample.ttft, 20.0)
        self.assertAlmostEqual(sample.tps, 40.0)
        self.assertIsNone(sample.decode)
        self.assertAlmostEqual(sample.e2e[0], 20.0)
        self.assertAlmostEqual(sample.e2e[1], 50.0)

    def test_inflated(self):
        out = classify([streamed(ttft=15_000.0)] + [streamed()] * 4)
        self.assertEqual((out.valid, out.inflated, out.invalid, out.missing), (5, 1, 0, 0))
        self.assertEqual([record.status for record in out.records], ["inflated"] + ["valid"] * 4)
        inflated = [sample for sample in out.samples if sample.decode is None][0]
        self.assertAlmostEqual(inflated.ttft, 15.0)
        self.assertAlmostEqual(inflated.tps, 800 / 17)
        self.assertAlmostEqual(inflated.e2e[0], 800 / (800 / 17))
        self.assertAlmostEqual(inflated.e2e[1], 2000 / (800 / 17))
        self.assertAlmostEqual(out.samples[1].decode, 50.0)

    def test_invalid_values(self):
        bad = [dict(streamed(), ttftMs=0), dict(streamed(), generationTps=None), dict(streamed(), tokensPerSecond=0),
               dict(streamed(), durationMs=float("nan")), dict(streamed(), generationTps=-1)]
        out = classify(bad)
        self.assertEqual((out.valid, out.invalid, out.failed, out.missing), (0, 5, 0, 0))
        self.assertEqual(out.invalid_reason, "ttftMs 0: first token time not measured")
        self.assertEqual(out.samples, [])
        self.assertEqual([record.status for record in out.records], ["invalid"] * 5)
        self.assertEqual(out.records[0].reason, "ttftMs 0: first token time not measured")
        self.assertEqual(out.records[1].reason, "generationTps missing or not a finite number")
        self.assertEqual(out.records[3].reason, "durationMs missing or not a finite number")

    def test_missing_results_and_cause_order(self):
        out = classify([failed(""), buffered(), dict(streamed(), ttftMs=True)], probes=PROBES)
        self.assertEqual(
            (out.valid, out.failed, out.buffered, out.invalid, out.missing),
            (1, 1, 1, 1, 2),
        )
        self.assertEqual(out.error, "")
        self.assertEqual(out.invalid_reason, "ttftMs missing or not a finite number")
        self.assertEqual([record.status for record in out.records], ["failed", "buffered", "invalid"])

    def test_missing_uses_custom_probe_count(self):
        self.assertEqual(classify([]).missing, PROBES)
        self.assertEqual(classify([streamed()]).missing, PROBES - 1)
        self.assertEqual(classify([streamed(), streamed()], probes=7).missing, 5)
        self.assertEqual(classify([], probes=3).missing, 3)
        self.assertEqual(classify([streamed()], probes=2).missing, 1)
        self.assertEqual(classify([streamed()] * 4, probes=2).missing, 0)
        self.assertEqual(classify([], probes=0).missing, 0)

    def test_all_categories(self):
        runs = [
            streamed(),
            buffered(),
            streamed(ttft=15_000.0),
            dict(streamed(), ttftMs=0),
            failed("rate limited"),
            stalled(),
        ]
        out = classify(runs, probes=8)
        self.assertEqual(
            (out.valid, out.failed, out.stalled, out.buffered, out.inflated, out.invalid, out.missing),
            (3, 1, 1, 1, 1, 1, 2),
        )
        self.assertEqual(
            [record.status for record in out.records],
            ["valid", "buffered", "inflated", "invalid", "failed", "stalled"],
        )
        self.assertEqual(out.error, "rate limited")
        self.assertEqual(out.invalid_reason, "ttftMs 0: first token time not measured")


if __name__ == "__main__":
    unittest.main()
