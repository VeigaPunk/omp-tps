"""Offline tests for omp_tps.render: Markdown tables and JSON documents."""

import unittest

from support import buffered, failed, model, streamed
from omp_tps.metrics import PROBES, STALLED, classify
from omp_tps.probe import Served, ServedSample
from omp_tps.render import (
    Row,
    cells,
    format_ctx,
    json_document,
    note,
    run_line,
    served_notes,
    served_table,
    status,
)


def chat_model():
    item = model("p/chat", name="Chat Model", ctx=200_000)
    item.update(maxTokens=8192, input=["text", "image"])
    return item


def make_sample(**overrides):
    values = dict(
        available=True,
        endpoint="https://api.example.com/v1/chat",
        wire_model="wire/chat",
        reported_model="wire/chat",
        system_fingerprint="fp_1",
        effort="high",
        reasoning_tokens=True,
        output_tokens=800,
    )
    values.update(overrides)
    return ServedSample(**values)


def make_row(
    key="p/chat",
    *,
    model_dict=None,
    outcome=None,
    served=None,
    effort="high",
    notes=None,
):
    if outcome is None:
        outcome = classify([streamed()] * PROBES, PROBES)
    if served is None:
        served = Served(enabled=True, samples=[])
    return Row(key, model_dict or chat_model(), effort, outcome, served, list(notes or []))


def metadata(probes=PROBES):
    return {
        "timestamp": "2026-12-14 12:00:00 UTC",
        "ompVersion": "omp/test",
        "probes": probes,
        "maxTokens": 2048,
    }


class FormatCtxTest(unittest.TestCase):
    def test_format_ctx(self):
        cases = {
            1_000_000: "1M",
            1_048_576: "1.05M",
            2_000_000: "2M",
            200_000: "200K",
            131_072: "131K",
            999: "999",
            None: "—",
            0: "—",
            -5: "—",
            1.5e6: "—",
            True: "—",
        }
        for ctx, text in cases.items():
            self.assertEqual(format_ctx({"contextWindow": ctx}), text, ctx)


class LegacyRenderTest(unittest.TestCase):
    def test_happy_path(self):
        outcome = classify([streamed()] * PROBES, PROBES)
        self.assertIsNone(note("p/m", outcome))
        self.assertEqual(status(outcome), "5/5")
        self.assertEqual(cells(outcome), ["1.00", "47.06", "50.00", "17.00", "41.00"])

    def test_stalled_probe_costs_only_itself(self):
        stall = {"ok": False, STALLED: True, "error": "omp bench timed out after 960s"}
        outcome = classify([streamed(), stall, streamed(), streamed(), streamed()], PROBES)
        self.assertEqual(status(outcome), "4/5")
        self.assertEqual(cells(outcome), ["1.00", "47.06", "50.00", "17.00", "41.00"])
        self.assertEqual(
            note("p/m", outcome),
            "- `p/m`: 4/5 valid; 1 stalled (no result within 960 s, abandoned); "
            "first error: omp bench timed out after 960s",
        )

    def test_two_consecutive_stalls_note(self):
        stall = {"ok": False, STALLED: True, "error": "omp bench timed out after 960s"}
        outcome = classify([streamed(), stall, stall], PROBES)
        outcome.not_run = 2
        outcome.missing -= outcome.not_run
        self.assertEqual(
            note("p/m", outcome),
            "- `p/m`: 1/5 valid; 2 stalled (no result within 960 s, abandoned), "
            "2 not run after 2 consecutive stalls; first error: omp bench timed out after 960s",
        )

    def test_failed_and_ok_mix(self):
        long_error = "boom\n\t " + "x" * 300
        outcome = classify(
            [streamed(), failed(long_error), streamed(), failed("second"), streamed()], PROBES
        )
        self.assertEqual(outcome.error, ("boom " + "x" * 300)[:200])
        self.assertEqual(status(outcome), "3/5")
        self.assertEqual(note("p/m", outcome), f"- `p/m`: 3/5 valid; 2 failed; first error: {outcome.error}")

    def test_buffered(self):
        outcome = classify([buffered()] * PROBES, PROBES)
        self.assertEqual(status(outcome), "5/5 buffered")
        # TTFT = whole response 20 s, TPS 40, no decode rate, E2E = N / TPS.
        self.assertEqual(cells(outcome), ["20.00", "40.00", "—", "20.00", "50.00"])
        self.assertIn("5/5 valid; 5 buffered (nothing streamed", note("p/m", outcome))

    def test_inflated(self):
        # First visible token at 15 s of 17 s: decode rate 400 vs 47 total.
        outcome = classify([streamed(ttft=15_000.0)] + [streamed()] * 4, PROBES)
        self.assertEqual(status(outcome), "5/5 inflated")
        self.assertEqual(cells(outcome)[2], "50.00")
        inflated = [sample for sample in outcome.samples if sample.decode is None][0]
        self.assertAlmostEqual(inflated.e2e[0], 800 / (800 / 17))
        self.assertIn("1 inflated (decode rate at least 2× TPS", note("p/m", outcome))

    def test_invalid(self):
        bad = [
            dict(streamed(), ttftMs=0),
            dict(streamed(), generationTps=None),
            dict(streamed(), tokensPerSecond=0),
            dict(streamed(), durationMs=float("nan")),
            dict(streamed(), generationTps=-1),
        ]
        outcome = classify(bad, PROBES)
        self.assertEqual(outcome.invalid_reason, "ttftMs 0: first token time not measured")
        self.assertEqual(cells(outcome), ["—"] * 5)
        self.assertEqual(
            note("p/m", outcome),
            "- `p/m`: 0/5 valid; 5 invalid (ttftMs 0: first token time not measured)",
        )

    def test_missing_results_and_cause_order(self):
        outcome = classify([failed(""), buffered(), dict(streamed(), ttftMs=True)], PROBES)
        self.assertEqual(
            (outcome.valid, outcome.failed, outcome.buffered, outcome.invalid, outcome.missing),
            (1, 1, 1, 1, 2),
        )
        text = note("p/m", outcome)
        order = [text.index(word) for word in ("1 failed", "1 buffered", "1 invalid", "2 missing")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("first error", text)


class ServedTableTest(unittest.TestCase):
    HEADER = (
        "| Model | Disclosed name | Ctx | Max tokens | Thinking | Input | Endpoint | Wire model | "
        "Reported model | System fingerprint | Wire effort | Reasoning tokens | Output tokens (median) | Flags |"
    )

    def test_disclosed_and_served_fields(self):
        samples = [
            make_sample(output_tokens=800),
            make_sample(output_tokens=900),
            make_sample(output_tokens=1000),
        ]
        row = make_row(served=Served(enabled=True, samples=samples))
        lines = served_table([row]).splitlines()
        self.assertEqual(lines[0], self.HEADER)
        self.assertEqual(lines[1], "|---|---|---:|---:|---|---|---|---|---|---|---|---:|---:|---|")
        self.assertEqual(
            lines[2],
            "| `p/chat` | Chat Model | 200K | 8192 | low, high | text, image | "
            "https://api.example.com/v1/chat | wire/chat | wire/chat | fp_1 | high | yes | 900 | — |",
        )

    def test_special_values_and_capture_unavailable(self):
        no_effort = Served(
            enabled=True,
            samples=[
                make_sample(effort=None, reasoning_tokens=None, output_tokens=None, system_fingerprint="")
            ],
        )
        row = make_row(served=no_effort)
        values = served_table([row]).splitlines()[2].split(" | ")
        self.assertEqual(values[9], "—")
        self.assertEqual(values[10:13], ["not sent", "—", "—"])

        reasoning_none = Served(
            enabled=True,
            samples=[make_sample(effort="high", reasoning_tokens=False, output_tokens=0)],
        )
        row = make_row(served=reasoning_none)
        self.assertIn("| high | no | 0 | — |", served_table([row]))

        unavailable = make_row(served=Served(enabled=True, samples=[]))
        row_line = served_table([unavailable]).splitlines()[2]
        self.assertTrue(row_line.endswith("| — | — | — | — | — | — | — | capture unavailable |"), row_line)
        self.assertEqual(
            served_notes(unavailable),
            ["- `p/chat`: served capture was unavailable for one or more probes; missing cells show —"],
        )

    def test_mismatch_disagreement_and_unavailable_flags_and_notes(self):
        mismatch = make_row(
            served=Served(
                enabled=True,
                samples=[make_sample(wire_model="wire/chat", reported_model="served/chat")],
            )
        )
        self.assertIn("| wire/chat | served/chat | fp_1 | high | yes | 800 | model mismatch |",
                      served_table([mismatch]))
        self.assertEqual(
            served_notes(mismatch),
            ["- `p/chat`: reported model differs from the requested wire model"],
        )

        disagreement = make_row(
            served=Served(
                enabled=True,
                samples=[
                    make_sample(),
                    make_sample(endpoint="https://other.example.com/v2", effort="low"),
                ],
            )
        )
        row_line = served_table([disagreement]).splitlines()[2]
        self.assertIn("| varies | wire/chat | wire/chat | fp_1 | varies | yes |", row_line)
        self.assertTrue(row_line.endswith("| probe disagreement |"), row_line)
        self.assertEqual(
            served_notes(disagreement),
            ["- `p/chat`: probes disagree on endpoint, wire effort"],
        )

        combined = make_row(
            served=Served(
                enabled=True,
                samples=[
                    make_sample(wire_model="wire/chat", reported_model="served/chat"),
                    ServedSample(),
                    make_sample(
                        endpoint="https://other.example.com/v2", reported_model="served/chat"
                    ),
                ],
            )
        )
        line = served_table([combined]).splitlines()[2]
        self.assertTrue(line.endswith("| model mismatch, probe disagreement, capture unavailable |"), line)
        self.assertEqual(
            served_notes(combined),
            [
                "- `p/chat`: served capture was unavailable for one or more probes; missing cells show —",
                "- `p/chat`: reported model differs from the requested wire model",
                "- `p/chat`: probes disagree on endpoint",
            ],
        )

    def test_disabled_served_has_no_notes(self):
        self.assertEqual(served_notes(make_row(served=Served(enabled=False))), [])


class JsonDocumentTest(unittest.TestCase):
    def test_run_line(self):
        self.assertEqual(
            run_line(metadata(probes=3)),
            "Run: 2026-12-14 12:00:00 UTC | omp: omp/test | Probes per model: 3 | Max output tokens: 2048",
        )

    def test_schema_run_disclosed_medians_and_notes(self):
        meta = metadata()
        row = make_row(
            outcome=classify([streamed()] * PROBES, PROBES),
            served=Served(enabled=True, samples=[]),
            notes=["- `p/chat`: row note"],
        )
        doc = json_document(meta, [row], ["- global note"])
        self.assertEqual(set(doc), {"schemaVersion", "run", "models", "notes"})
        self.assertEqual(doc["schemaVersion"], 1)
        self.assertEqual(doc["run"], meta)
        self.assertEqual(doc["notes"], ["- global note"])
        self.assertEqual(len(doc["models"]), 1)
        entry = doc["models"][0]
        self.assertEqual(
            set(entry),
            {"selector", "disclosed", "effort", "valid", "status", "medians", "served", "samples", "notes"},
        )
        self.assertEqual(entry["selector"], "p/chat")
        self.assertEqual(
            entry["disclosed"],
            {
                "name": "Chat Model",
                "contextWindow": 200_000,
                "maxTokens": 8192,
                "thinking": ["low", "high"],
                "input": ["text", "image"],
            },
        )
        self.assertEqual(entry["effort"], "high")
        self.assertEqual(entry["valid"], 5)
        self.assertEqual(entry["status"], "5/5")
        self.assertEqual(set(entry["medians"]), {"ttftSeconds", "tps", "decodeTps", "e2eSeconds"})
        self.assertEqual(entry["medians"]["ttftSeconds"], 1.0)
        self.assertAlmostEqual(entry["medians"]["tps"], 800_000 / 17_000)
        self.assertEqual(entry["medians"]["decodeTps"], 50.0)
        self.assertEqual(entry["medians"]["e2eSeconds"], {"800": 17.0, "2000": 41.0})
        self.assertEqual(entry["notes"], ["- `p/chat`: row note"])
        self.assertEqual([sample["probe"] for sample in entry["samples"]], [1, 2, 3, 4, 5])
        self.assertTrue(all(sample["status"] == "valid" for sample in entry["samples"]))

    def test_served_shape_and_per_probe_mapping(self):
        meta = metadata(probes=2)
        outcome = classify([streamed(), failed("oops")], 2)
        row = make_row(
            outcome=outcome,
            served=Served(
                enabled=True,
                samples=[
                    make_sample(output_tokens=800, reasoning_tokens=True, effort="high"),
                    ServedSample(),
                ],
            ),
            notes=["- `p/chat`: row note"],
        )
        doc = json_document(meta, [row], ["- global note"])
        entry = doc["models"][0]
        self.assertEqual(entry["status"], "1/2")
        self.assertEqual(entry["valid"], 1)
        self.assertEqual(
            entry["served"],
            {
                "endpoint": "https://api.example.com/v1/chat",
                "wireModel": "wire/chat",
                "reportedModel": "wire/chat",
                "systemFingerprint": "fp_1",
                "effort": "high",
                "effortSent": True,
                "reasoningTokens": True,
                "outputTokens": 800,
                "capturedProbes": 1,
                "captureUnavailable": True,
                "modelMismatch": False,
                "probeDisagreement": False,
                "disagreements": [],
            },
        )
        self.assertEqual(len(entry["samples"]), 2)
        first, second = entry["samples"]
        self.assertEqual(
            set(first),
            {
                "probe",
                "status",
                "ttftSeconds",
                "tps",
                "decodeTps",
                "e2eSeconds",
                "outputTokens",
                "error",
                "problem",
                "served",
            },
        )
        self.assertEqual(
            first["served"],
            {
                "available": True,
                "endpoint": "https://api.example.com/v1/chat",
                "wireModel": "wire/chat",
                "reportedModel": "wire/chat",
                "systemFingerprint": "fp_1",
                "effort": "high",
                "effortSent": True,
                "reasoningTokens": True,
                "outputTokens": 800,
            },
        )
        self.assertEqual(
            second["served"],
            {
                "available": False,
                "endpoint": None,
                "wireModel": None,
                "reportedModel": None,
                "systemFingerprint": None,
                "effort": None,
                "effortSent": None,
                "reasoningTokens": None,
                "outputTokens": None,
            },
        )
        self.assertEqual(first["outputTokens"], 800)
        self.assertEqual(first["error"], None)
        self.assertEqual(first["problem"], None)
        self.assertEqual(second["status"], "failed")
        self.assertEqual(second["error"], "oops")
        self.assertIsNone(second["served"]["reasoningTokens"])
        self.assertEqual(entry["notes"], ["- `p/chat`: row note"])
        self.assertEqual(doc["notes"], ["- global note"])

    def test_served_disagreement_mismatch_and_effort_sent(self):
        meta = metadata(probes=2)
        outcome = classify([streamed(), buffered()], 2)
        samples = [
            make_sample(
                endpoint="https://a.example.com/v1",
                wire_model="wire/a",
                reported_model="served/a",
                system_fingerprint="fp1",
                effort="high",
                output_tokens=800,
            ),
            make_sample(
                endpoint="https://b.example.com/v1",
                wire_model="wire/b",
                reported_model="served/b",
                system_fingerprint="fp1",
                effort="low",
                output_tokens=1000,
            ),
        ]
        row = make_row(outcome=outcome, served=Served(enabled=True, samples=samples))
        entry = json_document(meta, [row], [])["models"][0]
        served = entry["served"]
        self.assertEqual(
            served,
            {
                "endpoint": None,
                "wireModel": None,
                "reportedModel": None,
                "systemFingerprint": "fp1",
                "effort": None,
                "effortSent": None,
                "reasoningTokens": True,
                "outputTokens": 900,
                "capturedProbes": 2,
                "captureUnavailable": False,
                "modelMismatch": True,
                "probeDisagreement": True,
                "disagreements": ["endpoint", "wire model", "reported model", "wire effort"],
            },
        )
        self.assertEqual(entry["samples"][0]["served"]["endpoint"], "https://a.example.com/v1")
        self.assertEqual(entry["samples"][1]["served"]["wireModel"], "wire/b")

        no_effort = make_row(
            outcome=classify([streamed()] * PROBES, PROBES),
            served=Served(enabled=True, samples=[make_sample(effort=None)]),
        )
        entry = json_document(metadata(), [no_effort], [])["models"][0]
        self.assertIsNone(entry["served"]["effort"])
        self.assertIs(entry["served"]["effortSent"], False)
        self.assertIs(entry["samples"][0]["served"]["effortSent"], False)

    def test_no_served_null_and_all_sample_statuses(self):
        meta = metadata(probes=9)
        runs = [
            streamed(),
            failed("oops"),
            {"ok": False, STALLED: True, "error": "timeout"},
            buffered(),
            streamed(ttft=15_000.0),
            dict(streamed(), ttftMs=0),
        ]
        outcome = classify(runs, 9)
        outcome.not_run = 1
        outcome.missing -= outcome.not_run
        row = make_row(
            outcome=outcome,
            served=Served(enabled=False),
            notes=["- `p/chat`: 6/9 valid; 1 failed, 1 stalled", "- `p/chat`: second note"],
        )
        doc = json_document(meta, [row], ["- global note"])
        entry = doc["models"][0]
        self.assertIsNone(entry["served"])
        samples = entry["samples"]
        self.assertEqual(
            [sample["status"] for sample in samples],
            ["valid", "failed", "stalled", "buffered", "inflated", "invalid", "not_run", "missing", "missing"],
        )
        self.assertEqual([sample["probe"] for sample in samples], list(range(1, 10)))
        self.assertTrue(all(sample["served"] is None for sample in samples))

        valid = samples[0]
        self.assertEqual(valid["ttftSeconds"], 1.0)
        self.assertAlmostEqual(valid["tps"], 800_000 / 17_000)
        self.assertEqual(valid["decodeTps"], 50.0)
        self.assertEqual(valid["e2eSeconds"], {"800": 17.0, "2000": 41.0})
        self.assertEqual(valid["outputTokens"], 800)
        self.assertIsNone(valid["error"])
        self.assertIsNone(valid["problem"])

        failed_sample = samples[1]
        self.assertIsNone(failed_sample["ttftSeconds"])
        self.assertIsNone(failed_sample["e2eSeconds"])
        self.assertIsNone(failed_sample["outputTokens"])
        self.assertEqual(failed_sample["error"], "oops")
        self.assertIsNone(failed_sample["problem"])

        self.assertEqual(samples[2]["error"], "timeout")
        buffered_sample = samples[3]
        self.assertEqual(buffered_sample["ttftSeconds"], 20.0)
        self.assertEqual(buffered_sample["tps"], 40.0)
        self.assertIsNone(buffered_sample["decodeTps"])
        self.assertEqual(buffered_sample["e2eSeconds"], {"800": 20.0, "2000": 50.0})
        inflated_sample = samples[4]
        self.assertIsNone(inflated_sample["decodeTps"])
        self.assertEqual(inflated_sample["e2eSeconds"], {"800": 17.0, "2000": 42.5})
        invalid_sample = samples[5]
        self.assertIsNone(invalid_sample["ttftSeconds"])
        self.assertEqual(invalid_sample["outputTokens"], 800)
        self.assertEqual(invalid_sample["problem"], "ttftMs 0: first token time not measured")
        for sample in samples[6:]:
            self.assertEqual(sample["ttftSeconds"], None)
            self.assertEqual(sample["outputTokens"], None)
        self.assertEqual(entry["notes"], row.notes)
        self.assertEqual(doc["notes"], ["- global note"])


if __name__ == "__main__":
    unittest.main()
