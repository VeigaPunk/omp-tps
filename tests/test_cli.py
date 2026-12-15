"""Offline tests for omp_tps.cli: command-line behavior and output modes."""

import importlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from support import FakeOmp, bench_payload, buffered, failed, model, probes, streamed
from omp_tps import ompcli, probe as probe_module, scope as scope_module
from omp_tps.metrics import PROBES

cli = importlib.import_module("omp_tps.cli")

TMP_ROOT = Path("/fast/scratch/omp-tps-public/tmp")
TMP_ROOT.mkdir(parents=True, exist_ok=True)
_REAL_MKDTEMP = tempfile.mkdtemp


def mkdtemp_under_root(prefix=None, suffix=None, dir=None):
    return _REAL_MKDTEMP(prefix=prefix, suffix=suffix, dir=str(TMP_ROOT))


class MainTest(unittest.TestCase):
    CATALOG = [
        model("p/full"),
        model("p/part", ctx=1_000_000),
        model("p/buf", ctx=None),
        model("p/plain", thinking=()),
    ]

    def run_main(self, argv, scope=(), bench=None):
        fake = FakeOmp(self.CATALOG, scope, bench=bench)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(scope_module, "omp", fake), \
                mock.patch.object(probe_module, "omp", fake), \
                mock.patch.object(cli, "omp_version", return_value="omp/test"), \
                mock.patch.object(probe_module.tempfile, "mkdtemp", side_effect=mkdtemp_under_root), \
                mock.patch.object(sys, "argv", ["omp-tps", *argv]), \
                redirect_stdout(out), redirect_stderr(err):
            try:
                code = cli.main()
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue(), fake

    def test_complete_run_exits_0(self):
        code, out, err, fake = self.run_main(["--no-served", "p/full", "p/plain"], bench={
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
        self.assertNotIn("Disclosed versus served:", out)

    def test_partial_and_buffered_rows_get_notes_and_exit_1(self):
        code, out, err, _ = self.run_main(["--no-served"], scope=["p/full", "p/part", "p/buf:low"], bench={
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
        code, out, _, _ = self.run_main(["--no-served", "p/buf"], bench={
            "p/buf:high": probes("p/buf", [buffered()] * 5),
        })
        self.assertEqual(code, 0)
        self.assertIn("- `p/buf`: 5/5 valid; 5 buffered", out)

    def test_per_row_errors_do_not_stop_the_table(self):
        missing = FileNotFoundError(2, "No such file or directory", "omp")
        code, out, err, fake = self.run_main(["--no-served", "p/full", "p/part:low", "p/buf"], bench={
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
        with mock.patch.object(ompcli.subprocess, "run", side_effect=run) as stub, \
                mock.patch.object(cli, "omp_version", return_value="omp/test"), \
                mock.patch.object(probe_module.tempfile, "mkdtemp", side_effect=mkdtemp_under_root), \
                mock.patch.object(sys, "argv", ["omp-tps", "--no-served", "p/full"]), \
                redirect_stdout(out), redirect_stderr(err):
            code = cli.main()
        self.assertEqual(code, 1)
        self.assertEqual(stub.call_count, 1 + PROBES)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 4/5 |", out.getvalue())
        self.assertIn("- `p/full`: 4/5 valid; 1 stalled (no result within 960 s, abandoned); "
                      "first error: omp bench timed out after 960s", out.getvalue())

    def test_keyboard_interrupt_prints_rows_and_notes(self):
        code, out, err, fake = self.run_main(["--no-served", "p/full", "p/part", "p/buf"], bench={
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
        code, out, err, fake = self.run_main(
            ["--dry-run", "--no-served"], scope=["p/full:auto", "p/plain"]
        )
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
        def broken(*args, timeout=60, **kwargs):
            raise RuntimeError("omp models timed out after 60s")

        err = io.StringIO()
        with mock.patch.object(scope_module, "omp", broken), \
                mock.patch.object(cli, "omp_version", return_value="omp/test"), \
                mock.patch.object(sys, "argv", ["omp-tps"]), \
                redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            cli.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("omp models timed out after 60s", err.getvalue())

    def test_probes_choices_validate_1_to_20(self):
        for value in ("0", "21", "-1", "not-an-int"):
            code, _, _, fake = self.run_main(["--no-served", "--probes", value])
            self.assertEqual(code, 2, value)
            self.assertEqual(fake.bench_calls(), [])
        for value in ("1", "20"):
            code, _, err, fake = self.run_main(
                ["--dry-run", "--no-served", "--probes", value],
                scope=["p/full:low"],
            )
            self.assertEqual(code, 0, value)
            self.assertEqual(fake.bench_calls(), [])
            self.assertIn(f"1 models × {value} probes = {value} requests planned", err)

    def test_quick_uses_two_probes_and_conflicts_with_probes(self):
        code, out, err, fake = self.run_main(
            ["--no-served", "--quick", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed()] * 2)},
        )
        self.assertEqual(code, 0, err)
        self.assertIn("1 models × 2 probes = 2 requests planned", err)
        self.assertEqual(len(fake.bench_calls()), 2)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 2/2 |", out)

        code, _, err, fake = self.run_main(["--no-served", "--quick", "--probes", "3", "p/full"])
        self.assertEqual(code, 2)
        self.assertEqual(fake.bench_calls(), [])
        self.assertIn("choose --quick or --probes, not both", err)

    def test_planned_requests_ok_and_exit_code_follow_probes(self):
        code, out, err, fake = self.run_main(
            ["--no-served", "--probes", "3", "p/full", "p/part"],
            bench={
                "p/full:high": probes("p/full", [streamed()] * 3),
                "p/part:high": probes("p/part", [streamed()] * 3),
            },
        )
        self.assertEqual(code, 0, err)
        self.assertIn("2 models × 3 probes = 6 requests planned", err)
        self.assertEqual(len(fake.bench_calls()), 6)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 3/3 |", out)
        self.assertIn("| `p/part` | 1M | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 3/3 |", out)

        code, out, err, fake = self.run_main(
            ["--no-served", "--probes", "3", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed(), streamed(), failed("boom")])},
        )
        self.assertEqual(code, 1, err)
        self.assertIn("1 models × 3 probes = 3 requests planned", err)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 2/3 |", out)
        self.assertIn("- `p/full`: 2/3 valid; 1 failed; first error: boom", out)
        self.assertEqual(len(fake.bench_calls()), 3)

        code, out, err, _ = self.run_main(
            ["--no-served", "--probes", "1", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed()])},
        )
        self.assertEqual(code, 0, err)
        self.assertIn("| `p/full` | 200K | high | 1.00 | 47.06 | 50.00 | 17.00 | 41.00 | 1/1 |", out)

    def test_metadata_is_first_markdown_line(self):
        code, out, err, _ = self.run_main(
            ["--no-served", "--probes", "3", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed()] * 3)},
        )
        self.assertEqual(code, 0, err)
        first = out.splitlines()[0]
        self.assertRegex(
            first,
            r"^Run: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC \| omp: omp/test "
            r"\| Probes per model: 3 \| Max output tokens: 2048$",
        )
        self.assertIn("UTC", first)
        self.assertIn("omp/test", first)
        self.assertIn("Probes per model: 3", first)
        self.assertIn("Max output tokens: 2048", first)

    def test_no_served_disables_second_table_and_capture(self):
        code, out, err, fake = self.run_main(
            ["--no-served", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed()] * PROBES)},
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn("Disclosed versus served:", out)
        self.assertNotIn("| Model | Disclosed name", out)
        self.assertNotIn("capture unavailable", out)
        bench_kwargs = [kw for call, kw in zip(fake.calls, fake.kwargs) if call[0] == "bench"]
        self.assertEqual(len(bench_kwargs), PROBES)
        for kw in bench_kwargs:
            self.assertIs(kw["capture"], False)
            self.assertIsNone(kw["cwd"])

    def test_default_served_enabled_and_cleans_capture_dirs(self):
        code, out, err, fake = self.run_main(
            ["p/full"],
            bench={"p/full:high": probes("p/full", [streamed()] * PROBES)},
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Disclosed versus served:", out)
        self.assertIn("| Model | Disclosed name | Ctx | Max tokens | Thinking | Input | Endpoint |", out)
        self.assertIn("capture unavailable", out)
        self.assertIn(
            "- `p/full`: served capture was unavailable for one or more probes; missing cells show —",
            out,
        )
        bench_kwargs = [kw for call, kw in zip(fake.calls, fake.kwargs) if call[0] == "bench"]
        self.assertEqual(len(bench_kwargs), PROBES)
        for kw in bench_kwargs:
            self.assertIs(kw["capture"], True)
            cwd = kw["cwd"]
            self.assertIsInstance(cwd, Path)
            self.assertEqual(cwd.parent, TMP_ROOT)
            self.assertFalse(cwd.exists())

    def test_json_outputs_single_document_and_progress_on_stderr(self):
        code, out, err, _ = self.run_main(
            ["--json", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed()] * PROBES)},
        )
        self.assertEqual(code, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["schemaVersion"], 1)
        self.assertEqual(doc["run"]["ompVersion"], "omp/test")
        self.assertEqual(doc["run"]["probes"], PROBES)
        self.assertEqual(doc["run"]["maxTokens"], 2048)
        self.assertEqual(doc["models"][0]["selector"], "p/full")
        self.assertTrue(doc["models"][0]["served"]["captureUnavailable"])
        self.assertIn("[1/1] p/full (high)", err)
        self.assertIn("1 models × 5 probes = 5 requests planned", err)
        self.assertNotIn("[1/1] p/full (high)", out)
        self.assertNotIn("| Model |", out)
        self.assertNotIn("Run:", out)

        code, out, err, _ = self.run_main(
            ["--json", "--no-served", "p/full"],
            bench={"p/full:high": probes("p/full", [streamed()] * PROBES)},
        )
        self.assertEqual(code, 0, err)
        doc = json.loads(out)
        self.assertIsNone(doc["models"][0]["served"])
        self.assertTrue(all(sample["served"] is None for sample in doc["models"][0]["samples"]))
        self.assertIn("[1/1] p/full (high)", err)
        self.assertNotIn("Disclosed versus served:", out)


if __name__ == "__main__":
    unittest.main()
