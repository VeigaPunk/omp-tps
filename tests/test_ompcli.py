"""Offline tests for omp_tps.ompcli: the subprocess wrapper and version lookup."""

import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import support  # noqa: F401  (puts src on sys.path)
from omp_tps import ompcli


class OmpTest(unittest.TestCase):
    def run_omp(self, *args, result=None, raises=None, **kwargs):
        with mock.patch.object(ompcli.subprocess, "run", return_value=result, side_effect=raises) as run:
            try:
                return ompcli.omp(*args, **kwargs)
            finally:
                self.assertEqual(run.call_args.args[0][0], "omp")
                self.assertEqual(run.call_args.args[0][-1], "--json")

    def done(self, code, stdout, stderr=""):
        return subprocess.CompletedProcess(["omp"], code, stdout, stderr)

    def test_timeout_includes_stderr_tail(self):
        exc = subprocess.TimeoutExpired(["omp"], 960, output=b'{"partial": 1}', stderr=b"warn: slow\nprovider")
        with self.assertRaisesRegex(ompcli.OmpTimeout, r"^omp bench timed out after 960s: warn: slow provider$"):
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


class CaptureTest(unittest.TestCase):
    def done(self, payload='{"models": []}'):
        return subprocess.CompletedProcess(["omp"], 0, payload, "")

    def test_capture_sets_independent_env_and_preserves_cwd(self):
        cwd = Path("/fast/scratch/omp-tps-public/capture-cwd")
        with mock.patch.dict(os.environ, {"OMP_TEST_EXISTING": "kept"}, clear=True), \
                mock.patch.object(ompcli.subprocess, "run", return_value=self.done()) as run:
            result = ompcli.omp("models", capture=True, cwd=cwd)
            env = run.call_args.kwargs["env"]
            self.assertIsInstance(env, dict)
            self.assertIsNot(env, os.environ)
            self.assertEqual(env, {"OMP_TEST_EXISTING": "kept", "PI_REQ_DEBUG": "1"})
            env["MUTATED"] = "1"
            self.assertNotIn("MUTATED", os.environ)
            self.assertNotIn("PI_REQ_DEBUG", os.environ)
        self.assertEqual(result, {"models": []})
        self.assertEqual(run.call_args.args[0], ["omp", "models", "--json"])
        self.assertIs(run.call_args.kwargs["cwd"], cwd)

    def test_capture_false_does_not_set_pi_req_debug(self):
        cwd = Path("/fast/scratch/omp-tps-public/plain-cwd")
        with mock.patch.dict(os.environ, {"OMP_TEST_EXISTING": "kept"}, clear=True), \
                mock.patch.object(ompcli.subprocess, "run", return_value=self.done()) as run:
            result = ompcli.omp("models", cwd=cwd)
            self.assertNotIn("PI_REQ_DEBUG", os.environ)
        self.assertEqual(result, {"models": []})
        self.assertEqual(run.call_args.args[0], ["omp", "models", "--json"])
        self.assertIsNone(run.call_args.kwargs["env"])
        self.assertIs(run.call_args.kwargs["cwd"], cwd)


class VersionTest(unittest.TestCase):
    def done(self, code, stdout, stderr=""):
        return subprocess.CompletedProcess(["omp", "--version"], code, stdout, stderr)

    def test_version_success(self):
        with mock.patch.object(
            ompcli.subprocess, "run", return_value=self.done(0, "  omp 19.6.0\nbuild 5\n")
        ) as run:
            self.assertEqual(ompcli.version(), "omp 19.6.0")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0], ["omp", "--version"])
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["timeout"], 60)
        self.assertIs(kwargs["capture_output"], True)
        self.assertIs(kwargs["text"], True)
        self.assertIs(kwargs["check"], False)

    def test_version_empty_output_is_unknown(self):
        for stdout in ("", " \n\t"):
            with mock.patch.object(ompcli.subprocess, "run", return_value=self.done(0, stdout)):
                self.assertEqual(ompcli.version(), "unknown")

    def test_version_custom_timeout(self):
        with mock.patch.object(ompcli.subprocess, "run", return_value=self.done(0, "omp 1\n")) as run:
            self.assertEqual(ompcli.version(timeout=12), "omp 1")
        self.assertEqual(run.call_args.kwargs["timeout"], 12)

    def test_version_nonzero_exit(self):
        with mock.patch.object(ompcli.subprocess, "run", return_value=self.done(2, "", "fatal:\n bad")) as run:
            with self.assertRaisesRegex(RuntimeError, r"^omp --version exited 2: fatal: bad$"):
                ompcli.version()
        self.assertEqual(run.call_args.args[0], ["omp", "--version"])

    def test_version_timeout_includes_stderr_tail(self):
        exc = subprocess.TimeoutExpired(["omp", "--version"], 60, output=b"", stderr=b"hang\nup")
        with mock.patch.object(ompcli.subprocess, "run", side_effect=exc):
            with self.assertRaisesRegex(ompcli.OmpTimeout, r"^omp --version timed out after 60s: hang up$"):
                ompcli.version()


if __name__ == "__main__":
    unittest.main()
