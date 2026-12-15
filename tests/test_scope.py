"""Offline tests for omp_tps.scope: matching, targets, and reasoning effort."""

import io
import unittest
from contextlib import redirect_stderr
from unittest import mock

from support import MATCH_CATALOG, FakeOmp, model, ns
from omp_tps import render, scope


class MatchesTest(unittest.TestCase):
    def check(self, pattern, expected):
        self.assertEqual(scope.matches(pattern, MATCH_CATALOG), expected, pattern)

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

    def run_targets(self, args, enabled_scope=(), roles=None, catalog=None):
        fake = FakeOmp(catalog or self.CATALOG, enabled_scope, roles)
        err = io.StringIO()
        with mock.patch.object(scope, "omp", fake), redirect_stderr(err):
            selected, catalog = scope.targets(args)
        return selected, catalog, err.getvalue(), fake.calls

    def test_embedding_filter_is_by_name_not_context(self):
        selected, catalog, err, calls = self.run_targets(ns(all_=True))
        self.assertEqual(list(selected), ["p/alpha", "p/beta", "q/flash-one", "q/flash-two"])
        self.assertIn("Skipped 2 embedding/rerank rows: q/gemini-embedding-2, q/rr", err)
        self.assertEqual(calls, [("models",)])
        self.assertEqual(render.format_ctx(catalog["p/beta"]), "—")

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

    def test_scope_literal_effort_precedence(self):
        catalog = [model("p/x"), model("p/x:free")]
        selected, _, err, _ = self.run_targets(ns(), ["p/x:free", "p/x:none"], catalog=catalog)
        self.assertEqual(selected, {"p/x:free": None, "p/x": "none"})
        self.assertEqual(err, "")


class ReasoningTest(unittest.TestCase):
    def test_reasoning(self):
        m = model("p/a")
        self.assertEqual(scope.reasoning(m, None),
                         ("high", "script default: omp models --json discloses no per-model default"))
        self.assertEqual(scope.reasoning(m, "medium"), ("medium", "configured in scope"))
        self.assertEqual(scope.reasoning(m, "none"), ("off", "configured in scope"))
        self.assertEqual(scope.reasoning(m, "auto")[0], "default")
        self.assertEqual(scope.reasoning(m, "inherit")[0], "default")
        self.assertEqual(scope.reasoning(m, "auto"),
                         ("default", "scope :auto: no effort sent, as omp bench does for :auto"))
        self.assertEqual(scope.reasoning(m, "inherit"),
                         ("default", "scope :inherit: no effort sent, as omp bench does for :inherit"))
        self.assertEqual(scope.reasoning(model("p/b", thinking=()), "high"),
                         ("none", "model has no effort control"))


if __name__ == "__main__":
    unittest.main()
