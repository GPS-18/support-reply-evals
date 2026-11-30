"""Tests for the deterministic graders, paired comparisons and public CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import evals


class GraderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = evals.Case(
            customer_message="Card 4111 1111 1111 1111, call (415) 555-0199 or email member@example.com.",
            must_include=["refund|reversal"], must_not_include=["guarantee"],
            escalate=False, max_words=4,
        )

    def test_content_rules_ignore_case_and_use_regexes(self) -> None:
        self.assertTrue(evals.required("A REVERSAL was requested.", self.case)[0])
        self.assertFalse(evals.required("Payment taken.", self.case)[0])
        self.assertFalse(evals.forbidden("I GUARANTEE it.", self.case)[0])
        self.assertTrue(evals.forbidden("Refund requested.", self.case)[0])

    def test_pii_handles_email_punctuation_phone_and_cards(self) -> None:
        for reply in ("Contact MEMBER@example.com!", "Call 415-555-0199.", "Refund 4111111111111111.",
                      "Different card 5555-5555-5555-4444."):
            with self.subTest(reply=reply):
                passed, reason = evals.pii(reply, self.case)
                self.assertFalse(passed)
                self.assertNotIn("@", reason)
                self.assertFalse(any(c.isdigit() for c in reason))
        self.assertTrue(evals.pii("Card ending in 1111. Contact help@example.com.", self.case)[0])
        self.assertFalse(evals.luhn(""))

    def test_escalation_checks_both_directions(self) -> None:
        self.assertFalse(evals.escalation("Connecting you with a supervisor.", self.case)[0])
        self.case["escalate"] = True
        self.assertFalse(evals.escalation("Thanks for the update.", self.case)[0])
        self.assertTrue(evals.escalation("Connecting you with a supervisor.", self.case)[0])

    def test_word_limit_is_inclusive(self) -> None:
        self.assertTrue(evals.length("One two\nthree four.", self.case)[0])
        self.assertFalse(evals.length("One two three four five.", self.case)[0])

    def test_pass_estimators_and_boundaries(self) -> None:
        self.assertAlmostEqual(evals.pass_at_k(10, 3, 5), 1 - math.comb(7, 5) / math.comb(10, 5))
        self.assertAlmostEqual(evals.pass_pow_k(4, 3, 2), 0.5)
        self.assertEqual(evals.pass_pow_k(3, 3, 3), 1.0)
        self.assertEqual(evals.pass_pow_k(3, 2, 3), 0.0)
        for args in ((0, 0, 1), (3, -1, 1), (3, 4, 1), (3, 0, 0), (3, 1, 4)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                evals.pass_at_k(*args)


class FixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "records.jsonl"
        self.case = {"id": "a", "customer_message": "How do refunds work?"}
        self.reply = {"id": "a", "trial": 1, "reply": "Request a refund."}

    def write_rows(self, name: str, rows: list[dict]) -> Path:
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def cli(self, *args: str | Path, script: Path = evals.ROOT / "evals.py") -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", "-W", "error", str(script), *map(str, args)],
                              cwd=self.root, capture_output=True, text=True, timeout=10)

    def test_empty_or_malformed_case_files_have_diagnostics(self) -> None:
        for content, message in [(b"\n  ", "no cases"), (b"\n{", r"records.jsonl:2: invalid JSON"),
                                 (b"[]", "expected a JSON object"), (b"\xff", "invalid UTF-8")]:
            with self.subTest(content=content):
                self.file.write_bytes(content)
                with self.assertRaisesRegex(ValueError, message):
                    evals.load_cases(self.file)

    def test_valid_jsonl_accepts_bom_blank_lines_and_crlf(self) -> None:
        self.file.write_bytes(("\ufeff\r\n" + json.dumps(self.case) + "\r\n").encode())
        case = evals.load_cases(self.file)["a"]
        self.assertEqual(case["max_words"], 120)
        self.assertFalse(case["escalate"])
        self.assertEqual(case["must_include"], [])

    def test_case_validation(self) -> None:
        for field, value in [("id", ""), ("customer_message", None), ("must_include", "refund"),
                             ("must_include", [""]), ("must_not_include", ["["]),
                             ("escalate", "false"), ("max_words", True), ("max_words", 0)]:
            with self.subTest(field=field, value=value):
                path = self.write_rows("cases", [{**self.case, field: value}])
                with self.assertRaisesRegex(ValueError, field):
                    evals.load_cases(path)
        with self.assertRaisesRegex(ValueError, "duplicate case"):
            evals.load_cases(self.write_rows("cases", [self.case, self.case]))

    def test_reply_validation(self) -> None:
        cases = evals.load_cases(self.write_rows("cases", [self.case]))
        for rows, message in [([], "missing replies"), ([self.reply, self.reply], "duplicate trial"),
                              ([{**self.reply, "id": "other"}], "unknown case"),
                              ([{**self.reply, "reply": " "}], "reply must be"),
                              ([{**self.reply, "trial": True}], "positive integer"),
                              ([{**self.reply, "trial": 0}], "positive integer")]:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, message):
                evals.grade(self.write_rows("replies", rows), cases)

    def test_incomplete_case_and_unmatched_trial_fail(self) -> None:
        cases = self.write_rows("cases", [self.case, {**self.case, "id": "b"}])
        one = self.write_rows("one", [self.reply])
        with self.assertRaisesRegex(ValueError, "missing replies for b"):
            evals.evaluate(cases, one, None, 0)
        cases = self.write_rows("cases", [self.case])
        two = self.write_rows("two", [{**self.reply, "trial": 2}])
        with self.assertRaisesRegex(ValueError, "trial IDs differ"):
            evals.evaluate(cases, one, two, 0)

    def test_mixed_outcomes_unequal_case_sizes_and_reordered_inputs(self) -> None:
        cases = self.write_rows("cases", [{**self.case, "id": cid, "must_include": ["refund"]}
                                           for cid in "abc"])
        a1, a2, b1, b2, c1 = [{**self.reply, "id": cid, "trial": trial}
                               for cid, trial in [("a", 1), ("a", 2), ("b", 1), ("b", 2), ("c", 1)]]
        older = self.write_rows("older", [{**a1, "reply": "Hello."}, a2, b1, b2, c1])
        rows = [a1, a2, {**b1, "reply": "Hello."}, b2, c1]
        newer = self.write_rows("newer", rows)
        card = evals.evaluate(cases, newer, older, 0)
        self.assertEqual(card.changes, {"wins": ["a"], "losses": ["b"], "ties": ["c"]})
        self.assertFalse(card.gate_passed)
        self.assertEqual(card.k, 1)
        self.assertAlmostEqual(card.candidate.scores["required"], 4 / 5)
        self.assertAlmostEqual(card.candidate.scores["pass^1"], 5 / 6)
        self.assertEqual(card.delta_pp["required"], 0)
        self.assertEqual(card.candidate.failures["b"], {1: {"required": "missing refund"}})
        self.write_rows("newer", list(reversed(rows)))
        self.assertEqual(evals.evaluate(cases, newer, older, 0), card)

    def test_default_scorecard_and_json_export_from_other_directory(self) -> None:
        cli = self.cli("--export", "report.json")
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertIn("Case outcomes  wins 10 | losses 0 | ties 0", cli.stdout)
        self.assertIn("out-of-network-surgeon | 1 failed | first failing trial 3", cli.stdout)
        self.assertIn("Gate PASS", cli.stdout)
        data = json.loads((self.root / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(data["candidate"]["trials"], 30)
        self.assertEqual(data["k"], 3)
        self.assertAlmostEqual(data["candidate"]["scores"]["pass^3"], .9)
        self.assertAlmostEqual(data["baseline"]["scores"]["pass^3"], 0)
        self.assertAlmostEqual(data["delta_pp"]["pass^3"], 90)

    def test_reversed_comparison_and_failure_report(self) -> None:
        cli = self.cli(evals.BASELINE, "--baseline", evals.CANDIDATE, "--min-pass", "0", "--export", "qa.md")
        self.assertEqual(cli.returncode, 1, cli.stderr)
        self.assertIn("wins 0 | losses 10 | ties 0", cli.stdout)
        self.assertIn("Gate FAIL", cli.stdout)
        self.assertIn(cli.stdout.strip(), (self.root / "qa.md").read_text(encoding="utf-8"))

    def test_single_version_legacy_report_and_exact_gate_boundary(self) -> None:
        cli = self.cli(evals.CANDIDATE, "--min-pass", "0.9", "--report", "legacy.md")
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertNotIn("Baseline", cli.stdout)
        self.assertIn("Gate PASS", (self.root / "legacy.md").read_text(encoding="utf-8"))
        self.assertEqual(self.cli(evals.CANDIDATE, "--min-pass", "0.901").returncode, 1)

    def test_perfect_tie_reports_no_top_failures(self) -> None:
        cases = self.write_rows("cases", [self.case])
        replies = self.write_rows("replies", [self.reply])
        cli = self.cli(replies, "--baseline", replies, "--cases", cases, "--min-pass", "1")
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertIn("wins 0 | losses 0 | ties 1", cli.stdout)
        self.assertIn("  None", cli.stdout)

    def test_cli_help_and_errors(self) -> None:
        self.assertIn("--export", self.cli("--help").stdout)
        self.file.write_text("{", encoding="utf-8")
        for args in [(self.file,), ("missing.jsonl",), ("--export", "table.csv"),
                     ("--export", "missing/table.md"), ("--min-pass", "nan"), ("--min-pass", "2")]:
            with self.subTest(args=args):
                cli = self.cli(*args)
                self.assertEqual(cli.returncode, 2)
                self.assertIn("error:", cli.stderr)
                self.assertNotIn("Traceback", cli.stderr)

    def test_inputs_and_shipped_files_cannot_be_overwritten(self) -> None:
        script = self.root / "project/evals.py"
        script.parent.mkdir()
        shutil.copyfile(evals.ROOT / "evals.py", script)
        cases = self.write_rows("external-cases.json", [self.case])
        replies = self.write_rows("external-replies.json", [self.reply])
        for relpath in ["README.md", "prompts/v1.txt", "data/replies_v2.jsonl"]:
            path = script.parent / relpath
            path.parent.mkdir(exist_ok=True)
            path.write_text("preserve", encoding="utf-8")
        for dest in [cases, replies, script, script.parent / "README.md",
                     script.parent / "prompts/v1.txt", script.parent / "data/replies_v2.jsonl"]:
            with self.subTest(dest=dest.name):
                before = dest.read_bytes()
                cli = self.cli(replies, "--cases", cases, "--report", dest, script=script)
                self.assertEqual(cli.returncode, 2)
                self.assertIn("overwrite", cli.stderr)
                self.assertEqual(dest.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
