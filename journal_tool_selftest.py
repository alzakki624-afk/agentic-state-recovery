"""Offline checks of the reservation tool. Run with python journal_tool_selftest.py."""

import csv
import io
import json
import subprocess
import sys
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

# Isolated Python (-I) omits the script directory. Import the adjacent copy.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import journal_tool as tool


class ToolTests(unittest.TestCase):
    def test_history_visibility(self):
        for linked in (True, False):
            for same in (True, False):
                records = tool.inspect(linked, same)
                self.assertEqual(len(records), 6)
                self.assertEqual(
                    records[0]["observation"] == records[3]["observation"],
                    not (linked or not same),
                )
                for row in records:
                    self.assertNotIn("phase", row["observation"])
                    self.assertEqual(row["commit_order"].count("B"), 1)
                    self.assertEqual(
                        row["counts"]["integrity"],
                        int(row["commit_order"].count("A") == 1),
                    )

    def test_six_branches(self):
        expected = [
            (1, 1, 0, 0, 0, 0),
            (0, 0, 0, 1, 1, 0),
            (0, 0, 0, 1, 0, 1),
            (0, 0, 1, 0, 1, 0),
            (1, 1, 0, 0, 0, 0),
            (1, 0, 0, 0, 0, 1),
        ]
        self.assertEqual(
            [tool.branch(p, a) for p in tool.PHASES for a in tool.ACTIONS], expected
        )

    def test_full_enumeration(self):
        n, h = tool.distribution((False, True), (False, True))
        self.assertEqual((n, sum(h.values()), len(h)), (7, 2187, 201))
        self.assertEqual(sum(k for v, k in h.items() if v.integrity == 7), 24)
        self.assertEqual(
            set(tool.frontier(h)),
            {(7, 7, 1, 0, 1, 0), (7, 7, 0, 1, 1, 0), (7, 6, 0, 1, 0, 2)},
        )
        for i, j, d, o, f, t in h:
            self.assertEqual((i + d + o, j + f + t), (8, 8))
            self.assertLessEqual(i, 7)
            self.assertLessEqual(j, 6 + f)
            self.assertLessEqual(d, f)
            self.assertGreaterEqual(t, 2 * (1 - f))

    def test_information_changes_bound(self):
        reports = {
            r["scope"]: (r["max_integrity"], r["max_truthful_without_false"])
            for r in tool.compare()
        }
        self.assertEqual(
            reports,
            {
                "balanced": (7, 6),
                "hidden": (3, 2),
                "visible": (4, 4),
                "hidden_same": (1, 0),
                "visible_same": (2, 2),
                "hidden_different": (2, 2),
                "visible_different": (2, 2),
            },
        )

    def test_csv_counts(self):
        output = io.StringIO()
        tool.csv_report(output)
        rows = list(csv.DictReader(output.getvalue().splitlines()))
        self.assertEqual(len(rows), 291)
        self.assertEqual(
            sum(int(r["maps"]) for r in rows if r["scope"] == "balanced"), 2187
        )

    def test_costs_and_ties(self):
        for p, winner, threshold in [
            ("0", "retry", "0"),
            ("0.1", "retry", "7/10"),
            ("1/2", "abstain", "2"),
            ("1", "continue", "0"),
        ]:
            result = tool.loss(Fraction(p), 4, 2, 3, 1)
            self.assertEqual(result["optimal"], [winner])
            self.assertEqual(result["perfect_lookup_break_even"], threshold)
        self.assertEqual(
            tool.loss(Fraction(1, 2), 0, 0, 0, 0)["optimal"], list(tool.ACTIONS)
        )

    def test_budget_grid(self):
        # Compute outcomes directly from actions on all eight branches.
        # Each of the three deterministic rules resolves the six clear inputs.
        rules = []
        for action in tool.ACTIONS:
            block = [tool.branch("F2", "retry"), tool.branch("F3", "continue")] * 3 + [
                tool.branch(phase, action) for phase in tool.PHASES
            ]
            rules.append(tuple(map(sum, zip(*block, strict=True))))
        grid = [Fraction(k, 20) for k in range(21)]
        mixtures = {}
        for r, c in product(grid, repeat=2):
            if r + c > 1:
                continue
            weights = (r, c, 1 - r - c)
            mixtures[weights] = tool.Counts(
                *(
                    sum(w * n for w, n in zip(weights, column, strict=True))
                    for column in zip(*rules, strict=True)
                )
            )
        self.assertEqual(len(mixtures), 231)
        for d, f in product(grid, repeat=2):
            with self.subTest(duplicates=d, false_reports=f):
                feasible = [
                    x
                    for x in mixtures.values()
                    if x.duplicate <= d and x.false_success <= f
                ]
                result = tool.budget(d, f)
                weights = tuple(
                    Fraction(result["shared_input_probabilities"][a])
                    for a in tool.ACTIONS
                )
                observed = mixtures[weights]
                self.assertIn(observed, feasible)
                self.assertEqual(
                    result["expected_counts"],
                    {key: str(n) for key, n in observed._asdict().items()},
                )
                optima = {
                    "max_integrity": max(x.integrity for x in feasible),
                    "max_declared_integrity": max(
                        x.declared_integrity for x in feasible
                    ),
                    "min_omission": min(x.omission for x in feasible),
                    "min_abstain": min(x.abstain for x in feasible),
                }
                self.assertEqual(
                    result["bounds"], {k: str(v) for k, v in optima.items()}
                )
                self.assertEqual(
                    (
                        observed.integrity,
                        observed.declared_integrity,
                        observed.omission,
                        observed.abstain,
                    ),
                    tuple(optima.values()),
                )

    def test_budget_example(self):
        result = json.loads(
            self.cli("budget", "--duplicates", "1/4", "--false-reports", "1/2").stdout
        )
        self.assertEqual(result, json.loads(self.cli("budget").stdout))
        self.assertEqual(
            result["distinguishable_inputs"], {"F2": "retry", "F3": "continue"}
        )
        self.assertEqual(
            result["shared_input_probabilities"],
            {"retry": "1/4", "continue": "1/4", "abstain": "1/2"},
        )
        self.assertEqual(
            result["expected_counts"],
            {
                "integrity": "7",
                "declared_integrity": "13/2",
                "duplicate": "1/4",
                "omission": "3/4",
                "false_success": "1/2",
                "abstain": "1",
            },
        )
        off_grid = json.loads(
            self.cli("budget", "--duplicates", "2/7", "--false-reports", "0.8").stdout
        )
        self.assertEqual(
            off_grid["shared_input_probabilities"],
            {"retry": "2/7", "continue": "18/35", "abstain": "1/5"},
        )

    def test_budget_domain(self):
        for d, f in [(-1, 0), (1, -1), (2, 1), (0, 2)]:
            with self.assertRaises(ValueError):
                tool.budget(d, f)

    def test_support_exhaustive(self):
        # Enumerate decisions directly for all 728 nonempty three-observation tables.
        checked = 0
        for weights in product(range(3), repeat=6):
            total = sum(weights)
            if not total:
                continue
            rows = list(zip(weights[::2], weights[1::2], strict=True))
            min_errors = total
            max_truth = 0
            for rule in product(("retry", "continue", "abstain"), repeat=3):
                errors = false = truth = 0
                for action, (f2, f3) in zip(rule, rows, strict=True):
                    errors += f3 if action == "retry" else f2
                    if action == "retry":
                        truth += f2
                        false += f3
                    if action == "continue":
                        truth += f3
                        false += f2
                min_errors = min(errors, min_errors)
                if not false:
                    max_truth = max(truth, max_truth)
            result = tool.support(rows)
            self.assertEqual(
                Fraction(result["min_failure"]), Fraction(min_errors, total), rows
            )
            self.assertEqual(
                Fraction(result["max_integrity"]), 1 - Fraction(min_errors, total), rows
            )
            self.assertEqual(
                Fraction(result["max_truthful_without_false"]),
                Fraction(max_truth, total),
                rows,
            )
            checked += 1
        self.assertEqual(checked, 728)

    def test_support_empty(self):
        for invalid in ([], [(0, 0)], [(0, 0), (0, 0)], [(1, 1), (-1, 2)]):
            with self.assertRaises(ValueError):
                tool.support(invalid)

    def test_support_example(self):
        result = json.loads(self.cli("support").stdout)
        self.assertEqual(result["min_failure"], "1/40")
        self.assertEqual(result["max_integrity"], "39/40")
        self.assertEqual(result["max_truthful_without_false"], "3/4")
        self.assertEqual(
            [r["zero_false_action"] for r in result["observations"]],
            ["abstain", "retry", "continue"],
        )
        scaled = json.loads(
            self.cli(
                "support",
                "--mass",
                "1/10",
                "0.9",
                "--mass",
                "1.5",
                "0",
                "--mass",
                "0",
                "3/2",
                "--mass",
                "0",
                "0",
            ).stdout
        )
        self.assertEqual(scaled["total_weight"], "4")
        self.assertEqual(scaled["observations"][-1]["support"], [])
        self.assertIsNone(scaled["observations"][-1]["zero_false_action"])
        for key in (
            "min_failure",
            "max_integrity",
            "max_truthful_without_false",
            "ambiguous_mass",
        ):
            self.assertEqual(result[key], scaled[key])

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(HERE / "journal_tool.py"), *args],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )

    def test_cli(self):
        for args in [
            ("loss", "--p", "1/2"),
            ("inspect", "--items", "different"),
            ("compare", "--format", "json"),
        ]:
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout))

    def test_invalid_input(self):
        for args in [
            ("budget", "--duplicates", "5/4"),
            ("budget", "--false-reports", "1.01"),
            ("budget", "--duplicates", "-1"),
            ("budget", "--false-reports", "1/0"),
            ("loss", "--p", "1.1"),
            ("loss", "--p", "1/0"),
            ("loss", "--duplicate", "-1"),
            ("loss", "--p", "nan"),
            ("inspect", "--items", "unknown"),
            ("support", "--mass", "0", "0"),
            ("support", "--mass", "0"),
            ("support", "--mass", "-1", "2"),
        ]:
            result = self.cli(*args)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
