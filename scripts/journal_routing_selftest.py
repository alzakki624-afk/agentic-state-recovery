"""Regression and missing-data checks for the retrospective routing analysis."""

import csv
import unittest

import journal_routing as routing


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = routing.check()
        with (routing.DATA / "validation-v1.csv").open(
            encoding="utf-8-sig", newline=""
        ) as src:
            cls.rows = [r for r in csv.DictReader(src) if r["study"] == "lifecycle"]

    def test_sensitivity_to_additional_variants(self):
        for batch in self.report["batches"].values():
            core = batch["excluding_eight_variants"]
            self.assertEqual(len(core), 16)
            for row in core:
                self.assertEqual(row["blocks"], 183)
                self.assertEqual(row[routing.INTEGRITY], 174)
                self.assertEqual(row["duplicate_side_effect"], 0)
                self.assertEqual(
                    row["false_success"], 9 * (routing.COMPOSITE in row["C4_targets"])
                )

    def test_assignments(self):
        self.assertTrue(self.report["replay_agreement"])
        for batch in self.report["batches"].values():
            assignments = batch["assignments"]
            self.assertEqual(len(assignments), 16)
            self.assertEqual(len({frozenset(a["C4_targets"]) for a in assignments}), 16)
            # The disjoint targets give additive changes relative to C3.
            for row in assignments:
                targets = set(row["C4_targets"])
                self.assertTrue(targets <= set(routing.WRITES))
                self.assertEqual(row["blocks"], 191)
                self.assertEqual(
                    row[routing.INTEGRITY], 181 + ("reserve_inventory" in targets)
                )
                self.assertEqual(
                    row["false_success"], 9 * ("reserve_and_record" in targets)
                )
                self.assertEqual(
                    row["duplicate_side_effect"],
                    int("reserve_inventory" not in targets),
                )
                self.assertEqual(row["omission"], 191 - row[routing.INTEGRITY])
                self.assertEqual(
                    row["declared_success"],
                    row[routing.INTEGRITY] + row["false_success"],
                )
                self.assertEqual(
                    row["attempts"],
                    1242
                    + sum(
                        {
                            "reserve_inventory": -19,
                            "emit_notification": -18,
                            "set_order_status": -18,
                            "reserve_and_record": 2,
                        }[t]
                        for t in targets
                    ),
                )
            info = batch["summary"]
            self.assertEqual(info["at_max_integrity"], 8)
            self.assertEqual(info["at_max_integrity_without_false_success"], 4)
            self.assertEqual(info["minimum_attempts"], 1187)
            self.assertEqual(
                info["C4_targets_at_minimum_attempts"], [list(routing.SINGLE)]
            )

    def test_paired_outcomes(self):
        for batch in self.report["batches"].values():
            self.assertEqual(
                [v["blocks"] for v in batch["common_support"].values()], [89] * 6
            )
            self.assertEqual(batch["common_support"]["C5"]["duplicate_side_effect"], 10)
            diff = batch["total"]["comparisons"]["routed_minus_C3"]
            self.assertEqual(
                diff["paired_integrity"],
                {"both": 181, "gain": 1, "loss": 0, "neither": 9},
            )
            self.assertEqual(
                diff["paired_attempts"], {"fewer": 57, "same": 133, "more": 1}
            )
            self.assertEqual(diff["delta"]["attempts"], -55)
            self.assertEqual(
                batch["by_operation"]["reserve_and_record"]["policies"]["routed"][
                    "omission"
                ],
                9,
            )

    def test_bad_input(self):
        first, *rest = self.rows
        for rows in (
            rest,
            [r for r in rest if r["block"] != first["block"]],
            [*self.rows, dict(first, run_id="different")],
            [dict(first, declared_success=""), *rest],
            [dict(first, seed="901"), *rest],
        ):
            with self.assertRaises(ValueError):
                routing.read_blocks("validation-v1", rows)


if __name__ == "__main__":
    unittest.main()
