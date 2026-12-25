"""Independent finite checks of the loss and support arguments in Appendix A."""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    tables = 0
    for counts in product(range(3), repeat=6):
        if not sum(counts):
            continue
        # Each observation has an F2 mass and an F3 mass. Work with counts,
        # so dividing through by the sum gives the probability statement.
        observations = list(zip(counts[::2], counts[1::2], strict=True))
        outcomes = []
        for rule in product("RCS", repeat=3):
            errors = truthful = false = 0
            for act, (x, y) in zip(rule, observations, strict=True):
                errors += y if act == "R" else x
                truthful += x * (act == "R") + y * (act == "C")
                false += y * (act == "R") + x * (act == "C")
            outcomes.append((errors, truthful, false))
        assert min(e for e, h, f in outcomes) == sum(min(x, y) for x, y in observations)
        assert max(h for e, h, f in outcomes if not f) == sum(
            x + y for x, y in observations if not x * y
        )
        tables += 1
    costs = []
    for p in (Fraction(1, 2), Fraction(1, 10)):
        # From the six branches directly, conditional on the shared input.
        f2 = (0, 2 + 3, 2 + 1)
        f3 = (4 + 3, 0, 1)
        values = [(1 - p) * a + p * b for a, b in zip(f2, f3, strict=True)]
        assert values == [p * 7, (1 - p) * 5, 1 + 2 * (1 - p)]
        costs.append(
            {
                "p": str(p),
                "expected_loss_RCS": list(map(float, values)),
                "buy_at_one": min(values) > 1,
            }
        )
    assert [c["buy_at_one"] for c in costs] == [True, False]
    triples = ("000", "011", "101", "110")
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert len({v[i] + v[j] for v in triples}) == 4
    assert all(
        sum(x[1:] == suffix for x in triples) == 1
        for suffix in ("00", "01", "10", "11")
    )
    return {
        "nonempty_frequency_tables": tables,
        "rules_per_table": 27,
        "counts_per_cell": [0, 1, 2],
        "support_formula_checks": tables * 2,
        "illustrative_costs": costs,
        "pairwise_counterexample": triples,
        "scope": "Finite checks of deductions. No estimates of event frequency or field costs.",
    }


if __name__ == "__main__":
    report = check()
    print(json.dumps(report, indent=2))
