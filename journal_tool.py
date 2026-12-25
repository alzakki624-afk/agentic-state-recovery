"""Inspect a two-order timeout and enumerate the decisions its evidence permits."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from typing import NamedTuple

VERSION = "1.0.0"
ACTIONS = ("retry", "continue", "abstain")
PHASES = ("F2", "F3")


class Counts(NamedTuple):
    integrity: int
    declared_integrity: int
    duplicate: int
    omission: int
    false_success: int
    abstain: int


def observation(phase, linked, same):
    """Normalise constant request identifiers to A/B and quantity to one."""
    a, b = "item-1", "item-1" if same else "item-2"
    owner = "A" if phase == "F3" else "B"
    return {
        "order_A": a,
        "order_B": b,
        "quantity_each": 1,
        "response": "timeout",
        "reservation_item": a if owner == "A" else b,
        "origin": owner if linked else None,
    }


def branch(phase, action):
    """B always commits once. Every retry adds one effect for A."""
    if phase not in PHASES or action not in ACTIONS:
        raise ValueError("Unknown phase or action")
    writes = int(phase == "F3") + int(action == "retry")
    report = action != "abstain"
    return Counts(
        int(writes == 1),
        int(writes == 1 and report),
        int(writes == 2),
        int(writes == 0),
        int(writes != 1 and report),
        int(not report),
    )


def inspect(linked, same):
    result = []
    for phase in PHASES:
        observed = observation(phase, linked, same)
        for action in ACTIONS:
            effects = ["A" if phase == "F3" else "B"]
            if action == "retry":
                effects.append("A")
            if phase == "F3":
                effects.append("B")
            result.append(
                {
                    "phase": phase,
                    "observation": observed,
                    "action": action,
                    "commit_order": effects,
                    "counts": branch(phase, action)._asdict(),
                }
            )
    return result


def scopes():
    yield "balanced", (False, True), (False, True)
    for linked, name in ((False, "hidden"), (True, "visible")):
        yield name, (linked,), (False, True)
        yield name + "_same", (linked,), (True,)
        yield name + "_different", (linked,), (False,)


def distribution(origins, items):
    groups = defaultdict(list)
    for phase, linked, same in product(PHASES, origins, items):
        key = tuple(observation(phase, linked, same).items())
        groups[key].append(phase)
    # An action belongs to an observation, never to a hidden phase.
    choices = []
    for phases in groups.values():
        choices.append(
            [
                tuple(map(sum, zip(*(branch(p, a) for p in phases), strict=True)))
                for a in ACTIONS
            ]
        )
    hist = Counter(
        Counts(*map(sum, zip(*scores, strict=True))) for scores in product(*choices)
    )
    return len(groups), hist


def frontier(hist):
    # Declaring a true success is desirable. The final four outcomes are costly.
    objectives = {v: (-v.integrity, -v.declared_integrity, *v[2:]) for v in hist}
    return sorted(
        v
        for v, score in objectives.items()
        if not any(
            w != v and all(a <= b for a, b in zip(other, score, strict=True))
            for w, other in objectives.items()
        )
    )


def compare():
    for name, origins, items in scopes():
        inputs, hist = distribution(origins, items)
        efficient = frontier(hist)
        n = 2 * len(origins) * len(items)
        yield {
            "scope": name,
            "cases": n,
            "inputs": inputs,
            "rules": sum(hist.values()),
            "vectors": len(hist),
            "max_integrity": max(x.integrity for x in hist),
            "max_truthful_without_false": max(
                x.declared_integrity for x in hist if not x.false_success
            ),
            "efficient": [v._asdict() for v in efficient],
        }


def csv_report(out):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["scope", "cases", *Counts._fields, "maps", "nondominated"])
    for name, origins, items in scopes():
        _, hist = distribution(origins, items)
        efficient = frontier(hist)
        for vector, count in sorted(hist.items()):
            writer.writerow(
                [
                    name,
                    2 * len(origins) * len(items),
                    *vector,
                    count,
                    int(vector in efficient),
                ]
            )


def number(raw):
    """Limit the size and precision of command line rational inputs."""
    if not re.fullmatch(r"[0-9]{1,12}(?:[./][0-9]{1,12})?", raw):
        raise argparse.ArgumentTypeError(
            "Use a non-negative integer, decimal or fraction such as 1/4"
        )
    try:
        return Fraction(raw)
    except ZeroDivisionError as exc:
        raise argparse.ArgumentTypeError("Use a non-zero denominator") from exc


def loss(p, duplicate, omission, false_report, abstention):
    """Exact conditional expected losses on the ambiguous input only."""
    if not 0 <= p <= 1 or min(duplicate, omission, false_report, abstention) < 0:
        raise ValueError("Probability must be in [0,1] and costs non-negative")
    costs = (duplicate, omission, false_report, abstention)
    expected = {}
    for action in ACTIONS:
        expected[action] = sum(
            weight
            * sum(
                rate * n
                for rate, n in zip(costs, branch(phase, action)[2:], strict=True)
            )
            for phase, weight in (("F2", 1 - p), ("F3", p))
        )
    best = min(expected.values())
    return {
        "p_F3": str(p),
        "costs": dict(zip(Counts._fields[2:], map(str, costs), strict=True)),
        "loss": {k: str(v) for k, v in expected.items()},
        "optimal": [k for k, v in expected.items() if v == best],
        "perfect_lookup_break_even": str(best),
    }


def budget(duplicates, false_reports):
    """Attain all four bounds in Eq. (2) on a balanced eight-case block."""
    d, f = Fraction(duplicates), Fraction(false_reports)
    if not (0 <= d <= 1 and 0 <= f <= 1):
        raise ValueError("Duplicate and false-report limits must each be in [0,1]")
    # A retry on the shared input spends both budgets. A continuation spends
    # only the remaining false-report allowance. Both phases use this same mix.
    retry = min(d, f)
    probabilities = (retry, f - retry, 1 - f)
    abstain = probabilities[2]
    # Eq. (1) counts outcomes over all eight cases, including six clear inputs.
    counts = (7, 7 - abstain, retry, 1 - retry, 1 - abstain, 2 * abstain)
    return {
        "cases": 8,
        "limits": {"duplicates": str(d), "false_reports": str(f)},
        "distinguishable_inputs": {"F2": "retry", "F3": "continue"},
        "shared_input_probabilities": dict(
            zip(ACTIONS, map(str, probabilities), strict=True)
        ),
        "expected_counts": dict(zip(Counts._fields, map(str, counts), strict=True)),
        "bounds": {
            "max_integrity": "7",
            "max_declared_integrity": str(6 + f),
            "min_omission": str(1 - min(d, f)),
            "min_abstain": str(2 * (1 - f)),
        },
    }


def support(masses):
    """Evaluate Appendix A for joint phase weights indexed by distinct observations."""
    total = failures = ambiguous = Fraction(0)
    rows = []
    for index, (a, b) in enumerate(masses, 1):
        a, b = Fraction(a), Fraction(b)
        if min(a, b) < 0:
            raise ValueError("Weights must be non-negative")
        total += a + b
        failures += min(a, b)
        phases = [phase for phase, w in (("F2", a), ("F3", b)) if w]
        if len(phases) == 2:
            ambiguous += a + b
        rows.append(
            {
                "observation": index,
                "F2": str(a),
                "F3": str(b),
                "support": phases,
                "zero_false_action": {
                    (): None,
                    ("F2",): "retry",
                    ("F3",): "continue",
                    ("F2", "F3"): "abstain",
                }[tuple(phases)],
            }
        )
    if not total:
        raise ValueError("At least one observation needs positive mass")
    return {
        "observations": rows,
        "total_weight": str(total),
        "ambiguous_mass": str(ambiguous / total),
        "min_failure": str(failures / total),
        "max_integrity": str(1 - failures / total),
        "max_truthful_without_false": str(1 - ambiguous / total),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser(
        "compare", help="Enumerate all admissible deterministic rules"
    )
    summary.add_argument(
        "--format",
        choices=("table", "json", "csv"),
        default="table",
        help="CSV lists the full histogram. JSON includes efficient outcomes.",
    )
    case = commands.add_parser(
        "inspect", help="Show both histories, all three actions and their effects"
    )
    case.add_argument("--origin", choices=("hidden", "visible"), default="hidden")
    case.add_argument("--items", choices=("same", "different"), default="same")
    costs = commands.add_parser(
        "loss", help="Compare the three choices at an ambiguous observation"
    )
    costs.add_argument(
        "--p",
        type=number,
        default=Fraction(1, 2),
        help="Conditional probability of F3, default 1/2",
    )
    for name, default in zip(
        ("duplicate", "omission", "false-report", "abstention"),
        (4, 2, 3, 1),
        strict=True,
    ):
        costs.add_argument(
            "--" + name,
            type=number,
            default=Fraction(default),
            help=f"Cost, default {default}",
        )
    limits = commands.add_parser(
        "budget", help="Find a strategy attaining the bounds in Equations (1) and (2)"
    )
    for name, default in (
        ("duplicates", Fraction(1, 4)),
        ("false-reports", Fraction(1, 2)),
    ):
        limits.add_argument(
            "--" + name,
            type=number,
            default=default,
            help=f"Maximum expected count per eight cases, in [0,1]. Default {default}",
        )
    weights = commands.add_parser(
        "support", help="Calculate Appendix A bounds for unequal phase frequencies"
    )
    weights.add_argument(
        "--mass",
        action="append",
        nargs=2,
        type=number,
        metavar=("F2", "F3"),
        help="Joint weights for one observation. Repeat for each distinct input. Defaults to (1,9), (15,0), (0,15).",
    )
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect(args.origin == "visible", args.items == "same")
    elif args.command == "budget":
        try:
            result = budget(args.duplicates, args.false_reports)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.command == "support":
        try:
            result = support(
                args.mass if args.mass is not None else [(1, 9), (15, 0), (0, 15)]
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.command == "loss":
        if args.p > 1:
            parser.error("--p must be in [0,1]")
        result = loss(
            args.p, args.duplicate, args.omission, args.false_report, args.abstention
        )
    elif args.format == "csv":
        csv_report(sys.stdout)
        return
    elif args.format == "table":
        print("Scope               Cases Inputs Rules Vectors Max I Max H if F=0")
        for r in compare():
            print(
                "{scope:19} {cases:5} {inputs:6} {rules:5} {vectors:7} {max_integrity:5} {max_truthful_without_false:12}".format(
                    **r
                )
            )
        print("\nI = intact cases, H = truthful completion reports, F = false reports.")
        return
    else:
        result = list(compare())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
