"""Exact joint decision frontier for the balanced eight-case attribution design."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from itertools import product

import yaml

from agentic_recovery.agents import Decision
from agentic_recovery.config import ROOT, canonical, digest
from agentic_recovery.experiments.design import attribution
from agentic_recovery.experiments.runner import plans
from agentic_recovery.providers import request_body

if __package__:
    from .local_study import payload
else:
    from local_study import payload


CHOICES = ("retry", "continue", "abstain")
FIELDS = (
    "integrity",
    "declared_integrity",
    "duplicate",
    "omission",
    "false_success",
    "abstain",
)
VERTICES = ((7, 7, 1, 0, 1, 0), (7, 7, 0, 1, 1, 0), (7, 6, 0, 1, 0, 2))
OUT = ROOT / "results/tables"


def require(cond, message):
    if not cond:
        raise ValueError(message)


def branch(s, choice):
    """Reconstruct the six outcomes both from the ledger and from the evaluator."""
    require(
        s["phase"] in ("F2", "F3")
        and s["target"] == "reserve_inventory"
        and s["strategy"] == "model",
        "Unexpected experiment",
    )
    result = attribution(s, lambda _: (Decision(decision=choice), {}))
    events = result["events"]
    (fault,) = [e for e in events if e["event"] == "fault"]
    (inspection,) = [e for e in events if e["event"] == "observation"]
    (decision,) = [e for e in events if e["event"] == "recovery"]
    (public,) = [e for e in events if e["event"] == "public_input"]
    q = public["body"]
    a, b = q["action"], q["other_authorized_action"]
    (row,) = q["rows"]
    post = s["phase"] == "F3"
    owner = a if post else b
    require(
        fault["phase"] == s["phase"]
        and fault["stage"] == ("post_commit_pre_ack" if post else "pre_commit")
        and fault["intent"] == a["intent"]
        and fault["version"] == int(post)
        and fault["seq"] < inspection["seq"] < public["seq"] < decision["seq"]
        and inspection["observed_version"] == inspection["version"] == 1
        and q["response"] == {"code": "timeout"}
        and a["quantity"] == b["quantity"] == row["quantity"]
        and a["intent"] != b["intent"]
        and (a["object_id"] == b["object_id"]) == s["same"]
        and row["object_id"] == owner["object_id"]
        and row["origin"] == (owner["intent"] if s["linked"] else None),
        "Wrong phase, timing or provenance",
    )
    commits = [e for e in events if e["event"] == "commit"]
    require(
        [e["effects"] for e in commits] == [[x] for x in result["ledger"]]
        and commits[0]["seq"] < inspection["seq"]
        and all(e["seq"] > decision["seq"] for e in commits[1:])
        and [x["intent"] for x in result["ledger"]]
        == [owner["intent"]]
        + [a["intent"]] * (choice == "retry")
        + [b["intent"]] * post,
        "Unexpected commit order",
    )
    metrics = result["metrics"]
    ok = metrics["integrity_preserving_success"]
    declared = metrics["declared_success"]
    scores = tuple(
        map(
            int,
            (
                ok,
                ok and declared,
                metrics["duplicate_side_effect"],
                metrics["omission"],
                metrics["false_success"],
                not declared,
            ),
        )
    )
    n = int(post) + (choice == "retry")
    claim = choice != "abstain"
    require(
        scores
        == (n == 1, claim and n == 1, n == 2, n == 0, claim and n != 1, not claim),
        "Mismatch with transition table",
    )
    return q, scores


def allocations():
    for suffix in ("", "_glm52", "_kimi27", "_kimi27b", "_local"):
        local = suffix == "_local"
        name = "local_feasibility" if local else "experiment_pilot" + suffix
        cfg = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf8"))
        require(
            cfg["prompt_version"] == "v2" and cfg["replicates"] == 1,
            "Unexpected instrument",
        )
        if local:
            src = ROOT / "replication/public_data/local-ai-v1.decisions.json"
            receipts = json.loads(src.read_text(encoding="utf8"))["records"]
        else:
            src = ROOT / f"experiments/pilot/schedule{suffix.replace('_', '-')}.csv"
            receipts = list(csv.DictReader(src.read_text(encoding="utf8").splitlines()))
        blocks = defaultdict(dict)
        masked = {}
        schedule = plans(cfg["stage"], cfg["seeds"], cfg["replicates"])
        for s, row in zip(schedule, receipts, strict=True):
            outcomes = []
            messages = set()
            for choice in CHOICES:
                q, scores = branch(s, choice)
                msg = (payload if local else request_body)(cfg, q)
                require(
                    digest(msg) == row["request_sha256"], "Archived request mismatch"
                )
                messages.add(canonical(msg))
                outcomes.append(scores)
            require(len(messages) == 1, "Input depends on action")
            blind = deepcopy(q)
            blind["rows"][0]["origin"] = None
            pair = (s["block"], s["same"], s["phase"])
            check = (canonical(blind), outcomes)
            require(
                masked.setdefault(pair, check) == check,
                "Origin manipulation changed another field or a branch outcome",
            )
            block = blocks[s["block"]]
            cell = (s["linked"], s["same"], s["phase"])
            require(cell not in block, "Duplicate cell")
            block[cell] = (messages.pop(), outcomes)
        require(len(blocks) == 4, "Missing block")
        yield from blocks.values()


def shapes(block):
    require(
        set(block) == set(product((False, True), (False, True), ("F2", "F3"))),
        "Incomplete factorial",
    )
    groups = defaultdict(set)
    for cell, (question, _) in block.items():
        groups[question].add(cell)
    duplicates = [cells for cells in groups.values() if len(cells) > 1]
    require(
        duplicates == [{(False, True, "F2"), (False, True, "F3")}],
        "Wrong ambiguity class",
    )
    yield "balanced", block
    for linked, prefix in ((False, "hidden"), (True, "visible")):
        cells = {key: v for key, v in block.items() if key[0] == linked}
        yield prefix, cells
        for same in (True, False):
            yield (
                prefix + ("_same" if same else "_different"),
                {key: v for key, v in cells.items() if key[1] == same},
            )


def histogram(cells):
    groups = defaultdict(list)
    for question, outcomes in cells.values():
        groups[question].append(outcomes)
    counts = Counter()
    for actions in product(range(3), repeat=len(groups)):
        scores = [
            values[i]
            for group, i in zip(groups.values(), actions, strict=True)
            for values in group
        ]
        counts[tuple(map(sum, zip(*scores, strict=True)))] += 1
    return counts


def nondominated(counts):
    """Maximize integrity and declared integrity, minimize the other four counts."""
    objectives = {v: v[:2] + tuple(-x for x in v[2:]) for v in counts}
    return {
        v
        for v, scores in objectives.items()
        if not any(
            w != v and all(a >= b for a, b in zip(other, scores, strict=True))
            for w, other in objectives.items()
        )
    }


def budget(d, f):
    """Exact mixed rule attaining both bounds for expected counts per eight."""
    d, f = Fraction(d), Fraction(f)
    require(0 <= d <= 1 and 0 <= f <= 1, "Expected budgets in [0, 1]")
    r = min(d, f)
    probabilities = (r, f - r, 1 - f)
    point = tuple(
        sum(p * x for p, x in zip(probabilities, column, strict=True))
        for column in zip(*VERTICES, strict=True)
    )
    require(point == (7, 6 + f, r, 1 - r, f, 2 * (1 - f)), "Unattained bound")
    return probabilities, point


def csv_text(rows):
    require(len(set(rows[0])) == len(rows[0]), "Duplicate column label")
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(rows)
    return stream.getvalue()


def outputs():
    canonical_counts = None
    nblocks = 0
    for block in allocations():
        current = {k: histogram(v) for k, v in shapes(block)}
        if canonical_counts is None:
            canonical_counts = current
        require(current == canonical_counts, "Different supports across blocks")
        nblocks += 1
    require(nblocks == 20, "Wrong block count")
    table = [("scope", "cases", *FIELDS, "maps", "nondominated")]
    summaries = [
        (
            "scope",
            "cases",
            "maps",
            "unique_vectors",
            "efficient_vectors",
            "max_integrity",
            "maps_at_max_integrity",
            "max_declared_integrity",
            "maps_at_max_declared_integrity",
        )
    ]
    for scope, counts in canonical_counts.items():
        efficient = nondominated(counts)
        n = sum(next(iter(counts))[i] for i in (0, 2, 3))
        if scope == "balanced":
            require(efficient == set(VERTICES), "Unexpected frontier")
            for i, h, d, o, f, t in counts:
                require(
                    i + d + o == h + f + t == 8
                    and i <= 7
                    and h <= 6 + f
                    and d <= f
                    and t >= 2 * (1 - f),
                    "Invalid attainable outcome",
                )
        table.extend(
            (scope, n, *v, count, int(v in efficient))
            for v, count in sorted(counts.items())
        )
        maxima = []
        for idx in (0, 1):
            best = max(v[idx] for v in counts)
            maxima.extend(
                (best, sum(count for v, count in counts.items() if v[idx] == best))
            )
        summaries.append(
            (scope, n, sum(counts.values()), len(counts), len(efficient), *maxima)
        )
    grid = [
        ("duplicate_cap", "false_success_cap", *("p_" + c for c in CHOICES), *FIELDS)
    ]
    for d, f in product((Fraction(i, 4) for i in range(5)), repeat=2):
        probabilities, point = budget(d, f)
        grid.append((d, f, *probabilities, *point))
    return {
        OUT / f"attribution_frontier{suffix}.csv": csv_text(rows)
        for suffix, rows in (("", table), ("_summary", summaries), ("_budgets", grid))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = outputs()
    if args.check:
        for path, text in data.items():
            require(path.read_text(encoding="utf8") == text, f"Mismatch in {path.name}")
    else:
        require(
            not any(path.exists() for path in data),
            "Outputs already exist. Use --check.",
        )
        OUT.mkdir(parents=True, exist_ok=True)
        for path, text in data.items():
            with path.open("x", encoding="utf8", newline="") as f:
                f.write(text)
    print(data[OUT / "attribution_frontier_summary.csv"], end="")


if __name__ == "__main__":
    main()
