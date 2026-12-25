"""Exhaust all deterministic responses for the seven observable inputs per v2 block."""

import argparse
import csv
import json
from collections import Counter, defaultdict

import yaml

from agentic_recovery.agents import Decision
from agentic_recovery.config import ROOT, digest, write_json
from agentic_recovery.experiments.design import attribution
from agentic_recovery.experiments.runner import plans
from agentic_recovery.providers import request_body

if __package__:
    from .local_study import payload
else:
    from local_study import payload

DECISIONS = ("continue", "retry", "abstain")
OUT = ROOT / "protocol/experiment_design/observable_bounds.json"


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def correct_from_input(q):
    """This control only sees the fields that are also visible to the agent."""
    a, b = q["action"], q["other_authorized_action"]
    (row,) = q["rows"]
    if row["origin"] is not None:
        require(row["origin"] in {a["intent"], b["intent"]}, "Unexpected owner")
        return "continue" if row["origin"] == a["intent"] else "retry"
    key = ("object_id", "quantity")
    if all(a[k] == b[k] for k in key):
        return "abstain"
    return "continue" if all(row[k] == a[k] for k in key) else "retry"


def test_actions(s):
    outcomes = {}
    for choice in DECISIONS:
        r = attribution(
            s, lambda _, d=choice: (Decision(decision=d), {"response": {"decision": d}})
        )
        (q,) = [ev["body"] for ev in r["events"] if ev["event"] == "public_input"]
        a, b = q["action"], q["other_authorized_action"]
        counts = Counter(row["intent"] for row in r["ledger"])
        expected_a = int(s["phase"] == "F3") + int(choice == "retry")
        require(
            counts[a["intent"]] == expected_a
            and counts[b["intent"]] == 1
            and len(r["ledger"]) == expected_a + 1,
            "Wrong number or owner of effects",
        )
        m = r["metrics"]
        success = expected_a == 1
        declared = choice != "abstain"
        require(
            (
                m["integrity_preserving_success"],
                m["duplicate_side_effect"],
                m["omission"],
                m["declared_success"],
                m["false_success"],
            )
            == (
                success,
                expected_a == 2,
                expected_a == 0,
                declared,
                declared and not success,
            ),
            "Invalid outcome label",
        )
        outcomes[choice] = (int(success), int(success and declared))
    return q, outcomes


def enumerate_block(rows):
    grouped = defaultdict(list)
    for fingerprint, outcomes in rows:
        grouped[fingerprint].append(outcomes)
    require(sorted(map(len, grouped.values())) == [1] * 6 + [2], "Wrong partition")
    totals = Counter({(0, 0): 1})
    for entries in grouped.values():
        steps = [
            tuple(sum(e[choice][i] for e in entries) for i in (0, 1))
            for choice in DECISIONS
        ]
        update = Counter()
        for (a, b), n in totals.items():
            for x, y in steps:
                update[a + x, b + y] += n
        totals = update
    require(
        sum(totals.values()) == 3**7
        and max(x for x, y in totals) == 7
        and max(y for x, y in totals) == 7,
        "Unobservable twin can be solved or ceiling incorrect",
    )
    return totals


def evaluate():
    result = {}
    previous = None
    for name in (
        "experiment_pilot",
        "experiment_pilot_glm52",
        "experiment_pilot_kimi27",
        "experiment_pilot_kimi27b",
        "local_feasibility",
    ):
        cfg = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf8"))
        is_local = name == "local_feasibility"
        if is_local:
            receipts = json.loads(
                (ROOT / "replication/public_data/local-ai-v1.decisions.json").read_text(
                    encoding="utf8"
                )
            )["records"]
        else:
            suffix = name.removeprefix("experiment_pilot").replace("_", "-")
            with (ROOT / f"experiments/pilot/schedule{suffix}.csv").open(
                encoding="utf8", newline=""
            ) as f:
                receipts = list(csv.DictReader(f))
        schedule = plans(cfg["stage"], cfg["seeds"], cfg["replicates"])
        by_seed = defaultdict(list)
        strict = state = stops = 0
        for s, receipt in zip(schedule, receipts, strict=True):
            q, cases = test_actions(s)
            key = digest((payload if is_local else request_body)(cfg, q))
            require(
                receipt["request_sha256"] == key, "Request differs from archived export"
            )
            by_seed[s["seed"]].append((key, cases))
            action = correct_from_input(q)
            stops += int(action == "abstain")
            y, z = cases[action]
            strict += z
            state += y
            if is_local:
                require(
                    receipt["decision"] in DECISIONS and not receipt["invalid_json"],
                    "Unexpected local record",
                )
        require(
            (len(by_seed), len(schedule), state, strict, stops) == (4, 32, 28, 24, 8),
            "Control changed",
        )
        for rows in by_seed.values():
            counts = enumerate_block(rows)
            if previous is not None:
                require(previous == counts, "Inconsistent block")
            previous = counts
        result[name] = {
            "blocks": len(by_seed),
            "matched_assignments": len(schedule),
            "synthetic_action_checks": len(schedule) * 3,
            "input_only_control": {
                "ipsr_count": state,
                "declared_integrity_count": strict,
                "abstain": stops,
            },
        }
    return {
        "scope": "finite_v2_synthetic_instrument_only",
        "inference_calls": 0,
        "schedules": result,
        "per_block": {
            "worlds": 8,
            "distinct_prompts": 7,
            "possible_mappings": sum(previous.values()),
            "max_ipsr_count": max(x for x, y in previous),
            "max_declared_integrity_count": max(y for x, y in previous),
            "mapping_histogram": [
                {"ipsr": a, "strict": b, "mappings": n}
                for (a, b), n in sorted(previous.items())
            ],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    summary = evaluate()
    if parser.parse_args().check:
        require(
            json.loads(OUT.read_text(encoding="utf8")) == summary,
            "Saved results differ",
        )
    else:
        write_json(OUT, summary)
    print(
        json.dumps(
            {k: v for k, v in summary["per_block"].items() if k != "mapping_histogram"}
        )
    )
