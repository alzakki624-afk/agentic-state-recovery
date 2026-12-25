"""Reconcile the public pilot telemetry offline. Never open the ledger or private runs.

This checks consistency, not authorship, provider billing, or the contents of an
agent response. A technical stop is distinct from a legitimate agent abstention.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_recovery.config import ROOT, digest
from agentic_recovery.experiments.runner import plans
from agentic_recovery.providers import PILOTS, estimate, pilot_suffix
from agentic_recovery.providers.preflight import LEGACY

if __package__:
    from .check_schedule import check_scenarios
    from .pilot_gate import require, verify_response
else:
    from check_schedule import check_scenarios
    from pilot_gate import require, verify_response

# Version and allocation are needed because two arms share a model identifier.
BATCHES = {
    "live-pilot-v2": "deepseek",
    "live-pilot-glm52-v3": "glm52",
    "live-pilot-kimi27-v4": "kimi27",
    "live-pilot-kimi27b-v5": "kimi27b",
}
USAGE = ("input_tokens", "output_tokens", "weighted_estimate")
WAITS = ("retry_after_s", "advised_wait_s")
FIELDS = (
    "scope",
    "reference",
    "model",
    "started_utc",
    "finished_utc",
    "gap_after_prior_s",
    "elapsed_ms",
    "http",
    "reserved",
    *USAGE,
    "request_sha256",
    *WAITS,
)


def same(actual, expected, context):
    """Require exact types in JSON, including nulls, booleans and counts."""
    for field, value in expected.items():
        require(
            field in actual and digest(actual[field]) == digest(value),
            f"{context}: inconsistent {field}",
        )


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        require(fields and len(fields) == len(set(fields)), "Invalid CSV header")
        if path.name == "attempts.csv":
            require(set(fields) == set(FIELDS), "Unexpected public telemetry schema")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), "Ragged CSV")
    return rows


def load_public(root=ROOT):
    """Reconstruct all requests from the shipped prompts and seed lists."""
    base = root / "experiments/pilot"
    op = json.loads((base / "operational.json").read_text(encoding="utf-8"))
    probes = {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in base.glob("compatibility*.json")
    }
    allocations, seeds = {}, set()
    for batch, variant in BATCHES.items():
        model, suffix = PILOTS[variant]
        filename = "experiment_pilot" + suffix.replace("-", "_") + ".yaml"
        cfg = yaml.safe_load((root / "configs" / filename).read_text(encoding="utf-8"))
        require(
            cfg["stage"] == "pilot"
            and cfg["model_candidate"] == model
            and pilot_suffix(model, cfg) == suffix
            and cfg["replicates"] == cfg["calls_per_episode"] == 1
            and len(cfg["seeds"]) == 4
            and not seeds.intersection(cfg["seeds"]),
            f"{batch}: changed registration",
        )
        seeds.update(cfg["seeds"])
        scenarios = plans("pilot", cfg["seeds"], cfg["replicates"])
        expected, report = check_scenarios(cfg, scenarios)
        instrument = json.loads(
            (base / f"instrument{suffix}.json").read_text(encoding="utf-8")
        )
        schedule = csv_rows(base / f"schedule{suffix}.csv")
        require(
            digest(instrument) == digest(report)
            and schedule == [{k: str(v) for k, v in r.items()} for r in expected],
            f"{batch}: archived instrument or schedule differs from reconstruction",
        )
        # The same request hash can occur twice within one block. The runner's
        # run_id uses zero-based i while reports use a one-based ordinal.
        slots = [
            (digest([batch, i, s])[:32], schedule[i]["request_sha256"], s["block"])
            for i, s in enumerate(scenarios)
        ]
        allocations[batch] = (cfg, slots)
    return op, csv_rows(base / "attempts.csv"), probes, allocations


def clock(row, prior):
    start, end = (
        datetime.fromisoformat(row[k]) for k in ("started_utc", "finished_utc")
    )
    require(
        start.utcoffset() == end.utcoffset() == timedelta(0)
        and start <= end
        and (prior is None or start >= prior),
        "Invalid UTC sequence",
    )
    gap = (start - prior).total_seconds() if prior else None
    require(
        (float(row["gap_after_prior_s"]) if row["gap_after_prior_s"] else None) == gap
        and float(row["elapsed_ms"]) == round((end - start).total_seconds() * 1000, 3),
        "Inconsistent clock fields",
    )
    return start, end


def usage(row, cfg):
    vals = [row[k] for k in USAGE]
    if vals == ["", "", ""]:
        return None
    require(
        row["http"] == "200" and all(re.fullmatch("[0-9]+", v) for v in vals),
        "Unreported usage must be blank and measured usage complete",
    )
    tin, tout, weighted = map(int, vals)
    require(
        tin > 0 and weighted == math.ceil((tin + tout) * cfg["multiplier_estimate"]),
        "Invalid measured usage or multiplier",
    )
    return tin, tout, weighted


def check_probe(p, row, cfg):
    request = {
        "model": row["model"],
        "messages": [
            {
                "role": "user",
                "content": 'Return only this JSON object without explanation: {"decision":"continue"}',
            }
        ],
        "max_tokens": 128,
    }
    same(
        p,
        {
            "purpose": "synthetic_compatibility_only",
            "reserved": 2048,
            "base": LEGACY,
            "model": cfg["model_candidate"],
            "multiplier_estimate": cfg["multiplier_estimate"],
            "started": row["started_utc"],
            "finished": row["finished_utc"],
            "request_sha256": digest(request),
        },
        row["reference"],
    )
    require(
        row["reserved"] == "2048"
        and row["request_sha256"] == p["request_sha256"]
        and p.get("http_status") == (int(row["http"]) if row["http"] else None),
        "Probe request or status mismatch",
    )
    for k in (*USAGE, *WAITS):
        require(
            row[k] == (str(p[k]) if p.get(k) is not None else ""),
            f"Probe and telemetry differ for {k}",
        )


def totals(values):
    return {
        k: sum(v[i] for v in values) if values else None for i, k in enumerate(USAGE)
    }


def batch_check(b, events, cfg, slots):
    name = b["batch"]
    count = len(events)
    reviewed = b["reviewed_exclusions"]
    rejected, stops, measured, blocks, gaps = [], [], [], Counter(), []
    declared = {s["ordinal"] for s in b["stops"]}
    prior = None
    for i, (row, start, end, value) in enumerate(events, 1):
        if prior:
            gaps.append((start - prior).total_seconds())
            require(gaps[-1] >= cfg["min_interval_s"], f"{name}: interval too short")
        prior = end
        if value is not None:
            measured.append(value)
        over_in = value is not None and value[0] > cfg["input_allowance"]
        over_out = value is not None and value[1] > cfg["max_output"]
        http = int(row["http"]) if row["http"] else None
        # A 200 can still be a technical stop, including an over-limit response.
        # In-range protocol failures are only observable through the public stops.
        if http != 200 or value is None or over_in or over_out or i in declared:
            stops.append(
                {
                    "ordinal": i,
                    "http": http,
                    "input_limit_exceeded": over_in,
                    "output_limit_exceeded": over_out,
                }
            )
            if http == 429:
                rejected.append(i)
            require(
                i == count or (http == 429 and i in reviewed),
                f"{name}: resumed past an unresolved stop",
            )
        else:
            blocks[slots[i - 1][2]] += 1
    require(
        digest(reviewed) == digest([i for i in rejected if i in reviewed]),
        f"{name}: invalid review list",
    )
    sealed = b["sealed"]
    require(
        type(sealed) is bool
        and (
            (
                sealed
                and count == len(slots)
                and re.fullmatch("[0-9a-f]{64}", b["seal_sha256"] or "")
            )
            or (not sealed and b["seal_sha256"] is None)
        ),
        f"{name}: invalid seal claim",
    )
    for k, n in (("git", 40), ("manifest_sha256", 64), ("records_sha256", 64)):
        require(re.fullmatch(f"[0-9a-f]{{{n}}}", b[k]), f"{name}: malformed {k}")
    eligible = sum(blocks.values())
    expected = {
        "stage": "pilot",
        "model": cfg["model_candidate"],
        "preassigned": len(slots),
        "attempted": count,
        "unattempted": len(slots) - count,
        "input_allowance": cfg["input_allowance"],
        "max_output_requested": cfg["max_output"],
        "min_interval_s": cfg["min_interval_s"],
        "request_hashes_matched": count,
        "reserved": estimate(cfg)["weighted_reservation_per_call"] * count,
        "http": dict(Counter(r["http"] or "transport_error" for r, *_ in events)),
        "stops": stops,
        "measured": len(measured),
        **totals(measured),
        "eligible": eligible,
        "sealed_eligible": eligible if sealed else 0,
        "complete_blocks": sum(n == 8 for n in blocks.values()),
    }
    same(b, expected, name)
    return {
        "batch": name,
        "prefix_verified": count,
        "sealed": sealed,
        "sealed_eligible": expected["sealed_eligible"],
        "complete_blocks": expected["complete_blocks"],
        "min_observed_gap_s": min(gaps, default=None),
        "min_interval_s": cfg["min_interval_s"],
        "input_overruns": [s["ordinal"] for s in stops if s["input_limit_exceeded"]],
        "output_overruns": [s["ordinal"] for s in stops if s["output_limit_exceeded"]],
    }


def audit(op, rows, probes, allocations):
    batches = {b["batch"]: b for b in op["pilot_batches"]}
    require(
        set(batches) == set(allocations) and len(batches) == len(op["pilot_batches"]),
        "Duplicate or missing pilot allocation",
    )
    lookup = {
        slot[0]: (name, i)
        for name, (_, slots) in allocations.items()
        for i, slot in enumerate(slots)
    }
    require(
        len(lookup) == sum(len(s) for _, s in allocations.values()), "Run ID collision"
    )
    configs = {cfg["model_candidate"]: cfg for cfg, _ in allocations.values()}
    events = {name: [] for name in allocations}
    previous = last_probe = None
    delays = 0
    hits = Counter()
    measured = []
    for row in rows:
        start, finish = clock(row, previous)
        require(
            not previous or (start - previous).total_seconds() >= delays,
            "Restarted before service delay expired",
        )
        previous = finish
        require(
            all(not row[k] or re.fullmatch("[0-9]+", row[k]) for k in WAITS)
            and re.fullmatch("[1-5][0-9]{2}|", row["http"]),
            "Invalid service fields",
        )
        delays = max(int(row[k] or 0) for k in WAITS)
        ref, model = row["reference"], row["model"]
        require(model in configs, "Unregistered model")
        if row["scope"] == "compatibility":
            n = sum(hits.values()) + 1
            require(
                ref == ("compatibility" if n == 1 else f"compatibility-{n:02d}")
                and ref in probes,
                "Missing or out-of-order probe",
            )
            cfg = configs[model]
            last_probe = probes[ref]
            check_probe(last_probe, row, cfg)
            hits[row["http"] or "transport_error"] += 1
            value = usage(row, cfg)
        else:
            require(row["scope"] == "pilot" and ref in lookup, "Unregistered attempt")
            name, i = lookup[ref]
            cfg, slots = allocations[name]
            require(
                i == len(events[name]) and slots[i][1] == row["request_sha256"],
                f"{name}: attempt differs from schedule prefix",
            )
            require(
                model == cfg["model_candidate"]
                and row["reserved"]
                == str(estimate(cfg)["weighted_reservation_per_call"]),
                f"{name}: model or reservation differs",
            )
            require(last_probe is not None, "No preceding compatibility check")
            verify_response(last_probe, cfg)
            age = (
                start - datetime.fromisoformat(last_probe["finished"])
            ).total_seconds()
            require(cfg["min_interval_s"] <= age <= 86400, "Incompatible probe time")
            value = usage(row, cfg)
            events[name].append((row, start, finish, value))
        if value is not None:
            measured.append(value)

    require(sum(hits.values()) == len(probes), "Unmatched probe archive")
    checks = [
        batch_check(b, events[name], *allocations[name]) for name, b in batches.items()
    ]
    total = sum(int(r["reserved"]) for r in rows)
    require(total <= 300000, "Pilot reservation ceiling exceeded")
    counts = totals(measured)
    glm = estimate(allocations["live-pilot-glm52-v3"][0])[
        "weighted_reservation_per_call"
    ]
    summary = {
        "reservations": len(rows),
        "reserved_weighted": total,
        "probes": len(probes),
        "probe_http": dict(hits),
        "unmeasured_calls": len(rows) - len(measured),
        "reported_input": counts["input_tokens"] or 0,
        "reported_output": counts["output_tokens"] or 0,
        "weighted_estimate_measured_only": counts["weighted_estimate"] or 0,
        "billed_quota": None,
        "remaining_reservation_limit": 3000000 - total,
    }
    same(
        op,
        {
            **summary,
            "pilot_cap": 300000,
            "total_cap": 3000000,
            "server": LEGACY,
            "max_extra_blocks_glm_under_current_reservation": (3000000 - total)
            // (8 * glm),
        },
        "Operational summary",
    )
    return {
        "public_consistency": "pass",
        **summary,
        "batches": checks,
        "unverified": [
            "private records and decisions",
            "review receipts and seal contents",
            "ledger and provider billing",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True, action="store_true")
    parser.parse_args()
    try:
        result = audit(*load_public())
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        AssertionError,
        yaml.YAMLError,
    ) as exc:
        raise SystemExit(f"Public pilot audit failed: {exc}") from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
