"""Retrospective, operation-only selection from paired lifecycle runs.

Each assignment selects one *whole workflow* per block. There is no rerun or
switch between strategies inside an episode. Repeat batches are never pooled.
"""

import csv
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "replication/public_data"
SEEDS = {"validation-v1": "183", "robustness-v1": "901"}
READ = "get_order"
SINGLE = ("emit_notification", "reserve_inventory", "set_order_status")
COMPOSITE = "reserve_and_record"
WRITES = (*SINGLE, COMPOSITE)
TARGETS = (READ, *WRITES)
CONTROLS = ("C0", "C1", "C2", "C3", "C4", "C5")
INTEGRITY = "integrity_preserving_success"
FLAGS = (
    INTEGRITY,
    "state_correct",
    "duplicate_side_effect",
    "false_success",
    "declared_success",
    "omission",
)
COUNTS = ("attempts", "inspections")


def design():
    """Build the planned support independently so missing entire blocks fail."""
    blocks = {}
    for target in TARGETS:
        for length in (3, 5, 8):
            for pos in (0, (length - 1) // 2, length - 1):
                if target == READ and pos == 0:
                    continue
                phases = ["F0", "F1", "F2", "F3"]
                if target == READ:
                    phases.append("F4")
                if target == COMPOSITE:
                    phases.append("F5")
                for phase in phases:
                    blocks[target, str(length), str(pos), phase, ""] = {}
    extra = {
        "F1": ("permission_denied",),
        "F2": ("transient", "timeout"),
        "F3": ("lost_ack", "malformed", "missing_field", "redelivery", "inconsistent"),
    }
    for phase, subtypes in extra.items():
        for subtype in subtypes:
            blocks["reserve_inventory", "5", "2", phase, subtype] = {}
    return blocks


def eligible(target):
    if target == READ:
        return CONTROLS[:4]
    if target in ("reserve_inventory", COMPOSITE):
        return CONTROLS
    return CONTROLS[:5]


def read_blocks(batch, rows):
    seed = SEEDS[batch]
    blocks = design()
    seen = set()
    for line, row in enumerate(rows, 2):
        if row["study"] == "attribution":
            continue
        key = tuple(
            row[k] for k in ("target", "length", "position", "phase", "subtype")
        )
        target, length, pos, phase, subtype = key
        strategy = row["strategy"]
        where = f"{batch} row {line}"
        if (
            row["study"] != "lifecycle"
            or row["batch"] != batch
            or row["seed"] != seed
            or row["replicate"] != "1"
            or row["linked"] != "True"
            or row["exclusion_reason"] != ""
            or key not in blocks
            or strategy not in eligible(target)
            or row["block"] != f"life_{target}_{length}_{pos}_{seed}_{phase}_{subtype}"
        ):
            raise ValueError(f"Unexpected design cell at {where}")
        if not row["run_id"] or row["run_id"] in seen or strategy in blocks[key]:
            raise ValueError(f"Missing identifier or duplicate run at {where}")
        seen.add(row["run_id"])
        if any(row[k] not in ("True", "False") for k in FLAGS):
            raise ValueError(f"Invalid outcome at {where}")
        metrics = {k: int(row[k] == "True") for k in FLAGS}
        metrics.update({k: int(row[k]) for k in COUNTS})
        declared = metrics["declared_success"]
        if (
            row["status"] != ("COMPLETED" if declared else "STOPPED")
            or metrics["false_success"] != int(declared and not metrics[INTEGRITY])
            or metrics["attempts"] < 1
            or not 0 <= metrics["inspections"] <= metrics["attempts"]
        ):
            raise ValueError(f"Inconsistent outcome at {where}")
        blocks[key][strategy] = metrics
    for key, observed in blocks.items():
        missing = set(eligible(key[0])) - observed.keys()
        if missing:
            raise ValueError(f"{batch} missing {sorted(missing)} for {key}")
    return blocks


def totals(records):
    return {
        "blocks": len(records),
        **{k: sum(r[k] for r in records) for k in FLAGS + COUNTS},
    }


def contrast(left, right):
    pairs = list(zip(left, right, strict=True))
    return {
        "delta": {k: sum(a[k] - b[k] for a, b in pairs) for k in FLAGS + COUNTS},
        "paired_integrity": {
            name: sum((a[INTEGRITY], b[INTEGRITY]) == values for a, b in pairs)
            for name, values in (
                ("both", (1, 1)),
                ("gain", (1, 0)),
                ("loss", (0, 1)),
                ("neither", (0, 0)),
            )
        },
        "paired_attempts": {
            "fewer": sum(a["attempts"] < b["attempts"] for a, b in pairs),
            "same": sum(a["attempts"] == b["attempts"] for a, b in pairs),
            "more": sum(a["attempts"] > b["attempts"] for a, b in pairs),
        },
    }


def select(blocks, keyed):
    return [
        observed["C4" if key[0] in keyed else "C3"] for key, observed in blocks.items()
    ]


def compare(blocks):
    selections = {
        "routed": select(blocks, SINGLE),
        "C4_with_C3_reads": select(blocks, WRITES),
        "C3": select(blocks, ()),
        "C1": [observed["C1"] for observed in blocks.values()],
    }
    return {
        "policies": {name: totals(records) for name, records in selections.items()},
        "comparisons": {
            f"{left}_minus_{right}": contrast(selections[left], selections[right])
            for left, right in combinations(selections, 2)
        },
    }


def enumerate_assignments(blocks):
    # All subsets, including no keyed writes and all four keyed writes.
    return [
        {"C4_targets": list(keyed), **totals(select(blocks, keyed))}
        for size in range(len(WRITES) + 1)
        for keyed in combinations(WRITES, size)
    ]


def analyse(blocks):
    assignments = enumerate_assignments(blocks)
    # Remove the eight extra variants together. None of them is an F5 partial write.
    core = {key: obs for key, obs in blocks.items() if not key[-1]}
    best = max(a[INTEGRITY] for a in assignments)
    fewest = min(a["attempts"] for a in assignments)
    common = [observed for observed in blocks.values() if "C5" in observed]
    return {
        "total": compare(blocks),
        "by_operation": {
            target: compare({k: v for k, v in blocks.items() if k[0] == target})
            for target in TARGETS
        },
        "common_support": {c: totals([r[c] for r in common]) for c in CONTROLS},
        "assignments": assignments,
        "excluding_eight_variants": enumerate_assignments(core),
        "summary": {
            "assignments": len(assignments),
            "max_integrity": best,
            "at_max_integrity": sum(a[INTEGRITY] == best for a in assignments),
            "at_max_integrity_without_false_success": sum(
                a[INTEGRITY] == best and a["false_success"] == 0 for a in assignments
            ),
            "minimum_attempts": fewest,
            "C4_targets_at_minimum_attempts": [
                a["C4_targets"] for a in assignments if a["attempts"] == fewest
            ],
        },
    }


def check():
    grids = {}
    for batch in SEEDS:
        with (DATA / f"{batch}.csv").open(encoding="utf-8-sig", newline="") as source:
            grids[batch] = read_blocks(batch, csv.DictReader(source))
    return {
        "scope": "Post hoc selection of complete lifecycle runs by target operation. No within-run switching or new trials. The repeat is a reproducibility check.",
        "assignment_rule": "Use C4 on listed write targets and C3 elsewhere, including reads. The routed assignment uses C4 on single-effect writes.",
        "routed_C4_targets": list(SINGLE),
        "units": "Binary outcomes count workflows, including duplicate_side_effect. Attempts and inspections are sums. Gains and losses refer to integrity in the left policy relative to the right.",
        "replay_agreement": grids["validation-v1"] == grids["robustness-v1"],
        "batches": {name: analyse(grid) for name, grid in grids.items()},
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
