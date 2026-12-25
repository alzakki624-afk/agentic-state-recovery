"""Offline paired summaries for fixed lifecycle controls, without sampling inference."""

import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "replication/public_data"
OUTPUT = ROOT / "results/tables"
SOURCES = {
    "validation-v1": (
        183,
        "d160f14badb8bdee5db42c43837e3e0730aaace76fa2d41e0d6205a63ed76b7e",
    ),
    "robustness-v1": (
        901,
        "c7f12ab81d1eff525f310c25c16531789d2b4669ca8e585d68871046e932b18e",
    ),
}
RULES = ("C0", "C1", "C2", "C3", "C4", "C5")
SUPPORT = dict(zip(RULES, (191, 191, 191, 191, 161, 89), strict=True))
LABELS = {
    "IPSR": "integrity_preserving_success",
    "SCR": "state_correct",
    "DSR": "duplicate_side_effect",
}
SCALES = {"IPSR": 100, "SCR": 100, "DSR": 100, "declared_IPSR": 100, "calls": 1}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def binary(x):
    check(x in ("True", "False"), "Missing binary label")
    return int(x == "True")


def load(batch):
    seed, expected = SOURCES[batch]
    raw = (DATA / (batch + ".csv")).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == expected, "Unexpected control release")
    registry = yaml.safe_load(
        (ROOT / "configs/tool_registry.yaml").read_text(encoding="utf8")
    )["tools"]
    grid = defaultdict(dict)
    ids = set()
    for r in csv.DictReader(io.StringIO(raw.decode("utf8"))):
        if r["study"] != "lifecycle":
            continue
        rule = r["strategy"]
        family = (r["target"], int(r["length"]), int(r["position"]))
        phase = r["phase"]
        key = (family, phase, r["subtype"])
        check(
            r["run_id"] not in ids
            and r["batch"] == batch
            and r["replicate"] == "1"
            and int(r["seed"]) == seed
            and not r["exclusion_reason"]
            and r["status"] in ("COMPLETED", "STOPPED")
            and binary(r["fault_reached"]) == (phase != "F0")
            and rule not in grid[key],
            "Invalid or duplicate assignment",
        )
        ids.add(r["run_id"])
        metrics = {k: binary(r[v]) for k, v in LABELS.items()}
        metrics["declared_IPSR"] = metrics["IPSR"] * binary(r["declared_success"])
        metrics["calls"] = int(r["attempts"])
        metrics["ms"] = float(r["latency_ms"])
        metrics["semantics"] = registry[r["target"]]["semantics"]
        check(
            (not metrics["IPSR"] or (metrics["SCR"] and not metrics["DSR"]))
            and metrics["calls"] > 0
            and np.isfinite(metrics["ms"])
            and metrics["ms"] > 0,
            "Inconsistent metrics",
        )
        grid[key][rule] = metrics
    check(
        Counter(rule for g in grid.values() for rule in g) == SUPPORT
        and len(grid) == 191
        and len(ids) == 1014
        and all("C1" in g for g in grid.values())
        and sum(len(g) == 6 for g in grid.values()) == 89,
        "Incomplete or unsupported grid",
    )
    return dict(sorted(grid.items()))


def compare(first, second):
    check(first.keys() == second.keys(), "Changed blocks")
    for block, g in first.items():
        check(g.keys() == second[block].keys(), "Changed allocation")
        for rule, m in g.items():
            check(
                all(second[block][rule][k] == v for k, v in m.items() if k != "ms"),
                "Changed deterministic outcome",
            )


def limits(families, values):
    """Exact range with shared family weights in [1,2], including unequal sizes."""
    grouped = defaultdict(list)
    for family, v in zip(families, values, strict=True):
        grouped[family].append(v)
    check(
        grouped and all(np.isfinite(v).all() for v in grouped.values()),
        "Empty or invalid profile",
    )
    ranked = sorted(grouped.values(), key=lambda v: sum(v) / len(v))
    total = sum(map(sum, ranked))
    n = sum(map(len, ranked))
    outcomes = [total / n]
    for order in (ranked, reversed(ranked)):
        numerator, denominator = total, n
        for v in order:
            numerator += sum(v)
            denominator += len(v)
            outcomes.append(numerator / denominator)
    return total / n, min(outcomes), max(outcomes)


def summarize(grid):
    """All direct contrasts use the exact same comparison rows for both rules."""
    cells = []
    effects = []
    for rule in RULES:
        groups = defaultdict(list)
        for (family, phase, subtype), g in grid.items():
            if rule not in g:
                continue
            pair = (family, g[rule], g["C1"])
            groups["support", "all"].append(pair)
            groups["phase", phase].append(pair)
            groups["semantics", g[rule]["semantics"]].append(pair)
            if not subtype:
                groups["support", "no_subtypes"].append(pair)
            if len(g) == 6:
                groups["support", "common"].append(pair)
        for (kind, level), pairs in sorted(groups.items()):
            families, a, b = zip(*pairs, strict=True)
            for metric, scale in SCALES.items():
                base = {
                    "strategy": rule,
                    "group": kind,
                    "level": level,
                    "metric": metric,
                    "blocks": len(pairs),
                    "families": len(set(families)),
                }
                va = [r[metric] for r in a]
                vb = [r[metric] for r in b]
                mean, lo, hi = limits(families, va)
                cells.append(
                    dict(
                        **base,
                        unit="percent" if scale == 100 else "calls",
                        total=sum(va),
                        mean=scale * mean,
                        weight_min=scale * lo,
                        weight_max=scale * hi,
                    )
                )
                if rule == "C1":
                    continue
                diff = [x - y for x, y in zip(va, vb, strict=True)]
                mean, lo, hi = limits(families, diff)
                effects.append(
                    dict(
                        **base,
                        reference="C1",
                        unit="pp" if scale == 100 else "calls",
                        total=sum(va),
                        reference_total=sum(vb),
                        positive=sum(v > 0 for v in diff),
                        negative=sum(v < 0 for v in diff),
                        difference=scale * mean,
                        weight_min=scale * lo,
                        weight_max=scale * hi,
                    )
                )
    return cells, effects


def resources(grids):
    rows = []
    for batch, grid in grids.items():
        matched = [g for g in grid.values() if len(g) == 6]
        check(len(matched) == 89, "Wrong shared support")
        for rule in RULES:
            times = [g[rule]["ms"] for g in matched]
            q1, q2, q3 = np.percentile(times, [25, 50, 75])
            deltas = [g[rule]["ms"] - g["C1"]["ms"] for g in matched]
            rows.append(
                {
                    "batch": batch,
                    "strategy": rule,
                    "blocks": len(matched),
                    "IPSR_pct": 100 * np.mean([g[rule]["IPSR"] for g in matched]),
                    "mean_calls": np.mean([g[rule]["calls"] for g in matched]),
                    "mean_ms": np.mean(times),
                    "q25_ms": q1,
                    "median_ms": q2,
                    "q75_ms": q3,
                    "median_paired_difference_ms_vs_C1": np.median(deltas),
                }
            )
    return rows


def modeling(grid):
    """OLS on four balanced cells. Each coefficient is a mean of family contrasts."""
    families = sorted({f for f, p, s in grid if p in ("F2", "F3") and not s})
    check(len(families) == 42, "Expected 42 base families")
    cells = [("F2", "C1"), ("F2", "C3"), ("F3", "C1"), ("F3", "C3")]
    check(
        all(
            (f, p, "") in grid and r in grid[f, p, ""]
            for f in families
            for p, r in cells
        ),
        "Missing matched cell",
    )
    y = 100 * np.array(
        [[grid[f, p, ""][r]["IPSR"] for p, r in cells] for f in families]
    )
    basis = np.array(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=float
    )
    x = np.tile(basis, (len(families), 1))
    fit, _, rank, _ = np.linalg.lstsq(x, y.ravel(), rcond=None)
    local = y @ np.linalg.inv(basis).T
    error = float(np.max(np.abs(fit - local.mean(axis=0))))
    check(rank == 4 and error < 1e-9, "Coefficient mismatch")
    terms = ["intercept_C1_F2", "C3", "F3", "C3_x_F3"]
    model = []
    for label, index in [("all", list(range(len(families))))] + [
        (
            kind,
            [
                i
                for i, f in enumerate(families)
                if grid[f, "F2", ""]["C1"]["semantics"] == kind
            ],
        )
        for kind in sorted({grid[f, "F2", ""]["C1"]["semantics"] for f in families})
    ]:
        for j, term in enumerate(terms):
            mean, lo, hi = limits([families[i] for i in index], local[index, j])
            model.append(
                {
                    "semantics": label,
                    "term": term,
                    "families": len(index),
                    "episodes": 4 * len(index),
                    "unit": "percent" if j == 0 else "pp",
                    "estimate": mean,
                    "weight_min": lo,
                    "weight_max": hi,
                }
            )
    sensitivity = []
    for tool in sorted({f[0] for f in families}):
        subset = [i for i, f in enumerate(families) if f[0] != tool]
        sensitivity.append(
            {
                "omitted_target": tool,
                "families": len(subset),
                "interaction_pp": local[subset, 3].mean(),
            }
        )
    pred = x @ fit
    residual = pred - y.ravel()
    total = np.sum((y - y.mean()) ** 2)
    leverage = np.diag(x @ np.linalg.pinv(x))
    diagnostics = {
        "episodes": y.size,
        "families": len(families),
        "rank": rank,
        "condition_number": np.linalg.cond(x),
        "max_leverage": leverage.max(),
        "rmse_pp": np.sqrt(np.mean(residual**2)),
        "r_squared": 1 - residual @ residual / total if total else None,
        "boundary_cells": int(np.sum(np.isin(y.mean(axis=0), [0, 100]))),
        "max_algebra_error": error,
        "paired_replay_checks": sum(len(g) for g in grid.values()),
        "validation_sha256": SOURCES["validation-v1"][1],
        "robustness_sha256": SOURCES["robustness-v1"][1],
    }
    return model, [diagnostics], sensitivity


def main():
    grids = {batch: load(batch) for batch in SOURCES}
    compare(*grids.values())
    g = grids["validation-v1"]
    cells, effects = summarize(g)
    model, diagnostics, sensitivity = modeling(g)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("cells", cells),
        ("effects", effects),
        ("resources", resources(grids)),
        ("model", model),
        ("diagnostics", diagnostics),
        ("omit_target", sensitivity),
    ):
        with (OUTPUT / f"control_profile_{name}.csv").open(
            "w", newline="", encoding="utf8"
        ) as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
