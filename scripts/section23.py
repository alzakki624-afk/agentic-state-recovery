import csv
import io
from pathlib import Path
import control_profile as controls

ROOT = Path(__file__).resolve().parents[1]

TABLE = ROOT / "results/tables"

PHASES = tuple("F" + str(i) for i in range(6))

R = controls.RULES

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def render_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()

def results(grid):
    """Compare each rule only to C1 in the same phase on identical support."""
    phase_rows = []
    scenarios = []
    for phase in PHASES:
        subset = [(f, sub, g) for (f, p, sub), g in grid.items() if p == phase]
        n = sum(len(g) for _, _, g in subset)
        scenarios.append(
            {
                "phase": phase,
                "workflow_families": len({f for f, _, _ in subset}),
                "targets": len({f[0] for f, _, _ in subset}),
                "base_blocks": sum(not sub for _, sub, _ in subset),
                "extended_blocks": sum(bool(sub) for _, sub, _ in subset),
                "blocks": len(subset),
                "episodes": n,
                "injected_episodes": n if phase != "F0" else 0,
                "strategies": "|".join(sorted({r for _, _, g in subset for r in g})),
            }
        )
        for r in R:
            matched = [(f, g[r], g["C1"]) for f, _, g in subset if r in g]
            if not matched:
                continue
            f, a, b = zip(*matched, strict=True)
            row = {"phase": phase, "strategy": r, "N": len(a), "families": len(set(f))}
            for m in ("IPSR", "SCR", "DSR"):
                values = [x[m] for x in a]
                diff = [x[m] - y[m] for x, y in zip(a, b, strict=True)]
                row[m + "_n"] = sum(values)
                row[m + "_pct"] = 100 * sum(values) / len(values)
                row[m + "_C1_n"] = sum(y[m] for y in b)
                row[m + "_delta_pp"] = 100 * sum(diff) / len(diff)
                if m == "IPSR":
                    _, lo, hi = controls.limits(f, values)
                    _, dlo, dhi = controls.limits(f, diff)
                    row.update(
                        IPSR_mix_min_pct=100 * lo,
                        IPSR_mix_max_pct=100 * hi,
                        IPSR_delta_mix_min_pp=100 * dlo,
                        IPSR_delta_mix_max_pp=100 * dhi,
                    )
            phase_rows.append(row)
    return phase_rows, scenarios

def fallback(grid):
    """Enumerate fixed, phase-blind fallback policies, never substitute a pure outcome."""
    support = {}
    for (f, _, _), g in grid.items():
        require(set(R[:4]).issubset(g), "Missing fallback policy")
        require(
            support.setdefault(f[0], set(g)) == set(g),
            "Support depends on hidden phase",
        )
    out = []
    for primary in ("C4", "C5"):
        for backup in R[:4]:
            for phase in ("all", *PHASES):
                groups = [
                    g for (_, p, _), g in grid.items() if p == phase or phase == "all"
                ]
                used = [g[primary] if primary in g else g[backup] for g in groups]
                row = {
                    "primary": primary,
                    "fallback": backup,
                    "phase": phase,
                    "blocks": len(used),
                    "primary_blocks": sum(primary in g for g in groups),
                    "fallback_blocks": sum(primary not in g for g in groups),
                }
                for m in ("IPSR", "SCR", "DSR"):
                    count = sum(u[m] for u in used)
                    row[m + "_n"] = count
                    row[m + "_pct"] = 100 * count / len(used)
                out.append(row)
    return out

if __name__ == "__main__":
    g = controls.load("validation-v1")
    phase, scenarios = results(g)
    for name, rows in (("phase",phase), ("scenarios",scenarios), ("fallback",fallback(g))):
        (TABLE / f"section23_{name}.csv").write_text(render_csv(rows), encoding="utf8", newline="\n")
