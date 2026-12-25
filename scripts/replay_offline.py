"""Recreate all scripted outcomes, matching exported observations except clocks."""

import csv
import hashlib
import json

from agentic_recovery.config import ROOT
from agentic_recovery.evaluation import verify_trace
from agentic_recovery.experiments.design import attribution, lifecycle
from agentic_recovery.experiments.runner import digest, flatten, plans


def replay():
    checks = ROOT / "CHECKSUMS.json"
    if checks.exists():
        for name, expected in json.loads(checks.read_text()).items():
            p = (ROOT / name).resolve()
            if (
                not p.is_relative_to(ROOT)
                or hashlib.sha256(p.read_bytes()).hexdigest() != expected
            ):
                raise ValueError("Corrupted artifact: " + name)
    matched = {}
    for stage in ("validation", "robustness"):
        batch = stage + "-v1"
        with (ROOT / f"replication/public_data/{batch}.csv").open(
            encoding="utf-8"
        ) as stream:
            exported = list(csv.DictReader(stream))
        schedule = plans(stage)
        ids = {r["run_id"] for r in exported}
        if len(exported) != len(schedule) or len(ids) != len(schedule):
            raise ValueError("Unexpected episode population")
        for i, (s, out) in enumerate(zip(schedule, exported, strict=True)):
            rid = digest([batch, i, s])[:32]
            r = lifecycle(s) if s["study"] == "lifecycle" else attribution(s)
            r.update(run_id=rid, batch=batch, exclusion_reason=None)
            verify_trace(r)
            fields = flatten(r)
            if set(fields) - set(out):
                raise ValueError("Missing column")
            for key in out:
                if key == "latency_ms":
                    continue
                x = fields.get(key)
                if ("" if x is None else str(x)) != out[key]:
                    raise ValueError(f"Replay differs {rid} {key}")
        matched[batch] = len(exported)
    print(json.dumps(matched))


if __name__ == "__main__":
    replay()
