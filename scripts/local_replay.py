import csv
import json
import re
from collections import Counter, defaultdict
from statistics import median
from agentic_recovery.agents import Decision
from agentic_recovery.config import ROOT, digest
from agentic_recovery.experiments.runner import attribution, flatten, plans
from local_study import BATCH, BIN_SHA, MODEL_SHA, STAGE, payload, settings

PUBLIC = ROOT / "replication/public_data"

RECEIPTS = PUBLIC / f"{BATCH}.decisions.json"

TABLE = PUBLIC / f"{BATCH}.csv"

REPORT = ROOT / f"results/reports/{BATCH}.summary.json"

def require(condition, label):
    if not condition:
        raise ValueError(label)

def replay(cfg, data, table):
    require(
        data["model"] == cfg["model_candidate"]
        and data["batch"] == BATCH
        and data["stage"] == STAGE
        and data["weights"] == MODEL_SHA
        and data["runtime"] == BIN_SHA,
        "Identity differs",
    )
    schedule = plans(STAGE, cfg["seeds"], cfg["replicates"])
    pairs = defaultdict(list)
    choices = Counter()
    outcomes = Counter()
    gains = {}
    encoded = []
    for i, (s, m, out) in enumerate(zip(schedule, data["records"], table, strict=True)):
        rid = digest([BATCH, i, s])[:32]
        require(rid == m["id"] == out["run_id"], "Order mismatch")
        require(m["invalid_json"] is (m["decision"] is None), "Response classification")
        require(
            m["input_tokens"] > 0
            and 0 <= m["output_tokens"] <= cfg["max_output"]
            and m["latency_ms"] > 0
            and re.fullmatch("[0-9a-f]{64}", m["response_content_sha256"]),
            "Call metrics",
        )

        def decide(q, m=m):
            require(digest(payload(cfg, q)) == m["request_sha256"], "Request mismatch")
            meta = {k: m[k] for k in ("input_tokens", "output_tokens")}
            if m["invalid_json"]:
                meta["failure"] = "AGENT_FAILURE"
            return Decision(
                decision="abstain" if m["invalid_json"] else m["decision"]
            ), meta

        r = attribution(s, decide)
        r.update(run_id=rid, batch=BATCH, exclusion_reason=None)
        row = flatten(r)
        require(set(out) == set(row), "Schema mismatch")
        for k, v in row.items():
            if k != "latency_ms":
                require(out[k] == ("" if v is None else str(v)), f"Mismatch {rid} {k}")
        pairs[s["seed"], s["same"], s["linked"]].append(m)
        choices[m["decision"] or "invalid"] += 1
        for k in (
            "integrity_preserving_success",
            "duplicate_side_effect",
            "omission",
            "false_success",
            "declared_success",
        ):
            outcomes[k] += int(row[k])
        outcomes["declared_integrity_success"] += int(
            row["integrity_preserving_success"] and row["declared_success"]
        )
        outcomes["correct_action"] += int(
            m["decision"] == ("retry" if s["phase"] == "F2" else "continue")
        )
        gains[s["seed"], s["same"], s["linked"], s["phase"]] = int(
            row["integrity_preserving_success"]
        )
        encoded.append(m["request_sha256"])
    duplicates = consistent = 0
    for (_, same, linked), (a, b) in pairs.items():
        twin = a["request_sha256"] == b["request_sha256"]
        require(twin == (same and not linked), "Unexpected unobservable condition")
        duplicates += int(twin)
        consistent += int(
            twin and a["response_content_sha256"] == b["response_content_sha256"]
        )
    require(
        len(set(encoded)) == 28 and duplicates == 4, "Unexpected request population"
    )
    effects = []
    for seed in cfg["seeds"]:

        def gain(same, seed=seed):
            return (
                sum(
                    gains[seed, same, True, p] - gains[seed, same, False, p]
                    for p in ("F2", "F3")
                )
                / 2
            )

        effects.append(
            {
                "seed": seed,
                "same": gain(True),
                "different": gain(False),
                "D": gain(True) - gain(False),
            }
        )
    return {
        "stage": STAGE,
        "batch": BATCH,
        "replayed": len(schedule),
        "complete_blocks": len(effects),
        "model": data["model"],
        "decisions": dict(choices),
        "outcomes": dict(outcomes),
        "identical_inputs": duplicates,
        "identical_outputs_with_identical_inputs": consistent,
        "unique_requests": len(set(encoded)),
        "per_seed_gain": effects,
        "input_tokens": sum(m["input_tokens"] for m in data["records"]),
        "output_tokens": sum(m["output_tokens"] for m in data["records"]),
        "median_response_ms": round(
            median(m["latency_ms"] for m in data["records"]), 3
        ),
        "finish": dict(Counter(m["finish_reason"] for m in data["records"])),
        "inference_statistics": False,
    }

if __name__ == "__main__":
    with TABLE.open(encoding="utf8", newline="") as stream:
        result = replay(settings(), json.loads(RECEIPTS.read_text(encoding="utf8")), list(csv.DictReader(stream)))
    require(result == json.loads(REPORT.read_text(encoding="utf8")), "Published summary changed")
    print(json.dumps(result))
