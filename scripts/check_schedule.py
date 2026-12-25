from collections import Counter
from itertools import product
from agentic_recovery.agents import Decision
from agentic_recovery.config import canonical, digest
from agentic_recovery.experiments.design import attribution
from agentic_recovery.providers import estimate, request_body

def check_scenarios(cfg, schedule):
    if len(schedule) != estimate(cfg)["calls"]:
        raise ValueError("Wrong schedule size")
    output = []
    records = {}
    for i, s in enumerate(schedule, 1):
        entry = (s["seed"], s["replicate"], s["same"], s["linked"], s["phase"])
        if s["strategy"] != "model" or entry in records:
            raise ValueError("Strategy or allocation error")
        capture = []

        def observe(q, capture=capture):
            capture.append(q)
            return Decision(decision="abstain"), {}

        attribution(s, observe)
        (q,) = capture
        if set(q) != {"action", "rows", "response", "other_authorized_action"}:
            raise ValueError("Unexpected field")
        a, b = q["action"], q["other_authorized_action"]
        assert a["intent"] != b["intent"]
        assert (a["object_id"] == b["object_id"]) == s["same"]
        assert (q["rows"][0]["origin"] is not None) == s["linked"]
        assert len(q["rows"]) == 1
        payload = request_body(cfg, q)
        records[entry] = digest(payload)
        output.append(
            {
                "order": i,
                **s,
                "input_bytes": len(canonical(payload).encode()),
                "request_sha256": records[entry],
            }
        )
    identical = 0
    for seed, rep, same, linked in product(
        cfg["seeds"], range(1, cfg["replicates"] + 1), [True, False], [True, False]
    ):
        equal = (
            records[seed, rep, same, linked, "F2"]
            == records[seed, rep, same, linked, "F3"]
        )
        if equal != (same and not linked):
            raise ValueError("Incorrect information condition")
        identical += equal
    hist = Counter(records.values())
    if (
        any(v > 2 for v in hist.values())
        or sum(v == 2 for v in hist.values()) != identical
    ):
        raise ValueError("Unexpected input collision")
    return output, {
        "allocation_digest": digest(schedule),
        "blocks": len(schedule) // 8,
        "planned": len(output),
        "unique_requests": len(hist),
        "indistinguishable_pairs": identical,
        "other_pairs": len(schedule) // 2 - identical,
        "max_input_bytes": max(x["input_bytes"] for x in output),
        "instrument": cfg["prompt_version"],
        "purpose": "offline input and allocation verification",
        "model_calls": 0,
    }
