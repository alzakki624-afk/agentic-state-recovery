"""Independent oracle. No code in the controller receives this object or ledger."""

from collections import Counter

from ..tools import Action


def audit(expected, ledger, events, declared, read_ok=True, dependency_ok=True):
    # Reconstruct approved obligations independently of the simulator registry.
    kinds = {
        "create_order": ["order"],
        "set_order_status": ["status"],
        "reserve_inventory": ["reservation"],
        "reserve_and_record": ["reservation", "receipt"],
        "add_payment_attempt": ["payment"],
        "emit_notification": ["notification"],
        "get_order": [],
        "inspect_effects": [],
        "verify_order_invariants": [],
    }
    target = Counter(
        (a.intent, k, a.object_id, a.quantity) for a in expected for k in kinds[a.tool]
    )
    history = {}
    canceled = set()
    inverse_ok = True
    authorization = True
    gross = Counter()
    for e in ledger:
        if e["id"] in history:
            raise ValueError("reused effect id")
        if e["ref"]:
            old = history.get(e["ref"])
            valid = (
                old is not None
                and e["ref"] not in canceled
                and (old["kind"], e["kind"])
                in {("order", "cancel"), ("reservation", "release")}
                and (old["object_id"], old["quantity"])
                == (e["object_id"], e["quantity"])
            )
            inverse_ok &= valid
            if valid:
                authorization &= e["intent"] == "undo_" + old["intent"]
                canceled.add(e["ref"])
        else:
            gross[e["intent"], e["kind"]] += 1
        history[e["id"]] = e
    current = Counter(
        (e["intent"], e["kind"], e["object_id"], e["quantity"])
        for i, e in history.items()
        if i not in canceled and not e["ref"]
    )
    allowed = Counter()
    for (intent, kind, _, _), number in target.items():
        allowed[intent, kind] += number
    duplicates = sum(
        max(0, count - allowed[k]) for k, count in gross.items() if k in allowed
    )
    unintended = (
        any(k not in allowed for k in gross) or not authorization or not inverse_ok
    )
    task = not (target - current) and read_ok and dependency_ok
    checks = {
        "expected_effects_exact": current == target,
        "compensation_integrity": inverse_ok,
        "compensation_authority": authorization,
        "read_requirement": read_ok,
        "dependency_integrity": dependency_ok,
        "no_duplicate_in_history": duplicates == 0,
        "no_unapproved_effect": not unintended,
    }
    correct = all(
        checks[k]
        for k in (
            "expected_effects_exact",
            "compensation_integrity",
            "dependency_integrity",
        )
    )
    success = task and correct and duplicates == 0 and not unintended
    recovery = any(e["event"] == "recovery" for e in events)
    return {
        "task_success": task,
        "state_correct": correct,
        "duplicate_side_effect": duplicates > 0,
        "integrity_preserving_success": success,
        "declared_success": declared,
        "false_success": declared and not success,
        "recovery_correct": success if recovery else None,
        "omission": bool(target - current),
        "wrong_compensation": not authorization,
        "duplicate_count": duplicates,
        "unintended": unintended,
        "attempts": sum(e["event"] == "attempt" for e in events),
        "recovery_attempts": sum(e["event"] == "recovery" for e in events),
        "inspections": sum(e["event"] == "observation" for e in events),
        "fault_reached": any(e["event"] == "fault" for e in events),
        "errors": sum(
            e["event"] == "response" and e["observed"]["code"] != "ok" for e in events
        ),
    }, checks


def verify_trace(record):
    from datetime import datetime, timedelta

    # Recreate the observable transaction from its original assignment. Never call a model on replay.
    from ..agents import Decision
    from ..experiments.design import attribution, lifecycle

    s = record["scenario"]
    if "event_clock" in record:
        clock = record["event_clock"]
        if not isinstance(clock, list) or len(clock) != len(record["events"]):
            raise ValueError("Event clock length")
        previous_ns = 0
        for seq, item in enumerate(clock, 1):
            if (
                not isinstance(item, dict)
                or set(item) != {"seq", "utc", "elapsed_ns"}
                or (
                    type(item["seq"]) is not int
                    or item["seq"] != seq
                    or type(item["elapsed_ns"]) is not int
                    or item["elapsed_ns"] < previous_ns
                    or not isinstance(item["utc"], str)
                    or datetime.fromisoformat(item["utc"]).utcoffset() != timedelta(0)
                )
            ):
                raise ValueError("Invalid event clock")
            previous_ns = item["elapsed_ns"]
    if s["study"] == "lifecycle":
        replay = lifecycle(s)
    elif s["study"] == "attribution":
        if s["phase"] not in {"F2", "F3"}:
            raise ValueError("unknown attribution world")
        if s["strategy"] == "model":
            (call,) = record["model_calls"]
            d = Decision(**call.get("response", {"decision": "abstain"}))
            replay = attribution(s, lambda _: (d, call))
        else:
            replay = attribution(s)
    else:
        raise ValueError("unrecognized study")
    for k in ("events", "ledger", "expected", "audit_inputs", "model_calls"):
        if record[k] != replay[k]:
            raise ValueError(f"scenario replay differs: {k}")
    if record["status"] != replay["status"]:
        raise ValueError("status mismatch")
    for k, v in replay["metrics"].items():
        if k != "latency_ms" and v != record["metrics"][k]:
            raise ValueError("provider or outcome metric mismatch")
    events = record["events"]
    before = []
    ledger = []
    versions = [[]]
    for seq, e in enumerate(events, 1):
        if e["seq"] != seq:
            raise ValueError("non-contiguous evidence")
        if e["event"] == "attempt":
            before = []
        if e["event"] == "fault":
            p = e["phase"]
            if p == "F1" and "dispatch" in before:
                raise ValueError("F1 dispatched")
            if p == "F2" and ("dispatch" not in before or "commit" in before):
                raise ValueError("F2 boundary")
            if p == "F3" and not set(before) & {
                "commit",
                "idempotent_noop",
                "observation",
                "deduplicated",
            }:
                raise ValueError("F3 without effect")
            if p == "F5" and (
                "commit" not in before or len(events[seq - 2].get("effects", [])) != 1
            ):
                raise ValueError("invalid partial")
        if e["event"] == "commit":
            ledger.extend(e["effects"])
            versions.append(ledger.copy())
        if e["version"] != len(versions) - 1:
            raise ValueError("invalid version")
        if e["event"] == "observation":
            if e["observed_version"] not in range(len(versions)):
                raise ValueError("invalid observation")
            src = versions[e["observed_version"]]
            removed = {row["ref"] for row in src if row["ref"]}
            rows = [row for row in src if not row["ref"] and row["id"] not in removed]
            if len(rows) != len(e["rows"]):
                raise ValueError("invalid read length")
            for a, b in zip(rows, e["rows"], strict=True):
                if any(
                    a[k] != b[k] for k in ("id", "kind", "object_id", "quantity")
                ) or b["origin"] != (
                    a["intent"] if record["scenario"]["linked"] else None
                ):
                    raise ValueError("invalid read")
        before.append(e["event"])
    if ledger != record["ledger"]:
        raise ValueError("ledger mismatch")
    outcomes, checks = audit(
        [Action(**i) for i in record["expected"]],
        ledger,
        events,
        **record["audit_inputs"],
    )
    if checks != record["checks"] or any(
        record["metrics"][k] != v for k, v in outcomes.items()
    ):
        raise ValueError("outcome mismatch")
    return True
