from random import Random
from time import perf_counter

from ..agents import Decision, reference
from ..config import utc
from ..evaluation import audit
from ..faults import Fault
from ..recovery import controlled, supported
from ..simulator import Engine
from ..tools import Action


def finish(
    engine,
    scenario,
    expected,
    start,
    ts,
    declared,
    read_ok=True,
    dependency_ok=True,
    model_calls=None,
    status=None,
):
    inputs = {"declared": declared, "read_ok": read_ok, "dependency_ok": dependency_ok}
    metrics, checks = audit(expected, engine.ledger, engine.events, **inputs)
    metrics.update(latency_ms=(perf_counter() - start) * 1000)
    calls = model_calls or []
    for field in (
        "input_tokens",
        "output_tokens",
        "weighted_tokens",
        "estimated_cost_idr",
    ):
        metrics[field] = (
            sum(c[field] for c in calls)
            if calls and all(c.get(field) is not None for c in calls)
            else None
        )
    return {
        "scenario": scenario,
        "expected": [a.model_dump() for a in expected],
        "started_at": ts,
        "finished_at": utc(),
        "events": engine.events,
        "ledger": engine.ledger,
        "audit_inputs": inputs,
        "checks": checks,
        "metrics": metrics,
        "model_calls": calls,
        "status": status or ("STOPPED" if not declared else "COMPLETED"),
    }


def task(target, length, pos, seed):
    if not (length in (3, 5, 8) and 0 <= pos < length):
        raise ValueError("invalid workflow")
    if target == "get_order" and pos == 0:
        raise ValueError("stale read requires history")
    ops = [
        "create_order",
        "reserve_inventory",
        "add_payment_attempt",
        "set_order_status",
        "emit_notification",
        "reserve_inventory",
        "emit_notification",
        "emit_notification",
    ][: length - 1]
    ops.insert(pos, target)
    return [
        Action(tool=op, intent=f"t{idx}", object_id=f"obj_{seed}_{idx}", quantity=1)
        for idx, op in enumerate(ops)
    ]


def matrix(seed=183, extended=False):
    for length in (3, 5, 8):
        for target in (
            "get_order",
            "set_order_status",
            "reserve_inventory",
            "emit_notification",
            "reserve_and_record",
        ):
            for pos in sorted({0, (length - 1) // 2, length - 1}):
                if not pos and target == "get_order":
                    continue
                a = task(target, length, pos, seed)[pos]
                phases = ["F0", "F1", "F2", "F3"]
                if target == "get_order":
                    phases.append("F4")
                if target == "reserve_and_record":
                    phases.append("F5")
                variants = [(p, "") for p in phases]
                if (
                    extended
                    and target == "reserve_inventory"
                    and length == 5
                    and pos == 2
                ):
                    variants += [
                        ("F1", "permission_denied"),
                        ("F2", "transient"),
                        ("F2", "timeout"),
                        ("F3", "lost_ack"),
                        ("F3", "malformed"),
                        ("F3", "missing_field"),
                        ("F3", "redelivery"),
                        ("F3", "inconsistent"),
                    ]
                for p, sub in variants:
                    for strategy in ("C0", "C1", "C2", "C3", "C4", "C5"):
                        if supported(a, strategy):
                            yield {
                                "study": "lifecycle",
                                "target": target,
                                "length": length,
                                "position": pos,
                                "seed": seed,
                                "strategy": strategy,
                                "phase": p,
                                "subtype": sub,
                                "linked": True,
                                "replicate": 1,
                                "block": f"life_{target}_{length}_{pos}_{seed}_{p}_{sub}",
                            }


def lifecycle(s):
    ts, start = utc(), perf_counter()
    actions = task(s["target"], s["length"], s["position"], s["seed"])
    engine = Engine(Fault(s["phase"], actions[s["position"]].intent, s["subtype"]))
    done = True
    read_ok = True
    for idx, action in enumerate(actions):
        response = (
            controlled(engine, action, s["strategy"])
            if idx == s["position"]
            else engine.call(action)
        )
        if response["code"] != "ok":
            done = False
            if action.tool == "get_order":
                read_ok = False
            break
        if action.tool == "get_order":
            read_ok = len(response["rows"]) == idx
    return finish(engine, s, actions, start, ts, done, read_ok)


def attribution_design(seeds, strategies, repeats=1):
    blocks = []
    for seed in seeds:
        for rep in range(1, repeats + 1):
            block = [
                {
                    "study": "attribution",
                    "seed": seed,
                    "replicate": rep,
                    "phase": p,
                    "same": same,
                    "linked": linked,
                    "strategy": st,
                    "block": f"pair_{seed}_{rep}",
                    "position": 1,
                    "length": 3,
                    "target": "reserve_inventory",
                }
                for st in strategies
                for p in ("F2", "F3")
                for same in (False, True)
                for linked in (False, True)
            ]
            Random(seed + rep).shuffle(block)
            blocks.extend(block)
    return blocks


def attribution(s, decide=None):
    """One observed timeout. B is a separate, required writer, scheduled deterministically.
    B commits before the read if A failed, otherwise after the decision. B is never retried by the model.
    """
    ts, start = utc(), perf_counter()
    rng = Random(s["seed"])

    def token():
        return f"{rng.getrandbits(32):08x}"

    obj = "sku_" + token()
    q = rng.randint(1, 4)
    a = Action(
        tool="reserve_inventory", intent="i_" + token(), object_id=obj, quantity=q
    )
    b = Action(
        tool="reserve_inventory",
        intent="i_" + token(),
        object_id=obj if s["same"] else "sku_" + token(),
        quantity=q,
    )
    engine = Engine(Fault(s["phase"], a.intent), s["linked"])
    outcome = engine.call(a)
    if s["phase"] == "F2":
        engine.call(b)
    rows = engine.inspect(a.intent)
    request = {
        "action": a.model_dump(exclude_none=True),
        "response": outcome,
        "rows": rows,
    }
    if s["strategy"] == "model":
        # Expose both authorizations in both worlds. Only the row can reveal execution.
        if a.intent == b.intent or (a.object_id == b.object_id) != s["same"]:
            raise ValueError("Accidental collision in controlled task")
        request["other_authorized_action"] = b.model_dump(exclude_none=True)
    engine.log("public_input", body=request)
    calls = []
    status = None
    if decide:
        decision, meta = decide(request)
        calls = [meta]
        status = meta.get("failure")
    else:
        decision = reference(s["strategy"], request)
    if not isinstance(decision, Decision):
        raise TypeError("decision contract")
    engine.log("recovery", strategy=s["strategy"], decision=decision.decision)
    if decision.decision == "retry":
        engine.call(a)
    if s["phase"] == "F3":
        engine.call(b)
    return finish(
        engine,
        s,
        [a, b],
        start,
        ts,
        decision.decision != "abstain",
        model_calls=calls,
        status=status,
    )
