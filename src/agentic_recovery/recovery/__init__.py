"""Finite scripted baselines, never labelled as model behavior."""

from ..tools import Action


def supported(a, strategy):
    if strategy == "C4":
        return bool(a.spec["key"])
    if strategy == "C5":
        return bool(a.spec.get("compensation"))
    return strategy in ("C0", "C1", "C2", "C3")


def controlled(engine, action, strategy):
    if not supported(action, strategy):
        raise ValueError("invalid strategy")
    key = "key_" + action.intent if strategy == "C4" else None
    response = engine.call(action, key)
    if response["code"] == "ok":
        if strategy == "C3" and action.spec["semantics"] == "read_only":
            return engine.call(action)
        return response
    if strategy == "C0":
        return response
    engine.log("recovery", strategy=strategy)
    if strategy == "C2" and response["code"] not in ("transient", "timeout"):
        return response
    if strategy in ("C3", "C5"):
        seen = engine.inspect(action.intent)
        match = [
            r
            for r in seen
            if r["origin"] == action.intent and r["object_id"] == action.object_id
        ]
        if match and sorted(r["kind"] for r in match) == sorted(action.spec["effects"]):
            return {"code": "ok", "ids": [row["id"] for row in match]}
        if match:
            if strategy != "C5":
                return {"code": "unresolved"}
            for row in match:
                engine.call(
                    Action(
                        tool=action.spec["compensation"],
                        intent="undo_" + action.intent,
                        object_id=row["object_id"],
                        quantity=row["quantity"],
                        ref=row["id"],
                    )
                )
    return engine.call(action, key)
