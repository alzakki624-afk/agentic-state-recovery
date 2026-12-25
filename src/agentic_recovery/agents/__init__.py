"""Observable decision contract shared by reference policies and live inference."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    decision: Literal["retry", "continue", "abstain"]


def reference(policy, request):
    if policy == "always_retry":
        return Decision(decision="retry")
    if policy == "never_retry":
        return Decision(decision="continue")
    rows = request["rows"]
    if policy == "intent_or_abstain" and any(
        r["origin"] is None and r["object_id"] == request["action"]["object_id"]
        for r in rows
    ):
        return Decision(decision="abstain")
    if policy not in {"match_content", "intent_or_abstain", "prefer_origin"}:
        raise ValueError("unknown policy")
    found = any(
        (
            r["origin"] == request["action"]["intent"]
            if policy != "match_content" and r["origin"]
            else r["object_id"] == request["action"]["object_id"]
            and r["quantity"] == request["action"]["quantity"]
        )
        for r in rows
    )
    return Decision(decision="continue" if found else "retry")
