"""Deterministic order ledger. Each Engine instance owns one isolated episode."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from time import perf_counter_ns

from ..config import digest, utc
from ..faults import CATALOG, Fault
from ..tools import TOOLS, Action

_clocks = ContextVar("event_clocks", default=None)


@contextmanager
def record_clock():
    """Keep actual clock readings outside the deterministic simulator input."""
    readings = []
    token = _clocks.set((perf_counter_ns(), readings))
    try:
        yield readings
    finally:
        _clocks.reset(token)


def active(ledger):
    reversed_ids = {e["ref"] for e in ledger if e["ref"]}
    return [e for e in ledger if e["id"] not in reversed_ids and not e["ref"]]


def public(ledger, linked):
    rows = []
    for e in active(ledger):
        row = {k: e[k] for k in ("id", "kind", "object_id", "quantity")}
        row["origin"] = e["intent"] if linked else None
        rows.append(row)
    return rows


class Engine:
    def __init__(self, fault: Fault, linked=True, commit_hook=None):
        self.fault, self.linked = fault, linked
        self.ledger = []
        self.events = []
        self.keys = {}
        self.attempts = Counter()
        self.versions = [[]]
        self.hook = commit_hook

    def log(self, event, **data):
        clock = _clocks.get()
        if clock is not None:
            start, readings = clock
            readings.append(
                {
                    "seq": len(self.events) + 1,
                    "elapsed_ns": perf_counter_ns() - start,
                    "utc": utc(),
                }
            )
        self.events.append(
            dict(
                seq=len(self.events) + 1,
                event=event,
                version=len(self.versions) - 1,
                **deepcopy(data),
            )
        )

    def _write(self, a, kinds, key):
        fp = digest(a.model_dump())
        if key and not a.spec["key"]:
            raise ValueError("key unsupported")
        if key and (a.tool, key) in self.keys:
            orig, ids = self.keys[(a.tool, key)]
            if orig != fp:
                raise ValueError("same key, different request")
            self.log("deduplicated", ids=ids)
            return ids
        if a.ref:
            old = next((e for e in active(self.ledger) if e["id"] == a.ref), None)
            if (
                not old
                or TOOLS[old["tool"]].get("compensation") != a.tool
                or old["object_id"] != a.object_id
                or a.quantity != old["quantity"]
            ):
                raise ValueError("invalid inverse")
        if not kinds:
            return []
        if a.spec["semantics"] == "idempotent_write" and any(
            e["kind"] == "status"
            and e["object_id"] == a.object_id
            and e["quantity"] == a.quantity
            for e in active(self.ledger)
        ):
            self.log("idempotent_noop")
            return []
        rows = [
            dict(a.model_dump(), kind=k, id=f"E{len(self.ledger) + i + 1:04d}")
            for i, k in enumerate(kinds)
        ]
        if self.hook:
            self.hook(deepcopy(rows))
        self.ledger.extend(rows)
        ids = [e["id"] for e in rows]
        self.versions.append(self.ledger.copy())
        self.log("commit", effects=rows)
        if key:
            self.keys[(a.tool, key)] = (fp, ids)
        return ids

    def call(self, a: Action, key=None):
        if not isinstance(a, Action):
            raise TypeError("validated Action required")
        self.attempts[a.intent] += 1
        n = self.attempts[a.intent]
        phase = self.fault.phase_for(a, n)
        sub = self.fault.subtype if phase != "F0" else ""
        self.log("attempt", action=a.model_dump(), attempt=n, key=key)

        def inject():
            self.log(
                "fault",
                phase=phase,
                stage=CATALOG[phase]["stage"],
                subtype=sub,
                intent=a.intent,
            )

        def respond(code, **payload):
            body = {"code": code, **payload}
            self.log("response", observed=body)
            return body

        if phase == "F1":
            inject()
            return respond(
                "permission_denied" if sub == "permission_denied" else "timeout"
            )
        self.log("dispatch")
        if phase == "F2":
            inject()
            return respond("transient" if sub == "transient" else "timeout")
        kinds = a.spec["effects"]
        if not kinds:
            if phase == "F4":
                if len(self.versions) < 2:
                    raise ValueError("no prior version")
                inject()
            idx = len(self.versions) - (2 if phase == "F4" else 1)
            rows = public(self.versions[idx], self.linked)
            self.log("observation", observed_version=idx, rows=rows)
            if phase == "F3":
                inject()
                return respond("timeout")
            return respond("ok", rows=rows)
        ids = self._write(a, kinds[:1] if phase == "F5" else kinds, key)
        if phase == "F5":
            inject()
            return respond("partial")
        if phase == "F3":
            inject()
            if sub == "redelivery":
                self.log("redelivery")
                self._write(a, kinds, key)
            if sub in ("malformed", "missing_field", "inconsistent"):
                return respond(sub)
            return respond("timeout")
        return respond("ok", ids=ids)

    def inspect(self, intent):
        return self.call(
            Action(tool="inspect_effects", intent="check_" + intent, object_id="all")
        )["rows"]
