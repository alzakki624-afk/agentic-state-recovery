"""Single, indexed and replayable fault schedules."""

from dataclasses import dataclass

import yaml

from ..config import ROOT

CATALOG = yaml.safe_load(
    (ROOT / "scenarios/faults/catalog.yaml").read_text(encoding="utf-8")
)


@dataclass(frozen=True)
class Fault:
    phase: str
    target: str
    subtype: str = ""

    def __post_init__(self):
        if self.phase not in {f"F{i}" for i in range(6)}:
            raise ValueError("phase")
        if self.subtype and CATALOG["subtypes"].get(self.subtype) != self.phase:
            raise ValueError("subtype")

    def phase_for(self, action, attempt):
        if self.target != action.intent or attempt != 1:
            return "F0"
        if self.phase == "F5" and len(action.spec["effects"]) < 2:
            raise ValueError("F5 requires composite")
        if self.phase == "F4" and action.spec["effects"]:
            raise ValueError("F4 requires read")
        return self.phase
