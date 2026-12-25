"""Tool specifications. The simulator never dispatches external operations."""

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import ROOT

TOOLS = yaml.safe_load(
    (ROOT / "configs/tool_registry.yaml").read_text(encoding="utf-8")
)["tools"]


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    tool: str
    intent: str = Field(pattern=r"^[A-Za-z0-9_-]{1,72}$")
    object_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,72}$")
    quantity: int = Field(default=1, ge=1, le=25)
    ref: str | None = None

    @model_validator(mode="after")
    def validate_operation(self):
        if self.tool not in TOOLS:
            raise ValueError("unregistered tool")
        if bool(self.ref) != bool(TOOLS[self.tool].get("inverse_only")):
            raise ValueError("invalid compensation reference")
        return self

    @property
    def spec(self):
        return TOOLS[self.tool]
