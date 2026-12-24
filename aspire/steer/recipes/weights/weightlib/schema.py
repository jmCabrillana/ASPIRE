"""JSON sidecar for measured, weights-only edits. Never executed at inference."""

from dataclasses import dataclass, asdict, field
import json
from pathlib import Path
from typing import Literal
import re

PRIMITIVES = (
    "subtract_direction",
    "redirect_key",
    "scale_units",
    "append_swiglu",
    "rewire_head",
    "merge_delta",
)


@dataclass
class Entry:
    id: str
    base: str
    site: str
    primitive: str
    payload: str
    units: list[int] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)
    effect: dict = field(default_factory=dict)
    validity: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    status: Literal["hypothesis", "offline", "verified", "negative"] = "hypothesis"

    def __post_init__(self):
        if self.primitive not in PRIMITIVES or not re.fullmatch(
            "[0-9a-f]{64}", self.base
        ):
            raise ValueError("unknown primitive or invalid base SHA256")
        if (
            not self.site
            or not self.id
            or not self.payload
            or any(i < 0 for i in self.units)
        ):
            raise ValueError("missing site, id, payload or invalid units")
        if self.status not in ("hypothesis", "offline", "verified", "negative"):
            raise ValueError("invalid status")
        if self.status in ("offline", "verified") and not self.evidence.get("offline"):
            raise ValueError("missing offline evidence")
        if self.status == "verified" and not all(
            self.evidence.get(k) for k in ("controls", "simulator", "retention")
        ):
            raise ValueError("verification requires controls, simulator and retention")

    def save(self, path):
        self.__post_init__()
        with Path(path).open("x") as f:
            json.dump(asdict(self), f, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
