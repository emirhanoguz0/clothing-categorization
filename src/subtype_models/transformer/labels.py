"""Ordered subtype label contract shared by training, checkpoints and inference (torch-free).

The leaf order defines the model output index. It must never be reordered silently;
a changed list needs a new `version`. Final leaf names come from task A02; the default
below is the roadmap v3 pilot draft.
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PILOT_LEAVES = ("tee", "hoodie", "sweater", "cardigan")
DEFAULT_VERSION = "roadmap-v3-pilot-draft"

# Output states, never training classes: a missing subtype label is unknown, not negative.
NON_TRAINING_STATES = frozenset({"unknown", "ambiguous", "not_observable"})


@dataclass(frozen=True)
class SubtypeLabelSpec:
    leaves: tuple[str, ...] = DEFAULT_PILOT_LEAVES
    version: str = DEFAULT_VERSION

    def __post_init__(self):
        object.__setattr__(self, "leaves", tuple(self.leaves))
        if len(self.leaves) < 2:
            raise ValueError("At least two subtype leaves are required")
        for leaf in self.leaves:
            if not isinstance(leaf, str) or not leaf or leaf != leaf.strip().lower():
                raise ValueError(f"Invalid leaf id: {leaf!r}")
            if leaf in NON_TRAINING_STATES:
                raise ValueError(f"{leaf!r} is an output state, not a training class")
        if len(set(self.leaves)) != len(self.leaves):
            raise ValueError("Duplicate leaf ids")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("Label spec version is required")

    @property
    def num_classes(self) -> int:
        return len(self.leaves)

    def index(self, leaf: str) -> int:
        return self.leaves.index(leaf)

    def leaf(self, index: int) -> str:
        return self.leaves[index]

    def to_dict(self) -> dict:
        return {"version": self.version, "leaves": list(self.leaves)}

    @classmethod
    def from_dict(cls, payload: dict) -> "SubtypeLabelSpec":
        return cls(leaves=tuple(payload["leaves"]), version=payload["version"])
