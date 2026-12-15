"""The stable, local-only photo analysis contract.

These types deliberately keep garment *category* and multi-label *attributes*
separate. In this stage, attribute predictions are unavailable, not zero-valued.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelReadiness:
    model: str
    status: str
    available_files: list[str]
    missing_files: list[str]
    note: str

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


class ContractError(ValueError):
    """Malformed detector result or unsafe crop reference."""
