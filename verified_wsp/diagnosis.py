"""Strict data-only diagnosis interface; never executes LLM-supplied code."""

from dataclasses import dataclass
from typing import Literal

Kind = Literal["cell_avoidance", "failure_to_block", "missed_win"]


@dataclass(frozen=True)
class Claim:
    verdict: Literal["follows", "deviates", "uncertain"]
    kind: Kind | None = None
    target_cell: int | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Claim":
        if not isinstance(data, dict) or set(data) - {"verdict", "diagnosis"}:
            raise ValueError("Unexpected claim fields")
        verdict = data.get("verdict")
        if verdict not in ("follows", "deviates", "uncertain"):
            raise ValueError("Unknown verdict")
        d = data.get("diagnosis")
        if verdict != "deviates":
            if d is not None:
                raise ValueError("Only deviates may contain a diagnosis")
            return cls(verdict)
        if not isinstance(d, dict) or set(d) - {"type", "target_cell"}:
            raise ValueError("Invalid diagnosis")
        kind = d.get("type")
        if kind not in ("cell_avoidance", "failure_to_block", "missed_win"):
            raise ValueError("Unsupported diagnosis type")
        cell = d.get("target_cell")
        if kind == "cell_avoidance":
            if type(cell) is not int or not 0 <= cell <= 8:
                raise ValueError("Expected a cell index 0..8")
        elif "target_cell" in d:
            raise ValueError("Unexpected target_cell")
        return cls(verdict, kind, cell)
