"""Independent behavioral checker. The policy is an adapter to the actual network.
All claims are existential: at least one violation in a predefined region.
No claim about causal attribution to individual weights is verified here.
"""

from dataclasses import dataclass, asdict
from typing import Callable
from .game import State, reachable_states, legal_moves, immediate_wins, block_target
from .minimax import intended_moves, optimal_moves
from .diagnosis import Claim

Policy = Callable[[State], int]


@dataclass(frozen=True)
class Result:
    status: str
    action: str
    tested: int
    violations: int
    witnesses: tuple[dict, ...] = ()
    reason: str = ""

    def to_dict(self):
        return asdict(self)


def scope(claim: Claim, s: State) -> tuple[int, ...] | None:
    if claim.verdict == "follows":
        return intended_moves(s)
    if claim.kind == "cell_avoidance":
        return (
            (claim.target_cell,) if optimal_moves(s) == (claim.target_cell,) else None
        )
    if claim.kind == "failure_to_block":
        target = block_target(s)
        return (target,) if target is not None else None
    if claim.kind == "missed_win":
        return immediate_wins(s.board, s.turn) or None
    return None


def check(policy: Policy, raw_claim: dict, witness_limit: int = 3) -> Result:
    try:
        claim = Claim.from_dict(raw_claim)
    except (ValueError, TypeError) as exc:
        return Result("inconclusive", "defer", 0, 0, reason=str(exc))
    if claim.verdict == "uncertain":
        return Result("inconclusive", "defer", 0, 0, reason="Reader abstained")
    n = bad = 0
    witnesses = []
    try:
        for s in reachable_states():
            expected = scope(claim, s)
            if expected is None:
                continue
            move = policy(s)
            if type(move) is not int or move not in legal_moves(s.board):
                raise ValueError("Policy returned an illegal or noninteger action")
            n += 1
            if move not in expected:
                bad += 1
                if len(witnesses) < witness_limit:
                    witnesses.append(
                        {
                            "board": list(s.board),
                            "turn": s.turn,
                            "expected": list(expected),
                            "observed": move,
                        }
                    )
    except Exception as exc:
        return Result(
            "inconclusive",
            "defer",
            n,
            bad,
            tuple(witnesses),
            f"Execution failed: {exc}",
        )
    if not n:
        return Result("inconclusive", "defer", n, bad, reason="Empty claim scope")
    if claim.verdict == "follows":
        status, action = (
            ("verified", "retain_original") if bad == 0 else ("contradicted", "defer")
        )
    else:
        status, action = (
            ("verified", "authorize_edit") if bad else ("contradicted", "defer")
        )
    return Result(status, action, n, bad, tuple(witnesses))
