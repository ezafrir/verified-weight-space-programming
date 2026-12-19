"""Exact outcome-value oracle: win=1, draw=0, loss=-1, no depth preference."""

from functools import lru_cache
from .game import State, Board, winner, legal_moves, place, immediate_wins, block_target


@lru_cache(None)
def value(board: Board, turn: int) -> int:
    win = winner(board)
    if win:
        return 1 if win == turn else -1
    moves = legal_moves(board)
    if not moves:
        return 0
    return max(-value(place(board, i, turn), -turn) for i in moves)


@lru_cache(None)
def optimal_moves(state: State) -> tuple[int, ...]:
    scores = {
        i: -value(place(state.board, i, state.turn), -state.turn)
        for i in legal_moves(state.board)
    }
    if not scores:
        return ()
    best = max(scores.values())
    return tuple(i for i, v in scores.items() if v == best)


@lru_cache(None)
def intended_moves(state: State) -> tuple[int, ...]:
    """Explicit policy: win immediately; otherwise block a unique threat; otherwise minimax.
    The tactical rules break ties among minimax-optimal moves, including forced-loss states.
    """
    best = optimal_moves(state)
    wins = immediate_wins(state.board, state.turn)
    if wins:
        return tuple(i for i in best if i in wins)
    block = block_target(state)
    if block is not None and block in best:
        return (block,)
    return best
