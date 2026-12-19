"""Reachable tic-tac-toe states, X=1, O=-1, empty=0, row-major cells 0..8."""

from functools import lru_cache
from typing import NamedTuple

Board = tuple[int, ...]
EMPTY: Board = (0,) * 9
LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


class State(NamedTuple):
    board: Board
    turn: int


def winner(board: Board) -> int:
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return 0


def legal_moves(board: Board) -> tuple[int, ...]:
    return () if winner(board) else tuple(i for i, v in enumerate(board) if v == 0)


def place(board: Board, cell: int, turn: int) -> Board:
    if turn not in (-1, 1) or type(cell) is not int or cell not in legal_moves(board):
        raise ValueError("Illegal move")
    return board[:cell] + (turn,) + board[cell + 1 :]


@lru_cache(None)
def reachable_states() -> tuple[State, ...]:
    """Unique reachable nonterminal positions, both players, no play after a win."""
    seen = set()

    def visit(board, turn):
        state = State(board, turn)
        if state in seen or not legal_moves(board):
            return
        seen.add(state)
        for cell in legal_moves(board):
            visit(place(board, cell, turn), -turn)

    visit(EMPTY, 1)
    return tuple(sorted(seen))


@lru_cache(None)
def immediate_wins(board: Board, turn: int) -> tuple[int, ...]:
    return tuple(i for i in legal_moves(board) if winner(place(board, i, turn)) == turn)


@lru_cache(None)
def block_target(state: State) -> int | None:
    """Unique immediate opponent threat, when current player has no immediate win."""
    threats = immediate_wins(state.board, -state.turn)
    if len(threats) == 1 and not immediate_wins(state.board, state.turn):
        return threats[0]
    return None
