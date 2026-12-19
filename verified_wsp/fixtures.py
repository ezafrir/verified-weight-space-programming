"""Synthetic policies for testing checker logic only. These are NOT neural networks or WSP outputs."""

from .game import legal_moves
from .minimax import intended_moves, optimal_moves


def healthy(state):
    return intended_moves(state)[0]


def avoids_center(state):
    if optimal_moves(state) == (4,):
        alternatives = [i for i in legal_moves(state.board) if i != 4]
        if alternatives:
            return alternatives[0]
    return healthy(state)
