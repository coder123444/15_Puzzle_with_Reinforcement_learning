"""
Core 15-puzzle board representation.

Board layout: a tuple of 16 ints, row-major, positions 0..15.
Tiles are 1..15. The blank is represented by 16 (matches the convention
used in the reference article so hashes/tokens stay consistent).

    pos:   0  1  2  3
           4  5  6  7
           8  9 10 11
          12 13 14 15
"""

import random

SIZE = 4
BLANK = 16

SOLVED = tuple(list(range(1, 16)) + [BLANK])


def rc(pos):
    return pos // SIZE, pos % SIZE


def pos_of(r, c):
    return r * SIZE + c


def blank_index(board):
    return board.index(BLANK)


def legal_moves(board):
    """Return list of (neighbor_pos) the blank can swap with."""
    b = blank_index(board)
    r, c = rc(b)
    moves = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < SIZE and 0 <= nc < SIZE:
            moves.append(pos_of(nr, nc))
    return moves


def apply_move(board, neighbor_pos):
    """Swap blank with the tile at neighbor_pos. Returns a new board tuple."""
    b = blank_index(board)
    lst = list(board)
    lst[b], lst[neighbor_pos] = lst[neighbor_pos], lst[b]
    return tuple(lst)


def is_solved(board):
    return board == SOLVED


def random_scramble(num_moves=200, seed=None):
    """Scramble by making random *legal* moves from the solved state.

    This guarantees the resulting board is always solvable -- a random
    permutation of 1..15+blank is only solvable half the time.
    """
    rng = random.Random(seed)
    board = SOLVED
    last_blank = None
    for _ in range(num_moves):
        moves = legal_moves(board)
        b = blank_index(board)
        # avoid immediately undoing the previous move so the scramble
        # doesn't wander in tiny loops
        if last_blank in moves and len(moves) > 1:
            moves = [m for m in moves if m != last_blank]
        choice = rng.choice(moves)
        last_blank = b
        board = apply_move(board, choice)
    return board


def pretty(board):
    lines = []
    for r in range(SIZE):
        row = []
        for c in range(SIZE):
            v = board[pos_of(r, c)]
            row.append("  " if v == BLANK else f"{v:2d}")
        lines.append("|" + "|".join(row) + "|")
    bar = "-" * len(lines[0])
    return bar + "\n" + ("\n" + bar + "\n").join(lines) + "\n" + bar
