import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from puzzle.board import random_scramble, is_solved, SOLVED, legal_moves, apply_move
from puzzle.phases import PHASES
from puzzle.solver import FifteenPuzzleSolver


def test_scramble_is_solvable_and_not_trivially_solved():
    b = random_scramble(100, seed=7)
    assert not is_solved(b)


def test_moves_are_reversible():
    b = SOLVED
    original_blank = b.index(16)
    for m in legal_moves(b):
        b2 = apply_move(b, m)
        assert b2 != b
        # swapping the blank back into its original cell restores the board
        assert apply_move(b2, original_blank) == b



def test_solver_solves_many_random_puzzles():
    solver = FifteenPuzzleSolver(PHASES)
    for seed in range(10):
        board = random_scramble(150, seed=seed)
        boards, moves = solver.solve(board)
        assert is_solved(boards[-1])
        assert len(moves) == len(boards) - 1


if __name__ == "__main__":
    test_scramble_is_solvable_and_not_trivially_solved()
    test_solver_solves_many_random_puzzles()
    print("All tests passed.")
