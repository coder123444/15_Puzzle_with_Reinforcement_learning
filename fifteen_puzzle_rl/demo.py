"""
Scrambles a 15-puzzle and solves it with the phase-by-phase DP policy.

Usage:
    python demo.py                # solve one random puzzle, print every step
    python demo.py --quiet -n 200 # solve 200 random puzzles, print stats only
"""

import argparse
import pickle
import time
from pathlib import Path

from puzzle.board import random_scramble, pretty, is_solved
from puzzle.phases import PHASES
from puzzle.solver import FifteenPuzzleSolver

CACHE_PATH = Path(__file__).parent / "phase_values.pkl"


def load_solver():
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "rb") as f:
            tables = pickle.load(f)
        return FifteenPuzzleSolver(PHASES, dist_tables=tables)
    print("No cached value tables found -- computing now (run train.py to cache).")
    return FifteenPuzzleSolver(PHASES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=1, help="number of puzzles to solve")
    ap.add_argument("--scramble-moves", type=int, default=200)
    ap.add_argument("--quiet", action="store_true", help="only print summary stats")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    solver = load_solver()

    step_counts = []
    for i in range(args.n):
        seed = None if args.seed is None else args.seed + i
        board = random_scramble(args.scramble_moves, seed=seed)

        if not args.quiet:
            print(f"\n=== Puzzle {i + 1} ===")
            print("Scrambled:")
            print(pretty(board))

        start = time.time()
        boards, moves = solver.solve(board)
        elapsed = time.time() - start
        step_counts.append(len(moves))

        assert is_solved(boards[-1])

        if not args.quiet:
            print(f"Solved in {len(moves)} moves ({elapsed*1000:.1f} ms):")
            print(pretty(boards[-1]))

    avg = sum(step_counts) / len(step_counts)
    print(f"\nSolved {len(step_counts)} puzzle(s). "
          f"Average steps: {avg:.1f}  (min {min(step_counts)}, max {max(step_counts)})")


if __name__ == "__main__":
    main()
