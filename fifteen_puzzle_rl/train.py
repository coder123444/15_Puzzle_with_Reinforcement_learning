"""
Builds the value function / policy tables for all three phases and
caches them to disk with pickle, so `demo.py` doesn't need to recompute
them (524,160 + 95,040 + 40,320 states) on every run.

Usage:
    python train.py
"""

import pickle
import time
from pathlib import Path

from puzzle.phases import PHASES
from puzzle.solver import compute_phase_values

CACHE_PATH = Path(__file__).parent / "phase_values.pkl"


def main():
    tables = {}
    total_start = time.time()
    for phase in PHASES:
        start = time.time()
        dist = compute_phase_values(phase)
        elapsed = time.time() - start
        tables[phase.name] = dist
        print(
            f"{phase.name}: {len(dist):,} states, "
            f"max distance {max(dist.values())}, "
            f"computed in {elapsed:.2f}s"
        )
    print(f"Total: {time.time() - total_start:.2f}s")

    with open(CACHE_PATH, "wb") as f:
        pickle.dump(tables, f)
    print(f"Saved value tables to {CACHE_PATH}")


if __name__ == "__main__":
    main()
