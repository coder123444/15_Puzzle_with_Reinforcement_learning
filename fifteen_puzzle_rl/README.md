# 15-Puzzle Solver with Reinforcement Learning (Dynamic Programming / Value Iteration)

A from-scratch Python implementation of a classical Dynamic Programming
solver for the 4x4 sliding tile puzzle (the "15-puzzle"), built to
understand and apply the Value Iteration algorithm from Sutton & Barto's
*Reinforcement Learning: An Introduction*.

Solving the puzzle directly is infeasible: there are `16! = 20,922,789,888,000`
possible states, far too many to hold a value function over. This project
implements the standard **state-space reduction trick** — solve the board
one row at a time, masking not-yet-relevant tiles so they become
indistinguishable — which collapses the problem into three tractable
sub-problems solvable exactly with Dynamic Programming:

| Phase | Goal | Reachable states |
|---|---|---|
| 1 | Solve the top row (tiles 1–4) | 524,160 |
| 2 | Solve the second row (tiles 5–8) | 95,040 |
| 3 | Solve the remaining 8 cells | 20,160 (half of 8!, by puzzle parity) |

> Inspired by Amin Shali's Java implementation and [write-up](https://medium.com/@amshali/15-puzzle-with-reinforcement-learning-8bcfc1aa54e7).
> This is an independent Python implementation of the same underlying
> idea (row-by-row state reduction + Dynamic Programming), written to
> learn the algorithm hands-on rather than a port of the original code.

## How it works

1. **State reduction** (`puzzle/phases.py`) — for each phase, every board
   position outside that phase's target row is masked to `0`, and the
   blank is restricted so it can never re-enter an already-solved row.
   This is what shrinks the state space from 16! down to a few hundred
   thousand states per phase.
2. **Value computation** (`puzzle/solver.py`) — because every move has the
   same cost (reward `-1`) and the environment is deterministic, the
   Bellman-optimal value function for each phase is exactly the negative
   shortest-path distance to a solved state. I compute it with a
   multi-source BFS from every terminal (goal) state, which reaches the
   same fixed point sweep-based Value Iteration would converge to, in
   linear time instead of hundreds of full sweeps — the difference
   between seconds and (for the 524K-state top-row phase) potentially
   minutes.
3. **Reference implementation** (`puzzle/value_iteration_reference.py`) —
   the literal textbook algorithm (repeated Bellman sweeps until the
   value function stops changing), run explicitly on the smallest phase
   to show the underlying DP method the BFS shortcut is equivalent to.
4. **Solving** (`demo.py`) — scrambles the board with a random walk of
   legal moves from the solved state (guaranteeing solvability), then
   greedily follows each phase's policy until all three rows are solved.

## Results

Averaged over 200 randomly scrambled puzzles (200-move scrambles):

```
Average steps: 69.0  (min 44, max 88)
```

This lines up closely with the ~70-step average reported in the original
article, which was a useful cross-check that the implementation is correct.

## Usage

```bash
pip install -r requirements.txt   # no dependencies beyond the standard library

# Build and cache the value tables for all 3 phases (~3 seconds)
python train.py

# Solve one random puzzle and print every step
python demo.py

# Solve 200 random puzzles and just print aggregate stats
python demo.py -n 200 --quiet

# Reproducible run
python demo.py --seed 42
```

## Project structure

```
puzzle/
  board.py                      # board representation, legal moves, scrambling
  phases.py                     # the 3-phase state-space reduction
  solver.py                     # BFS-based value function + phase-chaining solver
  value_iteration_reference.py  # literal sweep-based Value Iteration (reference)
train.py                        # builds & caches the value tables
demo.py                         # CLI: scramble, solve, report stats
tests/test_solver.py            # correctness tests
```

## Possible extensions

- Compact the state hash into a packed 64-bit integer (4 bits/tile) to
  push phase 1 toward more states within the same memory budget.
- Try Q-learning or a Deep RL agent (e.g. a small neural net value
  function) instead of tabular DP, and compare sample efficiency and
  solution length against this exact DP baseline.
- Add a simple visualizer that animates the solve step by step.
