"""
Dynamic-programming value function + policy for each phase, and a solver
that chains the three phases together to solve a full board.

Why BFS computes the same thing Value Iteration would converge to
------------------------------------------------------------------
Value Iteration estimates V(s) via the Bellman optimality update

    V(s) <- max_a [ r(s,a) + gamma * V(s') ]

Here every action costs the same (reward -1 per move, gamma = 1) and the
environment is deterministic. For a uniform-cost deterministic MDP, the
fixed point of that update is exactly the negative of the shortest-path
distance from s to the nearest terminal (goal) state, and the greedy
policy is exactly "move to whichever neighbor is one step closer".
Multi-source BFS from every terminal state computes that fixed point
directly in a single linear-time pass instead of hundreds of sweeps over
every state, which is what makes it practical to solve phase 1's 524,160
states. Sweep-based value iteration on the small phase-3 space (40,320
states) is included separately in `value_iteration_reference.py` to show
the textbook algorithm explicitly.
"""

from collections import deque
from .board import legal_moves, apply_move, blank_index, BLANK


def compute_phase_values(config):
    """Multi-source BFS from every terminal state of a phase.

    Returns dist: dict[local_state] -> min moves to reach a terminal state.
    This *is* V(s) = -dist[s], the value function DP/value-iteration
    converges to for this phase.
    """
    dist = {}
    q = deque()
    for t in config.terminal_states():
        dist[t] = 0
        q.append(t)

    while q:
        s = q.popleft()
        d = dist[s]
        blank_i = s.index(BLANK)
        for nb_i in config.adj[blank_i]:
            new_s = list(s)
            new_s[blank_i], new_s[nb_i] = new_s[nb_i], new_s[blank_i]
            new_s = tuple(new_s)
            if new_s not in dist:
                dist[new_s] = d + 1
                q.append(new_s)
    return dist


class PhaseSolver:
    """Holds the value table for one phase and can pick the best move."""

    def __init__(self, config, dist=None):
        self.config = config
        self.dist = dist if dist is not None else compute_phase_values(config)

    def is_phase_solved(self, board):
        return self.config.is_terminal(self.config.project(board))

    def best_move(self, board):
        """Return the board position to swap the blank with (greedy policy:
        the action that minimizes the resulting phase-local distance)."""
        active = set(self.config.active_cells)
        candidates = [m for m in legal_moves(board) if m in active]
        best, best_dist = None, None
        for m in candidates:
            new_board = apply_move(board, m)
            local = self.config.project(new_board)
            d = self.dist.get(local)
            if d is None:
                continue
            if best_dist is None or d < best_dist:
                best_dist, best = d, m
        if best is None:
            raise RuntimeError(
                f"No valid move found for phase {self.config.name}; "
                "board may be unsolvable or state table incomplete."
            )
        return best


class FifteenPuzzleSolver:
    """Chains PhaseSolvers together to solve the whole 4x4 puzzle."""

    def __init__(self, phase_configs, dist_tables=None):
        if dist_tables is None:
            self.phase_solvers = [PhaseSolver(c) for c in phase_configs]
        else:
            self.phase_solvers = [
                PhaseSolver(c, dist=dist_tables[c.name]) for c in phase_configs
            ]

    def solve(self, board, max_steps=2000):
        """Returns (list_of_boards_visited, list_of_moves) solving `board`."""
        boards = [board]
        moves = []
        for phase in self.phase_solvers:
            steps = 0
            while not phase.is_phase_solved(board):
                move = phase.best_move(board)
                board = apply_move(board, move)
                boards.append(board)
                moves.append(move)
                steps += 1
                if steps > max_steps:
                    raise RuntimeError(f"{phase.config.name} did not converge")
        return boards, moves
