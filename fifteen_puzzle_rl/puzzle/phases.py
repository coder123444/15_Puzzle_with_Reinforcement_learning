"""
Phased state-space reduction for the 15-puzzle.

Solving the full 15-puzzle directly with dynamic programming is impossible:
there are 16! = 20,922,789,888,000 states. Instead we solve it in three
phases, exactly mirroring the "solve a row at a time" strategy a human
uses:

  Phase 1: solve the top row (tiles 1,2,3,4).      16!/11! =   524,160 states
  Phase 2: solve the second row (tiles 5,6,7,8).    12!/7! =    95,040 states
  Phase 3: solve the remaining 8 cells at once.        8! =     40,320 states

Within a phase, every tile that isn't part of that phase's target row is
"masked" to 0 -- it becomes indistinguishable from any other not-yet-placed
tile, which is what collapses the state space down to a tractable size.
Once a row is solved, the blank is no longer allowed to re-enter it, so the
row stays frozen while later phases run.
"""

from dataclasses import dataclass, field
from .board import SIZE, BLANK, pos_of

ZERO = 0  # masked / "don't care" tile marker


@dataclass
class PhaseConfig:
    name: str
    active_cells: list          # board positions the blank may roam over in this phase
    tile_set: frozenset         # real tile values this phase cares about
    target: dict                # position -> required value when this phase is solved
    adj: list = field(default=None, repr=False)  # neighbor indices within active_cells

    def __post_init__(self):
        index_of = {cell: i for i, cell in enumerate(self.active_cells)}
        adj = []
        for cell in self.active_cells:
            r, c = cell // SIZE, cell % SIZE
            nbrs = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < SIZE and 0 <= nc < SIZE:
                    npos = pos_of(nr, nc)
                    if npos in index_of:
                        nbrs.append(index_of[npos])
            adj.append(nbrs)
        self.adj = adj
        self.index_of = index_of

    def project(self, board):
        """Map a full 16-cell board down to this phase's local state tuple."""
        out = []
        for cell in self.active_cells:
            v = board[cell]
            if v == BLANK or v in self.tile_set:
                out.append(v)
            else:
                out.append(ZERO)
        return tuple(out)

    def is_terminal(self, local_state):
        for i, cell in enumerate(self.active_cells):
            if cell in self.target and local_state[i] != self.target[cell]:
                return False
        return True

    def terminal_states(self):
        """Enumerate every state satisfying this phase's goal (the blank can
        sit in any cell that isn't a target cell)."""
        base = [self.target.get(cell, ZERO) for cell in self.active_cells]
        free = [i for i, cell in enumerate(self.active_cells) if cell not in self.target]
        if not free:
            yield tuple(base)
            return
        for blank_i in free:
            st = base.copy()
            st[blank_i] = BLANK
            yield tuple(st)


TOP_ROW = [pos_of(0, c) for c in range(SIZE)]
SECOND_ROW = [pos_of(1, c) for c in range(SIZE)]
REMAINING = [pos_of(r, c) for r in range(2, SIZE) for c in range(SIZE)]

PHASE_1 = PhaseConfig(
    name="phase1_top_row",
    active_cells=list(range(16)),
    tile_set=frozenset({1, 2, 3, 4}),
    target={TOP_ROW[i]: v for i, v in enumerate([1, 2, 3, 4])},
)

PHASE_2 = PhaseConfig(
    name="phase2_second_row",
    active_cells=SECOND_ROW + REMAINING,
    tile_set=frozenset({5, 6, 7, 8}),
    target={SECOND_ROW[i]: v for i, v in enumerate([5, 6, 7, 8])},
)

PHASE_3 = PhaseConfig(
    name="phase3_remaining",
    active_cells=REMAINING,
    tile_set=frozenset({9, 10, 11, 12, 13, 14, 15}),
    target={REMAINING[i]: v for i, v in enumerate([9, 10, 11, 12, 13, 14, 15, BLANK])},
)

PHASES = [PHASE_1, PHASE_2, PHASE_3]
