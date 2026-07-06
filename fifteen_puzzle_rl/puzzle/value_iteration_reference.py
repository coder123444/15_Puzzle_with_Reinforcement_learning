"""
A literal, textbook implementation of Value Iteration (Sutton & Barto,
section 4.4 -- Dynamic Programming), run on phase 3 (40,320 states) to
demonstrate the classic sweep-based algorithm explicitly:

    for all terminal states t: V(t) = 0
    repeat:
        delta = 0
        for each non-terminal state s:
            v = V(s)
            V(s) = max over actions a of [ r + gamma * V(s') ]
            delta = max(delta, |v - V(s)|)
    until delta < theta

`solver.compute_phase_values` uses BFS to reach the same fixed point in
linear time, which is what makes phases 1 and 2 (524,160 / 95,040 states)
tractable. This module is kept separate purely to show the underlying
DP algorithm the project is built on, on a state space small enough to
sweep repeatedly without it being slow.
"""

from .phases import PHASE_3
from .board import BLANK


def _neighbors(config, state):
    blank_i = state.index(BLANK)
    for nb_i in config.adj[blank_i]:
        new_s = list(state)
        new_s[blank_i], new_s[nb_i] = new_s[nb_i], new_s[blank_i]
        yield tuple(new_s)


def value_iteration(config=PHASE_3, gamma=0.95, theta=1e-6, reward=-1.0):
    # Enumerate the full reachable state space once via BFS (cheap), then
    # run genuine repeated Bellman sweeps over it.
    states = set(config.terminal_states())
    frontier = list(states)
    while frontier:
        s = frontier.pop()
        for ns in _neighbors(config, s):
            if ns not in states:
                states.add(ns)
                frontier.append(ns)

    terminal = {s for s in states if config.is_terminal(s)}
    V = {s: 0.0 for s in terminal}
    non_terminal = [s for s in states if s not in terminal]
    for s in non_terminal:
        V[s] = 0.0

    sweeps = 0
    while True:
        delta = 0.0
        for s in non_terminal:
            v = V[s]
            best = max(reward + gamma * V[ns] for ns in _neighbors(config, s))
            V[s] = best
            delta = max(delta, abs(v - best))
        sweeps += 1
        if delta < theta:
            break

    policy = {}
    for s in non_terminal:
        policy[s] = max(_neighbors(config, s), key=lambda ns: reward + gamma * V[ns])

    return V, policy, sweeps


if __name__ == "__main__":
    V, policy, sweeps = value_iteration()
    print(f"Converged after {sweeps} sweeps over {len(V)} states.")
