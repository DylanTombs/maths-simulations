"""Physarum slime mould: agents follow and lay down a chemical trail, and networks emerge."""

from dataclasses import dataclass, replace

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame


@dataclass(frozen=True)
class Params:
    sensor_angle: float = 0.4
    turn: float = 0.3
    sensor_dist: float = 9.0
    deposit: float = 0.5
    decay: float = 0.92
    diffusion: float = 0.12
    wobble: float = 0.05


@dataclass(frozen=True)
class State:
    trail: np.ndarray  # (n, n) chemical concentration
    pos: np.ndarray  # (agents, 2) positions in grid units, wrapping at the edges
    heading: np.ndarray  # (agents,) angles in radians
    step: int = 0


def init(n: int = 500, agents: int = 100_000, rng: np.random.Generator | None = None) -> State:
    rng = rng or np.random.default_rng(3)
    return State(
        trail=np.zeros((n, n)),
        pos=rng.uniform(0, n, (agents, 2)),
        heading=rng.uniform(0, 2 * np.pi, agents),
    )


def sense(state: State, offset: float, dist: float) -> np.ndarray:
    """Trail concentration a distance dist ahead of each agent, turned by offset."""
    n = state.trail.shape[0]
    angle = state.heading + offset
    probe = (state.pos + dist * np.c_[np.cos(angle), np.sin(angle)]).astype(int) % n
    return state.trail[probe[:, 1], probe[:, 0]]


def step(state: State, rng: np.random.Generator, p: Params = Params()) -> State:
    """Sense, turn towards the strongest trail, move, deposit, then diffuse and decay."""
    n = state.trail.shape[0]
    left = sense(state, p.sensor_angle, p.sensor_dist)
    mid = sense(state, 0.0, p.sensor_dist)
    right = sense(state, -p.sensor_angle, p.sensor_dist)
    steer = np.where((mid > left) & (mid > right), 0.0, np.where(left > right, p.turn, -p.turn))
    heading = state.heading + steer + rng.normal(0, p.wobble, state.heading.size)
    pos = (state.pos + np.c_[np.cos(heading), np.sin(heading)]) % n
    cells = pos.astype(int)
    deposits = np.zeros_like(state.trail)
    np.add.at(deposits, (cells[:, 1], cells[:, 0]), p.deposit)
    trail = state.trail + deposits
    lap = (
        np.roll(trail, 1, 0)
        + np.roll(trail, -1, 0)
        + np.roll(trail, 1, 1)
        + np.roll(trail, -1, 1)
        - 4 * trail
    )
    return replace(
        state,
        trail=p.decay * (trail + p.diffusion * lap),
        pos=pos,
        heading=heading,
        step=state.step + 1,
    )


def animate(state: State, rng: np.random.Generator, frames=300, steps_per_frame=2):
    fig, ax = full_frame((9, 9))
    img = ax.imshow(np.log1p(state.trail), cmap="inferno", vmin=0, vmax=2.2)
    label = caption(fig)
    box = {"state": state}

    def update(_: int):
        s = box["state"]
        for _ in range(steps_per_frame):
            s = step(s, rng)
        box["state"] = s
        img.set_data(np.log1p(s.trail))
        label.set_text(f"Physarum  |  {len(s.pos):,} agents  |  step {s.step}")
        return [img]

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    rng = np.random.default_rng(3)
    if fast:
        return animate(init(n=40, agents=300, rng=rng), rng, frames=4)
    return animate(init(rng=rng), rng)
