"""Classic fourth-order Runge-Kutta for vectorised autonomous systems."""

from collections.abc import Callable

import numpy as np

Field = Callable[[np.ndarray], np.ndarray]


def rk4_step(f: Field, state: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(state)
    k2 = f(state + dt / 2 * k1)
    k3 = f(state + dt / 2 * k2)
    k4 = f(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(f: Field, state: np.ndarray, dt: float, steps: int) -> np.ndarray:
    """Every state after each step, stacked along a new first axis."""
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    out = np.empty((steps, *state.shape))
    for i in range(steps):
        state = rk4_step(f, state, dt)
        out[i] = state
    return out
