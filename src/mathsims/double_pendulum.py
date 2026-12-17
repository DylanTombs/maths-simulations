"""Forty double pendulums whose first angles differ by a ten-thousandth of a radian."""

import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame
from .integrate import integrate

G = 9.81
DT = 0.005


def rhs(s: np.ndarray, g: float = G) -> np.ndarray:
    """Equal unit masses and arms. Rows are (θ1, θ2, ω1, ω2)."""
    t1, t2, w1, w2 = s.T
    d = t1 - t2
    den = 3 - np.cos(2 * d)
    a1 = (
        -3 * g * np.sin(t1) - g * np.sin(t1 - 2 * t2) - 2 * np.sin(d) * (w2**2 + w1**2 * np.cos(d))
    ) / den
    a2 = 2 * np.sin(d) * (2 * w1**2 + 2 * g * np.cos(t1) + w2**2 * np.cos(d)) / den
    return np.c_[w1, w2, a1, a2]


def initial_states(n: int = 40, theta0: tuple[float, float] = (2.2, 2.4), spread: float = 5e-3):
    return np.c_[
        theta0[0] + np.linspace(0, spread, n), np.full(n, theta0[1]), np.zeros(n), np.zeros(n)
    ]


def simulate(n: int = 40, steps: int = 2400, spread: float = 5e-3) -> np.ndarray:
    """(steps, n, 4) states, integrated with RK4."""
    return integrate(rhs, initial_states(n, spread=spread), DT, steps)


def energy(s: np.ndarray, g: float = G) -> np.ndarray:
    """Total energy per pendulum (unit masses and arms); conserved by the true dynamics."""
    t1, t2, w1, w2 = np.moveaxis(s, -1, 0)
    kinetic = w1**2 + 0.5 * w2**2 + w1 * w2 * np.cos(t1 - t2)
    potential = -g * (2 * np.cos(t1) + np.cos(t2))
    return kinetic + potential


def tips(states: np.ndarray) -> tuple[np.ndarray, ...]:
    t1, t2 = states[..., 0], states[..., 1]
    x1, y1 = np.sin(t1), -np.cos(t1)
    return x1, y1, x1 + np.sin(t2), y1 - np.cos(t2)


def animate(states: np.ndarray, frames: int = 400, trail: int = 120) -> FuncAnimation:
    steps, n, _ = states.shape
    x1, y1, x2, y2 = tips(states)
    fig, ax = full_frame((9, 9))
    ax.set(xlim=(-2.15, 2.15), ylim=(-2.15, 2.15), aspect="equal")
    colours = cm.plasma(np.linspace(0.15, 1, n))
    arms = [ax.plot([], [], color=c, lw=1, alpha=0.55)[0] for c in colours]
    trails = [ax.plot([], [], color=c, lw=0.8, alpha=0.7)[0] for c in colours]
    label = caption(fig)
    stride = max(1, steps // frames)
    d_theta = states[0, 1, 0] - states[0, 0, 0] if n > 1 else 0.0

    def update(f: int):
        i = min(f * stride, steps - 1)
        lo = max(0, i - trail)
        for j in range(n):
            arms[j].set_data([0, x1[i, j], x2[i, j]], [0, y1[i, j], y2[i, j]])
            trails[j].set_data(x2[lo : i + 1, j], y2[lo : i + 1, j])
        label.set_text(f"{n} double pendulums  |  Δθ₀ = {d_theta:.1e} rad  |  t = {i * DT:4.2f} s")
        return arms + trails

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(simulate(n=4, steps=40), frames=4)
    return animate(simulate())
