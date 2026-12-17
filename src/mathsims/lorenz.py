"""Lorenz attractor: a handful of trajectories started a hair apart, then pulled apart."""

import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation

from .figures import axes_3d
from .integrate import integrate

SIGMA, RHO, BETA = 10.0, 28.0, 8 / 3
DT = 0.005


def rhs(p: np.ndarray, sigma: float = SIGMA, rho: float = RHO, beta: float = BETA) -> np.ndarray:
    """dx/dt = σ(y − x), dy/dt = x(ρ − z) − y, dz/dt = xy − βz, for rows of (x, y, z)."""
    x, y, z = p.T
    return np.c_[sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def trajectories(n: int = 6, steps: int = 6000, eps: float = 1e-3, seed: int = 1) -> np.ndarray:
    """(steps, n, 3) RK4 paths whose starting points differ by about eps."""
    rng = np.random.default_rng(seed)
    start = np.array([1.0, 1.0, 1.0]) + eps * rng.normal(size=(n, 3))
    return integrate(rhs, start, DT, steps)


def spread(traj: np.ndarray) -> np.ndarray:
    """Largest distance from the swarm's centroid at every step."""
    return np.linalg.norm(traj - traj.mean(1, keepdims=True), axis=2).max(1)


def animate(traj: np.ndarray, frames: int = 300) -> FuncAnimation:
    import matplotlib.pyplot as plt

    steps, n, _ = traj.shape
    fig = plt.figure(figsize=(10, 9))
    ax = axes_3d(fig)
    ax.set(xlim=(-20, 20), ylim=(-26, 26), zlim=(0, 50))
    colours = cm.cool(np.linspace(0, 1, n))
    lines = [ax.plot([], [], [], color=c, lw=0.7, alpha=0.85)[0] for c in colours]
    heads = [ax.plot([], [], [], "o", color=c, ms=4)[0] for c in colours]
    title = ax.set_title("", color="w")
    widths = spread(traj)

    def update(f: int):
        k = max(2, int(steps * (0.12 + 0.88 * (f + 1) / frames)))
        for j, (line, head) in enumerate(zip(lines, heads, strict=True)):
            line.set_data_3d(*traj[:k, j].T)
            head.set_data_3d(*traj[k - 1 : k, j].T)
        title.set_text(
            f"Lorenz  σ=10 ρ=28 β=8/3  |  t = {k * DT:5.2f}  |  max spread {widths[k - 1]:6.2f}"
        )
        phase = np.sin(2 * np.pi * f / frames)
        ax.view_init(elev=18 + 8 * phase, azim=-60 + 35 * phase)
        return lines

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    return animate(trajectories(steps=200 if fast else 6000), frames=4 if fast else 300)
