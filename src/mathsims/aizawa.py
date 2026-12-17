"""A cloud of particles carried along the Aizawa attractor."""

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import axes_3d, caption

PARAMS = {"a": 0.95, "b": 0.7, "c": 0.6, "d": 3.5, "e": 0.25, "f": 0.1}
DT = 0.01


def rhs(p: np.ndarray, a=0.95, b=0.7, c=0.6, d=3.5, e=0.25, f=0.1) -> np.ndarray:
    x, y, z = p.T
    return np.c_[
        (z - b) * x - d * y,
        d * x + (z - b) * y,
        c + a * z - z**3 / 3 - (x**2 + y**2) * (1 + e * z) + f * z * x**3,
    ]


def step(p: np.ndarray, dt: float = DT) -> np.ndarray:
    """One forward-Euler step; small dt keeps the cloud on the attractor."""
    return p + dt * rhs(p)


def cloud(n: int = 12000, burn_in: int = 1500, seed: int = 2) -> np.ndarray:
    """n particles started near the origin and run until they settle onto the attractor."""
    p = np.random.default_rng(seed).normal(0, 0.5, (n, 3)) + [0.1, 0, 0]
    for _ in range(burn_in):
        p = step(p)
    return p


def animate(p: np.ndarray, frames: int = 300, steps_per_frame: int = 3) -> FuncAnimation:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9, 9))
    ax = axes_3d(fig, inset=0.15, show_axes=False)
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), zlim=(-0.4, 1.9))
    sc = ax.scatter(
        *p.T,
        s=1.2,
        c=p[:, 2],
        cmap="cool",
        vmin=-0.4,
        vmax=1.9,
        alpha=0.55,
        linewidths=0,
        depthshade=False,
    )
    label = caption(fig)
    state = {"p": p}

    def update(f: int):
        q = state["p"]
        for _ in range(steps_per_frame):
            q = step(q)
        state["p"] = q
        sc._offsets3d = (q[:, 0], q[:, 1], q[:, 2])
        sc.set_array(q[:, 2])
        ax.view_init(elev=20 + 10 * np.sin(2 * np.pi * f / frames), azim=40 + 360 * f / frames)
        label.set_text(f"Aizawa attractor  |  {len(q):,} particles")
        return [sc]

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(cloud(n=200, burn_in=50), frames=4)
    return animate(cloud())
