"""Two coherent point sources in a ripple tank: finite-difference 2D wave equation."""

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame

SOURCES = ((0.5, 0.38), (0.5, 0.62))


def laplacian(u: np.ndarray) -> np.ndarray:
    return np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u


def simulate(
    n: int = 420,
    steps: int = 900,
    sources=SOURCES,
    omega: float = 0.25,
    c2: float = 0.25,
    damping: float = 0.999,
    record_every: int = 3,
) -> list[np.ndarray]:
    """Leapfrog u_next = 2u − u_prev + c²∇²u, sources driven as sin(ωt), fixed edges."""
    if c2 > 0.5:
        raise ValueError(f"c2 = {c2} breaks the CFL condition (needs c2 <= 0.5)")
    u, prev = np.zeros((n, n)), np.zeros((n, n))
    cells = [(int(a * n), int(b * n)) for a, b in sources]
    frames = []
    for t in range(steps):
        nxt = 2 * u - prev + c2 * laplacian(u)
        for i, j in cells:
            nxt[i, j] = np.sin(omega * t)
        nxt[[0, -1], :] = 0
        nxt[:, [0, -1]] = 0
        prev, u = u, damping * nxt
        if t % record_every == 0:
            frames.append(u)
    return frames


def animate(fields: list[np.ndarray], record_every: int = 3) -> FuncAnimation:
    fig, ax = full_frame((9, 9))
    img = ax.imshow(fields[0], cmap="twilight", vmin=-0.15, vmax=0.15)
    label = caption(fig)

    def update(f: int):
        img.set_data(fields[f])
        label.set_text(f"ripple tank  |  two coherent sources  |  step {record_every * f}")
        return [img]

    return FuncAnimation(fig, update, frames=len(fields))


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(simulate(n=40, steps=12))
    return animate(simulate())
