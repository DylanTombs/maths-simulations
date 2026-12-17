"""Gray-Scott reaction-diffusion: two chemicals that grow self-replicating worms (Pearson, 1993)."""

from dataclasses import dataclass

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame


@dataclass(frozen=True)
class Params:
    du: float = 0.16
    dv: float = 0.08
    feed: float = 0.060
    kill: float = 0.062  # feed/kill in the "worms" region of Pearson's map


def laplacian(z: np.ndarray) -> np.ndarray:
    return np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1) - 4 * z


def init(n: int = 256, seeds: int = 12, size: int = 10, seed: int = 3):
    """U everywhere, with a few square patches seeded with V and a little noise."""
    if n <= 2 * size:
        raise ValueError(f"grid of {n} is too small for seed patches of half-width {size}")
    rng = np.random.default_rng(seed)
    patch = np.zeros((n, n), bool)
    for cx, cy in rng.integers(size, n - size, (seeds, 2)):
        patch[cx - size : cx + size, cy - size : cy + size] = True
    U = np.where(patch, 0.5, 1.0) + 0.02 * rng.random((n, n))
    V = np.where(patch, 0.25, 0.0) + 0.02 * rng.random((n, n))
    return U, V


def step(U: np.ndarray, V: np.ndarray, p: Params = Params(), dt: float = 1.0):
    """∂u/∂t = Du∇²u − uv² + F(1 − u),  ∂v/∂t = Dv∇²v + uv² − (F + k)v."""
    uvv = U * V * V
    return (
        U + dt * (p.du * laplacian(U) - uvv + p.feed * (1 - U)),
        V + dt * (p.dv * laplacian(V) + uvv - (p.feed + p.kill) * V),
    )


def run(U: np.ndarray, V: np.ndarray, steps: int, p: Params = Params()):
    for _ in range(steps):
        U, V = step(U, V, p)
    return U, V


def animate(U, V, frames: int = 300, steps_per_frame: int = 30) -> FuncAnimation:
    fig, ax = full_frame((8, 8))
    img = ax.imshow(V, cmap="inferno", vmin=0, vmax=0.4, interpolation="bilinear")
    label = caption(fig)
    box = {"uv": (U, V), "step": 0}

    def update(_: int):
        box["uv"] = run(*box["uv"], steps_per_frame)
        box["step"] += steps_per_frame
        img.set_data(box["uv"][1])
        label.set_text(f"Gray-Scott  |  F = 0.060, k = 0.062  |  step {box['step']:,}")
        return [img]

    return FuncAnimation(fig, update, frames=frames)


def build(fast: bool = False) -> FuncAnimation:
    if fast:
        return animate(*init(n=32, seeds=2, size=4), frames=3, steps_per_frame=2)
    return animate(*run(*init(), 2000))
