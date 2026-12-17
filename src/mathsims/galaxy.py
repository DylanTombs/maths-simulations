"""Two galaxies on a close fly-by, throwing out tidal tails (after Toomre & Toomre, 1972)."""

import numpy as np
from matplotlib.animation import FuncAnimation

from .figures import caption, full_frame

SOFTENING2 = 0.01  # ε², keeps the point-mass force finite at the cores


def accel(sep: np.ndarray, eps2: float = SOFTENING2) -> np.ndarray:
    """Softened inverse-square pull along each separation vector (G = M = 1)."""
    return sep / (np.sum(sep**2, -1, keepdims=True) + eps2) ** 1.5


def disk(core: np.ndarray, core_vel: np.ndarray, n: int, rng: np.random.Generator, eps2=SOFTENING2):
    """n stars on circular orbits around one core, uniform in area out to radius 1."""
    r = 0.15 + 0.85 * np.sqrt(rng.random(n))
    th = rng.uniform(0, 2 * np.pi, n)
    speed = np.sqrt(r**2 / (r**2 + eps2) ** 1.5)
    pos = core + np.c_[r * np.cos(th), r * np.sin(th)]
    vel = core_vel + speed[:, None] * np.c_[-np.sin(th), np.cos(th)]
    return pos, vel


def flyby(n: int = 4000, steps: int = 2100, dt: float = 0.005, record_every: int = 7, seed=4):
    """Two massive cores plus n massless stars each. Returns snapshots and each star's galaxy."""
    rng = np.random.default_rng(seed)
    cores = np.array([[-3.0, -1.2], [3.0, 1.2]])
    core_vel = np.array([[0.36, 0.0], [-0.36, 0.0]])
    (p0, v0), (p1, v1) = (disk(cores[k], core_vel[k], n, rng) for k in (0, 1))
    P, V = np.vstack([p0, p1]), np.vstack([v0, v1])
    snapshots = []
    for i in range(steps):
        a = accel(cores[0] - P) + accel(cores[1] - P)
        pull = accel((cores[1] - cores[0])[None])[0]
        V = V + dt * a
        core_vel = core_vel + dt * np.array([pull, -pull])
        P = P + dt * V
        cores = cores + dt * core_vel
        if i % record_every == 0:
            snapshots.append((P, cores, i * dt))
    return snapshots, np.repeat([0, 1], n)


def animate(snapshots, galaxy: np.ndarray) -> FuncAnimation:
    fig, ax = full_frame((14, 8.5))
    ax.set(xlim=(-6.5, 6.5), ylim=(-3.95, 3.95), aspect="equal")
    P0, C0, _ = snapshots[0]
    sc = ax.scatter(
        *P0.T,
        s=0.7,
        c=np.where(galaxy, 0.85, 0.2),
        cmap="cool",
        vmin=0,
        vmax=1,
        alpha=0.8,
        linewidths=0,
    )
    (cores,) = ax.plot(*C0.T, "o", color="w", ms=4)
    label = caption(fig)

    def update(f: int):
        P, C, t = snapshots[f]
        sc.set_offsets(P)
        cores.set_data(*C.T)
        label.set_text(f"galaxy fly-by  |  2 × {len(P) // 2:,} stars  |  t = {t:5.2f}")
        return [sc, cores]

    return FuncAnimation(fig, update, frames=len(snapshots))


def build(fast: bool = False) -> FuncAnimation:
    return animate(*(flyby(n=50, steps=20, record_every=5) if fast else flyby()))
