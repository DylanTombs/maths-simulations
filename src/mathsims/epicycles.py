"""Fourier epicycles: a chain of spinning circles that traces the outline of a glyph."""

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.textpath import TextPath

from .figures import caption, full_frame


def glyph_outline(char: str = "∂", samples: int = 1024) -> np.ndarray:
    """Longest closed contour of the glyph, resampled evenly by arc length, centred, |z| <= 1."""
    path = TextPath((0, 0), char, size=1, prop={"family": "DejaVu Serif"})
    poly = max(path.to_polygons(), key=len)
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    s = np.linspace(0, arc[-1], samples, endpoint=False)
    z = np.interp(s, arc, poly[:, 0]) + 1j * np.interp(s, arc, poly[:, 1])
    z = z - z.mean()
    return z / np.abs(z).max()


def coefficients(z: np.ndarray, terms: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """The largest DFT terms: each is a circle of radius |c| turning at its frequency."""
    if not 1 <= terms <= len(z):
        raise ValueError(f"terms must be between 1 and {len(z)}, got {terms}")
    C = np.fft.fft(z) / len(z)
    freqs = np.fft.fftfreq(len(z), 1 / len(z))
    order = np.argsort(-np.abs(C))[:terms]
    return C[order], freqs[order]


def joints(coeffs: np.ndarray, freqs: np.ndarray, t: float) -> np.ndarray:
    """Centre of every circle at time t in [0, 1); the last entry is the pen."""
    return np.r_[0, np.cumsum(coeffs * np.exp(2j * np.pi * freqs * t))]


def animate(coeffs, freqs, char: str = "∂", frames: int = 360) -> FuncAnimation:
    fig, ax = full_frame((9, 9))
    ax.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), aspect="equal")
    circles = [ax.add_patch(plt_circle(abs(c))) for c in coeffs]
    (arms,) = ax.plot([], [], color=(1, 1, 1, 0.55), lw=0.8)
    (trace,) = ax.plot([], [], color="#00e5ff", lw=2.2)
    (pen,) = ax.plot([], [], "o", color="#ff2d75", ms=6)
    label = caption(fig)
    path = np.array([joints(coeffs, freqs, f / frames)[-1] for f in range(frames)])

    def update(f: int):
        t = f / frames
        pts = joints(coeffs, freqs, t)
        for circle, centre in zip(circles, pts[:-1], strict=True):
            circle.center = (centre.real, centre.imag)
        arms.set_data(pts.real, pts.imag)
        trace.set_data(path[: f + 1].real, path[: f + 1].imag)
        pen.set_data([pts[-1].real], [pts[-1].imag])
        label.set_text(
            f"Fourier epicycles  |  {len(coeffs)} terms  |  drawing {char}  |  t = {t:.3f}"
        )
        return [arms, trace, pen]

    return FuncAnimation(fig, update, frames=frames)


def plt_circle(radius: float):
    import matplotlib.pyplot as plt

    return plt.Circle((0, 0), radius, fill=False, color=(1, 1, 1, 0.16), lw=0.6)


def build(fast: bool = False) -> FuncAnimation:
    z = glyph_outline(samples=64 if fast else 1024)
    coeffs, freqs = coefficients(z, terms=8 if fast else 80)
    return animate(coeffs, freqs, frames=4 if fast else 360)
