"""Every simulation the CLI can render, in gallery order."""

from collections.abc import Callable
from dataclasses import dataclass

from matplotlib.animation import FuncAnimation

from . import (
    aizawa,
    double_pendulum,
    epicycles,
    galaxy,
    gray_scott,
    julia,
    lorenz,
    mandelbrot,
    membrane,
    physarum,
    ripple_tank,
)


@dataclass(frozen=True)
class Simulation:
    name: str
    title: str
    description: str
    build: Callable[[bool], FuncAnimation]


SIMULATIONS: dict[str, Simulation] = {
    s.name: s
    for s in (
        Simulation(
            "lorenz", "Lorenz attractor", "Six RK4 trajectories started 1e-3 apart.", lorenz.build
        ),
        Simulation(
            "double-pendulum",
            "Double pendulums",
            "Forty pendulums, angles 1e-4 rad apart.",
            double_pendulum.build,
        ),
        Simulation(
            "aizawa",
            "Aizawa attractor",
            "12,000 particles flowing on a strange attractor.",
            aizawa.build,
        ),
        Simulation(
            "julia", "Julia sets", "Escape-time Julia sets as c sweeps a circle.", julia.build
        ),
        Simulation(
            "mandelbrot", "Mandelbrot zoom", "A ×2,500 zoom into Seahorse Valley.", mandelbrot.build
        ),
        Simulation(
            "membrane", "Vibrating membrane", "A drumhead as a sum of normal modes.", membrane.build
        ),
        Simulation(
            "ripple-tank",
            "Ripple tank",
            "Interference from two coherent sources.",
            ripple_tank.build,
        ),
        Simulation(
            "epicycles", "Fourier epicycles", "80 DFT circles drawing a ∂.", epicycles.build
        ),
        Simulation(
            "physarum",
            "Slime mould",
            "100,000 trail-following agents build networks.",
            physarum.build,
        ),
        Simulation(
            "galaxy-flyby", "Galaxy fly-by", "Tidal tails from a close encounter.", galaxy.build
        ),
        Simulation(
            "gray-scott",
            "Reaction-diffusion",
            "Gray-Scott worms from a few seeds.",
            gray_scott.build,
        ),
    )
}
