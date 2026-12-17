# maths-simulations

Chaos, fractals, waves and emergent systems, simulated from scratch in NumPy and animated with
Matplotlib. No physics engines and no simulation libraries: every integrator, solver and agent
rule is written out in a few dozen lines you can read.

<table>
  <tr>
    <td><img src="docs/media/lorenz.gif" alt="Lorenz attractor" width="260"></td>
    <td><img src="docs/media/double-pendulum.gif" alt="Double pendulums" width="260"></td>
    <td><img src="docs/media/aizawa.gif" alt="Aizawa attractor" width="260"></td>
  </tr>
  <tr>
    <td><img src="docs/media/julia.gif" alt="Julia sets" width="260"></td>
    <td><img src="docs/media/mandelbrot.gif" alt="Mandelbrot zoom" width="260"></td>
    <td><img src="docs/media/membrane.gif" alt="Vibrating membrane" width="260"></td>
  </tr>
  <tr>
    <td><img src="docs/media/ripple-tank.gif" alt="Ripple tank" width="260"></td>
    <td><img src="docs/media/epicycles.gif" alt="Fourier epicycles" width="260"></td>
    <td><img src="docs/media/physarum.gif" alt="Physarum slime mould" width="260"></td>
  </tr>
  <tr>
    <td><img src="docs/media/galaxy-flyby.gif" alt="Galaxy fly-by" width="260"></td>
    <td><img src="docs/media/gray-scott.gif" alt="Gray-Scott reaction-diffusion" width="260"></td>
    <td></td>
  </tr>
</table>

## Quickstart

```bash
git clone https://github.com/DylanTombs/maths-simulations.git
cd maths-simulations
uv venv && uv pip install -e ".[dev]"   # or: python -m venv .venv && pip install -e ".[dev]"

python -m mathsims list                 # what's available
python -m mathsims render lorenz        # writes media/lorenz.mp4
python -m mathsims render all           # every simulation, a few minutes in total
```

`--fast` renders a few tiny frames of each simulation, which is useful for checking that
everything runs. `--out` picks the output folder and `--fps` sets the frame rate.

Every module also works on its own. The numerics are plain functions that return new arrays, so
you can use them without drawing anything:

```python
from mathsims import lorenz

paths = lorenz.trajectories(n=6, steps=6000)  # (steps, n, 3)
print(lorenz.spread(paths)[[0, 2000, -1]])  # how far apart the six paths have drifted
```

## The simulations

### Chaos

**Lorenz attractor** (`lorenz`). Six trajectories of

$$\dot x = \sigma(y - x),\quad \dot y = x(\rho - z) - y,\quad \dot z = xy - \beta z$$

with σ = 10, ρ = 28, β = 8/3, integrated with fourth-order Runge-Kutta. They start about 10⁻³
apart and end up on opposite wings of the butterfly: deterministic, yet unpredictable.

**Double pendulums** (`double-pendulum`). Forty equal-mass double pendulums whose first angles
differ by about 10⁻⁴ rad. The equations of motion come from the Lagrangian; RK4 keeps the total
energy constant to better than 10⁻⁴, and the tests check this. Within a few seconds the
pendulums no longer agree.

**Aizawa attractor** (`aizawa`). Twelve thousand particles carried along a six-parameter flow
whose orbits wrap a sphere-like shell with a tube through its axis.

### Fractals

**Julia sets** (`julia`). For each pixel z₀, iterate z ↦ z² + c until |z| > 2, then colour by
the smoothed escape time n + 1 − log₂ log |z|. The parameter c moves along the circle
|c| = 0.7885, where the sets change shape most dramatically.

**Mandelbrot zoom** (`mandelbrot`). Same iteration, but with z₀ = 0 and c as the pixel. The
camera zooms geometrically into Seahorse Valley (−0.7436 + 0.1318i) by a factor of about 2,500.
The iteration budget grows with the logarithm of the zoom so the boundary stays sharp.

### Waves

**Vibrating membrane** (`membrane`). The exact solution of the 2D wave equation on a square
drumhead with clamped edges, as a sum of normal modes:

$$u(x, y, t) = \sum A_{mk}\,\sin(m\pi x)\,\sin(k\pi y)\,\cos\!\big(c\pi\sqrt{m^2 + k^2}\,t\big)$$

**Ripple tank** (`ripple-tank`). The same equation solved numerically with a leapfrog finite
difference scheme, u⁺ = 2u − u⁻ + c²∇²u, driven by two coherent point sources. Interference
fringes appear where the crests meet. The solver refuses time steps that break the CFL
stability condition.

**Fourier epicycles** (`epicycles`). The outline of the glyph ∂ is sampled as complex numbers
and run through a discrete Fourier transform. Each coefficient becomes a circle spinning at its
frequency; chained tip to tail, the 80 largest redraw the outline. With all the terms the
reconstruction is exact, and the tests check this.

### Emergent systems

**Physarum slime mould** (`physarum`). A hundred thousand agents, each with three forward
sensors. Each agent turns towards the strongest chemical trail, moves one cell and deposits more
chemical, which then diffuses and decays. Transport networks emerge from these local rules alone
(Jones, 2010).

**Galaxy fly-by** (`galaxy-flyby`). Two massive cores pass close to each other, each carrying a
disk of massless stars on circular orbits. Gravity is softened, a/r² → r/(r² + ε²)^{3/2}, so
the cores stay finite, and tidal forces pull out long bridges and tails (Toomre & Toomre, 1972).

**Gray-Scott reaction-diffusion** (`gray-scott`). Two chemicals on a grid:

$$\partial_t u = D_u\nabla^2 u - uv^2 + F(1 - u),\qquad \partial_t v = D_v\nabla^2 v + uv^2 - (F + k)v$$

With F = 0.060 and k = 0.062, a dozen seed patches grow into self-replicating worms
(Pearson, 1993).

## Layout

```
src/mathsims/
  integrate.py         RK4 shared by the ODE systems
  lorenz.py, double_pendulum.py, aizawa.py
  julia.py, mandelbrot.py
  membrane.py, ripple_tank.py, epicycles.py
  physarum.py, galaxy.py, gray_scott.py
  registry.py          name → simulation, in gallery order
  render.py            mp4 output via the ffmpeg bundled with imageio-ffmpeg
  figures.py, style.py shared figure helpers and the dark theme
  __main__.py          the command line
tests/                 physics and maths checks, plus a fast render of every simulation
```

Each simulation module keeps its numerics (pure functions) separate from its `animate()`
function, and exposes `build(fast)` for the command line.

## Tests

```bash
pytest --cov=mathsims
ruff check .
```

The tests check behaviour rather than pixels: energy conservation for the pendulums, fixed
points of the Lorenz system, clamped membrane edges, mirror symmetry in the ripple tank, exact
Fourier reconstruction, momentum conservation in the fly-by and boundedness of the
reaction-diffusion fields.

## License

MIT
