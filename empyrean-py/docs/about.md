# About empyrean

empyrean is a Python toolkit for high-precision Solar System dynamics:
trajectory propagation, ephemeris generation, orbit determination,
and event analysis (close approaches, gravitational capture, eclipses,
atmospheric entry) on real Solar System bodies. It pairs a
friendly, columnar Python surface (PyArrow / quivr tables, dataclass
configs, type-hinted everything) with a Rust engine that delivers
production-grade numerics at millisecond-class single-orbit
performance.

The full pipeline runs in one process: query JPL SBDB or MPC for an
orbit, propagate it forward or backward across decades, predict
apparent positions for any observatory in the MPC catalog, fit an
orbit from astrometric observations, and detect close approaches,
gravitational capture, and eclipses along the trajectory, all without leaving
Python and without round-tripping to a server.

## How it's built

empyrean composes three specialized Rust libraries into one Python
package, each owning one layer of the stack:

| Library | What it owns |
|---|---|
| **[nolan](https://github.com/Empyrean-Dynamics/nolan)** | Forward-mode automatic differentiation. The `Jet1` / `Jet2` number types that ride through every position, velocity, and force computation, so state-transition matrices (STMs) and state-transition tensors (STTs) come out as a by-product of integration, with no finite differences. This is what makes uncertainty-first propagation possible at production speed. |
| **villeneuve** | Numerical propagation. Force models from approximate (point-mass planets, Moon, and Pluto, and the Sun's relativistic term) through standard (planets, sixteen asteroid perturbers, EIH general relativity, and Earth zonal harmonics). Every tier applies Marsden non-gravitationals, radiation pressure, and thrust for an orbit that carries their parameters. High-order adaptive integration. Ephemeris generation against the MPC observatory catalog. Event detection: close approaches, eclipses (shadow entry / exit), gravitational capture, atmospheric entry / exit. |
| **scott** | Orbit determination. Initial-orbit determination (Gauss, Herget, systematic ranging) and differential correction with adaptive multi-layer outlier rejection, per-station bias fitting, and catalog astrometric debiasing (EFCC2020). Returns the fitted orbit + covariance + per-observation residuals + an acceptability verdict you can gate on.|

nolan is open source under the BSD-3-Clause license; villeneuve and
scott ship as compiled binaries. empyrean is the Python integration
layer that exposes their behavior through a single coherent API.

The same engine is the source of truth for the **C** and **CLI**
distributions of empyrean: every numerical result is bit-identical
across `empyrean` (Python), the C ABI (`libempyrean.dylib` /
`libempyrean.so`), and the standalone `empyrean` command-line binary.
The Python wheel is just the most ergonomic of the three for
notebook-driven and script-driven work.

## See it in action

Each scenario below is a real interactive page on
[empyrean-dynamics.com](https://empyrean-dynamics.com/), which lists
them, running the same propagation, OD, and impact-probability
machinery this Python package exposes. Open one to scrub through the
trajectory, inspect the covariance, and see the close-approach or
impact geometry in 3D.

::::{grid} 2
:gutter: 3

:::{grid-item-card} Apophis 2029
:link: https://empyrean-dynamics.com/explore/apophis
A textbook nonlinear-dynamics encounter: Earth's gravity field
bending the trajectory and amplifying initial-condition uncertainty
across a 15-year propagation.
:::

:::{grid-item-card} 2024 YR4
:link: https://empyrean-dynamics.com/explore/2024yr4
A short-arc impact scare retired by tracking: the discovery-arc
fit's wide covariance at the 2032 Earth encounter, shrinking as
astrometry accumulates.
:::

:::{grid-item-card} 2008 TC3
:link: https://empyrean-dynamics.com/explore/2008tc3
Recovering an orbit from a 19-hour discovery arc: the original
October 2008 observations, fit and propagated to atmospheric entry
over Sudan.
:::

:::{grid-item-card} Bennu
:link: https://empyrean-dynamics.com/explore/bennu
A 500-meter sample-return target whose transverse non-gravitational
acceleration (Yarkovsky A2) is measured to sub-meter precision, carried
forward to the 2060 Earth flyby.
:::

:::{grid-item-card} 2020 CD3
:link: https://empyrean-dynamics.com/explore/2020cd3
Earth's second known temporary moon: gravitational capture and chaotic
perigees through a sequence of lunar passes before escape.
:::

:::{grid-item-card} 67P / Churyumov-Gerasimenko
:link: https://empyrean-dynamics.com/explore/67p
Rosetta's target, a Jupiter-family comet with non-zero outgassing
forces and a measurable Marsden time-of-perihelion delay.
:::

::::

The same engine powers each scenario; what changes is the orbit, the
force model, and the time horizon.

## How the pieces fit together

A typical end-to-end workflow exercises every layer:

```python
import empyrean
from empyrean import CartesianOrbits, ODConfig, ParamDisposition, SolveFor

empyrean.initialize()

# 1. Pull an orbit from JPL SBDB → CometaryOrbits with covariance.
orbits = empyrean.query_sbdb(["99942"])             # nolan + villeneuve I/O

# 2. refine needs a Cartesian state, so convert first. transform_orbits
#    transports the full packed joint (state plus covariance) through the
#    representation change; transform_coordinates moves bare states and
#    refuses a covariance-bearing orbit by name, pointing you here.
cart = empyrean.transform_orbits(orbits, CartesianOrbits).orbits

# 3. Pull historical observations from MPC → ADESObservations.
obs = empyrean.query_observations(["99942"])

# 4. Re-fit the orbit from the observations → DetermineResult. The SBDB
#    orbit declares A1 and A2 (not A3), so the fit solves those two and
#    holds A3 fixed.
solve = SolveFor(marsden=[ParamDisposition.SOLVED, ParamDisposition.SOLVED, ParamDisposition.FIXED])
fit = empyrean.refine(cart, obs, config=ODConfig(solve_for_flags=solve))   # scott + villeneuve

# 5. Propagate the fitted orbit forward 10 years → states + events.
#    Every time column is an Epochs sub-table carrying its own scale;
#    from_orbits reads the fitted orbit's epoch and returns the typed
#    grid propagate wants.
targets = empyrean.Epochs.from_orbits(fit.orbit, [10 * 365.25])
result  = empyrean.propagate(fit.orbit, targets)
result.events.close_approach_starts  # one row per CA per body
result.events.capture_starts         # temporary gravitational capture
result.events.shadow_entries         # umbral / penumbral entry (eclipse)

# 6. Predict apparent positions at Mauna Kea (obs code 568) → Ephemeris.
#    generate_ephemeris reads its prediction times from the Observers.
observers = empyrean.Observers.from_code("568", targets)
eph = empyrean.generate_ephemeris(fit.orbit, observers)
```

For close-encounter analysis (impact probability, B-plane geometry,
keyhole structure), see the
[Close-approach cookbook](cookbook/impact-probability.md).

You see one Python API, but each call dispatches into the right
combination of nolan (autodiff), villeneuve (numerics), and scott
(estimation) underneath. From your perspective they're a single
coherent toolkit; from the engine's perspective they're three
specialized libraries doing what each does best.
