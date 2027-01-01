<img src="docs/empyrean-dynamics-icon.png" width="260" alt="empyrean">

# empyrean
High-fidelity ephemeris generation, orbit propagation, and orbit determination powered by automatic differentiation

<img src="docs/nolan.png" width="220" alt="nolan"> <img src="docs/villeneuve.png" width="220" alt="villeneuve"> <img src="docs/scott.png" width="220" alt="scott">

<a href="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml"><img src="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://crates.io/crates/empyrean"><img src="https://img.shields.io/crates/v/empyrean.svg?style=flat-square&label=crates.io" alt="crates.io"></a>
<a href="https://docs.rs/empyrean"><img src="https://img.shields.io/docsrs/empyrean?style=flat-square&label=docs.rs" alt="docs.rs"></a>
<a href="https://pypi.org/project/empyrean/"><img src="https://img.shields.io/pypi/v/empyrean.svg?style=flat-square&label=PyPI" alt="PyPI"></a>
<a href="https://pypi.org/project/empyrean/"><img src="https://img.shields.io/pypi/pyversions/empyrean.svg?style=flat-square&label=python" alt="Python versions"></a>
<br>
<a href="Cargo.toml"><img src="https://img.shields.io/badge/rustc-1.90%2B-orange?style=flat-square&logo=rust" alt="MSRV 1.90"></a>
<a href="LICENSE-BSD"><img src="https://img.shields.io/badge/source-BSD--3--Clause-blue.svg?style=flat-square" alt="Source license"></a>
<a href="LICENSE-BINARY"><img src="https://img.shields.io/badge/binary-proprietary-lightgrey.svg?style=flat-square" alt="Binary license"></a>
<a href="https://doi.org/10.5281/zenodo.21318471"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21318471-blue?style=flat-square" alt="DOI"></a>
<br>
<a href="https://claude.ai"><img src="https://img.shields.io/badge/Built%20with-Claude%20Code-D97757?logo=anthropic&logoColor=white&style=flat-square" alt="Built with Claude Code"></a>
<a href="https://www.empyrean-dynamics.com"><img src="https://img.shields.io/badge/Website-empyrean--dynamics.com-1a1a2e?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48bGluZSB4MT0iMiIgeTE9IjEyIiB4Mj0iMjIiIHkyPSIxMiIvPjxwYXRoIGQ9Ik0xMiAyYTE1LjMgMTUuMyAwIDAgMSA0IDEwIDE1LjMgMTUuMyAwIDAgMS00IDEwIDE1LjMgMTUuMyAwIDAgMS00LTEwIDE1LjMgMTUuMyAwIDAgMSA0LTEweiIvPjwvc3ZnPg==&logoColor=white&style=flat-square" alt="Website"></a>
<a href="https://github.com/Empyrean-Dynamics"><img src="https://img.shields.io/badge/GitHub-Empyrean--Dynamics-1a1a2e?logo=github&logoColor=white&style=flat-square" alt="GitHub"></a>

---

empyrean is an astrodynamics toolkit for ephemeris generation,
high-fidelity propagation, and orbit determination. It ships as a
Python wheel, a C shared library, a CLI binary, and a Rust crate, a
single codebase in Rust with minimal dependencies: a custom automatic
differentiation library, a state-of-the-art orbit propagator, and an
orbit determination code leveraging the best of both.

The design premise is simple: every function and routine in the
propagator is differentiable. Force model terms, coordinate
transformations, ephemeris generation, and integrator steps each carry
exact derivatives through the computation. With those derivatives in
hand, sensitivity analyses, covariance propagation, and orbit
determination optimization come naturally rather than as an afterthought.

Linearized uncertainty propagation has its limits, even with higher-order
corrections. Close approaches, chaotic dynamics, and long arcs push it
past the point of validity. The art is in knowing when you have reached
that point and are better off switching to classical sampling methods:
Monte Carlo, line-of-variation, or Gaussian mixture sampling. empyrean
strives to do this automatically, accurately, and at the blazing speed
you would expect from a toolkit built in Rust.

The current focus is planetary science: dynamics of Solar System small
bodies like asteroids and comets, with plans to extend to cislunar space.

## Install

| Channel | Command |
|---|---|
| Python | `pip install empyrean` |
| Rust   | `cargo add empyrean` |
| CLI    | `cargo install empyrean-cli` (or download `empyrean-<target>.tar.gz` and `libempyrean-<target>.tar.gz` from [Releases](https://github.com/Empyrean-Dynamics/empyrean/releases) and put the library beside the binary or point `EMPYREAN_LIB` at it) |
| C      | download `libempyrean-<target>.tar.gz` from [Releases](https://github.com/Empyrean-Dynamics/empyrean/releases), ships the shared library, `empyrean.h`, and LICENSE |
| Coding agents | `claude plugin marketplace add Empyrean-Dynamics/empyrean` then `claude plugin install empyrean@empyrean-dynamics` (Claude Code), or `npx skills add https://github.com/Empyrean-Dynamics/empyrean/tree/release/plugins/empyrean/skills/empyrean` (Codex, Cursor, Copilot, Gemini CLI), the skill that tells an agent when and how to use empyrean; see [Using empyrean with coding agents](https://docs.empyrean-dynamics.com/agents.html) |

Current release: **0.12.0-rc.0**, see the [CHANGELOG](CHANGELOG.md). In
development: **0.12.0**, the 0.12.0 cycle.

The commands above install the latest final release. A release candidate (a
version that ends in `-rc.N`) is installed by asking for it: `pip install --pre
empyrean`, `cargo add empyrean@<version>`, `cargo install empyrean-cli --version
<version>`.

## Documentation and verification

- Documentation: <https://docs.empyrean-dynamics.com> (plain text for coding agents: <https://docs.empyrean-dynamics.com/llms.txt>)
- Validation report: <https://validation.empyrean-dynamics.com/latest/validation_report.html>, every release compared across its Python, Rust, C and CLI channels and against JPL Horizons, ASSIST, find_orb and GRSS
- Scenarios: <https://github.com/Empyrean-Dynamics/empyrean-scenarios>, runnable walkthroughs (Python, Rust, notebooks) with reference-value tables

Prebuilt binaries, the engine cdylib, the CLI, and the Python wheels,
target four platforms: macOS arm64 (`macos-aarch64`), macOS x86_64
(`macos-x86_64`), Linux x86_64 (`linux-x86_64`), and Linux aarch64
(`linux-aarch64`). Python wheels are published as a single abi3
stable-ABI wheel per architecture that installs on CPython 3.10 and
every newer version (3.10-3.13), with no source distribution. `cargo add
empyrean` / `cargo install empyrean-cli` download the prebuilt engine
for those targets and stop with an error elsewhere.

All channels pull from the same published cdylib. Run `empyrean version`
(CLI), `empyrean::version_string()` (Rust), or `empyrean.version_string()`
(Python) to confirm the build provenance; the output
names the version of each engine component the build contains (villeneuve,
scott, nolan and the engine core), with a commit suffix where the build is
not at a tag. For per-run reproducibility, a built system
handle's `describe()` additionally reports the force-model menu and the
SHA-256 identity of every kernel that run loaded.

## Channels

Four bindings, one engine binary. The same call makes the same numbers
wherever you make it; what differs is reach.

| | Python | Rust | C | CLI |
|---|:--:|:--:|:--:|:--:|
| Propagation, ephemeris generation, orbit determination | ● | ● | ● | ● |
| Multi-object `determine` keyed by ADES designation | ● | ● | ● | ● |
| Refit an orbit with new observations (`refine`) | ● | ● | ● | ● |
| Iterative `Session` refit, mask / unmask / diff history | ● | ● | ● | ○ |
| Impact probability + B-plane geometry | ● | ● | ● | ● |
| Reusable built-system handle, propagate / ephemeris / OD, `describe()` provenance | ● | ● | ● | ○ |
| Solver stopping verdict on every fit | ● | ● | ● | ○ |
| Gaussian-mixture read-back at close approach | ● | ● | ● | ○ |
| Query APIs, SBDB / Horizons / MPC astrometry + radar | ● | ● | ● | ○ |
| SBDB orbit input by id + Horizons state vectors | ● | ● | ● | ● |
| Strict-offline context construction | ● | ● | ● | ● |
| Leave a perturber out of the force model (`excluded_perturbers`, `--exclude-perturber`) | ● | ● | ● | ● |
| Ephemeris overlap policy for SB441-N16 self-perturbers | ● | ● | ● | ○ |
| Observation planning, optical + radar candidates | ● | ● | ● | ● |
| Observability survey, night product (twilight, windows, Moon-aware anchors) | ● | ● | ● | ● |
| Coordinate and orbit transforms, body and observer states | ● | ● | ● | ○ |
| Continuous-thrust arcs (`--thrust-arcs`) | ● | ● | ● | ● |
| Daemon that loads the context once (`serve`, `stop`, `init --serve`) | ○ | ○ | ○ | ● |
| `empyrean show` output browser, `empyrean cache` | ○ | ○ | ○ | ● |

### Main operations by channel

| Operation | Python | Rust | C | CLI |
|---|---|---|---|---|
| Propagate | `propagate` | `Context::propagate` | `empyrean_propagate` | `propagate` |
| Ephemeris | `generate_ephemeris` | `Context::generate_ephemeris` | `empyrean_generate_ephemeris` | `ephemeris` |
| Fit, refit, residuals only | `determine`, `refine`, `evaluate` | `Context::determine`, `refine`, `evaluate` | `empyrean_determine`, `empyrean_refine`, `empyrean_evaluate` | `determine`, `refine` |
| Stateful refit | `Session` | `Session` | `empyrean_session_*` | none |
| Impact probability, B-plane | `compute_impact_probabilities`, `compute_b_planes` | same names on `Context` | `empyrean_compute_impact_probabilities`, `empyrean_compute_b_planes` | `impacts`, `b-planes` |
| Observability, planning | `compute_visibility`, `evaluate_plan` | same names on `Context` | `empyrean_compute_visibility`, `empyrean_evaluate_plan` | `visibility`, `plan` |
| Transforms | `transform_orbits`, `transform_coordinates` | same names on `Context` | `empyrean_transform_orbits`, `empyrean_transform_coordinates` | none |
| Body and observer states | `get_states`, `get_observer_states` | `Context::get_states`, `get_observers` | `empyrean_get_states`, `empyrean_get_observers` | none |
| Reusable system handle | `build_system`, `od_system` | `Context::built_system`, `BuiltSystem::new_for_od` | `empyrean_builtsystem_*` | none (the daemon holds the context) |
| Queries | `query_sbdb`, `query_horizons`, `query_horizons_vectors`, `query_observations`, `query_radar` | same names in the crate root | `empyrean_query_*` | `query horizons-vectors`, `--object-id` |
| Uncertainty method | `uncertainty_method=` | `PropagationConfig::uncertainty_method` | `EmpyreanUncertaintyMethod` | `--uncertainty-method` (`first-order`, `second-order`, `sigma-point`, `monte-carlo`, `gaussian-mixture`, `auto`) |
| Thrust arcs | `thrust_arcs=` | `ThrustParams` | `EmpyreanThrustArc` | `--thrust-arcs FILE` |
| Engine library location | bundled in the wheel | `EMPYREAN_LIB`, `EMPYREAN_LIB_DIR` | `EMPYREAN_LIB` (see the `empyrean-sys` README) | `EMPYREAN_LIB` when the library is not beside the binary |

## Quickstart

The three headline pipelines, **propagation**, **ephemeris generation**,
and **orbit determination** (including iterative `Session` fitting),
each shown end-to-end in Python, Rust, and CLI, with the observability
**night product** alongside.

> **Defaults.** Each example uses the production hot-path: Standard
> force-model tier (Sun + planets + Moon + EIH GR + 16 SB441-N16 asteroid perturbers
> + Sun J2 + Earth J2-J4 + Marsden non-grav), GR15 integrator, `FirstOrder` (linear-
> covariance) uncertainty propagation, EclipticJ2000 frame (the
> integration frame; set the frame to ICRF for ICRF output). Finite-burn thrust
> arcs (constant-RTN / velocity-tangent / inertial-fixed steering, with
> per-arc Δv targeting corrections) are available as an optional
> continuous-thrust force input on top of this model. See
> [`empyrean.propagation.config`](empyrean-py/python/empyrean/propagation/config.py)
> (Python) or [`PropagationConfig`](empyrean/src/propagate/config.rs)
> (Rust) for the full configuration surface.

### Propagate

Pull Apophis (99942) from JPL SBDB, propagate 10 years past its
SBDB epoch.

#### Python

```python
import empyrean

empyrean.download_data()   # SPICE kernels, first run only
empyrean.initialize()

# 1. Pull Apophis from SBDB (Cometary orbits with covariance + non-grav).
orbits = empyrean.query_sbdb(["99942"])

# 2. Propagate 10 years past the SBDB epoch. Times are always Epochs, and
#    the scale is always stated, a bare MJD would not say which clock.
#    from_orbits offsets each orbit's own epochs (MJD TDB) and returns the
#    typed grid, so no scale is restated by hand. Every time empyrean
#    returns is an Epochs too, in the scale you asked for.
epochs = empyrean.Epochs.from_orbits(orbits, [10.0 * 365.25])
result = empyrean.propagate(orbits, epochs)

print(f"{len(result.states)} states, {len(result.events.summary)} events")
```

#### Rust

```rust,no_run
use empyrean::{Context, Epoch, PropagationConfig};

// Load the runtime data bundle (SPICE kernels + GM table + observatory codes).
let ctx = Context::from_data_dir(None)?;

// 1. Pull Apophis from SBDB.
let batch = empyrean::query_sbdb(&["99942"], None)?;

// 2. Propagate 10 years past the SBDB epoch.
let t0 = batch.orbits[0].state.epoch.mjd_tdb()?;
let epochs = vec![Epoch::from_mjd_tdb(t0 + 10.0 * 365.25)];
let result = ctx.propagate(&batch.orbits, &epochs, &PropagationConfig::default())?;

println!("{} states, {} events", result.states.len(), result.events.len());
# Ok::<(), empyrean::Error>(())
```

#### CLI

```sh
# One-time: download SPICE kernels into the platform data directory
# (~/.local/share/empyrean/data/ on Linux, ~/Library/Application Support/empyrean/data/
# on macOS; honors EMPYREAN_DATA_DIR).
empyrean init

# On an air-gapped machine, --no-refresh never touches the network: it
# loads what --data-dir already holds and fails naming the absent files
# rather than downloading or quietly loading less. Accepted on every
# command; here it turns init into a pure verifier. See "Data and
# offline operation" below.
empyrean --no-refresh init

# Propagate Apophis 10 years past its SBDB epoch (epoch ≈ 61269 → 64922 MJD TDB).
# --scale names the scale of every MJD argument; SBDB epochs are TDB. File
# outputs are always written in TDB (`t` beside `time_scale` on state and orbit
# tables, *_mjd_tdb columns on events, ephemeris and residuals). The default
# format is Parquet; --format json and --format csv are also available, and
# each carries the propagated covariance of every row.
empyrean propagate --object-id 99942 --epoch 64922.0 --scale tdb --out-dir ./out

# When only the states are wanted, --no-events switches event detection
# off entirely. The detectors otherwise run on every accepted integrator
# substep whether or not anything reads them, and skipping them is worth
# about 1.5x on a 64-orbit covariance-free batch. The propagated states
# are unchanged.
empyrean propagate --object-id 99942 --epoch 64922.0 --scale tdb --out-dir ./out --no-events

# Inspect the result: states, events and status tables, with the same
# orbit_id / object_id keys you can join in pandas / Polars / DuckDB.
ls out/    # auto.json  events.parquet  row_refusals.json  states.parquet  status.json  warnings.json

# Or page through them without leaving the terminal.
empyrean show ./out

# The same engine, command by command: init, propagate, ephemeris, determine,
# refine, impacts, b-planes, visibility, plan, show, query, cache, serve, stop, version.
# `empyrean <command> --help` lists the options of each.
```

### Ephemeris

Predict Apophis's on-sky position (RA / Dec / range / light-time) at
Mauna Kea (MPC observatory code 568) at the SBDB epoch and 30 and 60 days
later.

#### Python

```python
import empyrean

empyrean.initialize()

orbits = empyrean.query_sbdb(["99942"])

# Sample at SBDB epoch + {0, 30, 60} days.
t0 = orbits.coordinates.epochs.mjd_tdb()[0]
times = empyrean.Epochs.from_mjd([t0, t0 + 30.0, t0 + 60.0], scale="tdb")

observers = empyrean.get_observer_states(["568"], times)
result = empyrean.generate_ephemeris(orbits, observers)

# Ephemeris is a quivr table, RA, Dec (deg), range (au), light-time (days),
# orbit_id / object_id / obs_code keys for joining.
print(result.ephemeris.to_dataframe())
```

#### Rust

```rust,no_run
use empyrean::{Context, EphemerisConfig, Epoch, Frame, Origin};

let ctx = Context::from_data_dir(None)?;
let batch = empyrean::query_sbdb(&["99942"], None)?;
let t0 = batch.orbits[0].state.epoch.mjd_tdb()?;
let epochs = vec![
    Epoch::from_mjd_tdb(t0),
    Epoch::from_mjd_tdb(t0 + 30.0),
    Epoch::from_mjd_tdb(t0 + 60.0),
];

// Observer states at Mauna Kea (MPC code 568) for each epoch, in the
// construction basis every ephemeris consumer requires.
let observers = ctx.get_observers(&["568"], &epochs, Frame::ICRF, Origin::SSB)?;
let result = ctx.generate_ephemeris(
    &batch.orbits,
    &observers,
    &EphemerisConfig::default(),
)?;

for entry in &result.entries {
    println!(
        "{} @ {:.3}: RA={:.5} Dec={:.5} ρ={:.4} au",
        entry.orbit_id, entry.epoch.mjd_tdb()?,
        entry.ra_deg, entry.dec_deg, entry.rho_au,
    );
}
# Ok::<(), empyrean::Error>(())
```

#### CLI

```sh
empyrean ephemeris --object-id 99942 --observers 568 --epoch 64922.0 --scale tdb --out-dir ./out
ls out/    # ephemeris.parquet  status.json  warnings.json
```

Each ephemeris row also carries its uncertainty: the 6×6 sky-plane
covariance over (ρ, RA, Dec) and their rates (au / degree units),
mapped from the orbit's state covariance, absent when the input orbit
carries none, never zero-filled, plus, in Python, Rust and C, the aberrated (light-time
corrected) barycentric ICRF Cartesian state at the photon-emission
epoch, with its own 6×6 covariance. The sky covariance is the
**marginal** over whatever force-model parameter uncertainty the orbit
declares, not the conditional: an orbit declaring none is unchanged,
and any Marsden 3×3, DT / AMRAT variance or Δv block widens every sky
σ. A generate call additionally
returns its non-fatal warnings, an Earth-orientation kernel coverage
gap bridged by the analytic IAU 2006 fallback, a row whose sensitivity
chain was skipped, so a silent run is a clean run.

One case needs a deliberate choice: generating an ephemeris for one of
the sixteen SB441-N16 bodies (1 Ceres, 2 Pallas, 4 Vesta, 7 Iris, …),
which at Standard tier are simultaneously the target and part of the
force model. The default `ephemeris_overlap_policy` serves the body's
own SPK states and integrates nothing: the rows are the authoritative
solution for that body, not a propagation of the state you supplied,
they carry no sky covariance, and the substitution is named on the
result's warnings. Set the policy to `exclude_and_integrate` (or name
the body in `excluded_perturbers`) and the overlapped perturber is
dropped from the force model, your initial conditions and their
covariance are integrated, and the overlap is reported. It lives on the
propagation config, so Python, Rust, and C all reach it. The CLI has no
flag for the policy itself; `--exclude-perturber asteroid_<n>` on
`propagate` and `ephemeris` drops the body from the force model, which is
the `exclude_and_integrate` behaviour.

### Observability (the night product)

For an orbit and a set of ground sites, `compute_visibility` surveys when
and whether the target is observable and reports, per site and per local
night, the twilight epochs, the local solar midnight, the observable
windows, and an anchor epoch under each policy, nearest to midnight,
midnight, transit, or an explicit UTC, with its full circumstances:
altitude, azimuth, the Moon's altitude, azimuth and illuminated fraction,
the predicted magnitude, and the sky covariance. Every crossing is refined
off the grid to one second. Each per-epoch row's `observable` is the
conjunction of the site's four gates, solar elongation, magnitude,
elevation, and darkness, the site-aware verdict plan evaluation cannot
give.

#### Python

```python
import empyrean

empyrean.initialize()

orbits = empyrean.query_sbdb(["99942"])

# The observatory config carries the site's gates, the solar-elongation,
# magnitude, elevation and darkness limits, and the twilight thresholds
# that structure the night product.
config = empyrean.PlanningConfig(
    observatories=[
        empyrean.ObservatoryConfig(
            obs_code="F51",                 # Pan-STARRS 1, Haleakalā
            sigma_arcsec=(0.2, 0.2),
            max_apparent_mag=24.0,
            min_elongation_deg=60.0,
            min_elevation_deg=20.0,
        )
    ]
)

# Survey a three-day window on an hourly grid. The window is a
# scale-carrying input; the result epochs come back in the window's scale.
t0 = float(orbits.coordinates.epochs.mjd_tdb()[0])
start = empyrean.Epochs.from_mjd(t0, scale="tdb")
end = empyrean.Epochs.from_mjd(t0 + 3.0, scale="tdb")
vis = empyrean.compute_visibility(orbits, start, end, 1.0 / 24.0, config)

print(vis.nights.to_dataframe())     # twilight, local solar midnight, windows
print(vis.anchors.to_dataframe())    # one Moon-aware anchor per policy
```

#### Rust

```rust,no_run
use empyrean::{Context, Epoch, ObservatoryConfig, PlanningConfig};

let ctx = Context::from_data_dir(None)?;
let batch = empyrean::query_sbdb(&["99942"], None)?;
let t0 = batch.orbits[0].state.epoch.mjd_tdb()?;

let config = PlanningConfig {
    observatories: vec![ObservatoryConfig {
        obs_code: "F51".to_string(),
        sigma_arcsec: [0.2, 0.2],
        max_apparent_mag: 24.0,
        min_elongation_deg: 60.0,
        min_elevation_deg: 20.0,
        max_sun_altitude_deg: None,   // engine default: −18°, astronomical twilight
        twilight_thresholds: None,    // engine defaults
        explicit_anchor_utc: None,
    }],
    ..PlanningConfig::default()
};

let vis = ctx.compute_visibility(
    &batch.orbits[0],
    None,
    Epoch::from_mjd_tdb(t0),
    Epoch::from_mjd_tdb(t0 + 3.0),
    1.0 / 24.0,
    &config,
)?;
println!("{} site(s) surveyed", vis.observatory_visibility.len());
# Ok::<(), empyrean::Error>(())
```

The C ABI exposes the same survey as `empyrean_compute_visibility`, which
fills an `EmpyreanVisibilityBatch`, one `EmpyreanVisibilityResult` per
orbit, each carrying the per-night, window and anchor arrays, freed with
`empyrean_visibility_result_free`. The CLI runs the same survey as
`empyrean visibility`, which takes an orbits file (`--input`), a JSON file of
sites (`--sites`), a window (`--start`, `--end`, `--scale`) and a grid step
(`--step-minutes`), and writes the tables `compute_visibility` returns;
`empyrean visibility --help` describes the sites file.

### Orbit determination (with `Session`)

Fit Apophis's orbit from its full MPC astrometric arc (with JPL's radar
astrometry in Python), then iterate with `Session` to mask a noisy night and
compare χ² / DOF before vs after. `determine` is multi-object at every
layer: hand it an ADES set covering many designations and it returns one
result per object, keyed by designation. The CLI exposes
`determine` and `refine`; the `Session` history (mask, unmask, diff) is
Python, Rust, and C.

#### Python

```python
import empyrean

empyrean.initialize()

# 1. One-shot: Gauss + Herget IOD + N-body DC + rejection over the MPC's
#    astrometry and JPL's radar delay / Doppler for Apophis, solved together.
#    `empyrean.read_ades("apophis.psv")` returns the same (optical, radar)
#    pair from an ADES file of your own.
obs = empyrean.query_observations(["99942"])
radar = empyrean.query_radar(["99942"])
fits = empyrean.determine(obs, radar=radar)   # every object in the data
result = fits.single()                        # one object in, one fit out
print(
    f"χ²/dof = {result.summary.reduced_chi2:.3f}, "
    f"RMS = {result.summary.rms_combined_arcsec:.3f}\""
)

# 2. A many-object file indexes by ADES designation. Every input object
#    gets a .summary row whether or not it produced an orbit, and a failed
#    object carries a typed reason instead of aborting the batch.
print(f"{len(fits.delivered)} of {len(fits)} delivered")
for object_id, failure in fits.failures.items():
    print(f"  {object_id}: {failure.kind}, {failure.message}")

# 3. Iterative: mask a noisy night, re-fit, diff χ² against the initial run.
sess = empyrean.Session.from_observations(obs)
sess.refine()                                  # initial fit → history[0]

bad_indices = [i for i, code in enumerate(obs.stn.to_pylist()) if code == "T05"]
for i in bad_indices:
    sess.mask(i)
sess.refine()                                  # refit without T05

diff = sess.diff(0)                            # current fit vs initial (history[0])
print(f"Δχ²/dof = {diff.reduced_chi2_delta:+.3f}, Δn_obs = {diff.n_observations_delta:+}")
```

#### Rust

```rust,no_run
use empyrean::{Context, ODConfig, Session};

let ctx = Context::from_data_dir(None)?;
let cfg = ODConfig::default();

// 1. One-shot. `determine` fits every object the file groups into;
//    `into_single` unwraps the one-object case and refuses, naming
//    them, rather than choosing among several.
let obs = empyrean::query_observations(&["99942"], None)?; // the MPC's optical arc
// (`ctx.read_ades("apophis.psv")?` reads an ADES file of your own instead.)
let batch = ctx.determine(&obs, None, &cfg)?;
println!("{} of {} object(s) delivered", batch.delivered_count(), batch.len());
for f in batch.failures() {
    println!("  {}: {}", f.object_id, f.message);
}
let result = batch.into_single()?;
println!("χ²/dof = {:.3}", result.summary.reduced_chi2);

// 2. Iterative: build a session over the same arc, find the noisy
//    station's rows up front, then mask and refit. `Session::new`
//    takes ownership of the observation set, so collect the indices
//    to mask before moving `obs` into the session.
let bad_indices: Vec<usize> = obs
    .iter()
    .enumerate()
    .filter(|(_, o)| o.obs_code == "T05")
    .map(|(i, _)| i)
    .collect();

let mut sess = Session::new(obs, cfg)?;
sess.refine(&ctx)?; // initial fit → history[0]

for i in bad_indices {
    sess.mask(i)?;
}
sess.refine(&ctx)?; // refit without T05

let diff = sess.diff(0)?; // current fit vs the initial history entry
println!(
    "Δχ²/dof = {:+.3}, Δn_obs = {:+}",
    diff.reduced_chi2_delta, diff.n_observations_delta,
);
# Ok::<(), empyrean::Error>(())
```

#### CLI

```sh
# Apophis's optical arc as an ADES PSV file ships in this repository's
# Python test fixtures; any ADES PSV (or MPC 80-column) file works.
empyrean determine empyrean-py/tests/fixtures/99942_apophis_multiapp.psv --out-dir ./out
ls out/    # fit_summary.csv  fit_summary.parquet  fitted_orbits.parquet  nuisance_covariance.csv
           # nuisance_covariance.parquet  residuals.parquet  tt_minus_ut1_offsets.csv  tt_minus_ut1_offsets.parquet

# stderr carries a per-object table, converged, iterations, RA / Dec RMS,
# observations contributed and kept, and both acceptability verdicts,
# with every failure named in full underneath it. The exit code is the
# batch's verdict: 0 when every object delivered, 3 when some did,
# 4 when none did.
echo $?
```

Determination is batch-first at every layer: the ADES file is grouped by
object identifier and every object is fitted, so the CLI emits sibling
tables, the fitted orbits (state + covariance + any fitted
non-gravitational parameters, one row per delivered object, keyed by its
ADES designation), a per-object fit summary covering every *input* object
whether or not it produced an orbit, and the per-observation residuals
carrying an `object_id` column so a flat table across a batch stays
attributable. `fit_summary` is always written as both parquet and CSV,
whatever `--format` says, so a partially successful batch can be read at
a terminal without a parquet tool. Join them in pandas / Polars / DuckDB
the same way you would the propagation / ephemeris outputs.

Every table is written whole. The residual file carries the complete
56-column per-observation surface, the `obs_id` / `object_id` join keys,
observatory code, catalog and epoch, the effective residual covariances,
the entire typed rejection block (reason, criterion, threshold, effective
threshold, information loss), the influence diagnostics, the
along / cross-track decomposition, and the radar block, identical in
parquet, CSV, and JSON (all three emitted from one column table, so they
cannot disagree).

A fitted orbit's uncertainty is **one packed joint**, a single
lower-triangular covariance over the state and every solved parameter,
six to seventeen wide, carrying its own layout and its tags: the
covariance kind, quality, rank, null axes, functional, and provenance.
Parquet and JSON both carry the whole joint, the packed triangle at the
solved width together with its layout tags, so a fitted orbit round-trips
through either with exactly the covariance the fit computed. The parquet
orbits schema is 80 columns (it additionally carries the sampling and
mixture accounting), the same 80 whichever uncertainty method produced the
rows; a column the row has no value for is null. Each row also carries the
joint's expansion index (`cov_nonlin_*`, `cov_expansion_*`), so a state read
back from a file has the index it was written with. The JSON record carries
the joint in its own `cov_*` fields (`cov_tri` plus the tags), and the model
values parquet carries (the non-grav delay, the SRP slot, the photometric
block). CSV is the flat, human-readable projection: 77 columns (the 73 of
the state, covariance and model block and the five expansion-index columns,
then `cov_tri` and the three `cov_layout_*` columns) carrying the 6×6 state
block as an explicit lower triangle plus the covariance's scalar tags, so
the state uncertainty reads at a terminal.

Residual rows are typed by observable. Optical rows carry the RA / Dec
and along / cross-track residuals with the track-frame pair's full
2×2 covariance; radar rows carry the delay (seconds) or Doppler
(hertz) observed − predicted residual with its χ², degrees of freedom,
survival probability, and combined variance. Every row also reports
its D-optimality information loss on removal, +∞ marks an
observation the fit cannot do without.

No observation is ever dropped without saying why. Every row carries a
typed `rejection_reason`, `accepted`, `chi_squared`, `sigma_clip`,
`adaptive`, `cmc2003`, `unsupported_observatory`,
`outside_arc`, `non_finite_chi2`, `missing_jacobian`, and the rest,
written as a name rather than an integer code, alongside the criterion
value that was tested, the threshold it was tested against, and the
effective threshold when the adaptive layer set one.

Both acceptability verdicts travel with the fit and reach the files.
`fit_acceptable` is the fit-quality gate; `extrapolation_acceptable` is
that AND four forward-propagation axes, each writing its own boolean,
measured value, and threshold: the fraction of observations retained,
the span the selected observations still cover, the gap between the last
selected and the last available observation, and σₐ / |a|. A fit that is
not safe to propagate therefore says *which* axis failed, a heavily
pruned arc, a selected span that no longer covers the requested one, a
rejected recent tail, rather than only that it is not. A quantity that
could not be computed is NaN, never `0.0`, which would read as a
measurement at the floor.

Every delivered fit also says **how the solver stopped**, including
one that did not converge, which is exactly the case the verdict is
for. `termination` is the solver's own verdict (met `gtol`, ran
out of damping, exhausted its iteration budget, was delivered by the
stable-stall acceptance, …), and `gn_step_qnorm` is the undamped
Gauss-Newton step's quadratic form at the delivered iterate, the one
step norm comparable to `convergence_tol`. A fit that converged and a
fit the solver merely stopped producing steps for are told apart by
`termination`.
`accepted_steps`, `final_solve_iterations`, `mu_final` and the
stall-delivery block travel alongside.

Underneath, the fit is the engine's, and three of its lanes are what
carry the hard objects. Optical and radar are solved together rather
than in sequence, radar rows are grouped by the same object identifier
and folded into that object's fit, so delay and Doppler tighten the same
covariance the astrometry does. A co-orbital IOD lane seeds the
Earth-Trojan-class geometries (2010 TK7, 2020 XL5) the classical cascade
does not reach; it fires only when every co-orbitality gate passes, and
`coorbital_enabled` on the OD config turns it off. And the
outward-expansion pipeline escalates across the dynamical discontinuities
that break a long comet arc, delivering the full arc where it can and
tagging what it could not reconcile `outside_arc` where it cannot, set
`allow_arc_truncation` to false and that fallback becomes a loud failure
instead of a partial fit. Observation weights default to the empyrean
weighting: the VFCC2017 scheme (Vereš, Farnocchia, Chesley & Chamberlin
2017) as the paper states it, with a stated-sigma rule for the James Webb
Space Telescope ahead of it. Each optical row is weighted by its observation type, station and
catalogue, and CCD-class rows by the paper's nightly law. Every row must
state its observation type (ADES `mode`); a row that states none is
refused by name.

Beyond the six-element state, `determine` and `refine` solve a wider
parameter set, the Marsden A1/A2/A3 non-gravitational coefficients,
the (cometary outgassing) time delay DT, the solar-radiation-pressure
area-to-mass ratio (AMRAT), and thrust Δv-correction segments, each
carried through the fit with the exact derivatives the propagator
already computes. DT, AMRAT, and the thrust segments are refine-path
solves: the orbit you pass in must already carry a prior (a declared
variance) on the parameter, and that prior is what opens it to the
fit. Ask for a parameter the orbit has no prior for and the call
errors loudly, it never returns a zeroed or silently defaulted
column.

The result carries a tagged solved covariance: the identities of the
fitted parameters travel with the matrix, so you read a parameter's
variance from its slot, the DT slot, the AMRAT slot, a thrust
component, rather than guessing at column order.

It also carries an event-aware trust verdict on that covariance:
trusted; encounter-intervenes, naming the intervening close approach
or high-nonlinearity crossing, and whether a second-order state-only
correction can recover it; or weakly-determined for wider solves,
where the delivered 6×6 is the marginal of a higher-dimensional fit.
Absence of a verdict is not trust, it means no gate ran.

An optional post-OD photometry fit recovers the absolute magnitude H
and a phase-function slope from the arc's observation magnitudes. It
runs after the orbit is solved, climbing a model ladder, H-only →
HG₁₂ → HG₁G₂ (Muinonen et al. 2010), to the richest model the arc's
phase-angle coverage supports, and reports H with an honest 1σ. Each
magnitude is converted to Johnson V with the MPC Magnitude Bands table;
`PhotometryConfig.band_conversions` supplies entries the table does not
carry (the LSST `Lu Lg Lr Li Lz Ly` carry no MPC conversion and are
refused by name until supplied). Magnitudes in bands still without a
conversion are excluded, counted, and their band codes listed, the
observations' astrometry is unaffected.

### Reading the outputs back

Every pipeline command writes Parquet / CSV / JSON, and `empyrean show`
reads them at a terminal. It only reads files: no kernels, no engine, so
it works on a machine that has the CLI and nothing else, and on files
copied off a cluster.

```sh
# Point it at an output directory: it lists what is there, file, rows,
# size, and what each artifact holds, then asks which one to open.
empyrean show ./out

# Or name a file. It streams a page at a time, so a multi-million-row
# residual table draws its first screen immediately.
empyrean show out/residuals.parquet

# In the pager: space / b page, ←/→ slide the column window over a wide
# table, / filters rows, Esc clears the filter, q quits.
empyrean show out/fitted_orbits.parquet

# Or narrow it up front. --columns subsets and reorders, --limit caps
# rows, --full-precision prints every digit so a value round-trips to
# the same f64.
empyrean show out/fit_summary.csv \
  --columns object_id,status,reduced_chi2,extrapolation_acceptable --limit 20

# Piped, it stops paging and writes the whole table as aligned text with
# nothing truncated, so it composes.
empyrean show out/residuals.parquet | grep missing_jacobian | head
```

## When a batch fails, it names the orbit

Every batch entry point takes N orbits and M epochs and fails as a
whole. A failure that belongs to one orbit says which one, the index in
the batch, the `orbit_id` it was tagged with, and the epoch, so the
offending row is read off the failure rather than found by re-running
the batch one orbit at a time.

```python
try:
    result = empyrean.propagate(orbits, epochs)
except Exception as e:
    print(e.orbit_index, e.orbit_id, e.epoch_mjd_tdb)   # 2317 '2024 YR4' 60800.5
```

The same three values are `Error::orbit_index()` / `orbit_id()` /
`epoch_mjd_tdb()` in Rust, `empyrean_error_location()` in C, and a line
of their own on any CLI command that runs a batch. They are `None` when
the failure belongs to no single orbit, an empty epoch grid, a missing
kernel, a config the whole call was refused on, because an index that
is always present is an index that means nothing. Nothing is inferred
from the message text: a field is filled only when the boundary or the
engine supplied that value, so absent means *not known*, never *not
applicable*.

## Data and offline operation

`empyrean init` (CLI), `empyrean.download_data()` (Python), and
`empyrean::download_data` (Rust) provision a data directory: files
already present are kept and only the missing ones are fetched, so
re-running costs nothing. On Python, kernels supplied by installed data
packages are staged with no network access at all.

A context can then be built with the network switched off. Strict
offline resolves the tier's kernel set from the data directory alone and
fails, **naming every absent file**, if any is missing, there is no
try-the-network-and-tolerate path and no quiet degrade to a lower tier.
The exception is the pair `eopc04.1962-now` and `finals2000A.all`, which
only fits read: a directory with neither loads and propagates, and each fit of
ground observations is then refused, naming both. A data directory made by
0.11.0 has neither: run `empyrean init` once with the network on, or copy the
two files in, before fitting offline. `empyrean init` says when they are absent.

The absent names come back as a list rather than as prose:
`Error::missing_data_files()` in Rust, a `missing_data_files` attribute
on the `FileNotFoundError` Python raises, `empyrean_missing_data_files()`
in C. It is reachable on every channel, `initialize(refresh=False)`
(Python), `Context::from_data_dir_with` with `DataDirOptions` (Rust),
`empyrean_context_from_data_dir_with` with `EmpyreanDataDirOptions` (C),
and the global `--no-refresh` flag on every CLI command, where
`empyrean init --no-refresh` becomes a pure verifier that downloads
nothing and reports exactly what the directory lacks.

A fetch that was attempted and failed is reported on the same
missing-data axis rather than as a generic I/O fault, and the message
names the kernel by URL, a withdrawn or rotated upstream pin reads as
the connectivity problem it is, not as a local disk to repair.

`EMPYREAN_OFFLINE=1` in the environment is a floor, not a switch: it
downgrades a requested refresh to off and announces it on stderr, and it
can only ever remove network access, never restore it. It binds **data
provisioning** on every channel, both Rust
constructors (`Context::from_data_dir` and `Context::from_data_dir_with`),
`initialize()` in Python, and the CLI's data-acquiring commands. The
provisioning calls that have no offline form (`empyrean::download_data`,
`empyrean.download_data()`) refuse under it rather than download, and
`empyrean init` becomes a verifier that downloads nothing and reports what
the directory lacks. Only the exact value `1` asserts it.

Two things it deliberately does **not** cover, so that a machine-level
assertion is never mistaken for more than it is. The catalog query
helpers, `query_sbdb`, `query_horizons`, `query_horizons_vectors`,
`query_observations`, `query_radar`, and the CLI's `query` command and
`--object-id` inputs, call JPL and the MPC directly and are not gated
by the variable. The C ABI applies the variable
through the engine's data manager, which reads `EMPYREAN_OFFLINE` and
resolves a null data directory through `EMPYREAN_DATA_DIR`;
`EmpyreanDataDirOptions.refresh` can switch the network off but not back
on under the variable.

## Known issues

The [CHANGELOG](CHANGELOG.md) lists every defect known in this release. The
ones a reader of this page is most likely to meet:

- One observation whose reported RA/Dec correlation is exactly 1 or -1 fails the
  fit of its whole object. The Minor Planet Center publishes one such row for
  Apophis (an occultation, station 275, May 2021); drop it before fitting the
  live record, as the CHANGELOG shows.
- An orbit fit that combines optical and radar observations can stop without
  declaring convergence although it has reached its solution, and whether it
  does can turn on a change of tens of metres in one observatory's
  coordinates. It was seen in the combined fit of Apophis with some
  observatory tables and has not been re-measured with real radar astrometry,
  which the tests here cannot read. Its optical-only fit is unaffected.

## Validation

Every release is validated against JPL Horizons, `find_orb`, and GRSS
on a curated catalog of 50 objects across 13
dynamical populations: NEOs, MBAs, SB441-N16 self-perturbers, Jupiter
/ Neptune / Earth Trojans, TNOs, Centaurs, comets, interstellar objects,
temporarily-captured objects, confirmed impactors, and short-arc NEOs.
The same plan runs through all four channels, so cross-channel parity is
measured rather than assumed. Propagated states agree with JPL Horizons
at the sub-meter level on bounded timescales; orbit determination
results are cross-checked against `find_orb` fits and JPL SBDB
solutions, and radar delay / Doppler residuals against GRSS; ASSIST
serves as an additional propagation reference on 35 of the 50 objects. The
report for a release is linked from its [CHANGELOG](CHANGELOG.md) entry once
it is published; the latest report is the link under "Documentation and
verification" above.

## Citing

If you use empyrean in your research, please cite it. Citation
metadata ships in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this
repository" button renders it), and every GitHub release is archived
on Zenodo with a version-specific DOI, prefer citing the DOI of the
exact version you used. The DOI badge at the top of this page carries
the concept DOI ([10.5281/zenodo.21318471](https://doi.org/10.5281/zenodo.21318471)),
which always resolves to the latest archived release.

## License

empyrean is **dual-licensed**:

- **Wrapper / binding source code in this repository**, the Rust
  wrapper crate, C-ABI bindings, Python wrapper, and CLI runner
  sources, is licensed under the
  [BSD 3-Clause License](LICENSE-BSD). You may freely use, modify,
  redistribute, and build derivative works from this source subject
  to the BSD-3 terms (attribution + disclaimer).
- **Binary distributions**, the published Python wheel, the
  pre-compiled `libempyrean` shared library, and the `empyrean`
  command-line binary, are licensed under the proprietary
  [Empyrean Binary License](LICENSE-BINARY). Binaries are free to
  install and use (including commercial use) but **may not be
  redistributed, modified, reverse-engineered, decompiled, or
  disassembled**.

### Scope of the BSD-3 source

The BSD-3 grant covers **only the binding / integration layers in
this repository**, the Rust API surface, FFI shims, Python `pyo3`
wrappers, CLI argument parsing, and build glue. The underlying
**propagation engine, orbit-determination engine, and automatic-
differentiation library are proprietary closed-source components**
distributed only as the compiled binary inside the wheel / dylib /
CLI. These engines do their work entirely inside the binary; the
BSD-3 wrapper sources call into them through stable internal APIs
but do not contain their implementations.

Practical consequence: cloning this repository and reading or
modifying the wrapper source is permitted under BSD-3, but you
cannot build a working empyrean from this source alone, the
engines are not in this repository and are not part of the BSD-3
grant. Use the published binary distribution (`pip install
empyrean`, the C dylib, the CLI binary) and treat it as the unit of
deployment.

Copyright © 2024-2026 Joachim Moeyens. All rights reserved.
