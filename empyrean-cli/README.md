<img src="https://raw.githubusercontent.com/Empyrean-Dynamics/empyrean/main/docs/empyrean-dynamics-icon.png" width="140" alt="empyrean-cli">

# empyrean-cli
Command-line interface for empyrean — orbit propagation, ephemeris generation, orbit determination, and event detection

<a href="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml"><img src="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://crates.io/crates/empyrean-cli"><img src="https://img.shields.io/crates/v/empyrean-cli.svg?style=flat-square&label=crates.io" alt="crates.io"></a>
<br>
<a href="Cargo.toml"><img src="https://img.shields.io/badge/rustc-1.90%2B-orange?style=flat-square&logo=rust" alt="MSRV 1.90"></a>
<a href="https://github.com/Empyrean-Dynamics/empyrean/blob/main/LICENSE-BSD"><img src="https://img.shields.io/badge/source-BSD--3--Clause-blue.svg?style=flat-square" alt="Source license"></a>
<a href="https://github.com/Empyrean-Dynamics/empyrean/blob/main/LICENSE-BINARY"><img src="https://img.shields.io/badge/binary-proprietary-lightgrey.svg?style=flat-square" alt="Binary license"></a>
<a href="https://doi.org/10.5281/zenodo.21318471"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21318471-blue?style=flat-square" alt="DOI"></a>
<br>
<a href="https://claude.ai"><img src="https://img.shields.io/badge/Built%20with-Claude%20Code-D97757?logo=anthropic&logoColor=white&style=flat-square" alt="Built with Claude Code"></a>
<a href="https://www.empyrean-dynamics.com"><img src="https://img.shields.io/badge/Website-empyrean--dynamics.com-1a1a2e?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNCIgaGVpZ2h0PSIyNCIgdmlld0JveD0iMCAwIDI0IDI0IiBmaWxsPSJub25lIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiLz48bGluZSB4MT0iMiIgeTE9IjEyIiB4Mj0iMjIiIHkyPSIxMiIvPjxwYXRoIGQ9Ik0xMiAyYTE1LjMgMTUuMyAwIDAgMSA0IDEwIDE1LjMgMTUuMyAwIDAgMS00IDEwIDE1LjMgMTUuMyAwIDAgMS00LTEwIDE1LjMgMTUuMyAwIDAgMSA0LTEweiIvPjwvc3ZnPg==&logoColor=white&style=flat-square" alt="Website"></a>
<a href="https://github.com/Empyrean-Dynamics"><img src="https://img.shields.io/badge/GitHub-Empyrean--Dynamics-1a1a2e?logo=github&logoColor=white&style=flat-square" alt="GitHub"></a>

---

empyrean-cli is the command-line interface to empyrean. It publishes
one binary — `empyrean` — that runs every headline pipeline (orbit
propagation, ephemeris generation, orbit determination, and event
detection), emits Parquet output you can join in pandas / Polars /
DuckDB, and pages through what it wrote without leaving the terminal.

## Documentation and verification

- Documentation: <https://docs.empyrean-dynamics.com> (plain text for coding agents: <https://docs.empyrean-dynamics.com/llms.txt>)
- Using empyrean with coding agents: <https://docs.empyrean-dynamics.com/agents>
- Validation report: <https://validation.empyrean-dynamics.com/latest/validation_report.html>, every release compared across its Python, Rust, C and CLI channels and against JPL Horizons and ASSIST
- Scenarios: <https://github.com/Empyrean-Dynamics/empyrean-scenarios>, nine runnable walkthroughs (Python, Rust, notebooks) with reference-value tables
- PyPI: <https://pypi.org/project/empyrean/>

## Install

Current release: **0.11.0**.

```sh
cargo install empyrean-cli
```

`cargo install` fetches the closed-source `libempyrean` engine
automatically (a checksum-pinned download at build time). Prebuilt
engine binaries exist for four targets — macOS arm64 (`macos-aarch64`),
macOS x86_64 (`macos-x86_64`), Linux x86_64 (`linux-x86_64`), and Linux
aarch64 (`linux-aarch64`); other targets are not yet supported.

Alternatively, grab a pre-built binary for your platform from
[GitHub Releases](https://github.com/Empyrean-Dynamics/empyrean/releases).
The installed binary is named `empyrean`. The release tarball
(`empyrean-<target>.tar.gz`) contains the binary + LICENSE only — also
download the matching `libempyrean-<target>.tar.gz` and either place
the shared library next to the binary or point `EMPYREAN_LIB` at it:

```sh
tar xzf empyrean-macos-aarch64.tar.gz
tar xzf libempyrean-macos-aarch64.tar.gz
export EMPYREAN_LIB=$PWD/libempyrean.dylib   # or place it next to `empyrean`
./empyrean version
```

## Quickstart

```sh
# One-time: download SPICE kernels into the platform data directory
# (~/.local/share/empyrean/data/ on Linux, ~/Library/Application Support/empyrean/data/
# on macOS; honors EMPYREAN_DATA_DIR).
empyrean init

# Propagate Apophis 10 years past its SBDB epoch.
# --scale names the scale of every MJD argument; SBDB epochs are TDB. File
# outputs are always written in TDB with *_mjd_tdb columns. The format is
# spelled out: an SBDB orbit carries a covariance, and in this release
# `propagate` writes a covariance-bearing orbit only as JSON (see below).
empyrean propagate --object-id 99942 --epoch 64922.0 --scale tdb --format json --out-dir ./out

# Generate an ephemeris from the same orbit at observatory 568 (Parquet).
empyrean ephemeris --object-id 99942 --observers 568 --epoch 64922.0 --scale tdb --out-dir ./out

# Fit every object in an ADES PSV (or MPC 80-column) file, one fit per
# designation, one command. See "Orbit determination" for fetching a file.
empyrean determine observations.psv --out-dir ./out

# Page through what any of them wrote.
empyrean show --out-dir ./out

# Confirm the build provenance — every binary carries the `<tag>+<sha>`
# strings of the villeneuve / scott / nolan commits it was built against.
empyrean version
```

The pipeline commands (`propagate` / `ephemeris` / `determine`) emit
Parquet tables under `--out-dir` by default; `--format json` and
`--format csv` are also available. **Known issue in this release:**
`empyrean propagate` cannot write an orbit that carries a covariance as
Parquet or CSV. It refuses by naming the disagreement, exits 1, and writes
none of its tables; `--format json` writes the input epoch's covariance
beside the propagated state. Orbits queried from SBDB carry one, so the
examples here use `--format json`; the same orbit through `ephemeris` and
`determine` is unaffected. Parquet and JSON both carry the full
packed joint: the parquet orbits schema is 73 columns and the JSON orbit
record carries the joint in its own `cov_*` fields (the packed triangle
plus its tags). CSV flattens an orbit to 66 columns carrying the 6×6 state
covariance as an explicit lower triangle and refuses a joint with
solved-parameter axes beyond the state by name, pointing at parquet or
JSON. The residual tables are identical across all three formats (36
columns). The CLI writes the same schemas the Python and Rust APIs do —
same `orbit_id` / `object_id` join keys, same time scales, same physical
units — so you can mix-and-match channels for the same workflow.

`empyrean show` browses what they wrote — see [Browsing output](#browsing-output).

**The sixteen SB441-N16 bodies.** At Standard tier
1 Ceres, 2 Pallas, 4 Vesta and their thirteen siblings are
simultaneously the target and part of the force model, and the ephemeris
overlap policy decides what a command returns for them. This CLI does not
expose that policy, so it runs under the default: `empyrean ephemeris
--object-id 1` succeeds, but its rows are the body's own SPK solution, not a
propagation of the orbit you supplied, and they carry no sky covariance.
`empyrean propagate` behaves the same way. To integrate the supplied state
with the overlapped perturber removed, reach for the Python, Rust, or C
channel.

Beyond the headline pipelines: `propagate` takes `--uncertainty-method`
(`first-order` / `second-order` / `sigma-point` / `monte-carlo` /
`auto`) and `--tagged-covariance`; `empyrean query horizons-vectors`
fetches JPL Horizons state vectors; `empyrean cache info` / `cache clear`
manage the API response cache; and `empyrean serve` / `empyrean stop`
run a daemon that keeps the loaded kernels in memory for faster
subsequent commands. See `empyrean <command> --help` for the full
flag surface.

## Running offline

`--no-refresh` is global — it goes on any command, before or after the
subcommand. It builds the context from `--data-dir` alone and never
reaches the network: no partial load, no fallback to a smaller kernel
set. If a required file is absent, the command fails and **names every
missing file**, which is the remedy rather than a hint at it.

```sh
# Verify a data directory without downloading anything.
empyrean --no-refresh init --data-dir /mnt/kernels

# Fit on an air-gapped machine.
empyrean determine observations.psv --no-refresh --out-dir ./out
```

`EMPYREAN_OFFLINE=1` in the environment does the same thing and
announces itself. It is a floor, not a switch: it can only ever turn
network access off, never back on. On `init` it turns the command into
a verifier — the kernel download is skipped outright rather than run
and then discarded.

Under either form, a command that would normally hand its work to a
running daemon runs in-process instead. The daemon's context was built
once, under its own policy, and cannot honour a strict-offline request
after the fact; serving it anyway would ignore the flag without saying
so.

## Browsing output

`empyrean show` pages through the tables the pipeline commands write —
Parquet, CSV, or JSON — without leaving the terminal and without a
notebook.

```sh
# List an output directory and pick a file to open.
empyrean show --out-dir ./out

# Straight into one file.
empyrean show ./out/residuals.parquet
```

The listing gives each artifact's row count, size, and what it holds,
then asks which one to open:

```text
$ empyrean show --out-dir ./out
./out

    FILE               ROWS  SIZE      DESCRIPTION
 1. ephemeris.parquet  1     8.1 KiB   Predicted ephemeris — RA/Dec per observer and epoch
 2. events.json        19    20.6 KiB  Detected events — close approaches, impacts, and their geometry
 3. states.json        1     2.0 KiB   Propagated states — position, velocity, covariance at the target epoch
 4. status.json        1     167 B     Table

Open [1-4] (q to quit): 1
```

Parquet row counts come from the file footer, so they are exact and cost
no decoding; a text file past 64 MiB is sampled instead and its count is
marked `~`. A file `show` cannot read is skipped rather than failing the
listing — a stray `README.md` next to the tables does not stop you
browsing them. Naming an unreadable file *directly* is still a hard
error, by name, saying what was tried.

In the pager: **space** / **enter** for the next page, **b** for the
previous one, **←** / **→** to slide the column window (a Parquet orbits
table is 73 columns — most of them the packed-covariance block), **g** / **Home** to
jump back to the first row, **/** to filter rows by substring, **Esc** to
drop the filter, **q** to quit. The status line says where you are, and
declines to guess a total it has not reached yet:

```text
rows 1-21  ·  cols 1-7 of 21  —  space/b page  ←/→ cols  / filter  q quit
```

It streams. The first page of a multi-million-row residuals table appears
immediately and memory does not grow with the file, because rows are
pulled a record batch at a time rather than loaded. Paging *backward*
re-reads from the start of the file to reach the target row, so `b` gets
slower the deeper into a very large file you are; paging forward does not.

Piped, `show` drops the interactivity and writes the whole table as
aligned text — nothing truncated, since a clipped number on its way into
`awk` is a wrong number — so it composes:

```sh
empyrean show ./out/residuals.parquet --columns obs_id,object_id,chi2 | grep -v NaN
empyrean show ./out/states.parquet --limit 5 --no-header
empyrean show ./out/fit_summary.csv --columns object_id,status,rms_ra_arcsec,fit_acceptable
```

```text
object_id  status     rms_ra_arcsec  fit_acceptable
2014 AA    delivered  0.1096         true
99942      delivered  0.502032       true
K25X99Z    failed     NaN            false
```

Flags: `--limit N` caps the rows, `--columns a,b,c` selects and reorders
them (a name the file does not have is an error listing the names it
does), `--filter TEXT` keeps rows containing that text case-insensitively,
`--no-header` drops the header line, and `--full-precision` prints every
digit of every float instead of the default six significant figures (the
default is readable; the flag is exact and round-trips). `--out-dir DIR`
is the same as passing the directory positionally.

The filter matches the row *as displayed*, so `--filter NaN` finds
exactly the uncomputable cells: an absent value renders as an empty cell,
never the text `null`, and cannot be swept up by accident. That
distinction is kept everywhere — in a residuals table a null `ast_cat`
means no star catalog was recorded while a NaN `chi2` means a χ² that
could not be evaluated, and neither must ever read as the other.

`show` reads files and nothing else — it needs no SPICE kernels and never
loads the `libempyrean` runtime, so it works on a machine that has only
the CLI and on outputs copied off a cluster.

## Continuous thrust

`propagate` accepts `--thrust-arcs <FILE>`, a JSON file describing
finite-burn / low-thrust arcs. One file describes one set of thrust
parameters, applied to every orbit in the batch. Supplying it runs the
propagation in-process (the daemon fast path is skipped) so the thrust
is never silently dropped.

```json
{
  "arcs": [
    {
      "start_mjd":     65000.0,
      "end_mjd":       65010.0,
      "scale":         "tdb",
      "thrust_n":       1.0,
      "mass_kg":        500.0,
      "isp_s":          3000.0,
      "steering":       { "type": "constant_rtn", "alpha_rad": 0.0, "beta_rad": 0.0 },
      "sharpness":      100.0,
      "central_body":   10
    }
  ],
  "dv_corrections": [[0.0, 0.0, 0.0]]
}
```

- `isp_s` is optional — omit or `null` for constant mass; otherwise mass depletes over the burn.
- `steering.type` is `constant_rtn` (with `alpha_rad`, `beta_rad`), `velocity_tangent`, or `inertial_fixed` (with `direction`).
- `central_body` is a NAIF body code (10 = Sun, 399 = Earth, 301 = Moon) — the reference for the RTN / velocity-tangent frame.
- `dv_corrections` is positional with `arcs`. A per-correction burn prior rides the orbit's packed covariance joint (its thrust axes), not a separate per-segment covariance carrier; a file still declaring the removed carrier field is refused by name.

```sh
empyrean propagate --object-id 99942 --epoch 64922.0 --scale tdb --thrust-arcs burn.json --format json --out-dir ./out
```

## Orbit determination

`determine` is batch-first: it groups the ADES PSV by object identifier
(`permID` → `provID` → `trkSub`) and fits **every** object in the file.
A file with one object is the one-row case, not a different command.
Optical and radar (delay / Doppler) rows in the same file are fitted
jointly, which is what pulls a hard object's orbit down.

```sh
# 6-parameter fit per object. The default `--solve-for auto` starts
# state-only and escalates to non-grav automatically on a poor fit.
# `observations.psv` is any ADES PSV (or MPC 80-column) file; the
# repository ships Apophis's optical arc as
# empyrean-py/tests/fixtures/99942_apophis_multiapp.psv.
empyrean determine observations.psv --out-dir ./out
```

A file holding three objects, Apophis, 2014 AA and a three-observation
track too short to fit, reads like this:

```text
Loaded context (0.3s)
Read 1597 observation(s) from observations.psv
Running orbit determination...
OD complete (12.3s): 2 of 3 object(s) delivered

  Object           Converged  Iter  RMS_RA" RMS_Dec"    Obs    Sel     Fit  Extrap
  ------------------------------------------------------------------------------------
  2014 AA                yes    19     0.11     0.05      7      7     yes      no
  99942                  yes    10     0.50     0.44   1587   1579     yes     yes
  K25X99Z             FAILED     -        -        -      -      -       -       -

  1 of 3 object(s) produced no orbit:
    K25X99Z: differential correction failed: did not converge after 20 iterations: iteration budget exhausted; undamped GN step qnorm 4.35e7 (the quantity convergence_tol bounds), damped accepted step 1.97e4 (NOT comparable to the tolerance)
  ./out/fitted_orbits.parquet (2 rows)
  ./out/fit_summary.parquet + fit_summary.csv (3 rows)
  ./out/residuals.parquet (1594 rows)

  Output: ./out/
```

The table is the command's primary human output: one line per object the
batch *attempted*, so a partially successful run reads as such rather
than as a success with a shorter orbit file. `Fit` and `Extrap` are the
two acceptability verdicts — is the fit good, and is it safe to
extrapolate forward — reported separately because they fail for
different reasons.

Three artifacts land under `--out-dir`:

- `fitted_orbits.<ext>` — one row per object that produced an orbit,
  keyed by its ADES designation. Fully re-feedable: state, covariance,
  and non-gravitational model carry straight into a follow-on
  `empyrean propagate` / `empyrean ephemeris` with no reconstruction.
  The covariance is **one packed joint** over the state and every solved
  parameter (up to seventeen wide). Parquet (the `--format` default) and
  `--format json` preserve the whole joint; `--format csv` flattens the
  6×6 state block and refuses a joint with solved-parameter axes beyond the
  state **by name** rather than writing it short, because a file written
  short reads back as a block-diagonal joint — a tighter claim than the fit
  made, with nothing in the round trip to signal the loss. Use parquet or
  JSON when the covariance must survive the round trip.
- `fit_summary.parquet` **and** `fit_summary.csv` — one row per *input*
  object, delivered or not: `status`, convergence, iterations, observation
  and selected counts, residual RMS, reduced χ², both acceptability
  verdicts with a value and a threshold column for each gate
  (`selection_fraction`, `selected_arc_*`, `trailing_gap_*`,
  `fractional_sigma_a`), the solved width, and on failure the reason.
  Always written in both formats so a run is readable at a terminal
  without a parquet tool. A quantity that does not exist is `NaN`, never
  `0.0` — a failed object has no RMS, and a floor reading is not the same
  as no reading.
- `residuals.<ext>` — every delivered fit's per-observation rows, each
  tagged with the `object_id` it belongs to. The file carries the whole
  36-column residual surface: the `obs_id` / `object_id` join keys,
  observatory code, epoch and star catalog, the effective residual
  covariance, the full rejection attribution (`rejection_reason`,
  criterion, threshold, effective threshold, information loss), the
  influence diagnostics (`cooks_distance`, `leverage`,
  `fractional_information`), the along/cross-track decomposition, and the
  radar block. All three formats emit the same columns; a non-computable
  number is a literal `NaN` in CSV and `null` in JSON.

An object whose fit fails never removes the others and never disappears:
it gets a typed failure and a `fit_summary` row saying so. The exit code
is the batch's verdict — `0` when every object delivered, `3` when some
did, `4` when none did — so a script can tell a partial run from a clean
one without parsing stderr. A solve that would publish the prior back as a
posterior — a solved axis (a Marsden coefficient, `DT`, `AMRAT`) the
observations carry no information on — is refused by name, the failure
message naming the axis and reporting that its posterior σ did not fall
below the prior σ, rather than returning the prior echo as an estimate.

```sh
empyrean determine observations.psv --out-dir ./out
echo $?    # 3 for the three-object file above: some delivered, some did not
ls out/    # fit_summary.csv  fit_summary.parquet  fitted_orbits.parquet  residuals.parquet
```

Every deselected observation carries a typed reason rather than
vanishing: `rejection_reason` is written as a name — `chi_squared`,
`sigma_clip`, `cooks_distance`, `adaptive`, `outside_arc`,
`unsupported_observatory`, `non_finite_chi2`, `missing_jacobian`, and the
rest — alongside the criterion and threshold that produced it, so a
thinned arc can be audited rather than guessed at. Observations are
weighted with the VFCC2017 preset (Vereš, Farnocchia, Chesley &
Chamberlin 2017) station floors plus nightly de-weighting, which is the
default and needs no flag.

Hard objects are the point of the batch path. A comet arc a narrower
solve cannot reconcile escalates instead of being cut short, so the
delivered fit spans the whole arc; a co-orbital object of the
2010 TK7 / 2020 XL5 class is recovered by an IOD lane that fires when the
co-orbitality gates pass, rather than falling out of the ordinary
cascade; and radar delay / Doppler rows tighten the same solve the
optical rows constrain.

### Solving for more than the state

`--solve-for` chooses which parameters differential correction recovers,
beyond the 6-element state:

- `state-only` — the 6-element Cartesian state.
- `non-grav` — state + Marsden A1/A2/A3 radial/transverse/normal coefficients.
- `dt` — state + Marsden + the cometary outgassing **time delay DT** (days).
- `amrat` — state + **SRP area-to-mass ratio AMRAT** (m²/kg).
- `non-grav-amrat` — state + Marsden + AMRAT.
- `auto` (default) — state-only, escalating to non-grav automatically on a poor fit.

`--thrust-segments <N>` asks for the leading `N` impulsive **thrust Δv
segments** (0 = none, at most 3, the engine's maximum) to be solved. Each
solved segment is a 3-vector in the integration frame; its burn window must be
bracketed by observations, or empyrean refuses the fit rather than letting the
state quietly absorb the maneuver. An over-budget `N` is **refused**, not
clamped — silently fitting three of four requested burns would marginalize the
fourth without a word. Thrust segments are a refine-path solve, which needs a
seed orbit that already declares its burns; `determine` seeds from initial
orbit determination and carries none, so `empyrean determine ...
--thrust-segments 2` is refused by name (it points at `refine` on a primed
orbit). Fit thrust segments through `refine` in Python, Rust or C.

Underneath, each axis carries a *disposition* rather than a flag: solved,
fixed, or **considered** — not estimated, but its prior uncertainty still
reaching the posterior through its measurement partials. This CLI opens an
axis or leaves it out, so it only ever produces solved or fixed; there is no
flag for considered, because it is a distinct modelling statement rather than
a shade of "off" and wants its own surface rather than an overloading of
`--solve-for`. An axis you did not request is marginalized out and changes no
number.

DT and AMRAT are refine-path axes: each is opened only when a prior
variance is supplied for it (`--dt-variance` / `--amrat-variance`).
`determine` runs a seed solve, attaches the prior to the fitted orbit,
then refines — so `--solve-for dt` / `amrat` require their prior flags,
and a requested axis with no prior errors loudly rather than handing back
a zeroed column. Thrust segments (`--thrust-segments`) are opened instead
by bracketing the burn window with observations. Every solved axis is
differentiated analytically by the hyperdual integrator, so the partials
are exact rather than finite-differenced.

```sh
# State + Marsden + the cometary outgassing time delay. --dt-variance (days²)
# opens + priors the DT column; --dt sets the value (a seed with no DT value
# needs one, 0.0 for a zero-centred prior), else the seed's is kept.
empyrean determine observations.psv --solve-for dt --dt 0.0 --dt-variance 400 --out-dir ./out

# State + SRP area-to-mass ratio. --amrat (m²/kg) seeds the SRP slot,
# --amrat-variance ((m²/kg)²) opens + priors the AMRAT column; --cr defaults to 1.0.
empyrean determine observations.psv --solve-for amrat --amrat 3.0e-3 --amrat-variance 1e-8 --out-dir ./out
```

After the per-object table, each delivered object gets a readback of
exactly the wide axes it recovered, under its own designation. A line for
a scalar axis appears only when that axis was actually solved, so a missing
line reads as "not recovered", never a zero. Thrust segments, when a fit
carries them, are indexed by **declared** burn, so every declared segment
gets a line and an unsolved one says `not solved` rather than printing
zeros: a zero there would read as a fitted correction of exactly zero, which
is a result the fit never produced. The `--solve-for dt` command above, run
on Apophis's optical arc, prints:

```text
  Object           Converged  Iter  RMS_RA" RMS_Dec"    Obs    Sel     Fit  Extrap
  ------------------------------------------------------------------------------------
  99942                  yes    12     0.50     0.50   1587   1587     yes     yes

  99942:
    Solved covariance width: 10
    Non-grav time delay  ΔDT = -2.0021 d
```

### Tagged solved covariance

A wide fit carries a **tagged solved covariance**: the fitted-parameter
identities travel with the matrix, so you read a parameter's variance by
its slot — DT, AMRAT, or a thrust component — rather than guessing at
column order. The canonical layout is
`[state 6 | Marsden 3 | DT 1 | AMRAT 1 | thrust 3×k]`, but the width alone
is ambiguous (a width-9 solve is Marsden-only *or* one thrust segment), so
each solved axis is located by its tag and reported by name in the
readback above. Its width is also carried per object in `fit_summary`'s
`solve_for_width` column, and the fitted state covariance rides along in
`fitted_orbits.<ext>`.

### Post-OD photometry

`--photometry` runs an optional photometric fit after the orbit is solved,
recovering the absolute magnitude **H** and phase-function slope from the
observation magnitudes. Photometry has no astrometric partials, so it
never perturbs the fitted state.

The fit climbs a model ladder — **H-only → HG12 → HG1G2** (Muinonen et al.
2010) — admitting the richest model the arc's phase-angle coverage
supports, and reports the model it actually fit alongside an honest 1σ on
H:

```sh
empyrean determine observations.psv --photometry --out-dir ./out
```

On Apophis's optical arc it prints, under the object's table row:

```text
  99942:
    Photometry: H = 18.415 ± 0.212  G1 = 0.890  (model HG12, chi2_r 1.84)
```

Each magnitude is converted to Johnson V before the fit with the MPC
Magnitude Bands table. `--band-conversion CODE=OFFSET:SIGMA` (repeatable)
supplies entries the table does not carry — the LSST `Lu Lg Lr Li Lz Ly`
carry no MPC conversion and are refused by name until supplied. It
requires `--photometry`:

```sh
empyrean determine observations.psv --photometry --band-conversion Lu=-1.41:0.30 --out-dir ./out
```

## Runtime requirement

The `empyrean` binary loads `libempyrean.{dylib,so}` at run time,
which is distributed separately as a binary release on
[GitHub](https://github.com/Empyrean-Dynamics/empyrean/releases) and
inside the published Python wheel. The path is resolved from the
`EMPYREAN_LIB` environment variable if set, else a `libempyrean.*`
sitting next to the binary, else a build-time location — an
`EMPYREAN_LIB_DIR` override, a sibling `../target/release` build, or
a checksum-pinned prebuilt downloaded from the GitHub release (in
that order); no system library path setup is needed.

"Matching" above means the same release: the loader reads the engine's
ABI version when it opens the library and refuses — naming both numbers
and the resolved path — if it differs from the one this binary was built
against. The ABI version encodes the release, so a `libempyrean` from a
different release is rejected rather than driven through a layout that
may have moved. Download both tarballs from the same release page and
this cannot arise.

## License

Source code in this crate is licensed under the
[BSD 3-Clause License](LICENSE). The closed-source `libempyrean`
runtime the binary loads at run time is governed by a separate
proprietary binary license; see the main repository for the
dual-license breakdown.

Copyright © 2024–2026 Joachim Moeyens. All rights reserved.
