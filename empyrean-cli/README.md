<img src="https://raw.githubusercontent.com/Empyrean-Dynamics/empyrean/main/docs/empyrean-dynamics-icon.png" width="140" alt="empyrean-cli">

# empyrean-cli
Command-line interface for empyrean: orbit propagation, ephemeris generation, orbit determination, and event detection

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
one binary, `empyrean`, that runs every headline pipeline (orbit
propagation, ephemeris generation, orbit determination, and event
detection), emits Parquet output you can join in pandas / Polars /
DuckDB, and pages through what it wrote without leaving the terminal.

## Documentation and verification

- Documentation: <https://docs.empyrean-dynamics.com> (plain text for coding agents: <https://docs.empyrean-dynamics.com/llms.txt>)
- Using empyrean with coding agents: <https://docs.empyrean-dynamics.com/agents.html>
- Validation report: <https://validation.empyrean-dynamics.com/latest/validation_report.html>, every release compared across its Python, Rust, C and CLI channels and against JPL Horizons and ASSIST
- Scenarios: <https://github.com/Empyrean-Dynamics/empyrean-scenarios>, runnable walkthroughs (Python, Rust, notebooks) with reference-value tables
- PyPI: <https://pypi.org/project/empyrean/>

## Install

Current release: **0.12.0-rc.0**.

```sh
cargo install empyrean-cli
```

`cargo install` fetches the closed-source `libempyrean` engine
automatically (a checksum-pinned download at build time). Prebuilt
engine binaries exist for four targets: macOS arm64 (`macos-aarch64`),
macOS x86_64 (`macos-x86_64`), Linux x86_64 (`linux-x86_64`), and Linux
aarch64 (`linux-aarch64`); other targets are not yet supported.

Alternatively, grab a pre-built binary for your platform from
[GitHub Releases](https://github.com/Empyrean-Dynamics/empyrean/releases).
The installed binary is named `empyrean`. The release tarball
(`empyrean-<target>.tar.gz`) contains the binary + LICENSE only; also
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
# outputs are always written in TDB: a `time_scale` column beside `t` on state
# and orbit tables, `*_mjd_tdb` columns on events, ephemeris and residuals. The
# default format is Parquet; json and csv carry the propagated covariance of
# each row too.
empyrean propagate --object-id 99942 --epoch 64922.0 --scale tdb --out-dir ./out

# Generate an ephemeris from the same orbit at observatory 568 (Parquet).
empyrean ephemeris --object-id 99942 --observers 568 --epoch 64922.0 --scale tdb --out-dir ./out

# Fit every object in an ADES PSV (or MPC 80-column) file, one fit per
# designation, one command. See "Orbit determination" for fetching a file.
empyrean determine observations.psv --out-dir ./out

# Page through what any of them wrote.
empyrean show --out-dir ./out

# Print the version of the binary and of each engine component it was built
# against, one line per component, with a commit where the component was built
# from one.
empyrean version
```

The pipeline commands (`propagate` / `ephemeris` / `determine`) emit
Parquet tables under `--out-dir` by default; `--format json` and
`--format csv` are also available. `empyrean propagate` writes the
propagated covariance of each row (not the input orbit's covariance at its
own epoch) in every format, and beside the states it writes `warnings.json`,
`auto.json` and `row_refusals.json` whatever the format, and
`encounters.<format>` in the format asked for, only when `--dense-output`
is set (an empty file then means no close approach had any points). `empyrean ephemeris`
writes each row with its orbit's own `orbit_id` and `object_id`, the sky
covariance (`sky_cov_ij`, the lower triangle of the 6×6 over rho, RA, Dec and
their rates; null when the orbit carries none) and its expansion index
(`expansion_verdict`, `expansion_kind`, `expansion_first`, `expansion_second`).
Parquet and JSON both
carry the full packed joint: the parquet orbits schema is 80 columns and the
JSON orbit record carries the joint in its own `cov_*` fields (the packed
triangle plus its tags). The 80 columns are the same under every
`--uncertainty-method`, and each row carries its expansion index. CSV flattens
an orbit to 77 columns carrying the 6×6
state covariance as an explicit lower triangle and refuses a joint with
solved-parameter axes beyond the state by name, pointing at parquet or
JSON. The residual tables are identical across all three formats (54
columns). The CLI writes the same schemas the Python and Rust APIs do:
same `orbit_id` / `object_id` join keys, same time scales, same physical
units, so you can mix-and-match channels for the same workflow.

`empyrean show` browses what they wrote; see [Browsing output](#browsing-output).

**The sixteen SB441-N16 bodies.** At Standard tier
1 Ceres, 2 Pallas, 4 Vesta and their thirteen siblings are
simultaneously the target and part of the force model, and the ephemeris
overlap policy decides what a command returns for them. Under the default,
`empyrean ephemeris --object-id 1` succeeds, but its rows are the body's own
SPK solution, not a propagation of the orbit you supplied, and they carry no
sky covariance. `empyrean propagate` behaves the same way. To integrate the
supplied state with the overlapped perturber removed, name it:
`--exclude-perturber asteroid_1`.

Three more commands run the library's own calls and write its tables:
`refine ORBITS ADES` refines each orbit of a fit or orbit file with its own
covariance as the prior, against the observations of its object id, and writes
the files `determine` writes under `determine`'s fit options; `impacts` and
`b-planes` fly an orbit file to `--end-epoch` and write
`impact_probabilities.<format>` and `b_planes.<format>` for one or several
comma-separated `--uncertainty-method`s, with `--body`, `--samples` and
`--seed`, a `warnings.json` that names the method that raised each warning and
an `auto.json` (the file `propagate` writes, each record carrying its `method`)
of what `auto` decided. `impacts` refuses a file that holds an orbit with no
covariance, naming it, since such an orbit has no impact probability; `b-planes`
still writes its nominal plane. Both refuse a close approach or an impact the
run formed no record for (under `monte-carlo`, an orbit whose declared
covariance cannot be drawn from), naming each by its `orbit_id`, body, epoch
and event; neither writes a table. They take no `--epsilon` and fly the engine's own tolerance, `1e-9`, not
the `1e-7` an unset `--epsilon` means in `propagate`. All three always run in
their own process, never through the daemon.

`visibility --input ORBITS --sites sites.json --start MJD --end MJD --scale
utc|tdb --step-minutes M` surveys when each orbit is observable from the sites
in a JSON file (the fields of `empyrean.ObservatoryConfig`; an unknown, missing
or out-of-range field is refused with the site and the field) and writes the
five tables `compute_visibility` returns: `visibility_points`,
`visibility_windows`, `nights`, `visibility_anchors` and `observatory_summary`.
It takes the settings of `PlanningConfig`: `--force-model`, `--epsilon`,
`--uncertainty-method` with `--samples` and `--seed`,
`--assess-expansion-validity`, `--num-threads`, `--spk`, and the weighting
flags `determine` has (`--weighting`, `--default-sigma-arcsec`,
`--sigma-policy`, `--station-rules`, `--no-nightly`, `--nightly-scheme`,
`--nightly-gap-days`, `--nightly-scope`, `--error-law`, `--error-law-nu`,
`--covariance-information`). It always runs in its own process.

`plan --input ORBITS --observations plan.csv` evaluates a CSV of candidate
observations (optical or radar; a column the row's kind does not use is empty)
against each orbit of a file whose orbits carry covariances, and writes the
tables and records `evaluate_plan` returns: `plan_metrics`,
`plan_candidates`, `plan_ephemeris`, `plan_survival`,
`plan_escalation_triggers`, `plan_branch_gains`, `plan_planning_warnings` and
`plan_products`, each with an `orbit_id` column, with `plan.json` and
`warnings.json`. It takes the settings of `visibility` except `--num-threads`, and always runs
in its own process.

Beyond the headline pipelines: `propagate` and `ephemeris` take
`--uncertainty-method` (`first-order` / `second-order` / `sigma-point` /
`monte-carlo` / `gaussian-mixture` / `auto`), with `--samples` and `--seed`
for `monte-carlo` alone (any other method refuses them by name), an
integrator tolerance `--epsilon` and `--exclude-perturber BODY`, repeatable;
`propagate` also takes `--tagged-covariance`, `--no-events` (event detection
off: the states are unchanged and a covariance-free batch runs about 1.5x faster)
and `--dense-output`, which
samples every close approach at `--dense-output-cadence-days` about
`--dense-origin` (`bodycentric` or `barycentric`) and writes the points,
with their covariance, to `encounters.<format>`;
every command that computes takes `--spk FILE`, repeatable, to load an extra
SPK kernel (a spacecraft such as `jwst_rec.bsp`) on top of the registered
set, and a run with `--spk` always runs in its own process, never through
the daemon, because the daemon's kernels are loaded once; `propagate`, `ephemeris` and
`determine` take `--assess-expansion-validity`, which forms each row's
expansion index (whether the first-order covariance still describes the
distribution) under a method that propagates no curvature, at the cost of
one extra second-order propagation per orbit; without it such a row reads
"no curvature propagated"; `empyrean query horizons-vectors --command CMD --epoch MJD --scale utc|tdb`
fetches a JPL Horizons state vector (`--cache-dir DIR` caches the responses); `empyrean cache info` / `cache clear`
manage the API response cache; and `empyrean serve` / `empyrean stop`
run a daemon that keeps the loaded kernels in memory for faster
subsequent commands (`init --serve` starts it after the kernels are in place;
`serve` and `init` take `--num-threads N`, 0 for every core). `ephemeris` also
accepts `--scale ut` for an observation stamp before 1960-01-01. See `empyrean <command> --help` for the full
flag surface.

## Running offline

`--no-refresh` is global: it goes on any command, before or after the
subcommand. It builds the context from `--data-dir` alone and never
reaches the network: no partial load, no fallback to a smaller kernel
set. If a required file is absent, the command fails and **names every
missing file**, which is the remedy rather than a hint at it.
The exception is the pair `eopc04.1962-now` and `finals2000A.all`, which
only fits read: a directory with neither loads and propagates, and each fit of
ground observations is then refused, naming both. `init` says
when they are absent.

```sh
# Verify a data directory without downloading anything.
empyrean --no-refresh init --data-dir /mnt/kernels

# Fit on an air-gapped machine.
empyrean determine observations.psv --no-refresh --out-dir ./out
```

`EMPYREAN_OFFLINE=1` in the environment does the same thing and
announces itself. It is a floor, not a switch: it can only ever turn
network access off, never back on. On `init` it turns the command into
a verifier: the kernel download is skipped outright rather than run
and then discarded.

Under either form, a command that would normally hand its work to a
running daemon runs in-process instead. The daemon's context was built
once, under its own policy, and cannot honour a strict-offline request
after the fact; serving it anyway would ignore the flag without saying
so.

## Browsing output

`empyrean show` pages through the tables the pipeline commands write
(Parquet, CSV, or JSON) without leaving the terminal and without a
notebook.

```sh
# List an output directory and pick a file to open.
empyrean show --out-dir ./out

# Straight into one file.
empyrean show ./out/residuals.parquet
```

The listing gives each artifact's row count, size, and what it holds,
then, in a terminal, asks which one to open (`Open [1-15] (q to quit):`).
Piped, it prints the listing and stops. This is the directory after the
`determine`, `propagate` and `ephemeris` commands above:

```text
$ empyrean show --out-dir ./out | cat
./out

FILE                          ROWS  SIZE       DESCRIPTION
auto.json                     1     58 B       Table
ephemeris.parquet             1     15.5 KiB   Predicted ephemeris: RA/Dec per observer and epoch
events.parquet                34    25.0 KiB   Detected events: close approaches, impacts, and their geometry
fit_summary.csv               1     1.9 KiB    Table
fit_summary.parquet           1     20.2 KiB   Table
fitted_orbits.parquet         1     26.8 KiB   Table
nuisance_covariance.csv       0     0 B        Table
nuisance_covariance.parquet   0     1.1 KiB    Table
residuals.parquet             1587  425.7 KiB  Per-observation residuals: RA/Dec, χ², and rejection outcome
row_refusals.json             0     4 B        Table
states.parquet                1     26.9 KiB   Propagated states: position, velocity, covariance at the target epoch
status.json                   1     144 B      Table
tt_minus_ut1_offsets.csv      0     0 B        Table
tt_minus_ut1_offsets.parquet  0     1.9 KiB    Table
warnings.json                 0     4 B        Table
```

Parquet row counts come from the file footer, so they are exact and cost
no decoding; a text file past 64 MiB is sampled instead and its count is
marked `~`. A file `show` cannot read is skipped rather than failing the
listing; a stray `README.md` next to the tables does not stop you
browsing them. Naming an unreadable file *directly* is still a hard
error, by name, saying what was tried.

In the pager: **space** / **enter** for the next page, **b** for the
previous one, **←** / **→** to slide the column window (a Parquet orbits
table is 80 columns, most of them the packed-covariance block), **g** / **Home** to
jump back to the first row, **/** to filter rows by substring, **Esc** to
drop the filter, **q** to quit. The status line says where you are, and
declines to guess a total it has not reached yet:

```text
rows 1-21  ·  cols 1-7 of 21  -  space/b page  ←/→ cols  / filter  q quit
```

It streams. The first page of a multi-million-row residuals table appears
immediately and memory does not grow with the file, because rows are
pulled a record batch at a time rather than loaded. Paging *backward*
re-reads from the start of the file to reach the target row, so `b` gets
slower the deeper into a very large file you are; paging forward does not.

Piped, `show` drops the interactivity and writes the whole table as
aligned text (nothing truncated, since a clipped number on its way into
`awk` is a wrong number), so it composes:

```sh
empyrean show ./out/residuals.parquet --columns obs_id,object_id,chi2 | grep -v NaN
empyrean show ./out/states.parquet --limit 5 --no-header
empyrean show ./out/fit_summary.csv --columns object_id,status,rms_ra_arcsec,fit_acceptable
```

```text
object_id  status     rms_ra_arcsec  fit_acceptable
99942      delivered  0.504911       true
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
distinction is kept everywhere: in a residuals table a null `ast_cat`
means no star catalog was recorded while a NaN `chi2` means a χ² that
could not be evaluated, and neither must ever read as the other.

`show` reads files and nothing else; it needs no SPICE kernels and never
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
  "dv_corrections": [[0.0, 0.0, 0.0]],
  "dv_frame": "icrf"
}
```

- `isp_s` is optional: omit or `null` for constant mass; otherwise mass depletes over the burn.
- `steering.type` is `constant_rtn` (with `alpha_rad`, `beta_rad`), `velocity_tangent`, or `inertial_fixed` (with `direction` and `frame`).
- `central_body` is a NAIF body code (10 = Sun, 399 = Earth, 301 = Moon), the reference for the RTN / velocity-tangent frame.
- `dv_corrections` is positional with `arcs`. A per-correction burn prior rides the orbit's packed covariance joint (its thrust axes).
- `dv_frame` (the frame of `dv_corrections`) and the `frame` of an `inertial_fixed` arc are each `"icrf"` or `"ecliptic_j2000"`. `dv_frame` is required whenever `dv_corrections` is present and `frame` is required on every `inertial_fixed` arc; neither has a default, and a file without them is refused.

```sh
empyrean propagate --object-id 99942 --epoch 64922.0 --scale tdb --thrust-arcs burn.json --format json --out-dir ./out
```

## Orbit determination

`determine` is batch-first: it groups the ADES PSV by object identifier
(`permID` → `provID` → `trkSub`) and fits **every** object in the file.
A file with one object is the one-row case, not a different command.
Optical and radar (delay / Doppler) rows in the same file are fitted
jointly, which is what pulls a hard object's orbit down.

A file that cannot be read is refused with its name, line and column, for
example `failed to read ADES file arc.psv, line 3, column foo: ...`, and
the exit status is non-zero.

```sh
# 6-parameter fit per object. The default `--solve-for auto` starts
# state-only and escalates to non-grav automatically on a poor fit.
# `observations.psv` is any ADES PSV (or MPC 80-column) file; the
# repository ships Apophis's optical arc as
# empyrean-py/tests/fixtures/99942_apophis_multiapp.psv.
empyrean determine observations.psv --out-dir ./out
```

Run on the repository's Apophis arc (1587 observations of one object, the
file named above) with a release build and `--no-refresh`, on the development
machine, it prints the following. The wall-clock figures move with the machine
and the load:

```text
Loading context (strict offline, no downloads)...
Loaded context (0.0s)
Read 1587 observation(s) from observations.psv
Running orbit determination...
OD complete (0.8s): 1 of 1 object(s) delivered

  Object           Converged  Iter  RMS_RA" RMS_Dec"    Obs    Sel     Fit  Extrap
  ------------------------------------------------------------------------------------
  99942                  yes    11     0.50     0.48   1587   1583     yes     yes
  note: 99942: optical rows not debiased: catalogue_unknown 87, catalogue_not_debiased_by_jpl 24, reference_catalogue 583
  note: 99942: captured-object model: capture not_bound; delivered gravity_only
  99942: weights empyrean (sigma policy floor), nightly layer vfcc2017 law, gap 0.5 d, ccd_rows, rejection adaptive, 5 pass(es)

  99942:
    Geodesic correction declined 24 time(s); last: not_stalled
  ./out/fitted_orbits.parquet (1 rows)
  ./out/fit_summary.parquet + fit_summary.csv (1 rows)
  nuisance_covariance.parquet + csv (0 rows), tt_minus_ut1_offsets.parquet + csv (0 rows)
  ./out/residuals.parquet (1587 rows)

  Output: ./out/
```

A file with several objects prints one line per object, and an object that
produced no orbit is listed with the reason (`FAILED` in the table).

The `note:` lines say what the fit did not do or did not need (here, rows
whose catalogue has no debiasing entry, and the captured-object check); the
line that starts with the designation names the weighting and rejection rule
the fit ran under. The table is the command's primary human output: one line per object the
batch *attempted*, so a partially successful run reads as such rather
than as a success with a shorter orbit file. `Fit` and `Extrap` are the
two acceptability verdicts (is the fit good, and is it safe to
extrapolate forward), reported separately because they fail for
different reasons.

These artifacts land under `--out-dir`:

- `fitted_orbits.<ext>`: one row per object that produced an orbit,
  keyed by its ADES designation. Fully re-feedable: state, covariance,
  and non-gravitational model carry straight into a follow-on
  `empyrean propagate` / `empyrean ephemeris` with no reconstruction.
  The covariance is **one packed joint** over the state and every solved
  parameter (up to seventeen wide). Parquet (the `--format` default) and
  `--format json` preserve the whole joint; `--format csv` flattens the
  6×6 state block and refuses a joint with solved-parameter axes beyond the
  state **by name** rather than writing it short, because a file written
  short reads back as a block-diagonal joint, a tighter claim than the fit
  made, with nothing in the round trip to signal the loss. Use parquet or
  JSON when the covariance must survive the round trip.
- `fit_summary.parquet` **and** `fit_summary.csv`: one row per *input*
  object, delivered or not: `status`, convergence, iterations, observation
  and selected counts, residual RMS, reduced χ², both acceptability
  verdicts with a value and a threshold column for each gate
  (`selection_fraction`, `selected_arc_*`, `trailing_gap_*`,
  `fractional_sigma_a`), the solved width, and on failure the reason.
  Always written in both formats so a run is readable at a terminal
  without a parquet tool. A quantity that does not exist is `NaN`, never
  `0.0`: a failed object has no RMS, and a floor reading is not the same
  as no reading.
- `posteriors.<ext>`: written only when a fit asked for a date outside its
  data was solved at its own epoch and flown to that date. It holds the fit
  itself at its own epoch, which is what a refit, `refine` or a plan takes
  as a prior; the delivered row in `fitted_orbits` may be a sampled one.
  Each fit's delivery (`delivery`, `fit_epoch_mjd_tdb`, the covariance
  method, and the destruction probability at each encounter on the way, the
  probability that the object has already hit a body, or entered that body's
  modelled atmosphere, before the date, in `destruction_bodies`,
  `destruction_epochs_mjd_tdb`, `destruction_probabilities` and
  `destruction_probabilities_upper`, the bound a decision reads) is in
  `fit_summary`.
- `nuisance_covariance.parquet` and `.csv`, `tt_minus_ut1_offsets.parquet` and
  `.csv`: the station-bias and TT minus UT1 window covariance and offsets of
  every delivered fit; they have no rows when the fits solved none.
- `residuals.<ext>`: every delivered fit's per-observation rows, each
  tagged with the `object_id` it belongs to. The file carries the whole
  56-column residual surface: the `obs_id` / `object_id` join keys,
  observatory code, epoch and star catalog, the effective residual
  covariance, the full rejection attribution (`rejection_reason`,
  criterion, threshold, effective threshold, information loss), the
  influence diagnostics (`cooks_distance`, `leverage`,
  `fractional_information`), the along/cross-track decomposition, and the
  radar block. All three formats emit the same columns; a non-computable
  number is a literal `NaN` in CSV and `null` in JSON.

An object whose fit fails never removes the others and never disappears:
it gets a typed failure and a `fit_summary` row saying so. The exit code
is the batch's verdict: `0` when every object delivered, `3` when some
did, `4` when none did, so a script can tell a partial run from a clean
one without parsing stderr. A solve that would publish the prior back as a
posterior, a solved axis (a Marsden coefficient, `DT`, `AMRAT`) the
observations carry no information on, is refused by name, the failure
message naming the axis and reporting that its posterior σ did not fall
below the prior σ, rather than returning the prior echo as an estimate.

```sh
empyrean determine observations.psv --out-dir ./out
echo $?    # 3 for the three-object file above: some delivered, some did not
ls out/    # fit_summary.csv  fit_summary.parquet  fitted_orbits.parquet  nuisance_covariance.csv
           # nuisance_covariance.parquet  residuals.parquet  tt_minus_ut1_offsets.csv  tt_minus_ut1_offsets.parquet
```

Every deselected observation carries a typed reason rather than
vanishing: `rejection_reason` is written as a name: `chi_squared`,
`sigma_clip`, `adaptive`, `outside_arc`,
`unsupported_observatory`, `non_finite_chi2`, `missing_jacobian`, and the
rest, alongside the criterion and threshold that produced it, so a
thinned arc can be audited rather than guessed at. Observations are
weighted with the empyrean weighting (the VFCC2017 scheme, Vereš, Farnocchia, Chesley &
Chamberlin 2017) as the paper states it, nightly law for CCD-class rows
included, which is the default and needs no flag. Every row must state its
observation type (ADES `mode`); a row that states none is refused by name,
with its row index, observation id, station and mode.

Hard objects are the point of the batch path. A comet arc a narrower
solve cannot reconcile escalates instead of being cut short, so the
delivered fit spans the whole arc; a co-orbital object of the
2010 TK7 / 2020 XL5 class is recovered by an IOD lane that fires when the
co-orbitality gates pass, rather than falling out of the ordinary
cascade; and radar delay / Doppler rows tighten the same solve the
optical rows constrain.

### Every fit setting, and your own station rules

`determine` reaches every setting the Rust `ODConfig` has. Each option is
optional and means the engine's default when left out (`empyrean determine
--help` states each one); an option that does not apply to the fit asked for,
or a value the engine would read as "use the default" (zero), is refused by
name. The convergence tolerance (`--convergence-tol`) defaults to the engine's
`1e-10`: the statistical `1e-5` of the fit's own sigma, polished to the noise
floor, so that fits begun from different orbits end at the same one, for about
3% more time on average. `--convergence-tol 1e-5` asks for the statistical stop
alone.

Station rules of your own, a sigma, a scope, a scale, a time window or an
error law for one station, go in a CSV file, one rule per row:

```
obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope,scale
274,0.5,0.5,stated_only,1
```

The columns are `obs_code` (required), `sigma_ra_arcsec` and
`sigma_dec_arcsec` (both or neither), `sigma_scope` (`every_row`, the default,
or `stated_only`), `start_mjd` and `end_mjd` with `time_scale` (`utc` or `tdb`),
`scale` (default 1) and `error_law` (`gaussian`, `student_t` or `night_scale`)
with `error_law_nu`. An empty cell leaves the field to the engine, and a
column that is not in the list, or a cell that does not parse, is refused by
name and line. Pass the file with `--station-rules rules.csv`; the rules apply
after the preset's own and give the fit the Rust wrapper gives the same rules.

### Solving for more than the state

`--solve-for` chooses which parameters differential correction recovers,
beyond the 6-element state:

- `state-only`: the 6-element Cartesian state.
- `non-grav`: state + Marsden A1/A2/A3 radial/transverse/normal coefficients.
- `dt`: state + Marsden + the cometary outgassing **time delay DT** (days).
- `amrat`: state + **SRP area-to-mass ratio AMRAT** (m²/kg).
- `non-grav-amrat`: state + Marsden + AMRAT.
- `auto` (default): state-only, escalating to non-grav automatically on a poor fit.

`--thrust-segments <N>` asks for the leading `N` impulsive **thrust Δv
segments** (0 = none, at most 3, the engine's maximum) to be solved. It needs
the burn record, `--thrust-arcs FILE` (the file `propagate` reads: the arcs,
the start values in `dv_corrections` and their `dv_frame`), and
`--thrust-variance V`, the prior on each component of each burn in
(au/day)². Without the file or the variance the command is refused with a text
that says which is missing. Each solved segment is a 3-vector in the file's
`dv_frame`; its burn window must be bracketed by observations, or empyrean
refuses the fit rather than letting the state quietly absorb the maneuver. An
over-budget `N` is **refused**, not clamped: silently fitting three of four
requested burns would marginalize the fourth without a word. The file belongs
to one object: observations of more than one are refused by name. `determine`
runs a seed solve without the burns, attaches the record and the prior to it
and refines; `refine` takes the same options on one orbit.

`--thrust-output FILE` writes the solved record (the arcs and the solved
corrections, in the frame the file stated), in the format `--thrust-arcs`
reads, so `propagate --thrust-arcs FILE` flies the fitted orbit with its burn.
A fit that solved a burn and was given no `--thrust-output` prints one line
saying the record was not written. A fitted orbit's burn covariance rides its
packed joint in `fitted_orbits.parquet` / `.json`.

```bash
empyrean determine craft.psv --thrust-arcs burns.json --thrust-segments 1 \
    --thrust-variance 1e-10 --thrust-output solved_burns.json --out-dir ./out
```

Underneath, each axis carries a *disposition* rather than a flag: solved,
fixed, or **considered**: not estimated, but its prior uncertainty still
reaching the posterior through its measurement partials. This CLI opens an
axis or leaves it out, so it only ever produces solved or fixed; there is no
flag for considered, because it is a distinct modelling statement rather than
a shade of "off" and wants its own surface rather than an overloading of
`--solve-for`. An axis you did not request is marginalized out and changes no
number.

DT and AMRAT are refine-path axes: each is opened only when a prior
variance is supplied for it (`--dt-variance` / `--amrat-variance`).
`determine` runs a seed solve, attaches the prior to the fitted orbit,
then refines, so `--solve-for dt` / `amrat` require their prior flags,
and a requested axis with no prior errors loudly rather than handing back
a zeroed column. Thrust segments (`--thrust-segments`) are opened by
`--thrust-variance`, the prior on each Δv component; their burn windows must
also be bracketed by observations. Every solved axis is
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

The `amrat` solve needs an object whose arc carries the radiation-pressure
signal. The fit of an arc that does not is refused: Apophis's optical arc gives
a non-physical area-to-mass ratio, no orbit is delivered and the exit code is 4.

After the per-object table, each delivered object gets a readback of
exactly the wide axes it recovered, under its own designation. A line for
a scalar axis appears only when that axis was actually solved, so a missing
line reads as "not recovered", never a zero. Thrust segments, when a fit
carries them, are indexed by **declared** burn, so every declared segment
gets a line and an unsolved one says `not solved` rather than printing
zeros: a zero there would read as a fitted correction of exactly zero, which
is a result the fit never produced. The `--solve-for dt` command above, run on Apophis's optical arc with
`--no-refresh`, prints:

```text
Loading context (strict offline, no downloads)...
Loaded context (0.1s)
Read 1587 observation(s) from observations.psv
Running orbit determination...
  Pass 1 (seed): state + non-grav
  Pass 2 (seeded fit): opening the requested column(s) for 1 object(s)
OD complete (5.2s): 1 of 1 object(s) delivered

  Object           Converged  Iter  RMS_RA" RMS_Dec"    Obs    Sel     Fit  Extrap
  ------------------------------------------------------------------------------------
  99942                  yes    10     0.47     0.46   1587   1581     yes     yes
  note: 99942: optical rows not debiased: catalogue_unknown 87, catalogue_not_debiased_by_jpl 24, reference_catalogue 583
  99942: weights empyrean (sigma policy floor), nightly layer vfcc2017 law, gap 0.5 d, ccd_rows, rejection adaptive, 6 pass(es)

  99942:
    Solved covariance width: 10
    Geodesic correction declined 30 time(s); last: not_stalled
    Non-grav time delay  ΔDT = -0.0586 d
  ./out/fitted_orbits.parquet (1 rows)
  ./out/fit_summary.parquet + fit_summary.csv (1 rows)
  nuisance_covariance.parquet + csv (0 rows), tt_minus_ut1_offsets.parquet + csv (0 rows)
  ./out/residuals.parquet (1587 rows)

  Output: ./out/
```

### Tagged solved covariance

A wide fit carries a **tagged solved covariance**: the fitted-parameter
identities travel with the matrix, so you read a parameter's variance by
its slot (DT, AMRAT, or a thrust component) rather than guessing at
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

The fit climbs a model ladder: **H-only → HG12 → HG1G2** (Muinonen et al.
2010), admitting the richest model the arc's phase-angle coverage
supports, and reports the model it actually fit alongside an honest 1σ on
H:

```sh
empyrean determine observations.psv --photometry --out-dir ./out
```

`--photometry-model` pins the model instead of climbing: `auto` (the
default), `h-only`, `hg`, `hg12` or `hg1g2`. It needs `--photometry`.

On Apophis's optical arc it prints, under the object's table row:

```text
  99942:
    Geodesic correction declined 24 time(s); last: not_stalled
    Photometry: H = 18.409 ± 0.212  G12 = 0.892  (model HG12, chi2_r 1.83)
```

Each magnitude is converted to Johnson V before the fit with the MPC
Magnitude Bands table. `--band-conversion CODE=OFFSET:SIGMA` (repeatable)
supplies entries the table does not carry: the LSST `Lu Lg Lr Li Lz Ly`
carry no MPC conversion and are refused by name until supplied. It
requires `--photometry`:

```sh
empyrean determine observations.psv --photometry --band-conversion Lu=-1.41:0.30 --out-dir ./out
```

## Runtime requirement

The `empyrean` binary loads `libempyrean.{dylib,so}` at run time,
which is distributed separately as a binary release on
[GitHub](https://github.com/Empyrean-Dynamics/empyrean/releases) and
inside the published Python wheel. The library is looked up in this order: the
`EMPYREAN_LIB` environment variable; a `libempyrean.*` next to the binary; an
absolute `EMPYREAN_DATA_DIR` (the directory itself, then a `lib/` directory beside it);
then the location recorded when the binary was built (an `EMPYREAN_LIB_DIR`
override, a sibling `../target/release` build, or a checksum-pinned prebuilt
downloaded from the GitHub release, in that order). No system library path
setup is needed.

"Matching" above means the same release: the loader reads the engine's
ABI version when it opens the library and refuses, naming both numbers
and the resolved path, if it differs from the one this binary was built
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

Copyright © 2024-2027 Joachim Moeyens. All rights reserved.
