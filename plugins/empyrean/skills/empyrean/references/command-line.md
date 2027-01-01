<!-- generated from empyrean-py/docs/cookbook/command-line.md by agentdocs.py; do not edit -->

# Command line

The `empyrean` command runs the same engine as the Python and Rust calls, and
a command and the same call give the same rows, the same column names, the
same warnings and the same refusals. Every table is written to `--out-dir` as
Parquet, JSON or CSV (`--format`). An option the chosen method does not use is
refused by name, and a mistake in a file prints one line that names the
option, the file, the row and the column, then exits non-zero.

Every example below runs as written, in order, from one folder. The first
fits Apophis from the optical arc the repository ships; the rest start from
the orbit that fit wrote.

```sh
empyrean determine empyrean-py/tests/fixtures/99942_apophis_multiapp.psv --out-dir fit
```

The fit leaves `fit/fitted_orbits.parquet`, which every command that takes
`--input` reads, a `fit_summary` and the `residuals`.

## propagate

`--uncertainty-method` takes `first-order` (the default), `second-order`,
`sigma-point`, `monte-carlo`, `gaussian-mixture` and `auto`. `auto` climbs a
row whose expansion cannot be trusted to Monte Carlo, from 1,000 up to 16,000
members, which can take hundreds or thousands of times longer than first
order; any other method keeps the cost fixed. `--samples` and `--seed` belong
to `monte-carlo` alone: with any other method they are refused. `--epsilon`
sets the integrator tolerance, and `--exclude-perturber BODY`, repeatable,
leaves a body out of the force model.

```sh
empyrean propagate --input fit/fitted_orbits.parquet --epoch 62300 --scale tdb \
    --uncertainty-method monte-carlo --samples 200 --seed 7 --out-dir mc
empyrean propagate --input fit/fitted_orbits.parquet --epoch 62300 --scale tdb \
    --uncertainty-method gaussian-mixture --out-dir gm
```

`--dense-output` keeps the states the integrator took through every close
approach and writes them, with their covariance, to `encounters.<format>`.
`--dense-output-cadence-days` sets the spacing and `--dense-origin` is
`bodycentric` (the default) or `barycentric`. The file is written only
with `--dense-output`; an empty one means no close approach had any points.

```sh
empyrean propagate --input fit/fitted_orbits.parquet --epoch 62300 --scale tdb \
    --dense-output --dense-output-cadence-days 0.0416667 --dense-origin barycentric \
    --out-dir dense
```

## ephemeris

`ephemeris` takes the same method, tolerance and perturber options, and the
method names how the sky covariance is formed.

```sh
empyrean ephemeris --input fit/fitted_orbits.parquet --observers 500 --epoch 62300 \
    --scale tdb --epsilon 1e-9 --exclude-perturber jupiter --out-dir eph
```

An SB441-N16 body (1 Ceres, 4 Vesta) is its own perturber at the standard
tier; `--exclude-perturber asteroid_1` integrates the orbit you give it.

## Extra kernels

`--spk FILE`, repeatable, loads an SPK kernel on top of the registered set, on
every command that computes. A spacecraft observatory code needs its kernel:

```sh
empyrean ephemeris --input fit/fitted_orbits.parquet --observers 274 --epoch 60500 \
    --scale tdb --spk "$EMPYREAN_DATA_DIR/jwst_rec.bsp" --out-dir jwst
```

A path that is not there, a file that is not an SPK, and an SPK with no body
empyrean can place are each refused by name before the engine loads. A run
with `--spk` runs in its own process: a running daemon loaded its kernels once.

## determine

`--photometry-model` picks the phase function of the photometric fit: `auto`,
`h-only`, `hg`, `hg12` or `hg1g2`. It needs `--photometry`.

```sh
empyrean determine empyrean-py/tests/fixtures/99942_apophis_multiapp.psv \
    --photometry --photometry-model hg1g2 --out-dir fit_hg1g2
```

## refine

`refine` takes a fit or orbit file and the observations, refines each orbit
with its own covariance as the prior, and writes the files `determine` writes,
under the fit options `determine` takes. An orbit is refined against the
observations that carry its object id; an orbit none of them names is a failed
row, named, and the others are still refined. An orbit without a covariance is
refused by name. A default `refine` solves the state only, so a fit that also
solved A1, A2 and A3 is refused until you add `--solve-for non-grav`. The
command always runs in its own process.

```sh
empyrean refine fit/fitted_orbits.parquet \
    empyrean-py/tests/fixtures/99942_apophis_multiapp.psv --out-dir refined
```

`determine` and `refine` fit a burn of one object with `--thrust-arcs FILE` (the
file `propagate` reads), `--thrust-segments N` (the burns to solve) and
`--thrust-variance V` (the prior on each burn component, (au/day)^2).
`--thrust-output FILE` writes the solved record in the same format, which
`propagate --thrust-arcs` flies. Observations of more than one object are
refused by name.

## impacts and b-planes

`impacts` and `b-planes` fly an orbit file to `--end-epoch` and write the table
the Python calls `compute_impact_probabilities` and `compute_b_planes` return,
one row per method, orbit and body. `--uncertainty-method` takes several
methods, comma separated, and each row names the method that made it; row
counts are not comparable across methods. `--body` keeps the bodies it names
(`Earth`, `Moon`, `asteroid_99942`), and `--samples` and `--seed` belong to
`monte-carlo` alone. A warning is printed with the method that raised it and
written to `warnings.json` with a `raised_by_method` field. Under
`--uncertainty-method auto` both commands also print what `Auto` decided and
write `auto.json`, the file `propagate` writes: `decisions`, `windows` and
`row_bases`, one record per orbit for each `auto` method, each carrying
`method` (and no `row_index`, since there is no states file); under any other
method the lists are empty. `impacts` refuses a file that holds an orbit
declaring no covariance, naming it by its `orbit_id`, and writes no table;
`b-planes` still writes that orbit's nominal plane. Both commands refuse a
close approach or an impact the run formed no record for, naming each by its
`orbit_id`, body, epoch and event; they write no table. Neither takes `--epsilon`: they fly the
engine's own tolerance, `1e-9`, not the `1e-7` an unset `--epsilon` means in
`propagate`. Both commands always run in their own process.

```sh
empyrean impacts --input fit/fitted_orbits.parquet --end-epoch 62300 --scale tdb \
    --uncertainty-method first-order,second-order --out-dir impacts
empyrean b-planes --input fit/fitted_orbits.parquet --end-epoch 62300 --scale tdb \
    --uncertainty-method first-order,second-order --body Earth --out-dir bplanes
```

## visibility

`visibility` surveys when each orbit of a file is observable from a set of
sites, and writes the tables `compute_visibility` returns, each under the name
of its Python class: `visibility_points` (one row per orbit, site and grid
epoch, with the four gates and the Moon), `visibility_windows`, `nights`,
`visibility_anchors` (a chosen epoch of each night, with its circumstances and
the sky covariance as `joint.*` columns) and `observatory_summary`. The window
is `--start` and `--end` in `--scale`, stepped every `--step-minutes`, and every
epoch comes back in that scale. `--force-model`, `--epsilon`,
`--uncertainty-method` (with `--samples` and `--seed` for `monte-carlo`),
`--assess-expansion-validity` and `--num-threads` are the settings of
`PlanningConfig`; a setting left out is the library's own default.

The sites file is a JSON list. Each site has the fields of
`empyrean.ObservatoryConfig`: `obs_code`, `sigma_arcsec` (`[RA*cos(dec), Dec]`),
`max_apparent_mag` and `min_elongation_deg`, and optionally
`min_elevation_deg`, `max_sun_altitude_deg`, the four twilight thresholds
(`sunset_sun_altitude_deg`, `civil_twilight_sun_altitude_deg`,
`nautical_twilight_sun_altitude_deg`, `astronomical_twilight_sun_altitude_deg`,
all four or none) and `explicit_anchor_utc`, a UTC MJD. An unknown, missing or
out-of-range field is refused with the site and the field. The command always
runs in its own process.

An orbit with no absolute magnitude has no apparent magnitude, so the
magnitude gate is false in every row and nothing is observable; the orbit file
must carry `h_mag` and `slope1`. The example writes one orbit that does.

```sh
cat > apophis.json <<'EOF'
[
  {"orbit_id": "apophis", "epoch_mjd_tdb": 61000.0, "representation": "cartesian",
   "frame": "ecliptic_j2000", "origin": 10,
   "elements": [-0.07852649149069046, -0.8197480519020646, 0.04189395153233909,
                0.01987510249688846, 0.001322088445361402, 0.0003994960444223522],
   "phot_system": 0, "h_mag": 19.7, "slope1": 0.15}
]
EOF
cat > sites.json <<'EOF'
[
  {"obs_code": "F51", "sigma_arcsec": [0.2, 0.2], "max_apparent_mag": 24.0,
   "min_elongation_deg": 60.0, "min_elevation_deg": 20.0},
  {"obs_code": "I41", "sigma_arcsec": [0.5, 0.5], "max_apparent_mag": 21.0,
   "min_elongation_deg": 45.0, "max_sun_altitude_deg": -12.0}
]
EOF
empyrean visibility --input apophis.json --sites sites.json \
    --start 62200 --end 62210 --scale utc --step-minutes 10 --out-dir visibility
```

## plan

`plan` asks how much each candidate observation would tighten an orbit, before
it is taken. It reads an orbit file whose orbits carry covariances (the
`fitted_orbits` a fit writes) and a CSV of candidates, and runs the library's
`evaluate_plan` once per orbit. It writes every table and record of the
result under the names of the Python result: `plan_metrics` (the prior and the
posterior), `plan_candidates`, `plan_ephemeris`, `plan_survival` (one row per
encounter that may have destroyed the object), `plan_escalation_triggers`,
`plan_branch_gains`, `plan_planning_warnings` and `plan_products`, each with an
`orbit_id` column, a `plan.json` with the scalars and the nested statements of
each plan, and `warnings.json`. A file of several orbits gives one plan each,
every row labelled by its orbit id; an orbit with no covariance is refused by
name and nothing is written. A table with no rows is written with its columns:
a file means the part was computed, and no rows means none were found.

The candidate file has one row per observation and the columns `kind`
(`optical` or `radar`), `epoch_mjd`, `scale` (`utc` or `tdb`), `station`,
`sigma_ra_arcsec`, `sigma_dec_arcsec`, `receive_station`, `mode` (`delay`,
`doppler` or `both`), `bandwidth_hz`, `freq_resolution_hz` and `snr`. An
optical row gives the station (an observatory code) and the two sigmas; a
radar row gives the transmit `station` (`goldstone_dss14`, `green_bank` or
`arecibo`), the `receive_station`, the `mode`, the waveform numbers the mode
uses (`bandwidth_hz` for delay, `freq_resolution_hz` for doppler) and the
`snr`. A column the row's kind does not use must be empty. A file may leave out
the columns no row uses. A missing required value, a value out of range and an
unknown column are each refused with the line, the row and the column. The
`catalog` and `program` columns the interface lists wait for the engine and
are refused by name. `--force-model`, `--epsilon`, `--uncertainty-method`
(with `--samples` and `--seed` for `monte-carlo`) and
`--assess-expansion-validity` are the settings of `PlanningConfig`; one left
out is the library's own default. The command always runs in its own process.

```sh
cat > plan.csv <<'EOF'
kind,epoch_mjd,scale,station,sigma_ra_arcsec,sigma_dec_arcsec
optical,61100.25,utc,F51,0.2,0.2
optical,61102.25,utc,F51,0.2,0.2
optical,61104.25,utc,703,0.5,0.5
EOF
empyrean plan --input fit/fitted_orbits.parquet --observations plan.csv --out-dir plan
```

## The daemon

`empyrean serve` keeps the kernels loaded, and `propagate` and `ephemeris`
use it when it is up. Every option above goes through it with the same result,
except `--spk`, which always runs in its own process: the daemon loaded its
kernels once. A `determine` run with any fit option, `--photometry-model`
among them, also runs in its own process.
