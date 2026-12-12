# Changelog

Notable changes to the empyrean distribution — the `empyrean`, `empyrean-sys`,
`empyrean-c`, and `empyrean-cli` crates and the `empyrean` Python package. This
project adheres to [Semantic Versioning](https://semver.org).

## [Unreleased]

Findability of the documentation and the crates, no change to any engine or
API. The docs site gives every page a canonical URL on
docs.empyrean-dynamics.com, a meta description and Open Graph tags, and
publishes `sitemap.xml`; the `*.pages.dev` hosts answer `X-Robots-Tag:
noindex`. `llms.txt` states the Rust and CLI install lines as well as pip, and
the agent skill and `llms.txt` point at the `release` branch the plugin is
served from. Page titles, the generated skill, `llms.txt` and `llms-full.txt`
carry no em dashes. The `empyrean`, `empyrean-cli` and `empyrean-sys` READMEs
(the crates.io and docs.rs pages) and the root README link the documentation,
the plain-text index, the validation report and the scenarios; the three
published crates' keywords now include `asteroid` and `orbit`, and their
category is `aerospace::simulation` in place of `aerospace::space-protocols`.
`context7.json` follows the `release` branch, and the release preparation check
verifies that its `previousVersions` lists the previous final release. A pull
request now builds the docs site and runs the agent-docs tests. The skill and the
Context7 rules no longer say which force terms matter "beyond a few days",
a claim no measurement backed; they state what the standard model includes. The `npx skills add` line in
the README and the agents page installs from the `release` branch, so the
installed skill documents the released version. The data-setup page, the skill
and the Context7 rules said the first `empyrean.initialize()` downloads one
file of about 30 MB; it downloads two (a 13 MB Moon-orientation kernel and a
10 MB archive that unpacks to the 37 MB debiasing table), and they now say so. The
PyPI README gave the two sizes in MiB under an MB heading and now agrees.
Generated API pages carry a description of their own object (its name and
the first sentence of its docstring, as plain text) instead of repeating the
project's on every page; source listings, the general index, constants and
type aliases carry none.

The coding-agent plugin is ready for the plugin directory, which reads the
`plugins/empyrean` folder on the `release` branch and refuses scripts and data
files from most publishers. The plugin's eval suite moves out of the folder
to `plugins/empyrean-evals/`, with a `run.sh` that assembles the plugin and
the suite in a temporary folder for `claude plugin eval`. The plugin gains
its listing icon (`.claude-plugin/icon.png`, the Empyrean Dynamics orbit
mark) and a one-step install line in its README, and a test holds the folder
to the directory's file rules. Context7 drops any rule longer than 255
characters, and it had dropped the three longest in `context7.json`: the
validation-record rule, the first-call download rule and the rule to check
an impact probability against JPL Horizons. The rules are now split into
shorter ones with the same content, and a test holds them to Context7's
limits.

## [0.11.0] - 2026-12-02

The 0.11.0 final. Identical in content to 0.11.0-rc.1, with no code change
since, and the release of record for everything the two candidates below
carried. It is built from the same engines (empyrean-core 0.11.1, villeneuve
1.26.5, scott 1.19.5). Relative to 0.10.0, one generation:

**The C ABI is 1100 and a 0.10.0 consumer is refused at the handshake**
(recompile against the new header; the rc.0 entry lists every signature and
layout change). An orbit's uncertainty is one packed joint over its state and
every solved parameter: the same object on input and output, on the
propagation, ephemeris, radar, mixture, impact and orbit-determination paths,
in Parquet and JSON and across the C boundary, and `transform_orbits` carries
the whole joint through a change of representation, frame or origin. Every
uncertainty method (first order, second order, sigma point, Monte Carlo and
Gaussian mixture) propagates at every solved-parameter width from 6 to 17,
with `Auto` escalating on measured curvature and every explicit method pure.
Orbit determination and planning take the same method setting, and a method
with no honest implementation on a path is refused by name, never substituted:
a fit's covariance is first order, and a fit asked for any other method
refuses. Every input orbit is reported as delivered or failed by name, and a
withheld covariance carries its reason. The observation-weighting contract is
enforced: a per-station noise model with a Student-t error law, a blunder
gate, the caller's layers ahead of the preset's, every residual recording the
sigma it was fitted at, and named refusals for an invalid weight, an
observatory code the registry cannot resolve and a solved axis the
observations leave unconstrained. `compute_visibility` delivers the night
product: per observatory and local night, the twilight epochs, the local solar
midnight, the observable intervals and an anchor with its circumstances.
Impact probability integrates over the disc on every rung. Survey-band
magnitudes convert to V through a table the caller owns. Every time the
distribution returns carries its scale, and results come back in the scale the
caller supplied (new at rc.1). The engines are named by release in every
version report, and the repository ships a coding-agent skill with
agent-readable documentation. The third-order uncertainty method and every
`encounter_timescale_divisor` surface are retired.

The 0.10.0 known issue is fixed: the second-order covariance closure uses the
correct Isserlis coefficient, so every delivered second-order covariance
shrinks its quadratic term by a factor of two.

The validation report for this release, run on its published artifacts with
the engine facade as the reference, is published at
https://validation.empyrean-dynamics.com/releases/v0.11.0/validation_report.html
once the run that follows the release completes.

### Known issues

These defects are known in 0.11.0 and are fixed in 0.12.0:

- `empyrean propagate` cannot write an orbit that carries a covariance.
  `--format parquet` and `--format csv` refuse it by name and the command
  exits 1 without writing its states, events or status; `--format json` writes
  the input epoch's covariance beside the propagated state. A running
  `empyrean serve` knows four of the six uncertainty method names.
- Python `PropagationResult.states` carries only the state block of each row's
  joint, so an orbit with solved parameters comes back six wide.
- `transform_orbits` returns positional ids (`orbit_0`, `orbit_1`, and so on)
  in place of each orbit's own `orbit_id` and `object_id`.
- Impact latitude and longitude are wrong: the impact point is rotated twice
  and the J2000 z axis is used as the pole.
- A fit that the observations cannot determine can be delivered as an orbit
  instead of being refused.
- A fit that combines optical and radar observations and solves for parameters
  beyond the orbital state publishes the optical-only covariance, which is far
  too wide; the fitted orbit, residuals and fit statistics are correct.
- One-way light time carries an error that moves near-Earth optical
  ephemerides by up to about 2 mas.
- A Monte Carlo member or sigma-point node that strikes a body flies on
  through it instead of stopping at its first contact with the surface.
- Where an input covariance's mean differs from its nominal state, the
  sampled and second-order transforms are taken about the nominal, not the
  mean.
- A propagation that carries a covariance follows a slightly different step
  sequence from the plain propagation of the same orbit, so the two nominal
  trajectories differ at the level of the integrator's error.
- `empyrean.initialize()` and `empyrean.download_data()`, called without a
  data directory while the B612 data packages are installed, replace every
  symbolic link in the data directory that carries the name of a kernel those
  packages supply, including a link to a file you made yourself; a real file
  is kept.
- The MPC 80-column reader fails on the two-line records of a space-based
  observation, so the MPC's own 80-column output for an object observed from a
  spacecraft does not load (Apophis's stops with `bad Dec degrees`).
- Some examples in the coding-agent skill's reference pages do not run as
  written: a page may use a name it does not define or read a file the
  repository does not ship.
- A radar prediction for an orbit that carries no covariance but has
  non-gravitational, radiation-pressure or thrust parameters, asked for
  first-order derivatives, carries all-zero covariances tagged linear instead
  of none.
- `determine` with an initial orbit can stop with an internal error when the
  seed is not in ICRF about the solar-system barycentre: on some observation
  sets a seed in another frame or about another origin is not converted and
  the call panics (`RuntimeError` in Python, code -99 at the C boundary). A
  seed handed in ICRF about the barycentre is unaffected.

Two more are known and are still open:

- An orbit fit that combines optical and radar observations can stop without
  declaring convergence although it has reached its solution, and whether it
  does can turn on a change of tens of metres in one observatory's
  coordinates. The combined fit of Apophis does so with some observatory
  tables; its optical-only fit is unaffected.
- `determine` without an initial orbit fails when
  `ODConfig.output_representation` asks for Keplerian or cometary output
  (`OD result orbit is not in Cartesian representation`); only the default
  Cartesian output delivers an orbit.

## [0.11.0-rc.1] - 2026-10-27

**Coding agents.** The repository ships an `empyrean` skill
(`plugins/empyrean/skills/empyrean/`, Agent Skills format) that tells a coding agent when
and how to use empyrean instead of writing a propagator; it installs in
Claude Code through the repository's plugin marketplace
(`claude plugin marketplace add Empyrean-Dynamics/empyrean`) and in other
agents through `npx skills add Empyrean-Dynamics/empyrean`. Its generated
region is rebuilt from the documentation at every docs build and the
Python test suite fails when it is stale. The docs site gains `llms.txt`,
`llms-full.txt`, a plain-Markdown copy of every page, a `404.html`
(unknown paths previously returned the quickstart page with HTTP 200), a
page on using empyrean with coding agents, and a validation link that
points at the report rather than the bucket listing. `context7.json` and
`AGENTS.md` are added at the repository root; the Python package declares
its documentation, source, changelog, issue, validation and scenario URLs;
`empyrean --help` names the docs, the validation report and the scenarios.
The plugin is served from the `release` branch, which the release workflow
fast-forwards once a final tag has been published to PyPI and crates.io,
so the installed skill documents the version `pip install empyrean`
installs; the plugin folder gains the README that Anthropic's plugin
directory shows as the listing.

**Time scales.** Every time the distribution returns now carries its
scale as data, and results come back in the scale the caller supplied.
In Python every time-bearing column is an `Epochs` sub-table (`mjd` plus
a table-level `scale`): a table's primary time column is `epochs` and any
other is `<role>_epochs` (`start_epochs`, `ca_epochs`, `perihelion_epochs`
and so on); one table carries one scale, and a mismatch is refused by
name. The Rust wrapper returns `Epoch` values in the request scale.
Requested instants are echoed as the caller's own values; instants the
engine found (close approaches, impacts, events, rise and set, twilight,
the trust-gate event) are converted from TDB once, at the FFI boundary.
Orbit-determination results follow the observations, so residuals, the
fitted orbit's epoch and the trust-gate event come back in UTC.

Inputs follow the same rule with identical names in Rust, Python and the
CLI. Python: `CometaryCoordinates.tp` becomes the `perihelion_epochs`
sub-table; `ThrustArc(start_mjd, end_mjd, scale)`; `compute_visibility`
takes `start` and `end` as `Epochs`; `PlannedObservation.epoch`,
`explicit_anchor_utc`, `OutputEpoch.epoch`, the weighting layer's
`start_epoch` and `end_epoch`, `query_horizons_vectors(epoch)`,
`TaggedCovariance.epoch` and `TrustGateEvent.epoch` are `Epochs`;
`Epochs.empty` takes a scale. Rust: `MixtureChain.ca_epochs: Vec<Epoch>`
replaces `ca_epochs_mjd_tdb`; `OutputEpoch::Epoch(Epoch)`;
`WeightingLayer` `start_epoch` and `end_epoch` are `Option<Epoch>`;
`query_horizons` and `query_horizons_vectors` take `Epoch` values. CLI:
an MJD argument requires `--scale {utc,tdb}`; JSON thrust arcs carry
`start_mjd`, `end_mjd` and `scale`; `query horizons-vectors` takes
`--epoch` with `--scale`. The C ABI gains the constants
`EMPYREAN_TIME_SCALE_UTC` and `EMPYREAN_TIME_SCALE_TDB` and is otherwise
unchanged. File and stdout outputs are still written in TDB with
`epoch_mjd_tdb` columns, and the error-location diagnostic keeps its
TDB-named epoch.

**Engines.** The C ABI binds empyrean-core 0.11.1, which pins villeneuve
1.26.5 and scott 1.19.5. The engines now stamp their version from the
manifest inside a pinned checkout, so `empyrean_versions`,
`empyrean_version_string`, the Python `versions()` and the CLI `version`
command name the engine releases instead of a `-dev` suffix, and scott
rescues a damping-exhausted orbit solve with the
undamped Gauss-Newton step when one exact evaluation confirms the
predicted reduction, so a fit that used to end as a stable stall now
latches a convergence criterion. villeneuve fixes the `auto`
uncertainty method on an arc that crosses a capture: an epoch that
resolves to the linear rung publishes the first-order state and
covariance bit for bit, no re-propagation window opens where the ladder
cannot read one, and a capture covered only by the linear rung is
reported among the propagation warnings. Fits that never stall are
untouched and no result in this distribution's suites moves.

## [0.11.0-rc.0] — 2026-10-18

**Validation.** On this candidate the orbit-determination family (354
optical fits and 5 radar fits over the suite's catalogue) reproduces the
0.11.0 run C record bit-for-bit through the core reference, the Rust
wrapper, Python, C and CLI channels; the zero-seeded non-gravitational
cells now deliver finite estimates with σ below the prior.

**Release note.** `EmpyreanEventConfig` grew 40 → 56 bytes by value,
shifting every field after `events` in `EmpyreanPropagationConfig`
(296 → 312) and `EmpyreanEphemerisConfig` (320 → 336); this is a layout
break, and it ships under `EMPYREAN_ABI_VERSION` 1100, the 0.11.0 cycle.

The shifted offsets, for a consumer re-deriving a hand-mirrored struct:
`diagnostics` 160→176, `num_threads` 200→216, `advanced` 208→224,
`ephemeris_overlap_policy` 288→304, and `compute_diagnostics` 312→328.
Re-derive the whole layout rather than appending to it — writing
`num_threads` at its old offset now lands inside `diagnostics`, silently.
Recompiling against the current header is the fix; a 0.10.0 caller and a
library from this cycle refuse each other at load by the version handshake.

`EmpyreanPhotometryConfig` grows 32 → 48 bytes by value, carrying the
`band_conversions` pointer and its `band_conversions_len` (the two new
fields of the band-to-V table below). The config that embeds it,
`EmpyreanODConfig`, shifts with it (536 → 552) — the same layout break,
under the same `EMPYREAN_ABI_VERSION` 1100, so a hand-mirrored
`EmpyreanODConfig` must re-derive its tail rather than assume the embedded
photometry block kept its size.

`EmpyreanErrorLocation` and its two accessors are additive by contrast —
they take nothing away from any existing layout.

### Added

- **A failed batch names the orbit it failed on.** Every batch entry
  point takes N orbits × M epochs and fails as a whole; a failure that
  belongs to one orbit now carries that orbit's index in the batch, its
  `orbit_id`, and the epoch. A downstream caller was re-running 4096-state
  chunks one state at a time purely to find the bad member.
  - Rust: `Error::orbit_index()`, `Error::orbit_id()`,
    `Error::epoch_mjd_tdb()` (and the matching public fields).
    `Display` renders the position after the message.
  - C: `EmpyreanErrorLocation` plus `empyrean_error_location()` /
    `empyrean_error_location_free()`, the positional companion to
    `empyrean_last_error()` — the same shape as the existing
    `empyrean_missing_data_files()` pair, thread-local and cleared by the
    next error on the thread.
  - Python: `orbit_index` / `orbit_id` / `epoch_mjd_tdb` attributes, set
    unconditionally (`None` included) on every exception raised from a
    wrapper failure, so a caller reads them without `getattr`.
  - CLI: the offending row is printed as its own context line by
    `propagate`, `ephemeris` and `determine`, the way the strict-offline
    absent-file list already was.

  Nothing is inferred from the message text. A field is filled only when
  the boundary or the engine supplied that value, so absent means *not
  known*, never *not applicable* — and a failure belonging to no single
  orbit reports no position rather than defaulting to row 0. Populated
  today by every failure raised while marshaling the caller's orbit array,
  by the retained-result accessors (which are addressed by index), and by
  every engine propagation failure that names an orbit — which on the
  BuiltSystem path is 15 of the engine's error variants, because that path
  receives the engine's typed error rather than a rendered string.

- `PropagationResult::into_states()` — takes the propagated states and
  releases the retained engine result immediately, instead of at the end
  of the caller's scope. The retained result is what backs the lazy
  tagged-covariance / mixture / joint accessors, and it is the larger half
  of a `PropagationResult` by an order of magnitude: measured at ≈ 64 kB
  per (orbit, epoch) against ≈ 4 kB for the states themselves
  (`empyrean/examples/retained_bytes.rs`). Consuming `self` is what makes
  it safe — the lazy accessors take `&self`, so the type system proves
  none can be called afterwards, and no config flag is involved.

- **The band-to-V conversion table rides the photometry config, and it is
  the caller's.** Survey-band magnitudes convert to V through a per-code
  table carried at every layer: `PhotometryConfig.band_conversions`
  (`BandConversions`) in the Rust wrapper, `EmpyreanBandConversion { code,
  offset_to_v, sigma }` rows with `band_conversions` / `band_conversions_len`
  in C, `PhotometryConfig(band_conversions={"Lu": (-1.41, 0.30)})` in
  Python, and the repeatable `--band-conversion CODE=OFFSET:SIGMA` on the
  CLI's `determine`. The default is the MPC Magnitude Bands table; a
  supplied entry replaces a code the table already carries or adds one it
  does not, and each converted band reports the offset it applied. The LSST
  codes carry no adopted conversion and are refused by name until supplied —
  their magnitudes stay out of the photometric fit, with a report, and the
  astrometry is unaffected — and the comet magnitude flags `T` / `N` are
  always refused.

- **A solved axis the observations leave unconstrained is refused by name.**
  Orbit determination gains OD error code 53 —
  `EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED` in C,
  `ODError::SolvedAxisUnconstrained` in the Rust wrapper — riding the
  existing error string through the Python `DetermineFailure` and the CLI
  failure output. A fit whose observations carry no information on a solved
  parameter axis is now refused, with a message naming the axis and both σ,
  rather than returning the prior back as a posterior.

### Changed

- **BREAKING (Rust wrapper)** — `PropagatedState::stt` is now
  `Option<Box<[[[f64; 6]; 6]; 6]>>`. The 1728-byte state transition tensor
  was inline, so every propagated state carried it whether or not the
  request asked for second order: `PropagatedState` was **2616 bytes** and
  is now **888**. Reads are unchanged at the use site (`Option` deref
  keeps `stt[k][a][b]` working); a binding that names the inline type needs
  a `.map(|t| *t)`. The C ABI is untouched — `EmpyreanPropagatedState`
  still carries the tensor inline at its 2576-byte layout, and the Python
  side reads through the same Arrow arrays it always did.

- Non-finite input is refused at the C boundary, by the row it belongs to.
  A NaN or infinite epoch, element, declared covariance entry or declared
  non-grav border on any orbit of a propagation batch now fails with
  invalid-argument naming that orbit's index and id, instead of
  integrating into a NaN trajectory and surfacing from deep inside the
  engine as prose with no index in it.

- The observation-sensitivity `hessian` payload on the C ABI (and every
  channel above it) is now the tensor COMPOSED to the same input axis as
  the `jacobian` beside it — the orbit-epoch state — so the pair is one
  second-order expansion. Earlier releases published the LOCAL topocentric
  second derivative under the same field, a different input domain; a
  consumer that contracted the two together read the wrong quantity. The
  tensor is populated on `SECOND_ORDER` rows of orbits declaring a state
  covariance and no solved force-model parameters (`n_params == 6`), and
  is null elsewhere — the `6 * n_params²` length contract is unchanged.
- Ephemeris generation for a body that is also one of its own perturbers
  (any of the sixteen SB441-N16 asteroids at Standard tier) now SUCCEEDS
  under the default `SUBSTITUTE_SPK` overlap policy, where it previously
  failed outright for want of a dense trajectory. The rows are served off
  the body's own SPK — the authoritative solution for that body, but not a
  propagation of the caller's initial condition — and the substitution is
  reported on the result's warnings channel, naming the body and saying
  whether a declared covariance was dropped. Those rows carry no sky
  covariance, because a covariance describes the initial condition the
  substitution discards. `EXCLUDE_AND_INTEGRATE` is unchanged and remains
  the way to propagate the supplied state (and its covariance); it now
  reports its exclusion on the same channel. Radar generation still
  refuses under the substituting policy — its Jacobian is composed on an
  STM a substitution never produces.
- `SIGMA_POINT` and `MONTE_CARLO` on the ephemeris path
  (`empyrean_generate_ephemeris`, the handle-based
  `empyrean_builtsystem_generate_ephemeris`, and every channel above them)
  now deliver the sampled ensemble's sky moments as the row covariance:
  the member set flies through the generation pipeline, light time and
  all. Under the previous engine the same `SIGMA_POINT` call returned a
  first-order STM projection under the sigma-point name, and `MONTE_CARLO`
  failed with an opaque integrator error — so a C or Rust caller passing
  either method gets different numbers from the same call. The engine
  enforces the envelope by name: the unscented set is the parameter-free
  canonical 2N+1 construction (`n_sigma == 1.0`, `samples_per_plane == 8`;
  anything else is refused), fewer than 8 Monte-Carlo draws is refused
  (no full-rank sky moment), a prior whose members disperse beyond the
  engine's sky chart is refused rather than folded, and so is an orbit
  whose primary coordinate is not Cartesian (the delivery flies the state
  and state+Marsden solved spaces today). The Python wrapper,
  which had pre-emptively refused both methods on this path with its own
  `ValueError`, now passes them through like the C ABI and the Rust
  wrapper do; the engine's refusals surface as `RuntimeError` naming the
  method.
- **BREAKING** — `GaussianMixture` on the ephemeris path is now a typed
  refusal naming the method and the seam, where it previously returned a
  first-order sky covariance under the mixture's name. Nothing about the
  numbers changed; what changed is that the silent downgrade is now an
  error a caller can see. Mixture components are born during propagation
  and retained on-grid only, so no per-observation sky projection exists
  yet; the on-grid moment-matched mixture covariance remains available
  from the propagation result's covariance series, and `GaussianMixture`
  on `propagate` is unaffected. Callers who were requesting it on the
  ephemeris path were receiving first-order results and should now either
  request `FIRST_ORDER` explicitly or move to the covariance series.
- Monte-Carlo propagation now publishes a per-epoch state covariance — the
  centered sample second moment about the ensemble mean, tagged
  `MONTE_CARLO` with the run's seed — where the states previously carried
  none. Two absences are deliberate: an ensemble below a floor of 7 draws
  publishes no covariance (n draws give a sample moment of rank at most
  n−1, so a 6×6 built from fewer is rank-deficient by construction), and
  an entropy-seeded run publishes its covariance with no seed beside it.
- A Monte-Carlo covariance row no longer always carries a seed. The engine's
  result tag now records the run's seed as optional, so a Monte-Carlo run
  seeded from system entropy (`mc_seed_some = 0` on the request) produces a
  row tagged `EMPYREAN_COVARIANCE_KIND_MONTE_CARLO` with `has_mc_seed == 0` —
  honest about an ensemble that is not reproducible by construction, rather
  than reporting seed `0`, which is a real and reproducible seed. `kind ==
  MONTE_CARLO` therefore no longer implies a valid `mc_seed`: read
  `has_mc_seed`. Unchanged for every run given an explicit seed, and the
  layers above already modelled the seed as nullable (`Option<u64>` in the
  Rust wrapper, a nullable `mc_seed` column in Python), so both surface the
  absence as `None` / null with no signature change.
- Two version-skew tripwire codes joined the C ABI, for the case where the
  engine resolves a covariance kind — or refuses a covariance series for a
  reason — that this ABI has no tag for. `EMPYREAN_COVARIANCE_KIND_UNKNOWN`
  (254) can now appear anywhere a `resolved_kind` / tagged-covariance `kind`
  does, and `EMPYREAN_TAGGED_COV_UNKNOWN` (-98) anywhere the tagged-covariance
  accessors return a code. Neither is a value to interpret: both say the
  engine outran the ABI, and both exist so that such a row is never folded
  onto a concrete kind or a sibling error code, which would be undetectable
  downstream. Additive — no existing code or tag changed value, and the
  shipped engine/ABI pairing emits neither.
- The second-order sensitivity payloads — the `stt` on propagation rows and
  the observation-sensitivity `hessian` — keep their shape, their type and
  every value on the lower triangle exactly, but a MIRRORED (upper-triangle)
  cell of a rotated or stitched tensor can move by up to ~1e-13 relative
  against a build on the previous engine (≤ 2.4e-15 on the engine's own
  pinned fixtures). The engine now stores its symmetric sensitivity tensors
  packed lower-triangular — one slot per index pair, since each slice is
  symmetric in its two input indices by Schwarz — and mirrors them back out
  for this ABI, so the two halves of a slice are now the same number. The
  dense storage accumulated the mirrored half separately, in the transposed
  term order, and the two halves disagreed at that rounding level. The
  movement reaches rows whose tensor was rotated (`transform`) or stitched
  across windows (the `AUTO` windowed path); a single-window untransformed
  tensor is unchanged. Nothing in the wire format moved: the `6 * n_params²`
  hessian length, the 6×6×6 `stt`, and the generated `empyrean.h` are all
  as before.
- **The second-order close-approach statistics are re-baselined — published
  numbers move, deliberately.** The engine modelled the periapsis distance
  but contracted the FIXED-EPOCH distance Hessian at the bisected close
  approach. The gradient is exact there (the envelope theorem kills the
  chain term at `r·v = 0`); the second derivative is not. The engine now
  publishes the periapsis-distance Hessian, which carries the
  implicit-epoch rank-1 term the fixed-epoch tensor omitted. That term is
  negative semidefinite, so omitting it biased the mean distance high and
  the second-order impact probability LOW — the unsafe direction.
  What moves, on identical inputs: `nonlinearity` (κ) falls on every
  fixture measured, from −2 % to −238×, because the held-epoch tensor
  manufactured curvature that is not in the map; `ip_second_order` rises
  toward the Monte-Carlo answer, by up to +17× on a deep wide-covariance
  flyby. On the PDC27 exercise object, κ falls every night (07-08
  51.2 → 11.2; 07-12 13.8 → 11.5; 07-31 35.8 → 27.7; a quiet week
  2.3–10 → 0.0–0.2, where the corrected second order now simply equals
  the linear answer it used to under-report by ~3×) and `ip_second_order`
  moves toward the Monte-Carlo anchor at every high-κ checkpoint
  (07-12 0.0415 → 0.0496; 07-17 0.0420 → 0.0550; 07-24 0.0452 → 0.0583;
  07-31 0.0478 → 0.0618, +29 %). `ip_linear` and seeded Monte Carlo are
  bit-identical throughout — they are the controls, and they did not move.
  Three shipped-fixture close approaches whose Edgeworth correction
  exceeds the Gaussian term previously published `ip_second_order` = 0.0,
  below their own `ip_linear` by the whole of it (Earth at `ip_linear`
  2.098e-3; Moon at 8.348e-4; Moon at 1.203e-3). The engine now refuses
  those by name rather than publishing the clamped zero. **That refusal
  reason is not yet exposed on this ABI**: the engine carries a typed
  `second_order_refusal` (five arms) on its impact records, but this ABI
  has no field for it, so a refused row arrives as `ip_second_order` =
  NaN — the same not-available sentinel a row that was never asked for
  second-order statistics carries. A caller therefore cannot yet tell
  "the engine refused, and why" from "not computed", and must not read
  either as zero. Surfacing `second_order_refusal` through the C ABI and
  the Python wrapper is adoption work still to be done. The change is
  strictly safer than what it replaces, which published a `0.0` that was
  indistinguishable from a real answer.
- **The adaptive Gaussian mixture fires in a different regime.** The AGM
  splitter is gated on the same κ the re-baseline lowers, so an input
  whose κ used to clear the default `threshold` of 1.0 can now fall below
  it and return `ip_agm` = NaN — the splitter declining to fire, not
  failing. Measured on one live-SBDB 2024 YR4 solution carried through
  its 2032-12-22 Earth encounter with the covariance inflated ×1e6, the
  same bytes either side of the engine change: κ 1.329 → 0.026 (−50.6×)
  and `ip_agm` 1.822e-3 → NaN, while `ip_second_order` rose
  4.480e-3 → 6.658e-3, up from well under its own `ip_linear` to just
  above it. The controls held bit-identical across the pair — `ip_linear`
  6.533e-3 and a miss distance of 278333.067503 km — which is what makes
  the κ move attributable to the corrected tensor and not to the input.
  The same state at ×1e10 gives κ 2.625 and a splitter that fires, so the
  mixture path is intact and only its trigger moved. Callers who tuned an
  inflation, or a `threshold`, against the old κ should re-check it.

- **BREAKING (JSON orbit format)** — the JSON orbit record now carries the
  full packed joint, the same value Parquet stores, on every surface. The
  row serializes the packed lower triangle `cov_tri` and the scalar tags
  (`cov_schema`, `cov_state_width`, the `cov_layout_*` bitsets, `cov_kind`,
  `cov_quality`, `cov_rank`, `cov_null_axes`, `cov_min_eig_corr`,
  `cov_functional`, `cov_provenance`, `cov_asserted_source`) under the same
  names Parquet's columns use, at every width the joint can have — on the
  CLI (C-ABI) path and the Python/quivr path alike. The flat 6×6
  `covariance` field is **removed** from the JSON row; the state 6×6 is the
  joint's leading block, derived on read, never stored twice. A JSON file
  written before this change — carrying the old flat `covariance` field — is
  refused by name on read, with a message naming the old shape; there is no
  migration shim. A flat state 6×6 with no joint (a hand-built C orbit) is
  converted through the same engine path the Parquet and CSV writers use, so
  an externally supplied matrix is an ASSERTED moment from `ExternalFile`
  with the engine's definiteness check and its tags are identical across the
  three formats, and an asymmetric block is refused by name on the JSON
  write exactly as on Parquet. CSV is unchanged — it carries the state 6×6
  and refuses a joint with solved-parameter axes by name
  (`ParameterCovarianceNotWritable`). The `empyrean_orbits_write_json` doc
  comment is regenerated by cbindgen; the ABI itself — signatures, structs,
  enums, constants — is unchanged.

### Fixed

- **Event detection can be switched off, and switching it off is worth
  1.5×.** The C boundary dropped `EventConfig::detection_enabled`, so no
  distribution caller could reach it: turning all five per-type detectors
  off stopped events being *emitted* but left every detector running on
  every accepted integrator substep. Measured on a 64-orbit,
  covariance-free, two-epoch Standard-tier batch, single-threaded, over a
  400-day arc: **272 ms with detection on, 185 ms with it off — 1.47×**,
  reproducing the 1.48× seen independently on a longer arc. It is carried
  now at every layer under the engine's own name —
  `EventConfig::detection_enabled` in Rust and Python,
  `EmpyreanEventConfig::detection_enabled` with the
  `EMPYREAN_EVENT_DETECTION_*` tri-state in C, and `--no-events` on the
  CLI's `propagate`.

  **State accuracy is unchanged** — trajectory, covariance and STM are
  bit-for-bit identical either way, asserted directly on a
  covariance-carrying batch. **What is gone is everything the detectors
  produce**: no events, no close approaches, and therefore no impact
  probabilities.

  **Two uncertainty methods resolve themselves from that output, and
  pairing either with detection off is refused rather than served
  degraded.** `Auto` picks its refinement windows from detected close
  approaches and gates its second pass on their impact probabilities;
  the adaptive Gaussian mixture splits at those same close approaches.
  Given neither, both would return successfully with a linear covariance
  and no impact probabilities — a silent downgrade of a scientific
  output, which this distribution does not do. The refusal names both
  halves and why, identically at every layer, and every other method is
  served normally.

  The wrapper's ephemeris path now says `detection_enabled = false`
  outright rather than leaving it to be inferred from five cleared
  filters — that path reads states and sensitivities and discards events.

- The same marshalling gap silently dropped two more engine
  `EventConfig` fields, and both are carried now: `dense_origin`
  (`bodycentric` / `barycentric`, the reference origin of the dense
  encounter trajectory) and `capture_criterion` (`population` /
  `individual` / `energy_only`, which published definition of temporary
  capture the capture detector applies — Granvik+ 2012, Fedorets+ 2020,
  or energy-only). All three arrive as tri-states whose `0` is
  `_DEFAULT`, so a `memset(0)` C config keeps meaning exactly what it
  meant before the fields existed, and a value off the end of a ladder is
  refused by name and value rather than resolving to the default.

  `EventConfig::enrichment` remains the one engine field this boundary
  does not carry. That omission is documented on both structs rather than
  silent, and is unchanged here.

- **The orbit-batch writer read freed memory.** `empyrean determine
  --out-dir <dir> --format parquet|csv` aborted the fitted-orbit write
  after a clean convergence (433 Eros, 99942 Apophis) with a
  packed-joint/flat-state disagreement on the state block. The keepalive
  that owns each orbit's packed-joint triangle — which the C writer reads
  by raw pointer — was dropped before the writer ran, so the writer read a
  freed triangle whose garbage state block (a ~1e108 cell) disagreed with
  the inline flat 6×6, and the orbit-write guard refused the pair. Parquet
  and CSV, which reconstruct the joint, aborted; JSON survived because its
  old row shape serialized only the inline flat 6×6; the Python/wrapper
  path, which carries only the joint and never reached the guard, read the
  same freed triangle and would have written the garbage joint silently.
  The keepalive now spans the C call on every path, beside the id and
  object keepalives; the joint remains the one covariance authority and the
  state-block guard that caught it is unchanged.

- **A non-gravitational model whose coefficients are all zero is still a
  model.** `empyrean_orbit_non_grav_params` inferred "no non-grav model"
  from an all-zero A1/A2/A3 vector, so an orbit refined with the Marsden
  block solved from a zero seed reached the engine gravity-only while its
  packed joint still declared the Marsden prior — a declared-but-unforced
  axis the observations could not touch. Presence now rides the orbit's
  declared joint layout alongside the coefficient values and DT, so a zero
  seed keeps the force its prior was written for; presence is never read
  from the coefficient values alone.

- Survey-band magnitudes now convert to V with the MPC Magnitude Bands
  API's current adopted values. The static table copied before was stale:
  the `u` offset had the wrong sign (+2.5 → −2.5), and `g`, `r`, `i`, `z`,
  `y` and `w` shift by 0.04–0.29 mag. A fitted H derived from those bands
  re-baselines accordingly; astrometry is unaffected.

## [0.10.0] — 2026-08-20

The 0.10.0 final. Identical in content to 0.10.0-rc.2 — no code changes
since — and the release of record for everything the three candidates
below carried. Relative to 0.9.0, one generation:

**C ABI version 3, source-breaking for C consumers** (recompile against
the version-3 header; the rc.0 entry enumerates every signature and
layout change). Orbit determination is batch-first at every layer and
carries the full output surface: the wide joint covariance
(Schmidt–Kalman consider analysis, the tri-state `ParamDisposition`
solve partition, the wide cross-covariance wire format), GMM mixture
read-back, photometry riding the fitted orbit with an H-uncertainty
input, the four extrapolation gate axes, and — new at rc.2 — the
solver's own stopping verdict on every delivered fit, converged or not
(`EMPYREAN_SOLVER_STOP_*`, `gn_step_qnorm`, the stall-delivery block),
with the long-mislabeled `update_norm` documented for what it is.
Orbit determination runs through a reusable force-model handle
(BuiltSystem entry points; build once, refit many). Context
construction is honest about data: strict-offline with a complete
structured missing-file list, `EMPYREAN_OFFLINE=1` as a floor, failed
kernel fetches on the missing-data axis naming the kernel by URL,
symlinked data directories followed, and the Earth-orientation kernel
lineage resolved through the loader's own glob so a NAIF withdrawal of
a dated name no longer strands a warm directory. The ephemeris path
delivers the marginal sky covariance. Python's time model is
`Epochs`-only: every timed entry point takes an `Epochs` table
(thirteen signatures), a bare float or array raises `TypeError`, and
`Epochs.from_mjd` / `from_jd` require `scale` — a time never crosses
the boundary without naming its scale. The CLI gains `show` (a
streaming pager over output artifacts) and `--no-refresh`. The release
pipeline itself gained the pin-currency and header-currency guards
that make a stale-binary republish fail closed.

The rc.2 known issue ships in the final unchanged: the second/
third-order covariance closure applies twice the correct Isserlis
coefficient, so a delivered second/third-order 6×6 overstates its
quadratic correction by up to ~20% in the strongly nonlinear regime
(conservative direction — σ inflates), and the expansion-suspect /
mixture-escalation thresholds keyed on it fire early by up to √2.
First-order covariances are unaffected; the fix is targeted at 0.11.0.

## [0.10.0-rc.2] — 2026-08-19

Engine chain: empyrean-core v0.10.2 (villeneuve v1.24.0 / scott v1.18.0).
`EmpyreanODResult` grows ten fields at its tail, so **the engine and every
consumer must be rebuilt together within this release cycle** — the
load-time handshake cannot catch a mixed pair inside one version's
pre-releases, for the reason spelled out in the first entry below.

Known issue, fix targeted at 0.11.0: the engine's second- and third-order
covariance closure applies twice the correct Isserlis coefficient, so a
delivered second/third-order 6×6 overstates its quadratic correction by
up to ~20% in the strongly nonlinear regime (conservative direction —
σ inflates), and the expansion-suspect / mixture-escalation thresholds
keyed on it fire early by up to √2. First-order covariances are
unaffected.

### Added

- **A delivered fit says how the solver stopped.** A fit that ran out of
  damping and a fit that met `gtol` arrived through the same success path,
  with nothing on the result to tell them apart — so a pipeline could not
  distinguish a converged orbit from one the solver merely stopped
  producing steps for. `EmpyreanODResult` grows ten fields at its tail:
  `termination` (the solver's own verdict, one of the ten
  `EMPYREAN_SOLVER_STOP_*` codes), `gn_step_qnorm` (the undamped
  Gauss-Newton step's quadratic form at the delivered iterate — the
  quantity `convergence_tol` bounds, and the only step norm comparable to
  it), `accepted_steps`, `final_solve_iterations`, `mu_final`, and the
  five `stall_*` fields describing a fit delivered by the stable-stall
  acceptance rather than by a convergence criterion (`stall_delivered`,
  `stall_underlying_stop`, `stall_gn_qnorm`, `stall_convergence_tol`,
  `stall_optical_reduced_chi2`). Ints lead the doubles in the struct; the
  block pads once (4 bytes) and the growth is 64 bytes.

  The Rust wrapper carries the same six values with the C sentinels typed
  away — `Option<SolverStop>` for the verdict, `Option<f64>` for
  `gn_step_qnorm` and `mu_final`, `Option<usize>` for
  `final_solve_iterations`, and one `Option<StallDelivery>` for the stall
  block. `accepted_steps` is deliberately a plain `u32`: every count is a
  plausible reading and `0` is a real one — the solver latched a criterion
  at its starting point and never moved. Python mirrors all six as
  top-level attributes under the same names, the verdict arriving as
  `termination`, a stable lowercase tag (`"gradient_tolerance"`,
  `"stalled_delivered"`, …) or `None` when nothing was reported. A stop
  the engine build cannot name reads as `"unrecognized"`, never as
  nothing-reported: a stop that fired but cannot be named is not the same
  as no stop at all.

  The wrapper's `SolverStop` is a **fieldless** mirror of the engine's.
  Upstream, damping-exhaustion carries the μ that exceeded the cap and
  trial-exhaustion carries a trial count; neither crosses the ABI as part
  of the code. μ at termination is published for every path as `mu_final`
  instead, and the trial count is not delivered.

  What the fields buy, in one case: `determine` transfers to mid-arc and
  re-solves, so its final solve is a refit of an already-stationary orbit
  and routinely reports `accepted_steps == 0` beside an `update_norm` of
  exactly `0.0`, with `termination` reading `step_tolerance` and
  `gn_step_qnorm` sitting orders of magnitude under the tolerance —
  measured live on the Eros fixture by the new behavioral test. Before
  this, that `0.0` was indistinguishable from a step of size zero having
  been taken.

  Both `DetermineResult` types grew required fields for this
  (source-breaking for struct-literal and positional construction in
  Rust and Python respectively); every constructor path inside the
  distribution funnels through the updated builders.

  **Both sides must be rebuilt together.** The growth is at the tail
  (`EmpyreanODResult` 8128 → 8192), and `EmpyreanODObjectResult` embeds
  it, so that grows with it (8160 → 8224) and a batch array strides by the
  new size: a caller built against the rc.2 header and running on an rc.1
  library reads ten fields the library never wrote, and starts every
  element after the first at the wrong offset. The handshake cannot catch
  that — `EMPYREAN_ABI_VERSION` encodes the base version only, so rc.1 and
  rc.2 both report `1000`, and the number separates one version from
  another but never a version from its own pre-releases (see the handshake
  section of the `empyrean-sys` README). Inside a pre-release cycle the
  artifact or tag is what identifies a build, so rebuild the engine and
  every consumer from the same tree.

- **Orbit determination through the pre-built force-model handle.** The
  reusable `BuiltSystem` handle served `propagate` and
  `generate_ephemeris` but not the three OD verbs, so a
  measure-and-extend loop — fit, observe again, refit — reassembled the
  force model on every call with no way to say otherwise from C, Rust or
  Python. Three new exports mirror their one-shots with the handle
  prepended, exactly as `empyrean_builtsystem_propagate` mirrors
  `empyrean_propagate`: `empyrean_builtsystem_determine`,
  `empyrean_builtsystem_evaluate`, `empyrean_builtsystem_refine`; plus
  `BuiltSystem::determine` / `.evaluate` / `.refine` in Rust and
  `BuiltSystem.determine` / `.evaluate` / `.refine` in Python. Every
  argument keeps its name, position and meaning, and results are
  bit-identical to the one-shot on a matching handle — the handle changes
  only *when* the force model is assembled.

  A fit picks its own integration frame and encounter-timescale divisor,
  and the frame is not the one the propagation examples use, so a
  dedicated constructor freezes the recipe rather than leaving it to be
  guessed: `empyrean_builtsystem_new_for_od(ctx, force_model, out)` in C,
  `BuiltSystem::new_for_od(&ctx, force_model)` in Rust,
  `empyrean.od_system(force_model)` in Python. A handle built for
  propagation (ICRF) is **refused** on the OD path with
  `EMPYREAN_BUILTSYSTEM_KEY_MISMATCH_FRAME`.

  The identity guard runs before any fitting and refuses on every axis —
  data identity, frame, force model, divisor, staleness — rather than
  degrading to a per-solve assembly. That is deliberate and differs from
  what the engine does with a handle it injected for itself, where a
  mismatch costs only speed: a caller who named this API asked to reuse a
  *specific* frozen force model, and fitting under a different one while
  reporting success is the silent substitution this distribution does not
  ship. For the same reason `ODConfig::auto_force_model` is **refused**
  rather than accepted with a caveat — it lets the fit re-pick its own
  tier part-way through, which no frozen handle can follow, so the engine
  would drop the handle mid-fit and reassemble per solve while the call
  still reported success. That refusal has its own axis, because nothing
  about the handle is wrong: `EMPYREAN_BUILTSYSTEM_CONFIG_MUTATES_KEY`
  (`-25`) in C, `BuiltSystemGuardError::ConfigMutatesKey` in Rust, a
  `ValueError` naming the field in Python. Clear it and freeze the handle
  at the tier you want, or use the one-shot entry points, which choose the
  tier freely.
- **The AGM mixture components read back, instead of dying at the
  wrapper.** Under `GAUSSIAN_MIXTURE` — and inside `AUTO`'s
  close-approach windows — the engine splits the input Gaussian and
  retains the resulting components at every close approach where the
  splitter actually fired. The C ABI has marshaled them all along
  (`EmpyreanMixtureChain` / `EmpyreanMixtureComponent`); the safe Rust
  wrapper's `marshal_propagation_result` copied three arrays off the FFI
  result — states, object ids, events — and never touched `mixtures`, so
  every retained component was dropped one layer above the boundary and
  nothing downstream could see them. The only mixture-adjacent thing the
  wrapper did expose was the `CovarianceKind::Mixture` tag, whose own doc
  said "moment-collapsed to a single second moment" — which describes
  the covariance readback, not the engine, and read as though the engine
  collapsed the mixture. It does not.

  The Rust wrapper gains `PropagationResult::mixtures` (one
  `MixtureChain` per input orbit, positional with the input batch, with
  empty components for an orbit that never split) and
  `PropagationResult::mixture_at`, mirroring `empyrean-core`'s accessor
  by name, argument names and semantics. Python gains
  `empyrean.MixtureChains` — a flat table, one row per `(orbit, CA
  epoch, component)`, on `PropagationResult.mixtures` and always
  populated, since the components ride along at no extra engine cost.
  Nothing split means **zero rows**, not placeholder rows.

  Four limits on what is retained are documented at every layer rather
  than papered over: depth-0 splits only; only CA epochs where AGM
  actually fired; the component covariance is the linear
  \(\Phi \Sigma_k \Phi^\top\) map with the second-order mean
  correction omitted by design; and the retained weights may sum to
  **less than 1**, because a sub-Gaussian whose own sub-propagation
  missed the close approach contributes no component and the deficit is
  not recorded anywhere. Do not assume the weights normalize.

  No ABI change: the boundary types and `EMPYREAN_ABI_VERSION` are
  untouched.

- **Photometric parameter uncertainty is an input, so `mag_sigma` stops
  under-reporting σ_V.** The engine has computed
  \(\sigma_V = \sqrt{\sigma^2_{\text{photo}} + \sigma^2_{\text{state}}}\)
  since v1.0.0, and three engine-side producers populate the photometric
  3×3 that feeds the first term — the post-OD photometry fit, the SBDB
  `phys_par` ingest, and the orbit-file readers. The distribution gave
  it no slot: `EmpyreanOrbit` had nowhere to put it,
  `empyrean_orbit_photometric_params` built every `PhotometricParams`
  with `covariance: None`, and `orbits_to_batch` dropped it on the way
  back out — so all three producers died at one boundary and shipped
  `mag_sigma` was always the state contribution alone.

  `EmpyreanOrbit` gains `has_phot_covariance` + `phot_covariance[3][3]`
  over (H, slope1, slope2), **appended at the struct tail** so no
  pre-existing field offset moves; the Rust wrapper gains
  `Orbit::phot_covariance` and the `Orbit::with_photometry_covariance`
  companion builder; Python gains a nullable
  `PhotometricParams.covariance` column and carries the OD fit's own 3×3
  onto the result orbit. \(\sigma^2_{\text{photo}} = J \Sigma_p J^\top\)
  contracts the full 3×3 against
  \(J = [\partial V/\partial H, \partial V/\partial\text{slope}_1,
  \partial V/\partial\text{slope}_2]\); because
  \(\partial V/\partial H \equiv 1\) exactly, an orbit with no state
  covariance and a covariance of the **H-only** shape
  \(\mathrm{diag}(\sigma_H^2, 0, 0)\) now reports
  \(\sigma_V = \sigma_H\) to machine precision. Slope variances and
  \(H\)–slope covariances do not drop out — they contract against
  \(\partial V/\partial\text{slope}\), which vanishes only at zero phase
  angle — so an orbit carrying SBDB's published
  \(\mathrm{diag}(\sigma_H^2, \sigma_G^2, 0)\) reports
  \(\sigma_V > \sigma_H\).

  **`mag_sigma` will increase** for every orbit that now carries an H
  uncertainty, including SBDB-queried orbits that get one automatically.
  That is a correction, not a regression, but a consumer with a
  hard-coded σ_V threshold will see it move. The two terms are combined
  as independent: no joint state↔photometry covariance is computed
  anywhere in the stack (the photometric fit holds the geometry exact),
  so there is no cross term to add and the resulting σ_V is mildly
  conservative.

  `EmpyreanOrbit` grew from 832 to 912 bytes. `EMPYREAN_ABI_VERSION`
  encodes only the base version, so a header/library mismatch inside a
  pre-release cycle is not caught by the handshake — ship the header,
  the rebuilt `libempyrean` and the re-pinned `empyrean-sys/checksums.txt`
  together. `checksums.txt` now pins the header those binaries were built
  from and `empyrean-sys/build.rs` refuses a stale pairing outright, so
  the sequencing is enforced rather than remembered (see Fixed).

- **The joint solved-parameter covariance crosses the boundary, in both
  directions.** A fit over the state and its parameters produces one
  \((6+P) \times (6+P)\) matrix, and until now only its diagonal blocks
  could cross the C ABI — the 6×6, the Marsden 3×3, a DT variance, an
  AMRAT variance, a per-segment thrust 3×3. A caller who fitted an orbit
  and re-propagated it therefore handed the engine a block-diagonal
  covariance, which is not a conservative approximation of the real one
  but a different claim: that the data producing the state and the data
  producing \(A_2\) were independent, when they are the same
  observations through the same fit.

  `CoordinateState` now carries the state↔Marsden border
  (`has_non_grav_cross` / `non_grav_cross`), placed beside the 6×6 it
  borders so a coordinate transform moves the pair together.
  `EmpyreanOrbit` carries the rest as two identity-tagged side arrays,
  `state_param_cross` and `param_pair_cross`. Entries name the
  *parameter* — `EMPYREAN_PARAM_COLUMN_MARSDEN` / `_DT` / `_AMRAT` /
  `_THRUST` — never a column index, because which column a parameter
  occupies depends on which *other* parameters the orbit declares:
  adding an SRP AMRAT shifts the thrust columns by one, and an
  index-keyed input would attach one parameter's correlations to another
  with every number finite and every gate passed. Entry order is
  therefore not contract, and a repeated entry (including a pair in its
  swapped form) is refused rather than resolved last-one-wins.

  Nine of the ten orbit-reading entry points consume it; the tenth,
  `empyrean_evaluate`, forms no prior — it measures residuals against a
  fixed orbit — so a supplied joint affects no output there and is
  returned unchanged rather than dropped. The file writers receive it.

- **Propagation reports the joint it computed, so legs chain.** Every
  `EmpyreanPropagatedState` gains `orbit_cov` — the propagated
  state↔Marsden border and wide carrier at that epoch — and
  `EmpyreanODResult::orbit` carries the same struct under the same name.
  `covariance` alone is only the state block; the joint the engine
  computes has non-zero state↔parameter columns **even when the input
  was block-diagonal**, because propagation itself generates that
  correlation. Chaining legs on the 6×6 alone therefore quoted a tighter
  uncertainty than the propagation supports, and there was no way to
  read the rest out. Now leg 2's input is leg 1's output, field for
  field, with no slot arithmetic: `propagate → propagate` and
  `determine → propagate` are the same copy. The posterior blocks are
  read off the object the engine already made coherent — the fitted
  orbit, or the propagated row — never re-derived from a slot-tagged
  matrix, whose *solved* layout disagrees with a re-fed orbit's
  *declared* one the moment the fit did not solve every declared axis.

- **Parameter dispositions replace solve-for flags.** Each axis on
  `EmpyreanSolveFor` now says what the fit *does* with that parameter:
  `EMPYREAN_PARAM_FIXED` (marginalized out, changes no number),
  `EMPYREAN_PARAM_SOLVED` (estimated), or `EMPYREAN_PARAM_CONSIDERED`
  (not estimated, but its prior uncertainty reaches the posterior
  through its measurement partials). A considered axis is not a safety
  margin: with a correlated prior the cross-dependent terms are
  sign-indefinite and the posterior can come back *tighter*.
  `EmpyreanODResult::dispositions` echoes the partition the fit actually
  ran, which is what tells a caller whether re-attaching a prior to an
  axis double-counts it.

- **A structured warning channel on OD results.**
  `EmpyreanODResult::warnings` reports supplied covariance a fit
  deliberately did not use — delivered payload rather than a log line,
  since a dropped prior cross term changes how the σ for that slot
  should be read.

- **Parquet orbit files carry the wide cross-covariance.** It gains a
  tagged tail for the state↔parameter and parameter↔parameter terms, and
  it is the only orbit format here that can carry them. The other two
  refuse by name rather than writing a row short:

  CSV refuses because this schema makes the difference between an absent
  cross and a supplied zero cross load-bearing, and CSV renders both as
  an empty cell. The JSON orbit format — this crate's own flat row
  shape, not the engine's schema — refuses because it holds the 6×6 and
  nothing beyond it; both refusals name parquet. A carrier holding
  thrust terms is refused everywhere, since no orbit format can
  serialize the thrust arcs those terms describe.

  Silence was the alternative worth avoiding: a file written short reads
  back as a block-diagonal joint, which is a tighter claim than the
  caller held, with nothing in the round trip to signal it.

- **`EmpyreanObservatoryConfig` matches the engine's observatory
  config.** It gains `min_elevation_deg` and `max_sun_altitude_deg`
  (behind `has_max_sun_altitude_deg`, since `0.0` is a legal solar
  altitude and a zero-init struct must not quietly plan a campaign in
  daylight — the switch resolves it to the engine's astronomical-twilight
  default).

  **No entry point exported by this ABI applies them.** Both values are
  marshaled across in full and reach the engine's own observatory config
  — but the gates that read them belong to the engine's visibility
  survey, which has no C entry point. `empyrean_evaluate_plan`, the one
  exported function that consumes this struct, consults the
  site-invariant pair alone, so setting either limit changes no number it
  returns and a candidate reported `observable` may still sit under that
  site's horizon or in its daylight. The fields ride
  the struct now so that exposing the survey later needs no further ABI
  break — stated plainly because a config field that looks live and is
  inert is worse than an absent one.

- **`EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED` (15).** The
  roving-observer codes `247` / `270` and the occultation code `275`
  name sites whose position travels with each observation. Distinct from
  `UNSUPPORTED_OBSERVATORY` (the code is well known) and from
  `SPACECRAFT_KERNEL_MISSING` (nothing needs loading): the fix is to
  supply the coordinates the ADES record already carries per
  observation.

- **Two new entry points read the propagated joint:
  `empyrean_propagation_joint_at` and `empyrean_orbit_covariance_free`.**
  The first returns the state↔Marsden border and the wide carrier at one
  `(orbit_index, epoch_index)` — the cross terms that
  `EmpyreanTaggedCovariance::matrix` is the state block of; the second
  releases the two arrays it allocates.

  They are a separate call rather than fields on the tagged-covariance
  struct because that struct is plain old data: a caller declares one on
  the stack, fills it through `empyrean_propagation_covariance_at_cartesian`,
  and frees nothing. Hanging owned arrays off it would have made every
  such caller — code that is correct today and recompiles without a
  murmur — leak two allocations per call. Nothing would fail; memory
  would simply grow. So the joint is opt-in, and the tagged covariance
  keeps its contract. `has_non_grav_cross = 0` with null carrier
  pointers means the engine produced no cross terms at that row, never
  that they were zero.

  These are the only two symbols this release's ABI adds, taking the
  exported surface from 92 to 94; every other change in it is a struct, a
  struct field, or a constant.

- **The joint reaches Python, in both directions.** Every orbit table
  gains a `wide_cross` sub-table and `NonGravParams` gains
  `non_grav_cross`, the 6×3 state↔Marsden border. Both are populated
  from the engine — on a fit's returned orbit, on every propagated
  state, and on the provenance-tagged covariance readback — and both are
  consumed on the way back in by `propagate`, `determine`, `evaluate`
  and `refine`, so a Python chain carries the joint the engine computed
  instead of its diagonal blocks. A chained propagation now reproduces
  the single-leg answer; on the same input, dropping the cross terms
  understates the propagated position variance.

  How much it understates by is fixture-specific, so here is one
  measured case rather than a general claim. On the wide-layout orbit in
  `empyrean-py/tests/test_wide_cross.py` — propagated, re-linked so the
  cross terms are the engine's own, then carried 3000 days to its
  close approach — dropping them understates the close-approach σ by
  about 19% and the B-plane covariance by about 34%. Both figures are
  pinned by bands in that file, so they turn red rather than drift
  silently if an engine pin moves them.

  Entries are keyed by parameter name (`"AMRAT"`, `"thrust[0].x"`)
  through `WideCross.state_cross` / `.param_cross`, which refuse to
  reshape a row whose tags and payload disagree rather than attaching
  one parameter's covariances to another. Absence is a null row, never a
  row of zeros: an absent correlation and a measured zero correlation
  are different claims, and only the second is one the engine's
  definiteness gate should see. `SolveFor` axes take
  `ParamDisposition` tags in place of booleans, and a bool is refused by
  name — `False` cannot say whether an axis was considered or fixed.

- **Observation planning reaches Rust and Python.** `empyrean_evaluate_plan`
  has been carried by the C ABI since v0.7.0-rc.4 with no consumer in any
  other channel; both now exist. Rust gains `Context::evaluate_plan` with typed
  inputs (`PlannedObservation::optical` / `::radar`, `RadarPlanSpec::given` /
  `::link_budget`, `PlanningConfig`) and owned results. Python gains
  `empyrean.evaluate_plan`, taking one covariance-bearing orbit plus
  `PlannedObservation` candidates and returning quivr tables: `PlanMetrics`
  (two rows, `stage` = `"prior"` / `"posterior"`), `PlanCandidates`
  (per-candidate marginal information gain; sky-plane geometry null on radar
  rows, the radar block null on optical rows; link-budget provenance notes
  carried verbatim, never summarized to a code), and `PlanEphemeris`
  (predicted sky positions with epochs as an `Epochs` sub-table). Candidates
  return in ascending epoch order regardless of the order supplied; an
  optical row joins its epoch and sky position through `index` into
  `PlanEphemeris`, and a radar row's `index` is its rank among the radar
  candidates in that same order.

  The planner requires a barycentric prior and refuses anything else by
  naming the fix — a heliocentric `determine` fit converts with
  `transform_coordinates(..., origin="SSB")`, a pure translation that leaves
  the covariance and every metric unchanged. Sky-plane fields the engine
  reports as structural zeros on radar rows surface as nulls, never as
  measured-looking numbers. The CLI does not gain a `plan` command in this
  release — a recorded subsetting decision, not an omission.

- **A capability-parity gate.** `empyrean-sys` now carries a committed
  manifest of the C ABI's 94 exported functions and five tests over it: the
  manifest must match the **compiled engine's actual exported symbols**
  (`nm` on the shipped library — an anchor no generated file can fake) and
  the generated shim surface; every export must have a call-form consumer in
  the Rust wrapper or an entry in a committed allow-list of recorded
  decisions, each with its reason; the allow-list is reverse-enforced — an
  entry whose symbol gains a consumer fails as stale until removed, and
  duplicate entries fail by line number; and the consumption scanner's own
  discrimination (calls count; comments, strings, imports, and test-gated
  code do not) is pinned by a fixture test. The gate exists because
  `empyrean_evaluate_plan` shipped in every published release of this
  distribution, from 0.7.0-rc.4 through 0.9.0, with no consumer in any
  channel, and nothing noticed. The allow-list opens with a
  single entry: the load-time ABI handshake, consumed by `empyrean-sys`
  itself.

  **The gate measures the Rust wrapper channel only.** Check 3 scans
  `empyrean/src` for call-form consumers, and `not_yet_wrapped.txt` records
  what that channel deliberately leaves unconsumed. Python and CLI
  consumption are not measured by any test here — the CLI's decision not to
  gain a `plan` command in this release is prose above, not a gated entry —
  so a symbol wired in one channel and forgotten in another is still a
  manual check. Widening the scanner to the other source roots is follow-up
  work.

- **Observation sensitivity without an input covariance is now provable
  from outside.** `PropagationConfig.compute_stm` has produced the six
  observation-sensitivity rows on an orbit carrying no covariance since
  the converter fix in `0.10.0-rc.0`, but the tests that showed it called
  the internal converter rather than the exported symbol, so nothing
  demonstrated the claim at the surface a C consumer actually touches. It
  is now asserted through `empyrean_generate_ephemeris` itself: every row
  carries a non-null Jacobian of length `6 * n_params`, every element is
  finite, the RA/Dec position partials are physically sized, and the free
  path nulls the buffers. A companion assertion is the warrant for
  deleting the old dummy-covariance workaround — the no-covariance
  partials are **bit-identical** to the ones that workaround produced,
  element for element, so the shim can go without a re-validation pass.
  On the Python side the partials are checked against central differences
  (indexed through the `SENSITIVITY_ROW_*` constants, so a row misread
  fails the same assertion), and the residual disagreement in the
  velocity columns is pinned to the documented light-time omission by
  asserting it shrinks with the observation baseline. No production code
  changed.

### Fixed

- **The bundled B612 kernel map named Earth-orientation files NAIF no
  longer serves.** The Python package symlinks the pip-installed B612
  Foundation kernels into the data directory under the filenames the
  engine expects, and the map still named the withdrawn dated Earth pair,
  `earth_620120_250826.bpc` and `earth_2025_250826_2125_predict.bpc` —
  both rotated away upstream on 2026-08-08. A staged name the upstream no
  longer serves is a name every refresh of that slot 404s on, and under
  the glob resolution below a freshly written link under the withdrawn
  name outranks the served file beside it on mtime. The map names the
  served 260806 vintage instead (`earth_620120_260806.bpc`,
  `earth_2026_260806_2126_predict.bpc`).

  The pinned engine now resolves a kernel slot through the same glob the
  loader uses, so a data directory survives the next rotation rather than
  failing a completeness check on one exact dated name. That retires the
  two CI steps which materialized the withdrawn names as copies of the
  current bytes; both are deleted. The kernel cache key moves with them
  (`data-full-v2` → `data-full-v3`), because a warm cache still holds
  those copies, and their mtimes are newer than the real files' — which is
  precisely what an mtime-ordered newest-wins resolve would pick.

- **C-ABI origin-switching opt-out documented correctly.** The
  `EmpyreanOriginSwitchingConfig` struct doc told C callers to set
  `enabled = 0` to disable trajectory splitting. Under the tri-state
  encoding `0` is `EMPYREAN_ORIGIN_SWITCHING_DEFAULT` and resolves to
  ON, so a caller following the header got switching enabled. Use
  `EMPYREAN_ORIGIN_SWITCHING_OFF` (2). No behaviour change; the
  field-level doc was already correct, and the same stale "default
  disabled" sentence is corrected on the Rust wrapper's
  `AdvancedIntegratorConfig::origin_switching`. Both defaults are now
  pinned by tests — a zero-initialized config resolves to enabled, and
  `OFF` resolves to disabled.
- **A prebuilt `libempyrean` can no longer be linked against a header it
  predates.** `empyrean-sys/checksums.txt` pins the SHA-256 of each
  published tarball, which proves *which bytes* were downloaded and
  nothing about the struct layouts inside them; `EMPYREAN_ABI_VERSION`
  encodes only the base version, so every build inside one release cycle
  reports the same number while `EmpyreanOrbit` grows underneath it.
  A checkout whose orbit struct is 912 bytes, linked against a pinned
  prebuilt whose orbit struct is 832, strides every orbit array wrong and
  reads past the caller's buffer — silently, since the load-time
  handshake passes.

  `checksums.txt` now also pins the `include/empyrean.h` those binaries
  were built from, and `empyrean-sys/build.rs` refuses the prebuilt
  download when the header in the checkout hashes to anything else,
  naming the fix (`cargo build -p empyrean-c --release`). Local source
  builds and `EMPYREAN_LIB_DIR` are unaffected, and the packaged crate —
  where the version already pins the release the assets come from — is
  out of scope by construction.

- **A zero-initialized `EmpyreanOrbit` claimed HG photometry with
  H = 0.** `EMPYREAN_PHASE_FUNCTION_HG` is `0` and `0.0` is finite, so
  the "named phase function plus finite H" presence test said PRESENT
  for an orbit a C caller had given no photometry to — and once the write
  path started attaching photometry, that fabrication (~20 mag brighter
  than any minor body) was persisted into orbit files. `h_mag == 0.0`
  now reads as "no absolute magnitude supplied", alongside NaN, and the
  layers that *can* tell the difference say so instead: the Rust
  wrapper and the Python marshal refuse photometry attached with H = 0
  by name rather than letting it vanish at the boundary.

- **A null H was written to disk as H = 0.0.** Python's
  `extract_photometry` coerced a null absolute magnitude to zero while
  still resolving the model tag, so an orbit built with a taxonomy slope
  and no measured H was written as a real HG fit at H = 0. A row with no
  photometry now emits no photometry. A photometric covariance supplied
  on such a row — no absolute magnitude, or no model tag — is a typed
  error rather than a mask set beside a null phase function: every
  downstream absence test is `!h.is_finite()`, so the covariance had
  nowhere to attach and was dropped between layers.

- **An asymmetric photometric covariance was silently truncated.** The
  orbit file formats carry only the six lower-triangle cells, so a 3×3
  filled on one side only came back with the off-diagonal *dropped*, not
  mirrored, and σ_V changed across a round trip with no warning. It is
  now refused by name — with non-finite entries refused on their own
  axis — at all three input layers: the Rust boundary, the C ABI's
  `EmpyreanOrbit.phot_covariance` (whose field doc now states the
  requirement), and the Python input path.

- **A file round trip rewrote `PhotometricParams.model` to uppercase.**
  The column documents lowercase tags (`"hg"`, `"hg1g2"`, `"hg12"`) and
  `determine` writes them, but the batch-dict marshal emitted `"HG"`, so
  any predicate written against the documented spelling matched zero rows
  after a write/read cycle. The column writer now normalizes, and an
  unrecognized tag is a typed error rather than a silent downgrade to
  "no photometry".

- **`PropagationResult::mixtures` was empty for a covariance-less
  batch.** The field documents one row per input orbit, but the engine
  empties its mixtures vector wholesale when *no* orbit in the batch
  produced sensitivity tensors — so a perfectly ordinary ballistic batch
  came back with zero rows under every method, and the documented
  positional `zip` covered nothing while reading as success. The Rust
  wrapper now pads that case to one empty chain per input orbit (empty
  components is how "nothing split" is spelled everywhere else in the
  array). At the C ABI the zero-row shape is still visible and now
  documented: `num_mixtures` is either 0 or the input orbit count.

- **`build_mixture_chains` treated an extension/Python skew as "nothing
  split".** A missing `"mixtures"` key can only mean a compiled
  extension older than this package, and returning an empty table spelled
  it exactly like a genuine no-split run. It now raises and names the
  fix; present-and-empty stays the quiet no-split shape.

- **`batch_to_orbits` never attached photometry, so the orbit writers
  wrote NULL.** `empyrean_orbits_write_parquet` /
  `empyrean_orbits_write_csv` silently dropped a caller-supplied batch's
  H/G — while the CSV writer's own doc claimed to carry photometry. The
  marshal pair was never round-trip-tested for photometry; it is now.
  The same gap existed on the Python side of the batch dict, whose read
  direction had always consumed the photometry keys its write direction
  never emitted.

- **Python's `extract_photometry` read only the `g` column.** An `hg12`
  orbit (with `g` null and `g12` populated) reached the engine with
  `slope1 = 0.0` — a silently wrong phase function rather than the one
  the caller asked for — and an `hg1g2` orbit lost \(G_2\) the same
  way. The slope slots now follow each row's own model.

- **The impact and B-plane paths dropped the caller's non-grav DT.**
  Both entry points — `empyrean_compute_impact_probabilities` and
  `empyrean_compute_b_planes` — share one orbit-marshaling routine, and
  it carried the DT *prior variance* while hardcoding the DT *value*
  absent. A DT comet's \(g(r)\) was therefore evaluated at zero delay on
  the two entry points where an understated joint does the most damage.

  That same routine also dropped the Marsden 3×3, as did the second
  inline copy on the ephemeris side, which serves
  `empyrean_generate_ephemeris` and
  `empyrean_builtsystem_generate_ephemeris`. So: two inline copies, four
  exported entry points, with the DT drop confined to the first copy and
  the Marsden drop common to both. Both now route through the shared
  marshaling helper that the propagation and OD paths already used.

  One behaviour change rides that routing and is called out rather than
  folded in: those three paths and the orbit-file writer now share the
  propagation path's non-grav **presence rule**, under which an orbit
  declaring a non-grav covariance or a DT prior carries a non-grav model
  even with all-zero A coefficients. That opens Marsden columns these
  paths previously left closed.

- **The orbit-file read path reported no non-grav covariance.** Orbit
  files have carried a `cov_dim = 9` state+Marsden joint since long
  before this release, and `empyrean_orbits_read_*` discarded it. The
  batch now carries it, along with the border and the carrier.

- **A solved DT posterior had no wire.** `EmpyreanNonGravParams` gains
  `has_dt_variance` / `dt_variance`; a solved-DT fit used to round-trip
  with its DT column closed.

- **Posterior blocks are sourced from the fitted orbit.** The non-grav
  3×3, the DT variance and the AMRAT variance previously came from
  `covariance_9x9`, which is populated only for the width-9 Marsden fit
  — while every fit carrying a wide joint is wider than 9 by
  construction. The two sets are disjoint, so the old source reported an
  absent covariance and a zero 3×3 for every such fit while the fitted
  orbit held the posterior. `covariance_9x9` remains populated for its
  deprecation window and is no longer a source.

### Changed

- **The engine pin advances to empyrean-core v0.10.2** (villeneuve
  v1.24.0 / scott v1.18.0). rc.1 shipped v0.10.1 — the generation that
  carried the wide cross-covariance wire format and its units channel,
  the correlated joint prior with full Schmidt–Kalman consider analysis,
  the tri-state solve partition, and the per-site elevation and darkness
  visibility gates, all of which v0.10.2 subsumes unchanged; cross-free
  fits were bit-identical across that step over the full validation
  catalog (61/61 orbit-determination rows, 8958/8958 propagation and
  ephemeris rows), so nothing moved there and nothing moves here for the
  same fits.

  What v0.10.2 adds: scott reports the solver's own stopping verdict on
  every delivered fit and shares one DC-frame `BuiltSystem` across the
  whole OD pipeline — the covariance-trust gate, its close-approach
  backstop, the `Auto` epoch scan, the output-epoch transfer, and the
  build-once-refit-many session — validating a caller-supplied handle by
  key axis and rejecting it loudly. villeneuve delivers the marginal
  ephemeris covariance, resolves kernel-slot completeness through the same
  glob the loader uses, follows symlinked data directories instead of
  failing on them, and pins the observing-night fold across the
  UTC-midnight seam.

  Three numeric axes move, exactly as the engine's own pin records them.
  (1) The covariance-trust gate integrates in the DC frame instead of
  ICRF, so the fit's own `BuiltSystem` can serve it: verdict floats move
  ~1e-14 relative on well-behaved arcs, and a chaotic arc amplifies the
  basis change without bound — on 2020 CD3's full temporarily-captured arc
  the gate's close-approach distance moves ~1e-7 relative, and under
  `OutputEpoch::Auto` (**not** the default; `MidArc` is) the epoch scan
  lands on a different encounter-free cluster and delivers a *different*
  fit: epoch 58899.067 → 58745.149 MJD, reduced χ² 0.428 → 0.434, 3 → 30
  iterations, 48 s → 142 s. (2) The generated sky covariance is now the
  **marginal** over declared force-model parameter uncertainty rather than
  the conditional: an orbit declaring none is bit-identical, and any
  Marsden 3×3, dT/AMRAT variance, or Δv block widens every sky sigma. (3)
  sigma_V no longer depends on the integration frame — the magnitude
  uncertainty takes one already-propagated state covariance in the same
  frame as its position arguments, where the previous unrotated
  (STM, initial-covariance) composition made it frame-dependent by a
  measured ~19% EclipticJ2000-vs-ICRF; values read from a frame-crossing
  configuration change accordingly.

- **A failed kernel fetch is missing data, not an I/O fault.** A download
  that was attempted and failed — a 404 from an upstream that rotated or
  withdrew a pinned kernel, a refused connection, a mid-transfer failure —
  arrived as the generic I/O category (`-5`), message `"I/O error: HTTP
  error: ..."`, in the same bucket as a genuine local disk fault. It now
  carries the missing-data category (`-2`), and the message leads with
  `"Data download failed: "` and names the failing kernel by its URL
  (`GET <url>: ...`) — on every path, the context constructors and
  `download_data` alike. The remedy for it is connectivity, or a pin the
  upstream still serves; it is never the local file repair the old
  category pointed at. A cold install whose pinned kernel had been
  withdrawn used to die minutes into the download sequence with an
  unexplained I/O error.

  Two `-2` shapes now carry a signature a caller can key on: a
  **non-empty** structured missing-files list is always a
  named set of files the directory does not have, with no fetch attempted;
  a message starting `"Data download failed: "` is always a failed
  acquisition naming the URL. (`-2` is the missing-data *category*, so an
  empty list with any other message is one of its other residents — a
  kernel that read but would not parse, a coverage gap — whose message
  states its own remedy.) Both signatures are documented where a caller
  meets them —
  `empyrean_download_data` in the header, `Error::code` /
  `Error::missing_data_files` and `download_data` in Rust, the
  `download_data` docstring in Python. The Rust wrapper also stops
  appending "run `download_data` to provision it" to a failure that *is*
  `download_data`: a remedy that sends the caller back around the loop
  that just failed, blaming whichever core kernel the probe found absent
  when the fetch is why they all are.

- **`EMPYREAN_OFFLINE=1` now binds every data-provisioning entry point.**
  *Behaviour change.* The floor was implemented in one place
  and called from one place — `Context::from_data_dir_with` — so
  `Context::from_data_dir` (the constructor in every README snippet and
  roughly twenty doc examples) and `empyrean::download_data` reached the
  network on a host whose operator had asserted that it must not, with
  no signal that the variable had been ignored. That is the silently-
  ignored assertion the no-hidden-fallbacks rule forbids, and the
  original rationale — "reinterpreting the older constructor would change
  the meaning of pre-existing code" — is answered by the announcement the
  floor already prints whenever it downgrades.

  `Context::from_data_dir` now behaves under the floor exactly as
  `from_data_dir_with(dir, DataDirOptions { refresh: false, .. })`: it
  resolves the Standard tier from the data directory alone and fails
  naming every absent file. The downgrade is announced on stderr naming
  the variable. `download_data` has no offline form — reaching the
  network is the entire call — so under the floor it fails with an error
  naming `EMPYREAN_OFFLINE` and pointing at `refresh: false` (Python
  `refresh=False`, CLI `--no-refresh`) instead of provisioning anyway.

  Callers affected: a pipeline that exported `EMPYREAN_OFFLINE=1` *and*
  relied on `from_data_dir` still downloading now fails with
  `MissingDataFiles` instead. That is the intended meaning of a floor.

  Scope, stated plainly so the variable is not read as more than it is:
  it gates data provisioning, not all outbound traffic. The catalog
  query helpers (`query_sbdb`, `query_horizons`,
  `query_horizons_vectors`, `query_observations`, `query_radar`, and the
  CLI's `query` command and `--object-id` inputs) still reach JPL and the
  MPC, and the C ABI reads no environment variable at all — a C caller
  states the policy in `EmpyreanDataDirOptions`. `offline_floor_is_active()`
  (Rust) is there for a caller that wants to gate its own network work on
  the same assertion.

- **A broken data directory is diagnosed as one.** The Rust wrapper's
  construction-failure probe looked for absent kernels before it looked
  at the directory itself, so a data dir that is a symbolic link not
  resolving to a directory — dangling, pointing at a file, or
  self-referential — made every kernel look absent and always blamed
  `de440.bsp`, with `download_data` as the suggested remedy. The
  underlying failure is `mkdir` returning `File exists (os error 17)`
  (mkdir never follows a trailing symlink), and no download can fix it.
  The directory is now inspected first: an unusable one is reported
  naming the path, the link target when there is one, and the real
  reason, and **no** kernel is named. A path that simply does not exist
  yet is still the ordinary unprovisioned case and keeps its
  `download_data` remedy. Python's kernel-staging `mkdir` grew the same
  guard, raising a `NotADirectoryError` naming the link and its target
  instead of a bare `[Errno 17] File exists`. `empyrean_context_from_data_dir`
  also now records failures with the same structured recorder its
  `_with` sibling uses, and the Rust wrapper's `Context::from_data_dir`
  drains that payload into `Error::missing_data_files` (with code `-2`)
  exactly as `from_data_dir_with` does — so which constructor a caller
  reached a missing-files failure through no longer decides whether the
  error carries the file list.

- **Python time inputs are `Epochs`, and every `Epochs` states its
  scale.** *Breaking.* Every public entry point in the `empyrean` Python
  package that takes a time now takes an `Epochs` table and nothing
  else. A bare list, array, float or numpy scalar is refused at the
  entry point with a `TypeError` that names the fix — not a deprecation
  warning, and never a silent assumption of TDB.

  The scale-pinned carve-outs are unchanged and stay plain floats,
  because their scale is fixed by definition rather than by the caller:
  columns named `mjd_tdb`, arguments named `epoch_mjd_tdb`, and the
  `epoch` column on the four coordinate tables, which is MJD TDB. That
  column is one you read rather than a time you hand in; converting it
  for reuse is `Epochs.from_mjd(..., scale="tdb")`, or
  `Epochs.from_orbits(orbits, offsets)` which offsets and tags in one
  step.

  A Modified Julian Date is a clock reading, not an instant. `61000.5`
  read as UTC and `61000.5` read as TDB name two moments about 69
  seconds apart, and that gap has grown with every leap second since
  1972. Which one a caller meant is a modelling statement, and the old
  signatures — `epochs: Epochs | np.ndarray | Sequence[float]`, with
  arrays taken as TDB — let a call site inherit that statement instead
  of making it. Sixty-nine seconds is not a rounding error. Mislabelling
  one scale as the other displaces a heliocentric state along track by
  \(|v| \times 69.18\,\text{s}\) — about 1460 km for a body at 2 AU
  (21.1 km/s) and about 2060 km at 1 AU (29.8 km/s) — before any
  encounter amplifies it; an object crossing the Earth's sphere of
  influence covers roughly 350 to 1040 km in that time, at a geocentric
  5 to 15 km/s.

  Thirteen signatures change: `propagate` and `BuiltSystem.propagate`,
  `get_states`, `get_observer_states`, `Observers.from_code` /
  `from_codes`, `query_horizons`, `compute_impact_probabilities` and
  `compute_b_planes` (whose `end_epoch` is now a length-1 `Epochs`
  rather than a float), and `index_at` / `up_to` on both
  `StateSensitivities` and `ObservationSensitivities`. To migrate, wrap
  the values you already had and say what they were — they were TDB:

  ```python
  # before
  empyrean.propagate(orbits, [61000.5, 61010.5])
  # after
  empyrean.propagate(orbits, Epochs.from_mjd([61000.5, 61010.5], scale="tdb"))
  ```

  `Epochs.from_mjd` and `Epochs.from_jd` accordingly **require**
  `scale`; it no longer defaults to TDB. `Epochs.linspace` and
  `Epochs.arange` require it as a keyword. `Epochs.now` keeps its
  `"utc"` default, because there the operation names its own clock, and
  `Epochs.from_iso` keeps its output-scale default, because an ISO
  timestamp's trailing `Z` already states the input's scale.

  Columns named `mjd_tdb`, and the arguments named `epoch_mjd_tdb` that
  mirror the **C ABI's** flattened fields (`PlannedObservation.optical` /
  `.radar`, `query_horizons_vectors`), are unchanged: there the name pins
  the scale, so nothing is left unstated. The Rust forms of those same
  constructors take a typed `Epoch` instead — the flattening is the C
  boundary's, not a divergence. Output tables are unaffected.

  The Rust channel keeps `f64` times, and its time parameters name their
  scale explicitly — every one is either a typed `Epoch` that carries
  its own `TimeScale` or a parameter named `*_mjd_tdb`, and the three
  `empyrean-cli` flags that take a time (`propagate --epoch`,
  `ephemeris --epoch`, `query horizons-vectors --epoch-mjd-tdb`) all name
  MJD TDB in their help text. An audit of
  every public function in `empyrean/src` found no ambiguous time
  parameter, so no signature changed there.

- **The time-scale conversions are cross-validated against astropy.**
  `Epochs.to_tdb` / `to_utc` are now checked against astropy's ERFA path
  across four regimes — the modern era, every leap-second boundary,
  the pre-1972 "rubber second" era, and epochs past the last tabulated
  leap second. Off leap-second days the two agree **bit for bit**, so
  the tests assert exact equality rather than a tolerance, and the
  leap-second tables are compared entry for entry (27 days, identical)
  so that either side falling behind IERS fails loudly instead of
  drifting quietly. astropy is a test-only dependency; no package code
  imports it outside the existing optional `Epochs.from_astropy` /
  `to_astropy` interop.

  The comparison also corrects the documentation: the TT↔TDB conversion
  carries the **full periodic** Fairhead & Bretagnon (1990) series, not
  the secular-only truncation the docstrings claimed. The measured
  TDB−UTC offset varies by 3.3148 ms peak-to-peak over the six-year grid
  the test samples (MJD 60300–62500), matching
  astropy's to the microsecond.

  The comparison surfaced one genuine defect, which this release
  **documents rather than fixes**: on the 27 UTC days that contain a
  leap second (and on pre-1972 rubber-second days), a *fractional* MJD
  converts as if the day were 86400 s long rather than 86401, so the
  error ramps linearly from zero at 00:00 to a full second at 24:00 —
  900 ms at 21:36, on every affected day. Midnight boundaries and every
  other day are exact, and no other regime is affected. It is pinned by
  a strict-`xfail` test that names its magnitude and turns red the
  moment the behavior changes, so it cannot be resolved silently. The
  fix is engine-side and is not in this release.

- **Struct sizes and the two shrinks.** Nine frozen structs change size
  — seven grow, two shrink. The seven: `CoordinateState` by the border
  (360 → 512), `EmpyreanOrbit` by the carrier arrays and then the
  photometric-covariance pair (648 → 832 → 912),
  `EmpyreanPropagatedState` by `orbit_cov` (2392 → 2576),
  `EmpyreanNonGravParams` by the DT variance pair (160 → 176),
  `EmpyreanObservatoryConfig` by the visibility fields (40 → 64), and
  `EmpyreanODResult` by the joint, dispositions, thrust posteriors and
  warnings, then the solver-termination block (7688 → 8128 → 8192) —
  which also grows the
  `EmpyreanODObjectResult` that embeds it (7720 → 8160 → 8224). The two:
  `EmpyreanSolveFor` **shrinks** 8 → 6, and the `EmpyreanODConfig` that
  embeds it shrinks 432 → 424 with it.

  Those two are the exception to a rule every previous version of this
  ABI could state without qualification. Replacing `thrust_segments` (a
  `u32`) with `thrust_dispositions[3]` (three `u8`s) also drops
  `EmpyreanSolveFor`'s alignment from 4 to 1, so every field after
  `solve_for_flags` inside `EmpyreanODConfig` shifts —
  `allow_unbracketed_maneuvers` 392 → 390, `has_photometry` 393 → 391,
  `photometry` 400 → 392 — which is what takes that config from 432 to
  424. **They are the first structs on this ABI to get smaller.** A
  consumer with a hand-mirrored `EmpyreanODConfig` must re-derive its
  whole layout rather than appending to it: keeping the old prefix
  writes `photometry` eight bytes past where the library reads it,
  corrupting it and the two bytes before it with no diagnostic. The
  other seven grow at the tail.

- **The C ABI is now versioned by the distribution release.**
  `EMPYREAN_ABI_VERSION` encodes the distribution's own version as
  `major * 10000 + minor * 100 + patch` and advances with every release
  whether or not any boundary type changed. The scheme **begins with
  0.10.0**, which reports `1000`; every release before it reported the
  retired independent counter instead, whose last published value is 2
  (v0.9.0). Values below 1000 are therefore counter-era, not release
  numbers, and no library has ever reported anything between the two.

  Only the **base** version is encoded — the pre-release suffix is not,
  so `0.10.0-rc.1` and `0.10.0` both report `1000`. The number separates
  one version from another and never a version from its own
  pre-releases, so a boundary type that moves inside a pre-release cycle
  is not caught by the handshake and both sides must be rebuilt
  together. Within a version's pre-releases the installed artifact or
  tag is what identifies the exact build.

  The consequence for consumers is that the number no longer says
  anything about layout: the only reading it supports is equality. A
  difference means a different release — rebuild against that release's
  header, or repoint at the matching engine — and a value that did not
  move is no longer a promise that no struct did. The distribution's own
  release string is not exported; a build is identified by the artifact
  or tag it was installed from, while `empyrean_version_string()` reports
  the engine crates' build provenance instead.

  This release's break is a single batched one; two
  changes are semantic rather than additive and are called out here
  rather than left to be discovered:

  `EmpyreanSolveFor`'s `marsden` / `dt` / `amrat` become the tri-state
  above. `0` and `1` keep their exact former meaning, so `memset(0)` and
  every value an older caller could write are unchanged — but a *new*
  caller writing `2` against a pre-0.10.0 library would hit a bare
  non-zero test and get the axis silently solved, so the boundary
  validates `0 | 1 | 2` strictly and the version handshake is what makes
  a dynamically-loaded mismatch fail at the check rather than in the
  physics. `EmpyreanSolveFor::thrust_segments` (a count) is replaced by
  `thrust_dispositions[3]` (one per declared segment): two counts cannot
  say *which* burn is considered, and a three-segment orbit with only
  the middle burn solved is now a routine case.

  `EmpyreanODResult::thrust_delta_m_per_s` is re-indexed from solved to
  declared segment order, and `thrust_delta_count` becomes the declared
  count. Every per-segment array on the result — Δv, covariance,
  disposition — now shares one index space, and an unsolved segment's Δv
  is NaN-filled exactly as its covariance is. Under the old pairing a
  consumer reading `thrust_delta_m_per_s[i]` beside
  `thrust_correction_covariances[i]` would have attributed a Δv to the
  wrong burn's covariance the moment any segment was considered or
  fixed.

## [0.10.0-rc.1] — 2026-08-15

### Fixed

- **The v0.10.0-rc.0 GitHub release served 0.9.0-era engine binaries.** The
  release pipeline reuses the tarballs prepared by `prepare-release.yml` and
  verifies them against the committed `empyrean-sys/checksums.txt`; the
  Prepare step was not run for rc.0, so the latest prepared tarballs — and
  the committed pins they hash-match — were both from v0.9.0, and the
  fail-closed verification passed on a stale-but-consistent pair. Rust
  consumers of the rc.0 crates build successfully and then fail at the
  first `Context` construction with a missing-symbol error; the PyPI wheels
  are unaffected (they embed their own engine library). rc.1 is a rebuild
  and republish of the same rc.0 library surface — no library-code changes.
- **The release workflow now checks pin currency, not just consistency**:
  it refuses to publish unless `checksums.txt` is stamped for the exact tag
  being released, and unless the header bundled in every served tarball is
  byte-identical to `include/empyrean.h` in the tagged tree.


## [0.10.0-rc.0] — 2026-08-09

C ABI version **3**. Three exported functions change signature, nine are
added, and seven struct sizes change (five grow directly;
`EmpyreanEphemerisConfig` grows by embedding the propagation config, and
`EmpyreanODResult` by embedding the widened acceptability report), so
this release is **source-breaking for C consumers** — recompile against
the version-3 header. Growth is appended at the tail in four of the five
directly-grown structs; the exceptions, spelled out so no binding trusts
a stale layout: `EmpyreanObservationResult` **inserts** `object_id` at
field index 1, shifting every following field by 8 bytes; the two
structs that grow by embedding shift every field after the embedded
member; and the dead `use_stm_cache` byte in `EmpyreanODConfig` gives
its slot to `allow_arc_truncation` (its own entry below). Recompiling
against the new header handles all of it — hand-mirrored layouts must
not assume any prefix survived. The sizes are enumerated under the
`EMPYREAN_ABI_VERSION` entry below.

### Added

- **`empyrean show` — a streaming pager over output artifacts.** Point it
  at a results directory to list the artifacts and pick one, or at a file
  directly; page like `more`, slide a horizontal column window across wide
  tables (a covariance block alone is 45 columns), filter rows, and pipe
  it — non-interactive output is a plain aligned stream that composes
  with `grep` and `head`. Streams parquet by record batch, CSV and JSON
  by row: constant memory at any file size. `--limit`, `--columns`,
  `--no-header`, `--full-precision`.

- **Strict-offline context construction.** A context can be built with
  the network switched off: it resolves the tier's kernel set from the
  data directory alone and fails, **naming every absent file**, if any is
  missing. There is no try-the-network-and-tolerate path and no
  degrade-to-a-lower-tier path — an offline context either has the full
  requested tier on disk or it does not get built. Available on every
  channel: `empyrean_context_from_data_dir_with(dir, options)` with the
  new `EmpyreanDataDirOptions { refresh, tier }` in C (a `NULL` options
  pointer is exactly the old constructor), `Context::from_data_dir_with`
  with `DataDirOptions` in Rust, `initialize(..., refresh=False)` in
  Python, and the global `--no-refresh` flag on the CLI.
- **The absent files come back as a list, not as prose.** A strict-offline
  failure carries every missing filename as structured data rather than
  one long message a caller has to split on a separator a filename may
  itself contain: `empyrean_missing_data_files()` /
  `empyrean_missing_data_files_free()` in C, `Error::missing_data_files()`
  in Rust, and a `missing_data_files` attribute on the `FileNotFoundError`
  Python raises. The list is complete — every file the tier needs and the
  directory lacks, not just the first one hit.
- **`EMPYREAN_OFFLINE=1` as a floor.** Set in the environment, it
  downgrades a requested `refresh` to off and says so on stderr. It is a
  floor, never an override: it can only ever *remove* network access, so
  a machine that must not reach the network cannot have that decision
  reversed by a library call. Only the exact value `1` asserts it.
  Applied at the Rust wrapper layer; the C ABI itself reads no
  environment variable. `empyrean::offline_floor_is_active()` reports
  whether it is in force, for callers that do network work of their own
  before building a context — the CLI uses it so `empyrean init` skips
  its kernel download under the floor instead of covering only the load.

  **Where it binds, exactly.** `Context::from_data_dir` does **not**
  consult it: reinterpreting the older, options-less constructor would
  change the meaning of code written before the variable existed, so a
  Rust service calling it reaches the network regardless. Every other
  channel does — `Context::from_data_dir_with`, Python's `initialize()`
  (which now routes through that constructor, a behaviour change on the
  default path), and every CLI command including `init`'s pre-context
  download. Reach for `from_data_dir_with` when the variable should
  apply.

  The floor downgrades **every** requested `refresh: true`, including one
  written by hand: `refresh` is a plain `bool` mirroring the engine's own
  options bag, so "defaulted" and "explicit" are not distinguishable
  states to branch on. A process that genuinely must reach the network on
  such a machine unsets the variable for itself. Every downgrade is
  announced on stderr.
- **`empyrean_download_data` — provisioning without a context.**
  `download_data` used to build a full Standard-tier context and discard
  it just to trigger the kernel fetch. The C ABI now exports the
  engine's provision-only path directly; the Rust wrapper routes through
  it with an unchanged public signature, and Python inherits the same
  chain. On a warm, complete directory it issues only the staleness
  checks and downloads nothing; on failure the structured missing-file
  list is available through `empyrean_missing_data_files`.
- **The C ABI writes fit summaries.**
  `empyrean_fit_summary_write_parquet` / `_csv` / `_json` take an
  `EmpyreanFitSummary` array and emit the same per-object fit-summary
  artifact the CLI writes, so a C consumer is not the one channel that
  cannot produce it.
- **Ephemeris overlap policy.** `EmpyreanPropagationConfig` gains
  `ephemeris_overlap_policy`, selecting what the engine does when a target
  coincides with one of its own perturbers:
  `EMPYREAN_EPHEMERIS_OVERLAP_POLICY_SUBSTITUTE_SPK` (0, the historical
  behaviour, and what a `memset(0)` config still means) or
  `EMPYREAN_EPHEMERIS_OVERLAP_POLICY_EXCLUDE_AND_INTEGRATE` (1). The
  second is what generating an ephemeris for an SB441-N16 body (1 Ceres,
  2 Pallas, 4 Vesta, …) at Standard tier requires — without it the engine
  substitutes the body's own SPK states, produces no dense trajectory, and
  the call fails. An unrecognized value is refused by value rather than
  defaulted. Reachable on every channel that carries a propagation config:
  `PropagationConfig::ephemeris_overlap_policy` / `EphemerisOverlapPolicy`
  in Rust, and `PropagationConfig(ephemeris_overlap_policy=...)` taking
  `"substitute_spk"` / `"exclude_and_integrate"` in Python. It is **not**
  on the CLI, which exposes no sibling propagation knobs on the commands
  that would need it; `empyrean ephemeris` for an SB441-N16 body has no
  in-CLI remedy and must go through one of the other three channels.

  Overlap *detection* is what decides whether the policy is consulted, it
  is on by default, and the engine suppresses it entirely whenever the
  exclusion list is non-empty — so setting `EXCLUDE_AND_INTEGRATE`
  alongside an explicit `excluded_perturbers` entry does nothing. Use one
  or the other. The detection toggle itself is not exposed at any
  distribution layer.
- **The sampling uncertainty methods, wired through.** `SIGMA_POINT` and
  `MONTE_CARLO` are honored on `propagate` — previously they were
  accepted and silently ignored — and `generate_ephemeris` now rejects
  them **by name** with a typed error rather than ignoring them. The
  adaptive Gaussian mixture joins the method set as
  `EMPYREAN_UNCERTAINTY_MIXTURE` (`5`, a new constant with no
  struct-layout change), and the impact-probability tables carry the
  `ip_agm` / `ip_mc` columns those methods produce.
- **The engine capabilities arriving with the empyrean-core v0.10.0
  pin.** Joint optical + radar orbit determination — radar delay and
  Doppler fold into escalated fits through a deterministic continuation,
  delivered only at true weight. The co-orbital initial-orbit-
  determination lane for Earth-resonant objects, on by default with its
  own config switch. Full-arc comet fits that escalate to the
  non-gravitational model instead of structurally truncating
  apparitions. Five new per-observation rejection codes —
  `EMPYREAN_REJECTION_NON_FINITE_CHI2` (`10`), `_MISSING_JACOBIAN`
  (`11`), `_SPACECRAFT_KERNEL_MISSING` (`12`),
  `_OBSERVER_CONSTRUCTION_FAILED` (`13`), `_NEVER_ABSORBED` (`14`).
  Nightly de-weighting follows Vereš, Farnocchia, Chesley & Chamberlin
  (2017) under the VFCC2017 preset, with the Carpino, Milani & Chesley
  (2003) rejection defaults at the papers' values. And the engine now
  refuses to run without all three Earth-orientation kernels —
  historical, high-precision, and long-term predict — with epochs before
  the historical floor falling back to the analytic IAU model behind a
  loud accuracy statement.
- **Observer states in a caller-chosen basis.** Observatory-code lookups
  can be returned in any supported `(frame, origin)` rather than only the
  ICRF / SSB construction basis — `frame` / `origin` arguments on
  `empyrean_get_observers`, `Context::get_observers`,
  `Observers.from_code` / `from_codes`, and `get_observer_states`. ICRF /
  SSB remains the default and is returned untransformed, bit for bit;
  it is still what ephemeris generation and orbit determination require.
  Each returned row carries the basis it is actually expressed in, read
  off the state rather than echoed from the request.
- **Covariance-quality detail.** `EmpyreanTaggedCovariance` gains
  `quality_kappa_state` and the `EMPYREAN_COVARIANCE_QUALITY_EXPANSION_SUSPECT`
  verdict, so a covariance that is definite but whose expansion is not
  trustworthy is reported as such instead of passing as clean.
  Chain/orbit count and sample-row epoch mismatches get their own error
  codes (`EMPYREAN_TAGGED_COV_CHAIN_ORBIT_COUNT_MISMATCH`,
  `EMPYREAN_TAGGED_COV_SAMPLE_ROW_EPOCH_MISMATCH`) rather than being
  collapsed onto a shared one — the two have different remedies.

### Changed

- **BREAKING — the weighting configuration is honored as written.**
  Preset `NONE` means none; user-supplied layers insert ahead of the
  preset chain instead of behind it; malformed values meet typed errors
  instead of silent clamps or `obs_code` repairs. A zero-initialized
  `EmpyreanWeightingConfig` / `EmpyreanDebiasingConfig` now means
  **disabled** — the production defaults (VFCC2017 weighting, EFCC2020
  debiasing) must be requested explicitly rather than being what
  `memset(0)` silently selected.

- **A tuned `Auto` uncertainty spec is accepted on the impact path.** The
  same dataclass `propagate` takes now lowers through
  `compute_impact_probabilities` / `compute_b_planes` with its κ
  thresholds honored, instead of raising `unsupported method spec`. The
  remaining unsupported-spec error names what the path accepts.

- **BREAKING — orbit determination is batch-first at every layer.**
  `determine` groups its observations by ADES object identifier and fits
  **every** object, returning one result per object instead of one result
  per call. Previously it ran the same batch internally and then returned
  a single fit — "the first acceptable one, else the first" — so an
  N-object arc silently discarded N−1 fits and the caller had no way to
  know it. Fitting one object is now the one-entry case of the batch
  call, not a different call.

  The batch keeps the main name at each layer:
  `empyrean_determine` writes an `EmpyreanDetermineResults` table of
  `EmpyreanODObjectResult` slots (each carrying its `object_id` and
  either the full `EmpyreanODResult` or a typed failure), released with
  the new `empyrean_determine_results_free`; `Context::determine` returns
  `DetermineResults` with iteration, `len`, by-object lookup, and an
  `into_single()` that unwraps the one-object case and **refuses** —
  naming the objects — rather than choosing among several; Python's
  `determine` returns `.orbits` / `.summary` / `.residuals` and indexes
  by object identifier, with `single()` as the same loud one-object
  convenience.

  A failed object never aborts the batch and never disappears: it is a
  slot with `delivered = 0`, an error string, and an
  `EMPYREAN_OD_FAILURE_*` classification. Its embedded result is
  NaN-poisoned — every float NaN, every enumerated code `-1`, every
  pointer null — so a caller that skips the `delivered` check gets an
  obviously invalid record rather than a plausible all-zero fit. A batch
  that delivers nothing at all returns the distinct
  `EMPYREAN_DETERMINE_NONE_DELIVERED` (`-4`) and **still populates** the
  table, which the caller must free. Seed orbits that matched no
  observation group come back in `unmatched_orbit_ids` rather than being
  dropped.
- **BREAKING — the CLI's `determine` writes per-object outputs.**
  `fitted_orbit.<ext>` (always exactly one row, `orbit_id = "fitted"`,
  no object identity) becomes `fitted_orbits.<ext>` — one row per
  delivered object, keyed by its ADES designation. Two artifacts join it:
  `fit_summary.parquet` **and** `fit_summary.csv`, always both, with one
  row per *input* object whether or not it produced an orbit (its
  convergence, RMS, acceptability verdicts, the four extrapolation gate
  axes, and on failure the reason); and `residuals.<ext>`, which gains an
  `object_id` column so a flat table across a batch stays attributable.
  stderr becomes a per-object table with the failures listed in full at
  the end. The exit code is the batch's verdict: `0` only when every
  object delivered, `3` when some did, `4` when none did.
- **BREAKING — the residual writers emit the whole residual surface.**
  `residuals.{parquet,csv,json}` carried five columns — RA / Dec
  residual, χ², probability, selected — out of the thirty-six the
  in-memory record holds. Everything else was computed and then dropped
  at the file boundary: `obs_id` (so the file had no join key at all),
  `object_id`, the observatory code, catalog and epoch, the entire
  rejection attribution (reason, criterion, threshold, effective
  threshold, information loss), the influence diagnostics, the
  along/cross-track decomposition, and the radar block. All thirty-six
  now reach disk in all three formats.

  The three formats are emitted from one column table, so they cannot
  disagree about what a residual file contains. Values are encoded per
  format where the format forces it: a non-computable number is a
  literal `NaN` in CSV and `null` in JSON, which has no NaN literal.
  `rejection_reason` and `radar_kind` are written as names rather than
  integer codes, matching the Python `ObservationResults` columns.
- **BREAKING — orbit CSV carries the full column set.** `--format csv`
  wrote 20 columns and **no covariance**, against parquet's 82 — a
  silently lossy format choice. The CSV path now goes through the same
  engine writer the parquet path uses, so the two emit an identical
  82-column schema (state, covariance, non-grav including `dt` and its
  variance, photometry, SRP), and a batch carrying a wide
  cross-covariance the row schema cannot express is refused rather than
  written short. The reader follows: it keeps the Marsden A1/A2/A3 block
  that the previous CSV reader dropped.
- **Python residual writers marshal the whole table.** `write_residuals_*`
  passed five columns across the boundary and let the rest default, so a
  residual file written from Python would have had the new columns and
  no content in them. Every column of `ObservationResults` now crosses,
  and `rejection_reason` round-trips by name.
- **The acceptability report carries the four extrapolation gate axes.**
  `EmpyreanAcceptabilityReport` (and its Rust / Python mirrors) grew
  `selection_fraction_*`, `selected_arc_coverage_ok` /
  `selected_arc_days_value` / `selected_arc_fraction_*`,
  `trailing_gap_*`, and the reserved `radar_fit_ok` tri-state — always
  `-1` / not-evaluated today, since radar-fit acceptability is not yet
  assessed — alongside the existing `fractional_sigma_a_*`. The four
  gate axes are what `extrapolation_acceptable` ANDs together on top of
  `fit_acceptable`, so a caller can now report
  *why* a fit is not safe to propagate — a heavily pruned arc, a
  selected span that no longer covers the requested one, or a rejected
  recent tail — rather than only that it is not. Every `f64` in the
  report is NaN when the quantity could not be computed; the `_ok`
  booleans are always valid.
- **BREAKING — `empyrean_transform_coordinates` is now the batched form.**
  It takes an array of states and an output array
  (`states`, `num_states`, `states_out`, all caller-owned) and transforms
  the whole batch in one call; the previous single-state shape is
  unchanged but renamed `empyrean_transform_coordinates_single`. The
  batched form carries the main name because a whole table going to one
  target basis is the common call, and one call is one error instead of
  `N`. Element `i` of a batch is **bit-identical** to the single-state
  call on `states[i]`, so this is a call-shape choice and never a
  numerical one — see the Python entry below for what it does and does
  not buy in wall-clock. Failures are fail-fast and index-attributed —
  the message names the offending element and `states_out` is left
  untouched, so there is never a partially-written output array. The two
  return codes are split by *what went wrong with the call*, not by where
  the failure happened: `-1` means the arguments are wrong (a null
  pointer, an unresolvable target basis), `-2` means element `i` failed,
  whether it was malformed on the way in, refused by the engine, or
  unmarshalable on the way out. Mirrored
  as `Context::transform_coordinates` (slice) and
  `Context::transform_coordinates_single` in Rust. C callers of the old
  scalar function change the name; Rust callers of `Context::transform`
  change to `transform_coordinates_single`.
- **BREAKING — `empyrean_get_observers` gained `frame` and `origin`
  parameters**, widened in place rather than given a sibling entry point,
  and `EmpyreanObserver` grew `frame` / `origin` tail fields (72 → 80
  bytes; every prior offset unchanged). Passing `0` / `0` is the
  construction basis and exactly the old behaviour, so a `memset(0)`
  request and an untouched consumer are unaffected beyond the recompile.
  `Context::get_observers` takes the two arguments in Rust; `Observer`
  gains the matching fields.
- **BREAKING — `EmpyreanODConfig` loses `use_stm_cache`, gains two
  axes.** The STM-cache knob is dead engine-side, so the field was a
  control that did nothing; it is removed rather than left as a lie.
  In its place the config exposes `allow_arc_truncation` (forbid the
  outward-expansion pipeline from truncating a sub-arc it cannot fit, so
  such an arc fails loudly instead of delivering the reconcilable part)
  and `coorbital_enabled` (master switch for the co-orbital IOD lane).
  Both are tri-state at the C ABI — negative means "engine default" — so
  a zero-initialized struct is never read as a deliberate "off". The
  engine's radar-annealing and linear-cache policies are solver policy
  rather than fit definition and stay at their defaults with no C knob.
- **BREAKING — `EMPYREAN_ABI_VERSION` is now 3.** Bumped once for the
  whole batch of changes above. Seven struct sizes change:
  `EmpyreanPropagationConfig` grew by `ephemeris_overlap_policy`
  (288 → 296 bytes), `EmpyreanEphemerisConfig` by embedding it
  (312 → 320) — easy to miss, since it gained no field of its own —
  `EmpyreanObserver` by the basis fields (72 → 80),
  `EmpyreanTaggedCovariance` by `quality_kappa_state` (520 → 528),
  `EmpyreanObservationResult` by `object_id` (264 → 272), and
  `EmpyreanAcceptabilityReport` by the four gate axes (120 → 208), which
  also grows the `EmpyreanODResult` that embeds it (7600 → 7688). Growth
  is at the tail except where called out: `object_id` is inserted at
  `EmpyreanObservationResult` index 1 (every following field shifts by
  8 bytes), the embedding growers shift everything after the embedded
  member, and the `use_stm_cache` slot is repurposed per its own entry.
  The constant space also grows: `EMPYREAN_UNCERTAINTY_MIXTURE` (`5`)
  and the five rejection codes `10`–`14` listed in their entries above.

  `empyrean-sys` now **enforces** the handshake the header has always
  documented: it calls `empyrean_abi_version()` the moment it opens
  `libempyrean` and panics, naming both versions and the resolved path, if
  the loaded engine disagrees. `dlsym` matches on symbol name alone, and
  ABI 3 is the first version to change the parameter list of an existing
  exported function, so a stale engine no longer merely returns wrong
  values — it reads a caller's integer as an out-pointer. C consumers
  should make the same check at load.
- **Python `transform_coordinates` crosses the FFI once per table.** The
  binding used to walk the table and call the single-state entry point
  once per row; it now marshals the whole table and makes one batched
  call. The Python surface is unchanged — still table-in, table-out — and
  the results are bit-identical row for row. Measured against the old
  shape it is ~17% faster from a thousand rows up and indistinguishable
  at one row: the engine's gravitational-parameter and origin-shift memos
  are scoped to the context, so they already amortized across successive
  single-state calls, and what the batch saves is the per-call boundary
  crossing. Failures are now attributed to the offending row.
- **CLI: a global `--no-refresh`.** Accepted alongside `--data-dir` on
  every context-building command. A command that would otherwise hand its
  work to a running daemon runs in-process instead when the flag is set:
  the daemon's context was built once, under its own options, and cannot
  honour a strict-offline request retroactively — serving it anyway would
  ignore the flag without saying so. On `init` the flag turns the command
  into a verifier: it downloads nothing and reports exactly which files
  the data directory is missing. `EMPYREAN_OFFLINE=1` reaches all of the
  same places, `init`'s download included.

### Fixed

- **The six observation-sensitivity rows are named constants at every
  layer** rather than an undocumented ordering a consumer had to know.
- **Photometry rides the fitted orbit.** A `determine` result carries
  the arc's fitted photometry on the orbit itself, so a downstream
  ephemeris predicts apparent magnitudes instead of returning none.
- **A seeded fit delivers under the seed's identity.** Supplying
  `initial_orbits={"my-name": orbit}` labels the fitted orbit
  `"my-name"` again, as documented — the batch rework had returned the
  ADES designation instead. Batch indexing is unchanged; only the fitted
  orbit's own identity is relabelled.
- **`read_ades` resolves file paths on the Rust wrapper.** The
  documented path-or-content detection handed the path itself to the
  content parser, so `empyrean determine <file>` failed parsing its own
  argument as MPC80.

- **`Epochs.to_iso` no longer relabels time scales.** The `scale`
  keyword was documented as cross-scale formatting but implemented as a
  source reinterpretation, so `to_iso(scale="utc")` on TDB epochs
  printed the TDB clock under a UTC label — 69 seconds wrong, silently.
  The method always emits UTC wall-clock for the stored instant; a
  mismatched `scale` argument now raises with directions to convert
  first.
- **Absent impact probabilities are Arrow nulls.** In the
  possible-impacts events table they marshaled as NaN while the
  dedicated IP tables used nulls, so an `is not None` gate never fired.
  The typed `Impacts` table also gains the body-relative
  `relative_velocity` column the flat surface already carried.
- **`compute_stm` reaches the engine on the ephemeris path.** The C-ABI
  ephemeris-config converter hand-rolled its narrow config instead of
  routing through the shared propagation converter, so every
  propagation-level knob it did not happen to copy was silently
  discarded — `compute_stm` above all, on **both** the one-shot and
  handle-based entry points. A caller that asked for observation
  sensitivities on an orbit with no covariance got a clean success code,
  no warnings, and no partials. The converter now routes through the
  shared one and narrows field by field with no defaulting tail, so a
  knob added upstream breaks the build rather than starting a fresh
  silent drop. `excluded_perturbers_naif`, `num_threads`, the
  `ephemeris_overlap_policy` above, and the whole `advanced` block were
  dropped by
  the same defect and are fixed with it. The two blocks ephemeris
  generation genuinely cannot honour — `events` and `diagnostics` — are
  now **refused by name** rather than accepted and ignored.
- **A non-default observer basis returned states instead of a caught
  panic.** The first cut of the widened `empyrean_get_observers`
  marshaled through accessors that assert ICRF / SSB, so every
  non-default request unwound into the FFI boundary and surfaced as
  error code `-99`.
- **Documented contracts that described the bug.** The Python
  `EphemerisResult.sensitivity` docs, the sensitivity-table error
  messages, and the Rust `PropagatedState::stm` docs all said partials
  require an input covariance. They require a *traced STM*, which an
  input covariance produces and which `compute_stm` also produces on its
  own. Corrected across the wrapper and the Python package.
- **Python observation-sensitivity rows are keyed on the caller's ids.**
  The sensitivity table carried the C ABI's synthetic `"orbit_0"` while
  the ephemeris table beside it carried the real `orbit_id`, so the
  documented per-chain filter — `sens.select("orbit_id", oid)` — returned
  an empty table for every real orbit id, and `object_id` was always
  null. Both are now recovered from the caller's input the same way the
  ephemeris rows already were.
- **Coordinate-state conversion failures surface.** The internal
  coordinate-state converter used on the OD-session and orbit-write paths
  is now fallible and its failures are propagated, rather than a sentinel
  value being substituted for a state that could not be converted.
- **A short batch-transform result can no longer be read back as data.**
  The C batch wrote its output by zipping the engine's result against the
  caller's array, so a result shorter than `num_states` would have stopped
  early and still returned success — leaving the tail of `states_out`
  whatever it was, which for a zeroed array is a perfectly valid
  Cartesian / ICRF / SSB state at MJD 0. The row count is now checked
  against the input before anything is written.
- **Python `generate_ephemeris` no longer substitutes observer geometry.**
  A failed observatory-code lookup — an epoch outside the loaded BPC's
  coverage, an unknown code — fell back to the caller's own
  position/velocity columns with `observing_night = -1`, returning
  astrometry computed from stale geometry with a clean success, no
  warning, and the nightly grouping the OD weighting depends on silently
  discarded. The lookup's error now propagates. The observer table's
  state columns are no longer sent across the boundary at all: every
  observer is recomputed from its (code, epoch), so there is one source
  for those numbers rather than two.
- **`ExpansionSuspect` covariances reach the Rust and Python layers.**
  The wrapper's tagged-covariance reader had no arm for the new quality
  tag and rejected the whole record with "unknown covariance quality
  tag: 3"; `quality_kappa_state` was never read. Both are now carried
  through, as `CovarianceQuality::ExpansionSuspect { kappa_state }` in
  Rust and as a `quality_kappa_state` column plus an `expansion_suspect`
  member of `CovarianceQuality` in Python.
- **The ephemeris config's Python docs no longer describe the bug they
  were written to fix.** `EphemerisConfig` still claimed that "every
  propagation-side knob" is set on the embedded `PropagationConfig`, a
  sentence false in both directions: `events` and `diagnostics` are
  hard-refused, and neither `excluded_perturbers` nor
  `ephemeris_overlap_policy` — the two knobs that decide whether an
  SB441-N16 ephemeris works at all — was mentioned. Rewritten to the
  explicit list.
- **The events / diagnostics refusal is a `ValueError` in Python.** It
  reached the caller as a `RuntimeError` from the FFI marshaling step,
  while the unsupported-`uncertainty_method` rejection on the same call is
  documented as raising `ValueError`. Both are caller mistakes and both
  now raise the same class.
- **`empyrean-sys`'s generated shims were double-encoded.** A
  regeneration wrote the file through a Latin-1 round trip, so every
  em-dash, ellipsis and Greek letter in its doc text — the docs.rs surface
  of the whole v3 API — rendered as mojibake. Nothing that compiles the
  crate reads doc text, so no gate saw it; a test now checks both
  generated files for the byte pattern. `shims.rs` is also generated
  mechanically from `bindings.rs` now, so the two cannot drift in doc text
  or signature, and the exact `bindgen` invocation is recorded at the top
  of `bindings.rs`.

## [0.9.0] — 2026-07-21

The complete output surface: every value the engine computes now crosses
the C ABI (empyrean-core v0.9.2, villeneuve v1.20.2, scott v1.15.0).
C ABI version 2 — struct shapes grew by appending fields, so ABI-1
consumers must recompile against the version-2 header.

### Added

- **Ephemeris uncertainty outputs.** Each ephemeris row carries the 6×6
  sky-plane covariance over (ρ, RA, Dec) and their rates (AU / degree
  units), and the aberrated (light-time corrected) barycentric ICRF
  Cartesian state at the photon-emission epoch with its own 6×6
  covariance — populated whenever the input orbit carries a state
  covariance, never zero-filled. A generate call also returns run-level
  non-fatal **generation warnings** (e.g. an Earth-orientation kernel
  coverage gap handled by the analytic IAU 2006 fallback, or a row
  whose sensitivity chain was skipped), on both the one-shot and
  handle-based paths.
- **Per-observation OD diagnostics.** Residual rows carry radar
  delay / Doppler residuals (observed − predicted in seconds / hertz,
  with χ², degrees of freedom, survival probability, and combined
  variance), the D-optimality information loss on removal (+∞ marks an
  indispensable observation), and the along/cross-track covariance
  off-diagonal completing the 2×2.
- **Covariance trust verdict.** `determine` results carry an
  event-aware verdict on the delivered covariance: trusted;
  encounter-intervenes (naming the intervening close approach or
  high-nonlinearity crossing, and whether a second-order state-only
  correction can recover it); or weakly-determined for wider-than-state
  fits. Absence of a verdict is not trust — it means no gate ran.
- **Photometry drop report.** Magnitudes whose band has no adopted
  V-band conversion are excluded from the photometric fit, counted
  (`n_mags_dropped_unconvertible`), and their distinct band codes
  listed (`dropped_bands`); the observations' astrometry is unaffected.
  The band→V table itself gained the modern two-character ADES codes
  (Johnson-Cousins, Sloan, Pan-STARRS, LSST, ATLAS).
- **Impact-probability detail.** Each record carries the geodetic
  impact point (latitude / longitude / altitude on the body's reference
  ellipsoid, when a surface projection is available), the Monte-Carlo
  95% binomial confidence half-width, the second-order corrected mean
  miss distance with its 1σ uncertainty and skewness, the
  closest-approach distance gradient and 6×6 Hessian with respect to
  the initial state, and the adaptive Gaussian-mixture component count.
- **Plan evaluation outputs (C ABI).** Radar candidates report the
  effective SNR (linear power ratio), one-way range (km), measurement
  mode, and link-budget provenance notes; plan results carry the
  predicted optical ephemeris (epoch MJD TDB, RA, Dec per optical
  candidate).
- **Basis-tagged mixture components (C ABI).** Each Gaussian-mixture
  component carries the reference frame and center-body origin its mean
  and covariance are expressed in.
- **Output-integrity tests.** New finiteness contracts assert that
  analytic uncertainty outputs are populated with finite values — never
  silently all-NaN — alongside the expanded no-silent-drops guards.

### Changed

- `EMPYREAN_ABI_VERSION` is now **2**. Fields are only ever appended,
  never reordered or removed; recompile against the version-2 header.
- The aberrated-state rows in the Python ephemeris table are stamped at
  the photon-emission epoch (observation epoch − light time), matching
  the state they carry.
- Covariance sub-tables with mixed per-row presence now carry genuinely
  null rows where no covariance exists, rather than NaN-valued rows.

### Fixed

- `generate_ephemeris` shipped an all-NaN sky covariance in
  v0.9.0-rc.0 even when the input orbit carried a finite covariance —
  the marshaling dropped it at the C boundary. Fixed end-to-end across
  every channel.
- Session OD paths now explicitly zero every owned-pointer surface they
  do not populate, so freeing a session result never touches
  uninitialized caller memory.
- A clean ephemeris re-save into a reused directory removes a stale
  `warnings.json` instead of attributing old warnings to new data.

## [0.9.0-rc.0] — 2026-07-20

Wide-parameter orbit determination and post-OD photometry, at API parity
across every channel (empyrean-core v0.9.1, villeneuve v1.20.1, scott
v1.14.1).

### Added

- **Wide-parameter OD fitting.** `determine` / `refine` can solve a wider
  parameter vector than the state plus Marsden non-grav: the cometary
  outgassing time delay **DT**, SRP **area-to-mass**, and impulsive
  **thrust Δv** segments, each differentiated analytically by the
  hyperdual integrator. Requested through the wide solve-for surface on
  every channel. DT / AMRAT / thrust are refine-path solves — the input
  orbit carries the prior that opens the parameter, and a requested
  parameter with no prior errors loudly rather than returning a zeroed
  column.
- **SRP area-to-mass (AMRAT) force slot on the input orbit.** A first-class
  solar-radiation-pressure slot — additive with the Marsden non-grav — is
  now carried on every input path (the C `EmpyreanOrbit`'s `has_srp` /
  `srp_amrat` / `srp_cr` / `srp_amrat_variance`, the Rust wrapper's
  `Orbit.srp`, the Python `orbits.srp` `SRPParams` table, and the CLI's
  `--amrat` / `--cr` / `--amrat-variance`). SRP is never value-inferred —
  an explicit switch enables it — and a finite `amrat_variance` both opens
  and priors the AMRAT column in a `StateAndAMRAT` /
  `StateAndNonGravAndAMRAT` refine. A fitted orbit carries its absolute
  AMRAT (and fitted posterior variance) back out for a lossless re-feed.
- **SBDB queries carry SRP.** `query_sbdb` now populates `orbits.srp.amrat`
  from JPL's fitted area-to-mass, so an SBDB-sourced orbit round-trips its
  area-to-mass into propagation and re-feed. Previously the fitted SRP force
  was dropped (`srp.amrat` came back null) for the objects JPL fits an
  area-to-mass for — e.g. 101955 Bennu (2.636e-6 ± 1.908e-7 m²/kg).
- **Tagged solved covariance.** OD results carry a solved covariance whose
  parameter identities travel with the matrix, so a caller reads a fitted
  parameter's variance by its slot (DT, AMRAT, each thrust component)
  instead of guessing column order. Populated identically across the Rust,
  C, Python, and CLI channels.
- **Post-OD photometry.** An optional photometric fit recovers the
  absolute magnitude H and phase-function slope from the observation
  magnitudes once the orbit is solved, climbing a model ladder (H-only →
  HG12 → HG1G2) to the richest model the arc's phase-angle coverage
  supports, with an honest 1σ on H from its parameter covariance.

### Changed

- **Python `model='srp'` is rejected loudly.** The SRP force now lives on
  its own `orbits.srp` `SRPParams` table (area-to-mass + `Cr` + prior
  variance); `NonGravParams` is Marsden-only. Passing `model='srp'` (or a
  non-null `cr`) on `NonGravParams` now raises with a migration pointer
  rather than being silently reinterpreted as an inverse-square radial
  force — any prior `model='srp'` results were computed as Marsden-radial
  and are invalid.
- **C ABI grew (recompile required).** `EmpyreanOrbit` and `EmpyreanODResult`
  gained the SRP input / re-feed fields, so their `sizeof` changed; C
  consumers and `empyrean-sys` callers must recompile against the
  v0.9.0-rc.0 header (ABI version 1). `empyrean_abi_version()` reports 1.
- **Engine.** Binds empyrean-core v0.9.1 (villeneuve v1.20.1, scott
  v1.14.1), which shares one force-model system across every batch OD call.

## [0.8.2] — 2026-07-11

Engine release (empyrean-core v0.8.3, villeneuve v1.18.2, scott
v1.13.4). No API changes in any channel — every fix below arrives
through the same functions with the same signatures.

### Fixed

- **Backward propagation arcs from encounter epochs.** Propagating
  backward from an epoch inside a close encounter (the natural epoch
  for an impactor fit — e.g. 2008 TC3, determined hours before entry)
  produced a pre-epoch arc displaced by the encounter body's position
  (~1 au). Forward/backward legs and their seed accelerations are now
  frame-consistent throughout.
- **Captured objects no longer report per-revolution close
  approaches.** A temporarily captured object (a minimoon such as
  2020 CD3) emitted a "close approach" — and a meaningless linear
  impact probability — for every perigee of its bound orbit. Perigees
  during a capture are now reported as structure nested inside the
  capture event; close-approach and impact-probability records cover
  genuine flybys only.
- **Impact ground tracks end at the entry point.** The ground-track
  summary for an impacting trajectory previously reported the
  sub-surface minimum of a straight-line extrapolation (hundreds of
  kilometers underground and off-site); it now reports the impact's
  own surface coordinates.
- **Stop conditions truncate output at the trigger.** An opted-in stop
  (e.g. stop-at-impact) no longer emits states past the trigger epoch
  in either time direction.
- **Ephemeris validation gate restored.** The ephemeris-vs-reference
  acceptance test compares in consistent units again and is back in
  the release gate (the engine output itself was always correct).

### Added

- **Citable releases.** Every GitHub release is archived on Zenodo
  with a version DOI; `CITATION.cff` and the DOI badge ship with this
  release.

## [0.8.1] — 2026-07-10

### Fixed

- **Fitted non-grav covariance reaches every Python forward model.** The
  Python bindings silently dropped the non-grav 3×3 covariance from
  orbit-determination fits when marshaling into `propagate`,
  `generate_ephemeris`, `compute_impact_probabilities`, and
  `compute_b_planes` — understating propagated σ for non-grav-solved
  orbits (~2,800 km in quadrature at Apophis's 2029 close approach).
  The Rust channel always forwarded it; the two channels now agree.
- **Observing nights for western observatories.** MPC east-of-Greenwich
  longitudes are wrapped to signed values before the local-noon fold, so
  Chilean (and all western) nights are stamped with the local observing
  night instead of the UTC date (via villeneuve v1.18.1).
- **Observation sensitivities without an input covariance.** Requesting
  STM tracing now populates the observation Jacobians whether or not the
  orbit carries a covariance; only the projected sky covariance still
  requires one (via villeneuve v1.18.1).
- **macOS C-ABI tarball is linkable as shipped.** The released
  `libempyrean.dylib` now carries an `@rpath` install name instead of the
  build machine's absolute path; C consumers link with `-Wl,-rpath`.
  `dlopen`-based consumers (the Rust crate and the wheels) were never
  affected.

### Changed

- **Propagation output is in ascending epoch order, always** (villeneuve
  v1.18.0): within each orbit, rows come back chronologically regardless
  of request order, so positional pairing against an ascending,
  duplicate-free request grid is exact. Previously rows were emitted
  forward-then-backward with non-chronological blocks possible around
  encounters. Ephemeris entries keep their (deliberately different)
  observer-input order — now also an engine-tested guarantee.
- **Input-marshal drop-proofing.** All Python-extension orbit builders
  route through a single exhaustive construction site, so future orbit
  fields cannot be silently dropped at the FFI boundary, and the
  no-silent-drops contract suite now exercises the non-grav covariance
  input channel end to end.
- **Engine.** Binds empyrean-core v0.8.2 (villeneuve v1.18.1, scott
  v1.13.3).

## [0.8.0] — 2026-07-09

Continuous-thrust inputs, a reusable force-model handle, one abi3 wheel per
architecture across four platforms — and two covariance-accuracy fixes found
by validating the release candidate, neither of which ever shipped in a
stable release with wrong behavior.

### Added

- **Continuous-thrust inputs** across every channel: finite-burn arcs with
  constant-RTN, velocity-tangent, and inertial-fixed steering laws, plus
  Δv-targeting corrections whose covariances flow into the tagged
  per-epoch covariance. Reaches the dynamics through propagation, ephemeris
  generation, observation planning, impact analysis, and I/O.
- **A reusable system handle**: `build_system` assembles the force model
  once and reuses it across propagation and ephemeris calls — thread-safe,
  with a `describe()` provenance record carrying the force-model
  configuration and the SHA-256 identity of every loaded kernel. Every call
  is validated against the handle's data and frozen key, erroring by axis
  on any mismatch rather than silently rebuilding.
- **Sigma-point provenance**: covariances produced by the sigma-point
  method are now tagged `sigma_point` in the per-epoch tagged-covariance
  readback (previously they read back as `linear`).
- **Explicit kernel-load error categories**: I/O versus parse failures no
  longer collapse into one variant.

### Fixed

- **B-plane uncertainty for element-space orbits.** `compute_b_planes`
  projected the input covariance in its native representation through the
  Cartesian state-transition matrix, skipping the element→Cartesian
  Jacobian — for Cometary/Keplerian/Spherical inputs (the SBDB-query
  common case) the projected 3σ ellipse inflated by orders of magnitude.
  The projection now uses the propagated Cartesian covariance at each
  close-approach epoch. Cartesian inputs, impact probabilities, and
  propagation covariances were never affected.
- **Sigma-point covariance normalization.** The sigma-point method now
  uses the canonical 2N+1 unscented construction; the previous sampling
  under-estimated recovered covariances by a factor of ~6. Degenerate
  input covariances and non-default legacy sampling parameters now fail
  loudly instead of silently degrading.
- **Observatory-code validation.** A 4-character observatory code is now a
  loud error at every input boundary instead of being silently truncated
  to a 3-character prefix that names a different observatory. (4-character
  MPC codes are not yet supported end-to-end.)

### Changed

- **Wheels are abi3.** One `cp310-abi3` wheel per architecture, installing
  on CPython 3.10+.
- **Four platforms.** Prebuilt engine, wheels, and CLI for macOS arm64,
  macOS x86_64, Linux x86_64, and Linux aarch64; the macOS x86_64
  artifacts are cross-compiled on arm64 runners.
- **Documented ordering guarantees.** Propagation states are epoch-ordered
  (forward ascending, then backward descending) — join on `epoch_mjd_tdb`;
  ephemeris entries are orbit-major with within-orbit observer-input
  order. Both are now stated in the API docs at every layer, along with
  `mag_sigma` population conditions and the observation Jacobian's
  light-time caveat.

## [0.7.0] — 2026-07-03

First stable release of the empyrean distribution: uncertainty-first orbit
propagation, ephemeris generation, orbit determination, and close-approach /
impact analysis for asteroids and comets, powered by automatic
differentiation. Distributed as a Rust crate (`empyrean`), a C ABI
(libempyrean), a Python package (`empyrean` on PyPI), and a command-line tool
over a consistent API. Includes all fixes from the 0.7.0 release candidates
below.

### Added

- **Propagation & events.** N-body propagation with non-gravitational forces,
  GR15 and DOP853 integrators, and event detection: close approaches, B-plane
  geometry, and impact-probability estimation across multiple uncertainty
  methods.
- **Uncertainty on every published quantity.** Linear (first-order),
  second-order, and adaptive uncertainty mapping via automatic
  differentiation, with per-epoch tagged covariances.
- **Orbit determination** via `determine` / `evaluate` / `refine`: initial
  orbit determination through N-body differential correction with outlier
  rejection, optical and radar astrometry, and non-gravitational parameter
  recovery. Fitted orbits carry state, covariance, and non-gravitational
  parameters for direct re-use in propagation and further fitting.
- **Ephemeris generation** for ground-based observers with sky-plane
  uncertainties.
- **Data provisioning.** `download_data` fetches the complete kernel set into
  a local data directory (idempotent — only missing files are downloaded); in
  Python, installed B612 Foundation data packages are staged from the wheels
  with no network access and only the remainder is fetched.

## [0.7.0-rc.4] — 2026-06-25

### Fixed

- **Concurrent context construction no longer races.** Native context
  construction (`empyrean_context_from_data_dir` / `_new_minimal` / `_with_spk`)
  is now serialized by a process-global lock **inside libempyrean (the C ABI)**,
  so construction is thread-safe for every consumer — the Rust wrapper, the
  Python package, the CLI, and direct C SDK users. The engine's first-init
  kernel provisioning does writable-cache I/O that raced when several contexts
  were built at once, surfacing as a path-less `I/O error: … (os error 2)`.
  Concurrent *use* of a built context (propagation, ephemeris, OD) is unaffected
  and stays unserialized — no hot-path or single-threaded regression.
- **`download_data` actually provisions the data directory.** It was a no-op that
  returned a path without fetching anything. It now downloads the complete
  Standard-tier kernel set into the target (or default) directory — idempotent
  (files already present are kept; only missing files are downloaded) — and
  returns the resolved directory, so a subsequent `Context::from_data_dir` loads
  with no further downloads. In Python, installed B612 Foundation data packages
  (`naif-de440`, `jpl-small-bodies-de441-n16`, `naif-eop-*`, `mpc-obscodes`) are
  staged from the wheels with no network access and only the remainder is fetched.
- **Actionable missing-data errors.** A failed `from_data_dir` now names the
  missing kernel and the data directory and hints the remedy (run `download_data`
  or set `EMPYREAN_DATA_DIR`), instead of a path-less message. The doubled
  `I/O error: I/O error:` wrapping is collapsed to a single prefix.

Earlier release candidates (rc.0–rc.3) are documented in their tagged GitHub
releases.

[0.9.0]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.9.0
[0.9.0-rc.0]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.9.0-rc.0
[0.8.2]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.8.2
[0.8.1]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.8.1
[0.8.0]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.8.0
[0.7.0]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.7.0
[0.7.0-rc.4]: https://github.com/Empyrean-Dynamics/empyrean/releases/tag/v0.7.0-rc.4
