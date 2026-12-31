<img src="https://raw.githubusercontent.com/Empyrean-Dynamics/empyrean/main/docs/empyrean-dynamics-icon.png" width="140" alt="empyrean">

# empyrean
Safe Rust wrapper over libempyrean: uncertainty-first orbit propagation, ephemeris, orbit determination, and event detection for asteroids and comets, powered by automatic differentiation

<a href="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml"><img src="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://crates.io/crates/empyrean"><img src="https://img.shields.io/crates/v/empyrean.svg?style=flat-square&label=crates.io" alt="crates.io"></a>
<a href="https://docs.rs/empyrean"><img src="https://img.shields.io/docsrs/empyrean?style=flat-square&label=docs.rs" alt="docs.rs"></a>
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

The idiomatic Rust API over the `libempyrean` C ABI. The orbit
propagation, ephemeris, orbit determination, planning, file and session
calls of the C ABI have typed, `Result<_, Error>`-returning wrappers here. RAII handles the underlying allocations so callers never juggle
raw FFI pointers.

## Documentation and verification

- Documentation: <https://docs.empyrean-dynamics.com> (plain text for coding agents: <https://docs.empyrean-dynamics.com/llms.txt>)
- Using empyrean with coding agents: <https://docs.empyrean-dynamics.com/agents.html>
- Validation report: <https://validation.empyrean-dynamics.com/latest/validation_report.html>, every release compared across its Python, Rust, C and CLI channels and against JPL Horizons and ASSIST
- Scenarios: <https://github.com/Empyrean-Dynamics/empyrean-scenarios>, runnable walkthroughs (Python, Rust, notebooks) with reference-value tables
- PyPI: <https://pypi.org/project/empyrean/>

```toml
[dependencies]
empyrean = "0.12.0-rc.0"
```

## What it does

- **Propagation**: N-body (Sun, planets, Moon, Pluto) with EIH general relativity, Sun J2 and Earth J2-J4 zonal harmonics, 16 asteroid perturbers, and the Marsden non-gravitational model, selectable across Approximate / Basic / Standard force-model tiers (Standard is the default). GR15 and DOP853 integrators. Optional finite-burn thrust arcs (constant-RTN, velocity-tangent, or inertial-fixed steering, with per-arc Δv targeting corrections) layer on as a continuous-thrust force input.
- **Uncertainty**: First-order (Jet1) state transition matrices; second-order (Jet2) state transition tensors; unscented sigma-point and Monte Carlo sampling; Gaussian-mixture splitting at close approaches; an adaptive Auto mode that keeps first order where the linear covariance holds, takes second order or the Gaussian mixture inside a close-approach window, and climbs a row whose expansion cannot be trusted to Monte Carlo (1,000 members, at least doubling to at most 16,000 until the moments settle; such a row can take hundreds or thousands of times longer than first order, and an explicitly named method keeps the cost fixed). Every method propagates at every solved-parameter width from 6 to 17, and a method with no honest implementation on a path is refused by name, never substituted (a fit's covariance is first order, and a fit asked for any other method refuses). Optional per-epoch tagged-covariance readback. A fit over the state and *P* parameters produces one (6+*P*)×(6+*P*) covariance, and the **off-diagonal** blocks travel with it, onto the fitted orbit, through propagation, and into impact probability, B-planes and ephemeris, so a chained calculation is conditioned on the covariance the fit actually computed rather than on its diagonal blocks.
- **Ephemeris**: RA/Dec, rates, photometry (H-G, H-G₁G₂, H-G₁₂), light time, phase angle, solar elongation, local horizon. Each row carries the 6×6 sky-plane covariance over (ρ, RA, Dec) and their rates, and the aberrated barycentric ICRF state at the photon-emission epoch with its own 6×6 covariance; both present when the input orbit carries a state covariance.
- **Orbit determination**: Gauss, Herget, and systematic-ranging (admissible region + Manifold of Variations) IOD → N-body differential correction over optical and radar (delay / Doppler) observations fitted jointly, with span-grouped Jacobian reuse and outlier rejection. One call fits **every** object in an ADES set and returns per-object results keyed by designation. Solves beyond the six-element state for the Marsden A1/A2/A3 non-gravitational block, the cometary outgassing time delay DT, the SRP area-to-mass ratio AMRAT, and thrust Δv-correction segments (each partial supplied analytically by the hyperdual integrator, and each axis carrying a *disposition* (solved / considered / fixed) rather than a flag), and returns a tagged solved covariance that names every fitted parameter, a re-feedable orbit carrying that covariance's off-diagonal blocks, and an event-aware trust verdict on the delivered covariance. Every fit reports the solver's own stopping verdict, so a converged orbit and one the solver merely stopped producing steps for are distinguishable. Reusable through a pre-built force-model handle (build once, refit many) and through `Session` for mask-and-refit iteration on one arc. Optional post-fit photometry recovers H and the phase-function slope. Validated against `find_orb` and JPL SBDB.
- **Observability**: `Context::compute_visibility` delivers the night product per site: twilight epochs, local solar midnight, observable intervals and a Moon-aware anchor with its circumstances and sky covariance.
- **Events**: Close approach (start/end), periapsis, gravitational capture (start/end), shadow entry/exit, atmospheric entry/exit, impact, and possible impact.

## Quick start

```rust,no_run
use empyrean::{Context, Epoch, PropagationConfig};

let ctx = Context::from_data_dir(None)?;

// Query SBDB for Apophis and propagate through its 2029 Earth flyby.
let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
let epochs = vec![Epoch::from_mjd_tdb(65000.0)];
let result = ctx.propagate(&orbits, &epochs, &PropagationConfig::default())?;

println!("{} states, {} events", result.states.len(), result.events.len());
# Ok::<(), empyrean::Error>(())
```

Every time the wrapper takes or returns is an `Epoch` that carries its
scale: build one with `Epoch::from_mjd_tdb`, `Epoch::from_mjd_utc` or
`Epoch::from_iso_utc`, and every output epoch comes back in the scale you
asked for. Instants you supplied are echoed as your own values; instants
the engine found (close approaches, impacts, events, rise and set) are
converted from TDB on the way out, and orbit-determination results come
back in UTC, the observations' scale. Files written by the `io` module
keep their TDB `*_mjd_tdb` columns.

## Orbit determination

`determine` runs a full IOD (Gauss / Herget / systematic ranging) → N-body
differential correction over **every object** the observations group into;
`refine` is a Bayesian update against a prior orbit; `evaluate` returns
residuals without fitting. The fitted `result.orbit` is a re-feedable
`Orbit` carrying state, covariance, and any fitted non-gravitational
parameters; pass it straight back into `propagate`, `generate_ephemeris`,
or `compute_impact_probabilities`.

```rust,no_run
# use empyrean::{Context, ODConfig};
# let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["99942"], None)?;   // the MPC's optical arc
// `determine` fits EVERY object in the arc and returns the batch;
// `into_single` unwraps the one-object case and refuses to pick if
// the file turned out to hold more.
let result = ctx.determine(&obs, None, &ODConfig::default())?.into_single()?;

println!(
    "converged={}, RMS = {:.2}\" RA / {:.2}\" Dec",
    result.converged,
    result.summary.rms_ra_arcsec,
    result.summary.rms_dec_arcsec,
);
# Ok::<(), empyrean::Error>(())
```

Every residual row carries per-observation diagnostics: χ² with its
survival probability, along/cross-track residuals with the full
symmetric 2×2 covariance, and influence measures including the
D-optimality information loss on removal (+∞ marks an observation whose
removal makes the normal matrix singular). Radar rows carry a typed
delay / Doppler block: observed − predicted in seconds / hertz, with
χ², survival probability, and the combined observed+predicted variance.
No observation is deselected anonymously: every row carries a typed
`RejectionReason` next to the criterion value and the threshold it was
tested against, including `NonFiniteChi2` (the residual χ² was not
finite, so the row could not enter any fit statistic) and
`MissingJacobian` (no Jacobian survived at that epoch, so the row never
contributed to the normal equations).
`result.covariance_trust` is an event-aware verdict on the delivered
covariance: `Trusted`, `EncounterIntervenes` (naming the intervening
close approach or high-nonlinearity crossing, and whether a
second-order state-only correction can recover it), or
`WeaklyDeterminedHighN` for wider-than-state fits. `None` means no
trust gate ran; absence of a verdict is not trust.

Every fit also reports **how the solver stopped**.
`result.termination` is an `Option<SolverStop>` carrying the solver's
own verdict: `GradientTolerance`, `StepTolerance`, `CostTolerance`,
`MaxIterations`, `DampingExhausted`, `InnerTrialsExhausted`,
`StalledDelivered`, `NoiseFloor`, or `Unrecognized` for a stop
this engine build cannot name (never `None`, which means nothing was
reported at all). Beside it, `gn_step_qnorm` is the undamped
Gauss-Newton step's quadratic form at the delivered iterate (the
quantity `ODConfig::convergence_tol` bounds, and the only step norm
comparable to it) with `mu_final`, `accepted_steps`,
`final_solve_iterations`, and an `Option<StallDelivery>` describing a
fit the stable-stall acceptance delivered rather than a convergence
criterion. `accepted_steps` is a plain `u32` because `0` is a real
reading: the solver latched a criterion at its starting point and
never moved.

`ODConfig::default()` is the production hot path: the **empyrean**
weighting preset: Vereš, Farnocchia, Chesley & Chamberlin (2017) as the
paper states it (`WeightingPreset::VFCC2017` is the paper alone; the empyrean
preset adds a stated-sigma rule for the James Webb Space Telescope ahead of
it; rules by observation type, station and catalogue, and its
nightly law for CCD-class rows, the preset's own last layer), over EFCC2020
catalog debiasing. Every row must state its observation type (ADES `mode`):
a row that states none is refused by name. `WeightingPreset::None` is the
alternative, and `WeightingConfig::additional_layers` puts a station rule
ahead of the preset for named stations; a
`WeightingLayer::NightlyDeweighting { max_gap_days, scope, scheme }` there takes the
place of the preset's own nightly layer, never beside it. Optical and radar astrometry are fitted jointly, which is what
carries the hard objects; the co-orbital IOD lane (`coorbital_enabled`,
on by default) is what recovers Earth co-orbitals of the 2010 TK7 /
2020 XL5 class; and long comet arcs deliver as full-arc fits; set
`allow_arc_truncation: false` to make an arc that genuinely cannot be
fitted as one piece fail loudly instead of delivering the reconcilable
sub-arc with the remainder tagged `RejectionReason::OutsideArc`.

The error law is part of the weighting contract. `WeightingConfig::noise_model`
defaults to `NoiseModel::Gaussian`; `NoiseModel::StudentT { nu }` (with
ν > 2, refused otherwise) fits a heavy-tailed law by iteratively reweighted
least squares, so a large residual is down-weighted rather than removed, and it
pairs with `RejectionKind::Blunder`. Every residual row records the σ it was
fitted at (`sigma_ra_used_arcsec`, `sigma_dec_used_arcsec`) and its
`robust_weight`.

The Student-t law needs rejection stated next to it. Left at the engine
default the combination is refused by name, because it would be a trimmed-t
fit by accident. The refusal names three choices: `RejectionKind::Blunder`
with `enabled: Some(true)` for the robust recipe (below), `enabled: Some(false)`
for the pure likelihood, or `enabled: Some(true)` with a gate of your own to
declare a trimmed-t fit on purpose.

```rust,no_run
use empyrean::{Context, NoiseModel, ODConfig, RejectionConfig, RejectionKind, WeightingConfig};

let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["99942"], None)?;

let cfg = ODConfig {
    weighting: WeightingConfig {
        noise_model: NoiseModel::StudentT { nu: 4.0 },
        ..Default::default()
    },
    rejection: RejectionConfig {
        enabled: Some(true),
        kind: RejectionKind::Blunder,
        ..Default::default()
    },
    ..Default::default()
};
let fit = ctx.determine(&obs, None, &cfg)?.into_single()?;

let r = &fit.residuals[0];
println!(
    "σ(RA) {:.3}\"  robust weight {:.3}",
    r.sigma_ra_used_arcsec, r.robust_weight,
);
# Ok::<(), empyrean::Error>(())
```

## Fitting a whole ADES set

`DetermineResults` is the table `determine` returns: one
`DetermineEntry` per ADES object identifier (permID / provID /
trkSub), in `object_id` order, each holding either the fit or a typed
`DetermineFailure`. One object failing never aborts the batch and
never removes the others: a failure is an entry carrying its reason,
not a gap, so `len()` always equals the number of objects the
observations grouped into. Iterate the table, look one object up with
`get(object_id)`, take only the fits with `delivered()`, or only the
reasons with `failures()`. `all_failed()` reports the batch that ran and
delivered nothing, and seed orbits that matched no observation group
come back on `unmatched_orbit_ids()` rather than being dropped.

```rust,no_run
use empyrean::{Context, ODConfig};

let ctx = Context::from_data_dir(None)?;
// Several designations in one set: every object is fitted.
let obs = empyrean::query_observations(&["99942", "2014 AA"], None)?;
let fits = ctx.determine(&obs, None, &ODConfig::default())?;

for entry in fits.iter() {
    match &entry.outcome {
        Ok(fit) => println!(
            "{}: reduced χ² = {:.2}, extrapolable = {}",
            entry.object_id,
            fit.summary.reduced_chi2,
            fit.acceptability.extrapolation_acceptable,
        ),
        // Typed: branch on `kind`, never on the message text.
        Err(f) => println!("{}: FAILED ({:?}), {}", entry.object_id, f.kind, f.message),
    }
}
println!("{}/{} delivered", fits.delivered_count(), fits.len());
# Ok::<(), empyrean::Error>(())
```

Each fit carries an `AcceptabilityReport`. `fit_acceptable` is
`residuals_acceptable` (convergence, positive-definite covariance, reduced χ²,
RMS, AT/CT residual isotropy) AND `kept_coverage_ok` (the kept rows cover
enough of the submitted arc; `kept_coverage_value` and `kept_coverage_threshold`
carry the numbers). `extrapolation_acceptable` is
the fit-quality verdict AND the selection / coverage gates: the fraction of observations
the fit retained, the span the *selected* observations still cover,
whether the most recent observations were rejected, and fractional σₐ.
Every gate reports its measured value beside the threshold it was tested
against, so a fit that did not clear one says which and by how much. Use
the first verdict to gate publication and the second to gate forward
propagation, ephemeris generation, or impact-risk assessment; tighten
either through `AcceptabilityThresholds`.

## Iterating on one arc: `Session`

`Session` is the stateful counterpart to the one-shot call: it owns
one observation set, its mask state, and the fit history, so
"mask a night, refit, compare" is three calls rather than three
rebuilds. `Session::new` takes ownership of the `Observations`, so
collect any indices you mean to mask before moving them in.
`mask` / `unmask` / `unmask_all` / `is_masked` move the mask,
`n_observations` / `n_masked` / `n_active` report it, `refine` fits the
active set and appends to the history, and `history(i)` reads any
earlier `DetermineResult` back whole.

`diff(prior_idx)` compares the current fit against a history entry and
returns a `SessionDiff`: `reduced_chi2_delta`, `iterations_delta`,
`n_observations_delta`, and the two `update_norm_*` values. Read those
last two as a damping-trajectory diagnostic only: `update_norm` is the
μ-*damped* last accepted step and is not comparable to
`convergence_tol`. For whether either fit converged, and on what, read
that fit's `termination` and `gn_step_qnorm`.

```rust,no_run
# use empyrean::{Context, ODConfig, Session};
# let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["99942"], None)?;

// Find the noisy station's rows before `obs` moves into the session.
let noisy: Vec<usize> = obs
    .iter()
    .enumerate()
    .filter(|(_, o)| o.obs_code == "T05")
    .map(|(i, _)| i)
    .collect();

let mut sess = Session::new(obs, ODConfig::default())?;
sess.refine(&ctx)?;              // initial fit -> history[0]
for i in noisy {
    sess.mask(i)?;
}
let refit = sess.refine(&ctx)?;  // refit without T05

let d = sess.diff(0)?;
println!(
    "Δχ²/dof = {:+.3}, Δn_obs = {:+}, stopped on {:?}",
    d.reduced_chi2_delta, d.n_observations_delta, refit.termination,
);
# Ok::<(), empyrean::Error>(())
```

## Wide-parameter fitting

Beyond the six-element state, `determine` and `refine` can solve for the
Marsden A1/A2/A3 non-gravitational block, the cometary outgassing time delay
DT, the SRP area-to-mass ratio AMRAT, and thrust Δv-correction segments, every
partial derivative supplied analytically by the hyperdual integrator rather
than finite differences. Choose the axes with `SolveForParams`: `StateOnly`,
`StateAndNonGrav`, `Auto` (starts state-only and escalates the non-grav block
automatically on a poor fit), or `Explicit(SolveFor { .. })` for the wider
axes the coarse variants can't name.

Each axis on `SolveFor` carries a `ParamDisposition`, not a flag:
`Solved` estimates it, `Considered` does not estimate it but still lets its
prior uncertainty reach the posterior through its measurement partials
(Schmidt-Kalman consider analysis; Tapley, Byron D., Schutz, Bob E., and
Born, George H., *Statistical Orbit Determination*, Elsevier Academic Press,
2004, ch. 6), and `Fixed` marginalizes it out. Both of the last two produce a
well-formed covariance, so `false` could not say which was meant; there is
deliberately no `From<bool>` and no `Default` on the enum itself.
`DetermineResult::dispositions` reports the partition the fit actually ran,
which is what tells you whether re-attaching a prior to an axis would
double-count it: a considered axis already has its uncertainty inside the
delivered 6×6, a fixed one does not. Same covariance, opposite conclusions.

**Consider analysis is not a conservatism knob.** Under an uncorrelated
prior the consider correction strictly widens the posterior, but the fits
that need it are the ones with cross terms between the considered axis and
the solved ones, and there the correction is sign-indefinite. A considered
axis can come back *tighter*. Report it as what it is (an unestimated error
source folded through its partials), never as a safety margin.

`SolveFor::thrust` is `[ParamDisposition; MAX_THRUST_SEGMENTS]`, positional
with the orbit's declared Δv-correction segments rather than a count: a
considered or fixed burn sits between two solved ones as readily as after
them, and a count cannot say which burn is which. `with_leading_thrust(n)`
opens the leading *n* burns and **refuses** an over-budget request rather
than saturating; `solved_thrust_segments()` / `considered_thrust_segments()`
count them back.

DT, AMRAT, and thrust are refine-path solves: the input orbit must carry a
prior (the variance that *opens* the parameter). Request an axis without its
prior and the fit errors loudly; it never hands back a zeroed or defaulted
column. Covariance the fit was handed and deliberately did **not** use comes
back on `DetermineResult::warnings` as delivered payload rather than a log
line, because a dropped prior cross term changes how the σ for that slot
should be read. It is empty on a fit that used everything it was given.

Per-segment thrust results are indexed by **declared** segment and are
`Option`-valued: `thrust_delta_m_per_s[i]` and
`thrust_correction_covariances[i]` are `None` where segment *i* was not
solved, because a zero there would read as a fitted Δv of exactly zero, and
echoing a considered burn's prior would republish it under a posterior's
name. Read `dispositions.thrust[i]` before the value.

Every wide fit reports a `SolvedCovariance` whose fitted-parameter identities
travel with the matrix. Read a parameter's variance by its slot (`marsden_slots`,
`dt_slot`, `amrat_slot`, `thrust_slots`) rather than by guessing column order:
`width` alone is ambiguous (a 9×9 is Marsden-only *or* one thrust segment).

```rust,no_run
use empyrean::{Context, ODConfig, SolveForParams};

let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["67P"], None)?;

// Solve state + Marsden A1/A2/A3.
let fit = ctx.determine(&obs, None, &ODConfig {
    solve_for: SolveForParams::StateAndNonGrav,
    ..Default::default()
})?.into_single()?;

// The solved covariance names its columns: read the Marsden block by slot,
// never by guessing column order.
if let Some(cov) = &fit.solved_covariance {
    if let Some(k) = cov.marsden_slots[0] {
        println!("width {}, σ(A1) = {:e}", cov.width, cov.matrix[k][k].sqrt());
    }
}
# Ok::<(), empyrean::Error>(())
```

Opening DT, AMRAT or a thrust segment is a `refine` call on an orbit whose
packed joint already declares that axis: `refine` with
`SolveForParams::Explicit(SolveFor { dt: ParamDisposition::Solved, .. })`
on an orbit without the DT self-variance is refused by name, and
`fit.orbit` from the state-plus-Marsden solve above does not carry one.

## The packed joint covariance

A wide fit produces one (6+*P*)×(6+*P*) matrix: the 6×6 state block plus one
row and column per solved parameter (Marsden A1/A2/A3, the outgassing delay DT,
the SRP area-to-mass ratio, each thrust Δv component). `PackedJoint` carries
the **whole** matrix as one object, and it rides the fitted orbit, propagation
(in both directions), impact probability, B-planes and ephemeris.

Carrying only the diagonal blocks is not a conservative simplification. A
block-diagonal covariance asserts that the data which produced the state and
the data which produced A2 were independent, when they are the same
observations through the same fit. Worse, the *propagated* joint has non-zero
state↔parameter columns **even from a block-diagonal input**, because
propagation itself generates the correlation, so a second leg handed only the
6×6 reports a *tighter* uncertainty than the first leg supports.

### One home

`PackedJoint` is the single home for an orbit's covariance. It stores the
matrix as its packed lower triangle `tri` (`width·(width+1)/2` doubles, the
leading 6×6 being the state block), an `AxisLayout` naming which parameter axes
have a column (`present`), which were carried by consider analysis
(`considered`), and which are present-but-marginalized (`marginalized`), and the
tags that name what the matrix describes: `kind` (how it was derived),
`quality` (definiteness), `functional` (which second moment) and `provenance`
(derived or asserted). The layout names the parameter each column belongs to,
so a column's meaning does not depend on how many *other* parameters the orbit
declares.

The flat 6×6 state covariance read off a result (`PropagatedState::covariance`,
`TaggedCovariance::matrix()`) is a derived read-only view of the joint's state
block (`PackedJoint::state_block()`), never a second, independently settable
home.

### Reading it, and handing it on

```rust,no_run
use empyrean::{Context, Epoch, ODConfig, PropagationConfig, SolveForParams};

let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["67P"], None)?;
let fit = ctx.determine(&obs, None, &ODConfig {
    solve_for: SolveForParams::StateAndNonGrav,
    ..Default::default()
})?.into_single()?;

// The fitted orbit carries the fit's own joint: the whole (6+P)-wide matrix.
// No reconstruction: `fit.orbit` is already the input type.
if let Some(joint) = &fit.orbit.covariance {
    let block = joint.state_block();            // the derived 6×6 state view
    println!("σ(x) = {:e}", block[0][0].sqrt());
    println!("joint width = {}", joint.width);  // 6 + solved parameters
}

// Propagate it. The joint goes in with the orbit and comes back per epoch.
let epochs = vec![Epoch::from_mjd_tdb(65000.0)];
let leg1 = ctx.propagate(&[fit.orbit.clone()], &epochs, &PropagationConfig::default())?;
let end = &leg1.states[0];
println!("joint present at the end of leg 1: {}", end.joint.is_some());
# Ok::<(), empyrean::Error>(())
```

Chaining a second leg by hand is one field copy onto the next orbit: the whole
joint travels together, so there are no halves to reassemble:

```rust,no_run
# use empyrean::{Context, CoordinateState, Epoch, PropagationConfig};
# let ctx = Context::from_data_dir(None)?;
# let seed = empyrean::query_sbdb(&["Apophis"], None)?.orbits.remove(0);
# let epochs = vec![Epoch::from_mjd_tdb(65000.0)];
# let leg1 = ctx.propagate(&[seed.clone()], &epochs, &PropagationConfig::default())?;
let end = &leg1.states[0];

let mut next = seed.clone();
next.state = CoordinateState::cartesian(
    end.epoch,
    [
        end.position[0], end.position[1], end.position[2],
        end.velocity[0], end.velocity[1], end.velocity[2],
    ],
    end.frame,
    end.origin,
);
// The propagated joint is the whole matrix; copy it onto the next leg.
next.covariance = end.joint.clone();

let leg2 = ctx.propagate(&[next], &epochs, &PropagationConfig::default())?;
# let _ = leg2;
# Ok::<(), empyrean::Error>(())
```

Moving a covariance between representations, frames or origins goes through
`transform_orbits`, whose Jacobian transports the whole joint; the bare-state
`transform_coordinates` refuses a covariance-bearing input rather than drop it
silently. `transform_coordinates_single` is the one-state form.

`PropagationResult::joint_at(orbit_index, epoch_index)` reads the same cross
terms alongside the tagged-covariance accessors, for callers working from
indices rather than iterating `states`. It is a separate call rather than a
field on the tagged covariance so that the C ABI's equivalent struct stays
free of owned storage; Rust callers get the engine's arrays copied into owned
values and released before it returns.

`PropagatedState` owns heap storage, so it is `Clone` but not `Copy`; copy it with `.clone()`.

### Downstream consumers

`compute_impact_probabilities`, `compute_b_planes` and `generate_ephemeris`
all read the joint off the orbits they are given. An impact probability
computed against a block-diagonal covariance materially understates the tails,
for the same reason chaining does: it asserts an independence the fit never
found. Pass the fitted orbit through whole and the question does not arise.

## Post-fit photometry

Attach a `PhotometryConfig` to `ODConfig::photometry` and the pipeline recovers
absolute magnitude H and the phase-function slope from the observation
magnitudes after the orbit is solved. The photometric fit has no astrometric
partials, so it never touches the state. In `Auto` it climbs a model ladder:
H-only → HG12 → HG1G2 (Muinonen et al. 2010), admitting the richest model the
arc's phase-angle coverage supports and reporting the one it actually fit on
`model_used` (never `Auto`). H carries an honest 1σ through the fitted
`covariance`; the per-model gate decisions come back in `gates`. Magnitudes
whose band has no adopted V-band conversion are excluded and counted (
`n_mags_dropped_unconvertible`, with the distinct offending band codes in
`dropped_bands`), and the observations' astrometry is unaffected.

```rust,no_run
use empyrean::{Context, ODConfig, PhotometryConfig};

let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["99942"], None)?;

// Fit the orbit, then fit H/G from the magnitudes (Auto ladder:
// H-only -> HG12 -> HG1G2).
let fit = ctx.determine(&obs, None, &ODConfig {
    photometry: Some(PhotometryConfig::default()),
    ..Default::default()
})?.into_single()?;

if let Some(phot) = &fit.photometry {
    let sigma_h = phot.covariance.map(|c| c[0][0].sqrt());
    println!(
        "H = {:.2} ± {:.2}  ({:?}, {} mags, α span {:.1}°)",
        phot.h,
        sigma_h.unwrap_or(f64::NAN),
        phot.model_used,
        phot.n_mags_used,
        phot.alpha_span_deg,
    );
}
# Ok::<(), empyrean::Error>(())
```

Hand that covariance back to an orbit with `Orbit::with_photometry_covariance`
and ephemeris generation reports the H uncertainty in `mag_sigma`:

```rust,no_run
# use empyrean::{Orbit, PhaseFunction};
# fn f(orbit: Orbit, fitted: [[f64; 3]; 3]) -> Orbit {
orbit
    .with_photometry(PhaseFunction::HG, 19.7, 0.15, 0.0)
    .with_photometry_covariance(Some(fitted))
# }
```

The two contributions are summed in quadrature,
σ_V = sqrt(σ²_photo + σ²_state), where σ²_photo = J Σ_p Jᵀ contracts the full
3×3 against J = [∂V/∂H, ∂V/∂slope₁, ∂V/∂slope₂]. Because
V = H + 5·log₁₀(rΔ) + φ(α) gives ∂V/∂H ≡ 1 exactly, an orbit carrying no state
covariance and a covariance of the H-only shape diag(σ_H², 0, 0) reports
σ_V = σ_H. Slope variances and H-slope covariances do not drop out: they
contract against ∂V/∂slope, which vanishes only at zero phase angle, so any
covariance carrying them reports σ_V > σ_H. SBDB's published
diag(σ_H², σ_G², 0) is the common case. They are combined as independent: a fitted σ_H
is conditional on the fitted state (the photometric fit holds the geometry
exact) and no joint state↔photometry covariance is computed anywhere in the
stack, so there is no cross term to add; the resulting σ_V is mildly
conservative, which is the safe direction.

## Writing results

Orbits, residuals, per-object fit summaries, ephemerides, and events all
write to parquet, JSON, and CSV; orbits read back from all three as well
(the propagator and the OD pipeline are the canonical producers of the
rest). The residual tables carry the same columns in all three formats and
differ only in how a non-computable number is spelled, CSV a literal `NaN`,
JSON `null`, since JSON has no NaN literal. The two columns that can be absent
(`radar_dof` on an optical row, `noise_model_nu` on a Gaussian row) are null in
parquet and JSON and an empty cell in CSV, never a 0.

The **joint** is where the orbit formats differ. Parquet (80 columns) and JSON
carry the whole packed joint, the packed lower triangle at the solved width
together with its layout and tags, so a fitted orbit round-trips through
either holding exactly the covariance the fit computed rather than its
diagonal blocks. Every orbit file carries the joint's expansion index too. CSV
(77 columns) is the flat, human-readable projection: it
carries the 6×6 state block as an explicit lower triangle, the
covariance's scalar tags, and the packed triangle `cov_tri` with its three layout bitsets, and a joint with solved-parameter axes beyond the
state is refused **by name** rather than written short, pointing at parquet or
JSON. Refusing at the writer is the point: a silently dropped carrier produces
a file that reads back as a block-diagonal joint, which is a different and
tighter claim than the one you held, with nothing in the round trip to signal
it happened. A JSON file written in the older flat shape, whose `covariance`
field the joint replaced, is refused by name on read.

Residual files carry the **whole** `ObservationResidual` surface, all
54 columns, not a projection of it: the `obs_id` / `object_id` join
keys, the observatory code, catalog and epoch, the effective residual
covariances, the complete rejection attribution (reason, criterion,
threshold, effective threshold, information loss), the influence
diagnostics, the along/cross-track decomposition, and the radar block.
Because `object_id` travels with the row, residuals from a whole batch
concatenate into one table and stay attributable.

The fit summary is the artifact that makes a partially successful batch
readable: one row per **input** object, whether or not it produced an
orbit, carrying its convergence, RMS, both acceptability verdicts with
each gate's value and threshold, the solved width, and, on a failed
object, the reason. The orbit file holds only the objects that
delivered; the summary holds all of them.

```rust,no_run
use empyrean::{
    Context, FitSummaryRow, ODConfig, OrbitBatch, write_fit_summary_csv,
    write_fit_summary_parquet, write_orbits_csv, write_residuals_parquet,
};

let ctx = Context::from_data_dir(None)?;
let obs = empyrean::query_observations(&["99942", "2014 AA"], None)?;
let fits = ctx.determine(&obs, None, &ODConfig::default())?;

// One row per input object, delivered and failed alike.
let summary = FitSummaryRow::from_results(&fits);
write_fit_summary_parquet("fit_summary.parquet", &summary)?;
write_fit_summary_csv("fit_summary.csv", &summary)?;

// The delivered fits: orbits keyed by the designation they were fitted
// under, and one flat residual table across the batch.
let mut orbits = Vec::new();
let mut orbit_ids = Vec::new();
let mut object_ids = Vec::new();
let mut residuals = Vec::new();
for (object_id, fit) in fits.delivered() {
    orbits.push(fit.orbit.clone());
    orbit_ids.push(object_id.to_string());
    object_ids.push(Some(object_id.to_string()));
    residuals.extend(fit.residuals.iter().cloned());
}

// CSV carries the 6×6 state covariance; a fit with solved-parameter axes
// beyond the state is refused by name (use parquet or JSON for those).
write_orbits_csv("fitted_orbits.csv", &OrbitBatch::new(orbits, orbit_ids, object_ids)?)?;
write_residuals_parquet("residuals.parquet", &residuals)?;
# Ok::<(), empyrean::Error>(())
```

## Ephemeris

```rust,no_run
# use empyrean::{Context, EphemerisConfig, Epoch, Frame, Origin};
# let ctx = Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
let epochs = vec![Epoch::from_mjd_tdb(65000.0)];
// ICRF / solar-system barycenter is the construction basis, the one
// ephemeris generation requires, and the one that takes no transform.
let observers = ctx.get_observers(&["W84", "F51"], &epochs, Frame::ICRF, Origin::SSB)?;
let eph = ctx.generate_ephemeris(&orbits, &observers, &EphemerisConfig::default())?;

for entry in &eph.entries {
    println!("RA {:.4}°  Dec {:.4}°  V {:.2}", entry.ra_deg, entry.dec_deg, entry.mag);
}
# Ok::<(), empyrean::Error>(())
```

`Context::get_observers_at` builds the same observers from epochs stated in a
named scale (TDB, or a UTC or UT stamp the observer keeps).

Beyond the printed astrometry, each `EphemerisEntry` carries the 6×6
sky-plane covariance over (ρ, RA, Dec) and their rates (au / degree
units), and the aberrated, light-time corrected, barycentric ICRF
Cartesian state at the photon-emission epoch with its own 6×6
covariance; both covariances are `None` when the input orbit carried no
state covariance. The sky covariance is the **marginal** over whatever
force-model parameter uncertainty the orbit declares, not the
conditional: an orbit declaring none is unaffected, and any Marsden
3×3, DT / AMRAT variance or Δv block widens every sky σ. Non-fatal generation warnings (an Earth-orientation
kernel coverage gap handled by the analytic IAU 2006 fallback, a row
whose observation-sensitivity chain was skipped) come back on
`EphemerisResult::warnings`: empty when the run had nothing to report.

A target that is itself one of the loaded perturbers (1 Ceres, 2 Pallas,
4 Vesta, …) needs `EphemerisOverlapPolicy::ExcludeAndIntegrate` on the
inner propagation config. The default, `SubstituteSPK`, serves that
body's own SPK states, exact for the body, but not a propagation of your
orbit: no trajectory is produced, the rows carry no sky covariance, and
the substitution is named on `EphemerisResult::warnings`.

```rust,no_run
use empyrean::{EphemerisConfig, EphemerisOverlapPolicy, PropagationConfig};

let cfg = EphemerisConfig {
    propagation: PropagationConfig {
        ephemeris_overlap_policy: EphemerisOverlapPolicy::ExcludeAndIntegrate,
        ..Default::default()
    },
    ..Default::default()
};
# let _ = cfg;
```

## Uncertainty

First-order (the default) propagates the covariance with the state-transition
matrix, accurate when the orbit is approximately linear over the uncertainty
region. Second-order adds the state-transition tensor for the curvature that
linear covariance misses near a close approach.

```rust,no_run
# use empyrean::{Context, Epoch, PropagationConfig, UncertaintyMethod};
# let ctx = Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
# let epochs = vec![Epoch::from_mjd_tdb(65000.0)];
let config = PropagationConfig {
    uncertainty_method: UncertaintyMethod::SecondOrder,
    ..Default::default()
};
let result = ctx.propagate(&orbits, &epochs, &config)?;
# Ok::<(), empyrean::Error>(())
```

### Reading back the mixture

Under `UncertaintyMethod::Mixture`, and inside `Auto`'s close-approach
windows, the engine splits the input Gaussian and retains the resulting
components at every close approach where the splitter actually fired.
`PropagationResult::mixtures` carries one `MixtureChain` per input orbit
(empty for an orbit that never split), and `mixture_at` is the per-epoch
lookup. They are the mixture itself, not its moment collapse: a consumer can
evaluate Σ_k w_k · N(x | μ_k, Σ_k) directly at the CA epoch.

```rust,no_run
# use empyrean::{Context, Epoch, PropagationConfig, UncertaintyMethod};
# let ctx = Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
# let epochs = vec![Epoch::from_mjd_tdb(65000.0)];
let config = PropagationConfig {
    uncertainty_method: UncertaintyMethod::gaussian_mixture(),
    ..Default::default()
};
let result = ctx.propagate(&orbits, &epochs, &config)?;

for chain in &result.mixtures {
    for (k, group) in chain.components.iter().enumerate() {
        let retained: f64 = group.iter().map(|c| c.weight).sum();
        println!(
            "{} @ MJD {:.3}: {} components, retained weight {retained:.4}",
            chain.orbit_id, chain.ca_epochs[k].mjd(), group.len(),
        );
    }
}
# Ok::<(), empyrean::Error>(())
```

Four limits on what is retained, each a real property of the engine's
retention rather than a marshaling shortfall: depth-0 splits only; only CA
epochs where AGM actually fired; the component covariance is the linear
Φ Σ_k Φᵀ map with the second-order mean correction omitted by design; and the
retained weights may sum to **less than 1**, because a sub-Gaussian whose own
sub-propagation missed the close approach contributes no component and the
deficit is not recorded anywhere. Do not assume the weights normalize.

Note the module path: `empyrean::propagate::MixtureComponent` is the
basis-tagged read-back component, a different type from the crate-root
`empyrean::MixtureComponent`, which is the `split_gaussian` primitive at t₀.

## Continuous thrust

Model finite burns / low-thrust arcs by attaching a `ThrustParams` to an
orbit before propagation. Each `ThrustArc` carries its own thrust, mass,
specific impulse, steering law (constant-RTN, velocity-tangent, or
inertial-fixed), and central body; the burn perturbs the trajectory
through the same differentiated dynamics as gravity and the
non-gravitational forces.

```rust,no_run
use empyrean::{Context, Epoch, Origin, PropagationConfig, SteeringLaw, ThrustArc, ThrustParams};

let ctx = Context::from_data_dir(None)?;
let orbit = empyrean::query_sbdb(&["Apophis"], None)?.orbits.remove(0);

// One finite burn: 1 N over MJD 65000-65010 on a 500 kg spacecraft,
// mass depleting at Isp = 3000 s, steered at constant RTN angles
// relative to the Sun. `sharpness` sets the tanh on/off transition.
let arc = ThrustArc::new(
    Epoch::from_mjd_tdb(65000.0),                              // start
    Epoch::from_mjd_tdb(65010.0),                              // end
    1.0,                                                       // thrust_n (N)
    500.0,                                                     // mass_kg
    100.0,                                                     // sharpness (1/day)
    SteeringLaw::ConstantRTN { alpha_rad: 0.0, beta_rad: 0.0 },
    Origin::SUN,                                               // RTN frame reference
)
.with_isp(Some(3000.0));

// Attach to the orbit and propagate. Add per-arc Δv targeting
// corrections with `ThrustParams::new(arcs).with_dv_corrections(..).with_dv_frame(Frame::ICRF)`;
// the frame of a correction and of an inertially fixed direction is required.
let orbit = orbit.with_thrust(Some(ThrustParams::new(vec![arc])));
let epochs = vec![Epoch::from_mjd_tdb(65020.0)];
let result = ctx.propagate(&[orbit], &epochs, &PropagationConfig::default())?;
println!("{} states", result.states.len());
# Ok::<(), empyrean::Error>(())
```

## System handles

Assembling the force model (planets, Moon, asteroid perturbers,
harmonics, relativistic corrections) has a fixed per-call cost. A
`BuiltSystem` assembles it once for a frozen `{force model, frame,
encounter floor}` key and reuses it across many
propagations, the build-once, propagate-many pattern for
short-arc campaigns. It is `Send + Sync`, so `&handle` can be shared
across threads. A call whose config disagrees with the frozen key, or
that pairs the handle with a different data instance, is rejected
loudly by axis, never silently rebuilt against the wrong dynamics.

```rust,no_run
# use empyrean::{Context, ForceModelTier, Frame, PropagationConfig, Epoch};
# let ctx = Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
// Build the force model once; the engine's encounter-floor angle is frozen
// into the handle's key and read back from `describe()`.
let handle = ctx.built_system(ForceModelTier::Standard, Frame::EclipticJ2000)?;

let epochs = vec![Epoch::from_mjd_tdb(65020.0)];
let result = handle.propagate(&ctx, &orbits, &epochs, &PropagationConfig::default())?;
println!("{} states", result.states.len());

// describe() reports the reproducibility record: the force-model menu
// plus the identity (SHA-256) of every loaded kernel.
let desc = handle.describe()?;
println!("{} perturbers, {} kernels", desc.perturber_origins.len(), desc.kernels.len());
# Ok::<(), empyrean::Error>(())
```

The same handle serves orbit determination: `BuiltSystem::determine` /
`evaluate` / `refine` mirror `Context::determine` / `Context::evaluate`
/ `Context::refine` argument for argument, with the context passed
explicitly because the handle is the receiver: the measure-and-extend
loop, assembled once. Build that handle with
`BuiltSystem::new_for_od(&ctx, force_model)`, not `Context::built_system`:
a fit picks its own encounter floor and integrates in
`Frame::EclipticJ2000`, so a handle built for another frame (for example
`Frame::ICRF`) is refused on the OD path with
`BuiltSystemGuardError::KeyMismatchFrame`. `ODConfig::auto_force_model`
is refused as well: it lets the fit re-pick its own tier part-way
through, which no frozen handle can follow, and being quietly
un-amortized is not a result this crate returns.

```rust,no_run
# use empyrean::{BuiltSystem, Context, ForceModelTier, ODConfig, Observations};
# let ctx = Context::from_data_dir(None)?;
# let arcs: Vec<Observations> = vec![empyrean::query_observations(&["99942"], None)?];
# let orbit = ctx.determine(&arcs[0], None, &ODConfig::default())?.into_single()?.orbit;
let system = BuiltSystem::new_for_od(&ctx, ForceModelTier::Standard)?;
for arc in &arcs {
    let fit = system.refine(&ctx, &orbit, arc, &ODConfig::default())?;
    println!("converged: {}", fit.converged);
}
# Ok::<(), empyrean::Error>(())
```

## Impact probability and B-plane geometry

For each detected close approach you can ask for an impact-probability
assessment or a full B-plane breakdown, and run several uncertainty methods
side-by-side on the same encounter. Each returns one record per
(method × orbit × body), tagged with its method and closest-approach epoch.
Each record also carries the geodetic impact point on the body's reference
ellipsoid (latitude / longitude / altitude: NaN when no surface projection
is available for the encounter), the 95% binomial confidence half-width on
the Monte-Carlo fraction, the second-order corrected mean miss distance
with its 1σ uncertainty and skewness, the closest-approach distance
gradient and 6×6 Hessian with respect to the initial state, and the
adaptive Gaussian-mixture component count; fields a given method didn't
compute carry NaN / 0 sentinels.

`UncertaintyMethod::auto()` is accepted here alongside the fixed
methods; it takes no settings, and a row it climbs to Monte Carlo can take
hundreds or thousands of times longer than first order. Every record is
tagged with the method that produced it: an `Auto` row reads back tagged `Auto`,
never relabelled as one of the fixed methods.

```rust,no_run
# use empyrean::{Context, Epoch, UncertaintyMethod, Origin};
# let ctx = Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
let end = Epoch::from_mjd_tdb(65000.0);

let ips = ctx.compute_impact_probabilities(
    &orbits,
    end,
    &[
        UncertaintyMethod::FirstOrder,
        UncertaintyMethod::SecondOrder,
        UncertaintyMethod::auto(),
    ],
    &[Origin::EARTH, Origin::MOON],
)?;
for ip in &ips {
    println!("{:?}: miss {:.0} km", ip.body, ip.miss_distance_km);
}

let bps = ctx.compute_b_planes(&orbits, end, &[UncertaintyMethod::SecondOrder], &[Origin::EARTH])?;
for bp in &bps {
    println!("B·T {:.1} km, B·R {:.1} km", bp.b_dot_t_km, bp.b_dot_r_km);
}
# Ok::<(), empyrean::Error>(())
```

## Observation planning

Given an orbit that already carries a covariance, `Context::evaluate_plan`
ranks candidate follow-up observations by how much each would tighten it.
Optical candidates contribute sky-plane information; radar candidates
contribute the line-of-sight range and range-rate that angles-only
astrometry cannot supply, with a measurement σ set by the Cramér-Rao
bound over the waveform bandwidth and the effective SNR: supplied, or
derived from a link budget whose assumptions come back on the candidate.

The orbit may be in any representation, frame and origin: the engine
restates it as Cartesian about the Solar System barycenter, in its own frame,
with the transform `transform_orbits` runs (the whole packed joint goes
through), so a fit goes in as it is and the metrics equal those of the orbit
transformed by hand.

Candidates come back in ascending epoch order, and each one's marginal
gain is measured against the covariance that already contains every
earlier candidate; the gains are conditional on that sequence, not
standalone scores. Every submitted candidate is folded, including one
reported unobservable, so `posterior` prices the plan as submitted.
`observable` is a real engine verdict on an optical row and always `true`
on a radar row, where no feasibility test runs. The non-gravitational
(σ(A2)) planning variant, batch evaluation and the encounter B-plane are not
exposed here; an orbit carrying non-grav parameters is evaluated state-only,
with the non-grav acceleration still acting in the dynamics. The site-aware
survey is `Context::compute_visibility`.

When an encounter in the plan's scope may have destroyed the object with a
probability too large for a Gaussian, `PlanResult::survival` states it
(`PlanSurvival`: the destruction probability and its upper bound, whether the
covariances are conditioned on survival, and the encounters), and a candidate
past such an encounter carries `destruction_probability`. Both are `None` when
nothing was measured, never a zero probability. `log_det_gain` is the
expectation over `branch_gains`, and `detection_bound_nats` bounds the
information in whether the object is seen at all, which the gain does not
count.

`PlanningConfig::observatories` takes `ObservatoryConfig` values: the MPC
code, the assumed 1σ (RA·cosδ, Dec), a limiting apparent magnitude, a minimum
solar elongation, plus the two visibility limits: `min_elevation_deg`
(geometric elevation above the site's local horizon, ignoring refraction;
`0.0` is the geometric horizon and the engine's default, the
least-opinionated statement the geometry can make, not an observing
recommendation, since airmass there is about 38 and real programs cut between
20° and 30°) and `max_sun_altitude_deg` (an `Option<f64>`; `None` takes the
engine's default of −18°, astronomical twilight, with civil at −6° and
nautical at −12°, and above +90° disabling the gate: an `Option` because
`0.0` is a legal solar altitude, the Sun's centre on the geometric horizon, so
a defaulted zero would quietly plan a campaign in daylight). The struct's
fields carry no defaults, so a config cannot be half-specified without saying
so.

`evaluate_plan` does not consult `PlanningConfig::observatories`: the field
refuses a non-empty list there, each optical candidate's σ comes from its own
`PlannedObservation`, and the observability filters on that entry point are
engine-set. `Context::compute_visibility` reads every field of
`ObservatoryConfig` and requires at least one observatory.

A plan result also carries `warnings`, the propagation warnings of its flights,
the list `propagate` returns.

```rust,no_run
# use empyrean::{
#     Context, Epoch, PlannedObservation, PlanningConfig, RadarMode, RadarPlanSpec, RadarStation,
# };
# let ctx = Context::from_data_dir(None)?;
# let orbit = empyrean::query_sbdb(&["Apophis"], None)?.orbits[0].clone();
let t0 = orbit.state.epoch.mjd_tdb()?;

let planned = vec![
    PlannedObservation::optical("F51", [0.2, 0.2], Epoch::from_mjd_tdb(t0 + 30.0)),
    PlannedObservation::radar(
        RadarPlanSpec::given(
            RadarStation::GoldstoneDSS14,
            RadarStation::GoldstoneDSS14,
            RadarMode::Both,
            1.0e5,
            0.1,
            50.0,
        ),
        Epoch::from_mjd_tdb(t0 + 45.0),
    ),
];

let plan = ctx.evaluate_plan(&orbit, Some("apophis"), &planned, &PlanningConfig::default())?;
println!(
    "position σ {:.1} km → {:.1} km",
    plan.prior.position_sigma_km, plan.posterior.position_sigma_km,
);
for c in &plan.candidates {
    println!("{}: {:.1}%", c.obs_code, 100.0 * c.marginal_position_improvement);
}
# Ok::<(), empyrean::Error>(())
```

## Turning event detection off

Every propagation runs the built-in detector set on each accepted
integrator substep. The five per-type flags on `EventConfig` filter what
gets *emitted*; they do not stop the detectors running. When a caller
wants states and nothing else, `detection_enabled` is the switch that
stops the work:

```rust,no_run
# let ctx = empyrean::Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
# let epochs = vec![empyrean::Epoch::from_mjd_tdb(65000.0)];
let config = empyrean::PropagationConfig {
    events: empyrean::EventConfig {
        detection_enabled: false,
        ..empyrean::EventConfig::default()
    },
    ..empyrean::PropagationConfig::default()
};
let result = ctx.propagate(&orbits, &epochs, &config)?;
assert!(result.events.is_empty());
# Ok::<(), empyrean::Error>(())
```

Measured on a 64-orbit, covariance-free, two-epoch Standard-tier batch,
single-threaded over a 400-day arc: **272 ms with detection on, 185 ms
with it off: 1.47×**.

**State accuracy is unchanged**: trajectory, STM and dense output come
back bit-for-bit identical either way, because detection is observation
and not dynamics. Origin-switch zones do alter the integrated trajectory
and are governed separately, by `OriginSwitchingConfig`. **What is gone
is everything the detectors produce**: no events, no close approaches,
and therefore no impact probabilities.

`UncertaintyMethod::Auto` and `UncertaintyMethod::Mixture` resolve
*themselves* from that output: Auto picks its refinement windows from
detected close approaches and gates its second pass on their impact
probabilities, the mixture splits at those same close approaches, so
pairing either with detection off is **refused** by
`PropagationConfig::validate`, not served as a silently linear answer.
Every other method is served normally.

`EventConfig` also carries `dense_origin` (which origin the dense
encounter trajectory arrives in) and `capture_criterion` (which published
definition of temporary capture the capture detector applies: `Population`,
the default, the Granvik+ 2012 / Fedorets+ 2018 composite; `Individual`,
Fedorets+ 2020; or `EnergyOnly`).

## When a batch fails, it names the orbit

A batch call takes N orbits and M epochs and fails as a whole. When the
failure belongs to one orbit, `Error` says which, so the offending row
is read off the failure instead of found by re-running the batch one
orbit at a time.

```rust,no_run
# let ctx = empyrean::Context::from_data_dir(None)?;
# let orbits: Vec<empyrean::Orbit> = Vec::new();
# let epochs: Vec<empyrean::Epoch> = Vec::new();
# let config = empyrean::PropagationConfig::default();
match ctx.propagate(&orbits, &epochs, &config) {
    Ok(result) => { let _ = result; }
    Err(e) => {
        if let Some(i) = e.orbit_index() {
            eprintln!("orbit {i} ({:?}) at {:?}", e.orbit_id(), e.epoch_mjd_tdb());
        }
    }
}
# Ok::<(), empyrean::Error>(())
```

All three are `None` when the failure belongs to no single orbit, an
empty epoch grid, a missing kernel, a config the whole call was refused
on. Nothing is inferred from the message text: a field is filled only
when the boundary or the engine supplied that value, so absent means
*not known*, never *not applicable*. `Display` renders whatever is
present after the message, so a caller that only logs the error still
sees it.

## When an observation file is refused, it names the line

A refused ADES or 80-column file fails `Context::read_ades` with an `Error`
that carries the refusal itself: which one, the line, the column the refusal
names and the offending value.

```rust,no_run
# let ctx = empyrean::Context::from_data_dir(None)?;
# let text = "";
match ctx.read_ades(text) {
    Ok(obs) => { let _ = obs; }
    Err(e) => {
        if let Some(a) = e.ades_error() {
            eprintln!(
                "{:?} at line {:?}, column {:?}, value {:?}",
                a.kind(), a.line(), a.column(), a.value(),
            );
        }
    }
}
# Ok::<(), empyrean::Error>(())
```

`Error::line()` and `Error::column()` read the same fields without the
intermediate. A field the refusal does not state is `None`, never a
placeholder.

## Result weight

`PropagationResult` holds two independent things: the owned copies you
read (`states`, `object_ids`, `events`, `mixtures`) and the engine-side
result that backs the lazy accessors, `covariance_series_cartesian`,
`covariance_at_cartesian`, `joint_at`, `mixture_at`. The second is the
larger by an order of magnitude, around 64 kB per (orbit, epoch) against
roughly 4 kB for the states, and it is held for the whole scope.

`into_states` gives it back at the point you take the states:

```rust,no_run
# let ctx = empyrean::Context::from_data_dir(None)?;
# let orbits = empyrean::query_sbdb(&["Apophis"], None)?.orbits;
# let epochs = vec![empyrean::Epoch::from_mjd_tdb(65000.0)];
# let config = empyrean::PropagationConfig::default();
let states = ctx.propagate(&orbits, &epochs, &config)?.into_states();
# let _ = states;
# Ok::<(), empyrean::Error>(())
```

Consuming `self` is what makes it safe: the lazy accessors take `&self`,
so the type system proves none can be called afterwards. There is no
config flag to set and nothing to get wrong: a caller that wants the
tagged covariance simply does not call it. Those are the numbers to size
a chunk from; both are resident-set figures on one machine, so read them
as the ratio and the order of magnitude.

## Data directory and offline operation

`Context::from_data_dir` loads the Standard-tier kernel set, acquiring
whatever the tier needs and the directory does not have.
`Context::from_data_dir_with` is its superset ( `from_data_dir_with(dir,
DataDirOptions::default())` is exactly `from_data_dir(dir)`) and `refresh:
false` is why it exists. Strict offline resolves the tier's kernels from the
directory alone (no HTTP HEAD, no download, no staleness check) and fails
naming **every** file the tier needs and the directory lacks, as a list on
`Error::missing_data_files()` rather than as prose a caller would have to
split. Nothing is degraded to make an incomplete directory work: no
lower-tier fallback, no download-just-this-one, no partially loaded context.
The exception is the pair `eopc04.1962-now` and `finals2000A.all`, which
only fits read: a directory with neither loads and propagates, and each fit
of ground observations is then refused, naming both.

`Context::new_minimal(de440, gm)` loads only a planetary ephemeris and a
gravitational-parameter file: enough for coordinate transforms and
`Approximate` propagation, not for orbit determination or topocentric
ephemerides. `Context::with_spk(path)` layers an additional SPK file
(a spacecraft or the asteroid perturber set) onto a loaded context.
`Context::get_states` reads SPK body states (target relative to centre) at
given epochs.

`download_data` provisions without loading: it downloads and caches the
kernel set and stops there, so a provisioning step never pays for a
context assembly it would immediately discard. It is idempotent: files
already present are kept.

A fetch that was attempted and failed is missing data, not an I/O
fault: it comes back on `Error::code`'s missing-data category with a
message leading `"Data download failed: "` and naming the failing
kernel by URL. The two shapes of that category are distinguishable: a
non-empty `Error::missing_data_files()` is a named set the directory
does not have with no fetch attempted; the `"Data download failed: "`
prefix is an acquisition that was tried and did not land. The remedy
for the second is connectivity or a pin the upstream still serves,
never a local file repair.

```rust,no_run
use empyrean::{Context, DataDirOptions, DataTier};

// Provision once, with the network.
let dir = empyrean::download_data(None)?;

// From here on, never reach for it. Any absent file fails the
// construction and is named in the error.
let ctx = Context::from_data_dir_with(
    Some(&dir),
    DataDirOptions { refresh: false, tier: DataTier::Standard },
)
.inspect_err(|e| {
    for missing in e.missing_data_files() {
        eprintln!("absent: {missing}");
    }
})?;
# let _ = ctx;
# Ok::<(), empyrean::Error>(())
```

`EMPYREAN_OFFLINE=1` is a floor, never an override: it downgrades a
requested `refresh: true` to `false` and says so on stderr, and it can
never turn a `false` into a `true`. Only the exact value `1` asserts it.
`offline_floor_is_active()` reports whether it is in force, for a caller
that does network work of its own before building a context. It binds
`Context::from_data_dir` too: that constructor is
`from_data_dir_with(dir, DataDirOptions::default())`, and a floor that
covered the superset but not the default would be no floor at all.
`download_data` has no offline form (reaching the network is the whole
call), so under the floor it refuses with an error naming the variable
rather than provisioning anyway.

`DataTier` selects which kernel set has to be on disk: Approximate,
Basic, or Standard (the default), and lines up with the
`ForceModelTier` a propagation then runs under.

## What the crate exports

Every name below is re-exported at the crate root unless a module is given;
docs.rs is the reference for each.

| Area | Names |
|------|-------|
| Context and data | `Context`, `DataDirOptions`, `DataTier`, `default_data_dir`, `download_data`, `offline_floor_is_active`, `EarthOrientationCoverage`, `EarthOrientationKernelRole`, `earth_orientation_kernel_coverage` |
| Time | `Epoch`, `TimeScale`, `iso_to_mjd`, `mjd_to_iso`, `mjd_to_mjd` |
| Coordinates | `CoordinateState`, `Frame`, `Origin`, `Representation`, `frame_to_int`, `int_to_frame`, `rep_to_int`, `int_to_rep`, `TransformResult`, `TransformedCoordinates` |
| Observers and queries | `Observer`, `ObserverEpoch`, `ObservationStamp`, `query_sbdb`, `query_horizons`, `query_horizons_vectors`, `query_observations`, `query_radar` |
| Propagation | `PropagationConfig`, `PropagationResult`, `PropagatedState`, `UncertaintyMethod`, `IntegratorChoice`, `DenseOrigin`, `CaptureCriterion`, `GR15_DEFAULT_EPSILON`, `DOP853_DEFAULT_EPSILON`, `AutoDecision`, `AutoRowBasis`, `PackedJoint`, `TaggedCovariance` |
| Orbit determination | `ODConfig`, `DetermineResults`, `SeedPrior`, `RejectionSchedule`, `NonGravSelection`, `CrAreaToMass`, `NuisanceCovariance`, `TTMinusUT1Offset` |
| Sessions and system handles | `Session`, `SessionDiff`, `BuiltSystem`, `SystemDescription`, `KernelRecord` |
| Planning | `PlanningConfig`, `PlanResult`, `PlanSurvival`, `DestructionProbability`, `DetectionInformation`, `PlanProduct`, `PlanStage`, `TwilightThresholds`, `CovarianceMetrics` |
| Files | `read_orbits_csv`, `read_orbits_json`, `read_orbits_parquet`; `write_orbits_*`, `write_ephemeris_*`, `write_events_*`, `write_residuals_*`, `write_fit_summary_*`, `write_nuisance_covariance_*`, `write_tt_minus_ut1_offsets_*` (each in `csv`, `json` and `parquet` forms) |
| Errors and versions | `Error`, `AdesError`, `PushError`, `GaussianSplitRefusal`, `version_string`, `versions`, `Versions` |
| Math | `split_gaussian`, `eigenvector_max_6x6`, `MixtureComponent` |

## Runtime requirement

This crate (via empyrean-sys) loads `libempyrean.{dylib,so}` at
run time, which is distributed separately as a binary release on
[GitHub](https://github.com/Empyrean-Dynamics/empyrean/releases) and
inside the published Python wheel. The path is resolved from the
`EMPYREAN_LIB` environment variable if set, else a `libempyrean.*`
sitting next to the loaded module, else next to the running executable, else
under an absolute `EMPYREAN_DATA_DIR` (the directory itself, then a `lib/` directory beside it),
else a build-time location: an
`EMPYREAN_LIB_DIR` override, a sibling `../target/release` build, or
a checksum-pinned prebuilt downloaded from the GitHub release (in
that order); no system library path setup is required.

Whichever path resolves, the library must be the one built for **this
crate's version**. empyrean-sys calls `empyrean_abi_version()` the moment
it opens `libempyrean` and compares it against the `EMPYREAN_ABI_VERSION`
it compiled with; any mismatch fails there and then, naming both numbers
and the resolved path, rather than reading your arguments through a
layout that moved. The number encodes the release, so pairing across
releases is exactly what it rejects. It encodes the **base** version
only, though: a version and its pre-releases share one number, so the
check cannot separate `0.12.0-rc.0` from `0.12.0`, and a boundary change
inside a pre-release cycle needs both sides rebuilt together rather than
caught here. The bundled and downloaded artifacts satisfy the pairing by
construction; only a hand-set `EMPYREAN_LIB` can pair the wrong two.

Prebuilt engine binaries are currently published for four targets:
macOS arm64 (`macos-aarch64`), macOS x86_64 (`macos-x86_64`), Linux
x86_64 (`linux-x86_64`), and Linux aarch64 (`linux-aarch64`); on other
targets the build stops with an error unless `EMPYREAN_LIB_DIR` points
at an engine build.

The full distribution surface (Python wheel, CLI binary, C SDK, this
Rust crate) lives at the
[main repository](https://github.com/Empyrean-Dynamics/empyrean);
see its README for installation paths and the cross-channel quickstart.

## Accuracy

Validated against JPL Horizons, `find_orb`, and GRSS across a curated
catalog spanning the dynamical populations (NEOs, MBAs, Trojans, TNOs,
comets, and more), with ASSIST as an additional propagation reference on
a subset. Sub-meter propagation accuracy on bounded timescales;
see the [validation notes](https://github.com/Empyrean-Dynamics/empyrean#validation)
in the main repository for the comparison setup.

## No guarantee of accuracy

empyrean performs numerical computations used in planetary-science and
mission-planning contexts. Outputs should not be used as the sole basis
for any decision (including but not limited to impact monitoring,
mission planning, collision avoidance, or navigation) without
independent verification. See the LICENSE file for the full terms.

## License

Source code in this crate is licensed under the
[BSD 3-Clause License](LICENSE). The closed-source `libempyrean`
runtime it loads at runtime is governed by a separate proprietary
binary license; see the main repository for the dual-license breakdown.

Copyright © 2024-2026 Joachim Moeyens. All rights reserved.

## Links

- Website: https://www.empyrean-dynamics.com
- Repository: https://github.com/Empyrean-Dynamics/empyrean
- Issues: https://github.com/Empyrean-Dynamics/empyrean/issues
