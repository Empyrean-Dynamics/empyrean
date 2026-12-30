# Orbit determination

Fit an orbit to ADES optical observations.

## End-to-end

```python
import empyrean

empyrean.initialize()

# Needs an ADES PSV file of observations: here apophis_2004_2021.psv, beside the script.
obs, radar = empyrean.read_ades("apophis_2004_2021.psv")  # optical + radar tables
fits = empyrean.determine(obs)                            # IOD + DC, every object
fit = fits.single()                                       # one object in, one fit out

print(f"converged={fit.converged}, "
      f"χ²_red={fit.summary.reduced_chi2:.2f}, "
      f"acceptable={fit.acceptability.fit_acceptable}")
```

`determine` fits **every** object the observations group into, keyed by
ADES identifier. `fits.summary` is a row per *input* object, delivered
or not; `fits.orbits` holds the ones that produced an orbit, and
`fits.residuals` carries every delivered fit's rows tagged with their
`object_id`. Index by identifier for the full single-object view:

```python
# Needs `multi_object_obs`: an observations table holding several objects,
# one of them 2024 YR4 (for example a read_ades of a multi-object file).
fits = empyrean.determine(multi_object_obs)
print(len(fits), "object(s);", len(fits.delivered), "delivered")

for object_id, failure in fits.failures.items():
    print(f"{object_id} produced no orbit: {failure.message}")

yr4 = fits["2024 YR4"]
print(yr4.acceptability.extrapolation_acceptable)
```

{func}`~empyrean.determine` runs initial orbit determination on the
observation arc, using Gauss + Herget refinement or systematic
ranging, to seed differential
correction, then iterates DC with adaptive outlier rejection.

## A refused observation file

A file the reader refuses raises {class}`~empyrean.AdesParseError`, a
`ValueError` that names where it failed:

```python
# Needs arc.psv, an ADES file (a malformed one raises the error handled here).
try:
    obs, radar = empyrean.read_ades("arc.psv")
except empyrean.AdesParseError as e:
    print(e.kind, e.line, e.column, e.value)
```

`line`, `column` and `value` are `None` when the refusal does not state
them.

## Re-fitting with a prior

When you already have an orbit (e.g. from SBDB) and want to fold in
new observations:

```python
prior  = empyrean.query_sbdb(["99942"])         # CometaryOrbits with covariance
prior  = empyrean.transform_orbits(prior, empyrean.CartesianOrbits).orbits  # refine needs Cartesian
new    = empyrean.query_observations(["99942"]) # MPC ADES
# The SBDB orbit declares A1 and A2, so solve those two and hold A3 fixed.
solve  = empyrean.SolveFor(marsden=[empyrean.ParamDisposition.SOLVED] * 2 + [empyrean.ParamDisposition.FIXED])
result = empyrean.refine(prior, new, config=empyrean.ODConfig(solve_for_flags=solve))  # DetermineResult
```

`refine` always uses the seed orbit's covariance as the Bayesian prior.
The orbit must carry a covariance, and there is no opt-out toggle:
calling `refine` is itself the prior-based path, the counterpart to
{func}`~empyrean.determine`, which fits from the observations alone.

A default `refine` solves the state only. An orbit that also declares a
covariance on a non-gravitational parameter (A1, A2, A3, DT, AMRAT or a
burn), as a fit that solved one does, is refused until the config names
each of them solved or considered:

```python
config = empyrean.ODConfig(solve_for=empyrean.SolveForParams.STATE_AND_NONGRAV)
result = empyrean.refine(fit.orbit, new, config=config)  # fit solved A1, A2, A3
```

## Fitting a burn

A spacecraft that burned between two tracking arcs is fitted with the burn
record it flew. `ThrustParams` states the arcs, the correction to start
from and the frame the corrections are in; the seed orbit carries a prior on
the burn on its packed joint (its thrust axes), and
`SolveFor(thrust=["solved"])` opens it. `refine` and `evaluate` take one
record, `determine` a dict keyed as `initial_orbits`:

```python
burns = ThrustParams(arcs=[arc], dv_corrections=[(0.0, 0.0, 0.0)], dv_frame="icrf")
fit = empyrean.refine(seed, obs, config=config, thrust_arcs=burns)
fit.thrust    # the arcs, the solved corrections and dv_frame
empyrean.propagate(fit.orbit, epochs, thrust_arcs=[fit.thrust])   # flies the burn
fits = empyrean.determine(obs, {"MyCraft": seed}, config=config, thrust_arcs={"MyCraft": burns})
```

`determine` reads the seed's declared burn variances as the prior only under
`ODConfig(seed_prior="parameters")`; under the default `starting_point` a burn whose variance rides the seed is refused by name (the text says `seed_prior = parameters` is needed), never solved with the variance dropped; `refine` always reads the whole joint. The solved burn's covariance stays on the fitted orbit's joint. Hand that
orbit to a call that takes no record (`generate_ephemeris`, impacts,
b-planes, `evaluate_plan`, `compute_visibility`) and it is refused by name,
never flown without the burn.

## Evaluating without fitting

To compute residuals only, no parameter update:

```python
# Needs `orbits` (the orbit of a fit) and `observations` (an observations table).
result = empyrean.evaluate(orbits, observations)
s = result.summary

# RA·cos(δ) and Dec residuals (arcsec). Note the upstream RMS values
# already apply the cos(δ) factor; they're sky-plane residuals, not
# raw RA differences, so they stay sensible near the poles.
print(f"sky RMS:  RA·cos(δ) {s.rms_ra_arcsec:.3f}'', Dec {s.rms_dec_arcsec:.3f}''")

# Along-track / cross-track decomposition is the more diagnostic view:
# AT >> CT means a timing-like residual (gravity model, light-time);
# CT >> AT means a geometry-like residual (frame, parallax). Available
# when the propagation populated sky-motion rates.
print(f"AT/CT RMS: AT {s.rms_along_track_arcsec:.3f}'', CT {s.rms_cross_track_arcsec:.3f}''")

# Per-observation residuals + diagnostics live on result.observations
# (an ObservationResults quivr table); filter with `.where()` to
# inspect outliers, leverage, Cook's distance, etc.
```

## Stateful sessions

For interactive workflows where you want to mask observations and
compare fits, use {class}`~empyrean.Session`:

```python
# Needs apophis.psv, an ADES file of observations.
sess = empyrean.Session("apophis.psv")
fit0 = sess.refine()

# Mask by row index in the obs-time-sorted arc (i.e. position in
# `sess.observations.sort_by("epoch_mjd_tdb")`, not file order). To
# mask a specific physical observation, look it up first via
# obs_id / epoch / station and convert to the sorted index.
sess.mask(7)
fit1 = sess.refine()

diff = sess.diff(0)               # compare to initial fit
print(f"Δχ²_red = {diff.reduced_chi2_delta:+.3f}")
```

Per-observation rejection diagnostics (Cook's distance, leverage,
fractional information loss) are emitted on
{class}`~empyrean.ObservationResults` for every fit; use those to
pick which observation to mask rather than guessing by index.

## Station biases

Short-arc fits and impact monitoring benefit from solving for
per-station nuisance biases (RA / Dec offsets, optionally a station
timing bias) alongside the orbit. Enable on
{class}`~empyrean.ODConfig`:

```python
# Needs `observations`, an observations table of several stations.
from empyrean import ODConfig, StationRADecConfig

cfg = ODConfig(
    fit_station_biases=True,
    station_radec=StationRADecConfig(sigma_prior_arcsec=0.5),
    # Per-observation weighting follows Vereš et al. 2017 by default.
)

fit = empyrean.determine(observations, config=cfg).single()

# Per-station fitted biases come back as a quivr table on the result.
biases = fit.station_biases
for row in zip(
    biases.obs_code.to_pylist(),
    biases.bias_ra_arcsec.to_pylist(),
    biases.bias_dec_arcsec.to_pylist(),
    biases.significance.to_pylist(),
):
    code, b_ra, b_dec, sig = row
    print(f"{code}  ΔRA={b_ra:+.3f}'' ΔDec={b_dec:+.3f}'' (σ={sig:.1f})")
```

Significance ≥ 3 indicates a real systematic worth keeping fitted.
The Schur-coupled marginalization means the reported σ already
includes uncertainty inherited through the orbit fit, so you can
report `bias_ra ± sigma_ra` directly without further inflation.

## Photometry

Attach a {class}`~empyrean.PhotometryConfig` to {class}`~empyrean.ODConfig`
and the fit adds an H/G photometric solution on the result's `photometry`
field (a {class}`~empyrean.PhotometryResult`), run after the orbit is
solved and never touching the state: the absolute magnitude `h`, the slope
parameters `slope1` / `slope2`, and their 3×3 `covariance`.

Survey-band magnitudes convert to V before the fit through
`band_conversions`, which defaults to the built-in MPC Magnitude Bands
table. A caller entry layers onto that table as
`PhotometryConfig(band_conversions={code: (offset_to_v, sigma)})`,
replacing a code the table carries or adding one it does not. The offset
applied to each band comes back per band on {class}`~empyrean.BandStat`'s
`offset_applied`, so a fit is auditable against the table it ran with.
Bands with no adopted V conversion are excluded from the photometric fit,
never silently: the LSST codes `Lu Lg Lr Li Lz Ly` carry no MPC default
until supplied, and the comet magnitude flags `T` and `N` are refused
regardless; each exclusion is counted in `n_mags_dropped_unconvertible`
and the offending codes listed in `dropped_bands`. The observations'
astrometry is unaffected.

## Weighting and catalog debiasing

Per-observation weights and pre-Gaia astrometric catalog debiasing are
on by default; {func}`~empyrean.determine` ships with the production
preset (Vereš, Farnocchia, Chesley & Chamberlin 2017, as the paper states
it: rules by observation type, station and catalogue at the floor-σ
policy, and its nightly law for CCD-class rows; plus EFCC2020 catalog-bias
correction at standard healpix resolution). Every row must state its
observation type (ADES `mode`): a row that states none is refused by name,
with its row index, observation id, station and mode. For most workflows
you don't need to touch these.

Under the hood the preset is a per-station noise model.
{class}`~empyrean.WeightingPreset`'s `EMPYREAN` default carries the Vereš,
Farnocchia, Chesley & Chamberlin 2017 rules, nightly law included, and a
{class}`~empyrean.WeightingLayer` of kind `OBSERVATORY_RULE` sets a
per-station 1σ (RA·cosδ, Dec) that combines with each observation's
reported σ under a {class}`~empyrean.SigmaPolicy` (`DEFAULT_ONLY` or
`FLOOR`). Layers in `additional_layers` resolve ahead of the preset's own
chain, the first matching layer winning, so they override the preset for
their stations and the preset is the fallback.
{class}`~empyrean.WeightingPreset`'s `NONE` carries no curated layers, so
weighting falls back to the uniform `default_sigma_arcsec` (1″): the
explicit uniform-weighting primitive, the same baseline
`WeightingConfig(enabled=False)` selects. Outlier rejection is a separate
pass ({class}`~empyrean.RejectionConfig`, {class}`~empyrean.RejectionKind`):
the default `ADAPTIVE` weights rejection by information loss, while
`CMC2003` is a tri-state hysteresis gate that rejects an observation above
its upper χ² threshold, recovers one below the lower, and holds the rest.
Every residual records the effective measurement covariance it was fitted
under (`residual_cov_ra`, `residual_cov_dec`, `residual_cov_corr`, the Σ
for which its Mahalanobis χ² is exact) and where it came from: the station
`obs_code` and the star catalog `ast_cat`.

To disable either pipeline, or to tune them:

```python
from empyrean import (
    ODConfig, NightlyScope, WeightingConfig, WeightingLayer, WeightingLayerKind,
    WeightingPreset, SigmaPolicy, DebiasingConfig, DebiasingResolution,
)

# Uniform 1″ weighting + no catalog debiasing, the unweighted baseline
cfg_unweighted = ODConfig(
    weighting=WeightingConfig(enabled=False),
    debiasing=DebiasingConfig(enabled=False),
)

# VFCC2017 stations plus a per-survey override for one observatory
cfg_custom = ODConfig(
    weighting=WeightingConfig(
        preset=WeightingPreset.VFCC2017,
        sigma_policy=SigmaPolicy.FLOOR,
        additional_layers=[
            WeightingLayer(
                kind=WeightingLayerKind.OBSERVATORY_RULE,
                obs_code="F51",
                sigma=(0.15, 0.15),         # 1σ RA·cos(δ), Dec in arcsec
                scale=1.0,
            ),
            WeightingLayer(
                kind=WeightingLayerKind.NIGHTLY_DEWEIGHTING,
                max_gap_days=0.3,
                nightly_scope=NightlyScope.CCD_ROWS,
            ),
        ],
    ),
    debiasing=DebiasingConfig(
        enabled=True,
        resolution=DebiasingResolution.HIRES,    # ~567 MB, NSIDE=256
        bias_dat_path="/path/to/hires/bias.dat", # required for HIRES
    ),
)
```

The default ``ODConfig().weighting`` already ends with the paper's nightly
law for CCD-class rows, so no nightly layer is needed. A
``NIGHTLY_DEWEIGHTING`` layer in ``additional_layers`` takes the place of
the preset's own, in gap and scope (the two never both apply); a station
rule alone leaves the preset's nightly law in place. The layer's
`nightly_scheme` picks the law (`NightlyScheme.VFCC2017`, the default, or
`NightlyScheme.FULL_BATCH`), a station rule's `sigma_scope` says whether its
sigma applies to every row or only to rows that state one (`SigmaScope`), and
`SigmaPolicy.REPLACE` makes a rule's sigma replace the stated one outright.
`RejectionConfig` takes a `schedule` (`RejectionSchedule.WORST_FIRST` or
`SIMULTANEOUS`) and a `max_rejected_rows`. The fit says what it used:
`fit.weighting_used` (table, sigma policy, nightly law and scope) and the
`weighting_table`, `sigma_policy`, `rejection` and `nightly_*` columns of the
fit summary, so a result never has to be read back against the request.
A debiasing resolution of `HIRES` needs its table path (`bias_dat_path`) and
is refused by name without one.

## Convergence tolerance

The default DC step-tolerance ($\Delta\mathbf{x}^\top \mathcal{N}\,\Delta\mathbf{x}$
on the parameter update) is ``1e-10``, the engine's: the statistical
``1e-5`` of the fit's own sigma polished to the noise floor, so that fits
begun from different orbits end at the same one (about 3% more time on
average). It suits impact-risk and close-approach assessment. Loosen to
``1e-5`` or, for survey-grade speed, ``1e-3``:

```python
cfg = ODConfig(convergence_tol=1e-3)
```

## Fit acceptability

{class}`~empyrean.AcceptabilityReport` is the post-fit verdict:
`fit_acceptable` requires convergence + positive-definite covariance +
reduced $\chi^2$ + RMS + residual isotropy thresholds;
`extrapolation_acceptable` adds arc-coverage and
$\sigma_a / \max(|a|, 1\,\mathrm{au})$ gates for trustworthy forward propagation.
