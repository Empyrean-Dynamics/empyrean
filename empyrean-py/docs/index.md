# Quickstart

A complete propagation in a dozen lines:

```python
import empyrean

empyrean.initialize()                              # one-time, loads kernels

orbits = empyrean.query_sbdb(["99942"])            # CometaryOrbits (Apophis)

# A time-scale-aware epoch grid: the scale (TDB) is carried by the
# type, not asserted in a comment. Spans 2024-07, 2027-04, 2030-01.
epochs = empyrean.Epochs.from_mjd([60500.0, 61500.0, 62500.0], scale="tdb")
result = empyrean.propagate(orbits, epochs)

print(f"{len(result.states)} states, "
      f"{len(result.events.summary)} events, "
      f"{len(result.sensitivity)} STMs")
```

## Output structure

{class}`~empyrean.PropagationResult` carries the propagated states, the
events found along the way, the per-orbit delivery status, and the
uncertainty products:

```python
result.states             # CartesianOrbits (one row per epoch × orbit)
result.events             # Events (summary + 25 typed event sub-tables)
result.sensitivity        # StateSensitivities | None: STMs (STTs under SECOND_ORDER)
result.status             # OrbitStatuses: each input orbit delivered or failed
result.mixtures           # MixtureChains: adaptive Gaussian-mixture components
result.tagged_covariance  # TaggedCovariances | None: per-epoch covariance, kind-tagged
```

`result.status` holds one row per input orbit, marking it delivered or
failed with a classified `error_code` and `error_message` plus the
`first_row` / `num_rows` that locate its block, so a partial batch never
silently shortens `result.states` (`result.all_delivered` is the
batch-level check). These are all
[quivr](https://github.com/B612-Asteroid-Institute/quivr) tables:
columnar, PyArrow-backed, parquet-friendly.

**Output frame and origin** default to EclipticJ2000, heliocentric
(Sun-centered), MJD TDB epochs. To get ICRF or SSB-centered output,
set {attr}`~empyrean.PropagationConfig.frame` or transform via
{func}`~empyrean.transform_coordinates`.

## Inline configuration

Use the keyword shortcuts when you don't need a full config object:

```python
result = empyrean.propagate(
    orbits, epochs,
    force_model="basic",                # skip the 16 asteroid perturbers
    uncertainty_method="second_order",  # populate STTs
    num_threads=4,
)
```

For the full surface, build a {class}`~empyrean.PropagationConfig`.

## Quick reference

| You want…                              | Function                                      |
|----------------------------------------|-----------------------------------------------|
| Propagate orbits to target epochs      | {func}`empyrean.propagate`                    |
| Predict observations at observatories  | {func}`empyrean.generate_ephemeris`           |
| Fit an orbit to observations           | {func}`empyrean.determine`                    |
| Re-fit with a Bayesian prior           | {func}`empyrean.refine`                       |
| Residuals only, no fit                 | {func}`empyrean.evaluate`                     |
| Stateful, mask-and-refit OD            | {class}`empyrean.Session`                     |
| Impact probability                     | {func}`empyrean.compute_impact_probabilities` |
| B-plane geometry                       | {func}`empyrean.compute_b_planes`             |
| Observability per observatory and night | {func}`empyrean.compute_visibility`         |
| Rank candidate follow-up observations  | {func}`empyrean.evaluate_plan`                |
| Convert orbits, covariance included    | {func}`empyrean.transform_orbits`             |
| Convert bare coordinates               | {func}`empyrean.transform_coordinates`        |
| Body states                            | {func}`empyrean.get_states`                   |
| Observatory states                     | {func}`empyrean.get_observer_states`          |
| Pull an orbit from JPL SBDB            | {func}`empyrean.query_sbdb`                   |
| Pull predicted ephemeris from Horizons | {func}`empyrean.query_horizons`               |
| Pull observations from MPC             | {func}`empyrean.query_observations`           |
| Read ADES PSV observations             | {func}`empyrean.read_ades`                    |
| Look up the default data directory     | {func}`empyrean.default_data_dir`             |

```{toctree}
:maxdepth: 2
:hidden:
:caption: User guide

about
cookbook/propagation
cookbook/impact-probability
cookbook/orbit-determination
cookbook/sensitivity
cookbook/observability
cookbook/data-setup
cookbook/command-line
agents
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Reference

reference/frames-units
reference/glossary
reference/validation
api
```
