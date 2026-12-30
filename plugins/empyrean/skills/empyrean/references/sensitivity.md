<!-- generated from empyrean-py/docs/cookbook/sensitivity.md by agentdocs.py; do not edit -->

# Working with sensitivities

The `empyrean.StateSensitivities` and
`empyrean.ObservationSensitivities` tables hold per-epoch state
transition matrices (and their second-order tensors) for use in
covariance propagation, nonlinearity diagnostics, and Bayesian updates.

The examples below run in order, in one session. This block builds what the
later ones use (`orbits`, `epochs`, `observers`, `cov_0`, `cov_full` and `i`); it needs
the network the first time, because `query_sbdb` fetches Apophis from JPL SBDB
and caches it.

```python
import empyrean
import numpy as np

empyrean.initialize()

orbits = empyrean.transform_orbits(
    empyrean.query_sbdb(["99942"]), empyrean.CartesianOrbits
).orbits
joint = orbits.covariance.joint(0)
cov_0 = joint.state_block()                         # (6, 6) at the orbit's epoch
n = joint.width                                     # the state and the orbit's solved parameters
cov_full = np.zeros((n, n))
cov_full[np.tril_indices(n)] = joint.tri
cov_full = cov_full + cov_full.T - np.diag(np.diag(cov_full))
epochs = empyrean.Epochs.from_mjd([60750.0, 61000.0, 61500.0, 62000.0], scale="tdb")
observers = empyrean.Observers.from_codes(["F51"], epochs)
i = 0                                               # the row of an observation chain used below
```

## Getting a table in the first place

Partials exist whenever the propagation **traced the STM**. An input
covariance is one way to make the engine trace it; asking directly is
the other, and it is the one to reach for when there is no prior:

```python
from empyrean import PropagationConfig

result = empyrean.propagate(
    orbits, epochs, config=PropagationConfig(compute_stm=True)
)
result.sensitivity      # populated, with no input covariance anywhere
```

`compute_stm` applies on the ephemeris path too, where it fills the
observation Jacobians on
`empyrean.EphemerisResult.sensitivity`:

```python
eph = empyrean.generate_ephemeris(
    orbits,
    observers,
    config=empyrean.EphemerisConfig(
        propagation=PropagationConfig(compute_stm=True)
    ),
)
```

## Filter to one chain

Sensitivity tables hold every `(orbit, epoch)` row across all
propagated orbits; group with the standard quivr `select` pattern
before pulling matrices:

```python
result = empyrean.propagate(orbits, epochs)
apophis = orbits.object_id[0].as_py()
chain   = result.sensitivity.select("object_id", apophis)

epoch  = empyrean.Epochs.from_mjd([61500.0], scale="tdb")
phi    = chain.stms_array()[chain.index_at(epoch)]     # (6, 6) Φ matrix
```

### STM convention

`stms_array()` returns **cumulative** STMs:
$\Phi(t_i,\, t_0)$ at each output epoch $t_i$, referenced to
the orbit's *initial* epoch $t_0$ (the epoch on the input
``Orbits`` row). To get the segment STM between two non-initial
epochs, compose:

$$
\Phi(t_b,\, t_a) = \Phi(t_b,\, t_0)\, \Phi(t_a,\, t_0)^{-1}
$$

```python
t_a = empyrean.Epochs.from_mjd([61000.0], scale="tdb")
t_b = empyrean.Epochs.from_mjd([61500.0], scale="tdb")

i_a, i_b = chain.index_at(t_a), chain.index_at(t_b)
phi_ba = chain.stms_array()[i_b] @ np.linalg.inv(chain.stms_array()[i_a])
```

Multi-chain methods raise with a hint to filter: calling
`stms_array()` on a multi-orbit table raises:

```
ValueError: stms_array() requires a single chain but got 2 unique
orbit_ids: 'A', 'B'. Filter to one chain first:
sens.select("orbit_id", "<orbit_id>").stms_array(...)
```

## Propagating a covariance

Map an initial 6×6 covariance through the chain to the output epoch:

```python
epoch_t = empyrean.Epochs.from_mjd([60750.0], scale="tdb")
cov_t, dmu_t = chain.propagate_covariance(cov_0, i=chain.index_at(epoch_t))
```

`order="auto"` uses Park-Scheeres second-order Gaussian (Park &
Scheeres 2006) when STTs are available, else the linear map:

$$
\Sigma(t) = \Phi\, \Sigma_0\, \Phi^\top
$$

The order-2 correction adds the $O(\Sigma^2)$ Isserlis term plus
the mean shift $\Delta\mu = \tfrac{1}{2}\, \Psi : \Sigma_0$. See
Park &amp; Scheeres (2006), *Nonlinear Mapping of Gaussian Statistics:
Theory and Applications to Spacecraft Trajectory Design*, J. Guidance
Control Dyn. 29(6).

## Nonlinearity diagnostic

For Jet2-propagated chains, `chain.kappa(cov_0)` returns the per-epoch
local nonlinearity diagnostic, a scalar measure of how much the
second-order STT contribution would shift the propagated mean
relative to the linear map:

```python
second = empyrean.propagate(
    orbits, epochs, uncertainty_method=empyrean.UncertaintyMethod.SECOND_ORDER
)
kappas = second.sensitivity.select("object_id", apophis).kappa(cov_0)   # array of length n_t
```

The diagnostic is per-row, not a single number: the same orbit can
be linear at the last-observation epoch and strongly non-linear over
a multi-year propagation through a planetary close approach. Use it
qualitatively: large local values flag epochs where the first-order
covariance map is going to disagree with sample-based estimates.
Select the uncertainty method up front in
`empyrean.PropagationConfig` for the regime you expect.

## Observation-side partials

After `empyrean.generate_ephemeris`, the
`empyrean.ObservationSensitivities` table carries observation
Jacobians $\partial h / \partial x_0$ (and Hessians for
SECOND_ORDER):

```python
chain = eph.sensitivity \
    .select("orbit_id", orbits.orbit_id[0].as_py()) \
    .select("obs_code", "F51")

H             = chain.jacobians_array()       # (n_t, 6, n_params)
sigma_h, dmu_h = chain.propagate_covariance(cov_full)   # returns (cov, mean-shift)
```

`n_params` is 6 for state-only DC, 9 when fitting non-grav A1/A2/A3.

The six rows of `H` (and the six axes of `sigma_h`) are the
topocentric spherical observable, in this order:

| row | constant                   | observable | unit per input unit |
|-----|----------------------------|------------|---------------------|
| 0   | `SENSITIVITY_ROW_RANGE`    | range      | au                  |
| 1   | `SENSITIVITY_ROW_RA`       | RA         | deg                 |
| 2   | `SENSITIVITY_ROW_DEC`      | Dec        | deg                 |
| 3   | `SENSITIVITY_ROW_VRANGE`   | range rate | au/day              |
| 4   | `SENSITIVITY_ROW_VRA`      | RA rate    | deg/day             |
| 5   | `SENSITIVITY_ROW_VDEC`     | Dec rate   | deg/day             |

Range comes first, so row 0 is *not* RA. Index with the constants
rather than with literals: a hand-written `0` reads a range partial in
au where an RA partial in degrees was meant, and the result is finite
and plausible-looking either way. To get the sky-plane 2×2 in deg²,
take the RA/Dec submatrix (multiply the RA row and column by
$\cos\delta$ if you want it in the RA·cos δ convention that on-sky
residuals use):

```python
from empyrean import SENSITIVITY_ROW_DEC, SENSITIVITY_ROW_RA

rows = [SENSITIVITY_ROW_RA, SENSITIVITY_ROW_DEC]
cov_radec_deg2 = sigma_h[i][rows][:, rows]   # 2×2, deg²
```

The RA rate is $d\alpha/dt$, not $\dot\alpha\cos\delta$.
