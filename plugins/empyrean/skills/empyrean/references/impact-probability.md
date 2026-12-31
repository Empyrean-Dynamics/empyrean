<!-- generated from empyrean-py/docs/cookbook/impact-probability.md by agentdocs.py; do not edit -->

# Close approach, B-plane, and impact probability

This is the planetary-science headline workflow: take an orbit with
covariance, propagate it through a planetary close approach, and
report $(B\cdot R,\, B\cdot T)$ geometry plus impact probability
under multiple uncertainty-mapping methods.

The examples below use the four canonical close-approach scenarios
shared with the empyrean 3D viewer: Apophis (2029 deep Earth flyby),
2024 YR4 (the current attention-getter), 2020 CD3 (a mini-moon
temporary capture), and 2008 TC3 (the first asteroid predicted to
impact Earth, before the Almahata Sitta airburst over Sudan in 2008).
The MJDs called out alongside each `query_sbdb` example match the
default jump-to epochs in the empyrean viewer so you can cross-walk
between this page and a rendered trajectory.

## Apophis through 2029

The first example below took about six minutes on a laptop (the 100,000-sample
Monte Carlo run is most of it); lower `n_samples` to try it quickly.

```python
import empyrean
from empyrean import UncertaintyMethod, MonteCarlo

empyrean.initialize()

orbits = empyrean.query_sbdb(["99942"])           # Apophis, with covariance
apophis = orbits.object_id[0].as_py()             # stable id key: "99942 Apophis (2004 MN4)"

end_epoch = empyrean.Epochs.from_mjd([63000.0], scale="tdb")   # 2031-05, past the 2029-04 CA

# One full propagation per method: the result tables tag every row
# with which method produced it, so you can compare in one query.
result = empyrean.compute_impact_probabilities(
    orbits,
    end_epoch,
    methods=[
        UncertaintyMethod.FIRST_ORDER,             # Φ Σ Φᵀ floor
        UncertaintyMethod.SECOND_ORDER,            # Park-Scheeres NL correction
        MonteCarlo(n_samples=100_000, seed=42),    # tail probability via VA sample
    ],
    body_filter=["Earth", "Moon"],                  # Apophis 2029 grazes the Moon's
                                                    # gravitational influence, include it
                                                    # for accurate IP.
)
ips = result.probabilities        # the table; result.warnings is the typed
                                  # warnings the runs raised (one row each,
                                  # raised_by_method names the run)

bp_result = empyrean.compute_b_planes(
    orbits,
    end_epoch,
    methods=[UncertaintyMethod.FIRST_ORDER, UncertaintyMethod.SECOND_ORDER],
    body_filter=["Earth"],
)
bps = bp_result.b_planes
```

An impact probability is the share of an orbit's uncertainty that meets the
body, so an orbit that declares no covariance has none:
`compute_impact_probabilities` refuses a batch that holds one, before anything
flies and under every method, with an error that names each such orbit by its
`orbit_id` (`orbit_index` and `orbit_id` on the exception place the first).
It does not return the other orbits' rows beside an absence that would read as
"no impact risk" for it. `compute_b_planes` still gives that orbit its nominal
B-plane: its rows carry `uncertainty_status == "no_covariance_declared"` and
every covariance, ellipse and probability column is null (never zero).
`plane_refusal` names why a row's uncertainty is withheld.

Both calls also refuse a close approach or an impact that the run formed no
record for, because its absence would read as "no close approach". Under
`UncertaintyMethod.MONTE_CARLO` an orbit whose declared covariance the engine
refuses as the source of its draws (a coordinate declared exactly known, say)
has no member and no record: `compute_impact_probabilities` refuses it first,
even when it meets no body, and `compute_b_planes` names its periapsis or its
impact; the same orbit answers under first order. Each refusal is a `RuntimeError` whose message
carries the engine's category: `(code -1)` for a refused input, `-2` for data
the context does not carry, `-4` for a flight that did not converge.

The impact-probability and B-plane calls take no integrator settings and fly
the engine's own tolerance, `1e-9`, not the `1e-7` an unset `epsilon` means in
`propagate`.

An orbit with a covariance that has no row in either table met no close
approach in the window.

Under `UncertaintyMethod.AUTO` both results also carry what `Auto` decided, the
tables `empyrean.propagate` returns for it: `auto_decisions`, `auto_windows`
and `auto_row_bases`, one row per orbit for each `Auto` method, in input order,
with the method on each row (`orbit_index` and `method` attribute a row to its
orbit and method). The destruction probability, the probability that the
object was destroyed at an earlier encounter, is stated here and not among the
warnings: a row climbed to Monte Carlo past such an encounter names it in
`auto_row_bases` (`climb == "rows_past_possible_destruction"`, with
`climb_destruction_probability`). Under an explicit method the three tables are
empty and the destruction probability is a warning.

Both calls dispatch one full propagation per method internally; the
cost scales linearly with `len(methods)`. For risk-list operations
across thousands of orbits, run `FIRST_ORDER` only and reach for the
non-linear methods on the screened-in subset.

## Reading the impact-probability table

`empyrean.ImpactProbabilities` is a quivr table with one row
per `(method × orbit × body)` close approach:

```python
# Drop into the Apophis 2029 row, second-order method
ap_2029 = (
    ips.select("object_id", apophis).select("method", "second_order")
)

print(f"closest approach     {ap_2029.epochs.to_iso()[0]}")
print(f"miss distance        {ap_2029.miss_distance_km[0].as_py():,.0f} km")
print(f"σ along miss vector  {ap_2029.sigma_distance_km[0].as_py():,.0f} km")
print(f"linear IP            {ap_2029.ip_linear[0].as_py():.3e}")
print(f"second-order IP      {ap_2029.ip_second_order[0].as_py():.3e}")
print(f"non-linearity κ      {ap_2029.nonlinearity[0].as_py():.3f}")
```

| Column                | Meaning                                                                    |
|-----------------------|----------------------------------------------------------------------------|
| `miss_distance_km`    | Closest-approach geocentric distance at the nominal trajectory             |
| `sigma_distance_km`   | 1σ uncertainty along the miss-distance direction (linearized)              |
| `effective_radius_km` | The body's physical radius; the impact probability is computed against the focused radius that `BPlanes.effective_radius_km` reports |
| `ip_linear`           | Linear (Φ Σ Φᵀ-mapped) impact probability; NaN on Monte Carlo rows         |
| `ip_second_order`     | Park-Scheeres second-order Gaussian IP (populated when method ≥ Jet2)      |
| `ip_mc`               | Monte-Carlo fraction `mc_n_impacts / mc_n_samples`                         |
| `nonlinearity`        | Local nonlinearity diagnostic at the close-approach epoch; included for completeness, do not use for method selection |

Compare the IP estimates across methods on the same row: divergence
between `ip_linear` and `ip_second_order` is the cleanest signal that
the linear approximation is breaking down.

## B-plane geometry

The B-plane is the encounter plane perpendicular to the hyperbolic
excess velocity vector. `empyrean.BPlanes` reports
$(B\cdot T,\, B\cdot R)$ coordinates plus the projected
covariance, in the canonical Kizner frame:

```python
ap_bp = bps.select("method", "second_order")

print(f"B·T               {ap_bp.b_dot_t_km[0].as_py():,.0f} km")
print(f"B·R               {ap_bp.b_dot_r_km[0].as_py():,.0f} km")
print(f"|B|               {ap_bp.b_mag_km[0].as_py():,.0f} km")
print(f"v_∞               {ap_bp.v_inf_km_s[0].as_py():.3f} km/s")
print(f"Earth radius      {ap_bp.body_radius_km[0].as_py():,.0f} km")
print(f"effective radius  {ap_bp.effective_radius_km[0].as_py():,.0f} km")

# 3σ uncertainty ellipse on the B-plane (semi-major / semi-minor in km,
# rotation angle in radians from the +T axis).
print(f"3σ ellipse: {ap_bp.semi_major_3sig_km[0].as_py():,.0f} × "
      f"{ap_bp.semi_minor_3sig_km[0].as_py():,.0f} km @ "
      f"{ap_bp.ellipse_angle_rad[0].as_py():.2f} rad")
```

In the Kizner frame the **T axis** is
$\hat T = (\hat S \times \hat k)/|\hat S \times \hat k|$, the inbound
asymptote $\hat S$ crossed with the ecliptic pole $\hat k$, so it lies
in the ecliptic plane, running approximately along the planet's orbital
motion. The **R axis** completes the right-handed triad,
$\hat R = \hat S \times \hat T$, pointing out of the ecliptic plane.
$B \cdot T$ is the *along-track / timing* coordinate and carries the
resonant-return / keyhole structure; $B \cdot R$ is the *cross-track*
coordinate and sets the minimum-distance miss.

Impact requires $|B| <$ `BPlanes.effective_radius_km`, the focused radius
$R_\mathrm{eff}^2 = R^2 (1 + v_\mathrm{esc}^2 / v_\infty^2)$ on the
asymptotic plane (the physical radius on a periapsis plane). The impact
probabilities are computed against that focused radius. The `BPlanes` row
reports both `body_radius_km` (the physical radius, 6,378.1 km for Earth)
and `effective_radius_km`. The `effective_radius_km` of an
`ImpactProbabilities` row (and of a `propagate` possible-impact event) is
the physical radius, not the focused one.

## Method comparison in one query

```python
# Side-by-side IP per method and body: each method has its own column.
ap = ips.select("object_id", apophis)
own_column = {
    "first_order": "ip_linear",
    "second_order": "ip_second_order",
    "monte_carlo": "ip_mc",
}
for method, column in own_column.items():
    rows = ap.select("method", method)
    for body, ip in zip(rows.body.to_pylist(), getattr(rows, column).to_pylist()):
        print(f"{method:14s}  {body:6s}  IP = {ip:.3e}")
```

For a screened-in object, the typical sanity-check pattern is:

- All three IP estimates **within an order of magnitude** of each
  other → linear gate is trustworthy
- `ip_second_order` ≪ `ip_linear` → linear is over-estimating; the
  second-order correction shrinks the encounter ellipse
- `ip_mc` diverges from both linear and second-order → tail
  probabilities matter; report the MC value

## Driving a virtual-asteroid sample with Monte Carlo

The `MonteCarlo(n_samples=...)` method handles VA sampling
internally: it draws from the input covariance, propagates each sample,
counts impacts. A million samples is a long run: this block took about an
hour and ten minutes on the same laptop, so lower `n_samples` to try it:

```python
mc = empyrean.compute_impact_probabilities(
    orbits,
    end_epoch,
    methods=[MonteCarlo(n_samples=1_000_000, seed=42)],
    body_filter=["Earth"],
).probabilities

ap_mc = mc.select("object_id", apophis)
print(f"sampled {ap_mc.mc_n_samples[0].as_py():,d} virtual asteroids")
print(f"  {ap_mc.mc_n_impacts[0].as_py() or 0:,d} impacted Earth")  # 0 impacts reads back as null
print(f"  IP_MC = {ap_mc.ip_mc[0].as_py():.3e}")
```

For finer-grained control (running propagation directly on the VA
sample and inspecting per-sample states), request `MonteCarlo` on
`empyrean.propagate` instead of `compute_impact_probabilities`;
the propagated sample comes back as one orbit per VA in
`result.states`, indexable by `orbit_id`.

## Cost guidance

Approximate per-encounter cost on a single thread, Standard force
model, ~5-year propagation:

| Method              | Cost vs FIRST_ORDER                                                       |
|---------------------|--------------------------------------------------------------------------|
| `FIRST_ORDER`       | 1×                                                                       |
| `SECOND_ORDER`      | ~5×                                                                      |
| `MonteCarlo(n=10⁵)` | ~10⁵× (purely sample-driven, embarrassingly parallel; set `num_threads` on the inner `PropagationConfig`) |

For large risk lists: `FIRST_ORDER` everywhere as the screening pass,
then `SECOND_ORDER` on the filtered subset, then `MonteCarlo` only on
the tail of objects with non-trivial linear IP.
