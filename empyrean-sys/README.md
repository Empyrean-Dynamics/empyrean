<img src="https://raw.githubusercontent.com/Empyrean-Dynamics/empyrean/main/docs/empyrean-dynamics-icon.png" width="140" alt="empyrean-sys">

# empyrean-sys
Low-level FFI bindings to the libempyrean astrodynamics C ABI

<a href="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml"><img src="https://github.com/Empyrean-Dynamics/empyrean/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://crates.io/crates/empyrean-sys"><img src="https://img.shields.io/crates/v/empyrean-sys.svg?style=flat-square&label=crates.io" alt="crates.io"></a>
<a href="https://docs.rs/empyrean-sys"><img src="https://img.shields.io/docsrs/empyrean-sys?style=flat-square&label=docs.rs" alt="docs.rs"></a>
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

empyrean-sys exposes the C ABI of `libempyrean` to Rust as raw,
`unsafe`, bindgen-generated declarations. It does not attempt to wrap,
type-check, or RAII-manage the underlying handles.

## Documentation and verification

- Documentation: <https://docs.empyrean-dynamics.com> (plain text for coding agents: <https://docs.empyrean-dynamics.com/llms.txt>)
- Using empyrean with coding agents: <https://docs.empyrean-dynamics.com/agents.html>
- Validation report: <https://validation.empyrean-dynamics.com/latest/validation_report.html>, every release compared across its Python, Rust, C and CLI channels and against JPL Horizons and ASSIST
- Scenarios: <https://github.com/Empyrean-Dynamics/empyrean-scenarios>, runnable walkthroughs (Python, Rust, notebooks) with reference-value tables
- PyPI: <https://pypi.org/project/empyrean/>

```toml
[dependencies]
empyrean-sys = "0.12.0-rc.0"
```

```rust
use empyrean_sys::*;

// All entry points are unsafe; pointer ownership and lifetime are the
// caller's responsibility. See include/empyrean.h at the repository
// root for the authoritative C ABI documentation.
unsafe {
    // Null data_dir = the platform default data directory; downloads
    // any missing kernels. Returns null on error (see empyrean_last_error).
    let ctx: *mut EmpyreanContext = empyrean_context_from_data_dir(std::ptr::null());
    assert!(!ctx.is_null());
    empyrean_context_free(ctx);
}
```

**Most users want the safe wrapper instead**; see the
[`empyrean`](https://crates.io/crates/empyrean) crate, which builds on
empyrean-sys to provide typed handles, `Result`-returning entry points,
and Rust-native lifetime management.

## What the bindings cover

The declarations track the full C ABI of this crate's own release. Each type below maps 1:1 onto a C struct; consult `include/empyrean.h` at the repository root for field-level semantics.

### The version number and the handshake

`EMPYREAN_ABI_VERSION` encodes the crate version as `major * 10000 + minor * 100 + patch`, so this release reports `1200`. It advances with every release, whether or not any boundary type changed, so the only reading it supports is equality: if the loaded engine reports a different value, it is a different release, and the fix is to rebuild against the matching header or repoint at the matching engine. There is no compatible range.

Only the base version is encoded; the pre-release suffix is not, so `0.12.0-rc.0` and `0.12.0` both report `1200`. The handshake therefore separates one version from another and never a version from its own pre-releases: both sides must be rebuilt together.

The check is enforced, not merely documented: the loader calls `empyrean_abi_version()` the moment it opens `libempyrean` and panics, naming both versions and the resolved path, if the engine disagrees. `dlsym` matches on symbol name alone, so without the check a stale engine picked up from `EMPYREAN_LIB` or a leftover `target/release` would read its arguments through the wrong layout. When the crate compiles, it also asserts the size of every struct and the offset of every field in the generated bindings, so a header and binding that drifted apart fail the build.

The engine binary this crate resolves is version-pinned by construction: the checksummed download in `build.rs` targets the `v{crate version}` tag, and the copy bundled in the Python wheel ships beside the wheel's own bindings. A manual `EMPYREAN_LIB` is the one path that can pair mismatched releases.

### Types and entry points

- **Batch orbit determination.** `empyrean_determine` groups the
  observations by ADES object identifier (permID / provID / trkSub),
  fits each group, and returns one `EmpyreanODObjectResult` per object
  in ascending `object_id` order inside `EmpyreanDetermineResults`. Each
  slot's `delivered` flag selects the live payload: a fully populated
  `EmpyreanODResult`, or a typed failure carrying the engine's `error`
  message and an `EMPYREAN_OD_FAILURE_*` `error_code` (`IOD`, `OD`,
  `RADAR_ONLY`, `DUPLICATE_OBS_IDS`, `OBSERVATION_CONVERSION`,
  `OBSERVER_CONSTRUCTION`, `EARTH_ORIENTATION_COVERAGE`,
  `NON_GRAV_NOT_RECOVERED`, `UNSUPPORTED_COORDINATE_SYSTEM`,
  `THREAD_BUDGET`, `MISSING_OBJECT_IDENTIFIER`,
  `UNKNOWN_OBSERVATORY_CODE`, `INFLUENCE`), with
  `result` NaN-poisoned so an unchecked read is obviously invalid rather
  than a plausible all-zero fit. One object's failure never aborts the
  batch; every object failing returns
  `EMPYREAN_DETERMINE_NONE_DELIVERED` (`-4`), which still populates the
  table and still requires freeing it. Seed orbits matching no group
  come back in `unmatched_orbit_ids` rather than being dropped, and each
  `EmpyreanObservationResult` in the table carries the `object_id` it
  was fitted under, so a caller may concatenate every object's rows
  into one flat table and still know which fit each row belongs to.
  Radar observations ride the same call as the optical set and are
  fitted jointly with it.
- **Acceptability verdicts and typed rejections.**
  `EmpyreanAcceptabilityReport` carries both `fit_acceptable` and
  `extrapolation_acceptable` alongside a per-gate `_ok` flag and, where
  the gate is numeric, the `_value` / `_threshold` pair behind it,
  convergence, reduced χ², RMS, residual isotropy, covariance, arc
  coverage, fractional σ_a, selection fraction, selected-arc coverage,
  trailing gap, radar fit, and kept coverage (`kept_coverage_*`, with
  `residuals_acceptable`), so a verdict serializes together with
  the number that produced it. `EmpyreanFitSummary` is the flat
  per-object row of that verdict (identity, status, counts, RMS,
  reduced χ², solved width, and the gates), written by
  `empyrean_fit_summary_write_parquet` / `_csv` / `_json`. Rejection
  reasons include
  `EMPYREAN_REJECTION_NON_FINITE_CHI2`,
  `EMPYREAN_REJECTION_MISSING_JACOBIAN`,
  `EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED`,
  `EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING`,
  `EMPYREAN_REJECTION_NEVER_ABSORBED`, and
  `EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED` (a roving-observer
  `247` / `270` or occultation `275` code, whose site travels with each
  observation, so there are no published planetodetic constants to look up),
  so a deselected observation always carries a reason rather than a bare
  flag. The codes are kept distinct because each names a different thing the
  caller can do: an unmodelled observatory, a kernel to load, or coordinates
  the ADES record already carries per observation.
- **The packed joint.** An orbit's whole uncertainty is one
  `EmpyreanPackedJoint`: the packed lower triangle over the state and every
  solved parameter, an axis layout naming which parameter each column
  belongs to, and the tags that say what the matrix describes. It is the
  single covariance home on input and output, and the flat 6×6 on a
  coordinate state is a derived view of its leading block. A joint that
  breaks its own layout is refused by a named `EMPYREAN_*` error code,
  never accepted and turned into a wrong answer.
- **Time scales, failure location and the night product.**
  `EMPYREAN_TIME_SCALE_UTC` (`0`), `EMPYREAN_TIME_SCALE_TDB` (`1`) and
  `EMPYREAN_TIME_SCALE_UT` (`2`) name the scale of every time the boundary
  takes or returns. `empyrean_error_location` (`EmpyreanErrorLocation`) and
  `empyrean_error_location_free` report which orbit, `orbit_id` and epoch a
  failed batch call failed on. `empyrean_compute_visibility` surveys an
  orbit against ground sites and fills an `EmpyreanVisibilityBatch`,
  released with `empyrean_visibility_result_free`.
- **Hard-object switches.** `EmpyreanODConfig::allow_arc_truncation`
  and `coorbital_enabled` are tri-state (`-1` engine default, `1` on,
  `0` off). Forbidding truncation makes an arc spanning a dynamical
  discontinuity fail loudly instead of delivering a fit of the
  reconcilable sub-arc with the rest tagged
  `EMPYREAN_REJECTION_OUTSIDE_ARC`; the co-orbital IOD lane is what
  recovers 2010 TK7 / 2020 XL5-class Earth co-orbitals.
- **Wide-parameter OD.** `empyrean_determine` / `empyrean_refine` solve
  beyond the 6-parameter state and the Marsden A1/A2/A3 non-gravitational
  block for the cometary outgassing time delay DT, the SRP area-to-mass
  ratio AMRAT, and per-segment thrust Δv corrections on continuous-thrust
  arcs, each partial produced analytically by the hyperdual integrator. The per-axis `EmpyreanSolveFor`
  (`marsden` / `dt` / `amrat` / `thrust_dispositions`) is read under
  `EMPYREAN_SOLVE_FOR_EXPLICIT`. Each axis carries a disposition rather
  than a flag: solved is estimated, considered is not estimated but still
  reaches the posterior through its measurement partials, and fixed is
  marginalized out. DT / AMRAT / thrust are refine-path solves:
  the input orbit must carry the corresponding prior (its declared variance)
  to open the axis, and requesting an axis without its prior errors out
  rather than returning a zeroed or defaulted column. `EmpyreanODResult`
  echoes the partition it actually ran on `dispositions` (the only place a
  *considered* axis is visible, since it occupies no solved slot), reports
  per-declared-segment `thrust_delta_m_per_s` and
  `thrust_correction_covariances` (NaN-filled where a segment was not
  solved), and carries `warnings` / `num_warnings` for covariance it was
  handed and deliberately did not use. Consider analysis is not a
  conservatism knob: with cross terms to the solved axes the correction is
  sign-indefinite, so a considered axis can tighten the posterior.
- **Tagged solved covariance.** `EmpyreanSolvedCovariance` carries the
  fitted-parameter identities alongside the matrix: `marsden_slots`,
  `dt_slot`, `amrat_slot`, and `thrust_slots` locate each parameter's
  row/column, with `EMPYREAN_SLOT_NONE` marking an axis that was not solved.
  Read a parameter's variance by its slot; the `width` alone is ambiguous.
- **Post-OD photometry.** With `EmpyreanODConfig::has_photometry` set,
  `EmpyreanPhotometryConfig` requests a fit recovering absolute magnitude
  `H` and the phase-function slopes from the observation magnitudes,
  climbing the H-only → HG12 → HG1G2 ladder (Muinonen et al. 2010) to the
  richest model the arc's phase coverage supports. `EmpyreanODPhotometryResult`
  reports the fitted `h` / `slope1` / `slope2`, the `model_used`, a 3×3
  `covariance` giving an honest 1σ on `h`, plus
  `n_mags_dropped_unconvertible` and the distinct offending band codes
  in `dropped_bands` when magnitudes could not be converted to V; the
  observations' astrometry is unaffected.
- **Ephemeris covariances and warnings.** Each `EmpyreanEphemerisEntry`
  carries a 6×6 sky-plane covariance over (rho, RA, Dec) and their rates
  in (au, deg) units, and the aberrated (light-time corrected)
  barycentric ICRF Cartesian state at the photon-emission epoch with its
  own 6×6 covariance: `has_covariance` / `has_aberrated_covariance`
  gate each block (absent unless the input orbit carried a state
  covariance). `EmpyreanEphemerisResult` returns run-level non-fatal
  `warnings`, e.g. Earth-orientation kernel coverage gaps served by the
  analytic IAU 2006 fallback, or rows whose sensitivity chain was
  skipped.
- **Per-observation diagnostics.** `EmpyreanObservationResult` carries
  radar delay/Doppler residuals (observed − predicted, seconds / hertz,
  with `radar_chi2`, `radar_dof`, `radar_probability`, and the combined
  `radar_variance`), the D-optimality `influence_information_loss` on
  removal (+∞ marks an indispensable observation), and
  `along_cross_covariance_arcsec2` completing the 2×2 along/cross-track
  covariance.
- **The solver's stopping verdict.** `EmpyreanODResult` carries ten
  fields saying how the solve ended, ints before doubles:
  `termination` (one of the ten `EMPYREAN_SOLVER_STOP_*` codes, where
  `NOT_REPORTED` (`0`) is nothing-reported and `UNRECOGNIZED` (`9`) is a
  stop the engine build cannot name, never the same claim),
  `gn_step_qnorm` (the **undamped** Gauss-Newton step's quadratic form
  at the delivered iterate, the quantity `convergence_tol` bounds and
  the only step norm comparable to it), `mu_final`, `accepted_steps`,
  `final_solve_iterations`, and the five `stall_*` fields
  (`stall_delivered`, `stall_underlying_stop`, `stall_gn_qnorm`,
  `stall_convergence_tol`, `stall_optical_reduced_chi2`) describing a
  fit the stable-stall acceptance delivered rather than a convergence
  criterion. `update_norm` is the μ-**damped** last accepted step and is
  not comparable to `convergence_tol`; read these instead.
- **Covariance trust verdict.** `EmpyreanODResult::covariance_trust`
  reports an event-aware verdict on the delivered covariance
  (`EMPYREAN_COVARIANCE_TRUST_*`): `TRUSTED`, `ENCOUNTER_INTERVENES`
  (with the intervening close-approach or high-nonlinearity event and
  whether a second-order state-only correction can recover it), or
  `WEAKLY_DETERMINED_HIGH_N`. `NOT_EVALUATED` means no gate ran;
  absence of a verdict is not trust.
- **Impact-probability detail.** Each `EmpyreanImpactProbability` row
  carries the geodetic impact point (latitude / longitude / altitude on
  the body's reference ellipsoid, when the surface projection is
  available), the Monte-Carlo 95% binomial confidence half-width on
  `ip_mc`, the second-order corrected mean miss distance with its 1σ
  uncertainty and skewness, the closest-approach distance `gradient`
  (6-vector) and `distance_hessian` (6×6) with respect to the initial
  state, and the adaptive Gaussian-mixture component count.
- **Plan evaluation.** Radar candidates in `EmpyreanPlanCandidate`
  carry the effective SNR (linear power ratio), one-way range (km),
  link-budget provenance notes, and the measurement mode;
  `EmpyreanPlanResult` carries the predicted optical ephemeris (epoch
  MJD TDB, RA, Dec per optical candidate). `EmpyreanObservatoryConfig`
  additionally declares `min_elevation_deg` and the
  `has_max_sun_altitude_deg` / `max_sun_altitude_deg` pair (unset takes the
  engine's default of −18°, astronomical twilight; the `has_` switch exists
  because `0.0` is a legal solar altitude, so a defaulted zero would plan a
  campaign in daylight). Both are marshaled across in full and are read by
  `empyrean_compute_visibility`; `empyrean_evaluate_plan` does not apply
  them.
- **Basis-tagged mixture components.** Each `EmpyreanMixtureComponent`
  is tagged with the reference `frame` and center-body `origin` (NAIF
  id) its mean and covariance are expressed in.
- **Data provisioning and strict offline.**
  `empyrean_context_from_data_dir_with` takes `EmpyreanDataDirOptions`
  (`refresh`, `tier`); a null or zeroed struct reproduces
  `empyrean_context_from_data_dir` exactly.
  `refresh = EMPYREAN_DATA_REFRESH_OFF` resolves the tier's kernels
  from `data_dir` alone and fails naming **every** absent file (no
  lower-tier fallback, no partially loaded context) with the list
  retrievable through `empyrean_missing_data_files` as structured
  entries rather than a string to split (file names may contain the
  separator); release it with `empyrean_missing_data_files_free`.
  `eopc04.1962-now` and `finals2000A.all`, which only fits read, are the
  exception: a directory with neither loads, and each fit of ground
  observations is refused, naming both.
  `empyrean_download_data` provisions a data directory without building
  a context at all. The engine's data manager reads
  `EMPYREAN_OFFLINE` and `EMPYREAN_DATA_DIR` here: `EMPYREAN_OFFLINE=1` is a
  floor that switches the network off whatever `refresh` says and that
  nothing switches back on, and a null `data_dir` resolves through
  `EMPYREAN_DATA_DIR`, then the platform data directory.

## Runtime requirement

empyrean-sys opens `libempyrean.{dylib,so}` at run time via
`libloading` (dlopen). The library is distributed separately as a
binary release on
[GitHub](https://github.com/Empyrean-Dynamics/empyrean/releases) and
inside the published Python wheel.
The FFI bindings are pre-generated and committed, so no C header,
libclang, or bindgen is needed to build.

### Lookup order

Every location below is tried in order, and the first that opens wins.

| # | Location | What it is for |
|---|----------|----------------|
| 1 | `EMPYREAN_LIB` | Explicit override. A full path names an exact file; a bare name defers to the OS loader search. |
| 2 | Beside the **loaded module** (`dladdr`) | A relocatable artifact that bundles its own engine: a Python wheel finding the `libempyrean.*` shipped beside its extension. |
| 3 | Beside the **running executable** (`current_exe`) | A binary that ships the engine next to itself. Uses `/proc/self/exe` (Linux) or `_NSGetExecutablePath` (macOS), so it holds however the process was started. |
| 4 | An explicitly set, **absolute `EMPYREAN_DATA_DIR`**, then a `lib/` sibling of it | A deployment already staging kernels under one mount can stage the engine with them. Explicit and absolute only (see below). |
| 5 | The path recorded at **build time** | An `EMPYREAN_LIB_DIR` override, a sibling `../target/release` build, or a checksum-pinned download from the GitHub release tagged `v{crate version}`, in that order, resolved by `build.rs` on the machine that runs the build. `EMPYREAN_FORCE_DOWNLOAD=1` skips the sibling build, and the download cache is under `$XDG_CACHE_HOME/empyrean` (else `~/.cache/empyrean`). This is what `cargo add empyrean` relies on: the engine `build.rs` downloaded into the cache is found again here. |

Rules 2 and 3 answer the same question by different means, and both are
needed. `dladdr` names the module that links this crate, which is the
only thing that can find a wheel's bundled engine, but for a *main
executable* glibc echoes back a relative `argv[0]`, so a binary started
as `./myapp` or by bare name through `PATH` yields a relative directory.
Resolving that against the working directory would let a library planted
there load first, so it is refused; `current_exe` asks the kernel
instead, where there is no relative form to guard against.

**Why rule 4 is narrow.** It is the only rule whose directory is
routinely user-writable, so it is the only one with conditions. The
platform default data directory is **not** searched: it is where the
engine *downloads kernels into*, and nothing ever deliberately stages an
engine there; treating a download target as a code location would rank
it ahead of the build-time path, the one candidate whose contents were
checksum-pinned. And a relative `EMPYREAN_DATA_DIR` is refused by name
rather than used, for the same reason rule 2 refuses a relative module
directory: it would resolve against the process's working directory, so a
`libempyrean` planted wherever the program happened to be started from
would load ahead of everything after it. Set it to an absolute path.

**Why rule 5 is last, not gone.** It is the one candidate that describes
the *build* machine rather than this one (`../target/release` under a
checkout, `~/.cache/empyrean/...` under the builder's home), and on that
machine it is exactly right, which is what makes `cargo add empyrean`
work with no setup at all. Ordering is what makes it safe: everything
that could have travelled with the binary is tried first, so a copied or
containerized binary resolves an engine that is actually there rather
than one the build host happened to have.

Note that no candidate is checksum-verified at *run* time. The pin in
`checksums.txt` is enforced when `build.rs` downloads, which is why the
order above is the whole of the trust story.

When every rule fails, the error names each one in turn with the reason
it did not serve, and the `empyrean` wrapper returns it from every entry
point reachable before a context exists: the `Context` constructors, and
the free functions (`version_string`, `read_orbits_*`, `query_*`, the
time and math helpers, `Session::new`) a program may well call first. The
code is `-6`, outside the engine's own `-1..-5`, because the engine is
what failed to be there. Through the Python API it arrives as a
`RuntimeError` carrying the same message; Python has no equivalent of the
`ENGINE_NOT_LOADED` constant to match on, so key on the text if you need
to. Nothing panics deep in a later call, and nothing has to be guessed
from a single path.

### Containers

The engine is not on the image unless it was put there, and nothing about
the build host survives into it. Two things to bake:

```dockerfile
# 1. The engine, beside the binary; rule 3 finds it with no environment set.
COPY libempyrean.so /app/
COPY target/release/myapp /app/
# (or leave it anywhere and name it: ENV EMPYREAN_LIB=/opt/empyrean/libempyrean.so)

# 2. The kernels, and a refusal to reach the network for them.
COPY data/ /opt/empyrean/data/
ENV EMPYREAN_DATA_DIR=/opt/empyrean/data
ENV EMPYREAN_OFFLINE=1
```

`EMPYREAN_DATA_DIR` must be absolute; a relative value is refused, and
the error says so. `EMPYREAN_OFFLINE=1` is a floor, not a switch: it
downgrades a refreshing context construction to strict offline and says
so on stderr, and it can never turn strict offline back into a download.
A strict context either has the whole requested tier on disk or fails
naming every file it does not have. Staging the engine under
`$EMPYREAN_DATA_DIR` (or a `lib/` sibling of it) also works (that is
rule 4), which keeps a single mount carrying both halves.

`checksums.txt` pins one more thing than the tarball hashes. A hash
proves *which bytes* were downloaded, never which struct layouts they
hold, and `EMPYREAN_ABI_VERSION` cannot close the gap either; it
encodes the base version, so every build inside one release cycle
reports the same number while `EmpyreanOrbit` can grow underneath it.
So the file also carries a `# Header-SHA256:` line naming the
`include/empyrean.h` the pinned binaries were built from, and in a
checkout `build.rs` refuses to link a downloaded prebuilt when the
header in the tree hashes to anything else, pointing at a local
`empyrean-c` build or an `EMPYREAN_LIB_DIR` engine built from that
exact header. The guard is inert for the packaged crate from
crates.io, which ships no header, and for `EMPYREAN_LIB_DIR`, which is
an override the caller owns.

Prebuilt engine binaries are currently published for four targets:
macOS arm64 (`macos-aarch64`), macOS x86_64 (`macos-x86_64`), Linux
x86_64 (`linux-x86_64`), and Linux aarch64 (`linux-aarch64`). On other
targets the build stops with an error unless `EMPYREAN_LIB_DIR` points
at an engine build.

## License

Source code in this crate is licensed under the
[BSD 3-Clause License](LICENSE). The closed-source `libempyrean`
runtime it loads at runtime is governed by a separate proprietary binary
license; see the main repository for the dual-license breakdown.

Copyright © 2024-2026 Joachim Moeyens. All rights reserved.