//! PyO3 bindings for the empyrean v0.7.0 safe wrapper.
//!
//! Surfaces the v0.7.0 public API: propagation, ephemeris, orbit
//! determination, transforms, and observation-plan evaluation. Thrust,
//! the visibility survey, and the Full force-model tier are not exposed
//! in this release.

// PyO3 `#[pyfunction]` signatures mirror the Python API surface one-to-one, so
// several take more than clippy's 7-argument threshold by design. The numpy
// marshaling also uses explicit index loops over fixed-size covariance/state
// matrices, and a few PyO3 return types are genuinely complex tuples.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::type_complexity)]

use numpy::ndarray::{Array1, Array2, Array3, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::sync::OnceLock;

mod fit_path;
mod warnings;

// A packed-joint wire refusal surfaced to Python. The engine refuses a prior
// it cannot accept (an invalid layout, a triangle length that disagrees with
// the width, a retired or unknown discriminant, an epoch mismatch) by name
// with a dedicated negative C code (−40…−50) rather than collapsing every
// cause to one message. This is the ONE exception type that carries the
// variant name and the C message; the richer Python-side class (with the
// `PushErrorVariant` enum) wraps it in the pure-Python package.
pyo3::create_exception!(
    _empyrean_rs,
    PushError,
    pyo3::exceptions::PyValueError,
    "A packed-joint wire refusal (C codes -40..-50): args are (variant_name, message)."
);

// An observation file the reader refused. The whole message names the line;
// the exception carries the typed cause as attributes `kind` (the refusal's
// snake_case name), `line`, `column`, `value` (each `None` where the refusal
// names none) and `reader_message`.
pyo3::create_exception!(
    _empyrean_rs,
    AdesParseError,
    pyo3::exceptions::PyValueError,
    "An observation file the reader refused: .kind, .line, .column and .value say where and why."
);

// ══════════════════════════════════════════════════════════
//  Global state
// ══════════════════════════════════════════════════════════

static CONTEXT: OnceLock<empyrean::Context> = OnceLock::new();

/// The SPK files the first `initialize` attached, canonical paths.
static LOADED_SPK: OnceLock<Vec<String>> = OnceLock::new();

fn get_context() -> PyResult<&'static empyrean::Context> {
    CONTEXT.get().ok_or_else(|| {
        PyRuntimeError::new_err("empyrean not initialized. Call empyrean.initialize() first.")
    })
}

/// Map a wrapper failure into a Python exception **without dropping any
/// of its structured payload**.
///
/// [`empyrean::Error`] carries two things the message only renders as
/// text, and both reach Python as real attributes rather than as prose a
/// caller would have to parse back apart:
///
/// * `missing_data_files`: the files a data shortfall named. Present
///   whenever the engine named a shortfall, and the exception is then a
///   [`FileNotFoundError`] (an `OSError`, which is what a Python caller
///   reaches for when files are absent) instead of a `RuntimeError`.
/// * `orbit_index` / `orbit_id` / `epoch_mjd_tdb`: where in the
///   caller's batch the failure happened. A batch call fails as a whole,
///   so without these the only route to the offending member is to
///   re-run the batch one orbit at a time.
///
/// The positional attributes are set unconditionally, `None` included,
/// so `except Exception as e: e.orbit_index` is always readable and a
/// caller never has to `getattr` defensively. `missing_data_files` stays
/// conditional: it selects the exception type, and attaching an empty
/// list to every `RuntimeError` would claim a data shortfall that did
/// not happen.
fn to_pyerr(e: empyrean::Error) -> PyErr {
    Python::attach(|py| {
        if let Some(a) = e.ades_error() {
            let err = AdesParseError::new_err(e.to_string());
            let value = err.value(py);
            let set = value
                .setattr("kind", a.kind().name())
                .and_then(|()| value.setattr("line", a.line()))
                .and_then(|()| value.setattr("column", a.column()))
                .and_then(|()| value.setattr("value", a.value()))
                .and_then(|()| value.setattr("reader_message", a.message()));
            if let Err(attach_failed) = set {
                attach_failed.set_cause(py, Some(err));
                return attach_failed;
            }
            return attach_error_location(py, err, &e);
        }
        let files = e.missing_data_files();
        let err = if files.is_empty() {
            PyRuntimeError::new_err(e.to_string())
        } else {
            let err = pyo3::exceptions::PyFileNotFoundError::new_err(e.to_string());
            match PyList::new(py, files) {
                Ok(list) => {
                    if let Err(attach_failed) = err.value(py).setattr("missing_data_files", list) {
                        // Never let the bookkeeping failure mask the
                        // real one; chain it so neither is lost.
                        attach_failed.set_cause(py, Some(err));
                        return attach_failed;
                    }
                    err
                }
                Err(build_failed) => {
                    build_failed.set_cause(py, Some(err));
                    return build_failed;
                }
            }
        };
        attach_error_location(py, err, &e)
    })
}

/// Attach the three positional attributes to an exception, whatever its
/// type.
///
/// Split out of [`to_pyerr`] because the contract is "set on **every**
/// exception raised from a wrapper failure", and the `BuiltSystem`
/// identity guard raises its own `ValueError` without going through
/// `to_pyerr`. A caller writing `except Exception as e: e.orbit_index`
/// must not hit an `AttributeError` there.
///
/// Set unconditionally, `None` included, so the attributes are always
/// readable and no caller has to `getattr` defensively.
fn attach_error_location(py: Python<'_>, err: PyErr, e: &empyrean::Error) -> PyErr {
    let attached = {
        let value = err.value(py);
        value
            .setattr("orbit_index", e.orbit_index())
            .and_then(|()| value.setattr("orbit_id", e.orbit_id()))
            .and_then(|()| value.setattr("epoch_mjd_tdb", e.epoch_mjd_tdb()))
    };
    if let Err(attach_failed) = attached {
        // Never let the bookkeeping failure mask the real one.
        attach_failed.set_cause(py, Some(err));
        return attach_failed;
    }
    err
}

/// The stable variant name of a packed-joint wire refusal, mirroring the
/// wrapper's [`empyrean::PushError`] variants by name.
fn push_error_name(v: empyrean::PushError) -> &'static str {
    use empyrean::PushError as P;
    match v {
        P::LayoutInvalid => "LayoutInvalid",
        P::TriangleLength => "TriangleLength",
        P::WidthMismatch => "WidthMismatch",
        P::UnknownFunctional => "UnknownFunctional",
        P::UnknownProvenance => "UnknownProvenance",
        P::RetiredDiscriminant => "RetiredDiscriminant",
        P::EpochMismatch => "EpochMismatch",
        P::EngineRefused => "EngineRefused",
        P::UnsupportedInputKind => "UnsupportedInputKind",
        P::UnknownAssertedSource => "UnknownAssertedSource",
        P::TransformCovarianceUnsupported => "TransformCovarianceUnsupported",
        P::ComponentWithoutValidityIndex => "ComponentWithoutValidityIndex",
        P::RowPastStruckComponent => "RowPastStruckComponent",
    }
}

/// The message a Python caller sees for a packed-joint wire refusal.
///
/// The engine's text is written for C callers and names C functions; the one
/// refusal that names a route to take is restated for Python, so the message
/// points at a call a Python user can make.
fn push_error_message(v: empyrean::PushError, e: &empyrean::Error) -> String {
    match v {
        empyrean::PushError::TransformCovarianceUnsupported => {
            "transform_coordinates carries the state only and cannot transport a covariance \
             through a representation, frame or origin change; call \
             transform_orbits(orbits, target, ...), which transports the whole packed joint, or \
             pass coordinates without a covariance"
                .to_string()
        }
        _ => e.message.clone(),
    }
}

/// Map a wrapper [`empyrean::Error`] to a Python exception, routing a
/// packed-joint wire refusal (C codes −40…−50) to [`PushError`] carrying the
/// variant name and the C message, and anything else to a runtime error. The
/// same refusal reaches every push boundary as the same variant, so a caller
/// classifies a failure the same way wherever it was raised.
fn err_to_pyerr(e: empyrean::Error) -> PyErr {
    Python::attach(|py| {
        let err = match e.push_error() {
            Some(v) => {
                PushError::new_err((push_error_name(v).to_string(), push_error_message(v, &e)))
            }
            None => PyRuntimeError::new_err(e.to_string()),
        };
        attach_error_location(py, err, &e)
    })
}

/// Map a NAIF integer code (the wire format the Python side emits) to
/// the typed [`empyrean::Origin`] the wrapper now requires. Surfaces
/// the bad code in the error so a caller passing a stale int (e.g. 499
/// for "Mars body" instead of 4 for the Mars barycenter) sees what
/// went wrong.
fn origin_from_naif(naif: i32) -> PyResult<empyrean::Origin> {
    empyrean::Origin::from_naif_id(naif)
        .ok_or_else(|| PyValueError::new_err(format!("unknown NAIF id for origin: {naif}")))
}

// ── Structured thrust input extraction ─────────────────────
//
// Rebuilds the wrapper's `empyrean::ThrustParams` / `ThrustArc` /
// `SteeringLaw` (parity with the engine surface) from the Python
// dataclasses in `empyrean.orbits.thrust`. Field names match the wrapper
// one-for-one; every malformed field surfaces loudly as a `ValueError`
// rather than degrading to a default.

/// Extract the wrapper [`empyrean::SteeringLaw`] from a Python steering
/// dataclass. The variant is discriminated by the Python class name
/// (`ConstantRTN` / `VelocityTangent` / `InertialFixed`); an
/// unrecognized type errors loudly.
fn extract_steering(obj: &Bound<'_, PyAny>) -> PyResult<empyrean::SteeringLaw> {
    let ty = obj.get_type().name()?;
    let ty = ty.to_str()?;
    match ty {
        "ConstantRTN" => Ok(empyrean::SteeringLaw::ConstantRTN {
            alpha_rad: obj.getattr("alpha_rad")?.extract()?,
            beta_rad: obj.getattr("beta_rad")?.extract()?,
        }),
        "VelocityTangent" => Ok(empyrean::SteeringLaw::VelocityTangent),
        "InertialFixed" => Ok(empyrean::SteeringLaw::InertialFixed {
            direction: obj.getattr("direction")?.extract()?,
            frame: extract_thrust_frame(&obj.getattr("frame")?, "InertialFixed.frame")?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown steering law '{other}'; expected ConstantRTN, VelocityTangent, or InertialFixed"
        ))),
    }
}

/// Extract a thrust frame: `"icrf"` or `"ecliptic_j2000"`, the spellings the
/// Python dataclasses normalize to. Anything else, `None` included, is refused
/// by name: a thrust record has no default frame.
fn extract_thrust_frame(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<empyrean::Frame> {
    let text: Option<String> = obj.extract().ok();
    match text.as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("icrf") => Ok(empyrean::Frame::ICRF),
        Some("ecliptic_j2000") | Some("eclipticj2000") => Ok(empyrean::Frame::EclipticJ2000),
        _ => Err(PyValueError::new_err(format!(
            "{what} must be 'icrf' or 'ecliptic_j2000' (a thrust record has no default frame); \
             got {}",
            obj.repr()
                .map(|r| r.to_string())
                .unwrap_or_else(|_| "an unreadable value".to_string())
        ))),
    }
}

/// Extract the arc's central body. Accepts a typed `Origin` (canonical
/// `.name`), its canonical string, or a bare NAIF integer; the same
/// shapes `origin_to_naif` accepts on the Python side.
fn extract_central_body(obj: &Bound<'_, PyAny>) -> PyResult<empyrean::Origin> {
    if let Ok(naif) = obj.extract::<i32>() {
        return origin_from_naif(naif);
    }
    let name: String = match obj.getattr("name") {
        Ok(attr) => attr.extract()?,
        Err(_) => obj.str()?.extract()?,
    };
    name.parse::<empyrean::Origin>()
        .map_err(|e| PyValueError::new_err(format!("unknown central_body {name:?}: {e}")))
}

/// Extract a single wrapper [`empyrean::ThrustArc`] from a Python
/// `ThrustArc` dataclass. `isp_s = None` marshals to a constant-mass arc.
fn extract_thrust_arc(obj: &Bound<'_, PyAny>) -> PyResult<empyrean::ThrustArc> {
    let steering = extract_steering(&obj.getattr("steering")?)?;
    let central_body = extract_central_body(&obj.getattr("central_body")?)?;
    let isp_obj = obj.getattr("isp_s")?;
    let isp_s: Option<f64> = if isp_obj.is_none() {
        None
    } else {
        Some(isp_obj.extract()?)
    };
    // The Python ThrustArc dataclass states its arc times as MJD in an
    // explicit scale (`start_mjd` / `end_mjd` + `scale`); build typed
    // `Epoch`s in that scale for the wrapper's ThrustArc, which converts
    // to TDB once at the FFI boundary.
    let scale_str: String = obj.getattr("scale")?.extract()?;
    let scale = parse_scale(&scale_str)?;
    Ok(empyrean::ThrustArc::new(
        empyrean::Epoch::new(obj.getattr("start_mjd")?.extract()?, scale),
        empyrean::Epoch::new(obj.getattr("end_mjd")?.extract()?, scale),
        obj.getattr("thrust_n")?.extract()?,
        obj.getattr("mass_kg")?.extract()?,
        obj.getattr("sharpness")?.extract()?,
        steering,
        central_body,
    )
    .with_isp(isp_s))
}

/// Extract a wrapper [`empyrean::ThrustParams`] from a Python
/// `ThrustParams` dataclass. `dv_corrections` are carried through with
/// their exact lengths so the engine's own length-consistency check fires.
/// The per-correction burn-prior covariance now rides the orbit's packed
/// joint (its thrust axes), not this slot.
fn extract_thrust_params(obj: &Bound<'_, PyAny>) -> PyResult<empyrean::ThrustParams> {
    let arc_items: Vec<Bound<'_, PyAny>> = obj.getattr("arcs")?.extract()?;
    let mut arcs = Vec::with_capacity(arc_items.len());
    for a in &arc_items {
        arcs.push(extract_thrust_arc(a)?);
    }
    let dv_corrections: Vec<[f64; 3]> = obj.getattr("dv_corrections")?.extract()?;
    let dv_frame_obj = obj.getattr("dv_frame")?;
    let mut params = empyrean::ThrustParams::new(arcs).with_dv_corrections(dv_corrections);
    if !dv_frame_obj.is_none() {
        params = params.with_dv_frame(extract_thrust_frame(&dv_frame_obj, "dv_frame")?);
    }
    Ok(params)
}

// ══════════════════════════════════════════════════════════
//  _initialize
// ══════════════════════════════════════════════════════════

/// Build the process-global context.
///
/// `refresh` mirrors [`empyrean::DataDirOptions::refresh`] and is routed
/// through [`empyrean::Context::from_data_dir_with`], so `refresh=false`
/// is the same **strict offline** construction the Rust wrapper and the
/// C ABI perform: the tier's kernels are resolved from the data directory
/// alone and the call fails, naming every absent file, if any is missing.
/// There is no try-the-network-and-tolerate path and no degrade-to-a-
/// lower-tier path.
///
/// The two-explicit-paths (`de440_path` + `gm_path`) branch loads exactly
/// the files it is handed and never reaches the network on either value
/// of `refresh`, so `refresh=false` is already satisfied there; it is
/// honoured, not ignored, and `refresh=true` does not make it fetch
/// anything.
///
/// `EMPYREAN_OFFLINE=1` applies to the data-directory branch as the
/// wrapper's floor: it downgrades `refresh=true` to `false` and announces
/// itself on stderr. It can never turn a `false` into a `true`.
#[pyfunction]
#[pyo3(signature = (data_dir=None, de440_path=None, gm_path=None, refresh=true, spk=None))]
fn _initialize(
    py: Python<'_>,
    data_dir: Option<&str>,
    de440_path: Option<&str>,
    gm_path: Option<&str>,
    refresh: bool,
    spk: Option<Vec<String>>,
) -> PyResult<()> {
    let wanted: Vec<String> = spk.unwrap_or_default();
    if CONTEXT.get().is_some() {
        // The context is built once and shared, and a kernel cannot be
        // attached to a context in use. A call that names files the first
        // call did not load is refused, never ignored; the same files, or
        // none, are the no-op every later call is.
        let loaded = LOADED_SPK.get().map(Vec::as_slice).unwrap_or(&[]);
        let missing: Vec<&String> = wanted
            .iter()
            .filter(|w| !loaded.iter().any(|l| l == &canonical_spk_path(w)))
            .collect();
        if !missing.is_empty() {
            return Err(PyRuntimeError::new_err(format!(
                "empyrean is already initialized, and an SPK file can be attached only by \
                 the call that builds the context: {missing:?} {} not loaded (loaded: \
                 {loaded:?}). Pass every SPK file in the first call to initialize(), or \
                 restart the process.",
                if missing.len() == 1 { "was" } else { "were" },
            )));
        }
        return Ok(());
    }

    let built = py.detach(|| {
        let mut ctx = if let (Some(de440), Some(gm)) = (de440_path, gm_path) {
            empyrean::Context::new_minimal(std::path::Path::new(de440), std::path::Path::new(gm))
        } else {
            let dir = data_dir.map(std::path::Path::new);
            let options = empyrean::DataDirOptions {
                refresh,
                ..empyrean::DataDirOptions::default()
            };
            empyrean::Context::from_data_dir_with(dir, options)
        }?;
        // Every file is attached before the context is shared: a context in
        // use cannot take a kernel. The first failure names its file.
        for path in &wanted {
            ctx.with_spk(std::path::Path::new(path)).map_err(|mut e| {
                e.message = format!("SPK file {path:?}: {}", e.message);
                e
            })?;
        }
        Ok::<_, empyrean::Error>(ctx)
    });

    let ctx = built.map_err(to_pyerr)?;
    if CONTEXT.set(ctx).is_ok() {
        let _ = LOADED_SPK.set(wanted.iter().map(|w| canonical_spk_path(w)).collect());
    }
    Ok(())
}

/// The path of an SPK file as the process sees it, so two spellings of one
/// file compare equal.
fn canonical_spk_path(path: &str) -> String {
    std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string())
}

// ══════════════════════════════════════════════════════════
//  _download_data
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (data_dir=None))]
fn _download_data(py: Python<'_>, data_dir: Option<&str>) -> PyResult<String> {
    let dir = py
        .detach(|| empyrean::download_data(data_dir.map(std::path::Path::new)))
        .map_err(to_pyerr)?;
    Ok(dir.to_string_lossy().into_owned())
}

// ══════════════════════════════════════════════════════════
//  _default_data_dir
// ══════════════════════════════════════════════════════════

#[pyfunction]
fn _default_data_dir() -> PyResult<String> {
    let dir = empyrean::default_data_dir().map_err(to_pyerr)?;
    Ok(dir.to_string_lossy().into_owned())
}

// ══════════════════════════════════════════════════════════
//  _earth_orientation_kernel_coverage
// ══════════════════════════════════════════════════════════

/// Earth-orientation (ITRF93) coverage of one BPC file, checked against a
/// kernel role (`0` historical, `1` high-precision, `2` predict). Returns
/// `(satisfied, start_mjd_tdb, end_mjd_tdb, required_floor_mjd_tdb,
/// required_horizon_mjd_tdb)`; `satisfied` is the engine's own per-kernel
/// mandate verdict. Mirrors `empyrean::earth_orientation_kernel_coverage`.
#[pyfunction]
fn _earth_orientation_kernel_coverage(
    path: &str,
    role: i32,
) -> PyResult<(bool, f64, f64, f64, f64)> {
    use empyrean::EarthOrientationKernelRole as R;
    let role = match role {
        0 => R::Historical,
        1 => R::HighPrecision,
        2 => R::Predict,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown Earth kernel role {other} (expected 0 historical, 1 high-precision, 2 predict)"
            )));
        }
    };
    let cov = empyrean::earth_orientation_kernel_coverage(std::path::Path::new(path), role)
        .map_err(to_pyerr)?;
    // The coverage epochs are TDB-tagged (a kernel window has no request
    // scale); hand their raw MJD values back as the tuple has always done.
    Ok((
        cov.satisfied,
        cov.start.mjd(),
        cov.end.mjd(),
        cov.required_floor.mjd(),
        cov.required_horizon.mjd(),
    ))
}

// ══════════════════════════════════════════════════════════
//  _version_string / _versions
// ══════════════════════════════════════════════════════════

/// Multi-line version report: `empyrean-core <ver>\nvilleneuve <ver>\n…`.
/// Mirrors `empyrean::version_string`.
#[pyfunction]
fn _version_string() -> PyResult<String> {
    empyrean::version_string().map_err(to_pyerr)
}

/// Per-crate versions of the empyrean stack as a 4-tuple
/// `(empyrean_core, villeneuve, scott, nolan)`. The Python wrapper
/// turns this into a `Versions` dataclass on import.
#[pyfunction]
fn _versions() -> PyResult<(String, String, String, String)> {
    let v = empyrean::versions().map_err(to_pyerr)?;
    Ok((v.empyrean_core, v.villeneuve, v.scott, v.nolan))
}

// ══════════════════════════════════════════════════════════
//  _transform_coordinates
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (
    epochs,
    elements,
    covariances,
    has_covariance,
    representations,
    frames,
    origins,
    target_rep,
    target_frame,
    target_origin,
))]
fn _transform_coordinates<'py>(
    py: Python<'py>,
    epochs: PyReadonlyArray1<'py, f64>,
    elements: PyReadonlyArray2<'py, f64>,
    covariances: PyReadonlyArray3<'py, f64>,
    has_covariance: PyReadonlyArray1<'py, bool>,
    representations: PyReadonlyArray1<'py, i32>,
    frames: PyReadonlyArray1<'py, i32>,
    origins: PyReadonlyArray1<'py, i32>,
    target_rep: i32,
    target_frame: i32,
    target_origin: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;

    let epochs_arr = epochs.as_array().to_owned();
    let elements_arr = elements.as_array().to_owned();
    let covariances_arr = covariances.as_array().to_owned();
    let has_cov_arr = has_covariance.as_array().to_owned();
    let reps_arr = representations.as_array().to_owned();
    let frames_arr = frames.as_array().to_owned();
    let origins_arr = origins.as_array().to_owned();

    let n = epochs_arr.len();
    let trep = empyrean::int_to_rep(target_rep).map_err(to_pyerr)?;
    let tframe = empyrean::int_to_frame(target_frame).map_err(to_pyerr)?;
    let torigin = origin_from_naif(target_origin)?;

    // Marshal the whole table first, then hand it to the engine as ONE
    // batch, matching core's batch-first shape rather than looping the
    // single-state entry point once per row.
    //
    // Element `i` of the result is bit-identical to the single-state call
    // on row `i`, so this is a call-shape change and never a numerical
    // one. The win is the per-call boundary crossing plus fail-fast,
    // index-attributed errors, measured ~17% from a thousand rows up and
    // nothing at one row. It is deliberately *not* the shared origin
    // shift: the engine's gravitational-parameter and origin-shift memos
    // are scoped to the Context, so they already amortized across
    // successive single-state calls.
    let mut states: Vec<empyrean::CoordinateState> = Vec::with_capacity(n);
    for i in 0..n {
        let mut elems = [0.0f64; 6];
        for j in 0..6 {
            elems[j] = elements_arr[[i, j]];
        }
        let covariance = if has_cov_arr[i] {
            let mut cov = [[0.0f64; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    cov[r][c] = covariances_arr[[i, r, c]];
                }
            }
            Some(cov)
        } else {
            None
        };
        states.push(empyrean::CoordinateState {
            epoch: empyrean::Epoch::from_mjd_tdb(epochs_arr[i]),
            elements: elems,
            covariance,
            representation: empyrean::int_to_rep(reps_arr[i]).map_err(to_pyerr)?,
            frame: empyrean::int_to_frame(frames_arr[i]).map_err(to_pyerr)?,
            origin: origin_from_naif(origins_arr[i])?,
        });
    }

    let transformed = py.detach(|| {
        ctx.transform_coordinates(&states, trep, tframe, torigin)
            .map_err(err_to_pyerr)
    })?;
    let transform_warnings = transformed.warnings;
    let results: Vec<empyrean::CoordinateState> = transformed.coordinates;

    if results.len() != n {
        return Err(PyRuntimeError::new_err(format!(
            "batch transform returned {} state(s) for {n} input(s), the row \
             correspondence the caller's table depends on is broken",
            results.len()
        )));
    }

    let mut out_epochs = Array1::<f64>::zeros(n);
    let mut out_elements = Array2::<f64>::zeros((n, 6));
    let mut out_covariances = Array3::<f64>::zeros((n, 6, 6));
    let mut out_has_cov = Array1::<bool>::default(n);
    let mut out_reps = Array1::<i32>::zeros(n);
    let mut out_frames = Array1::<i32>::zeros(n);
    let mut out_origins = Array1::<i32>::zeros(n);

    for (i, s) in results.iter().enumerate() {
        out_epochs[i] = s.epoch.mjd_tdb().map_err(to_pyerr)?;
        for j in 0..6 {
            out_elements[[i, j]] = s.elements[j];
        }
        if let Some(cov) = &s.covariance {
            out_has_cov[i] = true;
            for r in 0..6 {
                for c in 0..6 {
                    out_covariances[[i, r, c]] = cov[r][c];
                }
            }
        }
        out_reps[i] = empyrean::rep_to_int(s.representation);
        out_frames[i] = empyrean::frame_to_int(s.frame);
        out_origins[i] = s.origin.naif_id();
    }

    let dict = PyDict::new(py);
    dict.set_item("epochs", PyArray1::from_owned_array(py, out_epochs))?;
    dict.set_item("elements", PyArray2::from_owned_array(py, out_elements))?;
    dict.set_item(
        "covariances",
        PyArray3::from_owned_array(py, out_covariances),
    )?;
    dict.set_item(
        "has_covariance",
        PyArray1::from_owned_array(py, out_has_cov),
    )?;
    dict.set_item("representations", PyArray1::from_owned_array(py, out_reps))?;
    dict.set_item("frames", PyArray1::from_owned_array(py, out_frames))?;
    dict.set_item("origins", PyArray1::from_owned_array(py, out_origins))?;
    dict.set_item(
        "warnings",
        warnings::warnings_to_pylist(py, &transform_warnings, &[])?,
    )?;

    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _transform_orbits
// ══════════════════════════════════════════════════════════

/// Transform a batch of **orbits**, coordinate state plus its packed joint
/// covariance, to a different representation, frame and/or origin. Each
/// orbit's joint is transported through the \\(6 \times 6\\) Jacobian of the
/// transformation.
///
/// `orbit_dict` is one orbit-batch dict (the same shape the orbit I/O surface
/// produces). The state-level [`_transform_coordinates`] transforms bare
/// states and refuses a covariance-bearing input; this is the entry point for
/// moving a covariance between bases. A per-orbit input refusal surfaces as a
/// [`PushError`] whose variant names the cause (the −50 refusal names
/// `transform_orbits`).
#[pyfunction]
#[pyo3(signature = (orbit_dict, target_rep, target_frame, target_origin))]
fn _transform_orbits<'py>(
    py: Python<'py>,
    orbit_dict: Bound<'py, PyDict>,
    target_rep: i32,
    target_frame: i32,
    target_origin: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let batch = pydict_to_orbit_batch(&orbit_dict)?;
    let trep = empyrean::int_to_rep(target_rep).map_err(to_pyerr)?;
    let tframe = empyrean::int_to_frame(target_frame).map_err(to_pyerr)?;
    let torigin = origin_from_naif(target_origin)?;
    let out = py.detach(|| {
        ctx.transform_orbits(&batch.orbits, trep, tframe, torigin)
            .map_err(err_to_pyerr)
    })?;
    let dict = orbit_batch_to_pydict(py, &out.orbits)?;
    dict.set_item(
        "warnings",
        warnings::warnings_to_pylist(py, &out.warnings, &[])?,
    )?;
    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _query_sbdb / _query_horizons / _query_horizons_vectors
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (names, cache_dir = None))]
fn _query_sbdb<'py>(
    py: Python<'py>,
    names: Vec<String>,
    cache_dir: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let cache_path = cache_dir.as_ref().map(std::path::Path::new);
    let batch = py
        .detach(|| empyrean::query_sbdb(&name_refs, cache_path))
        .map_err(to_pyerr)?;
    orbit_batch_to_pydict(py, &batch)
}

#[pyfunction]
#[pyo3(signature = (names, obs_code, times, cache_dir = None))]
fn _query_horizons<'py>(
    py: Python<'py>,
    names: Vec<String>,
    obs_code: String,
    times: PyReadonlyArray1<'py, f64>,
    cache_dir: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    // Python converts the request Epochs to MJD TDB before calling; wrap
    // each back as a TDB `Epoch` for the wrapper's typed query API (the
    // wrapper converts at the FFI and echoes these instants).
    let epochs_vec: Vec<empyrean::Epoch> = times
        .as_array()
        .iter()
        .map(|&t| empyrean::Epoch::from_mjd_tdb(t))
        .collect();
    let cache_path = cache_dir.as_ref().map(std::path::Path::new);
    let entries = py
        .detach(|| empyrean::query_horizons(&name_refs, &obs_code, &epochs_vec, cache_path))
        .map_err(to_pyerr)?;

    // Pack into the same flat-dict shape `_generate_ephemeris` returns.
    let m = entries.len();
    let mut orbit_ids: Vec<String> = Vec::with_capacity(m);
    let mut object_ids: Vec<String> = Vec::with_capacity(m);
    let mut obs_codes: Vec<String> = Vec::with_capacity(m);
    let mut epoch = Vec::with_capacity(m);
    let mut ra = Vec::with_capacity(m);
    let mut dec = Vec::with_capacity(m);
    let mut rho = Vec::with_capacity(m);
    let mut vrho = Vec::with_capacity(m);
    let mut vra = Vec::with_capacity(m);
    let mut vdec = Vec::with_capacity(m);
    let mut light_time = Vec::with_capacity(m);
    let mut phase_angle = Vec::with_capacity(m);
    let mut elongation = Vec::with_capacity(m);
    let mut helio = Vec::with_capacity(m);
    let mut mag = Vec::with_capacity(m);
    let mut mag_sigma = Vec::with_capacity(m);
    for e in &entries {
        orbit_ids.push(e.orbit_id.clone());
        object_ids.push(String::new()); // wrapper doesn't carry object_id distinct from orbit_id
        obs_codes.push(e.obs_code.clone());
        epoch.push(e.epoch.mjd_tdb().map_err(to_pyerr)?);
        ra.push(e.ra_deg);
        dec.push(e.dec_deg);
        rho.push(e.rho_au);
        vrho.push(e.vrho_au_day);
        vra.push(e.vra_deg_day);
        vdec.push(e.vdec_deg_day);
        light_time.push(e.light_time_days);
        phase_angle.push(e.phase_angle_deg);
        elongation.push(e.elongation_deg);
        helio.push(e.heliocentric_distance_au);
        mag.push(e.mag);
        mag_sigma.push(e.mag_sigma);
    }
    let dict = PyDict::new(py);
    dict.set_item("orbit_id", orbit_ids)?;
    dict.set_item("object_id", object_ids)?;
    dict.set_item("obs_code", obs_codes)?;
    dict.set_item("epoch", PyArray1::from_vec(py, epoch))?;
    dict.set_item("ra", PyArray1::from_vec(py, ra))?;
    dict.set_item("dec", PyArray1::from_vec(py, dec))?;
    dict.set_item("rho", PyArray1::from_vec(py, rho))?;
    dict.set_item("vrho", PyArray1::from_vec(py, vrho))?;
    dict.set_item("vra", PyArray1::from_vec(py, vra))?;
    dict.set_item("vdec", PyArray1::from_vec(py, vdec))?;
    dict.set_item("light_time", PyArray1::from_vec(py, light_time))?;
    dict.set_item("phase_angle", PyArray1::from_vec(py, phase_angle))?;
    dict.set_item("elongation", PyArray1::from_vec(py, elongation))?;
    dict.set_item("heliocentric_distance", PyArray1::from_vec(py, helio))?;
    dict.set_item("mag", PyArray1::from_vec(py, mag))?;
    dict.set_item("mag_sigma", PyArray1::from_vec(py, mag_sigma))?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (command, epoch_mjd_tdb, cache_dir = None))]
fn _query_horizons_vectors<'py>(
    py: Python<'py>,
    command: String,
    epoch_mjd_tdb: f64,
    cache_dir: Option<String>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let cache_path = cache_dir.as_ref().map(std::path::Path::new);
    // The wire carries MJD TDB; wrap as a TDB `Epoch` for the wrapper's
    // typed query API (it converts at the FFI).
    let epoch = empyrean::Epoch::from_mjd_tdb(epoch_mjd_tdb);
    let (pos, vel) = py
        .detach(|| empyrean::query_horizons_vectors(&command, epoch, cache_path))
        .map_err(to_pyerr)?;
    Ok((
        PyArray1::from_vec(py, pos.to_vec()),
        PyArray1::from_vec(py, vel.to_vec()),
    ))
}

#[pyfunction]
#[pyo3(signature = (designations, cache_dir = None))]
fn _query_observations<'py>(
    py: Python<'py>,
    designations: Vec<String>,
    cache_dir: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let id_refs: Vec<&str> = designations.iter().map(|s| s.as_str()).collect();
    let cache_path = cache_dir.as_ref().map(std::path::Path::new);
    let observations = py
        .detach(|| empyrean::query_observations(&id_refs, cache_path))
        .map_err(to_pyerr)?;

    // Reuse the same shape `_read_ades` produces, so the Python
    // wrapper can hand the dict straight to `Observations.from_kwargs`.
    let n = observations.len();
    let mut perm_ids: Vec<String> = Vec::with_capacity(n);
    let mut prov_ids: Vec<String> = Vec::with_capacity(n);
    let mut trk_subs: Vec<String> = Vec::with_capacity(n);
    let mut obs_ids: Vec<String> = Vec::with_capacity(n);
    let mut obs_sub_ids: Vec<String> = Vec::with_capacity(n);
    let mut trk_ids: Vec<String> = Vec::with_capacity(n);
    let mut stns: Vec<String> = Vec::with_capacity(n);
    let mut modes: Vec<String> = Vec::with_capacity(n);
    let mut progs: Vec<String> = Vec::with_capacity(n);
    let mut sys_v: Vec<String> = Vec::with_capacity(n);
    let mut ctr_arr = Vec::with_capacity(n);
    let mut pos1_arr = Vec::with_capacity(n);
    let mut pos2_arr = Vec::with_capacity(n);
    let mut pos3_arr = Vec::with_capacity(n);
    let mut obs_times: Vec<String> = Vec::with_capacity(n);
    let mut ra_arr = Vec::with_capacity(n);
    let mut dec_arr = Vec::with_capacity(n);
    let mut rms_ra_arr = Vec::with_capacity(n);
    let mut rms_dec_arr = Vec::with_capacity(n);
    let mut rms_corr_arr = Vec::with_capacity(n);
    let mut rms_time_arr = Vec::with_capacity(n);
    let mut prec_time_arr = Vec::with_capacity(n);
    let mut trk_mpcs: Vec<String> = Vec::with_capacity(n);
    let mut prec_ra_arr = Vec::with_capacity(n);
    let mut prec_dec_arr = Vec::with_capacity(n);
    let mut unc_time_arr = Vec::with_capacity(n);
    let mut references: Vec<String> = Vec::with_capacity(n);
    let mut discs: Vec<String> = Vec::with_capacity(n);
    let mut sub_frms: Vec<String> = Vec::with_capacity(n);
    let mut sub_fmts: Vec<String> = Vec::with_capacity(n);
    let mut deprecateds: Vec<String> = Vec::with_capacity(n);
    let mut ast_cats: Vec<String> = Vec::with_capacity(n);
    let mut mag_arr = Vec::with_capacity(n);
    let mut rms_mag_arr = Vec::with_capacity(n);
    let mut bands: Vec<String> = Vec::with_capacity(n);
    let mut phot_cats: Vec<String> = Vec::with_capacity(n);
    let mut phot_ap_arr = Vec::with_capacity(n);
    let mut log_snr_arr = Vec::with_capacity(n);
    let mut seeing_arr = Vec::with_capacity(n);
    let mut exp_arr = Vec::with_capacity(n);
    let mut rms_fit_arr = Vec::with_capacity(n);
    let mut n_stars_arr = Vec::with_capacity(n);
    let mut notes_v: Vec<String> = Vec::with_capacity(n);
    let mut remarks_v: Vec<String> = Vec::with_capacity(n);

    let opt_to_nan = |v: Option<f64>| v.unwrap_or(f64::NAN);
    for obs in observations.iter() {
        perm_ids.push(obs.perm_id.unwrap_or_default());
        prov_ids.push(obs.prov_id.unwrap_or_default());
        trk_subs.push(obs.trk_sub.unwrap_or_default());
        obs_ids.push(obs.obs_id.unwrap_or_default());
        obs_sub_ids.push(obs.obs_sub_id.unwrap_or_default());
        trk_ids.push(obs.trk_id.unwrap_or_default());
        stns.push(obs.obs_code);
        modes.push(obs.mode.unwrap_or_default());
        progs.push(obs.prog.unwrap_or_default());
        sys_v.push(obs.sys.unwrap_or_default());
        ctr_arr.push(opt_to_nan(obs.ctr));
        pos1_arr.push(opt_to_nan(obs.pos1));
        pos2_arr.push(opt_to_nan(obs.pos2));
        pos3_arr.push(opt_to_nan(obs.pos3));
        obs_times.push(obs.obs_time);
        ra_arr.push(obs.ra_deg);
        dec_arr.push(obs.dec_deg);
        rms_ra_arr.push(obs.rms_ra_arcsec);
        rms_dec_arr.push(obs.rms_dec_arcsec);
        rms_corr_arr.push(opt_to_nan(obs.rms_corr));
        rms_time_arr.push(opt_to_nan(obs.rms_time_s));
        prec_time_arr.push(opt_to_nan(obs.prec_time_microday));
        ast_cats.push(obs.ast_cat.unwrap_or_default());
        mag_arr.push(opt_to_nan(obs.mag));
        rms_mag_arr.push(opt_to_nan(obs.rms_mag));
        bands.push(obs.band.unwrap_or_default());
        phot_cats.push(obs.phot_cat.unwrap_or_default());
        phot_ap_arr.push(opt_to_nan(obs.phot_ap));
        log_snr_arr.push(opt_to_nan(obs.log_snr));
        seeing_arr.push(opt_to_nan(obs.seeing));
        exp_arr.push(opt_to_nan(obs.exp));
        rms_fit_arr.push(opt_to_nan(obs.rms_fit));
        n_stars_arr.push(obs.n_stars.map(|v| v as i32).unwrap_or(-1));
        notes_v.push(obs.notes.unwrap_or_default());
        remarks_v.push(obs.remarks.unwrap_or_default());
        trk_mpcs.push(obs.trk_mpc.unwrap_or_default());
        prec_ra_arr.push(opt_to_nan(obs.prec_ra));
        prec_dec_arr.push(opt_to_nan(obs.prec_dec));
        unc_time_arr.push(opt_to_nan(obs.unc_time));
        references.push(obs.reference.unwrap_or_default());
        discs.push(obs.disc.unwrap_or_default());
        sub_frms.push(obs.sub_frm.unwrap_or_default());
        sub_fmts.push(obs.sub_fmt.unwrap_or_default());
        deprecateds.push(obs.deprecated.unwrap_or_default());
    }

    let dict = PyDict::new(py);
    dict.set_item("perm_id", perm_ids)?;
    dict.set_item("prov_id", prov_ids)?;
    dict.set_item("trk_sub", trk_subs)?;
    dict.set_item("obs_id", obs_ids)?;
    dict.set_item("obs_sub_id", obs_sub_ids)?;
    dict.set_item("trk_id", trk_ids)?;
    dict.set_item("stn", stns)?;
    dict.set_item("mode", modes)?;
    dict.set_item("prog", progs)?;
    dict.set_item("sys", sys_v)?;
    dict.set_item("ctr", PyArray1::from_vec(py, ctr_arr))?;
    dict.set_item("pos1", PyArray1::from_vec(py, pos1_arr))?;
    dict.set_item("pos2", PyArray1::from_vec(py, pos2_arr))?;
    dict.set_item("pos3", PyArray1::from_vec(py, pos3_arr))?;
    dict.set_item("obs_time", obs_times)?;
    dict.set_item("ra", PyArray1::from_vec(py, ra_arr))?;
    dict.set_item("dec", PyArray1::from_vec(py, dec_arr))?;
    dict.set_item("rms_ra", PyArray1::from_vec(py, rms_ra_arr))?;
    dict.set_item("rms_dec", PyArray1::from_vec(py, rms_dec_arr))?;
    dict.set_item("rms_corr", PyArray1::from_vec(py, rms_corr_arr))?;
    dict.set_item("rms_time", PyArray1::from_vec(py, rms_time_arr))?;
    dict.set_item("prec_time", PyArray1::from_vec(py, prec_time_arr))?;
    dict.set_item("ast_cat", ast_cats)?;
    dict.set_item("mag", PyArray1::from_vec(py, mag_arr))?;
    dict.set_item("rms_mag", PyArray1::from_vec(py, rms_mag_arr))?;
    dict.set_item("band", bands)?;
    dict.set_item("phot_cat", phot_cats)?;
    dict.set_item("phot_ap", PyArray1::from_vec(py, phot_ap_arr))?;
    dict.set_item("log_snr", PyArray1::from_vec(py, log_snr_arr))?;
    dict.set_item("seeing", PyArray1::from_vec(py, seeing_arr))?;
    dict.set_item("exp", PyArray1::from_vec(py, exp_arr))?;
    dict.set_item("rms_fit", PyArray1::from_vec(py, rms_fit_arr))?;
    dict.set_item("n_stars", PyArray1::from_vec(py, n_stars_arr))?;
    dict.set_item("notes", notes_v)?;
    dict.set_item("remarks", remarks_v)?;
    dict.set_item("trk_mpc", trk_mpcs)?;
    dict.set_item("prec_ra", PyArray1::from_vec(py, prec_ra_arr))?;
    dict.set_item("prec_dec", PyArray1::from_vec(py, prec_dec_arr))?;
    dict.set_item("unc_time", PyArray1::from_vec(py, unc_time_arr))?;
    dict.set_item("reference", references)?;
    dict.set_item("disc", discs)?;
    dict.set_item("sub_frm", sub_frms)?;
    dict.set_item("sub_fmt", sub_fmts)?;
    dict.set_item("deprecated", deprecateds)?;
    Ok(dict)
}

/// The default integrator tolerances the Rust wrapper resolves, for the
/// cross-layer default parity test: `(gr15, dop853, orbit_determination,
/// planning)`.
#[pyfunction]
fn _default_epsilons() -> (f64, f64, f64, f64) {
    (
        empyrean::GR15_DEFAULT_EPSILON,
        empyrean::DOP853_DEFAULT_EPSILON,
        empyrean::ODConfig::default().epsilon,
        empyrean::PlanningConfig::default().epsilon,
    )
}

#[pyfunction]
#[pyo3(signature = (designations, cache_dir = None))]
fn _query_radar<'py>(
    py: Python<'py>,
    designations: Vec<String>,
    cache_dir: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let id_refs: Vec<&str> = designations.iter().map(|s| s.as_str()).collect();
    let cache_path = cache_dir.as_ref().map(std::path::Path::new);
    let radar = py
        .detach(|| empyrean::query_radar(&id_refs, cache_path))
        .map_err(to_pyerr)?;

    // Reuse the same flat radar-dict shape `_read_ades` produces, so the
    // Python wrapper builds `ADESRadarObservations` the same way.
    radar_table_to_pydict(py, &radar)
}

/// Build a wrapper [`empyrean::UncertaintyMethod`] from the flat integer
/// tag + sampling parameters marshaled across the Python boundary.
///
/// Mirrors the C ABI decoder (`empyrean-c`'s `flat_to_uncertainty_method`)
/// so every distribution channel maps the same tag to the same method with
/// the same per-variant parameters: `SIGMA_POINT` (2) and `AUTO` (4) carry
/// none, `MONTE_CARLO` (3) carries `mc_n_samples` / `mc_seed`, and
/// `GAUSSIAN_MIXTURE` (5) carries
/// `gm_threshold` / `gm_max_depth` / `gm_components_per_split`. An unknown
/// tag is a typed `ValueError` naming the supported set, never a silent
/// downgrade to a different method.
#[allow(clippy::too_many_arguments)]
fn build_uncertainty_method(
    tag: i32,
    mc_n_samples: usize,
    mc_seed: Option<u64>,
    gm_threshold: f64,
    gm_max_depth: usize,
    gm_components_per_split: usize,
) -> PyResult<empyrean::UncertaintyMethod> {
    match tag {
        0 => Ok(empyrean::UncertaintyMethod::FirstOrder),
        1 => Ok(empyrean::UncertaintyMethod::SecondOrder),
        2 => Ok(empyrean::UncertaintyMethod::SigmaPoint),
        3 => Ok(empyrean::UncertaintyMethod::MonteCarlo {
            n_samples: mc_n_samples,
            seed: mc_seed,
        }),
        4 => Ok(empyrean::UncertaintyMethod::Auto),
        5 => Ok(empyrean::UncertaintyMethod::Mixture {
            threshold: gm_threshold,
            max_depth: gm_max_depth,
            components_per_split: gm_components_per_split,
        }),
        other => Err(PyValueError::new_err(format!(
            "unsupported uncertainty_method {other}; expected 0 (FIRST_ORDER), \
             1 (SECOND_ORDER), 2 (SIGMA_POINT), 3 (MONTE_CARLO), 4 (AUTO), or \
             5 (GAUSSIAN_MIXTURE)"
        ))),
    }
}

/// Read an optional `uncertainty_method` sub-dict, the flat tag + per-variant
/// slots the OD and planning wire dicts carry, one slot per
/// `build_uncertainty_method` argument, into a wrapper
/// [`empyrean::UncertaintyMethod`]. `None` when the key is absent, so the
/// caller keeps its config default (first order). Mirrors the propagation
/// seam's flat args field for field: the same single tag decoder maps the same
/// slots to the same method across every channel.
fn uncertainty_method_from_subdict(
    d: &Bound<'_, PyDict>,
) -> PyResult<Option<empyrean::UncertaintyMethod>> {
    let Some(sub) = d.get_item("uncertainty_method")? else {
        return Ok(None);
    };
    let sub = sub.downcast::<PyDict>()?;
    let get_i = |k: &str, default: i64| -> PyResult<i64> {
        Ok(match sub.get_item(k)? {
            Some(v) => v.extract()?,
            None => default,
        })
    };
    let get_f = |k: &str, default: f64| -> PyResult<f64> {
        Ok(match sub.get_item(k)? {
            Some(v) => v.extract()?,
            None => default,
        })
    };
    // `mc_seed` is `Option<u64>`: an absent key or an explicit `None` both mean
    // "draw from the entropy source", distinct from a real `0` seed.
    let mc_seed: Option<u64> = match sub.get_item("mc_seed")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let method = build_uncertainty_method(
        get_i("tag", 0)? as i32,
        get_i("mc_n_samples", 1000)? as usize,
        mc_seed,
        get_f("gm_threshold", 1.0)?,
        get_i("gm_max_depth", 3)? as usize,
        get_i("gm_components_per_split", 3)? as usize,
    )?;
    Ok(Some(method))
}

// ══════════════════════════════════════════════════════════
//  _propagate
// ══════════════════════════════════════════════════════════

/// Propagate orbits to target epochs.
///
/// Wires every uncertainty method the C ABI exposes: FirstOrder (0),
/// SecondOrder (1), SigmaPoint (2), MonteCarlo (3), and Auto (4). The
/// sampling methods carry their flat params: SigmaPoint and Auto carry none;
/// MonteCarlo reads `mc_n_samples` / `mc_seed`. SigmaPoint reconstructs a genuine
/// sample-based per-epoch state covariance (read back tagged
/// `SigmaPoint`). MonteCarlo's deliverable is the Monte-Carlo impact
/// probability surfaced on `events.ip_mc` (plus, opt-in, retained
/// samples); it does NOT reconstruct a per-epoch state covariance, so
/// covariance-bearing rows come back without a state covariance under
/// MonteCarlo, matching the engine and C ABI contract. The `gm_*`
/// GaussianMixture knobs and `ForceModelTier::Full` remain unsupported in
/// this distribution and an unknown method tag is a typed `ValueError`.
/// Photometric params (`phot_h`, `phot_slope1`, `phot_slope2`,
/// `phot_system`) ARE wired; propagation is agnostic to V-magnitude, but
/// the photometry attached here flows downstream to ephemeris generation.
///
/// `thrust_arcs` carries structured continuous-thrust input: one Python
/// `ThrustParams` (or `None`) per orbit, positionally aligned with the
/// batch. Each is reconstructed into a wrapper `empyrean::ThrustParams`
/// and attached per orbit; a non-empty `correction_covariances` triggers
/// the burn-sensitivity propagation whose solved segments surface in
/// `TaggedCovariance::thrust_segments`. Length or arc/correction
/// mismatches surface loudly as an error, never silently degraded.
#[pyfunction]
#[pyo3(signature = (
    orbit_ids,
    object_ids,
    epochs,
    elements,
    covariances,
    has_covariance,
    representations,
    frames,
    origins,
    times_mjd_tdb,
    force_model,
    uncertainty_method,
    a1s,
    a2s,
    a3s,
    phot_h,
    phot_slope1,
    phot_system,
    phot_slope2 = None,
    num_threads = None,
    epsilon = None,
    thrust_arcs = None,
    ng_alphas = None,
    ng_r0s = None,
    ng_ms = None,
    ng_ns = None,
    ng_ks = None,
    non_grav_dts = None,
    has_srp = None,
    srp_amrat = None,
    srp_cr = None,
    has_phot_cov = None,
    phot_cov = None,
    covariance = None,
    gm_threshold = 1.0,
    gm_max_depth = 3,
    gm_components_per_split = 3,
    mc_n_samples = 1000,
    mc_seed = None,
    propagation_config_dict = None,
    with_tagged_covariance = false,
    builtsystem = None,
))]
fn _propagate<'py>(
    py: Python<'py>,
    orbit_ids: Vec<String>,
    object_ids: Vec<String>,
    epochs: PyReadonlyArray1<'py, f64>,
    elements: PyReadonlyArray2<'py, f64>,
    covariances: PyReadonlyArray3<'py, f64>,
    has_covariance: PyReadonlyArray1<'py, bool>,
    representations: PyReadonlyArray1<'py, i32>,
    frames: PyReadonlyArray1<'py, i32>,
    origins: PyReadonlyArray1<'py, i32>,
    times_mjd_tdb: PyReadonlyArray1<'py, f64>,
    force_model: i32,
    uncertainty_method: i32,
    a1s: PyReadonlyArray1<'py, f64>,
    a2s: PyReadonlyArray1<'py, f64>,
    a3s: PyReadonlyArray1<'py, f64>,
    phot_h: PyReadonlyArray1<'py, f64>,
    phot_slope1: PyReadonlyArray1<'py, f64>,
    phot_system: PyReadonlyArray1<'py, i32>,
    phot_slope2: Option<PyReadonlyArray1<'py, f64>>,
    num_threads: Option<usize>,
    epsilon: Option<f64>,
    // Structured continuous-thrust input, one entry per orbit (or the
    // whole arg `None` for a fully ballistic batch). Each entry is a
    // Python `ThrustParams` (its `arcs` / `dv_corrections` /
    // `correction_covariances` attributes are read here) or Python `None`
    // for a gravity / non-grav-only orbit. Reconstructed into the wrapper
    // `empyrean::ThrustParams` and attached per orbit via
    // `Orbit::with_thrust` (parity with `Orbits::set_thrust_params`).
    thrust_arcs: Option<Vec<Option<Bound<'py, PyAny>>>>,
    ng_alphas: Option<PyReadonlyArray1<'py, f64>>,
    ng_r0s: Option<PyReadonlyArray1<'py, f64>>,
    ng_ms: Option<PyReadonlyArray1<'py, f64>>,
    ng_ns: Option<PyReadonlyArray1<'py, f64>>,
    ng_ks: Option<PyReadonlyArray1<'py, f64>>,
    // SBDB non-grav time delay (days). NaN entries → no delay; whole
    // array None → no DT for any orbit.
    non_grav_dts: Option<PyReadonlyArray1<'py, f64>>,
    // SRP force slot (explicit `has_srp` switch + amrat/cr), parallel
    // per-orbit arrays. SRP is never value-inferred: a row is applied only
    // where `has_srp == 1`. The AMRAT prior rides the packed joint.
    has_srp: Option<PyReadonlyArray1<'py, u8>>,
    srp_amrat: Option<PyReadonlyArray1<'py, f64>>,
    srp_cr: Option<PyReadonlyArray1<'py, f64>>,
    // Photometric 3×3 covariance over (H, slope1, slope2), same nullable
    // mask + (n,3,3) shape. Propagation is agnostic to V-magnitude, but the
    // photometry attached here, its covariance included, flows downstream
    // to ephemeris generation, where it becomes the σ_photo term of
    // `mag_sigma`.
    has_phot_cov: Option<PyReadonlyArray1<'py, bool>>,
    phot_cov: Option<PyReadonlyArray3<'py, f64>>,
    // The per-orbit packed joints: one optional mapping of the
    // `EmpyreanPackedJoint` fields per orbit (or `None`). A leg fed its
    // predecessor's joint propagates the covariance the previous leg
    // actually computed; the whole prior (state 6×6, Marsden 3×3, DT /
    // AMRAT variances, the state↔parameter border) rides this one joint.
    covariance: Option<Vec<Option<Bound<'py, PyAny>>>>,
    gm_threshold: f64,
    gm_max_depth: usize,
    gm_components_per_split: usize,
    mc_n_samples: usize,
    mc_seed: Option<u64>,
    // `Auto` takes no settings; what it decided rides the result's `auto`
    // sub-dict.
    propagation_config_dict: Option<&Bound<'py, PyDict>>,
    // Opt-in: also fill provenance-tagged resolved-kind covariance
    // readback arrays (aligned 1:1 with `states`) into the result dict.
    // The default non-tagged path is unchanged and pays nothing.
    with_tagged_covariance: bool,
    // Optional reusable pre-built force-model handle. When present, the
    // forward model runs through the frozen [`empyrean::BuiltSystem`]
    // (validating the handle's key + source-data identity on every call,
    // a mismatch is a loud, distinct error, never a silent rebuild)
    // instead of assembling the force model one-shot. The result is
    // bit-identical to the one-shot on the matching key: only *when* the
    // force model is assembled differs, never the numerics or the
    // marshaling below.
    builtsystem: Option<Py<PyBuiltSystem>>,
) -> PyResult<Bound<'py, PyDict>> {
    // Every uncertainty knob is now consumed: the sampling params
    // (`sigma_*` / `mc_*`) and the GaussianMixture params (`gm_*`) are
    // threaded into the uncertainty method below, and `num_threads` is
    // applied to the config, so none of them are discarded here.
    let ctx = get_context()?;

    let epochs_arr = epochs.as_array().to_owned();
    let elements_arr = elements.as_array().to_owned();
    let covariances_arr = covariances.as_array().to_owned();
    let has_cov_arr = has_covariance.as_array().to_owned();
    let reps_arr = representations.as_array().to_owned();
    let frames_arr = frames.as_array().to_owned();
    let origins_arr = origins.as_array().to_owned();
    let times_arr = times_mjd_tdb.as_array().to_owned();
    let a1s_arr = a1s.as_array().to_owned();
    let a2s_arr = a2s.as_array().to_owned();
    let a3s_arr = a3s.as_array().to_owned();
    let phot_h_arr = phot_h.as_array().to_owned();
    let phot_slope1_arr = phot_slope1.as_array().to_owned();
    let phot_system_arr = phot_system.as_array().to_owned();
    let phot_slope2_arr = phot_slope2.as_ref().map(|a| a.as_array().to_owned());
    let ng_alpha_arr = ng_alphas.as_ref().map(|a| a.as_array().to_owned());
    let ng_r0_arr = ng_r0s.as_ref().map(|a| a.as_array().to_owned());
    let ng_m_arr = ng_ms.as_ref().map(|a| a.as_array().to_owned());
    let ng_n_arr = ng_ns.as_ref().map(|a| a.as_array().to_owned());
    let ng_k_arr = ng_ks.as_ref().map(|a| a.as_array().to_owned());
    let dt_arr = non_grav_dts.as_ref().map(|a| a.as_array().to_owned());
    let srp_has_arr = has_srp.as_ref().map(|a| a.as_array().to_owned());
    let srp_amrat_arr = srp_amrat.as_ref().map(|a| a.as_array().to_owned());
    let srp_cr_arr = srp_cr.as_ref().map(|a| a.as_array().to_owned());
    let has_phot_cov_arr = has_phot_cov.as_ref().map(|a| a.as_array().to_owned());
    let phot_cov_arr = phot_cov.as_ref().map(|a| a.as_array().to_owned());

    let n = epochs_arr.len();

    // Structured thrust inputs: one wrapper `ThrustParams` (or `None`)
    // per orbit, positionally aligned with the orbit batch. Extracted up
    // front so a malformed arc surfaces loudly before any propagation.
    let thrust_params: Option<Vec<Option<empyrean::ThrustParams>>> = match thrust_arcs {
        Some(entries) => {
            if entries.len() != n {
                return Err(PyValueError::new_err(format!(
                    "thrust_arcs must have one entry per orbit: got {} for {n} orbits",
                    entries.len()
                )));
            }
            let mut out = Vec::with_capacity(n);
            for entry in &entries {
                match entry {
                    Some(obj) => out.push(Some(extract_thrust_params(obj)?)),
                    None => out.push(None),
                }
            }
            Some(out)
        }
        None => None,
    };

    // The caller's joint, if any. Lengths are checked once, up front, so
    // a mismatched list is refused before any orbit is built.
    let joint_in = joint_rows_from_list(covariance)?;
    joint_in.validate_lengths(n)?;

    let mut orbits: Vec<empyrean::Orbit> = Vec::with_capacity(n);
    for i in 0..n {
        let mut elems = [0.0f64; 6];
        for j in 0..6 {
            elems[j] = elements_arr[[i, j]];
        }
        let covariance = if has_cov_arr[i] {
            let mut cov = [[0.0f64; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    cov[r][c] = covariances_arr[[i, r, c]];
                }
            }
            Some(cov)
        } else {
            None
        };
        let state = empyrean::CoordinateState {
            epoch: empyrean::Epoch::from_mjd_tdb(epochs_arr[i]),
            elements: elems,
            covariance,
            representation: empyrean::int_to_rep(reps_arr[i]).map_err(to_pyerr)?,
            frame: empyrean::int_to_frame(frames_arr[i]).map_err(to_pyerr)?,
            origin: origin_from_naif(origins_arr[i])?,
        };
        // Optional g(r) overrides: when not provided, the C ABI
        // defaults to inverse_square (asteroid Yarkovsky / SRP).
        let g_function = match (&ng_alpha_arr, &ng_r0_arr, &ng_m_arr, &ng_n_arr, &ng_k_arr) {
            (Some(a), Some(r), Some(m), Some(n), Some(k)) => Some((a[i], r[i], m[i], n[i], k[i])),
            _ => None,
        };
        // Optional SBDB non-grav DT (days). NaN cells mean "no delay";
        // a `None` array means no DT for any orbit.
        let non_grav_dt = dt_arr
            .as_ref()
            .and_then(|dts| dts[i].is_finite().then_some(dts[i]));
        // SRP force slot (explicit `has_srp` switch; independent of Marsden).
        let srp = srp_at(
            srp_has_arr.as_ref(),
            srp_amrat_arr.as_ref(),
            srp_cr_arr.as_ref(),
            i,
        );
        // Photometry: ephemeris generation downstream consumes (H, slope1,
        // slope2) per the chosen phase function. NaN H or model = -1 leaves
        // photometry unset and the row's mag = NaN.
        let pf_int = phot_system_arr[i];
        let h = phot_h_arr[i];
        let g = phot_slope1_arr[i];
        let photometry = if h.is_finite() && pf_int >= 0 {
            let pf = match pf_int {
                0 => empyrean::PhaseFunction::HG,
                1 => empyrean::PhaseFunction::HG1G2,
                2 => empyrean::PhaseFunction::HG12,
                _ => empyrean::PhaseFunction::HG,
            };
            // HG1G2 uses G2 in slot 2; HG and HG12 ignore it. The
            // caller-supplied phot_slope2 array carries G2 when set;
            // otherwise default to 0.0 (which is correct for HG/HG12
            // and a wrong-but-non-crashing fallback for HG1G2; file
            // a clear array if HG1G2 fits matter).
            let s2 = phot_slope2_arr.as_ref().map_or(0.0, |a| a[i]);
            Some((
                pf,
                h,
                g,
                s2,
                covariance_3x3_at(has_phot_cov_arr.as_ref(), phot_cov_arr.as_ref(), i),
            ))
        } else {
            None
        };
        // Continuous-thrust parameters (parity with
        // `Orbits::set_thrust_params`). Attached per orbit; a `None` entry
        // leaves the orbit gravity / non-grav only.
        let thrust = thrust_params.as_ref().and_then(|tp| tp[i].clone());
        orbits.push(assemble_orbit(
            None,
            None,
            state,
            a1s_arr[i],
            a2s_arr[i],
            a3s_arr[i],
            g_function,
            non_grav_dt,
            photometry,
            thrust,
            srp,
            joint_in.joint_at(i),
        ));
    }

    let force_model_tier = match force_model {
        0 => empyrean::ForceModelTier::Approximate,
        1 => empyrean::ForceModelTier::Basic,
        2 => empyrean::ForceModelTier::Standard,
        _ => {
            return Err(PyRuntimeError::new_err(format!(
                "unknown or unsupported force model tier: {force_model}"
            )));
        }
    };

    let uncertainty = build_uncertainty_method(
        uncertainty_method,
        mc_n_samples,
        mc_seed,
        gm_threshold,
        gm_max_depth,
        gm_components_per_split,
    )?;

    let mut config = empyrean::PropagationConfig {
        force_model: force_model_tier,
        uncertainty_method: uncertainty.clone(),
        frame: empyrean::Frame::ICRF,
        ..empyrean::PropagationConfig::default()
    };
    if let Some(eps) = epsilon
        && eps > 0.0
    {
        config.advanced.epsilon = Some(eps);
    }
    if let Some(threads) = num_threads {
        config.num_threads = std::num::NonZeroUsize::new(threads);
    }
    // The full nested config dict (events / diagnostics / advanced /
    // excluded_perturbers / max_propagation_time / etc.) overrides the
    // values built from the flat args above.
    if let Some(d) = propagation_config_dict {
        apply_propagation_config_dict(&mut config, d)?;
    }
    // The flat uncertainty args are the authoritative, param-carrying
    // channel. The wire dict cannot represent SigmaPoint's / MonteCarlo's
    // per-variant parameters (n_sigma / samples_per_plane / n_samples /
    // seed), so it serializes them lossily (a sampling method collapses to
    // a param-free string or to first_order). Re-assert the method built
    // from the flat args AFTER the dict so a parametric sampling request is
    // never silently downgraded by the dict round-trip. For FirstOrder /
    // SecondOrder / Auto this is a no-op: the dict and the flat args are
    // both derived from the same Python config, so they already agree.
    config.uncertainty_method = uncertainty;

    let times_slice: Vec<empyrean::Epoch> = times_arr
        .iter()
        .map(|&t| empyrean::Epoch::from_mjd_tdb(t))
        .collect();

    // Dispatch through the reusable handle when supplied, else one-shot.
    // Both release the GIL (`py.detach`) around the native propagation so
    // a shared `Sync` handle runs concurrently across Python threads. The
    // handle path runs the identity guard first: a data / frame /
    // force-model / divisor / staleness mismatch is a loud, distinct
    // error, never a silent rebuild.
    let handle_ref: Option<&empyrean::BuiltSystem> = builtsystem.as_ref().map(|b| &b.get().inner);
    let prop_result = match handle_ref {
        Some(h) => py
            .detach(|| h.propagate(ctx, &orbits, &times_slice, &config))
            .map_err(|e| builtsystem_guard_err(with_caller_orbit_id(e, &orbit_ids)))?,
        None => py
            .detach(|| ctx.propagate(&orbits, &times_slice, &config))
            .map_err(|e| err_to_pyerr(with_caller_orbit_id(e, &orbit_ids)))?,
    };

    let m = prop_result.states.len();

    let mut out_orbit_ids: Vec<String> = Vec::with_capacity(m);
    let mut out_object_ids: Vec<String> = Vec::with_capacity(m);
    let mut out_epochs = Array1::<f64>::zeros(m);
    let mut out_x = Array1::<f64>::zeros(m);
    let mut out_y = Array1::<f64>::zeros(m);
    let mut out_z = Array1::<f64>::zeros(m);
    let mut out_vx = Array1::<f64>::zeros(m);
    let mut out_vy = Array1::<f64>::zeros(m);
    let mut out_vz = Array1::<f64>::zeros(m);
    let mut out_frames = Array1::<i32>::zeros(m);
    let mut out_origins = Array1::<i32>::zeros(m);
    let mut out_covariances = Array3::<f64>::zeros((m, 6, 6));
    let mut out_has_cov = Array1::<bool>::default(m);
    let mut out_stms = Array3::<f64>::from_elem((m, 6, 6), f64::NAN);
    let mut out_has_stm = Array1::<bool>::default(m);
    // Second-order state-transition tensor (Park-Scheeres Ψ). Reshaped
    // to (m, 216) on the Python side; row-major [a][b][c] ordering
    // matches the STM's [r][c].
    let mut out_stts = Array4::<f64>::from_elem((m, 6, 6, 6), f64::NAN);
    let mut out_has_stt = Array1::<bool>::default(m);
    // Resolved covariance kind per output state (linear / second-order /
    // …), the provenance the tagged-covariance path also carries.
    let mut out_resolved_kind = Array1::<u8>::zeros(m);
    // The propagated joint's cross terms per state row. `covariance`
    // above is only the state block; a second leg handed that block
    // alone gets a block-diagonal covariance, while the joint the engine
    // computed has non-zero state↔parameter columns even from a
    // block-diagonal input, because propagation generates that
    // correlation.
    let mut out_joint = JointColumns::with_capacity(m);
    // The engine's pre-retention Gaussian-mixture tallies per state row, by the
    // validation schema's column names so a channel row maps 1:1. Absent rows
    // (every row at the current engine pin; no fixture splits) keep the
    // `-1` / NaN sentinels, the same "absent integer" / "absent float"
    // convention the event columns use; a `-1` is never a fabricated 0.
    let mut mix_n_components_total = Array1::<i64>::from_elem(m, -1);
    let mut mix_weight_delivered = Array1::<f64>::from_elem(m, f64::NAN);
    let mut mix_n_failed = Array1::<i64>::from_elem(m, -1);
    let mut mix_n_unresolved = Array1::<i64>::from_elem(m, -1);
    let mut mix_n_curvature_refused = Array1::<i64>::from_elem(m, -1);
    let mut mix_n_sky_linearization_refused = Array1::<i64>::from_elem(m, -1);

    // Map each delivered flat row to the INPUT orbit it belongs to, from
    // the engine's per-orbit outcome blocks rather than a uniform
    // `i / n_times` grid. Once an orbit fails or stops short, the delivered
    // block is no longer a clean `n_times` stride, so the uniform guess
    // mis-labels every later row's `orbit_id` / `object_id`. (The C marshal
    // attributes covariance rows the same way via `orbit_row_range`; this
    // closes the same gap for the Python states table.)
    let mut row_to_orbit = vec![0usize; m];
    for (orbit_index, outcome) in prop_result.outcomes.iter().enumerate() {
        if let empyrean::OrbitOutcome::Delivered {
            first_row,
            num_rows,
        } = outcome
        {
            for r in *first_row..(*first_row + *num_rows).min(m) {
                row_to_orbit[r] = orbit_index;
            }
        }
    }

    for (i, state) in prop_result.states.iter().enumerate() {
        let orbit_idx = row_to_orbit[i];
        let orbit_id = orbit_ids
            .get(orbit_idx)
            .cloned()
            .unwrap_or_else(String::new);
        let object_id = object_ids
            .get(orbit_idx)
            .cloned()
            .unwrap_or_else(String::new);
        out_orbit_ids.push(orbit_id);
        out_object_ids.push(object_id);
        out_epochs[i] = state.epoch.mjd_tdb().map_err(to_pyerr)?;
        out_x[i] = state.position[0];
        out_y[i] = state.position[1];
        out_z[i] = state.position[2];
        out_vx[i] = state.velocity[0];
        out_vy[i] = state.velocity[1];
        out_vz[i] = state.velocity[2];
        out_frames[i] = empyrean::frame_to_int(state.frame);
        out_origins[i] = state.origin.naif_id();

        if let Some(c) = &state.covariance {
            out_has_cov[i] = true;
            for r in 0..6 {
                for c_idx in 0..6 {
                    out_covariances[[i, r, c_idx]] = c[r][c_idx];
                }
            }
        }
        if let Some(stm) = &state.stm {
            out_has_stm[i] = true;
            for r in 0..6 {
                for c_idx in 0..6 {
                    out_stms[[i, r, c_idx]] = stm[r][c_idx];
                }
            }
        }
        if let Some(stt) = &state.stt {
            out_has_stt[i] = true;
            for a in 0..6 {
                for b in 0..6 {
                    for c_idx in 0..6 {
                        out_stts[[i, a, b, c_idx]] = stt[a][b][c_idx];
                    }
                }
            }
        }
        out_resolved_kind[i] = covariance_kind_to_u8(state.resolved_kind);
        out_joint.push(state.joint.clone());
        if let Some(t) = &state.mixture_tally {
            mix_n_components_total[i] = t.n_components_total as i64;
            mix_weight_delivered[i] = t.weight_delivered;
            if let Some(v) = t.n_failed {
                mix_n_failed[i] = v as i64;
            }
            if let Some(v) = t.n_unresolved {
                mix_n_unresolved[i] = v as i64;
            }
            if let Some(v) = t.n_curvature_refused {
                mix_n_curvature_refused[i] = v as i64;
            }
            if let Some(v) = t.n_sky_linearization_refused {
                mix_n_sky_linearization_refused[i] = v as i64;
            }
        }
    }

    let n_events = prop_result.events.len();
    let mut ev_orbit_ids: Vec<String> = Vec::with_capacity(n_events);
    let mut ev_object_ids: Vec<String> = Vec::with_capacity(n_events);
    let mut ev_event_types: Vec<String> = Vec::with_capacity(n_events);
    let mut ev_bodies: Vec<String> = Vec::with_capacity(n_events);
    let mut ev_body_naif_ids = Array1::<i32>::zeros(n_events);
    let mut ev_epochs = Array1::<f64>::zeros(n_events);
    let mut ev_distance_au = Array1::<f64>::zeros(n_events);
    let mut ev_distance_km = Array1::<f64>::zeros(n_events);
    let mut ev_relative_velocity = Array1::<f64>::zeros(n_events);
    // capture_start / capture_end payload
    let mut ev_two_body_energy = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_jacobi = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_jacobi_sigma = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_jacobi_l1 = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_jacobi_l2 = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_n_periapses = Array1::<i32>::from_elem(n_events, -1);
    // impact payload
    let mut ev_impact_lat = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_impact_lon = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_impact_alt = Array1::<f64>::from_elem(n_events, f64::NAN);
    // shadow_entry / shadow_exit payload
    let mut ev_shadow_fraction = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_illumination = Array1::<f64>::from_elem(n_events, f64::NAN);
    // periapsis relative-state payload
    let mut ev_relative_x = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_relative_y = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_relative_z = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_relative_vx = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_relative_vy = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_relative_vz = Array1::<f64>::from_elem(n_events, f64::NAN);
    // possible_impact probability payload
    let mut ev_effective_radius_au = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_effective_radius_km = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_sigma_distance_au = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_ip_linear = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_ip_second_order = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_nonlinearity = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_ip_agm = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_ip_mc = Array1::<f64>::from_elem(n_events, f64::NAN);
    // covariance_regime_change payload (kind codes: -1 = N/A, else
    // EMPYREAN_COVARIANCE_KIND_* 0..4)
    let mut ev_previous_kind = Array1::<i16>::from_elem(n_events, -1);
    let mut ev_regime_resolved_kind = Array1::<i16>::from_elem(n_events, -1);
    let mut ev_kappa = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_threshold_below = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_threshold_above = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_capture_criterion: Vec<String> = Vec::with_capacity(n_events);
    let mut ev_episode_start_mjd_tdb = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_starts_captured = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_end_epoch_mjd_tdb = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_episode_method = Array1::<i16>::from_elem(n_events, -1);
    let mut ev_episode_status = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_episode_probability = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_episode_interval_lo = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_episode_interval_hi = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_contact_surface = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_sample_method = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_tally_impactors = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_atmospheric_entries = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_periapsis_misses = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_wide_misses = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_absorbed = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_unresolved = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_failed = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_bound_to_body = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_tally_near_parabolic = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_drawn = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_contact_kind = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_member_index = Array1::<i64>::from_elem(n_events, -1);
    let mut ev_unattributed_reason = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_reason_start_mjd_tdb = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_reason_end_mjd_tdb = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_periapsis_probability = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_validity_kind = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_validity_index = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_validity_bound = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_diagnostic_value = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_diagnostic_threshold = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_keyhole_width_km = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_detail: Vec<String> = Vec::with_capacity(n_events);
    let mut ev_periapsis_below_surface = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_plane_region = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_plane_disc_refusal = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_plane_state_point = Array1::<i32>::from_elem(n_events, -1);
    let mut ev_plane_center_1_km = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_center_2_km = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_radius_km = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_axis_1_x = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_axis_1_y = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_axis_1_z = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_axis_2_x = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_axis_2_y = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_axis_2_z = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_crossing_radius_au = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_epoch_mjd_tdb = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_x = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_y = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_z = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_vx = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_vy = Array1::<f64>::from_elem(n_events, f64::NAN);
    let mut ev_plane_state_vz = Array1::<f64>::from_elem(n_events, f64::NAN);

    // The C ABI in empyrean_c/src/propagate.rs:512 fabricates each
    // event's orbit_id as `format!("orbit_{i}")` because the underlying
    // `EmpyreanOrbit` struct has no orbit_id field (TODO: add the field
    // to the C ABI so we can stop reverse-engineering it here). Recover
    // the user-supplied orbit_id and object_id by parsing the index out
    // of "orbit_N" and looking it up in the input arrays.
    for (i, ev) in prop_result.events.iter().enumerate() {
        let user_idx = parse_fabricated_orbit_index(&ev.orbit_id);
        let orbit_id = user_idx
            .and_then(|j| orbit_ids.get(j).cloned())
            .unwrap_or_else(|| ev.orbit_id.clone());
        let object_id = user_idx
            .and_then(|j| object_ids.get(j).cloned())
            .unwrap_or_default();
        ev_orbit_ids.push(orbit_id);
        ev_object_ids.push(object_id);
        ev_event_types.push(ev.event_type.clone());
        // Body is now an `Option<Origin>` on the wrapper Event;
        // serialize to canonical name (empty for None) and the C ABI's
        // -1 sentinel NAIF id for non-body events. Python side relies
        // on the canonical name as the typed `Origin`'s `name`.
        ev_bodies.push(ev.body.map(|o| o.to_string()).unwrap_or_default());
        ev_body_naif_ids[i] = ev.body.map(|o| o.naif_id()).unwrap_or(-1);
        ev_epochs[i] = ev.epoch.mjd_tdb().map_err(to_pyerr)?;
        ev_distance_au[i] = ev.distance_au;
        ev_distance_km[i] = ev.distance_km;
        ev_relative_velocity[i] = ev.relative_velocity_au_day;
        ev_two_body_energy[i] = ev.two_body_energy;
        ev_jacobi[i] = ev.jacobi_constant;
        ev_jacobi_sigma[i] = ev.jacobi_constant_sigma;
        ev_jacobi_l1[i] = ev.jacobi_constant_l1;
        ev_jacobi_l2[i] = ev.jacobi_constant_l2;
        ev_n_periapses[i] = ev.n_periapses.map(|x| x as i32).unwrap_or(-1);
        ev_impact_lat[i] = ev.impact_latitude_deg;
        ev_impact_lon[i] = ev.impact_longitude_deg;
        ev_impact_alt[i] = ev.impact_altitude_km;
        ev_shadow_fraction[i] = ev.shadow_fraction;
        ev_illumination[i] = ev.illumination;
        ev_relative_x[i] = ev.relative_x;
        ev_relative_y[i] = ev.relative_y;
        ev_relative_z[i] = ev.relative_z;
        ev_relative_vx[i] = ev.relative_vx;
        ev_relative_vy[i] = ev.relative_vy;
        ev_relative_vz[i] = ev.relative_vz;
        ev_effective_radius_au[i] = ev.effective_radius_au;
        ev_effective_radius_km[i] = ev.effective_radius_km;
        ev_sigma_distance_au[i] = ev.sigma_distance_au;
        ev_ip_linear[i] = ev.ip_linear;
        ev_ip_second_order[i] = ev.ip_second_order;
        ev_nonlinearity[i] = ev.nonlinearity;
        ev_ip_agm[i] = ev.ip_agm;
        ev_ip_mc[i] = ev.ip_mc;
        ev_previous_kind[i] = ev
            .previous_kind
            .map(|k| covariance_kind_to_u8(k) as i16)
            .unwrap_or(-1);
        ev_regime_resolved_kind[i] = ev
            .regime_resolved_kind
            .map(|k| covariance_kind_to_u8(k) as i16)
            .unwrap_or(-1);
        ev_kappa[i] = ev.kappa;
        ev_threshold_below[i] = ev.threshold_below;
        ev_threshold_above[i] = ev.threshold_above;
        ev_capture_criterion.push(
            ev.capture_criterion
                .map(|c| match c {
                    empyrean::CaptureCriterion::Population => "population",
                    empyrean::CaptureCriterion::Individual => "individual",
                    empyrean::CaptureCriterion::EnergyOnly => "energy_only",
                })
                .unwrap_or_default()
                .to_string(),
        );
        ev_episode_start_mjd_tdb[i] = match ev.episode_start {
            Some(e) => e.mjd_tdb().map_err(to_pyerr)?,
            None => f64::NAN,
        };
        ev_starts_captured[i] = ev.starts_captured.map_or(-1, i32::from);
        ev_end_epoch_mjd_tdb[i] = match ev.episode_end {
            Some(e) => e.mjd_tdb().map_err(to_pyerr)?,
            None => f64::NAN,
        };
        ev_episode_method[i] = ev
            .episode_method
            .map_or(-1, |k| covariance_kind_to_u8(k) as i16);
        ev_episode_status[i] = ev.episode_status.map_or(-1, |v| v.code());
        ev_episode_probability[i] = ev.episode_probability;
        ev_episode_interval_lo[i] = ev.episode_interval_lo;
        ev_episode_interval_hi[i] = ev.episode_interval_hi;
        ev_contact_surface[i] = ev.contact_surface.map_or(-1, |v| v.code());
        ev_sample_method[i] = ev.sample_method.map_or(-1, |v| v.code());
        ev_tally_impactors[i] = ev.tally_impactors.map_or(-1, |n| n as i64);
        ev_tally_atmospheric_entries[i] = ev.tally_atmospheric_entries.map_or(-1, |n| n as i64);
        ev_tally_periapsis_misses[i] = ev.tally_periapsis_misses.map_or(-1, |n| n as i64);
        ev_tally_wide_misses[i] = ev.tally_wide_misses.map_or(-1, |n| n as i64);
        ev_tally_absorbed[i] = ev.tally_absorbed.map_or(-1, |n| n as i64);
        ev_tally_unresolved[i] = ev.tally_unresolved.map_or(-1, |n| n as i64);
        ev_tally_failed[i] = ev.tally_failed.map_or(-1, |n| n as i64);
        ev_tally_bound_to_body[i] = ev.tally_bound_to_body.map_or(-1, |n| n as i64);
        ev_tally_near_parabolic[i] = ev.tally_near_parabolic.map_or(-1, |n| n as i64);
        ev_drawn[i] = ev.drawn.map_or(-1, |n| n as i64);
        ev_contact_kind[i] = ev.contact_kind.map_or(-1, |v| v.code());
        ev_member_index[i] = ev.member_index.map_or(-1, |n| n as i64);
        ev_unattributed_reason[i] = ev.unattributed_reason.map_or(-1, |v| v.code());
        ev_reason_start_mjd_tdb[i] = match ev.reason_start {
            Some(e) => e.mjd_tdb().map_err(to_pyerr)?,
            None => f64::NAN,
        };
        ev_reason_end_mjd_tdb[i] = match ev.reason_end {
            Some(e) => e.mjd_tdb().map_err(to_pyerr)?,
            None => f64::NAN,
        };
        ev_periapsis_probability[i] = ev.periapsis_probability;
        ev_validity_kind[i] = ev.validity_kind.map_or(-1, |v| v.code());
        ev_validity_index[i] = ev.validity_index;
        ev_validity_bound[i] = ev.validity_bound;
        ev_diagnostic_value[i] = ev.diagnostic_value;
        ev_diagnostic_threshold[i] = ev.diagnostic_threshold;
        ev_keyhole_width_km[i] = ev.keyhole_width_km;
        ev_detail.push(ev.detail.clone());
        ev_periapsis_below_surface[i] = ev.periapsis_below_surface.map_or(-1, i32::from);
        ev_plane_region[i] = ev.plane_region.map_or(-1, |v| v.code());
        ev_plane_disc_refusal[i] = match ev.plane_disc_refusal {
            Some(v) => v.code().map_err(to_pyerr)?,
            None => -1,
        };
        ev_plane_center_1_km[i] = ev.plane_center_1_km;
        ev_plane_center_2_km[i] = ev.plane_center_2_km;
        ev_plane_radius_km[i] = ev.plane_radius_km;
        ev_plane_axis_1_x[i] = ev.plane_axis_1[0];
        ev_plane_axis_1_y[i] = ev.plane_axis_1[1];
        ev_plane_axis_1_z[i] = ev.plane_axis_1[2];
        ev_plane_axis_2_x[i] = ev.plane_axis_2[0];
        ev_plane_axis_2_y[i] = ev.plane_axis_2[1];
        ev_plane_axis_2_z[i] = ev.plane_axis_2[2];
        ev_plane_state_point[i] = ev.plane_state_point.map_or(-1, |v| v.code());
        ev_plane_state_crossing_radius_au[i] = ev.plane_state_crossing_radius_au;
        ev_plane_state_epoch_mjd_tdb[i] = match ev.plane_state_epoch {
            Some(e) => e.mjd_tdb().map_err(to_pyerr)?,
            None => f64::NAN,
        };
        ev_plane_state_x[i] = ev.plane_state_position_au[0];
        ev_plane_state_y[i] = ev.plane_state_position_au[1];
        ev_plane_state_z[i] = ev.plane_state_position_au[2];
        ev_plane_state_vx[i] = ev.plane_state_velocity_au_day[0];
        ev_plane_state_vy[i] = ev.plane_state_velocity_au_day[1];
        ev_plane_state_vz[i] = ev.plane_state_velocity_au_day[2];
    }

    let dict = PyDict::new(py);
    dict.set_item("orbit_ids", out_orbit_ids)?;
    dict.set_item("object_ids", out_object_ids)?;
    dict.set_item("epochs", PyArray1::from_owned_array(py, out_epochs))?;
    dict.set_item("x", PyArray1::from_owned_array(py, out_x))?;
    dict.set_item("y", PyArray1::from_owned_array(py, out_y))?;
    dict.set_item("z", PyArray1::from_owned_array(py, out_z))?;
    dict.set_item("vx", PyArray1::from_owned_array(py, out_vx))?;
    dict.set_item("vy", PyArray1::from_owned_array(py, out_vy))?;
    dict.set_item("vz", PyArray1::from_owned_array(py, out_vz))?;
    dict.set_item("frames", PyArray1::from_owned_array(py, out_frames))?;
    dict.set_item("origins", PyArray1::from_owned_array(py, out_origins))?;
    dict.set_item(
        "covariances",
        PyArray3::from_owned_array(py, out_covariances),
    )?;
    dict.set_item(
        "has_covariance",
        PyArray1::from_owned_array(py, out_has_cov),
    )?;
    dict.set_item("stms", PyArray3::from_owned_array(py, out_stms))?;
    dict.set_item("has_stm", PyArray1::from_owned_array(py, out_has_stm))?;
    dict.set_item("stts", PyArray4::from_owned_array(py, out_stts))?;
    dict.set_item("has_stt", PyArray1::from_owned_array(py, out_has_stt))?;
    dict.set_item(
        "resolved_kind",
        PyArray1::from_owned_array(py, out_resolved_kind),
    )?;
    // The six mixture tallies, by the validation schema's column names.
    // `-1` counts / NaN weight mean "absent" (no mixture, or an engine-None
    // count); read absence by name, never as a 0.
    dict.set_item(
        "mix_n_components_total",
        PyArray1::from_owned_array(py, mix_n_components_total),
    )?;
    dict.set_item(
        "mix_weight_delivered",
        PyArray1::from_owned_array(py, mix_weight_delivered),
    )?;
    dict.set_item("mix_n_failed", PyArray1::from_owned_array(py, mix_n_failed))?;
    dict.set_item(
        "mix_n_unresolved",
        PyArray1::from_owned_array(py, mix_n_unresolved),
    )?;
    dict.set_item(
        "mix_n_curvature_refused",
        PyArray1::from_owned_array(py, mix_n_curvature_refused),
    )?;
    dict.set_item(
        "mix_n_sky_linearization_refused",
        PyArray1::from_owned_array(py, mix_n_sky_linearization_refused),
    )?;
    // One packed joint per row, or no key at all when no row carried a
    // joint; the states table then leaves that column unset, as it did
    // before this surface existed.
    out_joint.set_on(py, &dict, "")?;

    // ── Opt-in provenance-tagged covariance readback ──────────
    // Fill per-(orbit, epoch) arrays aligned 1:1 with `states`
    // (length m, orbit-major). On an orbit with no covariance the
    // wrapper accessor errors; that orbit's epochs get has_tagged=false
    // and zero-filled rows. Only emitted when the caller opted in, so
    // the default path above pays nothing.
    if with_tagged_covariance {
        fill_tagged_covariance(py, &dict, &prop_result)?;
    }

    // ── Retained AGM mixture components ───────────────────────
    // Always on: the components are already sitting in the result the
    // wrapper marshaled, so emitting them costs no engine work. Zero
    // rows when nothing split, never placeholder rows.
    fill_mixtures(py, &dict, &prop_result, &orbit_ids)?;

    let events_dict = PyDict::new(py);
    events_dict.set_item("orbit_ids", ev_orbit_ids)?;
    events_dict.set_item("object_ids", ev_object_ids)?;
    events_dict.set_item("event_types", ev_event_types)?;
    events_dict.set_item("bodies", ev_bodies)?;
    events_dict.set_item(
        "body_naif_ids",
        PyArray1::from_owned_array(py, ev_body_naif_ids),
    )?;
    events_dict.set_item("epochs", PyArray1::from_owned_array(py, ev_epochs))?;
    events_dict.set_item(
        "distance_au",
        PyArray1::from_owned_array(py, ev_distance_au),
    )?;
    events_dict.set_item(
        "distance_km",
        PyArray1::from_owned_array(py, ev_distance_km),
    )?;
    events_dict.set_item(
        "relative_velocity_au_day",
        PyArray1::from_owned_array(py, ev_relative_velocity),
    )?;
    events_dict.set_item(
        "two_body_energy",
        PyArray1::from_owned_array(py, ev_two_body_energy),
    )?;
    events_dict.set_item("jacobi_constant", PyArray1::from_owned_array(py, ev_jacobi))?;
    events_dict.set_item(
        "jacobi_constant_sigma",
        PyArray1::from_owned_array(py, ev_jacobi_sigma),
    )?;
    events_dict.set_item(
        "jacobi_constant_l1",
        PyArray1::from_owned_array(py, ev_jacobi_l1),
    )?;
    events_dict.set_item(
        "jacobi_constant_l2",
        PyArray1::from_owned_array(py, ev_jacobi_l2),
    )?;
    events_dict.set_item(
        "n_periapses",
        PyArray1::from_owned_array(py, ev_n_periapses),
    )?;
    events_dict.set_item(
        "impact_latitude_deg",
        PyArray1::from_owned_array(py, ev_impact_lat),
    )?;
    events_dict.set_item(
        "impact_longitude_deg",
        PyArray1::from_owned_array(py, ev_impact_lon),
    )?;
    events_dict.set_item(
        "impact_altitude_km",
        PyArray1::from_owned_array(py, ev_impact_alt),
    )?;
    events_dict.set_item(
        "shadow_fraction",
        PyArray1::from_owned_array(py, ev_shadow_fraction),
    )?;
    events_dict.set_item(
        "illumination",
        PyArray1::from_owned_array(py, ev_illumination),
    )?;
    events_dict.set_item("relative_x", PyArray1::from_owned_array(py, ev_relative_x))?;
    events_dict.set_item("relative_y", PyArray1::from_owned_array(py, ev_relative_y))?;
    events_dict.set_item("relative_z", PyArray1::from_owned_array(py, ev_relative_z))?;
    events_dict.set_item(
        "relative_vx",
        PyArray1::from_owned_array(py, ev_relative_vx),
    )?;
    events_dict.set_item(
        "relative_vy",
        PyArray1::from_owned_array(py, ev_relative_vy),
    )?;
    events_dict.set_item(
        "relative_vz",
        PyArray1::from_owned_array(py, ev_relative_vz),
    )?;
    events_dict.set_item(
        "effective_radius_au",
        PyArray1::from_owned_array(py, ev_effective_radius_au),
    )?;
    events_dict.set_item(
        "effective_radius_km",
        PyArray1::from_owned_array(py, ev_effective_radius_km),
    )?;
    events_dict.set_item(
        "sigma_distance_au",
        PyArray1::from_owned_array(py, ev_sigma_distance_au),
    )?;
    events_dict.set_item("ip_linear", PyArray1::from_owned_array(py, ev_ip_linear))?;
    events_dict.set_item(
        "ip_second_order",
        PyArray1::from_owned_array(py, ev_ip_second_order),
    )?;
    events_dict.set_item(
        "nonlinearity",
        PyArray1::from_owned_array(py, ev_nonlinearity),
    )?;
    events_dict.set_item("ip_agm", PyArray1::from_owned_array(py, ev_ip_agm))?;
    events_dict.set_item("ip_mc", PyArray1::from_owned_array(py, ev_ip_mc))?;
    events_dict.set_item(
        "previous_kind",
        PyArray1::from_owned_array(py, ev_previous_kind),
    )?;
    events_dict.set_item(
        "regime_resolved_kind",
        PyArray1::from_owned_array(py, ev_regime_resolved_kind),
    )?;
    events_dict.set_item("kappa", PyArray1::from_owned_array(py, ev_kappa))?;
    events_dict.set_item(
        "threshold_below",
        PyArray1::from_owned_array(py, ev_threshold_below),
    )?;
    events_dict.set_item(
        "threshold_above",
        PyArray1::from_owned_array(py, ev_threshold_above),
    )?;
    events_dict.set_item("capture_criterion", ev_capture_criterion)?;
    events_dict.set_item(
        "episode_start_mjd_tdb",
        PyArray1::from_owned_array(py, ev_episode_start_mjd_tdb),
    )?;
    events_dict.set_item(
        "starts_captured",
        PyArray1::from_owned_array(py, ev_starts_captured),
    )?;
    events_dict.set_item(
        "end_epoch_mjd_tdb",
        PyArray1::from_owned_array(py, ev_end_epoch_mjd_tdb),
    )?;
    events_dict.set_item(
        "episode_method",
        PyArray1::from_owned_array(py, ev_episode_method),
    )?;
    events_dict.set_item(
        "episode_status",
        PyArray1::from_owned_array(py, ev_episode_status),
    )?;
    events_dict.set_item(
        "episode_probability",
        PyArray1::from_owned_array(py, ev_episode_probability),
    )?;
    events_dict.set_item(
        "episode_interval_lo",
        PyArray1::from_owned_array(py, ev_episode_interval_lo),
    )?;
    events_dict.set_item(
        "episode_interval_hi",
        PyArray1::from_owned_array(py, ev_episode_interval_hi),
    )?;
    events_dict.set_item(
        "contact_surface",
        PyArray1::from_owned_array(py, ev_contact_surface),
    )?;
    events_dict.set_item(
        "sample_method",
        PyArray1::from_owned_array(py, ev_sample_method),
    )?;
    events_dict.set_item(
        "tally_impactors",
        PyArray1::from_owned_array(py, ev_tally_impactors),
    )?;
    events_dict.set_item(
        "tally_atmospheric_entries",
        PyArray1::from_owned_array(py, ev_tally_atmospheric_entries),
    )?;
    events_dict.set_item(
        "tally_periapsis_misses",
        PyArray1::from_owned_array(py, ev_tally_periapsis_misses),
    )?;
    events_dict.set_item(
        "tally_wide_misses",
        PyArray1::from_owned_array(py, ev_tally_wide_misses),
    )?;
    events_dict.set_item(
        "tally_absorbed",
        PyArray1::from_owned_array(py, ev_tally_absorbed),
    )?;
    events_dict.set_item(
        "tally_unresolved",
        PyArray1::from_owned_array(py, ev_tally_unresolved),
    )?;
    events_dict.set_item(
        "tally_failed",
        PyArray1::from_owned_array(py, ev_tally_failed),
    )?;
    events_dict.set_item(
        "tally_bound_to_body",
        PyArray1::from_owned_array(py, ev_tally_bound_to_body),
    )?;
    events_dict.set_item(
        "tally_near_parabolic",
        PyArray1::from_owned_array(py, ev_tally_near_parabolic),
    )?;
    events_dict.set_item("drawn", PyArray1::from_owned_array(py, ev_drawn))?;
    events_dict.set_item(
        "contact_kind",
        PyArray1::from_owned_array(py, ev_contact_kind),
    )?;
    events_dict.set_item(
        "member_index",
        PyArray1::from_owned_array(py, ev_member_index),
    )?;
    events_dict.set_item(
        "unattributed_reason",
        PyArray1::from_owned_array(py, ev_unattributed_reason),
    )?;
    events_dict.set_item(
        "reason_start_mjd_tdb",
        PyArray1::from_owned_array(py, ev_reason_start_mjd_tdb),
    )?;
    events_dict.set_item(
        "reason_end_mjd_tdb",
        PyArray1::from_owned_array(py, ev_reason_end_mjd_tdb),
    )?;
    events_dict.set_item(
        "periapsis_probability",
        PyArray1::from_owned_array(py, ev_periapsis_probability),
    )?;
    events_dict.set_item(
        "validity_kind",
        PyArray1::from_owned_array(py, ev_validity_kind),
    )?;
    events_dict.set_item(
        "validity_index",
        PyArray1::from_owned_array(py, ev_validity_index),
    )?;
    events_dict.set_item(
        "validity_bound",
        PyArray1::from_owned_array(py, ev_validity_bound),
    )?;
    events_dict.set_item(
        "diagnostic_value",
        PyArray1::from_owned_array(py, ev_diagnostic_value),
    )?;
    events_dict.set_item(
        "diagnostic_threshold",
        PyArray1::from_owned_array(py, ev_diagnostic_threshold),
    )?;
    events_dict.set_item(
        "keyhole_width_km",
        PyArray1::from_owned_array(py, ev_keyhole_width_km),
    )?;
    events_dict.set_item("detail", ev_detail)?;
    events_dict.set_item(
        "periapsis_below_surface",
        PyArray1::from_owned_array(py, ev_periapsis_below_surface),
    )?;
    events_dict.set_item(
        "plane_region",
        PyArray1::from_owned_array(py, ev_plane_region),
    )?;
    events_dict.set_item(
        "plane_disc_refusal",
        PyArray1::from_owned_array(py, ev_plane_disc_refusal),
    )?;
    events_dict.set_item(
        "plane_state_point",
        PyArray1::from_owned_array(py, ev_plane_state_point),
    )?;
    events_dict.set_item(
        "plane_center_1_km",
        PyArray1::from_owned_array(py, ev_plane_center_1_km),
    )?;
    events_dict.set_item(
        "plane_center_2_km",
        PyArray1::from_owned_array(py, ev_plane_center_2_km),
    )?;
    events_dict.set_item(
        "plane_radius_km",
        PyArray1::from_owned_array(py, ev_plane_radius_km),
    )?;
    events_dict.set_item(
        "plane_axis_1_x",
        PyArray1::from_owned_array(py, ev_plane_axis_1_x),
    )?;
    events_dict.set_item(
        "plane_axis_1_y",
        PyArray1::from_owned_array(py, ev_plane_axis_1_y),
    )?;
    events_dict.set_item(
        "plane_axis_1_z",
        PyArray1::from_owned_array(py, ev_plane_axis_1_z),
    )?;
    events_dict.set_item(
        "plane_axis_2_x",
        PyArray1::from_owned_array(py, ev_plane_axis_2_x),
    )?;
    events_dict.set_item(
        "plane_axis_2_y",
        PyArray1::from_owned_array(py, ev_plane_axis_2_y),
    )?;
    events_dict.set_item(
        "plane_axis_2_z",
        PyArray1::from_owned_array(py, ev_plane_axis_2_z),
    )?;
    events_dict.set_item(
        "plane_state_crossing_radius_au",
        PyArray1::from_owned_array(py, ev_plane_state_crossing_radius_au),
    )?;
    events_dict.set_item(
        "plane_state_epoch_mjd_tdb",
        PyArray1::from_owned_array(py, ev_plane_state_epoch_mjd_tdb),
    )?;
    events_dict.set_item(
        "plane_state_x",
        PyArray1::from_owned_array(py, ev_plane_state_x),
    )?;
    events_dict.set_item(
        "plane_state_y",
        PyArray1::from_owned_array(py, ev_plane_state_y),
    )?;
    events_dict.set_item(
        "plane_state_z",
        PyArray1::from_owned_array(py, ev_plane_state_z),
    )?;
    events_dict.set_item(
        "plane_state_vx",
        PyArray1::from_owned_array(py, ev_plane_state_vx),
    )?;
    events_dict.set_item(
        "plane_state_vy",
        PyArray1::from_owned_array(py, ev_plane_state_vy),
    )?;
    events_dict.set_item(
        "plane_state_vz",
        PyArray1::from_owned_array(py, ev_plane_state_vz),
    )?;
    dict.set_item("events", events_dict)?;

    // The dense points of every encounter: one row per point, in the arrays
    // `arrays_to_coordinates` reads (empty unless dense output was asked).
    dict.set_item(
        "encounters",
        encounter_points_dict(py, &prop_result.encounters, &orbit_ids, &object_ids)?,
    )?;

    // Per-input-orbit delivery accounting. One entry per input orbit in
    // input order; a failed orbit is carried here rather than vanishing
    // from the shorter row table. Reaches the Python status table.
    dict.set_item(
        "outcomes",
        outcomes_dict(py, &prop_result.outcomes, &orbit_ids, &object_ids)?,
    )?;

    // The typed warnings the run raised, engine order; one dict each.
    dict.set_item(
        "warnings",
        warnings::warnings_to_pylist(py, &prop_result.warnings, &orbit_ids)?,
    )?;

    // What `Auto` chose: decisions, windows and per-row bases (empty lists
    // when no orbit ran `Auto`).
    dict.set_item(
        "auto",
        auto_to_pydict(py, &prop_result, &orbit_ids, &row_to_orbit)?,
    )?;

    // The rows whose covariance the engine refused: one dict each, in row
    // order. A delivered row has none.
    let row_refusals = PyList::empty(py);
    for (row_index, state) in prop_result.states.iter().enumerate() {
        let Some(r) = &state.covariance_refusal else {
            continue;
        };
        let k = row_to_orbit[row_index];
        let d = PyDict::new(py);
        d.set_item(
            "orbit_id",
            orbit_ids
                .get(k)
                .cloned()
                .unwrap_or_else(|| format!("orbit_{k}")),
        )?;
        d.set_item("orbit_index", k)?;
        d.set_item("row_index", row_index)?;
        d.set_item("refusal", r.name())?;
        match r {
            empyrean::RowRefusal::PastNominalImpact { impact_epoch, body } => {
                d.set_item(
                    "event_epoch_mjd_tdb",
                    impact_epoch.mjd_tdb().map_err(to_pyerr)?,
                )?;
                d.set_item("body", body.to_string())?;
            }
            empyrean::RowRefusal::BeforeNominalEgress { egress_epoch, body } => {
                d.set_item(
                    "event_epoch_mjd_tdb",
                    egress_epoch.mjd_tdb().map_err(to_pyerr)?,
                )?;
                d.set_item("body", body.to_string())?;
            }
            empyrean::RowRefusal::PastStruckComponent {
                split_epoch,
                body,
                component,
                periapsis_altitude_km,
            } => {
                d.set_item(
                    "event_epoch_mjd_tdb",
                    split_epoch.mjd_tdb().map_err(to_pyerr)?,
                )?;
                d.set_item("body", body.to_string())?;
                d.set_item("component", *component)?;
                d.set_item("periapsis_altitude_km", *periapsis_altitude_km)?;
            }
            empyrean::RowRefusal::AutoMonteCarloUnavailable { epoch } => {
                d.set_item("event_epoch_mjd_tdb", epoch.mjd_tdb().map_err(to_pyerr)?)?;
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "a row refusal this build cannot name: {other:?}"
                )));
            }
        }
        row_refusals.append(d)?;
    }
    dict.set_item("row_refusals", row_refusals)?;

    Ok(dict)
}

/// The dense encounter points as the arrays the Python side turns into one
/// table: the coordinate arrays `arrays_to_coordinates` reads, plus the
/// orbit and object ids, the body (NAIF id), the encounter's index and the
/// distance to the body. `NaN` marks a distance that was not formed.
fn encounter_points_dict<'py>(
    py: Python<'py>,
    points: &[empyrean::EncounterPoint],
    input_orbit_ids: &[String],
    input_object_ids: &[String],
) -> PyResult<Bound<'py, PyDict>> {
    let n = points.len();
    let mut epochs = Array1::<f64>::zeros(n);
    let mut elements = Array2::<f64>::zeros((n, 6));
    let mut covariances = Array3::<f64>::zeros((n, 6, 6));
    let mut has_covariance = Array1::<bool>::from_elem(n, false);
    let mut frames = Array1::<i32>::zeros(n);
    let mut origins = Array1::<i32>::zeros(n);
    let mut bodies = Array1::<i32>::zeros(n);
    let mut encounter = Array1::<i64>::zeros(n);
    let mut distance_km = Array1::<f64>::zeros(n);
    let mut orbit_ids: Vec<String> = Vec::with_capacity(n);
    let mut object_ids: Vec<Option<String>> = Vec::with_capacity(n);
    for (i, p) in points.iter().enumerate() {
        epochs[i] = p.epoch.mjd_tdb().map_err(to_pyerr)?;
        for k in 0..3 {
            elements[[i, k]] = p.position[k];
            elements[[i, 3 + k]] = p.velocity[k];
        }
        if let Some(c) = p.covariance {
            has_covariance[i] = true;
            for r in 0..6 {
                for c2 in 0..6 {
                    covariances[[i, r, c2]] = c[r][c2];
                }
            }
        }
        frames[i] = empyrean::frame_to_int(p.frame);
        origins[i] = p.origin.naif_id();
        bodies[i] = p.body.naif_id();
        encounter[i] = p.encounter as i64;
        distance_km[i] = p.distance_km.unwrap_or(f64::NAN);
        // The engine names an orbit by its position in the batch ("orbit_3");
        // the caller's own ids are put back, as the events carry them.
        let at = parse_fabricated_orbit_index(&p.orbit_id);
        orbit_ids.push(
            at.and_then(|j| input_orbit_ids.get(j).cloned())
                .unwrap_or_else(|| p.orbit_id.clone()),
        );
        object_ids.push(
            at.and_then(|j| input_object_ids.get(j).cloned())
                .filter(|s| !s.is_empty())
                .or_else(|| p.object_id.clone()),
        );
    }
    let d = PyDict::new(py);
    d.set_item("orbit_ids", orbit_ids)?;
    d.set_item("object_ids", object_ids)?;
    d.set_item("epochs", PyArray1::from_owned_array(py, epochs))?;
    d.set_item("elements", PyArray2::from_owned_array(py, elements))?;
    d.set_item("covariances", PyArray3::from_owned_array(py, covariances))?;
    d.set_item(
        "has_covariance",
        PyArray1::from_owned_array(py, has_covariance),
    )?;
    d.set_item("frames", PyArray1::from_owned_array(py, frames))?;
    d.set_item("origins", PyArray1::from_owned_array(py, origins))?;
    d.set_item("bodies", PyArray1::from_owned_array(py, bodies))?;
    d.set_item("encounter", PyArray1::from_owned_array(py, encounter))?;
    d.set_item("distance_km", PyArray1::from_owned_array(py, distance_km))?;
    Ok(d)
}

/// Build the per-input-orbit outcome sub-dict carried on both the
/// propagate and ephemeris results.
///
/// One entry per input orbit, in input order: the orbit's id/object id,
/// its delivery `status` (`EMPYREAN_ORBIT_OUTCOME_{DELIVERED,FAILED}`),
/// and, on a failure, the classified `error_code`
/// (`EMPYREAN_PROPAGATE_FAILURE_*` / `EMPYREAN_EPHEMERIS_FAILURE_*`) plus
/// the engine's `error_message`, or, on delivery, the
/// `[first_row, first_row + num_rows)` block the orbit occupies in the
/// flat row table. `-1` marks "not applicable": a delivered orbit has no
/// error code, a failed orbit occupies no row block. The Python layer
/// maps those sentinels to null columns; delivery is read from `status`
/// alone, never from `num_rows` (which is zero for a delivered orbit whose
/// marker stop fired before its first requested epoch).
fn outcomes_dict<'py>(
    py: Python<'py>,
    outcomes: &[empyrean::OrbitOutcome],
    orbit_ids: &[String],
    object_ids: &[String],
) -> PyResult<Bound<'py, PyDict>> {
    // The status discriminator wire values, mirroring the C ABI's
    // `EMPYREAN_ORBIT_OUTCOME_{DELIVERED,FAILED}`. This crate links the safe
    // `empyrean` wrapper, not `empyrean-sys`, so the values are named here
    // rather than imported; the Python `OrbitStatuses` table decodes
    // `0 -> DELIVERED`, `1 -> FAILED`, and the outcome-channel tests assert
    // the decoded verdict end to end.
    const STATUS_DELIVERED: i32 = 0;
    const STATUS_FAILED: i32 = 1;
    let n = outcomes.len();
    let mut out_orbit_ids: Vec<String> = Vec::with_capacity(n);
    let mut out_object_ids: Vec<String> = Vec::with_capacity(n);
    let mut status = Array1::<i32>::zeros(n);
    let mut error_code = Array1::<i32>::from_elem(n, -1);
    let mut error_message: Vec<String> = Vec::with_capacity(n);
    let mut first_row = Array1::<i64>::from_elem(n, -1);
    let mut num_rows = Array1::<i64>::zeros(n);
    for (k, outcome) in outcomes.iter().enumerate() {
        out_orbit_ids.push(orbit_ids.get(k).cloned().unwrap_or_default());
        out_object_ids.push(object_ids.get(k).cloned().unwrap_or_default());
        match outcome {
            empyrean::OrbitOutcome::Delivered {
                first_row: f,
                num_rows: nr,
            } => {
                status[k] = STATUS_DELIVERED;
                first_row[k] = *f as i64;
                num_rows[k] = *nr as i64;
                error_message.push(String::new());
            }
            empyrean::OrbitOutcome::Failed { code, message } => {
                status[k] = STATUS_FAILED;
                error_code[k] = *code;
                error_message.push(message.clone());
            }
        }
    }
    let dict = PyDict::new(py);
    dict.set_item("orbit_id", out_orbit_ids)?;
    dict.set_item("object_id", out_object_ids)?;
    dict.set_item("status", PyArray1::from_owned_array(py, status))?;
    dict.set_item("error_code", PyArray1::from_owned_array(py, error_code))?;
    dict.set_item("error_message", error_message)?;
    dict.set_item("first_row", PyArray1::from_owned_array(py, first_row))?;
    dict.set_item("num_rows", PyArray1::from_owned_array(py, num_rows))?;
    Ok(dict)
}

/// Map a wrapper [`empyrean::CovarianceKind`] to its C-ABI integer code
/// (`EMPYREAN_COVARIANCE_KIND_*`): Linear=0 … SigmaPoint=5. Explicit
/// match, never an enum-as-int cast, so a reordering of the wrapper
/// enum can't silently desync the Python-side code.
fn covariance_kind_to_u8(kind: empyrean::CovarianceKind) -> u8 {
    match kind {
        empyrean::CovarianceKind::Linear => 0,
        empyrean::CovarianceKind::SecondOrder => 1,
        // Tag 2 was third-order, retired with the engine; it is left
        // unassigned and refused by name at decode.
        empyrean::CovarianceKind::Mixture => 3,
        empyrean::CovarianceKind::MonteCarlo => 4,
        empyrean::CovarianceKind::SigmaPoint => 5,
    }
}

/// Decode a C-ABI covariance-kind code into the wrapper enum. The retired
/// third-order tag (2) and any unknown value are refused by name rather than
/// defaulted; the distribution never silently coerces a covariance kind.
fn covariance_kind_from_u8(code: u8) -> PyResult<empyrean::CovarianceKind> {
    Ok(match code {
        0 => empyrean::CovarianceKind::Linear,
        1 => empyrean::CovarianceKind::SecondOrder,
        3 => empyrean::CovarianceKind::Mixture,
        4 => empyrean::CovarianceKind::MonteCarlo,
        5 => empyrean::CovarianceKind::SigmaPoint,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown covariance kind code {other}; 2 (third-order) is retired \
                 and refused by name"
            )));
        }
    })
}

/// Map a wrapper [`empyrean::JointQuality`] to its
/// `(code, rank, null_axes, min_eig_corr)` wire tuple, mirroring the C
/// `EmpyreanPackedJoint` quality columns. PositiveDefinite=0,
/// PositiveSemidefinite=1, Indefinite=2, Repaired=3. Each variant carries
/// only the payload its tag names; the rest are zero / NaN.
fn joint_quality_to_wire(quality: empyrean::JointQuality) -> (u8, u8, u32, f64) {
    match quality {
        empyrean::JointQuality::PositiveDefinite => (0, 0, 0, f64::NAN),
        empyrean::JointQuality::PositiveSemidefinite { rank, null_axes } => {
            (1, rank, null_axes, f64::NAN)
        }
        empyrean::JointQuality::Indefinite { min_eig_corr } => (2, 0, 0, min_eig_corr),
        empyrean::JointQuality::Repaired { min_eig_corr } => (3, 0, 0, min_eig_corr),
    }
}

/// Decode the C-ABI `(code, rank, null_axes, min_eig_corr)` quality tuple into
/// the wrapper enum. An unknown code is refused by name.
fn joint_quality_from_wire(
    code: u8,
    rank: u8,
    null_axes: u32,
    min_eig_corr: f64,
) -> PyResult<empyrean::JointQuality> {
    Ok(match code {
        0 => empyrean::JointQuality::PositiveDefinite,
        1 => empyrean::JointQuality::PositiveSemidefinite { rank, null_axes },
        2 => empyrean::JointQuality::Indefinite { min_eig_corr },
        3 => empyrean::JointQuality::Repaired { min_eig_corr },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown joint quality code {other}; expected 0 (positive-definite), \
                 1 (positive-semidefinite), 2 (indefinite) or 3 (repaired)"
            )));
        }
    })
}

/// Map a wrapper [`empyrean::JointFunctional`] to its C-ABI code:
/// State=0, Sky=1, DelayDoppler=2.
fn joint_functional_to_u8(f: empyrean::JointFunctional) -> u8 {
    match f {
        empyrean::JointFunctional::State => 0,
        empyrean::JointFunctional::Sky => 1,
        empyrean::JointFunctional::DelayDoppler => 2,
    }
}

/// Decode a C-ABI joint-functional code into the wrapper enum; unknown refused.
fn joint_functional_from_u8(code: u8) -> PyResult<empyrean::JointFunctional> {
    Ok(match code {
        0 => empyrean::JointFunctional::State,
        1 => empyrean::JointFunctional::Sky,
        2 => empyrean::JointFunctional::DelayDoppler,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown joint functional code {other}; expected 0 (state), 1 (sky) \
                 or 2 (delay-Doppler)"
            )));
        }
    })
}

/// Map a wrapper [`empyrean::JointProvenance`] to its C-ABI code:
/// Derived=0, Asserted=1.
fn joint_provenance_to_u8(p: empyrean::JointProvenance) -> u8 {
    match p {
        empyrean::JointProvenance::Derived => 0,
        empyrean::JointProvenance::Asserted => 1,
    }
}

/// Decode a C-ABI joint-provenance code into the wrapper enum; unknown refused.
fn joint_provenance_from_u8(code: u8) -> PyResult<empyrean::JointProvenance> {
    Ok(match code {
        0 => empyrean::JointProvenance::Derived,
        1 => empyrean::JointProvenance::Asserted,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown joint provenance code {other}; expected 0 (derived) or \
                 1 (asserted)"
            )));
        }
    })
}

/// The ABI's not-available sentinel for `asserted_source` (mirrors
/// `EMPYREAN_JOINT_ASSERTED_SOURCE_NONE`), carried by any non-asserted joint.
const JOINT_ASSERTED_SOURCE_NONE: u8 = 255;

/// Map a wrapper asserted source to its C-ABI code: SBDB=0, ExternalFile=1,
/// and the none sentinel (255) when the joint has no asserted source.
fn joint_asserted_source_to_u8(s: Option<empyrean::AssertedSource>) -> u8 {
    match s {
        Some(empyrean::AssertedSource::SBDB) => 0,
        Some(empyrean::AssertedSource::ExternalFile) => 1,
        None => JOINT_ASSERTED_SOURCE_NONE,
    }
}

/// Decode a C-ABI asserted-source code against the joint's provenance; the
/// source is carried **iff** the joint is asserted. An asserted joint must
/// name a recognized source (the none sentinel or an unknown value is
/// refused), and a derived joint must carry the none sentinel (a real source
/// on a derived joint is refused). Nothing is defaulted.
fn joint_asserted_source_from_u8(
    code: u8,
    provenance: empyrean::JointProvenance,
) -> PyResult<Option<empyrean::AssertedSource>> {
    match provenance {
        empyrean::JointProvenance::Asserted => Ok(Some(match code {
            0 => empyrean::AssertedSource::SBDB,
            1 => empyrean::AssertedSource::ExternalFile,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown joint asserted-source code {other}; expected 0 (SBDB) or \
                     1 (external file)"
                )));
            }
        })),
        empyrean::JointProvenance::Derived => {
            if code != JOINT_ASSERTED_SOURCE_NONE {
                return Err(PyValueError::new_err(format!(
                    "a derived joint carried asserted-source code {code}, but a derived \
                     joint has no source"
                )));
            }
            Ok(None)
        }
    }
}

/// A formed nonlinearity as the flat dict the Python `ExpansionIndex`
/// consumes: its verdict (`"formed"`), the kind named, and its one or two
/// values (`second` is `None` for the kinds that carry one).
fn nonlinearity_to_pydict<'py>(
    py: Python<'py>,
    n: &empyrean::Nonlinearity,
) -> PyResult<Bound<'py, PyDict>> {
    let (first, second) = n.values();
    let d = PyDict::new(py);
    d.set_item("verdict", "formed")?;
    d.set_item("kind", n.kind_name())?;
    d.set_item("first", first)?;
    d.set_item("second", second)?;
    Ok(d)
}

/// An expansion index as a dict: a value with its kind, or the named reason
/// none was formed (then `kind`, `first` and `second` are `None`, never NaN).
fn expansion_index_to_pydict<'py>(
    py: Python<'py>,
    i: &empyrean::ExpansionIndex,
) -> PyResult<Bound<'py, PyDict>> {
    match i {
        empyrean::ExpansionIndex::Formed(n) => nonlinearity_to_pydict(py, n),
        reason => {
            let d = PyDict::new(py);
            d.set_item("verdict", reason.verdict_name())?;
            d.set_item("kind", py.None())?;
            d.set_item("first", py.None())?;
            d.set_item("second", py.None())?;
            Ok(d)
        }
    }
}

/// An expansion index from the flat dict the Python `ExpansionIndex` supplies
/// (its inverse is [`expansion_index_to_pydict`]): `None` where the row carries
/// none. A verdict or kind name outside the table, a formed index without its
/// values and a reason carrying a value are refused by name, never defaulted.
fn expansion_index_from_pyobj(
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<empyrean::ExpansionIndex>> {
    if obj.is_none() {
        return Ok(None);
    }
    let dict = obj.downcast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("an expansion index must be a mapping of verdict, kind, first, second")
    })?;
    let field = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        dict.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("expansion index is missing {key:?}")))
    };
    let verdict: String = field("verdict")?.extract()?;
    let kind: Option<String> = field("kind")?.extract()?;
    let first: Option<f64> = field("first")?.extract()?;
    let second: Option<f64> = field("second")?.extract()?;
    use empyrean::ExpansionIndex as E;
    if verdict != "formed" {
        if kind.is_some() || first.is_some() || second.is_some() {
            return Err(PyValueError::new_err(format!(
                "an expansion index with verdict {verdict:?} carries no value"
            )));
        }
        return Ok(Some(match verdict.as_str() {
            "no_curvature_propagated" => E::NoCurvaturePropagated,
            "curvature_not_retained" => E::CurvatureNotRetained,
            "assessment_failed" => E::AssessmentFailed,
            "position_block_not_positive_definite" => E::LinearBlockNotPositiveDefinite {
                position: true,
                velocity: false,
            },
            "velocity_block_not_positive_definite" => E::LinearBlockNotPositiveDefinite {
                position: false,
                velocity: true,
            },
            "both_blocks_not_positive_definite" => E::LinearBlockNotPositiveDefinite {
                position: true,
                velocity: true,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown expansion index verdict {other:?}"
                )));
            }
        }));
    }
    let (Some(kind), Some(first)) = (kind, first) else {
        return Err(PyValueError::new_err(
            "a formed expansion index must carry its kind and first value",
        ));
    };
    let two = |what: &str| -> PyResult<f64> {
        second.ok_or_else(|| {
            PyValueError::new_err(format!("a {what} expansion index needs its second value"))
        })
    };
    use empyrean::Nonlinearity as N;
    let n = match kind.as_str() {
        "state_expansion_whitened" => N::StateExpansionWhitened {
            position: first,
            velocity: two("state")?,
        },
        "target_plane_curvature" => N::TargetPlaneCurvature {
            xi: first,
            zeta: two("target-plane")?,
        },
        "sky_curvature" => N::SkyCurvature {
            lon: first,
            lat: two("sky")?,
        },
        "delay_doppler_curvature" => N::DelayDopplerCurvature {
            delay: first,
            doppler: two("delay-Doppler")?,
        },
        "periapsis_distance_curvature" => N::PeriapsisDistanceCurvature { value: first },
        "target_plane_entropy_gain" => N::TargetPlaneEntropyGain { value: first },
        "target_plane_curvature_summed" => N::TargetPlaneCurvatureSummed { value: first },
        "position_trace_growth" => N::PositionTraceGrowth { value: first },
        "event_time_expansion" => N::EventTimeExpansion { value: first },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown expansion index kind {other:?}"
            )));
        }
    };
    Ok(Some(E::Formed(n)))
}

/// Serialize a wrapper [`empyrean::PackedJoint`] into the flat dict the Python
/// `PackedJoint` consumes, the single covariance home, mirroring the C ABI's
/// `EmpyreanPackedJoint` field by field (layout bitsets, width, the packed
/// lower triangle, and the kind/quality/functional/provenance tags).
fn packed_joint_to_pydict<'py>(
    py: Python<'py>,
    joint: &empyrean::PackedJoint,
) -> PyResult<Bound<'py, PyDict>> {
    let (quality, cov_rank, cov_null_axes, cov_min_eig_corr) = joint_quality_to_wire(joint.quality);
    let dict = PyDict::new(py);
    dict.set_item("layout_present", joint.layout.present)?;
    dict.set_item("layout_considered", joint.layout.considered)?;
    dict.set_item("layout_marginalized", joint.layout.marginalized)?;
    dict.set_item("width", joint.width)?;
    dict.set_item("tri", PyArray1::from_slice(py, &joint.tri))?;
    dict.set_item("kind", covariance_kind_to_u8(joint.kind))?;
    dict.set_item("quality", quality)?;
    dict.set_item("cov_rank", cov_rank)?;
    dict.set_item("cov_null_axes", cov_null_axes)?;
    dict.set_item("cov_min_eig_corr", cov_min_eig_corr)?;
    dict.set_item("functional", joint_functional_to_u8(joint.functional))?;
    dict.set_item("provenance", joint_provenance_to_u8(joint.provenance))?;
    dict.set_item(
        "asserted_source",
        joint_asserted_source_to_u8(joint.asserted_source),
    )?;
    // The engine's index for this joint, or `None` where none is carried.
    match &joint.expansion_index {
        Some(i) => dict.set_item("expansion_index", expansion_index_to_pydict(py, i)?)?,
        None => dict.set_item("expansion_index", py.None())?,
    }
    Ok(dict)
}

/// Rebuild a wrapper [`empyrean::PackedJoint`] from the flat dict the Python
/// `PackedJoint` supplies, or `None` when the row carries no joint. Every
/// discriminant is decoded by name; an unknown value is refused, never
/// defaulted.
fn packed_joint_from_pyobj(obj: &Bound<'_, PyAny>) -> PyResult<empyrean::PackedJoint> {
    let dict = obj.downcast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(
            "a packed joint row must be a mapping of the EmpyreanPackedJoint fields",
        )
    })?;
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        dict.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("packed joint row is missing {key:?}")))
    };
    let quality = joint_quality_from_wire(
        get("quality")?.extract()?,
        get("cov_rank")?.extract()?,
        get("cov_null_axes")?.extract()?,
        get("cov_min_eig_corr")?.extract()?,
    )?;
    let provenance = joint_provenance_from_u8(get("provenance")?.extract()?)?;
    let asserted_source =
        joint_asserted_source_from_u8(get("asserted_source")?.extract()?, provenance)?;
    Ok(empyrean::PackedJoint {
        layout: empyrean::AxisLayout {
            present: get("layout_present")?.extract()?,
            considered: get("layout_considered")?.extract()?,
            marginalized: get("layout_marginalized")?.extract()?,
        },
        width: get("width")?.extract()?,
        tri: get("tri")?.extract()?,
        kind: covariance_kind_from_u8(get("kind")?.extract()?)?,
        quality,
        functional: joint_functional_from_u8(get("functional")?.extract()?)?,
        provenance,
        asserted_source,
        // Carried so a file writer records the row's own index; an input
        // prior ignores it (the engine stamps that index). A wire dict that
        // predates the key reads as no index.
        expansion_index: match dict.get_item("expansion_index")? {
            Some(v) => expansion_index_from_pyobj(&v)?,
            None => None,
        },
    })
}

/// Fill the opt-in provenance-tagged covariance arrays into `dict`,
/// aligned 1:1 with the flat orbit-major `states` (length `m`).
///
/// For each INPUT orbit it calls the wrapper accessor
/// [`empyrean::PropagationResult::covariance_series_cartesian`]; on `Ok`
/// the per-epoch entries are written at the orbit's own rows
/// `first_row + k`, the flat base taken from the orbit's `Delivered`
/// outcome, NOT a uniform `orbit_index * n_times` grid, which once a failed
/// or short earlier orbit shifts the blocks would write each later orbit's
/// tagged rows at the wrong offset (silently losing them past the end). A
/// failed orbit has no block and no series, so it is skipped and its epochs
/// keep `has_tagged=false` with zero-filled rows; so does a delivered orbit
/// carrying no covariance (the accessor errors).
///
/// All emitted arrays are length `m` (orbit-major) so the Python side
/// can lay them straight into a per-`(orbit, epoch)` table aligned with
/// the propagated states.
fn fill_tagged_covariance(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    prop_result: &empyrean::PropagationResult,
) -> PyResult<()> {
    let m = prop_result.states.len();

    // The matrix / kind / quality / solved-width columns are the DERIVED
    // views of the one packed joint (`covariance`), emitted alongside it for
    // the Python table's convenience; the joint is the authority.
    let mut matrix = Array3::<f64>::zeros((m, 6, 6));
    let mut state = Array2::<f64>::zeros((m, 6));
    let mut kind = Array1::<u8>::zeros(m);
    let mut mc_seed = Array1::<u64>::zeros(m);
    let mut has_mc_seed = Array1::<bool>::default(m);
    let mut mean_shift_prop = Array2::<f64>::zeros((m, 6));
    let mut has_mean_shift_prop = Array1::<bool>::default(m);
    let mut quality = Array1::<u8>::zeros(m);
    let mut quality_rank = Array1::<u8>::zeros(m);
    let mut quality_null_axes = Array1::<u32>::zeros(m);
    let mut quality_min_eig_corr = Array1::<f64>::from_elem(m, f64::NAN);
    let mut solved_width = Array1::<u32>::zeros(m);
    let mut origin = Array1::<i32>::zeros(m);
    let mut frame = Array1::<i32>::zeros(m);
    let mut has_tagged = Array1::<bool>::default(m);
    let mut joint = JointColumns::with_capacity(m);
    // Row-indexed rather than pushed in order: an orbit whose series is
    // unavailable is skipped below, so the flat index is not a running
    // counter here.
    let mut joint_rows: Vec<Option<empyrean::PackedJoint>> = vec![None; m];

    for orbit_index in 0..prop_result.num_orbits() {
        // The flat base of this orbit's delivered block, from its outcome. A
        // failed orbit has no block (and no series), so skip it.
        let first_row = match &prop_result.outcomes[orbit_index] {
            empyrean::OrbitOutcome::Delivered { first_row, .. } => *first_row,
            empyrean::OrbitOutcome::Failed { .. } => continue,
        };
        // An orbit with no covariance makes the accessor error; that's
        // expected, not fatal; leave its epochs flagged false.
        let series = match prop_result.covariance_series_cartesian(orbit_index) {
            Ok(s) => s,
            Err(_) => continue,
        };
        for (k, tagged) in series.iter().enumerate() {
            let i = first_row + k;
            if i >= m {
                break;
            }
            let m6 = tagged.matrix();
            for r in 0..6 {
                state[[i, r]] = tagged.state[r];
                for c in 0..6 {
                    matrix[[i, r, c]] = m6[r][c];
                }
            }
            kind[i] = covariance_kind_to_u8(tagged.kind());
            if let Some(seed) = tagged.mc_seed {
                mc_seed[i] = seed;
                has_mc_seed[i] = true;
            }
            if let Some(shift) = tagged.mean_shift_prop {
                has_mean_shift_prop[i] = true;
                for r in 0..6 {
                    mean_shift_prop[[i, r]] = shift[r];
                }
            }
            let (q, rank, null_axes, min_eig_corr) = joint_quality_to_wire(tagged.quality());
            quality[i] = q;
            quality_rank[i] = rank;
            quality_null_axes[i] = null_axes;
            quality_min_eig_corr[i] = min_eig_corr;
            solved_width[i] = tagged.solved_width() as u32;
            origin[i] = tagged.origin.naif_id();
            frame[i] = empyrean::frame_to_int(tagged.frame);
            has_tagged[i] = true;
            // The whole (6+P)-wide joint rides here; `matrix` above is just
            // its leading state block. Carried per (orbit, epoch), so the two
            // views always share provenance.
            joint_rows[i] = Some(tagged.joint.clone());
        }
    }
    // Rows the loop above never reached, an orbit with no covariance at
    // all, carry no joint either.
    for row in joint_rows {
        joint.push(row);
    }

    let tagged_dict = PyDict::new(py);
    tagged_dict.set_item("matrix", PyArray3::from_owned_array(py, matrix))?;
    tagged_dict.set_item("state", PyArray2::from_owned_array(py, state))?;
    tagged_dict.set_item("kind", PyArray1::from_owned_array(py, kind))?;
    tagged_dict.set_item("mc_seed", PyArray1::from_owned_array(py, mc_seed))?;
    tagged_dict.set_item("has_mc_seed", PyArray1::from_owned_array(py, has_mc_seed))?;
    tagged_dict.set_item(
        "mean_shift_prop",
        PyArray2::from_owned_array(py, mean_shift_prop),
    )?;
    tagged_dict.set_item(
        "has_mean_shift_prop",
        PyArray1::from_owned_array(py, has_mean_shift_prop),
    )?;
    tagged_dict.set_item("quality", PyArray1::from_owned_array(py, quality))?;
    tagged_dict.set_item("quality_rank", PyArray1::from_owned_array(py, quality_rank))?;
    tagged_dict.set_item(
        "quality_null_axes",
        PyArray1::from_owned_array(py, quality_null_axes),
    )?;
    tagged_dict.set_item(
        "quality_min_eig_corr",
        PyArray1::from_owned_array(py, quality_min_eig_corr),
    )?;
    tagged_dict.set_item("solved_width", PyArray1::from_owned_array(py, solved_width))?;
    tagged_dict.set_item("origin", PyArray1::from_owned_array(py, origin))?;
    tagged_dict.set_item("frame", PyArray1::from_owned_array(py, frame))?;
    tagged_dict.set_item("has_tagged", PyArray1::from_owned_array(py, has_tagged))?;
    // The one packed joint per row, the covariance authority. No key at all
    // when no row carried a joint.
    joint.set_on(py, &tagged_dict, "")?;

    dict.set_item("tagged_covariance", tagged_dict)?;
    Ok(())
}

/// The stable wire name of an AGM component's resolution status and its
/// side-value payload. The side value is `Some` only for
/// `SkyLinearizationRefused`, which carries the on-sky angular extent in
/// RADIANS that overflowed the flat-sky linearization bound. Every other
/// status carries `None`, never a fabricated zero. The name mirrors the wrapper's
/// [`empyrean::propagate::ComponentStatus`] variants so the Python
/// `ComponentStatus` decodes it by name at the other side of the wire.
fn component_status_to_wire(
    status: empyrean::propagate::ComponentStatus,
) -> (&'static str, Option<f64>) {
    use empyrean::propagate::ComponentStatus as S;
    match status {
        S::Resolved => ("Resolved", None),
        S::CurvedDiscRefused => ("CurvedDiscRefused", None),
        S::Unresolved => ("Unresolved", None),
        S::Failed => ("Failed", None),
        S::PeriapsisBelowSurface => ("PeriapsisBelowSurface", None),
        S::SkyLinearizationRefused { extent } => ("SkyLinearizationRefused", Some(extent)),
    }
}

/// Fill the retained AGM mixture components into `dict` as flat,
/// join-ready columns, one row per `(orbit, CA epoch, component)`.
///
/// Unlike the tagged covariance above, this costs no extra engine call:
/// the components are already on
/// [`empyrean::PropagationResult::mixtures`], copied out of the C ABI at
/// marshal time. It is therefore always on.
///
/// An orbit whose splitter never fired contributes **zero rows**, not a
/// placeholder row; an empty table is the honest answer, and a
/// zero-filled row would read as a one-component mixture of weight 0.
/// A `FIRST_ORDER` propagation therefore emits an empty table.
///
/// `caller_orbit_ids` are the ids the caller supplied. The chain's own
/// `orbit_id` comes from the C ABI, which fabricates a positional
/// `"orbit_N"` when the flat-array input path attached none, so the
/// caller's id is recovered by index here, exactly as the states loop
/// does, rather than exposing the fabricated one as a join key.
fn fill_mixtures(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    prop_result: &empyrean::PropagationResult,
    caller_orbit_ids: &[String],
) -> PyResult<()> {
    let n_rows: usize = prop_result
        .mixtures
        .iter()
        .map(|chain| chain.components.iter().map(|c| c.len()).sum::<usize>())
        .sum();

    let mut orbit_index = Array1::<u32>::zeros(n_rows);
    let mut orbit_id: Vec<String> = Vec::with_capacity(n_rows);
    let mut ca_epoch = Array1::<f64>::zeros(n_rows);
    let mut component_index = Array1::<u32>::zeros(n_rows);
    let mut weight = Array1::<f64>::zeros(n_rows);
    let mut mean = Array2::<f64>::zeros((n_rows, 6));
    // The component covariance is the one packed joint; the Python side
    // derives the flat 6×6 from its state block, so no flat matrix is emitted
    // here as a sibling. `status` / `rho` carry how each component resolved.
    let mut joint = JointColumns::with_capacity(n_rows);
    let mut status: Vec<String> = Vec::with_capacity(n_rows);
    let mut rho: Vec<Option<f64>> = Vec::with_capacity(n_rows);
    let mut frame = Array1::<i32>::zeros(n_rows);
    let mut origin = Array1::<i32>::zeros(n_rows);
    // The switch statistic, the validity index and the disc radius of each
    // component: a value with its kind or the named reason, `None` where the
    // engine formed none.
    let switch_index = PyList::empty(py);
    let validity_index = PyList::empty(py);
    let mut disc_radius_km: Vec<Option<f64>> = Vec::with_capacity(n_rows);

    let mut row = 0usize;
    for (oi, chain) in prop_result.mixtures.iter().enumerate() {
        for (k, comps) in chain.components.iter().enumerate() {
            // The chain's two vectors are built together by the
            // un-flattening, so `ca_epochs[k]` always exists, but read it
            // fallibly rather than indexing, so a future divergence
            // surfaces as an error instead of a panic. The wrapper carries
            // the CA epoch as an `Epoch` in the request scale (TDB on this
            // path, since `_propagate` is handed MJD TDB); read its TDB
            // value for the wire, which the Python layer re-expresses in
            // the caller's scale.
            let epoch = chain
                .ca_epochs
                .get(k)
                .ok_or_else(|| {
                    PyRuntimeError::new_err(format!(
                        "mixture chain {oi}: {} component groups but {} CA epochs",
                        chain.components.len(),
                        chain.ca_epochs.len()
                    ))
                })?
                .mjd_tdb()
                .map_err(to_pyerr)?;
            for (ci, comp) in comps.iter().enumerate() {
                orbit_index[row] = oi as u32;
                orbit_id.push(
                    caller_orbit_ids
                        .get(oi)
                        .cloned()
                        .unwrap_or_else(|| chain.orbit_id.clone()),
                );
                ca_epoch[row] = epoch;
                component_index[row] = ci as u32;
                weight[row] = comp.weight;
                for r in 0..6 {
                    mean[[row, r]] = comp.mean[r];
                }
                // The whole packed joint rides the covariance list; the flat
                // 6×6 is the Python side's derived state block, never a sibling.
                joint.push(comp.joint.clone());
                let (status_name, rho_value) = component_status_to_wire(comp.status);
                status.push(status_name.to_string());
                rho.push(rho_value);
                frame[row] = empyrean::frame_to_int(comp.frame);
                origin[row] = comp.origin.naif_id();
                match &comp.expansion_index {
                    Some(n) => switch_index.append(nonlinearity_to_pydict(py, n)?)?,
                    None => switch_index.append(py.None())?,
                }
                match &comp.validity_index {
                    Some(i) => validity_index.append(expansion_index_to_pydict(py, i)?)?,
                    None => validity_index.append(py.None())?,
                }
                disc_radius_km.push(comp.disc_radius_km);
                row += 1;
            }
        }
    }

    let mix = PyDict::new(py);
    mix.set_item(
        "mixture_orbit_index",
        PyArray1::from_owned_array(py, orbit_index),
    )?;
    mix.set_item("mixture_orbit_id", orbit_id)?;
    mix.set_item(
        "mixture_ca_epoch_mjd_tdb",
        PyArray1::from_owned_array(py, ca_epoch),
    )?;
    mix.set_item(
        "mixture_component_index",
        PyArray1::from_owned_array(py, component_index),
    )?;
    mix.set_item("mixture_weight", PyArray1::from_owned_array(py, weight))?;
    mix.set_item("mixture_mean", PyArray2::from_owned_array(py, mean))?;
    // One packed joint per component under `mixture_covariance` (the same
    // per-row list shape every other joint uses); the flat 6×6 is derived on
    // the Python side. Always set for a non-empty mixture, every component
    // carries a joint, and absent only when nothing split.
    joint.set_on(py, &mix, "mixture_")?;
    mix.set_item("mixture_status", status)?;
    mix.set_item("mixture_rho", rho)?;
    mix.set_item("mixture_frame", PyArray1::from_owned_array(py, frame))?;
    mix.set_item("mixture_origin", PyArray1::from_owned_array(py, origin))?;
    mix.set_item("mixture_expansion_index", switch_index)?;
    mix.set_item("mixture_validity_index", validity_index)?;
    mix.set_item("mixture_disc_radius_km", disc_radius_km)?;

    dict.set_item("mixtures", mix)?;
    Ok(())
}

// ══════════════════════════════════════════════════════════
//  _compute_impact_probabilities / _compute_b_planes
//
//  Multi-method IP and B-plane wrappers: one full propagation per
//  supplied UncertaintyMethod, results returned as flat numpy arrays
//  tagged with the method that produced each row. Mirrors
//  empyrean::Context::compute_impact_probabilities /
//  compute_b_planes (which mirrors empyrean_core::impact). Method
//  tags use the same integer encoding as `_propagate`'s
//  `uncertainty_method` argument: 0 = FirstOrder, 1 = SecondOrder,
//  2 = SigmaPoint, 3 = MonteCarlo, 4 = Auto, 5 = GaussianMixture.
//
//  Each tag is accompanied by the same flat per-variant parameter slots
//  `_propagate` takes, supplied as seven columns positionally aligned with
//  the tag column, and decoded per element through the shared
//  `build_uncertainty_method`. Every method therefore reaches the engine
//  with the parameters the caller asked for; the columns are required, not
//  optional, because an omittable parameter channel is a silent-default
//  channel.
// ══════════════════════════════════════════════════════════

/// Re-seat the caller's own `orbit_id` on a failure that names a batch
/// row, replacing the positional `orbit_N` the boundary substituted.
///
/// This layer marshals orbits without their ids; it hands the boundary
/// bare states and joins the caller's ids back on by position afterwards
/// ([`parse_fabricated_orbit_index`] is the other half of the same
/// convention). So a failure comes back naming `orbit_2` where the
/// caller's own batch calls that row `2024 YR4`, and an id a caller
/// cannot find in the batch it passed is worse than no id at all.
///
/// The index is the authoritative half and is left exactly as the
/// boundary reported it; the id is looked up from the caller's array and
/// replaced only when that lookup lands. A failure carrying no index
/// keeps whatever id it had.
///
/// Only the **attribute** is re-seated, not the rendered message: the
/// message came back from the boundary already formatted, so
/// `e.orbit_id` reads `"2024 YR4"` while `str(e)` still names the
/// positional id the boundary used. The attribute is the one to act on;
/// re-rendering the message would mean parsing and rewriting prose this
/// layer did not write.
fn with_caller_orbit_id(mut e: empyrean::Error, caller_orbit_ids: &[String]) -> empyrean::Error {
    if let Some(id) = e.orbit_index().and_then(|i| caller_orbit_ids.get(i)) {
        e.orbit_id = Some(id.clone());
    }
    e
}

/// The three lists of flat dicts `Auto`'s decisions come back as: decisions,
/// windows and row bases.
struct AutoLists<'py> {
    decisions: Bound<'py, PyList>,
    windows: Bound<'py, PyList>,
    row_bases: Bound<'py, PyList>,
}

impl<'py> AutoLists<'py> {
    fn new(py: Python<'py>) -> Self {
        Self {
            decisions: PyList::empty(py),
            windows: PyList::empty(py),
            row_bases: PyList::empty(py),
        }
    }

    fn into_dict(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("decisions", self.decisions)?;
        out.set_item("windows", self.windows)?;
        out.set_item("row_bases", self.row_bases)?;
        Ok(out)
    }

    /// The identity every record of one orbit carries: the orbit's id when the
    /// caller knows it here (else the Python layer sets it from the index),
    /// its input index and, in an impact or B-plane result, the method whose
    /// run made it.
    fn who(
        py: Python<'py>,
        orbit_id: Option<&str>,
        k: usize,
        method_tag: Option<i32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if let Some(id) = orbit_id {
            d.set_item("orbit_id", id)?;
        }
        d.set_item("orbit_index", k)?;
        if let Some(tag) = method_tag {
            d.set_item("method_tag", tag)?;
        }
        Ok(d)
    }

    /// One orbit's decision and its windows.
    fn push_decision(
        &self,
        py: Python<'py>,
        orbit_id: Option<&str>,
        k: usize,
        method_tag: Option<i32>,
        a: &empyrean::AutoDecision,
    ) -> PyResult<()> {
        let d = Self::who(py, orbit_id, k, method_tag)?;
        d.set_item("n_rows_condemned", a.n_rows_condemned)?;
        if let Some(g) = &a.gate {
            d.set_item("gate_threshold", g.threshold)?;
            if let Some(v) = g.max_ip_linear {
                d.set_item("gate_max_ip_linear", v)?;
            }
            d.set_item("gate_n_withheld_ip", g.n_withheld_ip)?;
            d.set_item("gate_opened", g.opened)?;
            let (pass2, reason) = match g.pass2 {
                empyrean::AutoPass2::NotRun => ("not_run", None),
                empyrean::AutoPass2::Windowed => ("windowed", None),
                empyrean::AutoPass2::WholeArc(r) => ("whole_arc", Some(r.name())),
            };
            d.set_item("pass2", pass2)?;
            if let Some(r) = reason {
                d.set_item("whole_arc_reason", r)?;
            }
        }
        if let Some(m) = &a.monte_carlo {
            d.set_item("mc_seed", m.seed)?;
            d.set_item("mc_n", m.n)?;
            d.set_item("mc_n_runs", m.n_runs)?;
            d.set_item("mc_member_flights", m.member_flights)?;
            d.set_item("mc_achieved", m.achieved)?;
            d.set_item("mc_tolerance", m.tolerance)?;
            d.set_item("mc_converged", m.converged)?;
            d.set_item("mc_legs", m.legs.name())?;
        }
        self.decisions.append(d)?;
        for (w_index, w) in a.windows.iter().enumerate() {
            let wd = Self::who(py, orbit_id, k, method_tag)?;
            wd.set_item("window_index", w_index)?;
            wd.set_item("body", w.body.to_string())?;
            wd.set_item("start_mjd_tdb", w.start.mjd_tdb().map_err(to_pyerr)?)?;
            wd.set_item("end_mjd_tdb", w.end.mjd_tdb().map_err(to_pyerr)?)?;
            if let Some(v) = w.max_ip_linear {
                wd.set_item("max_ip_linear", v)?;
            }
            if let Some(v) = w.kappa_d {
                wd.set_item("kappa_d", v)?;
            }
            wd.set_item("kappa_source", w.kappa_source.name())?;
            wd.set_item("resolved", w.resolved.name())?;
            wd.set_item("delivered", w.delivered.name())?;
            self.windows.append(wd)?;
        }
        Ok(())
    }

    /// One row's basis; `row_index` is its position in a propagation result's
    /// `states`, and `None` for an impact or B-plane result, which has none.
    fn push_row_basis(
        &self,
        py: Python<'py>,
        orbit_id: Option<&str>,
        k: usize,
        method_tag: Option<i32>,
        row_index: Option<usize>,
        b: &empyrean::AutoRowBasis,
    ) -> PyResult<()> {
        let rd = Self::who(py, orbit_id, k, method_tag)?;
        if let Some(i) = row_index {
            rd.set_item("row_index", i)?;
        }
        fill_auto_basis_dict(py, &rd, b)?;
        self.row_bases.append(rd)?;
        Ok(())
    }
}

/// What `Auto` chose, as three lists of flat dicts (decisions, windows and row
/// bases); empty lists when no orbit ran `Auto`. A field the engine did not
/// form is omitted (a null in the table).
fn auto_to_pydict<'py>(
    py: Python<'py>,
    prop_result: &empyrean::PropagationResult,
    orbit_ids: &[String],
    row_to_orbit: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let lists = AutoLists::new(py);
    let id_of = |k: usize| {
        orbit_ids
            .get(k)
            .cloned()
            .unwrap_or_else(|| format!("orbit_{k}"))
    };
    for (k, decision) in prop_result.auto_decisions.iter().enumerate() {
        let Some(a) = decision else { continue };
        lists.push_decision(py, Some(&id_of(k)), k, None, a)?;
    }
    for (row_index, state) in prop_result.states.iter().enumerate() {
        let Some(b) = &state.auto_basis else { continue };
        let k = row_to_orbit[row_index];
        lists.push_row_basis(py, Some(&id_of(k)), k, None, Some(row_index), b)?;
    }
    lists.into_dict(py)
}

/// What `Auto` chose in an impact or B-plane call, in the same three lists as
/// [`auto_to_pydict`], one record per input orbit of each `Auto` method with
/// that method's tag under `method_tag` and no `row_index`.
fn method_auto_to_pydict<'py>(
    py: Python<'py>,
    auto: &[empyrean::MethodAuto],
) -> PyResult<Bound<'py, PyDict>> {
    let lists = AutoLists::new(py);
    for m in auto {
        let tag = Some(uncertainty_method_tag(&m.method));
        for (k, decision) in m.decisions.iter().enumerate() {
            let Some(a) = decision else { continue };
            lists.push_decision(py, None, k, tag, a)?;
        }
        for (k, basis) in m.row_bases.iter().enumerate() {
            let Some(b) = basis else { continue };
            lists.push_row_basis(py, None, k, tag, None, b)?;
        }
    }
    lists.into_dict(py)
}

/// Parse an index out of the fabricated `"orbit_N"` strings that the
/// C ABI emits in event `orbit_id` fields (see
/// `empyrean-c/src/propagate.rs:512`). Returns `None` for anything
/// else so callers can fall back to the original string.
fn parse_fabricated_orbit_index(orbit_id: &str) -> Option<usize> {
    orbit_id.strip_prefix("orbit_").and_then(|s| s.parse().ok())
}

/// Build a `Vec<empyrean::Orbit>` from the same flat-arrays input
/// shape `_propagate` already accepts. Factored out so the IP /
/// B-plane wrappers don't duplicate ~50 lines of orbit assembly.
/// Single construction chokepoint for every wrapper [`empyrean::Orbit`] the
/// Python extension marshals from arrays/dicts. The body ends in an
/// exhaustive `Orbit { .. }` literal with NO `..` rest pattern, so adding a
/// field to the wrapper `Orbit` becomes a compile error here, at the marshal
/// boundary, instead of a silent per-field drop, the failure class where a
/// newly added field never reaches the engine and nothing says so. Every orbit builder routes its final construction through this fn;
/// each keeps its own array-extraction logic and passes the per-orbit values.
/// Optional inputs carry the wrapper's own "absent" convention (g(r) → the
/// all-zero inverse-square sentinel, photometry → magnitude disabled).
#[allow(clippy::too_many_arguments)]
fn assemble_orbit(
    orbit_id: Option<String>,
    object_id: Option<String>,
    state: empyrean::CoordinateState,
    a1: f64,
    a2: f64,
    a3: f64,
    g_function: Option<(f64, f64, f64, f64, f64)>,
    non_grav_dt: Option<f64>,
    // `(phase function, H, slope1, slope2, optional 3×3 covariance over
    // those three parameters)`. The covariance is a separate `Option`
    // inside the tuple because most orbits carry photometry without one.
    photometry: Option<(
        empyrean::PhaseFunction,
        f64,
        f64,
        f64,
        Option<[[f64; 3]; 3]>,
    )>,
    thrust: Option<empyrean::ThrustParams>,
    // SRP force slot: `(amrat, cr)`. `None` = no SRP (the explicit
    // `has_srp` switch was 0). The AMRAT prior now rides the orbit's
    // packed joint, not this slot.
    srp: Option<(f64, f64)>,
    // The orbit's covariance over the state and solved parameters, as one
    // packed joint, the single covariance home. `None` for every path that
    // builds an orbit from flat arrays with no joint, `Some` where a caller
    // supplied or a fit returned one.
    covariance: Option<empyrean::PackedJoint>,
) -> empyrean::Orbit {
    // Absent g(r) → the all-zero (alpha, r0, m, n, k) inverse-square sentinel
    // `Orbit::new` uses; the C ABI reads all-zeros as "inverse-square".
    let (ng_alpha, ng_r0, ng_m, ng_n, ng_k) = g_function.unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0));
    // Absent photometry → the `Orbit::new` defaults (mag computation disabled).
    let (phot_system, h_mag, slope1, slope2, phot_covariance) = match photometry {
        Some((pf, h, s1, s2, cov)) => (Some(pf), h, s1, s2, cov),
        None => (None, f64::NAN, 0.0, 0.0, None),
    };
    let orbit = empyrean::Orbit {
        orbit_id,
        object_id,
        state,
        a1,
        a2,
        a3,
        ng_alpha,
        ng_r0,
        ng_m,
        ng_n,
        ng_k,
        non_grav_dt,
        phot_system,
        h_mag,
        slope1,
        slope2,
        phot_covariance,
        thrust,
        srp: None,
        // The chokepoint's whole purpose: this literal has no `..` rest
        // pattern, so a field added to the wrapper `Orbit` is a compile
        // error HERE, at the marshal boundary, rather than a silent
        // per-field drop. The joint is threaded from the caller in the
        // dict path; the array path builds orbits from flat columns and
        // carries none.
        covariance,
    };
    // Attach the SRP slot through the public builder so `has_srp` (the
    // explicit switch) is set exactly as the wrapper / C ABI expect; field
    // validation (amrat/cr > 0) surfaces loudly at the C ABI. `None` leaves
    // the orbit SRP-free. The AMRAT prior rides the packed joint.
    match srp {
        Some((amrat, cr)) => orbit.with_srp(amrat, cr),
        None => orbit,
    }
}

/// Build orbit `i`'s SRP force slot from the marshaled arrays, or `None` when
/// no arrays were passed or the row's explicit `has_srp` switch is 0; SRP is
/// never value-inferred, the switch is the sole trigger. The AMRAT prior rides
/// the orbit's packed joint, not this slot. `amrat` / `cr` validation (finite,
/// > 0) is enforced at the C ABI and surfaces loudly through the FFI.
fn srp_at(
    has_srp: Option<&numpy::ndarray::Array1<u8>>,
    srp_amrat: Option<&numpy::ndarray::Array1<f64>>,
    srp_cr: Option<&numpy::ndarray::Array1<f64>>,
    i: usize,
) -> Option<(f64, f64)> {
    if has_srp?[i] == 0 {
        return None;
    }
    let amrat = srp_amrat.map(|a| a[i]).unwrap_or(0.0);
    let cr = srp_cr.map(|a| a[i]).unwrap_or(0.0);
    Some((amrat, cr))
}

/// Copy orbit `i`'s 3×3 parameter covariance out of the marshaled
/// `(has, cov)` arrays, honoring the per-row presence mask. `None` when the
/// caller passed no arrays or the row's mask is false; the same nullable
/// `(n,) bool` + `(n,3,3) f64` shape the OD output path uses.
///
/// Shared by the non-grav (A1, A2, A3) and photometric
/// (H, slope1, slope2) covariance channels: the marshal is identical and
/// only the parameter labels differ.
fn covariance_3x3_at(
    has: Option<&numpy::ndarray::Array1<bool>>,
    cov: Option<&numpy::ndarray::Array3<f64>>,
    i: usize,
) -> Option<[[f64; 3]; 3]> {
    let (has, cov) = (has?, cov?);
    if !has[i] {
        return None;
    }
    let mut m = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = cov[[i, r, c]];
        }
    }
    Some(m)
}

/// Build one orbit's photometry tuple from the batch dict's string
/// phase-function tag plus its parameter slots and optional 3×3.
///
/// `None` tag or a non-finite H is "no photometry"; the same absence
/// convention the flat-array paths use. An unrecognized tag is a typed
/// error rather than a silent downgrade to no photometry: the tag is
/// written by this crate's own marshal, so a name this reader cannot
/// resolve means the two sides disagree.
fn phot_at(
    system: Option<&str>,
    h: f64,
    slope1: f64,
    slope2: f64,
    covariance: Option<[[f64; 3]; 3]>,
) -> PyResult<
    Option<(
        empyrean::PhaseFunction,
        f64,
        f64,
        f64,
        Option<[[f64; 3]; 3]>,
    )>,
> {
    let Some(tag) = system else {
        return Ok(None);
    };
    if !h.is_finite() {
        return Ok(None);
    }
    let pf = match tag.to_ascii_uppercase().as_str() {
        "HG" => empyrean::PhaseFunction::HG,
        "HG1G2" => empyrean::PhaseFunction::HG1G2,
        "HG12" => empyrean::PhaseFunction::HG12,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown phase function '{other}' (expected HG, HG1G2 or HG12)"
            )));
        }
    };
    Ok(Some((pf, h, slope1, slope2, covariance)))
}

// ══════════════════════════════════════════════════════════
//  The joint covariance across the Python boundary
// ══════════════════════════════════════════════════════════
//
// One wire shape, both directions, named after the columns it feeds:
// six parallel per-row lists that transcribe onto
// `NonGravParams.non_grav_cross` and the five `WideCross` columns with
// no re-derivation on either side.
//
// Absence is a `None` ROW, never a zero row. A zero entry is a supplied
// zero correlation the engine runs its definiteness gate on, so
// zero-filling an absent row would turn "this orbit has no cross terms"
// into "this orbit asserts uncorrelated", which is a different and
// stronger claim.

/// The joint's off-diagonal terms as the Python channel supplies them,
/// on the way IN to the engine.
///
/// Each list is `None` when the caller passed no such column at all, and
/// carries `None` on a row with no entries. Lengths are checked against
/// the orbit count before any row is read, so a truncated list is a
/// refusal rather than a silently short-fed batch.
#[derive(Default)]
struct JointRows {
    /// One optional packed joint per orbit. `None` (the whole option) when
    /// the caller supplied no `covariance` column at all; a `None` row is an
    /// orbit with no covariance.
    rows: Option<Vec<Option<empyrean::PackedJoint>>>,
}

impl JointRows {
    /// Refuse a supplied list whose length is not the orbit count.
    ///
    /// The list is positional against the orbit batch, so a short list would
    /// attach one orbit's covariance to another: every number finite, every
    /// gate passed, and the covariance on the wrong object.
    fn validate_lengths(&self, n: usize) -> PyResult<()> {
        if let Some(rows) = self.rows.as_ref()
            && rows.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "covariance has {} entries but the batch has {n} orbit(s); the \
                 list is positional against the orbit batch, so a length \
                 mismatch would attach one orbit's covariance to another",
                rows.len()
            )));
        }
        Ok(())
    }

    /// Row `i`'s packed joint, or `None` when the row carries none.
    fn joint_at(&self, i: usize) -> Option<empyrean::PackedJoint> {
        self.rows.as_ref().and_then(|rows| rows[i].clone())
    }
}

/// The joint's off-diagonal terms on the way OUT, accumulated row by row
/// into the same six parallel lists [`JointRows`] reads.
///
/// A row the engine produced no joint for pushes `None` on every list,
/// the null that says "this row has no cross terms", as distinct from a
/// row of zeros.
struct JointColumns {
    /// One optional packed joint per orbit-major row.
    rows: Vec<Option<empyrean::PackedJoint>>,
    /// Whether any row carried a joint. Drives whether the key is set at
    /// all, so a batch with no joint costs the Python side nothing.
    any: bool,
}

impl JointColumns {
    fn with_capacity(n: usize) -> Self {
        Self {
            rows: Vec::with_capacity(n),
            any: false,
        }
    }

    fn push(&mut self, joint: Option<empyrean::PackedJoint>) {
        if joint.is_some() {
            self.any = true;
        }
        self.rows.push(joint);
    }

    /// Write the per-row packed-joint list into `dict` under `prefix`, or
    /// write nothing when no row carried a joint. A row the engine produced
    /// no joint for is a Python `None`, never a zero-filled joint.
    fn set_on(self, py: Python<'_>, dict: &Bound<'_, PyDict>, prefix: &str) -> PyResult<()> {
        if !self.any {
            return Ok(());
        }
        let list = PyList::empty(py);
        for row in &self.rows {
            match row {
                Some(j) => list.append(packed_joint_to_pydict(py, j)?)?,
                None => list.append(py.None())?,
            }
        }
        dict.set_item(format!("{prefix}covariance"), list)?;
        Ok(())
    }
}

/// Parse a per-orbit-row packed-joint list (the `covariance` wire column) into
/// [`JointRows`]. `None` is a batch that carried no joint at all; a `None` row
/// is an orbit with no covariance. Shared by the loose-array entry points and
/// the dict entry points so the two read one wire the same way.
fn joint_rows_from_list(covariance: Option<Vec<Option<Bound<'_, PyAny>>>>) -> PyResult<JointRows> {
    match covariance {
        Some(raw) => {
            let mut rows = Vec::with_capacity(raw.len());
            for row in raw {
                rows.push(match row {
                    Some(r) => Some(packed_joint_from_pyobj(&r)?),
                    None => None,
                });
            }
            Ok(JointRows { rows: Some(rows) })
        }
        None => Ok(JointRows::default()),
    }
}

/// Read the per-row packed joints out of an orbit dict, for the entry points
/// that take a whole orbit table as one dict rather than as loose arrays.
fn joint_rows_from_dict(orbit_dict: &Bound<'_, PyDict>) -> PyResult<JointRows> {
    // A `covariance` key that is absent OR present-but-`None` both mean "this
    // batch carries no joint"; the Python side spells a no-joint batch as an
    // explicit `None` value, while the extension's own writer omits the key, so
    // read both the same way rather than extracting `None` into a `Vec`.
    let covariance = match orbit_dict.get_item("covariance")? {
        Some(o) if !o.is_none() => Some(o.extract()?),
        _ => None,
    };
    joint_rows_from_list(covariance)
}

fn build_orbits_from_arrays(
    epochs: &numpy::ndarray::Array1<f64>,
    elements: &numpy::ndarray::Array2<f64>,
    covariances: &numpy::ndarray::Array3<f64>,
    has_covariance: &numpy::ndarray::Array1<bool>,
    representations: &numpy::ndarray::Array1<i32>,
    frames: &numpy::ndarray::Array1<i32>,
    origins: &numpy::ndarray::Array1<i32>,
    a1s: &numpy::ndarray::Array1<f64>,
    a2s: &numpy::ndarray::Array1<f64>,
    a3s: &numpy::ndarray::Array1<f64>,
    ng_alphas: Option<&numpy::ndarray::Array1<f64>>,
    ng_r0s: Option<&numpy::ndarray::Array1<f64>>,
    ng_ms: Option<&numpy::ndarray::Array1<f64>>,
    ng_ns: Option<&numpy::ndarray::Array1<f64>>,
    ng_ks: Option<&numpy::ndarray::Array1<f64>>,
    non_grav_dts: Option<&numpy::ndarray::Array1<f64>>,
    has_srp: Option<&numpy::ndarray::Array1<u8>>,
    srp_amrat: Option<&numpy::ndarray::Array1<f64>>,
    srp_cr: Option<&numpy::ndarray::Array1<f64>>,
    // The per-orbit packed joints, when the caller's orbits carry them.
    // Default (no `covariance` column) for a batch that carries none. The
    // prior covariance (state 6×6, Marsden 3×3, DT / AMRAT variances, and
    // the state↔parameter border) all ride this one joint now.
    joint: &JointRows,
) -> PyResult<Vec<empyrean::Orbit>> {
    let n = epochs.len();
    joint.validate_lengths(n)?;
    let mut orbits: Vec<empyrean::Orbit> = Vec::with_capacity(n);
    for i in 0..n {
        let mut elems = [0.0f64; 6];
        for j in 0..6 {
            elems[j] = elements[[i, j]];
        }
        let covariance = if has_covariance[i] {
            let mut cov = [[0.0f64; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    cov[r][c] = covariances[[i, r, c]];
                }
            }
            Some(cov)
        } else {
            None
        };
        let state = empyrean::CoordinateState {
            epoch: empyrean::Epoch::from_mjd_tdb(epochs[i]),
            elements: elems,
            covariance,
            representation: empyrean::int_to_rep(representations[i]).map_err(to_pyerr)?,
            frame: empyrean::int_to_frame(frames[i]).map_err(to_pyerr)?,
            origin: origin_from_naif(origins[i])?,
        };
        let g_function = match (ng_alphas, ng_r0s, ng_ms, ng_ns, ng_ks) {
            (Some(a), Some(r), Some(m), Some(n_), Some(k)) => Some((a[i], r[i], m[i], n_[i], k[i])),
            _ => None,
        };
        let non_grav_dt = non_grav_dts.and_then(|dts| dts[i].is_finite().then_some(dts[i]));
        let srp = srp_at(has_srp, srp_amrat, srp_cr, i);
        // The prior covariance (state 6×6, Marsden 3×3, DT / AMRAT variances,
        // state↔parameter border) now rides the one packed joint per row.
        orbits.push(assemble_orbit(
            None,
            None,
            state,
            a1s[i],
            a2s[i],
            a3s[i],
            g_function,
            non_grav_dt,
            None,
            None,
            srp,
            joint.joint_at(i),
        ));
    }
    Ok(orbits)
}

/// Assert that a per-method parameter column is positionally aligned with the
/// method-tag column.
///
/// The columns are consumed by index, never by `zip`: a `zip` over a short
/// column would silently truncate the method list (dropping requested methods)
/// and a long one would silently ignore the tail. A mismatch is a typed
/// `ValueError` naming the offending column and both lengths.
fn check_method_column_len(name: &str, len: usize, n_tags: usize) -> PyResult<()> {
    if len != n_tags {
        return Err(PyValueError::new_err(format!(
            "{name} must be positionally aligned with method_tags: got {len} \
             entries for {n_tags} method tags"
        )));
    }
    Ok(())
}

/// Decode the flat method columns into wrapper [`empyrean::UncertaintyMethod`]s.
///
/// One entry per requested method, built from that method's own parameter
/// slots so a `SigmaPoint` / `MonteCarlo` / `GaussianMixture` / `Auto` spec
/// reaches the engine with the parameters the caller supplied rather than
/// engine defaults.
/// Decoding delegates to [`build_uncertainty_method`], the single tag decoder
/// shared with `_propagate`, one decoder, one error message, no drift.
#[allow(clippy::too_many_arguments)]
fn methods_from_flat(
    tags: &[i32],
    mc_n_samples: &[usize],
    mc_seed: &[Option<u64>],
    gm_threshold: &[f64],
    gm_max_depth: &[usize],
    gm_components_per_split: &[usize],
) -> PyResult<Vec<empyrean::UncertaintyMethod>> {
    let n = tags.len();
    check_method_column_len("method_mc_n_samples", mc_n_samples.len(), n)?;
    check_method_column_len("method_mc_seed", mc_seed.len(), n)?;
    check_method_column_len("method_gm_threshold", gm_threshold.len(), n)?;
    check_method_column_len("method_gm_max_depth", gm_max_depth.len(), n)?;
    check_method_column_len(
        "method_gm_components_per_split",
        gm_components_per_split.len(),
        n,
    )?;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(build_uncertainty_method(
            tags[i],
            mc_n_samples[i],
            mc_seed[i],
            gm_threshold[i],
            gm_max_depth[i],
            gm_components_per_split[i],
        )?);
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    epochs, elements, covariances, has_covariance, representations, frames, origins,
    end_mjd_tdb,
    a1s, a2s, a3s,
    method_tags,
    method_mc_n_samples,
    method_mc_seed,
    method_gm_threshold,
    method_gm_max_depth,
    method_gm_components_per_split,
    body_filter_naif=None,
    ng_alphas=None, ng_r0s=None, ng_ms=None, ng_ns=None, ng_ks=None,
    non_grav_dts=None,
    has_srp=None,
    srp_amrat=None,
    srp_cr=None,
    covariance=None,
))]
#[allow(clippy::too_many_arguments)]
fn _compute_impact_probabilities<'py>(
    py: Python<'py>,
    epochs: PyReadonlyArray1<'py, f64>,
    elements: PyReadonlyArray2<'py, f64>,
    covariances: PyReadonlyArray3<'py, f64>,
    has_covariance: PyReadonlyArray1<'py, bool>,
    representations: PyReadonlyArray1<'py, i32>,
    frames: PyReadonlyArray1<'py, i32>,
    origins: PyReadonlyArray1<'py, i32>,
    end_mjd_tdb: f64,
    a1s: PyReadonlyArray1<'py, f64>,
    a2s: PyReadonlyArray1<'py, f64>,
    a3s: PyReadonlyArray1<'py, f64>,
    method_tags: Vec<i32>,
    // Per-method uncertainty parameters, seven columns positionally aligned
    // with `method_tags`. Required (not `Option`): an omittable parameter
    // channel is a silent-default channel, and these are exactly what makes a
    // `MonteCarlo(n_samples=...)` / `GaussianMixture(threshold=...)` /
    // non-default `SigmaPoint(...)` spec reach the engine as written.
    method_mc_n_samples: Vec<usize>,
    method_mc_seed: Vec<Option<u64>>,
    method_gm_threshold: Vec<f64>,
    method_gm_max_depth: Vec<usize>,
    method_gm_components_per_split: Vec<usize>,
    body_filter_naif: Option<Vec<i32>>,
    ng_alphas: Option<PyReadonlyArray1<'py, f64>>,
    ng_r0s: Option<PyReadonlyArray1<'py, f64>>,
    ng_ms: Option<PyReadonlyArray1<'py, f64>>,
    ng_ns: Option<PyReadonlyArray1<'py, f64>>,
    ng_ks: Option<PyReadonlyArray1<'py, f64>>,
    non_grav_dts: Option<PyReadonlyArray1<'py, f64>>,
    // SRP force slot (explicit `has_srp` switch + amrat/cr), parallel
    // per-orbit arrays. SRP is never value-inferred: a row is applied only
    // where `has_srp == 1`. The AMRAT prior rides the packed joint.
    has_srp: Option<PyReadonlyArray1<'py, u8>>,
    srp_amrat: Option<PyReadonlyArray1<'py, f64>>,
    srp_cr: Option<PyReadonlyArray1<'py, f64>>,
    // The per-orbit packed joints: one optional mapping of the
    // `EmpyreanPackedJoint` fields per orbit (or `None`). The whole prior
    // covariance (state 6×6, Marsden 3×3, DT / AMRAT variances, and the
    // state↔parameter border) rides this one joint.
    covariance: Option<Vec<Option<Bound<'py, PyAny>>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;

    let orbits = build_orbits_from_arrays(
        &epochs.as_array().to_owned(),
        &elements.as_array().to_owned(),
        &covariances.as_array().to_owned(),
        &has_covariance.as_array().to_owned(),
        &representations.as_array().to_owned(),
        &frames.as_array().to_owned(),
        &origins.as_array().to_owned(),
        &a1s.as_array().to_owned(),
        &a2s.as_array().to_owned(),
        &a3s.as_array().to_owned(),
        ng_alphas.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_r0s.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_ms.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_ns.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_ks.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        non_grav_dts
            .as_ref()
            .map(|a| a.as_array().to_owned())
            .as_ref(),
        has_srp.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        srp_amrat.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        srp_cr.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        &joint_rows_from_list(covariance)?,
    )?;
    let methods = methods_from_flat(
        &method_tags,
        &method_mc_n_samples,
        &method_mc_seed,
        &method_gm_threshold,
        &method_gm_max_depth,
        &method_gm_components_per_split,
    )?;
    let filter: Vec<empyrean::Origin> = body_filter_naif
        .unwrap_or_default()
        .into_iter()
        .map(origin_from_naif)
        .collect::<PyResult<_>>()?;

    let end_epoch = empyrean::Epoch::from_mjd_tdb(end_mjd_tdb);
    let records = py
        .detach(|| ctx.compute_impact_probabilities(&orbits, end_epoch, &methods, &filter))
        .map_err(err_to_pyerr)?;

    let n = records.len();
    let mut out_method = Array1::<i32>::zeros(n);
    let mut out_orbit_id: Vec<String> = Vec::with_capacity(n);
    let mut out_object_id: Vec<String> = Vec::with_capacity(n);
    let mut out_body: Vec<String> = Vec::with_capacity(n);
    let mut out_body_naif = Array1::<i32>::zeros(n);
    let mut out_epoch = Array1::<f64>::zeros(n);
    let mut out_miss_au = Array1::<f64>::zeros(n);
    let mut out_miss_km = Array1::<f64>::zeros(n);
    let mut out_eff_radius_au = Array1::<f64>::zeros(n);
    let mut out_eff_radius_km = Array1::<f64>::zeros(n);
    let mut out_sigma_au = Array1::<f64>::zeros(n);
    let mut out_sigma_km = Array1::<f64>::zeros(n);
    let mut out_ip_linear = Array1::<f64>::zeros(n);
    let mut out_v_rel = Array1::<f64>::zeros(n);
    let mut out_ip_second = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_nonlin = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_ip_agm = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_ip_mc = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_ip_sigma_point = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_mc_n = Array1::<u64>::zeros(n);
    let mut out_mc_imp = Array1::<u64>::zeros(n);
    let mut out_impact_lat = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_impact_lon = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_impact_alt = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_mc_lo = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_mc_hi = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_mean_d2 = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_sigma_d2 = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_skew = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_gradient = Array2::<f64>::zeros((n, 6));
    let mut out_hessian = Array3::<f64>::from_elem((n, 6, 6), f64::NAN);
    let mut out_agm_n = Array1::<u64>::zeros(n);
    for (i, r) in records.iter().enumerate() {
        out_method[i] = match &r.method {
            empyrean::UncertaintyMethod::FirstOrder => 0,
            empyrean::UncertaintyMethod::SecondOrder => 1,
            empyrean::UncertaintyMethod::SigmaPoint => 2,
            empyrean::UncertaintyMethod::MonteCarlo { .. } => 3,
            empyrean::UncertaintyMethod::Auto => 4,
            empyrean::UncertaintyMethod::Mixture { .. } => 5,
        };
        out_orbit_id.push(r.orbit_id.clone());
        out_object_id.push(r.object_id.clone());
        // The wrapper now carries `body: Origin`; emit the canonical
        // string and its NAIF id so existing Python schemas keep
        // round-tripping until they migrate to the typed Origin.
        out_body.push(r.body.to_string());
        out_body_naif[i] = r.body.naif_id();
        out_epoch[i] = r.epoch.mjd_tdb().map_err(to_pyerr)?;
        out_miss_au[i] = r.miss_distance_au;
        out_miss_km[i] = r.miss_distance_km;
        out_eff_radius_au[i] = r.effective_radius_au;
        out_eff_radius_km[i] = r.effective_radius_km;
        out_sigma_au[i] = r.sigma_distance_au;
        out_sigma_km[i] = r.sigma_distance_km;
        out_ip_linear[i] = r.ip_linear;
        out_v_rel[i] = r.relative_velocity_au_day;
        out_ip_second[i] = r.ip_second_order;
        out_nonlin[i] = r.nonlinearity;
        out_ip_agm[i] = r.ip_agm;
        out_ip_mc[i] = r.ip_mc;
        out_mc_n[i] = r.mc_n_samples;
        out_mc_imp[i] = r.mc_n_impacts;
        out_impact_lat[i] = r.impact_latitude_deg;
        out_impact_lon[i] = r.impact_longitude_deg;
        out_impact_alt[i] = r.impact_altitude_km;
        out_mc_lo[i] = r.mc_interval_lo;
        out_mc_hi[i] = r.mc_interval_hi;
        out_mean_d2[i] = r.mean_distance_second_order_au;
        out_sigma_d2[i] = r.sigma_distance_second_order_au;
        out_skew[i] = r.skewness;
        for j in 0..6 {
            out_gradient[[i, j]] = r.gradient[j];
            for k in 0..6 {
                out_hessian[[i, j, k]] = r.distance_hessian[j][k];
            }
        }
        out_agm_n[i] = r.agm_components;
        out_ip_sigma_point[i] = r.ip_sigma_point;
    }

    let dict = PyDict::new(py);
    dict.set_item("method_tag", out_method.into_pyarray(py))?;
    dict.set_item("orbit_id", out_orbit_id)?;
    dict.set_item("object_id", out_object_id)?;
    dict.set_item("body", out_body)?;
    dict.set_item("body_naif_id", out_body_naif.into_pyarray(py))?;
    dict.set_item("epoch_mjd_tdb", out_epoch.into_pyarray(py))?;
    dict.set_item("miss_distance_au", out_miss_au.into_pyarray(py))?;
    dict.set_item("miss_distance_km", out_miss_km.into_pyarray(py))?;
    dict.set_item("effective_radius_au", out_eff_radius_au.into_pyarray(py))?;
    dict.set_item("effective_radius_km", out_eff_radius_km.into_pyarray(py))?;
    dict.set_item("sigma_distance_au", out_sigma_au.into_pyarray(py))?;
    dict.set_item("sigma_distance_km", out_sigma_km.into_pyarray(py))?;
    dict.set_item(
        "warnings",
        method_warnings_to_pylist(py, &records.warnings)?,
    )?;
    dict.set_item("auto", method_auto_to_pydict(py, &records.auto)?)?;
    dict.set_item("ip_linear", out_ip_linear.into_pyarray(py))?;
    dict.set_item("relative_velocity_au_day", out_v_rel.into_pyarray(py))?;
    dict.set_item("ip_second_order", out_ip_second.into_pyarray(py))?;
    dict.set_item("nonlinearity", out_nonlin.into_pyarray(py))?;
    dict.set_item("ip_agm", out_ip_agm.into_pyarray(py))?;
    dict.set_item("ip_mc", out_ip_mc.into_pyarray(py))?;
    dict.set_item("mc_n_samples", out_mc_n.into_pyarray(py))?;
    dict.set_item("mc_n_impacts", out_mc_imp.into_pyarray(py))?;
    dict.set_item("impact_latitude_deg", out_impact_lat.into_pyarray(py))?;
    dict.set_item("impact_longitude_deg", out_impact_lon.into_pyarray(py))?;
    dict.set_item("impact_altitude_km", out_impact_alt.into_pyarray(py))?;
    dict.set_item("mc_interval_lo", out_mc_lo.into_pyarray(py))?;
    dict.set_item("mc_interval_hi", out_mc_hi.into_pyarray(py))?;
    dict.set_item(
        "mean_distance_second_order_au",
        out_mean_d2.into_pyarray(py),
    )?;
    dict.set_item(
        "sigma_distance_second_order_au",
        out_sigma_d2.into_pyarray(py),
    )?;
    dict.set_item("skewness", out_skew.into_pyarray(py))?;
    dict.set_item("gradient", PyArray2::from_owned_array(py, out_gradient))?;
    dict.set_item(
        "distance_hessian",
        PyArray3::from_owned_array(py, out_hessian),
    )?;
    dict.set_item("agm_components", out_agm_n.into_pyarray(py))?;
    dict.set_item("ip_sigma_point", out_ip_sigma_point.into_pyarray(py))?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (
    epochs, elements, covariances, has_covariance, representations, frames, origins,
    end_mjd_tdb,
    a1s, a2s, a3s,
    method_tags,
    method_mc_n_samples,
    method_mc_seed,
    method_gm_threshold,
    method_gm_max_depth,
    method_gm_components_per_split,
    body_filter_naif=None,
    ng_alphas=None, ng_r0s=None, ng_ms=None, ng_ns=None, ng_ks=None,
    non_grav_dts=None,
    has_srp=None,
    srp_amrat=None,
    srp_cr=None,
    covariance=None,
))]
#[allow(clippy::too_many_arguments)]
fn _compute_b_planes<'py>(
    py: Python<'py>,
    epochs: PyReadonlyArray1<'py, f64>,
    elements: PyReadonlyArray2<'py, f64>,
    covariances: PyReadonlyArray3<'py, f64>,
    has_covariance: PyReadonlyArray1<'py, bool>,
    representations: PyReadonlyArray1<'py, i32>,
    frames: PyReadonlyArray1<'py, i32>,
    origins: PyReadonlyArray1<'py, i32>,
    end_mjd_tdb: f64,
    a1s: PyReadonlyArray1<'py, f64>,
    a2s: PyReadonlyArray1<'py, f64>,
    a3s: PyReadonlyArray1<'py, f64>,
    method_tags: Vec<i32>,
    // Per-method uncertainty parameters, seven columns positionally aligned
    // with `method_tags`. Required (not `Option`): an omittable parameter
    // channel is a silent-default channel, and these are exactly what makes a
    // `MonteCarlo(n_samples=...)` / `GaussianMixture(threshold=...)` /
    // non-default `SigmaPoint(...)` spec reach the engine as written.
    method_mc_n_samples: Vec<usize>,
    method_mc_seed: Vec<Option<u64>>,
    method_gm_threshold: Vec<f64>,
    method_gm_max_depth: Vec<usize>,
    method_gm_components_per_split: Vec<usize>,
    body_filter_naif: Option<Vec<i32>>,
    ng_alphas: Option<PyReadonlyArray1<'py, f64>>,
    ng_r0s: Option<PyReadonlyArray1<'py, f64>>,
    ng_ms: Option<PyReadonlyArray1<'py, f64>>,
    ng_ns: Option<PyReadonlyArray1<'py, f64>>,
    ng_ks: Option<PyReadonlyArray1<'py, f64>>,
    non_grav_dts: Option<PyReadonlyArray1<'py, f64>>,
    // SRP force slot (explicit `has_srp` switch + amrat/cr), parallel
    // per-orbit arrays. SRP is never value-inferred: a row is applied only
    // where `has_srp == 1`. The AMRAT prior rides the packed joint.
    has_srp: Option<PyReadonlyArray1<'py, u8>>,
    srp_amrat: Option<PyReadonlyArray1<'py, f64>>,
    srp_cr: Option<PyReadonlyArray1<'py, f64>>,
    // The per-orbit packed joints: one optional mapping of the
    // `EmpyreanPackedJoint` fields per orbit (or `None`). The whole prior
    // covariance (state 6×6, Marsden 3×3, DT / AMRAT variances, and the
    // state↔parameter border) rides this one joint.
    covariance: Option<Vec<Option<Bound<'py, PyAny>>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;

    let orbits = build_orbits_from_arrays(
        &epochs.as_array().to_owned(),
        &elements.as_array().to_owned(),
        &covariances.as_array().to_owned(),
        &has_covariance.as_array().to_owned(),
        &representations.as_array().to_owned(),
        &frames.as_array().to_owned(),
        &origins.as_array().to_owned(),
        &a1s.as_array().to_owned(),
        &a2s.as_array().to_owned(),
        &a3s.as_array().to_owned(),
        ng_alphas.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_r0s.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_ms.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_ns.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        ng_ks.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        non_grav_dts
            .as_ref()
            .map(|a| a.as_array().to_owned())
            .as_ref(),
        has_srp.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        srp_amrat.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        srp_cr.as_ref().map(|a| a.as_array().to_owned()).as_ref(),
        &joint_rows_from_list(covariance)?,
    )?;
    let methods = methods_from_flat(
        &method_tags,
        &method_mc_n_samples,
        &method_mc_seed,
        &method_gm_threshold,
        &method_gm_max_depth,
        &method_gm_components_per_split,
    )?;
    let filter: Vec<empyrean::Origin> = body_filter_naif
        .unwrap_or_default()
        .into_iter()
        .map(origin_from_naif)
        .collect::<PyResult<_>>()?;

    let end_epoch = empyrean::Epoch::from_mjd_tdb(end_mjd_tdb);
    let records = py
        .detach(|| ctx.compute_b_planes(&orbits, end_epoch, &methods, &filter))
        .map_err(to_pyerr)?;

    let n = records.len();
    let mut out_method = Array1::<i32>::zeros(n);
    let mut out_orbit_id: Vec<String> = Vec::with_capacity(n);
    let mut out_status: Vec<&'static str> = Vec::with_capacity(n);
    let mut out_body: Vec<String> = Vec::with_capacity(n);
    let mut out_epoch = Array1::<f64>::zeros(n);
    let mut out_b_dot_t = Array1::<f64>::zeros(n);
    let mut out_b_dot_r = Array1::<f64>::zeros(n);
    let mut out_b_mag = Array1::<f64>::zeros(n);
    let mut out_v_inf = Array1::<f64>::zeros(n);
    let mut out_eff_radius = Array1::<f64>::zeros(n);
    let mut out_body_radius = Array1::<f64>::zeros(n);
    let mut out_cov_tt = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_cov_tr = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_cov_rr = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_smaj = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_smin = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_angle = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_ip_linear = Array1::<f64>::from_elem(n, f64::NAN);
    let mut out_refusal: Vec<Option<&'static str>> = Vec::with_capacity(n);
    let mut out_disc: Vec<Option<&'static str>> = Vec::with_capacity(n);
    let mut out_refusal_msg: Vec<Option<String>> = Vec::with_capacity(n);
    for (i, r) in records.iter().enumerate() {
        match &r.plane_refusal {
            Some(f) => {
                out_refusal.push(Some(f.kind.name()));
                out_disc.push(f.disc.map(|d| d.name()));
                out_refusal_msg.push(Some(f.message.clone()));
            }
            None => {
                out_refusal.push(None);
                out_disc.push(None);
                out_refusal_msg.push(None);
            }
        }
        out_method[i] = match &r.method {
            empyrean::UncertaintyMethod::FirstOrder => 0,
            empyrean::UncertaintyMethod::SecondOrder => 1,
            empyrean::UncertaintyMethod::SigmaPoint => 2,
            empyrean::UncertaintyMethod::MonteCarlo { .. } => 3,
            empyrean::UncertaintyMethod::Auto => 4,
            empyrean::UncertaintyMethod::Mixture { .. } => 5,
        };
        out_orbit_id.push(r.orbit_id.clone());
        out_status.push(r.uncertainty_status.as_str());
        out_body.push(r.body.to_string());
        out_epoch[i] = r.epoch.mjd_tdb().map_err(to_pyerr)?;
        out_b_dot_t[i] = r.b_dot_t_km;
        out_b_dot_r[i] = r.b_dot_r_km;
        out_b_mag[i] = r.b_mag_km;
        out_v_inf[i] = r.v_inf_km_s;
        out_eff_radius[i] = r.effective_radius_km;
        out_body_radius[i] = r.body_radius_km;
        out_cov_tt[i] = r.cov_b_plane[0];
        out_cov_tr[i] = r.cov_b_plane[1];
        out_cov_rr[i] = r.cov_b_plane[2];
        out_smaj[i] = r.semi_major_3sig_km;
        out_smin[i] = r.semi_minor_3sig_km;
        out_angle[i] = r.ellipse_angle_rad;
        out_ip_linear[i] = r.ip_linear;
    }

    let dict = PyDict::new(py);
    dict.set_item("method_tag", out_method.into_pyarray(py))?;
    dict.set_item("orbit_id", out_orbit_id)?;
    dict.set_item("uncertainty_status", out_status)?;
    dict.set_item("body", out_body)?;
    dict.set_item("epoch_mjd_tdb", out_epoch.into_pyarray(py))?;
    dict.set_item("b_dot_t_km", out_b_dot_t.into_pyarray(py))?;
    dict.set_item("b_dot_r_km", out_b_dot_r.into_pyarray(py))?;
    dict.set_item("b_mag_km", out_b_mag.into_pyarray(py))?;
    dict.set_item("v_inf_km_s", out_v_inf.into_pyarray(py))?;
    dict.set_item("effective_radius_km", out_eff_radius.into_pyarray(py))?;
    dict.set_item("body_radius_km", out_body_radius.into_pyarray(py))?;
    dict.set_item("cov_tt_km2", out_cov_tt.into_pyarray(py))?;
    dict.set_item("cov_tr_km2", out_cov_tr.into_pyarray(py))?;
    dict.set_item("cov_rr_km2", out_cov_rr.into_pyarray(py))?;
    dict.set_item("semi_major_3sig_km", out_smaj.into_pyarray(py))?;
    dict.set_item("semi_minor_3sig_km", out_smin.into_pyarray(py))?;
    dict.set_item("ellipse_angle_rad", out_angle.into_pyarray(py))?;
    dict.set_item("ip_linear", out_ip_linear.into_pyarray(py))?;
    dict.set_item("plane_refusal", out_refusal)?;
    dict.set_item("plane_disc_refusal", out_disc)?;
    dict.set_item("plane_refusal_message", out_refusal_msg)?;
    dict.set_item(
        "warnings",
        method_warnings_to_pylist(py, &records.warnings)?,
    )?;
    dict.set_item("auto", method_auto_to_pydict(py, &records.auto)?)?;
    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _get_observers
// ══════════════════════════════════════════════════════════

/// The epoch an observer is requested at, from the wire: scale 0 is the TDB
/// value in `tdb_mjd`, 1 and 2 are a UTC or UT stamp in `stamp_mjd`.
fn observer_epoch_from_wire(
    scale: i32,
    stamp_mjd: f64,
    tdb_mjd: f64,
) -> PyResult<empyrean::ObserverEpoch> {
    match scale {
        0 => Ok(empyrean::ObserverEpoch::Tdb(tdb_mjd)),
        1 => Ok(empyrean::ObserverEpoch::Utc(stamp_mjd)),
        2 => Ok(empyrean::ObserverEpoch::Ut(stamp_mjd)),
        other => Err(PyValueError::new_err(format!(
            "unknown observer stamp scale {other}: expected 0 (none), 1 (UTC) or 2 (UT)"
        ))),
    }
}

/// Observer states for the cross product `obs_codes × epochs` in a
/// caller-chosen `(frame, origin)` basis.
///
/// `frame` / `origin` are the wire ints the rest of this module uses (the
/// `Frame` enum discriminant and a NAIF id). They are **request**
/// arguments; the `frame` / `origin` arrays that come back are read off
/// each returned state rather than echoed, so a row always reports the
/// basis that actually produced it.
#[pyfunction]
#[pyo3(signature = (obs_codes, epochs_mjd_tdb, frame, origin, stamp_scale = None))]
fn _get_observers<'py>(
    py: Python<'py>,
    obs_codes: Vec<String>,
    epochs_mjd_tdb: PyReadonlyArray1<'py, f64>,
    frame: i32,
    origin: i32,
    // 0 (no stamp, the values are MJD TDB), 1 (UTC stamps) or 2 (UT stamps),
    // one scale for the whole request; `None` is 0.
    stamp_scale: Option<i32>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let epochs_arr = epochs_mjd_tdb.as_array().to_owned();
    let code_refs: Vec<&str> = obs_codes.iter().map(|s| s.as_str()).collect();
    let scale = stamp_scale.unwrap_or(0);
    let epochs_vec: Vec<empyrean::ObserverEpoch> = epochs_arr
        .iter()
        .map(|&t| observer_epoch_from_wire(scale, t, t))
        .collect::<PyResult<_>>()?;
    let target_frame = empyrean::int_to_frame(frame).map_err(to_pyerr)?;
    let target_origin = origin_from_naif(origin)?;

    let observers = py.detach(|| {
        ctx.get_observers_at(&code_refs, &epochs_vec, target_frame, target_origin)
            .map_err(to_pyerr)
    })?;

    let total = observers.len();
    let mut out_codes: Vec<String> = Vec::with_capacity(total);
    let mut out_epochs = Array1::<f64>::zeros(total);
    let mut out_x = Array1::<f64>::zeros(total);
    let mut out_y = Array1::<f64>::zeros(total);
    let mut out_z = Array1::<f64>::zeros(total);
    let mut out_vx = Array1::<f64>::zeros(total);
    let mut out_vy = Array1::<f64>::zeros(total);
    let mut out_vz = Array1::<f64>::zeros(total);
    let mut out_nights = Array1::<i32>::zeros(total);
    let mut out_frames = Array1::<i32>::zeros(total);
    let mut out_origins = Array1::<i32>::zeros(total);
    let mut out_stamp_scales = Array1::<i32>::zeros(total);
    let mut out_stamp_mjds = Array1::<f64>::zeros(total);

    for (i, obs) in observers.iter().enumerate() {
        match obs.stamp {
            None => {}
            Some(empyrean::ObservationStamp::Utc(m)) => {
                out_stamp_scales[i] = 1;
                out_stamp_mjds[i] = m;
            }
            Some(empyrean::ObservationStamp::Ut(m)) => {
                out_stamp_scales[i] = 2;
                out_stamp_mjds[i] = m;
            }
        }
        out_codes.push(obs.obs_code.clone());
        out_epochs[i] = obs.epoch.mjd_tdb().map_err(to_pyerr)?;
        out_x[i] = obs.position[0];
        out_y[i] = obs.position[1];
        out_z[i] = obs.position[2];
        out_vx[i] = obs.velocity[0];
        out_vy[i] = obs.velocity[1];
        out_vz[i] = obs.velocity[2];
        out_nights[i] = obs.observing_night;
        out_frames[i] = empyrean::frame_to_int(obs.frame);
        out_origins[i] = obs.origin.naif_id();
    }

    let dict = PyDict::new(py);
    dict.set_item("obs_code", out_codes)?;
    dict.set_item("epoch", PyArray1::from_owned_array(py, out_epochs))?;
    dict.set_item("x", PyArray1::from_owned_array(py, out_x))?;
    dict.set_item("y", PyArray1::from_owned_array(py, out_y))?;
    dict.set_item("z", PyArray1::from_owned_array(py, out_z))?;
    dict.set_item("vx", PyArray1::from_owned_array(py, out_vx))?;
    dict.set_item("vy", PyArray1::from_owned_array(py, out_vy))?;
    dict.set_item("vz", PyArray1::from_owned_array(py, out_vz))?;
    dict.set_item(
        "observing_night",
        PyArray1::from_owned_array(py, out_nights),
    )?;
    dict.set_item("frame", PyArray1::from_owned_array(py, out_frames))?;
    dict.set_item("origin", PyArray1::from_owned_array(py, out_origins))?;
    dict.set_item(
        "stamp_scale",
        PyArray1::from_owned_array(py, out_stamp_scales),
    )?;
    dict.set_item("stamp_mjd", PyArray1::from_owned_array(py, out_stamp_mjds))?;
    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _generate_ephemeris
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (
    orbit_ids,
    object_ids,
    epochs,
    elements,
    covariances,
    has_covariance,
    representations,
    frames,
    origins,
    a1s,
    a2s,
    a3s,
    phot_h,
    phot_slope1,
    phot_system,
    obs_codes,
    obs_epochs,
    force_model,
    epsilon = None,
    uncertainty_method = 0,
    ng_alphas = None,
    ng_r0s = None,
    ng_ms = None,
    ng_ns = None,
    ng_ks = None,
    non_grav_dts = None,
    has_srp = None,
    srp_amrat = None,
    srp_cr = None,
    has_phot_cov = None,
    phot_cov = None,
    covariance = None,
    phot_slope2 = None,
    gm_threshold = 1.0,
    gm_max_depth = 3,
    gm_components_per_split = 3,
    mc_n_samples = 1000,
    mc_seed = None,
    ephemeris_config_dict = None,
    builtsystem = None,
    obs_stamp_scale = None,
    obs_stamp_mjd = None,
))]
fn _generate_ephemeris<'py>(
    py: Python<'py>,
    orbit_ids: Vec<String>,
    object_ids: Vec<String>,
    epochs: PyReadonlyArray1<'py, f64>,
    elements: PyReadonlyArray2<'py, f64>,
    covariances: PyReadonlyArray3<'py, f64>,
    has_covariance: PyReadonlyArray1<'py, bool>,
    representations: PyReadonlyArray1<'py, i32>,
    frames: PyReadonlyArray1<'py, i32>,
    origins: PyReadonlyArray1<'py, i32>,
    a1s: PyReadonlyArray1<'py, f64>,
    a2s: PyReadonlyArray1<'py, f64>,
    a3s: PyReadonlyArray1<'py, f64>,
    phot_h: PyReadonlyArray1<'py, f64>,
    phot_slope1: PyReadonlyArray1<'py, f64>,
    phot_system: PyReadonlyArray1<'py, i32>,
    obs_codes: Vec<String>,
    obs_epochs: PyReadonlyArray1<'py, f64>,
    force_model: i32,
    epsilon: Option<f64>,
    uncertainty_method: i32,
    ng_alphas: Option<PyReadonlyArray1<'py, f64>>,
    ng_r0s: Option<PyReadonlyArray1<'py, f64>>,
    ng_ms: Option<PyReadonlyArray1<'py, f64>>,
    ng_ns: Option<PyReadonlyArray1<'py, f64>>,
    ng_ks: Option<PyReadonlyArray1<'py, f64>>,
    non_grav_dts: Option<PyReadonlyArray1<'py, f64>>,
    // SRP force slot (explicit `has_srp` switch + amrat/cr), parallel
    // per-orbit arrays. SRP is never value-inferred: a row is applied only
    // where `has_srp == 1`. The AMRAT prior rides the packed joint.
    has_srp: Option<PyReadonlyArray1<'py, u8>>,
    srp_amrat: Option<PyReadonlyArray1<'py, f64>>,
    srp_cr: Option<PyReadonlyArray1<'py, f64>>,
    // Photometric 3×3 covariance over (H, slope1, slope2), same nullable
    // mask + (n,3,3) shape. This is the input that makes `mag_sigma` carry
    // the σ_photo term instead of the state contribution alone.
    has_phot_cov: Option<PyReadonlyArray1<'py, bool>>,
    phot_cov: Option<PyReadonlyArray3<'py, f64>>,
    // The per-orbit packed joints: one optional mapping of the
    // `EmpyreanPackedJoint` fields per orbit (or `None`). The whole prior
    // covariance (state 6×6, Marsden 3×3, DT / AMRAT variances, and the
    // state↔parameter border) rides this one joint.
    covariance: Option<Vec<Option<Bound<'py, PyAny>>>>,
    phot_slope2: Option<PyReadonlyArray1<'py, f64>>,
    gm_threshold: f64,
    gm_max_depth: usize,
    gm_components_per_split: usize,
    mc_n_samples: usize,
    mc_seed: Option<u64>,
    // `Auto` takes no settings (see `_propagate`).
    ephemeris_config_dict: Option<&Bound<'py, PyDict>>,
    // Optional reusable pre-built force-model handle (see `_propagate`).
    // The ephemeris pipeline integrates in EclipticJ2000, so an
    // ephemeris-reuse handle must be frozen at `Frame::EclipticJ2000` and
    // the engine-default divisor; a mismatching handle is rejected loudly
    // by the identity guard rather than served under the wrong dynamics.
    builtsystem: Option<Py<PyBuiltSystem>>,
    // The observation stamp each observer was built from, parallel to
    // `obs_epochs`: scale 0 = no stamp (a TDB epoch), 1 = UTC, 2 = UT; the
    // stamp as stated. A stamped observer is rebuilt from the stamp, not from
    // its TDB instant, so the Earth's rotation reads a UT stamp as UT1.
    obs_stamp_scale: Option<PyReadonlyArray1<'py, i32>>,
    obs_stamp_mjd: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    // `epsilon` is accepted for ABI compatibility but unused on the
    // ephemeris path in this distribution. `uncertainty_method`, the
    // `sigma_*` / `mc_*` sampling params, and the `gm_*` GaussianMixture
    // params are all consumed below (built into the method and validated)
    // rather than silently discarded. Every method flows onto the config
    // as requested: the engine honors the canonical sampling methods on
    // this seam (sampled sky moments, villeneuve 1.25.0) and refuses by name
    // what it does not deliver:
    // non-canonical sigma knobs, sub-floor Monte-Carlo draws, and
    // GaussianMixture (analytic, but without a per-observation sky
    // projection yet: bd empyrean-oihdg). Pinned by
    // tests/test_uncertainty_methods.py and tests/test_gaussian_mixture.py.
    let _ = epsilon;
    let ctx = get_context()?;

    let epochs_arr = epochs.as_array().to_owned();
    let elements_arr = elements.as_array().to_owned();
    let covariances_arr = covariances.as_array().to_owned();
    let has_cov_arr = has_covariance.as_array().to_owned();
    let reps_arr = representations.as_array().to_owned();
    let frames_arr = frames.as_array().to_owned();
    let origins_arr = origins.as_array().to_owned();
    let a1s_arr = a1s.as_array().to_owned();
    let a2s_arr = a2s.as_array().to_owned();
    let a3s_arr = a3s.as_array().to_owned();
    let phot_h_arr = phot_h.as_array().to_owned();
    let phot_slope1_arr = phot_slope1.as_array().to_owned();
    let phot_system_arr = phot_system.as_array().to_owned();
    let phot_slope2_arr = phot_slope2.as_ref().map(|a| a.as_array().to_owned());
    let ng_alpha_arr = ng_alphas.as_ref().map(|a| a.as_array().to_owned());
    let ng_r0_arr = ng_r0s.as_ref().map(|a| a.as_array().to_owned());
    let ng_m_arr = ng_ms.as_ref().map(|a| a.as_array().to_owned());
    let ng_n_arr = ng_ns.as_ref().map(|a| a.as_array().to_owned());
    let ng_k_arr = ng_ks.as_ref().map(|a| a.as_array().to_owned());
    let dt_arr = non_grav_dts.as_ref().map(|a| a.as_array().to_owned());
    let srp_has_arr = has_srp.as_ref().map(|a| a.as_array().to_owned());
    let srp_amrat_arr = srp_amrat.as_ref().map(|a| a.as_array().to_owned());
    let srp_cr_arr = srp_cr.as_ref().map(|a| a.as_array().to_owned());
    let has_phot_cov_arr = has_phot_cov.as_ref().map(|a| a.as_array().to_owned());
    let phot_cov_arr = phot_cov.as_ref().map(|a| a.as_array().to_owned());
    // The caller's joint. An ephemeris of a fitted orbit is computed
    // against the covariance the fit produced, not against its diagonal
    // blocks: the sky-plane covariance this call reports inherits
    // whatever the state covariance was conditioned on.
    let joint_in = joint_rows_from_list(covariance)?;

    // The observer table's own state columns are deliberately NOT taken
    // here: every observer is recomputed from its (code, epoch) below, so
    // passing them across the boundary would only offer a second, silently
    // divergent source for the same numbers, which is exactly what the
    // removed lookup-failure fallback used them for.
    let obs_epochs_arr = obs_epochs.as_array().to_owned();
    let obs_stamp_scale_arr = obs_stamp_scale.as_ref().map(|a| a.as_array().to_owned());
    let obs_stamp_mjd_arr = obs_stamp_mjd.as_ref().map(|a| a.as_array().to_owned());
    for (name, len) in [
        (
            "obs_stamp_scale",
            obs_stamp_scale_arr.as_ref().map(|a| a.len()),
        ),
        ("obs_stamp_mjd", obs_stamp_mjd_arr.as_ref().map(|a| a.len())),
    ] {
        if let Some(len) = len
            && len != obs_epochs_arr.len()
        {
            return Err(PyValueError::new_err(format!(
                "{name} has {len} rows but obs_epochs has {}",
                obs_epochs_arr.len()
            )));
        }
    }

    let n = epochs_arr.len();
    joint_in.validate_lengths(n)?;
    let mut orbits: Vec<empyrean::Orbit> = Vec::with_capacity(n);
    for i in 0..n {
        let mut elems = [0.0f64; 6];
        for j in 0..6 {
            elems[j] = elements_arr[[i, j]];
        }
        let covariance = if has_cov_arr[i] {
            let mut cov = [[0.0f64; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    cov[r][c] = covariances_arr[[i, r, c]];
                }
            }
            Some(cov)
        } else {
            None
        };
        let state = empyrean::CoordinateState {
            epoch: empyrean::Epoch::from_mjd_tdb(epochs_arr[i]),
            elements: elems,
            covariance,
            representation: empyrean::int_to_rep(reps_arr[i]).map_err(to_pyerr)?,
            frame: empyrean::int_to_frame(frames_arr[i]).map_err(to_pyerr)?,
            origin: origin_from_naif(origins_arr[i])?,
        };
        let g_function = match (&ng_alpha_arr, &ng_r0_arr, &ng_m_arr, &ng_n_arr, &ng_k_arr) {
            (Some(a), Some(r), Some(m), Some(n), Some(k)) => Some((a[i], r[i], m[i], n[i], k[i])),
            _ => None,
        };
        let non_grav_dt = dt_arr
            .as_ref()
            .and_then(|dts| dts[i].is_finite().then_some(dts[i]));
        // SRP force slot (explicit `has_srp` switch; independent of Marsden).
        let srp = srp_at(
            srp_has_arr.as_ref(),
            srp_amrat_arr.as_ref(),
            srp_cr_arr.as_ref(),
            i,
        );
        // Photometry: when phot_system[i] is one of {0, 1, 2} the
        // ephemeris pipeline produces apparent magnitude from H +
        // slope params. -1 (the absent sentinel) leaves
        // `phot_system = None` and the row's mag = NaN.
        let pf_int = phot_system_arr[i];
        let h = phot_h_arr[i];
        let g = phot_slope1_arr[i];
        let photometry = if h.is_finite() && pf_int >= 0 {
            let pf = match pf_int {
                0 => empyrean::PhaseFunction::HG,
                1 => empyrean::PhaseFunction::HG1G2,
                2 => empyrean::PhaseFunction::HG12,
                _ => empyrean::PhaseFunction::HG,
            };
            // The ephemeris path only consumes (H, slope1, slope2);
            // for HG and HG12 we feed slope1=g, slope2=0, which the
            // wrapper records and the C ABI translates to the right
            // PhotometricParams::* constructor on the upstream side.
            // HG1G2 uses G2 in slot 2; HG and HG12 ignore it. The
            // caller-supplied phot_slope2 array carries G2 when set;
            // otherwise default to 0.0 (which is correct for HG/HG12
            // and a wrong-but-non-crashing fallback for HG1G2; file
            // a clear array if HG1G2 fits matter).
            let s2 = phot_slope2_arr.as_ref().map_or(0.0, |a| a[i]);
            Some((
                pf,
                h,
                g,
                s2,
                covariance_3x3_at(has_phot_cov_arr.as_ref(), phot_cov_arr.as_ref(), i),
            ))
        } else {
            None
        };
        // The caller's id goes to the engine boundary so a warning that names
        // the orbit, in its record and in the engine's sentence, names it by
        // the id the caller gave. Rows come back under the positional id, which
        // the loop below maps to the input arrays.
        let caller_id = orbit_ids.get(i).filter(|s| !s.is_empty()).cloned();
        let caller_object_id = object_ids.get(i).filter(|s| !s.is_empty()).cloned();
        orbits.push(assemble_orbit(
            caller_id,
            caller_object_id,
            state,
            a1s_arr[i],
            a2s_arr[i],
            a3s_arr[i],
            g_function,
            non_grav_dt,
            photometry,
            None,
            srp,
            joint_in.joint_at(i),
        ));
    }

    let n_obs = obs_epochs_arr.len();
    let mut observers: Vec<empyrean::Observer> = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        // An epoch that is not a number is refused by name here, before the
        // kernels are asked for the observer: they answer "no SPK segment
        // covers epoch NaN", which names neither the observer nor the cause.
        // The C layer refuses it in the same words for the other channels.
        if !obs_epochs_arr[i].is_finite() {
            return Err(PyValueError::new_err(format!(
                "observer {i}: epoch is {}: expected a finite MJD TDB",
                obs_epochs_arr[i]
            )));
        }
        // Recompute the observer fully through `ctx.get_observers` so we
        // get the same `observing_night` and any internal rounding the
        // rust validation runner sees.
        //
        // A failure here is surfaced, never substituted. This used to
        // fall back to the caller's own position/velocity columns with
        // `observing_night = -1` on ANY error, which meant a state
        // outside the loaded BPC's coverage, or an unknown observatory
        // code, produced astrometry computed from a stale table with a
        // clean success and no warning, and silently discarded the
        // nightly grouping the OD weighting depends on. The engine's
        // errors are split by remedy ("retry with different arguments"
        // vs "fetch the kernel"); both were being thrown away here, at
        // the last hop before the user.
        let at = match (obs_stamp_scale_arr.as_ref(), obs_stamp_mjd_arr.as_ref()) {
            (Some(sc), Some(mj)) => observer_epoch_from_wire(sc[i], mj[i], obs_epochs_arr[i])?,
            (None, None) => empyrean::ObserverEpoch::Tdb(obs_epochs_arr[i]),
            _ => {
                return Err(PyValueError::new_err(
                    "obs_stamp_scale and obs_stamp_mjd are given together or not at all",
                ));
            }
        };
        let (pos, vel, night, stamp) = match ctx.get_observers_at(
            &[obs_codes[i].as_str()],
            &[at],
            empyrean::Frame::ICRF,
            empyrean::Origin::SSB,
        ) {
            Ok(v) if !v.is_empty() => (
                v[0].position,
                v[0].velocity,
                v[0].observing_night,
                v[0].stamp,
            ),
            Ok(_) => {
                return Err(PyRuntimeError::new_err(format!(
                    "observer lookup for code {:?} at MJD TDB {} returned no state; the \
                     ephemeris cannot be computed from the observer table's own columns \
                     without silently substituting a different observer geometry",
                    obs_codes[i], obs_epochs_arr[i]
                )));
            }
            Err(e) => {
                return Err(PyRuntimeError::new_err(format!(
                    "observer lookup for code {:?} at MJD TDB {} failed: {e}",
                    obs_codes[i], obs_epochs_arr[i]
                )));
            }
        };
        observers.push(empyrean::Observer {
            obs_code: obs_codes[i].clone(),
            epoch: empyrean::Epoch::from_mjd_tdb(obs_epochs_arr[i]),
            position: pos,
            velocity: vel,
            observing_night: night,
            frame: empyrean::Frame::ICRF,
            origin: empyrean::Origin::SSB,
            stamp,
        });
    }

    let force_model_tier = match force_model {
        0 => empyrean::ForceModelTier::Approximate,
        1 => empyrean::ForceModelTier::Basic,
        2 => empyrean::ForceModelTier::Standard,
        _ => {
            return Err(PyRuntimeError::new_err(format!(
                "unknown or unsupported force model tier: {force_model}"
            )));
        }
    };

    let mut eph_config = empyrean::EphemerisConfig::with_force_model(force_model_tier);
    if let Some(d) = ephemeris_config_dict {
        eph_config = build_ephemeris_config_from_dict(d)?;
        // Honor the per-call force-model selection: villeneuve's
        // ephemeris pipeline assumes EclipticJ2000 for the integration
        // frame regardless of the user-facing output frame, so we
        // preserve that override even when the caller supplied a full
        // config dict.
        eph_config.propagation.force_model = force_model_tier;
        eph_config.propagation.frame = empyrean::Frame::EclipticJ2000;
    }
    // Thread the uncertainty method from the flat args and make it
    // authoritative over the (lossy) wire dict, exactly as `_propagate`
    // does. generate_ephemeris previously discarded the flat
    // `uncertainty_method` entirely and let the wire dict decide, silently
    // downgrading SIGMA_POINT / MONTE_CARLO to FirstOrder, a hidden
    // fallback. Build the method explicitly instead.
    let uncertainty = build_uncertainty_method(
        uncertainty_method,
        mc_n_samples,
        mc_seed,
        gm_threshold,
        gm_max_depth,
        gm_components_per_split,
    )?;
    // The sampling methods are the engine's to honor or refuse: canonical
    // SigmaPoint and MonteCarlo (>= 8 draws) fly the member set through
    // the generation pipeline and deliver the ensemble's sky moments; a
    // non-canonical knob or a sub-floor draw count comes back as the
    // engine's typed refusal naming the method and the seam, the same
    // route GaussianMixture takes. No pre-flight here: this layer must
    // not be stricter than the C ABI and the Rust wrapper beneath it.
    eph_config.propagation.uncertainty_method = uncertainty;
    // Dispatch through the reusable handle when supplied, else one-shot.
    // Both release the GIL around the native call; the handle path runs
    // the identity guard first (loud, distinct error on any mismatch).
    let handle_ref: Option<&empyrean::BuiltSystem> = builtsystem.as_ref().map(|b| &b.get().inner);
    let eph_result = match handle_ref {
        Some(h) => py
            .detach(|| h.generate_ephemeris(ctx, &orbits, &observers, &eph_config))
            .map_err(builtsystem_guard_err)?,
        None => py
            .detach(|| ctx.generate_ephemeris(&orbits, &observers, &eph_config))
            .map_err(err_to_pyerr)?,
    };
    let entries = &eph_result.entries;

    let m = entries.len();
    let mut out_orbit_ids: Vec<String> = Vec::with_capacity(m);
    let mut out_object_ids: Vec<String> = Vec::with_capacity(m);
    let mut out_epochs_arr = Array1::<f64>::zeros(m);
    let mut out_ra = Array1::<f64>::zeros(m);
    let mut out_dec = Array1::<f64>::zeros(m);
    let mut out_rho = Array1::<f64>::zeros(m);
    let mut out_vrho = Array1::<f64>::zeros(m);
    let mut out_vra = Array1::<f64>::zeros(m);
    let mut out_vdec = Array1::<f64>::zeros(m);
    let mut out_light_time = Array1::<f64>::zeros(m);
    let mut out_phase_angle = Array1::<f64>::zeros(m);
    let mut out_elongation = Array1::<f64>::zeros(m);
    let mut out_helio_dist = Array1::<f64>::zeros(m);
    let mut out_app_mag = Array1::<f64>::zeros(m);
    let mut out_mag_unc = Array1::<f64>::zeros(m);
    let mut out_zenith = Array1::<f64>::zeros(m);
    let mut out_azimuth = Array1::<f64>::zeros(m);
    let mut out_hour_angle = Array1::<f64>::zeros(m);
    let mut out_lunar_elong = Array1::<f64>::zeros(m);
    let mut out_position_angle = Array1::<f64>::zeros(m);
    let mut out_sky_rate = Array1::<f64>::zeros(m);
    let mut out_obs_codes_v: Vec<String> = Vec::with_capacity(m);
    // Sky-plane covariance + aberrated state/covariance:
    // NaN-filled rows where absent, with explicit per-row presence flags,
    // same contract as `_propagate`'s covariances/has_covariance pair.
    let mut out_covariance = Array3::<f64>::from_elem((m, 6, 6), f64::NAN);
    let mut out_has_cov: Vec<bool> = Vec::with_capacity(m);
    let mut out_aberrated_state = Array2::<f64>::from_elem((m, 6), f64::NAN);
    let mut out_aberrated_cov = Array3::<f64>::from_elem((m, 6, 6), f64::NAN);
    let mut out_has_aberrated_cov: Vec<bool> = Vec::with_capacity(m);
    // The row's sky-covariance kind tag (the `EMPYREAN_COVARIANCE_KIND_*` wire
    // code, LINEAR=0 when absent) and the self-describing packed joint beside
    // the bare 6×6, the same covariance home the propagation rows carry.
    let mut out_cov_kind = Array1::<u8>::zeros(m);
    let mut out_joint_rows: Vec<Option<empyrean::PackedJoint>> = Vec::with_capacity(m);
    // The engine's pre-retention mixture tallies per ephemeris row, by the
    // validation schema's column names (1:1 with the propagation states table).
    // Absent rows keep the `-1` / NaN sentinels, never a fabricated 0.
    let mut mix_n_components_total = Array1::<i64>::from_elem(m, -1);
    let mut mix_weight_delivered = Array1::<f64>::from_elem(m, f64::NAN);
    let mut mix_n_failed = Array1::<i64>::from_elem(m, -1);
    let mut mix_n_unresolved = Array1::<i64>::from_elem(m, -1);
    let mut mix_n_curvature_refused = Array1::<i64>::from_elem(m, -1);
    let mut mix_n_sky_linearization_refused = Array1::<i64>::from_elem(m, -1);

    // The C ABI hands back each entry under the caller's own orbit id and
    // object id (the input row it belongs to), so they are read as given.
    for (i, e) in entries.iter().enumerate() {
        let orbit_id = e.orbit_id.clone();
        let object_id = e.object_id.clone().unwrap_or_default();
        out_orbit_ids.push(orbit_id);
        out_object_ids.push(object_id);
        out_epochs_arr[i] = e.epoch.mjd_tdb().map_err(to_pyerr)?;
        out_ra[i] = e.ra_deg;
        out_dec[i] = e.dec_deg;
        out_rho[i] = e.rho_au;
        out_vrho[i] = e.vrho_au_day;
        out_vra[i] = e.vra_deg_day;
        out_vdec[i] = e.vdec_deg_day;
        out_light_time[i] = e.light_time_days;
        out_phase_angle[i] = e.phase_angle_deg;
        out_elongation[i] = e.elongation_deg;
        out_helio_dist[i] = e.heliocentric_distance_au;
        out_app_mag[i] = e.mag;
        out_mag_unc[i] = e.mag_sigma;
        out_zenith[i] = e.zenith_angle_deg;
        out_azimuth[i] = e.azimuth_deg;
        out_hour_angle[i] = e.hour_angle_deg;
        out_lunar_elong[i] = e.lunar_elongation_deg;
        out_position_angle[i] = e.position_angle_deg;
        out_sky_rate[i] = e.sky_rate_deg_day;
        out_obs_codes_v.push(e.obs_code.clone());
        if let Some(cov) = &e.covariance {
            for r in 0..6 {
                for c in 0..6 {
                    out_covariance[[i, r, c]] = cov[r][c];
                }
            }
        }
        out_has_cov.push(e.covariance.is_some());
        for k in 0..6 {
            out_aberrated_state[[i, k]] = e.aberrated_state[k];
        }
        if let Some(cov) = &e.aberrated_covariance {
            for r in 0..6 {
                for c in 0..6 {
                    out_aberrated_cov[[i, r, c]] = cov[r][c];
                }
            }
        }
        out_has_aberrated_cov.push(e.aberrated_covariance.is_some());
        out_cov_kind[i] = e.cov_kind.to_u8();
        out_joint_rows.push(e.joint.clone());
        if let Some(t) = &e.mixture_tally {
            mix_n_components_total[i] = t.n_components_total as i64;
            mix_weight_delivered[i] = t.weight_delivered;
            if let Some(v) = t.n_failed {
                mix_n_failed[i] = v as i64;
            }
            if let Some(v) = t.n_unresolved {
                mix_n_unresolved[i] = v as i64;
            }
            if let Some(v) = t.n_curvature_refused {
                mix_n_curvature_refused[i] = v as i64;
            }
            if let Some(v) = t.n_sky_linearization_refused {
                mix_n_sky_linearization_refused[i] = v as i64;
            }
        }
    }

    let dict = PyDict::new(py);
    dict.set_item("orbit_id", out_orbit_ids)?;
    dict.set_item("object_id", out_object_ids)?;
    dict.set_item("epoch", PyArray1::from_owned_array(py, out_epochs_arr))?;
    dict.set_item("ra", PyArray1::from_owned_array(py, out_ra))?;
    dict.set_item("dec", PyArray1::from_owned_array(py, out_dec))?;
    dict.set_item("rho", PyArray1::from_owned_array(py, out_rho))?;
    dict.set_item("vrho", PyArray1::from_owned_array(py, out_vrho))?;
    dict.set_item("vra", PyArray1::from_owned_array(py, out_vra))?;
    dict.set_item("vdec", PyArray1::from_owned_array(py, out_vdec))?;
    dict.set_item("light_time", PyArray1::from_owned_array(py, out_light_time))?;
    dict.set_item(
        "phase_angle",
        PyArray1::from_owned_array(py, out_phase_angle),
    )?;
    dict.set_item("elongation", PyArray1::from_owned_array(py, out_elongation))?;
    dict.set_item(
        "heliocentric_distance",
        PyArray1::from_owned_array(py, out_helio_dist),
    )?;
    dict.set_item("mag", PyArray1::from_owned_array(py, out_app_mag))?;
    dict.set_item("mag_sigma", PyArray1::from_owned_array(py, out_mag_unc))?;
    dict.set_item("zenith_angle", PyArray1::from_owned_array(py, out_zenith))?;
    dict.set_item("azimuth", PyArray1::from_owned_array(py, out_azimuth))?;
    dict.set_item("hour_angle", PyArray1::from_owned_array(py, out_hour_angle))?;
    dict.set_item(
        "lunar_elongation",
        PyArray1::from_owned_array(py, out_lunar_elong),
    )?;
    dict.set_item(
        "position_angle",
        PyArray1::from_owned_array(py, out_position_angle),
    )?;
    dict.set_item("sky_rate", PyArray1::from_owned_array(py, out_sky_rate))?;
    dict.set_item("obs_code", out_obs_codes_v)?;
    dict.set_item("covariance", PyArray3::from_owned_array(py, out_covariance))?;
    dict.set_item("has_covariance", out_has_cov)?;
    dict.set_item(
        "aberrated_state",
        PyArray2::from_owned_array(py, out_aberrated_state),
    )?;
    dict.set_item(
        "aberrated_covariance",
        PyArray3::from_owned_array(py, out_aberrated_cov),
    )?;
    dict.set_item("has_aberrated_covariance", out_has_aberrated_cov)?;
    // The sky covariance's kind tag per row, and the one packed joint per row
    // (a flat `EmpyreanPackedJoint`-shaped mapping, or `None` for a row that
    // carried no covariance), the same joint accessors the propagation
    // result exposes, so a consumer reads the sky covariance's provenance the
    // same way it reads a propagated state's.
    dict.set_item("cov_kind", PyArray1::from_owned_array(py, out_cov_kind))?;
    // The six mixture tallies, by the validation schema's column names. `-1`
    // counts / NaN weight mean "absent"; read absence by name, never as 0.
    dict.set_item(
        "mix_n_components_total",
        PyArray1::from_owned_array(py, mix_n_components_total),
    )?;
    dict.set_item(
        "mix_weight_delivered",
        PyArray1::from_owned_array(py, mix_weight_delivered),
    )?;
    dict.set_item("mix_n_failed", PyArray1::from_owned_array(py, mix_n_failed))?;
    dict.set_item(
        "mix_n_unresolved",
        PyArray1::from_owned_array(py, mix_n_unresolved),
    )?;
    dict.set_item(
        "mix_n_curvature_refused",
        PyArray1::from_owned_array(py, mix_n_curvature_refused),
    )?;
    dict.set_item(
        "mix_n_sky_linearization_refused",
        PyArray1::from_owned_array(py, mix_n_sky_linearization_refused),
    )?;
    let joint_list = PyList::empty(py);
    for row in &out_joint_rows {
        match row {
            Some(j) => joint_list.append(packed_joint_to_pydict(py, j)?)?,
            None => joint_list.append(py.None())?,
        }
    }
    dict.set_item("joint", joint_list)?;

    // ── Observation sensitivities: one row per
    // (orbit, observer, epoch). jacobian/hessian are row-major-flattened
    // (6×n_params / 6×n_params²); hessian is None unless a second-order
    // method ran. Empty on the f64-only path. The six observable rows
    // pass through in engine order: range, RA, Dec, and their rates
    // (empyrean::SENSITIVITY_ROW_*, mirrored on the Python side as
    // empyrean.SENSITIVITY_ROW_*); no reorder here. ──
    let ns = eph_result.sensitivity.len();
    let mut s_orbit_id: Vec<String> = Vec::with_capacity(ns);
    let mut s_object_id: Vec<Option<String>> = Vec::with_capacity(ns);
    let mut s_obs_code: Vec<String> = Vec::with_capacity(ns);
    let mut s_epoch: Vec<f64> = Vec::with_capacity(ns);
    // u32 (not u8); PyO3 maps Vec<u8> to Python `bytes`, not a list of ints.
    let mut s_n_params: Vec<u32> = Vec::with_capacity(ns);
    let mut s_jacobian: Vec<Option<Vec<f64>>> = Vec::with_capacity(ns);
    let mut s_hessian: Vec<Option<Vec<f64>>> = Vec::with_capacity(ns);
    for row in &eph_result.sensitivity {
        // Same fabricated-index recovery the entries loop above performs.
        // Without it the sensitivity table carries the C ABI's synthetic
        // `"orbit_{i}"` while the ephemeris table beside it carries the
        // caller's real id, and the documented per-chain filter,
        // `sens.select("orbit_id", oid)`, silently returns an EMPTY table
        // for every real orbit id.
        let user_idx = parse_fabricated_orbit_index(&row.orbit_id);
        s_orbit_id.push(
            user_idx
                .and_then(|j| orbit_ids.get(j).cloned())
                .unwrap_or_else(|| row.orbit_id.clone()),
        );
        s_object_id.push(
            user_idx
                .and_then(|j| object_ids.get(j).cloned())
                .filter(|s| !s.is_empty())
                .or_else(|| row.object_id.clone()),
        );
        s_obs_code.push(row.obs_code.clone());
        s_epoch.push(row.epoch.mjd_tdb().map_err(to_pyerr)?);
        s_n_params.push(row.n_params as u32);
        s_jacobian.push((!row.jacobian.is_empty()).then(|| row.jacobian.clone()));
        s_hessian.push((!row.hessian.is_empty()).then(|| row.hessian.clone()));
    }
    dict.set_item("sensitivity_orbit_id", s_orbit_id)?;
    dict.set_item("sensitivity_object_id", s_object_id)?;
    dict.set_item("sensitivity_obs_code", s_obs_code)?;
    dict.set_item("sensitivity_epoch_mjd_tdb", s_epoch)?;
    dict.set_item("sensitivity_n_params", s_n_params)?;
    dict.set_item("sensitivity_jacobian", s_jacobian)?;
    dict.set_item("sensitivity_hessian", s_hessian)?;

    // Run-level typed generation warnings, engine emission order.
    dict.set_item(
        "warnings",
        warnings::warnings_to_pylist(py, &eph_result.warnings, &orbit_ids)?,
    )?;

    // Per-input-orbit delivery accounting (same channel as `_propagate`).
    // A failed orbit is carried here rather than vanishing from the shorter
    // entry table. Reaches the Python status table.
    dict.set_item(
        "outcomes",
        outcomes_dict(py, &eph_result.outcomes, &orbit_ids, &object_ids)?,
    )?;

    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _get_states
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (target_naif_id, center_naif_id, epochs_mjd_tdb, frame))]
fn _get_states<'py>(
    py: Python<'py>,
    target_naif_id: i32,
    center_naif_id: i32,
    epochs_mjd_tdb: PyReadonlyArray1<'py, f64>,
    frame: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let epochs_arr = epochs_mjd_tdb.as_array().to_owned();
    let epochs_vec: Vec<empyrean::Epoch> = epochs_arr
        .iter()
        .map(|&t| empyrean::Epoch::from_mjd_tdb(t))
        .collect();

    let target = origin_from_naif(target_naif_id)?;
    let center = origin_from_naif(center_naif_id)?;
    let e_frame = empyrean::int_to_frame(frame).map_err(to_pyerr)?;

    let states = py
        .detach(|| ctx.get_states(target, center, &epochs_vec, e_frame))
        .map_err(to_pyerr)?;

    let n = states.len();
    let mut out_epochs = Array1::<f64>::zeros(n);
    let mut out_x = Array1::<f64>::zeros(n);
    let mut out_y = Array1::<f64>::zeros(n);
    let mut out_z = Array1::<f64>::zeros(n);
    let mut out_vx = Array1::<f64>::zeros(n);
    let mut out_vy = Array1::<f64>::zeros(n);
    let mut out_vz = Array1::<f64>::zeros(n);
    let mut out_frames = Array1::<i32>::zeros(n);
    let mut out_origins = Array1::<i32>::zeros(n);

    for (i, state) in states.iter().enumerate() {
        out_epochs[i] = state.epoch.mjd_tdb().map_err(to_pyerr)?;
        out_x[i] = state.position[0];
        out_y[i] = state.position[1];
        out_z[i] = state.position[2];
        out_vx[i] = state.velocity[0];
        out_vy[i] = state.velocity[1];
        out_vz[i] = state.velocity[2];
        out_frames[i] = empyrean::frame_to_int(state.frame);
        out_origins[i] = state.origin.naif_id();
    }

    let dict = PyDict::new(py);
    dict.set_item("epoch", PyArray1::from_owned_array(py, out_epochs))?;
    dict.set_item("x", PyArray1::from_owned_array(py, out_x))?;
    dict.set_item("y", PyArray1::from_owned_array(py, out_y))?;
    dict.set_item("z", PyArray1::from_owned_array(py, out_z))?;
    dict.set_item("vx", PyArray1::from_owned_array(py, out_vx))?;
    dict.set_item("vy", PyArray1::from_owned_array(py, out_vy))?;
    dict.set_item("vz", PyArray1::from_owned_array(py, out_vz))?;
    dict.set_item("frame", PyArray1::from_owned_array(py, out_frames))?;
    dict.set_item("origin", PyArray1::from_owned_array(py, out_origins))?;
    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  Orbit determination helpers
// ══════════════════════════════════════════════════════════

fn nan_to_value(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn build_observations<'py>(
    ctx: &empyrean::Context,
    obs_dict: &Bound<'py, PyDict>,
) -> PyResult<empyrean::Observations> {
    // The ``ades`` key carries optical and radar rows through `read_ades`; the
    // flat-dict path builds the optical rows, and the radar rows come in beside
    // them through `build_observations_with_radar`.
    if let Some(item) = obs_dict.get_item("ades")? {
        let ades: String = item.extract()?;
        return ctx.read_ades(&ades).map_err(to_pyerr);
    }
    let observations = build_observation_vec(obs_dict)?;
    empyrean::Observations::from_array(&observations).map_err(to_pyerr)
}

/// The optical rows of `obs_dict` and the radar rows of `radar_dict` as one
/// observation set, as `_determine` builds it. The legacy `ades` key carries
/// both families through `read_ades`, and a radar dict beside it is refused by
/// name rather than ignored.
fn build_observations_with_radar(
    ctx: &empyrean::Context,
    obs_dict: &Bound<'_, PyDict>,
    radar_dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<empyrean::Observations> {
    if obs_dict.get_item("ades")?.is_some() {
        if radar_dict.is_some() {
            return Err(PyRuntimeError::new_err(
                "radar rows were given beside an ADES document, which carries its own: pass one or the other",
            ));
        }
        return build_observations(ctx, obs_dict);
    }
    let optical = build_observation_vec(obs_dict)?;
    let radar = build_radar_observations(radar_dict)?;
    empyrean::Observations::from_arrays(&optical, &radar).map_err(to_pyerr)
}

/// Build a `Vec<Observation>` from the flat-column optical dict shape.
///
/// Python supplies the deconstructed ADES fields (perm_id / prov_id /
/// stn / obs_time / ra / dec / rms_ra / rms_dec, plus the optional
/// supplementary columns). Splitting this out lets `_determine` combine
/// the optical vec with a radar vec via [`empyrean::Observations::from_arrays`]
/// without a PSV round-trip; `build_observations` (evaluate / refine)
/// uses it for the optical-only path.
fn build_observation_vec(obs_dict: &Bound<'_, PyDict>) -> PyResult<Vec<empyrean::Observation>> {
    fn req_strs(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<Option<String>>> {
        d.get_item(key)?
            .ok_or_else(|| PyRuntimeError::new_err(format!("missing '{key}'")))?
            .extract()
    }

    fn opt_strs(d: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<Option<String>>> {
        match d.get_item(key)? {
            Some(obj) => obj.extract(),
            None => Ok(vec![None; n]),
        }
    }

    fn req_floats<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<PyReadonlyArray1<'py, f64>> {
        d.get_item(key)?
            .ok_or_else(|| PyRuntimeError::new_err(format!("missing '{key}'")))?
            .extract()
    }

    fn opt_floats<'py>(d: &Bound<'py, PyDict>, key: &str, n: usize) -> PyResult<Vec<f64>> {
        match d.get_item(key)? {
            Some(obj) => {
                let arr: PyReadonlyArray1<'_, f64> = obj.extract()?;
                Ok(arr.as_array().to_vec())
            }
            None => Ok(vec![f64::NAN; n]),
        }
    }

    let perm_ids = req_strs(obs_dict, "perm_id")?;
    let prov_ids = req_strs(obs_dict, "prov_id")?;
    let stns: Vec<String> = obs_dict
        .get_item("stn")?
        .ok_or_else(|| PyRuntimeError::new_err("missing 'stn'"))?
        .extract()?;
    let obs_times: Vec<String> = obs_dict
        .get_item("obs_time")?
        .ok_or_else(|| PyRuntimeError::new_err("missing 'obs_time'"))?
        .extract()?;
    let ra = req_floats(obs_dict, "ra")?;
    let dec = req_floats(obs_dict, "dec")?;
    let rms_ra = req_floats(obs_dict, "rms_ra")?;
    let rms_dec = req_floats(obs_dict, "rms_dec")?;

    let n = stns.len();
    let trk_subs = opt_strs(obs_dict, "trk_sub", n)?;
    let modes = opt_strs(obs_dict, "mode", n)?;
    let sys_v = opt_strs(obs_dict, "sys", n)?;
    let ast_cats = opt_strs(obs_dict, "ast_cat", n)?;
    let bands = opt_strs(obs_dict, "band", n)?;
    let phot_cats = opt_strs(obs_dict, "phot_cat", n)?;
    let obs_id_v = opt_strs(obs_dict, "obs_id", n)?;
    let obs_sub_id_v = opt_strs(obs_dict, "obs_sub_id", n)?;
    let trk_id_v = opt_strs(obs_dict, "trk_id", n)?;
    let progs = opt_strs(obs_dict, "prog", n)?;
    let notes_v = opt_strs(obs_dict, "notes", n)?;
    let remarks_v = opt_strs(obs_dict, "remarks", n)?;
    let trk_mpc_v = opt_strs(obs_dict, "trk_mpc", n)?;
    let reference_v = opt_strs(obs_dict, "reference", n)?;
    let disc_v = opt_strs(obs_dict, "disc", n)?;
    let sub_frm_v = opt_strs(obs_dict, "sub_frm", n)?;
    let sub_fmt_v = opt_strs(obs_dict, "sub_fmt", n)?;
    let deprecated_v = opt_strs(obs_dict, "deprecated", n)?;
    let prec_ra_v = opt_floats(obs_dict, "prec_ra", n)?;
    let prec_dec_v = opt_floats(obs_dict, "prec_dec", n)?;
    let unc_time_v = opt_floats(obs_dict, "unc_time", n)?;
    let ctr_v = opt_floats(obs_dict, "ctr", n)?;
    let pos1_v = opt_floats(obs_dict, "pos1", n)?;
    let pos2_v = opt_floats(obs_dict, "pos2", n)?;
    let pos3_v = opt_floats(obs_dict, "pos3", n)?;
    let rms_corr_v = opt_floats(obs_dict, "rms_corr", n)?;
    let rms_time_v = opt_floats(obs_dict, "rms_time", n)?;
    let prec_time_v = opt_floats(obs_dict, "prec_time", n)?;
    let mag_v = opt_floats(obs_dict, "mag", n)?;
    let rms_mag_v = opt_floats(obs_dict, "rms_mag", n)?;
    let phot_ap_v = opt_floats(obs_dict, "phot_ap", n)?;
    let log_snr_v = opt_floats(obs_dict, "log_snr", n)?;
    let seeing_v = opt_floats(obs_dict, "seeing", n)?;
    let exp_v = opt_floats(obs_dict, "exp", n)?;
    let rms_fit_v = opt_floats(obs_dict, "rms_fit", n)?;
    // n_stars: Option<u32> with -1 sentinel (i32 array on the wire)
    let n_stars_v: Vec<i32> = match obs_dict.get_item("n_stars")? {
        Some(obj) => {
            let arr: PyReadonlyArray1<'_, i32> = obj.extract()?;
            arr.as_array().to_vec()
        }
        None => vec![-1; n],
    };

    if perm_ids.len() != n
        || prov_ids.len() != n
        || obs_times.len() != n
        || ra.as_array().len() != n
        || dec.as_array().len() != n
        || rms_ra.as_array().len() != n
        || rms_dec.as_array().len() != n
    {
        return Err(PyRuntimeError::new_err(
            "observations dict has mismatched column lengths",
        ));
    }

    let ra = ra.as_array();
    let dec = dec.as_array();
    let rms_ra = rms_ra.as_array();
    let rms_dec = rms_dec.as_array();

    let nan_to_opt = |v: f64| if v.is_nan() { None } else { Some(v) };
    let s_to_opt = |s: Option<String>| s.filter(|x| !x.is_empty());

    let mut observations = Vec::with_capacity(n);
    for i in 0..n {
        observations.push(empyrean::Observation {
            perm_id: s_to_opt(perm_ids[i].clone()),
            prov_id: s_to_opt(prov_ids[i].clone()),
            trk_sub: s_to_opt(trk_subs[i].clone()),
            obs_id: s_to_opt(obs_id_v[i].clone()),
            obs_sub_id: s_to_opt(obs_sub_id_v[i].clone()),
            trk_id: s_to_opt(trk_id_v[i].clone()),
            obs_code: stns[i].clone(),
            mode: s_to_opt(modes[i].clone()),
            prog: s_to_opt(progs[i].clone()),
            sys: s_to_opt(sys_v[i].clone()),
            ctr: nan_to_opt(ctr_v[i]),
            pos1: nan_to_opt(pos1_v[i]),
            pos2: nan_to_opt(pos2_v[i]),
            pos3: nan_to_opt(pos3_v[i]),
            obs_time: obs_times[i].clone(),
            ra_deg: ra[i],
            dec_deg: dec[i],
            rms_ra_arcsec: rms_ra[i],
            rms_dec_arcsec: rms_dec[i],
            rms_corr: nan_to_opt(rms_corr_v[i]),
            rms_time_s: nan_to_opt(rms_time_v[i]),
            prec_time_microday: nan_to_opt(prec_time_v[i]),
            ast_cat: s_to_opt(ast_cats[i].clone()),
            mag: nan_to_opt(mag_v[i]),
            rms_mag: nan_to_opt(rms_mag_v[i]),
            band: s_to_opt(bands[i].clone()),
            phot_cat: s_to_opt(phot_cats[i].clone()),
            phot_ap: nan_to_opt(phot_ap_v[i]),
            log_snr: nan_to_opt(log_snr_v[i]),
            seeing: nan_to_opt(seeing_v[i]),
            exp: nan_to_opt(exp_v[i]),
            rms_fit: nan_to_opt(rms_fit_v[i]),
            n_stars: if n_stars_v[i] >= 0 {
                Some(n_stars_v[i] as u32)
            } else {
                None
            },
            notes: s_to_opt(notes_v[i].clone()),
            remarks: s_to_opt(remarks_v[i].clone()),
            trk_mpc: s_to_opt(trk_mpc_v[i].clone()),
            prec_ra: nan_to_opt(prec_ra_v[i]),
            prec_dec: nan_to_opt(prec_dec_v[i]),
            unc_time: nan_to_opt(unc_time_v[i]),
            reference: s_to_opt(reference_v[i].clone()),
            disc: s_to_opt(disc_v[i].clone()),
            sub_frm: s_to_opt(sub_frm_v[i].clone()),
            sub_fmt: s_to_opt(sub_fmt_v[i].clone()),
            deprecated: s_to_opt(deprecated_v[i].clone()),
        });
    }
    Ok(observations)
}

/// Build a `Vec<RadarObservation>` from a Python radar dict, the radar
/// analogue of [`build_observations`].
///
/// The dict is the flat-column shape produced by `_radar_to_dict` on the
/// Python side: string column lists (`perm_id`/`prov_id`/`trk_sub`/`trx`/
/// `rcv`/`obs_time`/`observable`/`remarks`) plus float arrays (`delay`/
/// `rms_delay`/`doppler`/`rms_doppler`/`frq`/`log_snr`) and an i8 `com`
/// array. All values are ADES-native (delay in **s**, rmsDelay in **µs**,
/// doppler/rmsDoppler in **Hz**, frq in **MHz**), and no conversion is
/// applied here.
///
/// The `observable` discriminator (`"delay"` / `"doppler"`), *not* a NaN
/// probe, selects the [`RadarMeasurement`] variant, so a genuine 0.0-Hz
/// Doppler is never confused with an absent one. An absent or empty radar
/// dict (`None`, or no `obs_time`) yields an empty `Vec`.
fn build_radar_observations(
    radar_dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<empyrean::RadarObservation>> {
    let Some(radar_dict) = radar_dict else {
        return Ok(Vec::new());
    };

    fn req_strs(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<Option<String>>> {
        d.get_item(key)?
            .ok_or_else(|| PyRuntimeError::new_err(format!("missing radar '{key}'")))?
            .extract()
    }
    fn opt_floats(d: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<f64>> {
        match d.get_item(key)? {
            Some(obj) => {
                let arr: PyReadonlyArray1<'_, f64> = obj.extract()?;
                Ok(arr.as_array().to_vec())
            }
            None => Ok(vec![f64::NAN; n]),
        }
    }

    // `obs_time` is the canonical length anchor (always present per row).
    // An absent `obs_time` key means "no radar table" → empty Vec.
    let obs_times: Vec<String> = match radar_dict.get_item("obs_time")? {
        Some(obj) => obj.extract()?,
        None => return Ok(Vec::new()),
    };
    let n = obs_times.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let observables: Vec<String> = radar_dict
        .get_item("observable")?
        .ok_or_else(|| PyRuntimeError::new_err("missing radar 'observable'"))?
        .extract()?;
    let trx: Vec<String> = radar_dict
        .get_item("trx")?
        .ok_or_else(|| PyRuntimeError::new_err("missing radar 'trx'"))?
        .extract()?;
    let rcv: Vec<String> = radar_dict
        .get_item("rcv")?
        .ok_or_else(|| PyRuntimeError::new_err("missing radar 'rcv'"))?
        .extract()?;
    let perm_ids = req_strs(radar_dict, "perm_id")?;
    let prov_ids = req_strs(radar_dict, "prov_id")?;
    let trk_subs = req_strs(radar_dict, "trk_sub")?;
    let remarks_v = req_strs(radar_dict, "remarks")?;

    let delay_v = opt_floats(radar_dict, "delay", n)?;
    let rms_delay_v = opt_floats(radar_dict, "rms_delay", n)?;
    let doppler_v = opt_floats(radar_dict, "doppler", n)?;
    let rms_doppler_v = opt_floats(radar_dict, "rms_doppler", n)?;
    let frq_v = opt_floats(radar_dict, "frq", n)?;
    let log_snr_v = opt_floats(radar_dict, "log_snr", n)?;
    // `com`: tri-state Option<bool> with -1 sentinel (i8 array on the wire).
    let com_v: Vec<i8> = match radar_dict.get_item("com")? {
        Some(obj) => {
            let arr: PyReadonlyArray1<'_, i8> = obj.extract()?;
            arr.as_array().to_vec()
        }
        None => vec![-1; n],
    };

    if observables.len() != n
        || trx.len() != n
        || rcv.len() != n
        || perm_ids.len() != n
        || prov_ids.len() != n
        || trk_subs.len() != n
        || remarks_v.len() != n
        || com_v.len() != n
    {
        return Err(PyRuntimeError::new_err(
            "radar dict has mismatched column lengths",
        ));
    }

    let s_to_opt = |s: Option<String>| s.filter(|x| !x.is_empty());

    let mut radar = Vec::with_capacity(n);
    for i in 0..n {
        // The `observable` discriminator chooses the variant; it must be
        // one of the two known kinds; there is no silent default.
        let measurement = match observables[i].as_str() {
            "delay" => empyrean::RadarMeasurement::Delay {
                delay_seconds: delay_v[i],
                rms_delay_microseconds: rms_delay_v[i],
            },
            "doppler" => empyrean::RadarMeasurement::Doppler {
                doppler_hz: doppler_v[i],
                rms_doppler_hz: rms_doppler_v[i],
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "radar row {i}: unknown observable '{other}' (expected 'delay' or 'doppler')"
                )));
            }
        };
        let com = match com_v[i] {
            1 => Some(true),
            0 => Some(false),
            _ => None,
        };
        radar.push(empyrean::RadarObservation {
            perm_id: s_to_opt(perm_ids[i].clone()),
            prov_id: s_to_opt(prov_ids[i].clone()),
            trk_sub: s_to_opt(trk_subs[i].clone()),
            trx: trx[i].clone(),
            rcv: rcv[i].clone(),
            obs_time: obs_times[i].clone(),
            measurement,
            frq_mhz: frq_v[i],
            com,
            log_snr: if log_snr_v[i].is_nan() {
                None
            } else {
                Some(log_snr_v[i])
            },
            remarks: s_to_opt(remarks_v[i].clone()),
        });
    }
    Ok(radar)
}

fn build_orbit_from_dict<'py>(orbit_dict: &Bound<'py, PyDict>) -> PyResult<empyrean::Orbit> {
    let epochs_obj = orbit_dict
        .get_item("epochs")?
        .ok_or_else(|| PyRuntimeError::new_err("missing epochs"))?;
    let epochs_arr: PyReadonlyArray1<'_, f64> = epochs_obj.extract()?;
    let epochs = epochs_arr.as_array();

    let elements_obj = orbit_dict
        .get_item("elements")?
        .ok_or_else(|| PyRuntimeError::new_err("missing elements"))?;
    let elements_arr: PyReadonlyArray2<'_, f64> = elements_obj.extract()?;
    let elements = elements_arr.as_array();

    let cov_obj = orbit_dict
        .get_item("covariances")?
        .ok_or_else(|| PyRuntimeError::new_err("missing covariances"))?;
    let cov_arr: PyReadonlyArray3<'_, f64> = cov_obj.extract()?;
    let covariances = cov_arr.as_array();

    let has_cov_obj = orbit_dict
        .get_item("has_covariance")?
        .ok_or_else(|| PyRuntimeError::new_err("missing has_covariance"))?;
    let has_cov_arr: PyReadonlyArray1<'_, bool> = has_cov_obj.extract()?;
    let has_cov = has_cov_arr.as_array();

    let reps_obj = orbit_dict
        .get_item("representations")?
        .ok_or_else(|| PyRuntimeError::new_err("missing representations"))?;
    let reps_arr: PyReadonlyArray1<'_, i32> = reps_obj.extract()?;
    let reps = reps_arr.as_array();

    let frames_obj = orbit_dict
        .get_item("frames")?
        .ok_or_else(|| PyRuntimeError::new_err("missing frames"))?;
    let frames_arr: PyReadonlyArray1<'_, i32> = frames_obj.extract()?;
    let frames = frames_arr.as_array();

    let origins_obj = orbit_dict
        .get_item("origins")?
        .ok_or_else(|| PyRuntimeError::new_err("missing origins"))?;
    let origins_arr: PyReadonlyArray1<'_, i32> = origins_obj.extract()?;
    let origins = origins_arr.as_array();

    if epochs.is_empty() {
        return Err(PyRuntimeError::new_err("orbit dict is empty"));
    }

    // The seed orbit's joint, if it carries one. Only row 0 is read
    // here (this entry point takes a single orbit), but the lists are
    // length-checked against the whole dict so a malformed table is
    // refused rather than partly consumed.
    let joint_in = joint_rows_from_dict(orbit_dict)?;
    joint_in.validate_lengths(epochs.len())?;

    let mut elems = [0.0f64; 6];
    for j in 0..6 {
        elems[j] = elements[[0, j]];
    }
    let covariance = if has_cov[0] {
        let mut cov = [[0.0f64; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                cov[r][c] = covariances[[0, r, c]];
            }
        }
        Some(cov)
    } else {
        None
    };
    let state = empyrean::CoordinateState {
        epoch: empyrean::Epoch::from_mjd_tdb(epochs[0]),
        elements: elems,
        covariance,
        representation: empyrean::int_to_rep(reps[0]).map_err(to_pyerr)?,
        frame: empyrean::int_to_frame(frames[0]).map_err(to_pyerr)?,
        origin: origin_from_naif(origins[0])?,
    };
    // Non-grav (optional): thread the seed orbit's force model so evaluate /
    // refine operate on the actual non-grav (not silently gravity-only), and
    // so a StateAndNonGrav refine keeps its fitted non-grav prior.
    // Missing keys (e.g. an unseeded determine) leave the orbit
    // gravity-only.
    let arr1 = |key: &str| -> PyResult<Option<Vec<f64>>> {
        match orbit_dict.get_item(key)? {
            Some(o) => {
                let a: PyReadonlyArray1<'_, f64> = o.extract()?;
                Ok(Some(a.as_array().to_vec()))
            }
            None => Ok(None),
        }
    };
    // Accumulate the per-orbit non-grav inputs, then hand the whole orbit to
    // the single `assemble_orbit` chokepoint. Gravity-only by default. The
    // coefficient VALUES + their g(r) shape engage when non-zero (the apply
    // case); the fit PRIORS (a declared non-grav covariance or DT
    // value/variance) are read on their own explicit presence so a Marsden /
    // DT solve can be seeded from A1=A2=A3=0. The C ABI then decides non-grav
    // presence via `has_non_grav_covariance` / DT, never value-inferred away.
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let mut g_function = None;
    let mut non_grav_dt = None;
    if let (Some(a1s), Some(a2s), Some(a3s)) = (arr1("a1s")?, arr1("a2s")?, arr1("a3s")?) {
        a1 = a1s[0];
        a2 = a2s[0];
        a3 = a3s[0];
        // g(r) exponents (optional; all-zero = inverse-square default).
        if let (Some(al), Some(r0), Some(m), Some(n), Some(k)) = (
            arr1("ng_alphas")?,
            arr1("ng_r0s")?,
            arr1("ng_ms")?,
            arr1("ng_ns")?,
            arr1("ng_ks")?,
        ) && (al[0] != 0.0 || r0[0] != 0.0 || m[0] != 0.0 || n[0] != 0.0 || k[0] != 0.0)
        {
            g_function = Some((al[0], r0[0], m[0], n[0], k[0]));
        }
        // Thermal-lag dt (optional; NaN sentinel = no delay).
        if let Some(dt) = arr1("non_grav_dts")?
            && dt[0].is_finite()
        {
            non_grav_dt = Some(dt[0]);
        }
    }
    // SRP force slot (optional, independent of the Marsden non-grav above; a
    // State+AMRAT fit has no A1/A2/A3). `has_srp` is the explicit switch; the
    // amrat/cr are read only when it is 1. The AMRAT prior rides the joint.
    let mut srp = None;
    if let Some(has) = orbit_dict.get_item("has_srp")? {
        let has_arr: PyReadonlyArray1<'_, u8> = has.extract()?;
        if has_arr.as_array()[0] != 0 {
            let amrat = arr1("srp_amrat")?.map_or(0.0, |v| v[0]);
            let cr = arr1("srp_cr")?.map_or(0.0, |v| v[0]);
            srp = Some((amrat, cr));
        }
    }
    // Photometry (optional): the (phase function, H, slope1, slope2) quad
    // plus its optional 3×3, decoded through the same shared `phot_at` /
    // `covariance_3x3_at` helpers the batch orbits-table reader uses, so
    // this seam and that one cannot drift. Only row 0 is read (this entry
    // point takes a single orbit). A `None` tag or a non-finite H is "no
    // photometry"; an unrecognized tag is a typed error, never a silent
    // downgrade. Without this the evaluate / refine / visibility seams fed
    // the engine a photometry-less orbit, so apparent magnitude came back
    // NaN and the magnitude gate could never pass.
    let phot_system: Option<String> = match orbit_dict.get_item("phot_system")? {
        Some(obj) => {
            let col: Vec<Option<String>> = obj.extract()?;
            col.into_iter().next().flatten()
        }
        None => None,
    };
    let has_phot_cov_arr: Option<PyReadonlyArray1<bool>> = orbit_dict
        .get_item("has_phot_covariance")?
        .map(|o| o.extract())
        .transpose()?;
    let phot_cov_arr: Option<PyReadonlyArray3<f64>> = orbit_dict
        .get_item("phot_covariance")?
        .map(|o| o.extract())
        .transpose()?;
    let has_phot_cov_owned = has_phot_cov_arr.as_ref().map(|a| a.as_array().to_owned());
    let phot_cov_owned = phot_cov_arr.as_ref().map(|a| a.as_array().to_owned());
    let photometry = phot_at(
        phot_system.as_deref(),
        arr1("phot_h")?.map_or(f64::NAN, |v| v[0]),
        arr1("phot_slope1")?.map_or(0.0, |v| v[0]),
        arr1("phot_slope2")?.map_or(0.0, |v| v[0]),
        covariance_3x3_at(has_phot_cov_owned.as_ref(), phot_cov_owned.as_ref(), 0),
    )?;
    // The object the orbit belongs to, when the table names one: a radar row of
    // another object is refused against it.
    let object_id: Option<String> = match orbit_dict.get_item("object_ids")? {
        Some(v) => v
            .extract::<Vec<String>>()
            .ok()
            .and_then(|ids| ids.into_iter().next())
            .filter(|s| !s.is_empty()),
        None => None,
    };
    // The orbit's burn record, when the caller gave one: a Python
    // `ThrustParams` under the `thrust` key. The fit entry points are the only
    // callers that put it there (`thrust_arcs=`); every other caller of this
    // reader gives no key and the orbit carries no record. The record's own
    // checks (arcs, corrections, frame) are the engine's, by name.
    let thrust = match orbit_dict.get_item("thrust")? {
        Some(obj) if !obj.is_none() => Some(extract_thrust_params(&obj)?),
        _ => None,
    };
    Ok(assemble_orbit(
        None,
        object_id,
        state,
        a1,
        a2,
        a3,
        g_function,
        non_grav_dt,
        photometry,
        thrust,
        srp,
        joint_in.joint_at(0),
    ))
}

/// Map a [`empyrean::RejectionReason`] to a stable wire string for the
/// Python side. Matches the variant naming exactly so Python consumers
/// can pattern-match without going through the integer encoding.
fn rejection_reason_str(r: empyrean::RejectionReason) -> String {
    use empyrean::RejectionReason as R;
    let name = match r {
        R::Accepted => "accepted",
        R::ChiSquared => "chi_squared",
        R::SigmaClip => "sigma_clip",
        R::Adaptive => "adaptive",
        R::UnsupportedObservatory => "unsupported_observatory",
        R::CMC2003 => "cmc2003",
        R::Blunder => "blunder",
        R::RadarObservationsUnsupported => "radar_observations_unsupported",
        R::OccultationObservationsUnsupported => "occultation_observations_unsupported",
        R::OutsideArc => "outside_arc",
        R::NonFiniteChi2 => "non_finite_chi2",
        R::MissingJacobian => "missing_jacobian",
        R::DeprecatedObservation => "deprecated_observation",
        R::SpacecraftKernelMissing => "spacecraft_kernel_missing",
        R::ObserverConstructionFailed => "observer_construction_failed",
        R::NeverAbsorbed => "never_absorbed",
        R::PerObservationSiteRequired => "per_observation_site_required",
        R::NotEvaluated => "not_evaluated",
        R::Unknown(code) => return format!("unknown_{code}"),
    };
    name.to_string()
}

fn add_residuals_to_dict(
    dict: &Bound<'_, PyDict>,
    residuals: &[empyrean::ObservationResidual],
) -> PyResult<()> {
    let py = dict.py();
    let n = residuals.len();

    // Identification
    let mut obs_ids: Vec<String> = Vec::with_capacity(n);
    // The grouping key travels with the row so a batch's residuals live
    // in one table and stay attributable.
    let mut object_ids: Vec<Option<String>> = Vec::with_capacity(n);
    let mut obs_codes: Vec<String> = Vec::with_capacity(n);
    let mut ast_cats: Vec<Option<String>> = Vec::with_capacity(n);
    let mut epochs = Vec::with_capacity(n);
    // Core residuals
    let mut ra_residuals = Vec::with_capacity(n);
    let mut dec_residuals = Vec::with_capacity(n);
    let mut chi2s = Vec::with_capacity(n);
    let mut dofs: Vec<u32> = Vec::with_capacity(n);
    let mut probabilities = Vec::with_capacity(n);
    let mut selecteds = Vec::with_capacity(n);
    // Residual covariance
    let mut residual_cov_ras = Vec::with_capacity(n);
    let mut residual_cov_decs = Vec::with_capacity(n);
    let mut residual_cov_corrs = Vec::with_capacity(n);
    // Rejection
    let mut rejection_reasons: Vec<String> = Vec::with_capacity(n);
    let mut rejection_criterions = Vec::with_capacity(n);
    let mut rejection_thresholds = Vec::with_capacity(n);
    let mut rejection_effective_thresholds = Vec::with_capacity(n);
    let mut rejection_information_losses = Vec::with_capacity(n);
    // Influence
    let mut cooks_distances = Vec::with_capacity(n);
    let mut leverages = Vec::with_capacity(n);
    let mut fractional_informations = Vec::with_capacity(n);
    // Along/cross-track
    let mut along_tracks = Vec::with_capacity(n);
    let mut cross_tracks = Vec::with_capacity(n);
    let mut along_track_errors = Vec::with_capacity(n);
    let mut cross_track_errors = Vec::with_capacity(n);
    let mut track_position_angles = Vec::with_capacity(n);
    let mut influence_information_losses = Vec::with_capacity(n);
    let mut along_cross_covariances = Vec::with_capacity(n);
    // Radar residual block (None on optical rows)
    let mut radar_kinds: Vec<Option<&'static str>> = Vec::with_capacity(n);
    // The reading behind a row's observation type (None unless a VFCC2017
    // rule weighted the row and the row did not state one of the paper's
    // types itself).
    let mut type_readings: Vec<Option<&'static str>> = Vec::with_capacity(n);
    // Radar redundancy numbers and the reason an optical row was not debiased.
    let mut radar_mdbs: Vec<f64> = Vec::with_capacity(n);
    let mut radar_set_stats: Vec<f64> = Vec::with_capacity(n);
    let mut rms_times: Vec<f64> = Vec::with_capacity(n);
    let mut stamp_resolutions: Vec<f64> = Vec::with_capacity(n);
    let mut sigma_ra_pre_timings: Vec<f64> = Vec::with_capacity(n);
    let mut sigma_dec_pre_timings: Vec<f64> = Vec::with_capacity(n);
    let mut sigma_radar_pre_timings: Vec<f64> = Vec::with_capacity(n);
    let mut time_scales: Vec<Option<&'static str>> = Vec::with_capacity(n);
    let mut obs_time_mjds: Vec<f64> = Vec::with_capacity(n);
    let mut not_debiaseds: Vec<Option<&'static str>> = Vec::with_capacity(n);
    // The weight each row was fitted with.
    let mut noise_models: Vec<&'static str> = Vec::with_capacity(n);
    let mut noise_model_nus = Vec::with_capacity(n);
    let mut robust_weights = Vec::with_capacity(n);
    let mut sigma_ra_useds = Vec::with_capacity(n);
    let mut sigma_dec_useds = Vec::with_capacity(n);
    let mut sigma_eff_ras = Vec::with_capacity(n);
    let mut sigma_eff_decs = Vec::with_capacity(n);
    let mut sigma_sources: Vec<&'static str> = Vec::with_capacity(n);
    let mut sigma_scales = Vec::with_capacity(n);
    let mut radar_residuals = Vec::with_capacity(n);
    let mut radar_chi2s = Vec::with_capacity(n);
    let mut radar_dofs: Vec<Option<u32>> = Vec::with_capacity(n);
    let mut radar_probabilities = Vec::with_capacity(n);
    let mut radar_variances = Vec::with_capacity(n);

    for r in residuals {
        obs_ids.push(r.obs_id.clone());
        object_ids.push(r.object_id.clone());
        obs_codes.push(r.obs_code.clone());
        ast_cats.push(r.ast_cat.clone());
        epochs.push(r.epoch.mjd_tdb().map_err(to_pyerr)?);
        ra_residuals.push(r.ra_residual_arcsec);
        dec_residuals.push(r.dec_residual_arcsec);
        chi2s.push(r.chi2);
        dofs.push(r.dof);
        probabilities.push(r.probability);
        selecteds.push(r.selected);
        residual_cov_ras.push(r.residual_cov_ra);
        residual_cov_decs.push(r.residual_cov_dec);
        residual_cov_corrs.push(r.residual_cov_corr);
        rejection_reasons.push(rejection_reason_str(r.rejection_reason));
        rejection_criterions.push(r.rejection_criterion);
        rejection_thresholds.push(r.rejection_threshold);
        rejection_effective_thresholds.push(r.rejection_effective_threshold);
        rejection_information_losses.push(r.rejection_information_loss);
        cooks_distances.push(r.cooks_distance);
        leverages.push(r.leverage);
        fractional_informations.push(r.fractional_information);
        along_tracks.push(r.along_track_arcsec);
        cross_tracks.push(r.cross_track_arcsec);
        along_track_errors.push(r.along_track_error_arcsec);
        cross_track_errors.push(r.cross_track_error_arcsec);
        track_position_angles.push(r.track_position_angle_deg);
        influence_information_losses.push(r.influence_information_loss);
        along_cross_covariances.push(r.along_cross_covariance_arcsec2);
        type_readings.push(r.type_reading.map(|t| t.name()));
        radar_mdbs.push(r.radar_minimal_detectable_bias.unwrap_or(f64::NAN));
        radar_set_stats.push(r.radar_set_statistic.unwrap_or(f64::NAN));
        rms_times.push(r.rms_time_s.unwrap_or(f64::NAN));
        stamp_resolutions.push(r.stamp_resolution_s.unwrap_or(f64::NAN));
        sigma_ra_pre_timings.push(r.sigma_ra_pre_timing_arcsec);
        sigma_dec_pre_timings.push(r.sigma_dec_pre_timing_arcsec);
        sigma_radar_pre_timings.push(r.sigma_radar_pre_timing.unwrap_or(f64::NAN));
        let (scale, mjd) = match r.obs_time {
            Some(empyrean::ObservationStamp::Utc(m)) => (Some("utc"), m),
            Some(empyrean::ObservationStamp::Ut(m)) => (Some("ut"), m),
            None => (None, f64::NAN),
        };
        time_scales.push(scale);
        obs_time_mjds.push(mjd);
        not_debiaseds.push(r.not_debiased.map(|t| t.name()));
        noise_models.push(r.noise_model.name());
        noise_model_nus.push(r.noise_model.nu());
        robust_weights.push(r.robust_weight);
        sigma_ra_useds.push(r.sigma_ra_used_arcsec);
        sigma_dec_useds.push(r.sigma_dec_used_arcsec);
        sigma_eff_ras.push(r.sigma_eff_ra_arcsec);
        sigma_eff_decs.push(r.sigma_eff_dec_arcsec);
        sigma_sources.push(r.sigma_source.name());
        sigma_scales.push(r.sigma_scale_applied);
        radar_kinds.push(r.radar.as_ref().map(|x| match x.kind {
            empyrean::RadarResidualKind::Delay => "delay",
            empyrean::RadarResidualKind::Doppler => "doppler",
        }));
        radar_residuals.push(r.radar.as_ref().map(|x| x.residual).unwrap_or(f64::NAN));
        radar_chi2s.push(r.radar.as_ref().map(|x| x.chi2).unwrap_or(f64::NAN));
        radar_dofs.push(r.radar.as_ref().map(|x| x.dof));
        radar_probabilities.push(r.radar.as_ref().map(|x| x.probability).unwrap_or(f64::NAN));
        radar_variances.push(
            r.radar
                .as_ref()
                .and_then(|x| x.variance)
                .unwrap_or(f64::NAN),
        );
    }

    dict.set_item("obs_ids", obs_ids)?;
    dict.set_item("object_ids", object_ids)?;
    dict.set_item("obs_codes", obs_codes)?;
    dict.set_item("ast_cats", ast_cats)?;
    dict.set_item("obs_epochs", PyArray1::from_vec(py, epochs))?;
    dict.set_item("ra_residuals", PyArray1::from_vec(py, ra_residuals))?;
    dict.set_item("dec_residuals", PyArray1::from_vec(py, dec_residuals))?;
    dict.set_item("chi2s", PyArray1::from_vec(py, chi2s))?;
    dict.set_item("dofs", PyArray1::from_vec(py, dofs))?;
    dict.set_item("probabilities", PyArray1::from_vec(py, probabilities))?;
    dict.set_item("selecteds", PyArray1::from_vec(py, selecteds))?;
    dict.set_item("residual_cov_ras", PyArray1::from_vec(py, residual_cov_ras))?;
    dict.set_item(
        "residual_cov_decs",
        PyArray1::from_vec(py, residual_cov_decs),
    )?;
    dict.set_item(
        "residual_cov_corrs",
        PyArray1::from_vec(py, residual_cov_corrs),
    )?;
    dict.set_item("rejection_reasons", rejection_reasons)?;
    dict.set_item(
        "rejection_criterions",
        PyArray1::from_vec(py, rejection_criterions),
    )?;
    dict.set_item(
        "rejection_thresholds",
        PyArray1::from_vec(py, rejection_thresholds),
    )?;
    dict.set_item(
        "rejection_effective_thresholds",
        PyArray1::from_vec(py, rejection_effective_thresholds),
    )?;
    dict.set_item(
        "rejection_information_losses",
        PyArray1::from_vec(py, rejection_information_losses),
    )?;
    dict.set_item("cooks_distances", PyArray1::from_vec(py, cooks_distances))?;
    dict.set_item("leverages", PyArray1::from_vec(py, leverages))?;
    dict.set_item(
        "fractional_informations",
        PyArray1::from_vec(py, fractional_informations),
    )?;
    dict.set_item("along_tracks", PyArray1::from_vec(py, along_tracks))?;
    dict.set_item("cross_tracks", PyArray1::from_vec(py, cross_tracks))?;
    dict.set_item(
        "along_track_errors",
        PyArray1::from_vec(py, along_track_errors),
    )?;
    dict.set_item(
        "cross_track_errors",
        PyArray1::from_vec(py, cross_track_errors),
    )?;
    dict.set_item(
        "track_position_angles",
        PyArray1::from_vec(py, track_position_angles),
    )?;
    dict.set_item(
        "influence_information_losses",
        PyArray1::from_vec(py, influence_information_losses),
    )?;
    dict.set_item(
        "along_cross_covariances",
        PyArray1::from_vec(py, along_cross_covariances),
    )?;
    dict.set_item("radar_kinds", radar_kinds)?;
    dict.set_item("type_readings", type_readings)?;
    dict.set_item(
        "radar_minimal_detectable_biases",
        PyArray1::from_vec(py, radar_mdbs),
    )?;
    dict.set_item(
        "radar_set_statistics",
        PyArray1::from_vec(py, radar_set_stats),
    )?;
    dict.set_item("rms_time_s", PyArray1::from_vec(py, rms_times))?;
    dict.set_item(
        "stamp_resolution_s",
        PyArray1::from_vec(py, stamp_resolutions),
    )?;
    dict.set_item(
        "sigma_ra_pre_timing",
        PyArray1::from_vec(py, sigma_ra_pre_timings),
    )?;
    dict.set_item(
        "sigma_dec_pre_timing",
        PyArray1::from_vec(py, sigma_dec_pre_timings),
    )?;
    dict.set_item(
        "sigma_radar_pre_timing",
        PyArray1::from_vec(py, sigma_radar_pre_timings),
    )?;
    dict.set_item("time_scales", time_scales)?;
    dict.set_item("obs_time_mjds", PyArray1::from_vec(py, obs_time_mjds))?;
    dict.set_item("not_debiased", not_debiaseds)?;
    dict.set_item("noise_models", noise_models)?;
    dict.set_item("noise_model_nus", PyArray1::from_vec(py, noise_model_nus))?;
    dict.set_item("robust_weights", PyArray1::from_vec(py, robust_weights))?;
    dict.set_item("sigma_ra_used", PyArray1::from_vec(py, sigma_ra_useds))?;
    dict.set_item("sigma_dec_used", PyArray1::from_vec(py, sigma_dec_useds))?;
    dict.set_item("sigma_eff_ra", PyArray1::from_vec(py, sigma_eff_ras))?;
    dict.set_item("sigma_eff_dec", PyArray1::from_vec(py, sigma_eff_decs))?;
    dict.set_item("sigma_sources", sigma_sources)?;
    dict.set_item("sigma_scales", PyArray1::from_vec(py, sigma_scales))?;
    dict.set_item("radar_residuals", PyArray1::from_vec(py, radar_residuals))?;
    dict.set_item("radar_chi2s", PyArray1::from_vec(py, radar_chi2s))?;
    dict.set_item("radar_dofs", radar_dofs)?;
    dict.set_item(
        "radar_probabilities",
        PyArray1::from_vec(py, radar_probabilities),
    )?;
    dict.set_item("radar_variances", PyArray1::from_vec(py, radar_variances))?;
    Ok(())
}

/// The not-debiased counts as a list of `{reason, n_obs}` dicts.
fn not_debiased_counts_to_pylist<'py>(
    py: Python<'py>,
    counts: &[empyrean::NotDebiasedCount],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for c in counts {
        let d = PyDict::new(py);
        d.set_item("reason", c.reason.name())?;
        d.set_item("n_obs", c.n_obs)?;
        list.append(d)?;
    }
    Ok(list)
}

fn add_summary_to_dict(
    dict: &Bound<'_, PyDict>,
    summary: &empyrean::ResidualSummary,
    prefix: &str,
) -> PyResult<()> {
    dict.set_item(format!("{prefix}num_obs"), summary.num_obs)?;
    dict.set_item(format!("{prefix}num_selected"), summary.num_selected)?;
    dict.set_item(format!("{prefix}num_rejected"), summary.num_rejected)?;
    dict.set_item(format!("{prefix}chi2"), summary.chi2)?;
    dict.set_item(format!("{prefix}dof"), summary.dof)?;
    dict.set_item(format!("{prefix}reduced_chi2"), summary.reduced_chi2)?;
    dict.set_item(format!("{prefix}rms_ra"), summary.rms_ra_arcsec)?;
    dict.set_item(format!("{prefix}rms_dec"), summary.rms_dec_arcsec)?;
    dict.set_item(format!("{prefix}rms_combined"), summary.rms_combined_arcsec)?;
    dict.set_item(format!("{prefix}weighted_rms_ra"), summary.weighted_rms_ra)?;
    dict.set_item(
        format!("{prefix}weighted_rms_dec"),
        summary.weighted_rms_dec,
    )?;
    dict.set_item(
        format!("{prefix}weighted_rms_combined"),
        summary.weighted_rms_combined,
    )?;
    dict.set_item(format!("{prefix}mean_ra"), summary.mean_ra_arcsec)?;
    dict.set_item(format!("{prefix}mean_dec"), summary.mean_dec_arcsec)?;
    dict.set_item(format!("{prefix}std_ra"), summary.std_ra_arcsec)?;
    dict.set_item(format!("{prefix}std_dec"), summary.std_dec_arcsec)?;
    dict.set_item(
        format!("{prefix}rms_along_track"),
        summary.rms_along_track_arcsec,
    )?;
    dict.set_item(
        format!("{prefix}rms_cross_track"),
        summary.rms_cross_track_arcsec,
    )?;
    dict.set_item(format!("{prefix}optical_chi2"), summary.optical_chi2)?;
    dict.set_item(format!("{prefix}optical_dof"), summary.optical_dof)?;
    dict.set_item(
        format!("{prefix}optical_effective_dof"),
        summary.optical_effective_dof,
    )?;
    dict.set_item(
        format!("{prefix}optical_reduced_chi2"),
        summary.optical_reduced_chi2,
    )?;
    dict.set_item(
        format!("{prefix}optical_noise_dof"),
        summary.optical_noise_dof,
    )?;
    dict.set_item(
        format!("{prefix}optical_noise_reduced_chi2"),
        summary.optical_noise_reduced_chi2,
    )?;
    dict.set_item(format!("{prefix}radar_chi2"), summary.radar_chi2)?;
    dict.set_item(
        format!("{prefix}num_radar_selected"),
        summary.num_radar_selected,
    )?;
    dict.set_item(
        format!("{prefix}num_radar_rejected"),
        summary.num_radar_rejected,
    )?;
    dict.set_item(
        format!("{prefix}radar_effective_dof"),
        summary.radar_effective_dof,
    )?;
    Ok(())
}

fn add_acceptability_to_dict(
    dict: &Bound<'_, PyDict>,
    acc: &empyrean::AcceptabilityReport,
    prefix: &str,
) -> PyResult<()> {
    dict.set_item(format!("{prefix}fit_acceptable"), acc.fit_acceptable)?;
    dict.set_item(
        format!("{prefix}extrapolation_acceptable"),
        acc.extrapolation_acceptable,
    )?;
    dict.set_item(format!("{prefix}converged_ok"), acc.converged_ok)?;
    dict.set_item(format!("{prefix}reduced_chi2_ok"), acc.reduced_chi2_ok)?;
    dict.set_item(
        format!("{prefix}reduced_chi2_value"),
        acc.reduced_chi2_value,
    )?;
    dict.set_item(
        format!("{prefix}reduced_chi2_threshold"),
        acc.reduced_chi2_threshold,
    )?;
    dict.set_item(format!("{prefix}rms_ok"), acc.rms_ok)?;
    dict.set_item(format!("{prefix}rms_value_arcsec"), acc.rms_value_arcsec)?;
    dict.set_item(
        format!("{prefix}rms_threshold_arcsec"),
        acc.rms_threshold_arcsec,
    )?;
    dict.set_item(
        format!("{prefix}residual_isotropy_ok"),
        acc.residual_isotropy_ok,
    )?;
    dict.set_item(format!("{prefix}at_ct_ratio_value"), acc.at_ct_ratio_value)?;
    dict.set_item(
        format!("{prefix}at_ct_ratio_threshold"),
        acc.at_ct_ratio_threshold,
    )?;
    dict.set_item(format!("{prefix}covariance_ok"), acc.covariance_ok)?;
    dict.set_item(format!("{prefix}arc_coverage_ok"), acc.arc_coverage_ok)?;
    dict.set_item(format!("{prefix}arc_days_value"), acc.arc_days_value)?;
    dict.set_item(
        format!("{prefix}arc_days_threshold"),
        acc.arc_days_threshold,
    )?;
    dict.set_item(
        format!("{prefix}fractional_sigma_a_ok"),
        acc.fractional_sigma_a_ok,
    )?;
    dict.set_item(
        format!("{prefix}fractional_sigma_a_value"),
        acc.fractional_sigma_a_value,
    )?;
    dict.set_item(
        format!("{prefix}fractional_sigma_a_threshold"),
        acc.fractional_sigma_a_threshold,
    )?;
    dict.set_item(
        format!("{prefix}selection_fraction_ok"),
        acc.selection_fraction_ok,
    )?;
    dict.set_item(
        format!("{prefix}selection_fraction_value"),
        acc.selection_fraction_value,
    )?;
    dict.set_item(
        format!("{prefix}selection_fraction_threshold"),
        acc.selection_fraction_threshold,
    )?;
    dict.set_item(
        format!("{prefix}selected_arc_coverage_ok"),
        acc.selected_arc_coverage_ok,
    )?;
    dict.set_item(
        format!("{prefix}selected_arc_days_value"),
        acc.selected_arc_days_value,
    )?;
    dict.set_item(
        format!("{prefix}selected_arc_fraction_value"),
        acc.selected_arc_fraction_value,
    )?;
    dict.set_item(
        format!("{prefix}selected_arc_fraction_threshold"),
        acc.selected_arc_fraction_threshold,
    )?;
    dict.set_item(format!("{prefix}trailing_gap_ok"), acc.trailing_gap_ok)?;
    dict.set_item(
        format!("{prefix}trailing_gap_days_value"),
        acc.trailing_gap_days_value,
    )?;
    dict.set_item(
        format!("{prefix}trailing_gap_threshold"),
        acc.trailing_gap_threshold,
    )?;
    // Tri-state: omitted entirely when no radar contributed, so "no
    // radar" can never be read as "radar failed".
    if let Some(v) = acc.radar_fit_ok {
        dict.set_item(format!("{prefix}radar_fit_ok"), v)?;
    }
    dict.set_item(
        format!("{prefix}residuals_acceptable"),
        acc.residuals_acceptable,
    )?;
    dict.set_item(format!("{prefix}kept_coverage_ok"), acc.kept_coverage_ok)?;
    dict.set_item(
        format!("{prefix}kept_coverage_value"),
        acc.kept_coverage_value,
    )?;
    dict.set_item(
        format!("{prefix}kept_coverage_threshold"),
        acc.kept_coverage_threshold,
    )?;
    Ok(())
}

fn add_propagated_to_dict(
    dict: &Bound<'_, PyDict>,
    orbit_id: &str,
    object_id: &str,
    state: &empyrean::PropagatedState,
    prefix: &str,
) -> PyResult<()> {
    dict.set_item(format!("{prefix}orbit_id"), orbit_id)?;
    dict.set_item(format!("{prefix}object_id"), object_id)?;
    dict.set_item(
        format!("{prefix}epoch"),
        state.epoch.mjd_tdb().map_err(to_pyerr)?,
    )?;
    dict.set_item(format!("{prefix}x"), state.position[0])?;
    dict.set_item(format!("{prefix}y"), state.position[1])?;
    dict.set_item(format!("{prefix}z"), state.position[2])?;
    dict.set_item(format!("{prefix}vx"), state.velocity[0])?;
    dict.set_item(format!("{prefix}vy"), state.velocity[1])?;
    dict.set_item(format!("{prefix}vz"), state.velocity[2])?;
    dict.set_item(
        format!("{prefix}frame"),
        empyrean::frame_to_int(state.frame),
    )?;
    dict.set_item(format!("{prefix}origin"), state.origin.naif_id())?;
    if let Some(c) = &state.covariance {
        let mut flat = Vec::with_capacity(36);
        for r in 0..6 {
            for col in 0..6 {
                flat.push(c[r][col]);
            }
        }
        dict.set_item(format!("{prefix}covariance"), flat)?;
    }
    Ok(())
}

// ══════════════════════════════════════════════════════════
//  _read_ades
// ══════════════════════════════════════════════════════════

#[pyfunction]
fn _read_ades<'py>(py: Python<'py>, path_or_content: &str) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let observations = ctx.read_ades(path_or_content).map_err(to_pyerr)?;

    let n = observations.len();
    let mut perm_ids: Vec<String> = Vec::with_capacity(n);
    let mut prov_ids: Vec<String> = Vec::with_capacity(n);
    let mut trk_subs: Vec<String> = Vec::with_capacity(n);
    let mut obs_ids: Vec<String> = Vec::with_capacity(n);
    let mut obs_sub_ids: Vec<String> = Vec::with_capacity(n);
    let mut trk_ids: Vec<String> = Vec::with_capacity(n);
    let mut stns: Vec<String> = Vec::with_capacity(n);
    let mut modes: Vec<String> = Vec::with_capacity(n);
    let mut progs: Vec<String> = Vec::with_capacity(n);
    let mut sys_v: Vec<String> = Vec::with_capacity(n);
    let mut ctr_arr = Vec::with_capacity(n);
    let mut pos1_arr = Vec::with_capacity(n);
    let mut pos2_arr = Vec::with_capacity(n);
    let mut pos3_arr = Vec::with_capacity(n);
    let mut obs_times: Vec<String> = Vec::with_capacity(n);
    let mut ra_arr = Vec::with_capacity(n);
    let mut dec_arr = Vec::with_capacity(n);
    let mut rms_ra_arr = Vec::with_capacity(n);
    let mut rms_dec_arr = Vec::with_capacity(n);
    let mut rms_corr_arr = Vec::with_capacity(n);
    let mut rms_time_arr = Vec::with_capacity(n);
    let mut prec_time_arr = Vec::with_capacity(n);
    let mut trk_mpcs: Vec<String> = Vec::with_capacity(n);
    let mut prec_ra_arr = Vec::with_capacity(n);
    let mut prec_dec_arr = Vec::with_capacity(n);
    let mut unc_time_arr = Vec::with_capacity(n);
    let mut references: Vec<String> = Vec::with_capacity(n);
    let mut discs: Vec<String> = Vec::with_capacity(n);
    let mut sub_frms: Vec<String> = Vec::with_capacity(n);
    let mut sub_fmts: Vec<String> = Vec::with_capacity(n);
    let mut deprecateds: Vec<String> = Vec::with_capacity(n);
    let mut ast_cats: Vec<String> = Vec::with_capacity(n);
    let mut mag_arr = Vec::with_capacity(n);
    let mut rms_mag_arr = Vec::with_capacity(n);
    let mut bands: Vec<String> = Vec::with_capacity(n);
    let mut phot_cats: Vec<String> = Vec::with_capacity(n);
    let mut phot_ap_arr = Vec::with_capacity(n);
    let mut log_snr_arr = Vec::with_capacity(n);
    let mut seeing_arr = Vec::with_capacity(n);
    let mut exp_arr = Vec::with_capacity(n);
    let mut rms_fit_arr = Vec::with_capacity(n);
    let mut n_stars_arr = Vec::with_capacity(n);
    let mut notes_v: Vec<String> = Vec::with_capacity(n);
    let mut remarks_v: Vec<String> = Vec::with_capacity(n);

    let opt_to_nan = |v: Option<f64>| v.unwrap_or(f64::NAN);

    for obs in observations.iter() {
        perm_ids.push(obs.perm_id.unwrap_or_default());
        prov_ids.push(obs.prov_id.unwrap_or_default());
        trk_subs.push(obs.trk_sub.unwrap_or_default());
        obs_ids.push(obs.obs_id.unwrap_or_default());
        obs_sub_ids.push(obs.obs_sub_id.unwrap_or_default());
        trk_ids.push(obs.trk_id.unwrap_or_default());
        stns.push(obs.obs_code);
        modes.push(obs.mode.unwrap_or_default());
        progs.push(obs.prog.unwrap_or_default());
        sys_v.push(obs.sys.unwrap_or_default());
        ctr_arr.push(opt_to_nan(obs.ctr));
        pos1_arr.push(opt_to_nan(obs.pos1));
        pos2_arr.push(opt_to_nan(obs.pos2));
        pos3_arr.push(opt_to_nan(obs.pos3));
        obs_times.push(obs.obs_time);
        ra_arr.push(obs.ra_deg);
        dec_arr.push(obs.dec_deg);
        rms_ra_arr.push(obs.rms_ra_arcsec);
        rms_dec_arr.push(obs.rms_dec_arcsec);
        rms_corr_arr.push(opt_to_nan(obs.rms_corr));
        rms_time_arr.push(opt_to_nan(obs.rms_time_s));
        prec_time_arr.push(opt_to_nan(obs.prec_time_microday));
        ast_cats.push(obs.ast_cat.unwrap_or_default());
        mag_arr.push(opt_to_nan(obs.mag));
        rms_mag_arr.push(opt_to_nan(obs.rms_mag));
        bands.push(obs.band.unwrap_or_default());
        phot_cats.push(obs.phot_cat.unwrap_or_default());
        phot_ap_arr.push(opt_to_nan(obs.phot_ap));
        log_snr_arr.push(opt_to_nan(obs.log_snr));
        seeing_arr.push(opt_to_nan(obs.seeing));
        exp_arr.push(opt_to_nan(obs.exp));
        rms_fit_arr.push(opt_to_nan(obs.rms_fit));
        n_stars_arr.push(obs.n_stars.map(|v| v as i32).unwrap_or(-1));
        notes_v.push(obs.notes.unwrap_or_default());
        remarks_v.push(obs.remarks.unwrap_or_default());
        trk_mpcs.push(obs.trk_mpc.unwrap_or_default());
        prec_ra_arr.push(opt_to_nan(obs.prec_ra));
        prec_dec_arr.push(opt_to_nan(obs.prec_dec));
        unc_time_arr.push(opt_to_nan(obs.unc_time));
        references.push(obs.reference.unwrap_or_default());
        discs.push(obs.disc.unwrap_or_default());
        sub_frms.push(obs.sub_frm.unwrap_or_default());
        sub_fmts.push(obs.sub_fmt.unwrap_or_default());
        deprecateds.push(obs.deprecated.unwrap_or_default());
    }

    let dict = PyDict::new(py);
    dict.set_item("perm_id", perm_ids)?;
    dict.set_item("prov_id", prov_ids)?;
    dict.set_item("trk_sub", trk_subs)?;
    dict.set_item("obs_id", obs_ids)?;
    dict.set_item("obs_sub_id", obs_sub_ids)?;
    dict.set_item("trk_id", trk_ids)?;
    dict.set_item("stn", stns)?;
    dict.set_item("mode", modes)?;
    dict.set_item("prog", progs)?;
    dict.set_item("sys", sys_v)?;
    dict.set_item("ctr", PyArray1::from_vec(py, ctr_arr))?;
    dict.set_item("pos1", PyArray1::from_vec(py, pos1_arr))?;
    dict.set_item("pos2", PyArray1::from_vec(py, pos2_arr))?;
    dict.set_item("pos3", PyArray1::from_vec(py, pos3_arr))?;
    dict.set_item("obs_time", obs_times)?;
    dict.set_item("ra", PyArray1::from_vec(py, ra_arr))?;
    dict.set_item("dec", PyArray1::from_vec(py, dec_arr))?;
    dict.set_item("rms_ra", PyArray1::from_vec(py, rms_ra_arr))?;
    dict.set_item("rms_dec", PyArray1::from_vec(py, rms_dec_arr))?;
    dict.set_item("rms_corr", PyArray1::from_vec(py, rms_corr_arr))?;
    dict.set_item("rms_time", PyArray1::from_vec(py, rms_time_arr))?;
    dict.set_item("prec_time", PyArray1::from_vec(py, prec_time_arr))?;
    dict.set_item("ast_cat", ast_cats)?;
    dict.set_item("mag", PyArray1::from_vec(py, mag_arr))?;
    dict.set_item("rms_mag", PyArray1::from_vec(py, rms_mag_arr))?;
    dict.set_item("band", bands)?;
    dict.set_item("phot_cat", phot_cats)?;
    dict.set_item("phot_ap", PyArray1::from_vec(py, phot_ap_arr))?;
    dict.set_item("log_snr", PyArray1::from_vec(py, log_snr_arr))?;
    dict.set_item("seeing", PyArray1::from_vec(py, seeing_arr))?;
    dict.set_item("exp", PyArray1::from_vec(py, exp_arr))?;
    dict.set_item("rms_fit", PyArray1::from_vec(py, rms_fit_arr))?;
    dict.set_item("n_stars", PyArray1::from_vec(py, n_stars_arr))?;
    dict.set_item("notes", notes_v)?;
    dict.set_item("remarks", remarks_v)?;
    dict.set_item("trk_mpc", trk_mpcs)?;
    dict.set_item("prec_ra", PyArray1::from_vec(py, prec_ra_arr))?;
    dict.set_item("prec_dec", PyArray1::from_vec(py, prec_dec_arr))?;
    dict.set_item("unc_time", PyArray1::from_vec(py, unc_time_arr))?;
    dict.set_item("reference", references)?;
    dict.set_item("disc", discs)?;
    dict.set_item("sub_frm", sub_frms)?;
    dict.set_item("sub_fmt", sub_fmts)?;
    dict.set_item("deprecated", deprecateds)?;

    // ── Radar table (nested under "radar") ───────────────────────────
    // Parallel to the optical columns above: ADES models radar as its
    // own table. The `observable` discriminator ("delay" / "doppler")
    // crosses the boundary explicitly so a 0.0-Hz Doppler is never
    // mistaken for an absent one. Values stay ADES-native (delay s,
    // rmsDelay µs, doppler/rmsDoppler Hz, frq MHz); no conversion.
    dict.set_item("radar", radar_table_to_pydict(py, &observations.radar())?)?;

    Ok(dict)
}

/// Materialize a slice of [`empyrean::RadarObservation`] into a flat
/// column-array [`PyDict`] mirroring the optical `_read_ades` shape and
/// the keys [`build_radar_observations`] decodes.
fn radar_table_to_pydict<'py>(
    py: Python<'py>,
    radar: &[empyrean::RadarObservation],
) -> PyResult<Bound<'py, PyDict>> {
    let n = radar.len();
    let mut perm_ids: Vec<String> = Vec::with_capacity(n);
    let mut prov_ids: Vec<String> = Vec::with_capacity(n);
    let mut trk_subs: Vec<String> = Vec::with_capacity(n);
    let mut trx_v: Vec<String> = Vec::with_capacity(n);
    let mut rcv_v: Vec<String> = Vec::with_capacity(n);
    let mut obs_times: Vec<String> = Vec::with_capacity(n);
    let mut observables: Vec<&'static str> = Vec::with_capacity(n);
    let mut delay_arr = Vec::with_capacity(n);
    let mut rms_delay_arr = Vec::with_capacity(n);
    let mut doppler_arr = Vec::with_capacity(n);
    let mut rms_doppler_arr = Vec::with_capacity(n);
    let mut frq_arr = Vec::with_capacity(n);
    let mut com_arr: Vec<i8> = Vec::with_capacity(n);
    let mut log_snr_arr = Vec::with_capacity(n);
    let mut remarks_v: Vec<String> = Vec::with_capacity(n);

    for obs in radar {
        perm_ids.push(obs.perm_id.clone().unwrap_or_default());
        prov_ids.push(obs.prov_id.clone().unwrap_or_default());
        trk_subs.push(obs.trk_sub.clone().unwrap_or_default());
        trx_v.push(obs.trx.clone());
        rcv_v.push(obs.rcv.clone());
        obs_times.push(obs.obs_time.clone());
        // The inactive value pair is NaN; the `observable` discriminator
        // (not the NaN) is what carries the choice across the boundary.
        match &obs.measurement {
            empyrean::RadarMeasurement::Delay {
                delay_seconds,
                rms_delay_microseconds,
            } => {
                observables.push("delay");
                delay_arr.push(*delay_seconds);
                rms_delay_arr.push(*rms_delay_microseconds);
                doppler_arr.push(f64::NAN);
                rms_doppler_arr.push(f64::NAN);
            }
            empyrean::RadarMeasurement::Doppler {
                doppler_hz,
                rms_doppler_hz,
            } => {
                observables.push("doppler");
                delay_arr.push(f64::NAN);
                rms_delay_arr.push(f64::NAN);
                doppler_arr.push(*doppler_hz);
                rms_doppler_arr.push(*rms_doppler_hz);
            }
        }
        frq_arr.push(obs.frq_mhz);
        com_arr.push(match obs.com {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        });
        log_snr_arr.push(obs.log_snr.unwrap_or(f64::NAN));
        remarks_v.push(obs.remarks.clone().unwrap_or_default());
    }

    let radar_dict = PyDict::new(py);
    radar_dict.set_item("perm_id", perm_ids)?;
    radar_dict.set_item("prov_id", prov_ids)?;
    radar_dict.set_item("trk_sub", trk_subs)?;
    radar_dict.set_item("trx", trx_v)?;
    radar_dict.set_item("rcv", rcv_v)?;
    radar_dict.set_item("obs_time", obs_times)?;
    radar_dict.set_item("observable", observables)?;
    radar_dict.set_item("delay", PyArray1::from_vec(py, delay_arr))?;
    radar_dict.set_item("rms_delay", PyArray1::from_vec(py, rms_delay_arr))?;
    radar_dict.set_item("doppler", PyArray1::from_vec(py, doppler_arr))?;
    radar_dict.set_item("rms_doppler", PyArray1::from_vec(py, rms_doppler_arr))?;
    radar_dict.set_item("frq", PyArray1::from_vec(py, frq_arr))?;
    radar_dict.set_item("com", PyArray1::from_vec(py, com_arr))?;
    radar_dict.set_item("log_snr", PyArray1::from_vec(py, log_snr_arr))?;
    radar_dict.set_item("remarks", remarks_v)?;
    Ok(radar_dict)
}

// ══════════════════════════════════════════════════════════
//  _determine
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (obs_dict, config_dict, initial_orbits_dict = None, radar_dict = None, builtsystem = None))]
fn _determine<'py>(
    py: Python<'py>,
    obs_dict: &Bound<'py, PyDict>,
    config_dict: &Bound<'py, PyDict>,
    initial_orbits_dict: Option<&Bound<'py, PyDict>>,
    radar_dict: Option<&Bound<'py, PyDict>>,
    // Optional reusable pre-built force-model handle, exactly as on
    // `_propagate` / `_generate_ephemeris`. When present the fit runs
    // through the frozen handle, validated by key and by source-data
    // identity on every call, a mismatch being a loud, distinct error
    // rather than a silent per-solve rebuild. Bit-identical to the
    // handle-less path on a matching key; only *when* the force model is
    // assembled differs.
    builtsystem: Option<Py<PyBuiltSystem>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    // The legacy ``ades`` key path carries both optical and radar through
    // `read_ades`; the flat-dict path builds the optical vec here and
    // combines it with the radar vec via `Observations::from_arrays`.
    let observations = build_observations_with_radar(ctx, obs_dict, radar_dict)?;

    let initial_orbits: Option<Vec<empyrean::Orbit>> = if let Some(init_dict) = initial_orbits_dict
    {
        let mut orbits = Vec::with_capacity(init_dict.len());
        for (_, value) in init_dict.iter() {
            let orbit_py_dict: Bound<'py, PyDict> = value.extract()?;
            orbits.push(build_orbit_from_dict(&orbit_py_dict)?);
        }
        Some(orbits)
    } else {
        None
    };

    let od_config = build_od_config_from_dict(config_dict)?;
    let handle_ref: Option<&empyrean::BuiltSystem> = builtsystem.as_ref().map(|b| &b.get().inner);
    let batch = py.detach(|| match handle_ref {
        Some(h) => h
            .determine(ctx, &observations, initial_orbits.as_deref(), &od_config)
            .map_err(builtsystem_guard_err),
        None => ctx
            .determine(&observations, initial_orbits.as_deref(), &od_config)
            .map_err(err_to_pyerr),
    })?;

    // Batch-first: one entry per ADES object, delivered or failed. A
    // failed object is an entry with `delivered = False` and an `error`,
    // never a missing entry; Python assembles the tables from this.
    let out = PyDict::new(py);
    let objects = PyList::empty(py);
    for entry in batch.iter() {
        let item = match &entry.outcome {
            Ok(fit) => {
                let d = determine_result_to_pydict(py, fit)?;
                d.set_item("delivered", true)?;
                d
            }
            Err(failure) => {
                let d = PyDict::new(py);
                d.set_item("delivered", false)?;
                d.set_item("error", &failure.message)?;
                d.set_item("error_kind", determine_failure_kind_str(failure.kind))?;
                match &failure.iod_error {
                    Some(cause) => d.set_item("iod_error", iod_error_to_pydict(py, cause)?)?,
                    None => d.set_item("iod_error", py.None())?,
                }
                match &failure.od_detail {
                    Some(detail) => d.set_item("od_detail", od_detail_to_pydict(py, detail)?)?,
                    None => d.set_item("od_detail", py.None())?,
                }
                match &failure.category {
                    Some(c) => {
                        let cd = PyDict::new(py);
                        cd.set_item("name", c.name())?;
                        cd.set_item("code", c.error_code())?;
                        cd.set_item("message", c.message())?;
                        d.set_item("category", cd)?;
                    }
                    None => d.set_item("category", py.None())?,
                }
                d
            }
        };
        item.set_item("object_id", &entry.object_id)?;
        objects.append(item)?;
    }
    out.set_item("objects", objects)?;
    out.set_item("unmatched_orbit_ids", batch.unmatched_orbit_ids().to_vec())?;
    Ok(out)
}

/// The typed initial-orbit cause as `{"variant": name, "fields": {...}}`;
/// an absent field is `None`, a count an `int`, a real a `float`.
fn iod_error_to_pydict<'py>(
    py: Python<'py>,
    cause: &empyrean::IodError,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    for (name, value) in cause.fields() {
        match value {
            empyrean::IodValue::Count(n) => fields.set_item(name, n)?,
            empyrean::IodValue::Real(x) => fields.set_item(name, x)?,
            empyrean::IodValue::Text(t) => fields.set_item(name, t)?,
            empyrean::IodValue::Absent => fields.set_item(name, py.None())?,
            // `IodValue` is `#[non_exhaustive]`-free today; a value kind added
            // later must be named here, not dropped.
        }
    }
    let d = PyDict::new(py);
    d.set_item("variant", cause.variant_name())?;
    d.set_item("fields", fields)?;
    Ok(d)
}

/// The typed fields of a failure beyond its message as
/// `{"variant": name, "fields": {...}}`, the shape of [`iod_error_to_pydict`].
fn od_detail_to_pydict<'py>(
    py: Python<'py>,
    detail: &empyrean::OdErrorDetail,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    for (name, value) in detail.fields() {
        match value {
            empyrean::IodValue::Count(n) => fields.set_item(name, n)?,
            empyrean::IodValue::Real(x) => fields.set_item(name, x)?,
            empyrean::IodValue::Text(t) => fields.set_item(name, t)?,
            empyrean::IodValue::Absent => fields.set_item(name, py.None())?,
        }
    }
    let d = PyDict::new(py);
    d.set_item("variant", detail.variant_name())?;
    d.set_item("fields", fields)?;
    Ok(d)
}

/// Stable snake_case name for a per-object failure cause, so Python can
/// branch on the reason without parsing the message.
fn determine_failure_kind_str(kind: empyrean::DetermineFailureKind) -> String {
    use empyrean::DetermineFailureKind as K;
    match kind {
        K::ObservationConversion => "observation_conversion".to_string(),
        K::ObserverConstruction => "observer_construction".to_string(),
        K::UnknownObservatoryCode => "unknown_observatory_code".to_string(),
        K::UnsupportedCoordinateSystem => "unsupported_coordinate_system".to_string(),
        K::EarthOrientationCoverage => "earth_orientation_coverage".to_string(),
        K::IOD => "iod".to_string(),
        K::OD => "od".to_string(),
        K::DuplicateObsIds => "duplicate_obs_ids".to_string(),
        K::RadarOnly => "radar_only".to_string(),
        K::NonGravNotRecovered => "non_grav_not_recovered".to_string(),
        K::ThreadBudget => "thread_budget".to_string(),
        K::MissingObjectIdentifier => "missing_object_identifier".to_string(),
        K::Influence => "influence".to_string(),
        K::Unknown(code) => format!("unknown_{code}"),
    }
}

// ══════════════════════════════════════════════════════════
//  _evaluate_single
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (orbit_dict, obs_dict, config_dict, radar_dict = None, builtsystem = None))]
fn _evaluate_single<'py>(
    py: Python<'py>,
    orbit_dict: &Bound<'py, PyDict>,
    obs_dict: &Bound<'py, PyDict>,
    config_dict: &Bound<'py, PyDict>,
    radar_dict: Option<&Bound<'py, PyDict>>,
    // See `_determine`.
    builtsystem: Option<Py<PyBuiltSystem>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let orbit = build_orbit_from_dict(orbit_dict)?;
    let observations = build_observations_with_radar(ctx, obs_dict, radar_dict)?;
    let od_config = build_od_config_from_dict(config_dict)?;
    let handle_ref: Option<&empyrean::BuiltSystem> = builtsystem.as_ref().map(|b| &b.get().inner);
    let eval_result = py.detach(|| match handle_ref {
        Some(h) => h
            .evaluate(ctx, &orbit, &observations, &od_config)
            .map_err(builtsystem_guard_err),
        None => ctx
            .evaluate(&orbit, &observations, &od_config)
            .map_err(err_to_pyerr),
    })?;

    let dict = PyDict::new(py);
    add_residuals_to_dict(&dict, &eval_result.residuals)?;
    add_summary_to_dict(&dict, &eval_result.summary, "summary_")?;
    let typed = PyList::empty(py);
    for w in &eval_result.warnings {
        typed.append(od_warning_to_pydict(py, w)?)?;
    }
    dict.set_item("od_warnings", typed)?;
    dict.set_item(
        "not_debiased_counts",
        not_debiased_counts_to_pylist(py, &eval_result.not_debiased)?,
    )?;
    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _refine_single
// ══════════════════════════════════════════════════════════

#[pyfunction]
#[pyo3(signature = (orbit_dict, obs_dict, config_dict, radar_dict = None, builtsystem = None))]
fn _refine_single<'py>(
    py: Python<'py>,
    orbit_dict: &Bound<'py, PyDict>,
    obs_dict: &Bound<'py, PyDict>,
    config_dict: &Bound<'py, PyDict>,
    radar_dict: Option<&Bound<'py, PyDict>>,
    // See `_determine`. This is the measure-and-extend loop's entry
    // point: assemble one handle, refine many times through it.
    builtsystem: Option<Py<PyBuiltSystem>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let orbit = build_orbit_from_dict(orbit_dict)?;
    let observations = build_observations_with_radar(ctx, obs_dict, radar_dict)?;
    let od_config = build_od_config_from_dict(config_dict)?;
    let handle_ref: Option<&empyrean::BuiltSystem> = builtsystem.as_ref().map(|b| &b.get().inner);
    let od_result = py.detach(|| match handle_ref {
        Some(h) => h
            .refine(ctx, &orbit, &observations, &od_config)
            .map_err(builtsystem_guard_err),
        None => ctx
            .refine(&orbit, &observations, &od_config)
            .map_err(err_to_pyerr),
    })?;

    determine_result_to_pydict(py, &od_result)
}

// ══════════════════════════════════════════════════════════
//  PlanningConfig dict ↔ Rust struct
// ══════════════════════════════════════════════════════════

/// Build a [`empyrean::WeightingConfig`] from a Python-side `weighting` dict.
/// Shared by the orbit-determination and planning configurations: one reading
/// of the dict, so a key means the same on both.
fn weighting_from_dict(w: &Bound<'_, PyDict>) -> PyResult<empyrean::WeightingConfig> {
    fn get_str(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_bool(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    let mut wc = empyrean::WeightingConfig::default();
    if let Some(v) = get_bool(w, "enabled")? {
        wc.enabled = v;
    }
    if let Some(s) = get_str(w, "preset")? {
        wc.preset = match s.to_ascii_lowercase().as_str() {
            "none" => empyrean::WeightingPreset::None,
            "vfcc2017" => empyrean::WeightingPreset::VFCC2017,
            "empyrean" => empyrean::WeightingPreset::Empyrean,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown weighting preset: {other}"
                )));
            }
        };
    }
    if let Some(v) = get_f64(w, "default_sigma_arcsec")? {
        wc.default_sigma_arcsec = v;
    }
    if let Some(sp) = w.get_item("sigma_policy")?
        && !sp.is_none()
    {
        let s: String = sp.extract()?;
        wc.sigma_policy = Some(match s.to_ascii_lowercase().as_str() {
            "default_only" => empyrean::SigmaPolicy::DefaultOnly,
            "floor" => empyrean::SigmaPolicy::Floor,
            "replace" => empyrean::SigmaPolicy::Replace,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown sigma_policy: {other}"
                )));
            }
        });
    }
    if let Some(v) = get_bool(w, "preset_nightly")? {
        wc.preset_nightly = v;
    }
    if let Some(nm) = w.get_item("noise_model")?
        && !nm.is_none()
    {
        wc.noise_model = noise_model_from_wire(&nm, "weighting.noise_model")?;
    }
    if let Some(s) = get_str(w, "covariance_information")? {
        wc.covariance_information = match s.to_ascii_lowercase().as_str() {
            "observed" => empyrean::CovarianceInformation::Observed,
            "expected" => empyrean::CovarianceInformation::Expected,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown covariance_information: {other} (expected \"observed\" or \
                     \"expected\")"
                )));
            }
        };
    }
    if let Some(layers_obj) = w.get_item("additional_layers")?
        && !layers_obj.is_none()
    {
        let mut additional: Vec<empyrean::WeightingLayer> = Vec::new();
        for (idx, item) in layers_obj.try_iter()?.enumerate() {
            let layer: Bound<'_, PyDict> = item?.extract()?;
            let kind = get_str(&layer, "kind")?
                .ok_or_else(|| PyValueError::new_err("weighting layer missing 'kind'"))?;
            let layer_value = match kind.to_ascii_lowercase().as_str() {
                "observatory_rule" => {
                    // Symmetric strictness: max_gap_days and nightly_scope
                    // belong to nightly_deweighting only.
                    for key in ["max_gap_days", "nightly_scope", "nightly_scheme"] {
                        if let Some(v) = layer.get_item(key)?
                            && !v.is_none()
                        {
                            return Err(PyValueError::new_err(format!(
                                "weighting layer {idx} (observatory_rule): field \
                                 \"{key}\" is not read by this layer kind; remove it or \
                                 use a nightly_deweighting layer"
                            )));
                        }
                    }
                    let obs_code = get_str(&layer, "obs_code")?.ok_or_else(|| {
                        PyValueError::new_err("observatory_rule layer missing obs_code")
                    })?;
                    // A rule may carry no sigma (a scale-only or law-only
                    // rule): `None` on the wire.
                    let sigma = match layer.get_item("sigma")? {
                        Some(v) if !v.is_none() => {
                            let sigma_vec: Vec<f64> = v.extract()?;
                            if sigma_vec.len() != 2 {
                                return Err(PyValueError::new_err(format!(
                                    "observatory_rule sigma must be 2-element list, got {}",
                                    sigma_vec.len()
                                )));
                            }
                            // Defense-in-depth for raw-dict callers (the
                            // dataclass validates too): non-finite or
                            // non-positive sigmas produce NaN / infinite
                            // weights downstream.
                            if !sigma_vec.iter().all(|s| s.is_finite() && *s > 0.0) {
                                return Err(PyValueError::new_err(format!(
                                    "weighting layer {idx} (observatory_rule, obs_code \
                                     {obs_code:?}): sigma must be finite and > 0 arcsec, \
                                     got {sigma_vec:?}"
                                )));
                            }
                            Some([sigma_vec[0], sigma_vec[1]])
                        }
                        _ => None,
                    };
                    let sigma_scope = match get_str(&layer, "sigma_scope")? {
                        None => empyrean::SigmaScope::EveryRow,
                        Some(name) => match name.to_ascii_lowercase().as_str() {
                            "every_row" => empyrean::SigmaScope::EveryRow,
                            "stated_only" => empyrean::SigmaScope::StatedOnly,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "weighting layer {idx} (observatory_rule): unknown \
                                     sigma_scope {other:?} (expected \"every_row\" or \
                                     \"stated_only\")"
                                )));
                            }
                        },
                    };
                    let noise_model = match layer.get_item("noise_model")? {
                        Some(v) if !v.is_none() => Some(noise_model_from_wire(
                            &v,
                            &format!("weighting layer {idx} noise_model"),
                        )?),
                        _ => None,
                    };
                    let start = match layer.get_item("start_epoch_mjd_tdb")? {
                        Some(v) if !v.is_none() => Some(v.extract::<f64>()?),
                        _ => None,
                    };
                    let end = match layer.get_item("end_epoch_mjd_tdb")? {
                        Some(v) if !v.is_none() => Some(v.extract::<f64>()?),
                        _ => None,
                    };
                    let scale = get_f64(&layer, "scale")?.unwrap_or(1.0);
                    empyrean::WeightingLayer::ObservatoryRule {
                        obs_code,
                        sigma,
                        sigma_scope,
                        // The wire carries the time range as MJD TDB; wrap
                        // as TDB `Epoch`s (the wrapper converts at the FFI).
                        start_epoch: start.map(empyrean::Epoch::from_mjd_tdb),
                        end_epoch: end.map(empyrean::Epoch::from_mjd_tdb),
                        scale,
                        noise_model,
                    }
                }
                "nightly_deweighting" => {
                    // Strict per-kind validation: NightlyDeweighting
                    // reads ONLY max_gap_days. ObservatoryRule fields
                    // on a nightly layer used to be accepted and
                    // silently ignored; the caller believed they had
                    // scoped the layer. Reject loudly instead.
                    if let Some(code) = get_str(&layer, "obs_code")?
                        && !code.is_empty()
                    {
                        return Err(PyValueError::new_err(format!(
                            "weighting layer {idx} (nightly_deweighting): obs_code {code:?} \
                             is not supported, nightly de-weighting groups per station \
                             internally and always applies to every station; use an \
                             observatory_rule layer for per-station sigmas"
                        )));
                    }
                    for key in [
                        "sigma",
                        "sigma_scope",
                        "noise_model",
                        "start_epoch_mjd_tdb",
                        "end_epoch_mjd_tdb",
                        "scale",
                    ] {
                        if let Some(v) = layer.get_item(key)?
                            && !v.is_none()
                        {
                            return Err(PyValueError::new_err(format!(
                                "weighting layer {idx} (nightly_deweighting): field {key:?} \
                                 is not read by this layer kind; remove it or use an \
                                 observatory_rule layer"
                            )));
                        }
                    }
                    let max_gap_days = get_f64(&layer, "max_gap_days")?.unwrap_or(0.5);
                    // The engine's own default scope when the key is
                    // absent; an unknown name is refused, never read as
                    // the default.
                    let scope = match get_str(&layer, "nightly_scope")? {
                        None => empyrean::NightlyScope::EveryRow,
                        Some(name) => match name.to_ascii_lowercase().as_str() {
                            "every_row" => empyrean::NightlyScope::EveryRow,
                            "ccd_rows" => empyrean::NightlyScope::CcdRows,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "weighting layer {idx} (nightly_deweighting): unknown \
                                     nightly_scope {other:?} (expected \"every_row\" or \
                                     \"ccd_rows\")"
                                )));
                            }
                        },
                    };
                    let scheme = match get_str(&layer, "nightly_scheme")? {
                        None => empyrean::NightlyScheme::VFCC2017,
                        Some(name) => match name.to_ascii_lowercase().as_str() {
                            "vfcc2017" => empyrean::NightlyScheme::VFCC2017,
                            "full_batch" => empyrean::NightlyScheme::FullBatch,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "weighting layer {idx} (nightly_deweighting): unknown \
                                     nightly_scheme {other:?} (expected \"vfcc2017\" or \
                                     \"full_batch\")"
                                )));
                            }
                        },
                    };
                    empyrean::WeightingLayer::NightlyDeweighting {
                        max_gap_days,
                        scope,
                        scheme,
                    }
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown weighting layer kind: {other}"
                    )));
                }
            };
            additional.push(layer_value);
        }
        wc.additional_layers = additional;
    }
    Ok(wc)
}

/// Build an [`empyrean::PlanningConfig`] from a Python-side dict.
///
/// Keys mirror the dataclass one-for-one: `force_model` (lowercase wire
/// string), `epsilon`, `num_threads` (`-1` = every available core, the C
/// ABI's convention), and `observatories` (a list of per-site dicts).
/// Missing keys keep the wrapper default.
fn build_planning_config_from_dict(d: &Bound<'_, PyDict>) -> PyResult<empyrean::PlanningConfig> {
    let mut cfg = empyrean::PlanningConfig::default();

    if let Some(v) = d.get_item("force_model")? {
        let s: String = v.extract()?;
        cfg.force_model = match s.to_ascii_lowercase().as_str() {
            "approximate" => empyrean::ForceModelTier::Approximate,
            "basic" => empyrean::ForceModelTier::Basic,
            "standard" => empyrean::ForceModelTier::Standard,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown force_model: {other}"
                )));
            }
        };
    }
    if let Some(v) = d.get_item("epsilon")? {
        cfg.epsilon = v.extract()?;
    }
    if let Some(v) = d.get_item("assess_expansion_validity")? {
        cfg.assess_expansion_validity = v.extract()?;
    }
    if let Some(v) = d.get_item("num_threads")? {
        let n: i32 = v.extract()?;
        cfg.num_threads = if n < 0 { None } else { Some(n as usize) };
    }
    if let Some(v) = d.get_item("observatories")? {
        let entries: Vec<Bound<'_, PyDict>> = v.extract()?;
        let mut observatories = Vec::with_capacity(entries.len());
        for (i, e) in entries.iter().enumerate() {
            let obs_code: String = e
                .get_item("obs_code")?
                .ok_or_else(|| {
                    PyValueError::new_err(format!("observatories[{i}] is missing obs_code"))
                })?
                .extract()?;
            let get_f64 = |key: &str| -> PyResult<f64> {
                e.get_item(key)?
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("observatories[{i}] is missing {key}"))
                    })?
                    .extract()
            };
            // The four twilight thresholds are all-or-nothing (the engine
            // validates them as a strictly-descending group): present together
            // → a `TwilightThresholds`, any absent → `None` (engine defaults).
            let twilight_keys = [
                "sunset_sun_altitude_deg",
                "civil_twilight_sun_altitude_deg",
                "nautical_twilight_sun_altitude_deg",
                "astronomical_twilight_sun_altitude_deg",
            ];
            let twilight_present = twilight_keys
                .iter()
                .map(|k| Ok(e.get_item(k)?.is_some()))
                .collect::<PyResult<Vec<_>>>()?;
            let twilight_thresholds = if twilight_present.iter().all(|p| *p) {
                Some(empyrean::TwilightThresholds {
                    sunset_sun_altitude_deg: get_f64("sunset_sun_altitude_deg")?,
                    civil_twilight_sun_altitude_deg: get_f64("civil_twilight_sun_altitude_deg")?,
                    nautical_twilight_sun_altitude_deg: get_f64(
                        "nautical_twilight_sun_altitude_deg",
                    )?,
                    astronomical_twilight_sun_altitude_deg: get_f64(
                        "astronomical_twilight_sun_altitude_deg",
                    )?,
                })
            } else if twilight_present.iter().any(|p| *p) {
                return Err(PyValueError::new_err(format!(
                    "observatories[{i}]: the twilight thresholds are all-or-nothing \
                     (the engine validates them as a strictly-descending group); supply all \
                     four of {twilight_keys:?} or none"
                )));
            } else {
                None
            };
            let explicit_anchor_utc = e
                .get_item("explicit_anchor_utc_mjd_tdb")?
                .map(|v| v.extract::<f64>())
                .transpose()?
                .map(empyrean::Epoch::from_mjd_tdb);
            observatories.push(empyrean::ObservatoryConfig {
                obs_code,
                sigma_arcsec: [get_f64("sigma_ra_arcsec")?, get_f64("sigma_dec_arcsec")?],
                max_apparent_mag: get_f64("max_apparent_mag")?,
                min_elongation_deg: get_f64("min_elongation_deg")?,
                // Optional: absent means the engine's own default (the
                // geometric horizon, and astronomical twilight). A
                // defaulted 0.0 for the sun altitude would silently plan
                // in daylight, so it is an Option rather than a bare f64.
                min_elevation_deg: e
                    .get_item("min_elevation_deg")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(0.0),
                max_sun_altitude_deg: e
                    .get_item("max_sun_altitude_deg")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?,
                twilight_thresholds,
                explicit_anchor_utc,
            });
        }
        cfg.observatories = observatories;
    }
    if let Some(m) = uncertainty_method_from_subdict(d)? {
        cfg.uncertainty_method = m;
    }
    if let Some(v) = d.get_item("weighting")? {
        cfg.weighting = weighting_from_dict(&v.extract::<Bound<'_, PyDict>>()?)?;
    }

    Ok(cfg)
}

// ══════════════════════════════════════════════════════════
//  PlannedObservation columns → Vec<PlannedObservation>
// ══════════════════════════════════════════════════════════

/// Assert that a planned-observation column is positionally aligned with
/// the `kinds` discriminator column.
///
/// The columns are consumed by index, never by `zip`: a short column
/// would silently truncate the plan and a long one would silently ignore
/// the tail. A mismatch is a `ValueError` naming the column and both
/// lengths.
fn check_planned_column_len(name: &str, len: usize, n: usize) -> PyResult<()> {
    if len != n {
        return Err(PyValueError::new_err(format!(
            "{name} must be positionally aligned with kinds: got {len} \
             entries for {n} planned observations"
        )));
    }
    Ok(())
}

/// Decode the parallel planned-observation columns into wrapper
/// [`empyrean::PlannedObservation`]s.
fn build_planned_observations(
    d: &Bound<'_, PyDict>,
) -> PyResult<Vec<empyrean::PlannedObservation>> {
    fn req<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        d.get_item(key)?
            .ok_or_else(|| PyRuntimeError::new_err(format!("missing {key}")))
    }
    fn col_f64(d: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<f64>> {
        let v: Vec<f64> = req(d, key)?.extract()?;
        check_planned_column_len(key, v.len(), n)?;
        Ok(v)
    }
    fn col_u8(d: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<u8>> {
        let v: Vec<u8> = req(d, key)?.extract()?;
        check_planned_column_len(key, v.len(), n)?;
        Ok(v)
    }

    let kinds: Vec<u8> = req(d, "kinds")?.extract()?;
    let n = kinds.len();

    let epochs = col_f64(d, "epochs", n)?;
    let optical_codes: Vec<String> = req(d, "optical_codes")?.extract()?;
    check_planned_column_len("optical_codes", optical_codes.len(), n)?;
    let optical_catalogs: Vec<Option<String>> = req(d, "optical_catalogs")?.extract()?;
    check_planned_column_len("optical_catalogs", optical_catalogs.len(), n)?;
    let optical_programs: Vec<Option<String>> = req(d, "optical_programs")?.extract()?;
    check_planned_column_len("optical_programs", optical_programs.len(), n)?;
    let optical_sigma_ra = col_f64(d, "optical_sigma_ra_arcsec", n)?;
    let optical_sigma_dec = col_f64(d, "optical_sigma_dec_arcsec", n)?;
    let tx = col_u8(d, "radar_transmit_stations", n)?;
    let rx = col_u8(d, "radar_receive_stations", n)?;
    let modes = col_u8(d, "radar_modes", n)?;
    let bandwidth = col_f64(d, "radar_bandwidth_hz", n)?;
    let freq_resolution = col_f64(d, "radar_freq_resolution_hz", n)?;
    let snr = col_f64(d, "radar_snr", n)?;
    let h_mag = col_f64(d, "radar_target_h_mag", n)?;
    let visual_albedo = col_f64(d, "radar_target_visual_albedo", n)?;
    let radar_albedo = col_f64(d, "radar_target_radar_albedo", n)?;
    let diameter_km = col_f64(d, "radar_target_diameter_km", n)?;
    let spin_period_hours = col_f64(d, "radar_target_spin_period_hours", n)?;
    let integration_s = col_f64(d, "radar_integration_s", n)?;

    fn station_from_int(code: u8, role: &str, i: usize) -> PyResult<empyrean::RadarStation> {
        match code {
            0 => Ok(empyrean::RadarStation::GoldstoneDSS14),
            1 => Ok(empyrean::RadarStation::GreenBank),
            2 => Ok(empyrean::RadarStation::Arecibo),
            other => Err(PyValueError::new_err(format!(
                "planned observation {i}: unknown radar {role} station {other} \
                 (0=Goldstone DSS-14, 1=Green Bank, 2=Arecibo)"
            ))),
        }
    }

    let mut planned = Vec::with_capacity(n);
    for i in 0..n {
        let epoch = empyrean::Epoch::from_mjd_tdb(epochs[i]);
        match kinds[i] {
            0 => planned.push(
                empyrean::PlannedObservation::optical(
                    optical_codes[i].as_str(),
                    [optical_sigma_ra[i], optical_sigma_dec[i]],
                    epoch,
                )
                .with_catalog(optical_catalogs[i].clone())
                .with_program(optical_programs[i].clone()),
            ),
            1 => {
                let mode = match modes[i] {
                    0 => empyrean::RadarMode::Delay,
                    1 => empyrean::RadarMode::Doppler,
                    2 => empyrean::RadarMode::Both,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "planned observation {i}: unknown radar mode {other} \
                             (0=delay, 1=doppler, 2=both)"
                        )));
                    }
                };
                let transmit = station_from_int(tx[i], "transmit", i)?;
                let receive = station_from_int(rx[i], "receive", i)?;
                // NaN SNR is the "derive it from the link budget"
                // discriminant, not a missing value.
                let spec = if snr[i].is_nan() {
                    empyrean::RadarPlanSpec::link_budget(
                        transmit,
                        receive,
                        empyrean::TargetRadarProperties {
                            h_mag: nan_to_opt(h_mag[i]),
                            visual_albedo: nan_to_opt(visual_albedo[i]),
                            radar_albedo: nan_to_opt(radar_albedo[i]),
                            diameter_km: nan_to_opt(diameter_km[i]),
                            spin_period_hours: nan_to_opt(spin_period_hours[i]),
                        },
                        integration_s[i],
                        mode,
                        bandwidth[i],
                        freq_resolution[i],
                    )
                } else {
                    empyrean::RadarPlanSpec::given(
                        transmit,
                        receive,
                        mode,
                        bandwidth[i],
                        freq_resolution[i],
                        snr[i],
                    )
                };
                planned.push(empyrean::PlannedObservation::radar(spec, epoch));
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "planned observation {i}: unknown kind {other} (0=optical, 1=radar)"
                )));
            }
        }
    }
    Ok(planned)
}

/// NaN sentinel → `Option`, the inverse of [`nan_to_value`].
fn nan_to_opt(v: f64) -> Option<f64> {
    if v.is_nan() { None } else { Some(v) }
}

// ══════════════════════════════════════════════════════════
//  _evaluate_plan
// ══════════════════════════════════════════════════════════

/// The covariance-kind wire code for a [`empyrean::CovarianceKind`],
/// matching the Python `CovarianceKind` integer codes (which mirror the
/// C-ABI `EMPYREAN_COVARIANCE_KIND_*` order).
fn covariance_kind_code(kind: empyrean::CovarianceKind) -> i64 {
    match kind {
        empyrean::CovarianceKind::Linear => 0,
        empyrean::CovarianceKind::SecondOrder => 1,
        empyrean::CovarianceKind::Mixture => 3,
        empyrean::CovarianceKind::MonteCarlo => 4,
        empyrean::CovarianceKind::SigmaPoint => 5,
    }
}

/// Lower a metric's log-det contract to the three wire scalars Python
/// reads: the value (a float, NaN only when withheld), the withheld
/// reason code (0 = delivered), and the sampled transport kind code
/// (`-1` = not applicable). The reason is authoritative, so a NaN value
/// never ships without a non-zero reason beside it.
fn log_det_wire(metrics: &empyrean::CovarianceMetrics) -> (f64, i64, i64) {
    match metrics.log_det_withheld {
        None => (metrics.log_det.unwrap_or(f64::NAN), 0, -1),
        Some(empyrean::LogDetWithheld::SecondOrderMoment) => (f64::NAN, 1, -1),
        Some(empyrean::LogDetWithheld::SampledMoment { method }) => {
            (f64::NAN, 2, covariance_kind_code(method))
        }
        Some(empyrean::LogDetWithheld::MixtureMoment) => (f64::NAN, 3, -1),
    }
}

/// Write one [`empyrean::CovarianceMetrics`] into the output dict as the
/// four summary scalars plus the log-det contract under a shared prefix.
fn add_covariance_metrics_to_dict(
    dict: &Bound<'_, PyDict>,
    metrics: &empyrean::CovarianceMetrics,
    prefix: &str,
) -> PyResult<()> {
    dict.set_item(
        format!("{prefix}position_sigma_km"),
        metrics.position_sigma_km,
    )?;
    dict.set_item(
        format!("{prefix}velocity_sigma_m_s"),
        metrics.velocity_sigma_m_s,
    )?;
    dict.set_item(format!("{prefix}semi_major_km"), metrics.semi_major_km)?;
    dict.set_item(format!("{prefix}semi_minor_km"), metrics.semi_minor_km)?;
    let (log_det, withheld, withheld_method) = log_det_wire(metrics);
    dict.set_item(format!("{prefix}log_det"), log_det)?;
    dict.set_item(format!("{prefix}log_det_withheld"), withheld)?;
    dict.set_item(format!("{prefix}log_det_withheld_method"), withheld_method)?;
    Ok(())
}

/// One destruction-probability statement as `(destruction_probability, destruction_probability_upper, rung code,
/// conditioned)`: NaN, NaN, -1 and false when none was made. NaN is the wire's
/// "not stated", read back as null; never a zero probability.
fn destruction_probability_wire(
    m: Option<&empyrean::DestructionProbability>,
) -> (f64, f64, i64, bool) {
    match m {
        None => (f64::NAN, f64::NAN, -1, false),
        Some(m) => (
            m.destruction_probability,
            m.destruction_probability_upper,
            covariance_kind_code(m.rung),
            m.conditioned,
        ),
    }
}

fn census_dict<'py>(py: Python<'py>, c: &empyrean::SurvivalCensus) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("drawn", c.drawn)?;
    d.set_item("destroyed", c.destroyed)?;
    d.set_item("survived", c.survived)?;
    Ok(d)
}

fn tdb_mjd(e: &empyrean::Epoch) -> PyResult<f64> {
    e.mjd_tdb().map_err(to_pyerr)
}

fn plan_products_list(py: Python<'_>, ps: &[empyrean::PlanProduct]) -> PyResult<Py<PyAny>> {
    let out = pyo3::types::PyList::empty(py);
    for p in ps {
        let d = PyDict::new(py);
        match p {
            empyrean::PlanProduct::Candidate(i) => {
                d.set_item("kind", "candidate")?;
                d.set_item("candidate_index", *i)?;
            }
            empyrean::PlanProduct::ReportPair => d.set_item("kind", "report_pair")?,
            empyrean::PlanProduct::EncounterBlock => d.set_item("kind", "encounter_block")?,
        }
        out.append(d)?;
    }
    Ok(out.into_any().unbind())
}

/// The plan's destruction-probability statements as nested wire values: the survival
/// statement, the triggers, the conditioning window, the support census, the
/// branch gains, the detection bound and the planning warnings.
fn add_plan_destruction_to_dict(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    plan: &empyrean::PlanResult,
) -> PyResult<()> {
    match &plan.survival {
        None => dict.set_item("survival", py.None())?,
        Some(s) => {
            let d = PyDict::new(py);
            d.set_item("destruction_probability", s.destruction_probability)?;
            d.set_item(
                "destruction_probability_upper",
                s.destruction_probability_upper,
            )?;
            d.set_item("conditioned", s.conditioned)?;
            match &s.census {
                None => d.set_item("census", py.None())?,
                Some(c) => d.set_item("census", census_dict(py, c)?)?,
            }
            let encs = pyo3::types::PyList::empty(py);
            for e in &s.encounters {
                let ed = PyDict::new(py);
                ed.set_item("body", e.body.to_string())?;
                ed.set_item("epoch_mjd_tdb", tdb_mjd(&e.epoch)?)?;
                ed.set_item("onset_epoch_mjd_tdb", tdb_mjd(&e.onset_epoch)?)?;
                ed.set_item("leg", e.leg.name())?;
                ed.set_item("destruction_probability", e.destruction_probability)?;
                ed.set_item(
                    "destruction_probability_upper",
                    e.destruction_probability_upper,
                )?;
                ed.set_item("rung", covariance_kind_code(e.rung))?;
                encs.append(ed)?;
            }
            d.set_item("encounters", encs)?;
            dict.set_item("survival", d)?;
        }
    }
    let triggers = pyo3::types::PyList::empty(py);
    for t in &plan.escalation_triggers {
        let d = PyDict::new(py);
        d.set_item("kind", t.name())?;
        match t {
            empyrean::EscalationTrigger::MeasurementCurvature { kappa_probe } => {
                d.set_item("kappa_probe", *kappa_probe)?;
            }
            empyrean::EscalationTrigger::TransportCurvature { kappa_2, kappa_3 } => {
                d.set_item("kappa_2", *kappa_2)?;
                d.set_item("kappa_3", *kappa_3)?;
            }
            empyrean::EscalationTrigger::DestructionProbability {
                epoch,
                body,
                destruction_probability,
                destruction_probability_upper,
            } => {
                d.set_item("epoch_mjd_tdb", tdb_mjd(epoch)?)?;
                d.set_item("body", body.to_string())?;
                d.set_item("destruction_probability", *destruction_probability)?;
                d.set_item(
                    "destruction_probability_upper",
                    *destruction_probability_upper,
                )?;
            }
            empyrean::EscalationTrigger::SigmaNodeStruck { node, epoch, body } => {
                d.set_item("node", *node)?;
                d.set_item("epoch_mjd_tdb", tdb_mjd(epoch)?)?;
                d.set_item("body", body.to_string())?;
            }
            empyrean::EscalationTrigger::EngineCertification(climb) => {
                // The climb rides the same flat names a row's `Auto` basis
                // uses, so one reader decodes both.
                let basis = empyrean::AutoRowBasis {
                    base: empyrean::AutoBase::InsideWindow,
                    window: None,
                    climb: Some(climb.clone()),
                };
                fill_auto_basis_dict(py, &d, &basis)?;
                d.del_item("base")?;
            }
        }
        triggers.append(d)?;
    }
    dict.set_item("escalation_triggers", triggers)?;
    match &plan.conditioned_through {
        None => dict.set_item("conditioned_through", py.None())?,
        Some(w) => {
            let d = PyDict::new(py);
            d.set_item(
                "forward_mjd_tdb",
                w.forward.as_ref().map(tdb_mjd).transpose()?,
            )?;
            d.set_item(
                "backward_mjd_tdb",
                w.backward.as_ref().map(tdb_mjd).transpose()?,
            )?;
            dict.set_item("conditioned_through", d)?;
        }
    }
    match &plan.posterior_support_census {
        None => dict.set_item("posterior_support_census", py.None())?,
        Some(c) => dict.set_item("posterior_support_census", census_dict(py, c)?)?,
    }
    let gains = pyo3::types::PyList::empty(py);
    for g in &plan.branch_gains {
        let d = PyDict::new(py);
        d.set_item("through", g.through)?;
        d.set_item("weight", g.weight)?;
        d.set_item("gain_nats", g.gain_nats)?;
        gains.append(d)?;
    }
    dict.set_item("branch_gains", gains)?;
    let empyrean::DetectionInformation::NotModelled { bound_nats } = plan.detection_information;
    dict.set_item("detection_bound_nats", bound_nats)?;
    dict.set_item(
        "resolved_report_method",
        covariance_kind_code(plan.resolved_report_method),
    )?;
    let warns = pyo3::types::PyList::empty(py);
    for w in &plan.planning_warnings {
        let d = PyDict::new(py);
        d.set_item("kind", w.name())?;
        d.set_item("message", w.message())?;
        match w {
            empyrean::PlanningWarning::MonteCarloConditionedOnSurvival {
                stage,
                candidate_index,
                epoch,
                samples_survived,
                samples_impacted,
                samples_expected,
                ..
            } => {
                d.set_item("stage", stage.name())?;
                d.set_item("candidate_index", *candidate_index)?;
                d.set_item("epoch_mjd_tdb", tdb_mjd(epoch)?)?;
                d.set_item("samples_survived", *samples_survived)?;
                d.set_item("samples_impacted", *samples_impacted)?;
                d.set_item("samples_expected", *samples_expected)?;
            }
            empyrean::PlanningWarning::MonteCarloConditionedOnPhysicalHistory {
                members_conditioned,
                members_total,
                egress_epoch,
                body,
                ..
            } => {
                d.set_item("members_conditioned", *members_conditioned)?;
                d.set_item("members_total", *members_total)?;
                d.set_item("egress_epoch_mjd_tdb", tdb_mjd(egress_epoch)?)?;
                d.set_item("body", body.to_string())?;
            }
            empyrean::PlanningWarning::ProductsPastPossibleDestruction {
                encounter_epoch,
                onset_epoch,
                body,
                destruction_probability,
                destruction_probability_upper,
                rung,
                products,
                ..
            } => {
                d.set_item("encounter_epoch_mjd_tdb", tdb_mjd(encounter_epoch)?)?;
                d.set_item("onset_epoch_mjd_tdb", tdb_mjd(onset_epoch)?)?;
                d.set_item("body", body.to_string())?;
                d.set_item("destruction_probability", *destruction_probability)?;
                d.set_item(
                    "destruction_probability_upper",
                    *destruction_probability_upper,
                )?;
                d.set_item("rung", covariance_kind_code(*rung))?;
                d.set_item("products", plan_products_list(py, products)?)?;
            }
            empyrean::PlanningWarning::ProductsDestructionProbabilityNotMeasured {
                encounter_epoch,
                body,
                rung,
                products,
                ..
            } => {
                d.set_item("encounter_epoch_mjd_tdb", tdb_mjd(encounter_epoch)?)?;
                d.set_item("body", body.to_string())?;
                d.set_item("rung", covariance_kind_code(*rung))?;
                d.set_item("products", plan_products_list(py, products)?)?;
            }
            // A kind a newer wrapper adds is a compile break at the first
            // arm that lacks it, never a row with nothing but a message.
            _ => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "the extension does not know the planning warning {}",
                    w.name()
                )));
            }
        }
        warns.append(d)?;
    }
    dict.set_item("planning_warnings", warns)?;
    dict.set_item(
        "warnings",
        warnings::warnings_to_pylist(py, &plan.warnings, std::slice::from_ref(&plan.orbit_id))?,
    )?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (orbit_dict, planned_dict, config_dict, orbit_id = None))]
fn _evaluate_plan<'py>(
    py: Python<'py>,
    orbit_dict: &Bound<'py, PyDict>,
    planned_dict: &Bound<'py, PyDict>,
    config_dict: &Bound<'py, PyDict>,
    orbit_id: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let orbit = build_orbit_from_dict(orbit_dict)?;
    let planned = build_planned_observations(planned_dict)?;
    let cfg = build_planning_config_from_dict(config_dict)?;

    let plan = py
        .detach(|| ctx.evaluate_plan(&orbit, orbit_id, &planned, &cfg))
        .map_err(err_to_pyerr)?;

    let n = plan.candidates.len();
    let mut index = Array1::<u64>::zeros(n);
    let mut kind = Array1::<u8>::zeros(n);
    let mut observable = vec![false; n];
    let mut obs_code: Vec<String> = Vec::with_capacity(n);
    let mut along_track = Array1::<f64>::from_elem(n, f64::NAN);
    let mut cross_track = Array1::<f64>::from_elem(n, f64::NAN);
    let mut ra_sigma = Array1::<f64>::from_elem(n, f64::NAN);
    let mut dec_sigma = Array1::<f64>::from_elem(n, f64::NAN);
    let mut position_angle = Array1::<f64>::from_elem(n, f64::NAN);
    let mut volume_reduction = Array1::<f64>::from_elem(n, f64::NAN);
    let mut position_improvement = Array1::<f64>::from_elem(n, f64::NAN);
    let mut post_along_track = Array1::<f64>::from_elem(n, f64::NAN);
    let mut post_cross_track = Array1::<f64>::from_elem(n, f64::NAN);
    let mut cum_position_sigma = Array1::<f64>::from_elem(n, f64::NAN);
    let mut cum_velocity_sigma = Array1::<f64>::from_elem(n, f64::NAN);
    let mut cum_semi_major = Array1::<f64>::from_elem(n, f64::NAN);
    let mut cum_semi_minor = Array1::<f64>::from_elem(n, f64::NAN);
    let mut cum_log_det = Array1::<f64>::from_elem(n, f64::NAN);
    let mut active_width = Array1::<u64>::zeros(n);
    let mut radar_snr = Array1::<f64>::from_elem(n, f64::NAN);
    let mut radar_range_km = Array1::<f64>::from_elem(n, f64::NAN);
    // -1 is the C ABI's optical sentinel for the radar mode tag.
    let mut radar_mode = Array1::<i32>::from_elem(n, -1);
    let mut radar_provenance: Vec<Vec<String>> = Vec::with_capacity(n);
    let mut destruction_probability = Array1::<f64>::from_elem(n, f64::NAN);
    let mut destruction_probability_upper = Array1::<f64>::from_elem(n, f64::NAN);
    let mut destruction_probability_rung: Vec<i64> = Vec::with_capacity(n);
    let mut destruction_probability_conditioned: Vec<bool> = Vec::with_capacity(n);
    // Two numbers per candidate, NaN in both where the engine did not measure
    // them; the Python layer turns a NaN pair into a null row.
    let mut sky_mean_shift = Array2::<f64>::from_elem((n, 2), f64::NAN);
    let mut curvature_index = Array2::<f64>::from_elem((n, 2), f64::NAN);
    // How each optical candidate was weighted (NaN / None on a radar one).
    let mut w_sigma_ra_stated = Array1::<f64>::from_elem(n, f64::NAN);
    let mut w_sigma_dec_stated = Array1::<f64>::from_elem(n, f64::NAN);
    let mut w_sigma_ra_used = Array1::<f64>::from_elem(n, f64::NAN);
    let mut w_sigma_dec_used = Array1::<f64>::from_elem(n, f64::NAN);
    let mut w_scale_applied = Array1::<f64>::from_elem(n, f64::NAN);
    let mut w_source: Vec<Option<String>> = Vec::with_capacity(n);
    let mut w_catalog: Vec<Option<String>> = Vec::with_capacity(n);
    let mut w_program: Vec<Option<String>> = Vec::with_capacity(n);

    for (i, c) in plan.candidates.iter().enumerate() {
        match &c.weighting {
            Some(w) => {
                w_sigma_ra_stated[i] = w.sigma_ra_stated_arcsec;
                w_sigma_dec_stated[i] = w.sigma_dec_stated_arcsec;
                w_sigma_ra_used[i] = w.sigma_ra_used_arcsec;
                w_sigma_dec_used[i] = w.sigma_dec_used_arcsec;
                w_scale_applied[i] = w.sigma_scale_applied;
                w_source.push(Some(w.sigma_source.name().to_string()));
                w_catalog.push(w.catalog.clone());
                w_program.push(w.program.clone());
            }
            None => {
                w_source.push(None);
                w_catalog.push(None);
                w_program.push(None);
            }
        }
        for (k, v) in c
            .sky_mean_shift_arcsec
            .unwrap_or([f64::NAN; 2])
            .iter()
            .enumerate()
        {
            sky_mean_shift[[i, k]] = *v;
        }
        for (k, v) in c
            .curvature_index
            .unwrap_or([f64::NAN; 2])
            .iter()
            .enumerate()
        {
            curvature_index[[i, k]] = *v;
        }
        let (lm, lmu, lmr, lmc) = destruction_probability_wire(c.destruction_probability.as_ref());
        destruction_probability[i] = lm;
        destruction_probability_upper[i] = lmu;
        destruction_probability_rung.push(lmr);
        destruction_probability_conditioned.push(lmc);
        index[i] = c.index as u64;
        obs_code.push(c.obs_code.clone());
        observable[i] = c.observable;
        along_track[i] = nan_to_value(c.along_track_sigma_arcsec);
        cross_track[i] = nan_to_value(c.cross_track_sigma_arcsec);
        ra_sigma[i] = nan_to_value(c.ra_sigma_arcsec);
        dec_sigma[i] = nan_to_value(c.dec_sigma_arcsec);
        position_angle[i] = nan_to_value(c.position_angle_deg);
        volume_reduction[i] = c.marginal_volume_reduction;
        position_improvement[i] = c.marginal_position_improvement;
        post_along_track[i] = nan_to_value(c.post_along_track_sigma_arcsec);
        post_cross_track[i] = nan_to_value(c.post_cross_track_sigma_arcsec);
        cum_position_sigma[i] = c.cumulative.position_sigma_km;
        cum_velocity_sigma[i] = c.cumulative.velocity_sigma_m_s;
        cum_semi_major[i] = c.cumulative.semi_major_km;
        cum_semi_minor[i] = c.cumulative.semi_minor_km;
        // Per-candidate cumulative is reported under the same (Linear)
        // transport as prior/posterior, so it is delivered; a withheld
        // reason would surface it as NaN, consistent with the float
        // contract on the prior/posterior rows.
        cum_log_det[i] = c.cumulative.log_det.unwrap_or(f64::NAN);
        active_width[i] = c.active_width as u64;
        match &c.kind {
            empyrean::CandidateKind::Optical => {
                kind[i] = 0;
                radar_provenance.push(Vec::new());
            }
            empyrean::CandidateKind::Radar {
                mode,
                snr,
                range_km,
                provenance,
            } => {
                kind[i] = 1;
                radar_snr[i] = *snr;
                radar_range_km[i] = *range_km;
                radar_mode[i] = match mode {
                    empyrean::RadarMode::Delay => 0,
                    empyrean::RadarMode::Doppler => 1,
                    empyrean::RadarMode::Both => 2,
                };
                radar_provenance.push(provenance.clone());
            }
        }
    }

    let n_eph = plan.ephemeris.len();
    let mut eph_epoch = Array1::<f64>::from_elem(n_eph, f64::NAN);
    let mut eph_ra = Array1::<f64>::from_elem(n_eph, f64::NAN);
    let mut eph_dec = Array1::<f64>::from_elem(n_eph, f64::NAN);
    for (i, p) in plan.ephemeris.iter().enumerate() {
        eph_epoch[i] = p.epoch.mjd_tdb().map_err(to_pyerr)?;
        eph_ra[i] = p.ra_deg;
        eph_dec[i] = p.dec_deg;
    }

    let dict = PyDict::new(py);
    dict.set_item("orbit_id", plan.orbit_id.clone())?;
    dict.set_item("active_width", plan.active_width)?;
    dict.set_item("log_det_gain", plan.log_det_gain)?;
    // The epochs the covariance-bearing fields are reported at and the prior
    // is stated at (MJD TDB), and the A2 prior and posterior (au/day^2),
    // `None` for a state-only plan.
    dict.set_item(
        "report_epoch_mjd_tdb",
        plan.report_epoch.mjd_tdb().map_err(to_pyerr)?,
    )?;
    dict.set_item(
        "prior_epoch_mjd_tdb",
        plan.prior_epoch.mjd_tdb().map_err(to_pyerr)?,
    )?;
    dict.set_item("prior_sigma_a2", plan.prior_sigma_a2)?;
    dict.set_item("posterior_sigma_a2", plan.posterior_sigma_a2)?;
    // The resolved covariance kind the fold ran under, as its
    // `EMPYREAN_COVARIANCE_KIND_*` tag (Python decodes it to CovarianceKind).
    dict.set_item(
        "resolved_method",
        covariance_kind_to_u8(plan.resolved_method),
    )?;
    add_covariance_metrics_to_dict(&dict, &plan.prior, "prior_")?;
    add_covariance_metrics_to_dict(&dict, &plan.posterior, "posterior_")?;

    dict.set_item(
        "candidate_destruction_probability",
        destruction_probability.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_destruction_probability_upper",
        destruction_probability_upper.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_destruction_probability_rung",
        destruction_probability_rung,
    )?;
    dict.set_item(
        "candidate_destruction_probability_conditioned",
        destruction_probability_conditioned,
    )?;
    add_plan_destruction_to_dict(py, &dict, &plan)?;
    dict.set_item("candidate_index", index.into_pyarray(py))?;
    dict.set_item("candidate_obs_code", obs_code)?;
    dict.set_item("candidate_kind", kind.into_pyarray(py))?;
    dict.set_item("candidate_observable", observable)?;
    dict.set_item(
        "candidate_along_track_sigma_arcsec",
        along_track.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_cross_track_sigma_arcsec",
        cross_track.into_pyarray(py),
    )?;
    dict.set_item("candidate_ra_sigma_arcsec", ra_sigma.into_pyarray(py))?;
    dict.set_item("candidate_dec_sigma_arcsec", dec_sigma.into_pyarray(py))?;
    dict.set_item(
        "candidate_position_angle_deg",
        position_angle.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_marginal_volume_reduction",
        volume_reduction.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_marginal_position_improvement",
        position_improvement.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_post_along_track_sigma_arcsec",
        post_along_track.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_post_cross_track_sigma_arcsec",
        post_cross_track.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_cumulative_position_sigma_km",
        cum_position_sigma.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_cumulative_velocity_sigma_m_s",
        cum_velocity_sigma.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_cumulative_semi_major_km",
        cum_semi_major.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_cumulative_semi_minor_km",
        cum_semi_minor.into_pyarray(py),
    )?;
    dict.set_item("candidate_cumulative_log_det", cum_log_det.into_pyarray(py))?;
    dict.set_item("candidate_active_width", active_width.into_pyarray(py))?;
    dict.set_item(
        "candidate_sky_mean_shift_arcsec",
        sky_mean_shift.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_curvature_index",
        curvature_index.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_sigma_ra_stated_arcsec",
        w_sigma_ra_stated.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_sigma_dec_stated_arcsec",
        w_sigma_dec_stated.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_sigma_ra_used_arcsec",
        w_sigma_ra_used.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_sigma_dec_used_arcsec",
        w_sigma_dec_used.into_pyarray(py),
    )?;
    dict.set_item(
        "candidate_sigma_scale_applied",
        w_scale_applied.into_pyarray(py),
    )?;
    dict.set_item("candidate_sigma_source", w_source)?;
    dict.set_item("candidate_weighting_catalog", w_catalog)?;
    dict.set_item("candidate_weighting_program", w_program)?;
    dict.set_item("candidate_radar_snr", radar_snr.into_pyarray(py))?;
    dict.set_item("candidate_radar_range_km", radar_range_km.into_pyarray(py))?;
    dict.set_item("candidate_radar_mode", radar_mode.into_pyarray(py))?;
    // Ragged per-candidate notes ship as a native list-of-lists: joining
    // them on a separator would silently mangle any future note that
    // contains it, and a code mapping would drop notes the engine adds
    // later.
    dict.set_item("candidate_radar_provenance", radar_provenance)?;

    dict.set_item("ephemeris_epoch_mjd_tdb", eph_epoch.into_pyarray(py))?;
    dict.set_item("ephemeris_ra_deg", eph_ra.into_pyarray(py))?;
    dict.set_item("ephemeris_dec_deg", eph_dec.into_pyarray(py))?;

    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _compute_visibility
// ══════════════════════════════════════════════════════════

fn anchor_policy_name(p: &empyrean::AnchorPolicy) -> &'static str {
    match p {
        empyrean::AnchorPolicy::NearestObservableToMidnight => "nearest_observable_to_midnight",
        empyrean::AnchorPolicy::Midnight => "midnight",
        empyrean::AnchorPolicy::Transit => "transit",
        empyrean::AnchorPolicy::ExplicitUTC(_) => "explicit_utc",
    }
}

fn gate_name(g: Option<empyrean::Gate>) -> Option<&'static str> {
    g.map(|g| match g {
        empyrean::Gate::Elongation => "elongation",
        empyrean::Gate::Magnitude => "magnitude",
        empyrean::Gate::Elevation => "elevation",
        empyrean::Gate::Darkness => "darkness",
        empyrean::Gate::EndOfNight => "end_of_night",
    })
}

/// Survey one orbit's observability and return a flat wire dict of parallel
/// columns for the `points`, `windows`, `nights` and `anchors` quivr tables,
/// plus per-observatory metadata. `start` / `end` are MJD TDB. Night intervals
/// ride the `windows` columns with a non-negative `window_night_index` (`-1`
/// marks a whole-survey window); anchors reference their night by
/// `(obs_code, night_index)`. The anchor sky covariance rides as the same
/// packed-joint wire the ephemeris rows use (`anchor_joints`), one per anchor
/// or `None`.
#[pyfunction]
#[pyo3(signature = (orbit_dict, config_dict, start, end, step_days, orbit_id = None))]
#[allow(clippy::too_many_arguments)]
fn _compute_visibility<'py>(
    py: Python<'py>,
    orbit_dict: &Bound<'py, PyDict>,
    config_dict: &Bound<'py, PyDict>,
    start: f64,
    end: f64,
    step_days: f64,
    orbit_id: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = get_context()?;
    let orbit = build_orbit_from_dict(orbit_dict)?;
    let cfg = build_planning_config_from_dict(config_dict)?;

    let result = py
        .detach(|| {
            ctx.compute_visibility(
                &orbit,
                orbit_id,
                empyrean::Epoch::from_mjd_tdb(start),
                empyrean::Epoch::from_mjd_tdb(end),
                step_days,
                &cfg,
            )
        })
        .map_err(err_to_pyerr)?;

    let ep = |e: empyrean::Epoch| -> f64 { e.mjd_tdb().unwrap_or(f64::NAN) };
    let opt_ep = |e: Option<empyrean::Epoch>| -> f64 { e.map(ep).unwrap_or(f64::NAN) };

    // Points.
    let mut p_obs: Vec<String> = Vec::new();
    let mut p_epoch: Vec<f64> = Vec::new();
    let mut p_solar_elong: Vec<f64> = Vec::new();
    let mut p_elevation: Vec<f64> = Vec::new();
    let mut p_sun_alt: Vec<f64> = Vec::new();
    let mut p_observable: Vec<bool> = Vec::new();
    let mut p_elong_ok: Vec<bool> = Vec::new();
    let mut p_mag: Vec<f64> = Vec::new();
    let mut p_mag_ok: Vec<bool> = Vec::new();
    let mut p_elev_ok: Vec<bool> = Vec::new();
    let mut p_dark_ok: Vec<bool> = Vec::new();
    let mut p_moon_alt: Vec<f64> = Vec::new();
    let mut p_moon_az: Vec<f64> = Vec::new();
    let mut p_moon_illum: Vec<f64> = Vec::new();
    let mut p_lunar_elong: Vec<f64> = Vec::new();
    let mut p_cov_kind: Vec<i64> = Vec::new();
    let mut p_destruction_probability: Vec<f64> = Vec::new();
    let mut p_destruction_probability_upper: Vec<f64> = Vec::new();
    let mut p_destruction_probability_rung: Vec<i64> = Vec::new();
    let mut p_destruction_probability_conditioned: Vec<bool> = Vec::new();

    // Windows (whole-survey, night_index = -1; night intervals, night_index >= 0).
    let mut w_obs: Vec<String> = Vec::new();
    let mut w_night: Vec<i64> = Vec::new();
    let mut w_start: Vec<f64> = Vec::new();
    let mut w_end: Vec<f64> = Vec::new();
    let mut w_peak_elong: Vec<f64> = Vec::new();
    let mut w_brightest_mag: Vec<f64> = Vec::new();
    let mut w_hours: Vec<f64> = Vec::new();
    let mut w_max_alt: Vec<f64> = Vec::new();
    let mut w_max_alt_epoch: Vec<f64> = Vec::new();
    let mut w_closing_gate: Vec<Option<&'static str>> = Vec::new();

    // Nights.
    let mut n_obs: Vec<String> = Vec::new();
    let mut n_index: Vec<i64> = Vec::new();
    let mut n_year: Vec<i64> = Vec::new();
    let mut n_month: Vec<u32> = Vec::new();
    let mut n_day: Vec<u32> = Vec::new();
    let mut n_noon_start: Vec<f64> = Vec::new();
    let mut n_noon_end: Vec<f64> = Vec::new();
    let mut n_sunset: Vec<f64> = Vec::new();
    let mut n_civil_dusk: Vec<f64> = Vec::new();
    let mut n_nautical_dusk: Vec<f64> = Vec::new();
    let mut n_astro_dusk: Vec<f64> = Vec::new();
    let mut n_midnight: Vec<f64> = Vec::new();
    let mut n_astro_dawn: Vec<f64> = Vec::new();
    let mut n_nautical_dawn: Vec<f64> = Vec::new();
    let mut n_civil_dawn: Vec<f64> = Vec::new();
    let mut n_sunrise: Vec<f64> = Vec::new();
    let mut n_note: Vec<Option<String>> = Vec::new();

    // Anchors (circumstances flattened; the sky covariance as a packed joint).
    let mut a_obs: Vec<String> = Vec::new();
    let mut a_night: Vec<i64> = Vec::new();
    let mut a_policy: Vec<&'static str> = Vec::new();
    let mut a_epoch: Vec<f64> = Vec::new();
    let mut a_observable: Vec<bool> = Vec::new();
    let mut a_altitude: Vec<f64> = Vec::new();
    let mut a_azimuth: Vec<f64> = Vec::new();
    let mut a_sun_alt: Vec<f64> = Vec::new();
    let mut a_solar_elong: Vec<f64> = Vec::new();
    let mut a_phase: Vec<f64> = Vec::new();
    let mut a_lunar_elong: Vec<f64> = Vec::new();
    let mut a_moon_alt: Vec<f64> = Vec::new();
    let mut a_moon_illum: Vec<f64> = Vec::new();
    let mut a_mag: Vec<f64> = Vec::new();
    let mut a_sigma_mag: Vec<f64> = Vec::new();
    let mut a_sky_rate: Vec<f64> = Vec::new();
    let mut a_position_angle: Vec<f64> = Vec::new();
    let mut a_hour_angle: Vec<f64> = Vec::new();
    let mut a_cov_kind: Vec<i64> = Vec::new();
    let a_joints = pyo3::types::PyList::empty(py);

    // Per-observatory metadata (survey-wide resolved method / Earth orientation
    // replicated per observatory for a per-observatory view).
    let mut m_obs: Vec<String> = Vec::new();
    let mut m_note: Vec<Option<String>> = Vec::new();
    let mut m_resolved_method: Vec<i64> = Vec::new();
    let mut m_eo_has: Vec<bool> = Vec::new();
    let mut m_eo_bpc: Vec<u64> = Vec::new();
    let mut m_eo_analytic: Vec<u64> = Vec::new();

    let resolved_code = covariance_kind_code(result.resolved_method);
    let (eo_has, eo_bpc, eo_analytic) = match result.earth_orientation {
        Some(s) => (true, s.bpc_epochs as u64, s.analytic_iau_2006_epochs as u64),
        None => (false, 0, 0),
    };

    for ov in &result.observatory_visibility {
        m_obs.push(ov.obs_code.clone());
        m_note.push(ov.note.clone());
        m_resolved_method.push(resolved_code);
        m_eo_has.push(eo_has);
        m_eo_bpc.push(eo_bpc);
        m_eo_analytic.push(eo_analytic);

        for p in &ov.points {
            p_obs.push(ov.obs_code.clone());
            p_epoch.push(ep(p.epoch));
            p_solar_elong.push(p.solar_elongation_deg);
            p_elevation.push(nan_to_value(p.elevation_deg));
            p_sun_alt.push(nan_to_value(p.sun_altitude_deg));
            p_observable.push(p.observable);
            p_elong_ok.push(p.elongation_ok);
            p_mag.push(nan_to_value(p.mag));
            p_mag_ok.push(p.magnitude_ok);
            p_elev_ok.push(p.elevation_ok);
            p_dark_ok.push(p.darkness_ok);
            p_moon_alt.push(nan_to_value(p.moon_altitude_deg));
            p_moon_az.push(nan_to_value(p.moon_azimuth_deg));
            p_moon_illum.push(nan_to_value(p.moon_illuminated_fraction));
            p_lunar_elong.push(p.lunar_elongation_deg);
            p_cov_kind.push(p.covariance_kind.map_or(-1, covariance_kind_code));
            let (lm, lmu, lmr, lmc) =
                destruction_probability_wire(p.destruction_probability.as_ref());
            p_destruction_probability.push(lm);
            p_destruction_probability_upper.push(lmu);
            p_destruction_probability_rung.push(lmr);
            p_destruction_probability_conditioned.push(lmc);
        }

        let mut push_window = |obs: &str, night: i64, w: &empyrean::VisibilityWindow| {
            w_obs.push(obs.to_string());
            w_night.push(night);
            w_start.push(ep(w.start_epoch));
            w_end.push(ep(w.end_epoch));
            w_peak_elong.push(w.peak_elongation_deg);
            w_brightest_mag.push(nan_to_value(w.brightest_mag));
            w_hours.push(w.hours_observable);
            w_max_alt.push(nan_to_value(w.max_altitude_deg));
            w_max_alt_epoch.push(opt_ep(w.max_altitude_epoch));
            w_closing_gate.push(gate_name(w.closing_gate));
        };
        for w in &ov.windows {
            push_window(&ov.obs_code, -1, w);
        }

        for (ni, night) in ov.nights.iter().enumerate() {
            let ni = ni as i64;
            n_obs.push(ov.obs_code.clone());
            n_index.push(ni);
            n_year.push(night.local_date.0);
            n_month.push(night.local_date.1);
            n_day.push(night.local_date.2);
            n_noon_start.push(ep(night.noon_start));
            n_noon_end.push(ep(night.noon_end));
            n_sunset.push(opt_ep(night.sunset));
            n_civil_dusk.push(opt_ep(night.civil_dusk));
            n_nautical_dusk.push(opt_ep(night.nautical_dusk));
            n_astro_dusk.push(opt_ep(night.astronomical_dusk));
            n_midnight.push(opt_ep(night.local_solar_midnight));
            n_astro_dawn.push(opt_ep(night.astronomical_dawn));
            n_nautical_dawn.push(opt_ep(night.nautical_dawn));
            n_civil_dawn.push(opt_ep(night.civil_dawn));
            n_sunrise.push(opt_ep(night.sunrise));
            n_note.push(night.note.clone());
            for w in &night.intervals {
                push_window(&ov.obs_code, ni, w);
            }
            for a in &night.anchors {
                a_obs.push(ov.obs_code.clone());
                a_night.push(ni);
                a_policy.push(anchor_policy_name(&a.policy));
                a_epoch.push(opt_ep(a.epoch));
                a_observable.push(a.observable);
                match &a.circumstances {
                    Some(c) => {
                        a_altitude.push(c.altitude_deg);
                        a_azimuth.push(c.azimuth_deg);
                        a_sun_alt.push(c.sun_altitude_deg);
                        a_solar_elong.push(c.solar_elongation_deg);
                        a_phase.push(c.phase_angle_deg);
                        a_lunar_elong.push(c.lunar_elongation_deg);
                        a_moon_alt.push(nan_to_value(c.moon_altitude_deg));
                        a_moon_illum.push(nan_to_value(c.moon_illuminated_fraction));
                        a_mag.push(nan_to_value(c.mag));
                        a_sigma_mag.push(nan_to_value(c.sigma_mag));
                        a_sky_rate.push(nan_to_value(c.sky_rate));
                        a_position_angle.push(nan_to_value(c.position_angle_deg));
                        a_hour_angle.push(nan_to_value(c.hour_angle));
                        a_cov_kind.push(
                            c.sky_covariance_kind
                                .map(covariance_kind_code)
                                .unwrap_or(-1),
                        );
                        match &c.sky_covariance {
                            Some(j) => a_joints.append(packed_joint_to_pydict(py, j)?)?,
                            None => a_joints.append(py.None())?,
                        }
                    }
                    None => {
                        for col in [
                            &mut a_altitude,
                            &mut a_azimuth,
                            &mut a_sun_alt,
                            &mut a_solar_elong,
                            &mut a_phase,
                            &mut a_lunar_elong,
                            &mut a_moon_alt,
                            &mut a_moon_illum,
                            &mut a_mag,
                            &mut a_sigma_mag,
                            &mut a_sky_rate,
                            &mut a_position_angle,
                            &mut a_hour_angle,
                        ] {
                            col.push(f64::NAN);
                        }
                        a_cov_kind.push(-1);
                        a_joints.append(py.None())?;
                    }
                }
            }
        }
    }

    let out = PyDict::new(py);
    // The resolved orbit id the engine keyed the survey under: the scalar
    // every row of this single-orbit result is tagged with on the Python side.
    out.set_item("orbit_id", result.orbit_id.clone())?;
    // points
    out.set_item("point_obs_code", p_obs)?;
    out.set_item("point_epoch", p_epoch)?;
    out.set_item("point_solar_elongation_deg", p_solar_elong)?;
    out.set_item("point_elevation_deg", p_elevation)?;
    out.set_item("point_sun_altitude_deg", p_sun_alt)?;
    out.set_item("point_observable", p_observable)?;
    out.set_item("point_elongation_ok", p_elong_ok)?;
    out.set_item("point_mag", p_mag)?;
    out.set_item("point_magnitude_ok", p_mag_ok)?;
    out.set_item("point_elevation_ok", p_elev_ok)?;
    out.set_item("point_darkness_ok", p_dark_ok)?;
    out.set_item("point_moon_altitude_deg", p_moon_alt)?;
    out.set_item("point_moon_azimuth_deg", p_moon_az)?;
    out.set_item("point_moon_illuminated_fraction", p_moon_illum)?;
    out.set_item("point_lunar_elongation_deg", p_lunar_elong)?;
    out.set_item("point_covariance_kind", p_cov_kind)?;
    out.set_item("point_destruction_probability", p_destruction_probability)?;
    out.set_item(
        "point_destruction_probability_upper",
        p_destruction_probability_upper,
    )?;
    out.set_item(
        "point_destruction_probability_rung",
        p_destruction_probability_rung,
    )?;
    out.set_item(
        "point_destruction_probability_conditioned",
        p_destruction_probability_conditioned,
    )?;
    // windows
    out.set_item("window_obs_code", w_obs)?;
    out.set_item("window_night_index", w_night)?;
    out.set_item("window_start_epoch", w_start)?;
    out.set_item("window_end_epoch", w_end)?;
    out.set_item("window_peak_elongation_deg", w_peak_elong)?;
    out.set_item("window_brightest_mag", w_brightest_mag)?;
    out.set_item("window_hours_observable", w_hours)?;
    out.set_item("window_max_altitude_deg", w_max_alt)?;
    out.set_item("window_max_altitude_epoch", w_max_alt_epoch)?;
    out.set_item("window_closing_gate", w_closing_gate)?;
    // nights
    out.set_item("night_obs_code", n_obs)?;
    out.set_item("night_index", n_index)?;
    out.set_item("night_year", n_year)?;
    out.set_item("night_month", n_month)?;
    out.set_item("night_day", n_day)?;
    out.set_item("night_noon_start", n_noon_start)?;
    out.set_item("night_noon_end", n_noon_end)?;
    out.set_item("night_sunset", n_sunset)?;
    out.set_item("night_civil_dusk", n_civil_dusk)?;
    out.set_item("night_nautical_dusk", n_nautical_dusk)?;
    out.set_item("night_astronomical_dusk", n_astro_dusk)?;
    out.set_item("night_local_solar_midnight", n_midnight)?;
    out.set_item("night_astronomical_dawn", n_astro_dawn)?;
    out.set_item("night_nautical_dawn", n_nautical_dawn)?;
    out.set_item("night_civil_dawn", n_civil_dawn)?;
    out.set_item("night_sunrise", n_sunrise)?;
    out.set_item("night_note", n_note)?;
    // anchors
    out.set_item("anchor_obs_code", a_obs)?;
    out.set_item("anchor_night_index", a_night)?;
    out.set_item("anchor_policy", a_policy)?;
    out.set_item("anchor_epoch", a_epoch)?;
    out.set_item("anchor_observable", a_observable)?;
    out.set_item("anchor_altitude_deg", a_altitude)?;
    out.set_item("anchor_azimuth_deg", a_azimuth)?;
    out.set_item("anchor_sun_altitude_deg", a_sun_alt)?;
    out.set_item("anchor_solar_elongation_deg", a_solar_elong)?;
    out.set_item("anchor_phase_angle_deg", a_phase)?;
    out.set_item("anchor_lunar_elongation_deg", a_lunar_elong)?;
    out.set_item("anchor_moon_altitude_deg", a_moon_alt)?;
    out.set_item("anchor_moon_illuminated_fraction", a_moon_illum)?;
    out.set_item("anchor_mag", a_mag)?;
    out.set_item("anchor_sigma_mag", a_sigma_mag)?;
    out.set_item("anchor_sky_rate", a_sky_rate)?;
    out.set_item("anchor_position_angle_deg", a_position_angle)?;
    out.set_item("anchor_hour_angle_deg", a_hour_angle)?;
    out.set_item("anchor_sky_covariance_kind", a_cov_kind)?;
    out.set_item("anchor_joints", a_joints)?;
    // per-observatory metadata
    out.set_item("obs_code", m_obs)?;
    out.set_item("obs_note", m_note)?;
    out.set_item("obs_resolved_method", m_resolved_method)?;
    out.set_item("obs_earth_orientation_present", m_eo_has)?;
    out.set_item("obs_earth_orientation_bpc_epochs", m_eo_bpc)?;
    out.set_item(
        "obs_earth_orientation_analytic_iau_2006_epochs",
        m_eo_analytic,
    )?;
    Ok(out)
}

// ══════════════════════════════════════════════════════════
//  ODConfig dict ↔ Rust struct
// ══════════════════════════════════════════════════════════

/// Build an [`empyrean::ODConfig`] from a Python-side nested dict.
///
/// The dict structure mirrors `empyrean::ODConfig` exactly:
/// - top-level keys: `force_model`, `epsilon`, `max_iterations`, …
/// - nested sub-dicts: `iod`, `output_epoch`, `auto_escalation`,
///   `acceptability`, `rejection`, `station_radec`
///
/// Missing keys default to `ODConfig::default()` (which mirrors
/// scott's upstream defaults exactly). The Python ODConfig dataclass'
/// `to_dict()` produces the canonical input shape.
/// Read an observation-error law from its wire dict: `{"tag": "gaussian" |
/// "student_t" | "night_scale", "nu": float | None}`. An unknown tag, a `nu`
/// on the Gaussian and a missing `nu` on a heavy-tailed law are refused by
/// name here; the engine refuses a `nu` of 2 or less at the C boundary.
fn noise_model_from_wire(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<empyrean::NoiseModel> {
    let dict: Bound<'_, PyDict> = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{what} must be a dict with tag and nu")))?;
    let tag: String = dict
        .get_item("tag")?
        .ok_or_else(|| PyValueError::new_err(format!("{what} is missing its tag")))?
        .extract()?;
    let nu: Option<f64> = match dict.get_item("nu")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    match (tag.to_ascii_lowercase().as_str(), nu) {
        ("gaussian", None) => Ok(empyrean::NoiseModel::Gaussian),
        ("gaussian", Some(nu)) => Err(PyValueError::new_err(format!(
            "{what}: the Gaussian law takes no degrees of freedom, but nu = {nu} was set"
        ))),
        ("student_t", Some(nu)) => Ok(empyrean::NoiseModel::StudentT { nu }),
        ("night_scale", Some(nu)) => Ok(empyrean::NoiseModel::NightScale { nu }),
        (name @ ("student_t" | "night_scale"), None) => Err(PyValueError::new_err(format!(
            "{what}: the {name} law needs its degrees of freedom nu (> 2)"
        ))),
        (other, _) => Err(PyValueError::new_err(format!(
            "{what}: unknown error law {other:?} (expected \"gaussian\", \"student_t\" or \
             \"night_scale\")"
        ))),
    }
}

fn build_od_config_from_dict(d: &Bound<'_, PyDict>) -> PyResult<empyrean::ODConfig> {
    let mut cfg = empyrean::ODConfig::default();

    fn get_str(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_u32(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<u32>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_i32(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<i32>> {
        match d.get_item(key)? {
            Some(v) if v.is_none() => Ok(None),
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_bool(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_dict<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }

    // ── Shared ────────────────────────────────────────────────────
    if let Some(s) = get_str(d, "force_model")? {
        cfg.force_model = match s.to_ascii_lowercase().as_str() {
            "approximate" => empyrean::ForceModelTier::Approximate,
            "basic" => empyrean::ForceModelTier::Basic,
            "standard" => empyrean::ForceModelTier::Standard,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown force_model: {other}"
                )));
            }
        };
    }
    if let Some(v) = get_f64(d, "epsilon")? {
        cfg.epsilon = v;
    }
    if let Some(v) = get_usize(d, "num_threads")? {
        cfg.num_threads = std::num::NonZeroUsize::new(v).map_or(0, |n| n.get());
    }
    if let Some(s) = get_str(d, "frame")? {
        cfg.frame = match s.to_ascii_lowercase().as_str() {
            "icrf" => empyrean::Frame::ICRF,
            "eclipticj2000" | "ecliptic_j2000" | "ecliptic" => empyrean::Frame::EclipticJ2000,
            "itrf93" | "itrf_93" => empyrean::Frame::ITRF93,
            other => {
                return Err(PyValueError::new_err(format!("unknown frame: {other}")));
            }
        };
    }
    // ── Weighting (structured) ────────────────────────────────────
    if let Some(w) = get_dict(d, "weighting")? {
        cfg.weighting = weighting_from_dict(&w)?;
    }

    // ── Debiasing (structured) ────────────────────────────────────
    if let Some(b) = get_dict(d, "debiasing")? {
        let mut dc = empyrean::DebiasingConfig::default();
        if let Some(v) = get_bool(&b, "enabled")? {
            dc.enabled = v;
        }
        if let Some(s) = get_str(&b, "resolution")? {
            dc.resolution = match s.to_ascii_lowercase().as_str() {
                "standard" => empyrean::DebiasingResolution::Standard,
                "hires" => empyrean::DebiasingResolution::Hires,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown debiasing resolution: {other}"
                    )));
                }
            };
        }
        if let Some(p) = b.get_item("bias_dat_path")?
            && !p.is_none()
        {
            let s: String = p.extract()?;
            dc.bias_dat_path = Some(std::path::PathBuf::from(s));
        }
        cfg.debiasing = dc;
    }
    if let Some(v) = d.get_item("excluded_perturbers_naif")? {
        let list: Vec<i32> = v.extract()?;
        cfg.excluded_perturbers = list
            .into_iter()
            .map(|naif| {
                empyrean::Origin::from_naif_id(naif).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown NAIF id in excluded_perturbers: {naif}"))
                })
            })
            .collect::<PyResult<_>>()?;
    }

    // ── Origin policy ─────────────────────────────────────────────
    if let Some(op) = get_dict(d, "origin")? {
        let mode = get_str(&op, "mode")?
            .ok_or_else(|| PyValueError::new_err("origin.mode is required"))?;
        cfg.origin = match mode.to_ascii_lowercase().as_str() {
            "auto" => empyrean::OriginPolicy::Auto,
            "explicit" => {
                let naif = get_i32(&op, "naif_id")?.ok_or_else(|| {
                    PyValueError::new_err("origin.naif_id is required when mode = 'explicit'")
                })?;
                let origin = empyrean::Origin::from_naif_id(naif).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown NAIF id in origin.naif_id: {naif}"))
                })?;
                empyrean::OriginPolicy::Explicit(origin)
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown origin.mode: {other}"
                )));
            }
        };
    }

    // ── IOD ───────────────────────────────────────────────────────
    if let Some(iod) = get_dict(d, "iod")? {
        if let Some(v) = get_u32(&iod, "max_triplet_attempts")? {
            cfg.iod.max_triplet_attempts = v;
        }
        if let Some(v) = get_f64(&iod, "max_triplet_span_days")? {
            cfg.iod.max_triplet_span_days = v;
        }
        if let Some(v) = get_f64(&iod, "opposition_gap_days")? {
            cfg.iod.opposition_gap_days = v;
        }
        if let Some(v) = get_f64(&iod, "max_iod_arc_days")? {
            cfg.iod.max_iod_arc_days = v;
        }
        if let Some(v) = get_f64(&iod, "curvature_snr_threshold")? {
            cfg.iod.curvature_snr_threshold = v;
        }
        if let Some(v) = get_f64(&iod, "max_iod_fractional_sigma_a")? {
            cfg.iod.max_iod_fractional_sigma_a = v;
        }
    }

    // ── Output epoch ──────────────────────────────────────────────
    if let Some(oe) = get_dict(d, "output_epoch")? {
        let mode = get_str(&oe, "mode")?
            .ok_or_else(|| PyValueError::new_err("output_epoch.mode is required"))?;
        cfg.output_epoch = match mode.to_ascii_lowercase().as_str() {
            "mid_arc" | "midarc" => empyrean::OutputEpoch::MidArc,
            "last_observation" | "last" => empyrean::OutputEpoch::LastObservation,
            "iod_epoch" | "iod" => empyrean::OutputEpoch::IODEpoch,
            "explicit" | "epoch" => {
                let mjd = get_f64(&oe, "mjd_tdb")?.ok_or_else(|| {
                    PyValueError::new_err("output_epoch.mjd_tdb is required when mode = 'explicit'")
                })?;
                // The wire carries MJD TDB; wrap as a TDB `Epoch` (the
                // wrapper converts at the FFI).
                empyrean::OutputEpoch::Epoch(empyrean::Epoch::from_mjd_tdb(mjd))
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown output_epoch.mode: {other}"
                )));
            }
        };
    }

    // ── DC ────────────────────────────────────────────────────────
    if let Some(v) = get_u32(d, "max_iterations")? {
        cfg.max_iterations = v;
    }
    if let Some(v) = get_f64(d, "convergence_tol")? {
        cfg.convergence_tol = v;
    }
    if let Some(v) = get_bool(d, "allow_arc_truncation")? {
        cfg.allow_arc_truncation = v;
    }
    if let Some(v) = get_bool(d, "coorbital_enabled")? {
        cfg.coorbital_enabled = v;
    }
    if let Some(s) = get_str(d, "solve_for")? {
        cfg.solve_for = match s.to_ascii_lowercase().as_str() {
            "state_only" | "state" => empyrean::SolveForParams::StateOnly,
            "state_and_nongrav" | "state_and_non_grav" => empyrean::SolveForParams::StateAndNonGrav,
            "auto" => empyrean::SolveForParams::Auto,
            other => {
                return Err(PyValueError::new_err(format!("unknown solve_for: {other}")));
            }
        };
    }
    // Explicit per-axis solve request (overrides the coarse `solve_for`).
    if let Some(sf) = get_dict(d, "solve_for_flags")? {
        // Dispositions, not flags. A bool cannot say whether an
        // unsolved axis is CONSIDERED, its uncertainty inflating the
        // posterior through its measurement partials, or FIXED, which
        // contributes nothing. The two produce different covariances,
        // so the tag is required to say which and a bool is refused by
        // name rather than coerced.
        let disposition = |key: &str| -> PyResult<empyrean::ParamDisposition> {
            match sf.get_item(key)? {
                None => Ok(empyrean::ParamDisposition::Fixed),
                Some(v) => {
                    if v.is_instance_of::<pyo3::types::PyBool>() {
                        return Err(PyValueError::new_err(format!(
                            "solve_for_flags[{key}] is a bool; pass \"solved\", \
                             \"considered\" or \"fixed\", True/False cannot say \
                             whether an unsolved axis is considered (its uncertainty \
                             reaches the posterior) or fixed (it contributes nothing)"
                        )));
                    }
                    let tag: String = v.extract()?;
                    match tag.as_str() {
                        "fixed" => Ok(empyrean::ParamDisposition::Fixed),
                        "solved" => Ok(empyrean::ParamDisposition::Solved),
                        "considered" => Ok(empyrean::ParamDisposition::Considered),
                        other => Err(PyValueError::new_err(format!(
                            "solve_for_flags[{key}]: unknown disposition {other:?}; \
                             expected \"fixed\", \"solved\" or \"considered\""
                        ))),
                    }
                }
            }
        };
        // The Marsden block is three independent coefficients (A1, A2, A3),
        // so its disposition is a list of exactly three tags.
        let mut marsden = [empyrean::ParamDisposition::Fixed; 3];
        if let Some(list) = sf.get_item("marsden")? {
            let tags: Vec<String> = list.extract()?;
            if tags.len() != 3 {
                return Err(PyValueError::new_err(format!(
                    "solve_for_flags['marsden'] has {} entries; it must name the \
                     disposition of each of A1, A2 and A3 (three entries)",
                    tags.len()
                )));
            }
            for (i, tag) in tags.iter().enumerate() {
                marsden[i] = match tag.as_str() {
                    "fixed" => empyrean::ParamDisposition::Fixed,
                    "solved" => empyrean::ParamDisposition::Solved,
                    "considered" => empyrean::ParamDisposition::Considered,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "solve_for_flags['marsden'][{i}]: unknown disposition \
                             {other:?}; expected \"fixed\", \"solved\" or \
                             \"considered\""
                        )));
                    }
                };
            }
        }
        let mut thrust = [empyrean::ParamDisposition::Fixed; empyrean::MAX_THRUST_SEGMENTS];
        if let Some(list) = sf.get_item("thrust")? {
            let tags: Vec<String> = list.extract()?;
            if tags.len() > empyrean::MAX_THRUST_SEGMENTS {
                return Err(PyValueError::new_err(format!(
                    "solve_for_flags['thrust'] has {} entries but the engine's \
                     maximum is {}, the 17-column wide budget is shared across the \
                     state, Marsden, DT, AMRAT and thrust axes",
                    tags.len(),
                    empyrean::MAX_THRUST_SEGMENTS
                )));
            }
            for (i, tag) in tags.iter().enumerate() {
                thrust[i] = match tag.as_str() {
                    "fixed" => empyrean::ParamDisposition::Fixed,
                    "solved" => empyrean::ParamDisposition::Solved,
                    "considered" => empyrean::ParamDisposition::Considered,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "solve_for_flags['thrust'][{i}]: unknown disposition \
                             {other:?}; expected \"fixed\", \"solved\" or \
                             \"considered\""
                        )));
                    }
                };
            }
        }
        cfg.solve_for = empyrean::SolveForParams::Explicit(empyrean::SolveFor {
            marsden,
            dt: disposition("dt")?,
            amrat: disposition("amrat")?,
            thrust,
        });
    }
    if let Some(v) = get_bool(d, "allow_unbracketed_maneuvers")? {
        cfg.allow_unbracketed_maneuvers = v;
    }
    if let Some(v) = get_bool(d, "assess_expansion_validity")? {
        cfg.assess_expansion_validity = v;
    }
    if let Some(name) = get_str(d, "seed_prior")? {
        cfg.seed_prior = name
            .parse::<empyrean::SeedPrior>()
            .map_err(PyValueError::new_err)?;
    }
    if let Some(ph) = get_dict(d, "photometry")? {
        let mut pc = empyrean::PhotometryConfig::default();
        if let Some(m) = get_str(&ph, "model")? {
            pc.model = match m.to_ascii_lowercase().as_str() {
                "auto" => empyrean::PhotometryModel::Auto,
                "honly" | "h_only" | "h" => empyrean::PhotometryModel::HOnly,
                "hg" => empyrean::PhotometryModel::HG,
                "hg12" => empyrean::PhotometryModel::HG12,
                "hg1g2" => empyrean::PhotometryModel::HG1G2,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown photometry model: {other}"
                    )));
                }
            };
        }
        if let Some(v) = get_f64(&ph, "sigma_lightcurve")? {
            pc.sigma_lightcurve = v;
        }
        if let Some(v) = get_bool(&ph, "include_rejected")? {
            pc.include_rejected = v;
        }
        if let Some(v) = get_u32(&ph, "max_irls_iterations")? {
            pc.max_irls_iterations = v;
        }
        if let Some(v) = get_f64(&ph, "huber_k")? {
            pc.huber_k = v;
        }
        // Band→V conversions: a mapping {code: (offset_to_v, sigma)} layered
        // onto the MPC Magnitude Bands table. A supplied entry replaces a
        // code or adds one the default does not carry (the LSST `L*` codes,
        // …); the comet flags `T`/`N` are refused by the fit regardless.
        if let Some(bc) = get_dict(&ph, "band_conversions")? {
            let mut table = empyrean::BandConversions::default();
            for (key, value) in bc.iter() {
                let code: String = key.extract().map_err(|_| {
                    PyValueError::new_err(
                        "photometry.band_conversions keys must be band-code strings",
                    )
                })?;
                // The value is an (offset_to_v, sigma) pair, accepted as any
                // 2-element sequence (the wire carries a list; a caller's tuple
                // works too).
                let pair: Vec<f64> = value.extract().map_err(|_| {
                    PyValueError::new_err(format!(
                        "photometry.band_conversions[{code:?}] must be an (offset_to_v, sigma) \
                         pair of floats"
                    ))
                })?;
                if pair.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "photometry.band_conversions[{code:?}] must be an (offset_to_v, sigma) \
                         pair of floats, got {} values",
                        pair.len()
                    )));
                }
                table = table.with(
                    &code,
                    empyrean::BandConversion {
                        offset_to_v: pair[0],
                        sigma: pair[1],
                    },
                );
            }
            pc.band_conversions = table;
        }
        cfg.photometry = Some(pc);
    }

    if let Some(ae) = get_dict(d, "auto_escalation")? {
        if let Some(v) = get_f64(&ae, "reduced_chi2")? {
            cfg.auto_escalation.reduced_chi2 = v;
        }
        if let Some(v) = get_f64(&ae, "at_ct_ratio")? {
            cfg.auto_escalation.at_ct_ratio = v;
        }
        if let Some(v) = get_f64(&ae, "min_arc_days")? {
            cfg.auto_escalation.min_arc_days = v;
        }
        if let Some(v) = get_u32(&ae, "min_n_obs")? {
            cfg.auto_escalation.min_n_obs = v;
        }
    }
    if let Some(ac) = get_dict(d, "acceptability")? {
        if let Some(v) = get_f64(&ac, "reduced_chi2")? {
            cfg.acceptability.reduced_chi2 = v;
        }
        if let Some(v) = get_f64(&ac, "rms_arcsec")? {
            cfg.acceptability.rms_arcsec = v;
        }
        if let Some(v) = get_f64(&ac, "at_ct_ratio")? {
            cfg.acceptability.at_ct_ratio = v;
        }
        if let Some(v) = get_f64(&ac, "min_arc_days")? {
            cfg.acceptability.min_arc_days = v;
        }
        if let Some(v) = get_f64(&ac, "fractional_sigma_a")? {
            cfg.acceptability.fractional_sigma_a = v;
        }
        if let Some(v) = get_f64(&ac, "min_selected_fraction")? {
            cfg.acceptability.min_selected_fraction = v;
        }
        if let Some(v) = get_f64(&ac, "min_selected_arc_fraction")? {
            cfg.acceptability.min_selected_arc_fraction = v;
        }
        if let Some(v) = get_f64(&ac, "max_trailing_gap_days")? {
            cfg.acceptability.max_trailing_gap_days = v;
        }
    }
    if let Some(v) = get_bool(d, "fit_station_biases")? {
        cfg.fit_station_biases = v;
    }
    if let Some(srd) = get_dict(d, "station_radec")? {
        if let Some(v) = get_f64(&srd, "sigma_prior_arcsec")? {
            cfg.station_radec.sigma_prior_arcsec = v;
        }
        if let Some(v) = get_usize(&srd, "min_obs_per_station")? {
            cfg.station_radec.min_obs_per_station = v;
        }
    }
    if let Some(v) = get_bool(d, "use_span_grouping")? {
        cfg.use_span_grouping = v;
    }

    // ── Rejection ─────────────────────────────────────────────────
    if let Some(rej) = get_dict(d, "rejection")? {
        // The wrapper's `enabled` is a tri-state (`Option<bool>`): a bool
        // declares it, `None` leaves it to the engine (which refuses it
        // beside a heavy-tailed law rather than choose).
        if let Some(v) = rej.get_item("enabled")? {
            cfg.rejection.enabled = if v.is_none() {
                None
            } else {
                Some(v.extract::<bool>()?)
            };
        }
        if let Some(s) = get_str(&rej, "kind")? {
            cfg.rejection.kind = match s.to_ascii_lowercase().as_str() {
                "adaptive" => empyrean::RejectionKind::Adaptive,
                "cmc2003" => empyrean::RejectionKind::CMC2003,
                "blunder" => empyrean::RejectionKind::Blunder,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "rejection.kind must be 'adaptive', 'cmc2003' or 'blunder' (got \
                         '{other}')"
                    )));
                }
            };
        }
        if let Some(v) = get_f64(&rej, "chi2_base")? {
            cfg.rejection.chi2_base = v;
        }
        if let Some(v) = get_f64(&rej, "lambda")? {
            cfg.rejection.lambda = v;
        }
        if let Some(v) = get_f64(&rej, "max_threshold")? {
            cfg.rejection.max_threshold = v;
        }
        if let Some(v) = get_f64(&rej, "chi2_rej")? {
            cfg.rejection.chi2_rej = v;
        }
        if let Some(v) = get_f64(&rej, "chi2_rec")? {
            cfg.rejection.chi2_rec = v;
        }
        if let Some(v) = rej.get_item("schedule")?
            && !v.is_none()
        {
            let name: String = v.extract()?;
            cfg.rejection.schedule = Some(match name.to_ascii_lowercase().as_str() {
                "worst_first" => empyrean::RejectionSchedule::WorstFirst,
                "simultaneous" => empyrean::RejectionSchedule::Simultaneous,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "rejection.schedule must be None, 'worst_first' or 'simultaneous' (got \
                         '{other}')"
                    )));
                }
            });
        }
        if let Some(v) = rej.get_item("max_rejected_rows")?
            && !v.is_none()
        {
            cfg.rejection.max_rejected_rows = Some(v.extract::<usize>()?);
        }
    }
    if let Some(v) = get_bool(d, "auto_force_model")? {
        cfg.auto_force_model = v;
    }
    if let Some(s) = get_str(d, "output_representation")? {
        cfg.output_representation = match s.to_ascii_lowercase().as_str() {
            "cartesian" => empyrean::Representation::Cartesian,
            "keplerian" => empyrean::Representation::Keplerian,
            "cometary" => empyrean::Representation::Cometary,
            "spherical" => empyrean::Representation::Spherical,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown output_representation: {other}"
                )));
            }
        };
    }
    if let Some(m) = uncertainty_method_from_subdict(d)? {
        cfg.uncertainty_method = m;
    }

    Ok(cfg)
}

// ══════════════════════════════════════════════════════════
//  PropagationConfig dict ↔ Rust struct
// ══════════════════════════════════════════════════════════

/// Apply a Python-side nested propagation-config dict (the shape
/// produced by `PropagationConfig.to_dict()`) onto an existing Rust
/// [`empyrean::PropagationConfig`].
///
/// Missing keys / sub-dicts leave the corresponding fields unchanged,
/// so callers can pass a partial dict to override just a few knobs on
/// top of `PropagationConfig::default()`.
fn apply_propagation_config_dict(
    cfg: &mut empyrean::PropagationConfig,
    d: &Bound<'_, PyDict>,
) -> PyResult<()> {
    fn get_str(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_bool(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }
    fn get_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
        match d.get_item(key)? {
            Some(v) => match v.extract::<Option<f64>>() {
                Ok(opt) => Ok(opt),
                Err(_) => Ok(Some(v.extract()?)),
            },
            None => Ok(None),
        }
    }
    fn get_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
        match d.get_item(key)? {
            Some(v) => match v.extract::<Option<usize>>() {
                Ok(opt) => Ok(opt),
                Err(_) => Ok(Some(v.extract()?)),
            },
            None => Ok(None),
        }
    }
    fn get_dict<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        match d.get_item(key)? {
            Some(v) => Ok(Some(v.extract()?)),
            None => Ok(None),
        }
    }

    if let Some(s) = get_str(d, "force_model")? {
        cfg.force_model = match s.to_ascii_lowercase().as_str() {
            "approximate" => empyrean::ForceModelTier::Approximate,
            "basic" => empyrean::ForceModelTier::Basic,
            "standard" => empyrean::ForceModelTier::Standard,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown force_model: {other}"
                )));
            }
        };
    }
    if let Some(v) = d.get_item("excluded_perturbers_naif")? {
        let list: Vec<i32> = v.extract()?;
        cfg.excluded_perturbers = list
            .into_iter()
            .map(|naif| {
                empyrean::Origin::from_naif_id(naif).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown NAIF id in excluded_perturbers: {naif}"))
                })
            })
            .collect::<PyResult<_>>()?;
    }
    if let Some(s) = get_str(d, "uncertainty_method")? {
        cfg.uncertainty_method = match s.to_ascii_lowercase().as_str() {
            "first_order" => empyrean::UncertaintyMethod::FirstOrder,
            "second_order" => empyrean::UncertaintyMethod::SecondOrder,
            // The AUTO uncertainty method. Matches the flat-arg tag-4 path so both the
            // `uncertainty_method=AUTO` sugar and a config carrying it
            // resolve to the same wrapper variant; without this arm the
            // wire dict silently overrode the flat-arg auto() with
            // first_order.
            "auto" => empyrean::UncertaintyMethod::auto(),
            // Sigma-point / Monte Carlo build the real wrapper variants
            // with their DEFAULT parameters. The wire dict cannot carry the
            // per-variant params (n_sigma / samples_per_plane / n_samples /
            // seed); those travel on the flat `_propagate` /
            // `_generate_ephemeris` args, which are re-applied AFTER this
            // dict so a parametric request is never lost. Mapping to the
            // real variant here (instead of the old silent downgrade to
            // FirstOrder) keeps a config-dict-only caller honest: a dict
            // asking for sigma_point / monte_carlo resolves to
            // sigma-point / Monte-Carlo, not a silently substituted
            // first-order covariance.
            "sigma_point" => empyrean::UncertaintyMethod::sigma_point(),
            "monte_carlo" => empyrean::UncertaintyMethod::monte_carlo(1000),
            // Adaptive Gaussian mixture (AGM) with its DEFAULT parameters.
            // The wire dict cannot carry the per-variant params (threshold /
            // max_depth / components_per_split); those travel on the flat
            // `gm_*` args, which are re-applied AFTER this dict so a
            // parametric request is never lost. Mapping to the real variant
            // here (instead of a silent downgrade to FirstOrder) keeps a
            // config-dict-only caller honest.
            "gaussian_mixture" => empyrean::UncertaintyMethod::gaussian_mixture(),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown uncertainty_method: {other}"
                )));
            }
        };
    }
    if let Some(v) = get_bool(d, "compute_stm")? {
        cfg.compute_stm = v;
    }
    if let Some(s) = get_str(d, "frame")? {
        cfg.frame = match s.to_ascii_lowercase().as_str() {
            "icrf" => empyrean::Frame::ICRF,
            "eclipticj2000" | "ecliptic_j2000" | "ecliptic" => empyrean::Frame::EclipticJ2000,
            "itrf93" | "itrf_93" => empyrean::Frame::ITRF93,
            other => {
                return Err(PyValueError::new_err(format!("unknown frame: {other}")));
            }
        };
    }
    if let Some(events) = get_dict(d, "events")? {
        if let Some(v) = get_bool(&events, "close_approaches")? {
            cfg.events.close_approaches = v;
        }
        if let Some(v) = get_bool(&events, "impacts")? {
            cfg.events.impacts = v;
        }
        if let Some(v) = get_bool(&events, "atmospheric")? {
            cfg.events.atmospheric = v;
        }
        if let Some(v) = get_bool(&events, "possible_impacts")? {
            cfg.events.possible_impacts = v;
        }
        if let Some(v) = get_bool(&events, "shadow_events")? {
            cfg.events.shadow_events = v;
        }
        if let Some(v) = events.get_item("body_filter_naif")? {
            let list: Vec<i32> = v.extract()?;
            cfg.events.body_filter = list
                .into_iter()
                .map(|naif| {
                    empyrean::Origin::from_naif_id(naif).ok_or_else(|| {
                        PyValueError::new_err(format!("unknown NAIF id in body_filter: {naif}"))
                    })
                })
                .collect::<PyResult<_>>()?;
        }
        if let Some(v) = get_bool(&events, "dense_output")? {
            cfg.events.dense_output = v;
        }
        if let Some(v) = get_f64(&events, "dense_output_cadence_days")? {
            cfg.events.dense_output_cadence_days = v;
        }
        if let Some(v) = get_bool(&events, "detection_enabled")? {
            cfg.events.detection_enabled = v;
        }
        // The two enum fields arrive as the engine's own variant names,
        // lowercased. An unrecognised value is refused by name rather
        // than falling back to the default; a config string that is
        // silently ignored is the failure this whole reader guards
        // against.
        if let Some(s) = get_str(&events, "dense_origin")? {
            cfg.events.dense_origin = match s.to_ascii_lowercase().as_str() {
                "bodycentric" => empyrean::DenseOrigin::Bodycentric,
                "barycentric" => empyrean::DenseOrigin::Barycentric,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown dense_origin: {other} (expected \"bodycentric\" or \
                         \"barycentric\")"
                    )));
                }
            };
        }
        if let Some(s) = get_str(&events, "capture_criterion")? {
            cfg.events.capture_criterion = match s.to_ascii_lowercase().as_str() {
                "population" => empyrean::CaptureCriterion::Population,
                "individual" => empyrean::CaptureCriterion::Individual,
                "energy_only" | "energyonly" => empyrean::CaptureCriterion::EnergyOnly,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown capture_criterion: {other} (expected \"population\", \
                         \"individual\" or \"energy_only\")"
                    )));
                }
            };
        }
    }
    if let Some(diag) = get_dict(d, "diagnostics")? {
        if let Some(v) = get_bool(&diag, "sensitivity")? {
            cfg.diagnostics.sensitivity = v;
        }
        if let Some(v) = get_bool(&diag, "nonlinearity")? {
            cfg.diagnostics.nonlinearity = v;
        }
        if let Some(v) = get_bool(&diag, "lyapunov")? {
            cfg.diagnostics.lyapunov = v;
        }
        if let Some(v) = get_bool(&diag, "keyholes")? {
            cfg.diagnostics.keyholes = v;
        }
        if let Some(v) = get_bool(&diag, "bifurcations")? {
            cfg.diagnostics.bifurcations = v;
        }
        if let Some(v) = get_usize(&diag, "sample_stride")? {
            cfg.diagnostics.sample_stride = v;
        }
        // Threshold fields are Optional<f64>: Python None becomes None,
        // a number becomes Some(value).
        cfg.diagnostics.sensitivity_threshold =
            get_f64(&diag, "sensitivity_threshold")?.or(cfg.diagnostics.sensitivity_threshold);
        cfg.diagnostics.lyapunov_threshold =
            get_f64(&diag, "lyapunov_threshold")?.or(cfg.diagnostics.lyapunov_threshold);
        cfg.diagnostics.nonlinearity_threshold =
            get_f64(&diag, "nonlinearity_threshold")?.or(cfg.diagnostics.nonlinearity_threshold);
    }
    if let Some(v) = get_usize(d, "num_threads")? {
        cfg.num_threads = std::num::NonZeroUsize::new(v);
    }
    if let Some(adv) = get_dict(d, "advanced")? {
        if let Some(v) = get_str(&adv, "integrator")? {
            // Case-insensitive match, accepts "GR15", "gr15", "Gr15".
            cfg.advanced.integrator = match v.to_lowercase().as_str() {
                "gr15" => empyrean::IntegratorChoice::GR15,
                "dop853" => empyrean::IntegratorChoice::DOP853,
                other => {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "advanced.integrator = {other:?}; valid choices are \"GR15\" \
                         (default) and \"DOP853\". IAS15 is not built into the empyrean \
                         distribution."
                    )));
                }
            };
        }
        if let Some(v) = get_f64(&adv, "epsilon")? {
            cfg.advanced.epsilon = Some(v);
        }
        cfg.advanced.dt_initial = get_f64(&adv, "dt_initial")?.or(cfg.advanced.dt_initial);
        cfg.advanced.dt_min = get_f64(&adv, "dt_min")?.or(cfg.advanced.dt_min);
        if let Some(v) = get_usize(&adv, "max_steps")? {
            cfg.advanced.max_steps = v;
        }
        if let Some(v) = get_usize(&adv, "max_dense_steps")? {
            cfg.advanced.max_dense_steps = v;
        }
        if let Some(v) = get_bool(&adv, "cache_integrator_steps")? {
            cfg.advanced.cache_integrator_steps = v;
        }
        if let Some(os) = get_dict(&adv, "origin_switching")? {
            if let Some(v) = get_bool(&os, "enabled")? {
                cfg.advanced.origin_switching.enabled = v;
            }
            if let Some(v) = get_f64(&os, "hysteresis")? {
                cfg.advanced.origin_switching.hysteresis = v;
            }
        }
    }
    if let Some(v) = get_bool(d, "assess_expansion_validity")? {
        cfg.assess_expansion_validity = v;
    }
    if let Some(s) = get_str(d, "ephemeris_overlap_policy")? {
        cfg.ephemeris_overlap_policy = match s.to_ascii_lowercase().as_str() {
            "substitute_spk" => empyrean::EphemerisOverlapPolicy::SubstituteSPK,
            "exclude_and_integrate" => empyrean::EphemerisOverlapPolicy::ExcludeAndIntegrate,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ephemeris_overlap_policy: {other:?}; valid choices are \
                     \"substitute_spk\" and \"exclude_and_integrate\""
                )));
            }
        };
    }
    Ok(())
}

/// Build an [`empyrean::EphemerisConfig`] from a Python-side nested dict
/// (the shape produced by `EphemerisConfig.to_dict()`).
fn build_ephemeris_config_from_dict(d: &Bound<'_, PyDict>) -> PyResult<empyrean::EphemerisConfig> {
    let mut cfg = empyrean::EphemerisConfig::default();
    if let Some(prop) = d.get_item("propagation")? {
        let prop_d: Bound<'_, PyDict> = prop.extract()?;
        apply_propagation_config_dict(&mut cfg.propagation, &prop_d)?;
    }
    if let Some(v) = d.get_item("compute_diagnostics")? {
        cfg.compute_diagnostics = v.extract()?;
    }
    // `propagation` is the shared PropagationConfig, so it carries
    // `events` / `diagnostics` blocks that ephemeris generation has no
    // home for. Surface that here as a ValueError, the same class the
    // other unsupported-request rejections on this path use, and the
    // one `generate_ephemeris`'s own docs promise, rather than letting
    // it arrive later as a RuntimeError from the FFI call.
    cfg.validate()
        .map_err(|e| PyValueError::new_err(e.message))?;
    Ok(cfg)
}

// ══════════════════════════════════════════════════════════
//  Time-scale and ISO 8601 conversion
// ══════════════════════════════════════════════════════════

fn parse_scale(s: &str) -> PyResult<empyrean::TimeScale> {
    empyrean::TimeScale::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn _convert_epochs<'py>(
    py: Python<'py>,
    mjd: PyReadonlyArray1<'py, f64>,
    from_scale: &str,
    to_scale: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let from = parse_scale(from_scale)?;
    let to = parse_scale(to_scale)?;
    let arr = mjd.as_array();
    let mut out = Array1::<f64>::zeros(arr.len());
    if from == to {
        out.assign(&arr.to_owned());
        return Ok(out.into_pyarray(py));
    }
    for (i, m) in arr.iter().enumerate() {
        // Numeric conversion: no text is formed on the way.
        out[i] = empyrean::mjd_to_mjd(*m, from, to).map_err(to_pyerr)?;
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn _iso_to_mjd<'py>(
    py: Python<'py>,
    iso: Vec<String>,
    scale: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let target = parse_scale(scale)?;
    let mut out = Array1::<f64>::zeros(iso.len());
    for (i, s) in iso.iter().enumerate() {
        out[i] = empyrean::iso_to_mjd(s, target).map_err(to_pyerr)?;
    }
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn _mjd_to_iso(mjd: PyReadonlyArray1<'_, f64>, scale: &str) -> PyResult<Vec<String>> {
    let source = parse_scale(scale)?;
    let arr = mjd.as_array();
    let mut out = Vec::with_capacity(arr.len());
    for m in arr.iter() {
        out.push(empyrean::mjd_to_iso(*m, source).map_err(to_pyerr)?);
    }
    Ok(out)
}

// ══════════════════════════════════════════════════════════
//  _split_gaussian
// ══════════════════════════════════════════════════════════

#[pyfunction]
fn _split_gaussian<'py>(
    py: Python<'py>,
    mean: PyReadonlyArray1<'py, f64>,
    covariance: PyReadonlyArray2<'py, f64>,
    k: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mean_arr = mean.as_array();
    let cov_arr = covariance.as_array();

    if mean_arr.len() != 6 {
        return Err(PyValueError::new_err("mean must have 6 elements"));
    }
    if cov_arr.shape() != [6, 6] {
        return Err(PyValueError::new_err("covariance must be 6x6"));
    }

    let mut m = [0.0; 6];
    for i in 0..6 {
        m[i] = mean_arr[i];
    }
    let mut c = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            c[i][j] = cov_arr[[i, j]];
        }
    }

    // The engine's own split (the tabulated library, unequal weights), the one
    // the Rust wrapper and the C ABI return: a split of the same input is the
    // same mixture in every channel. A refusal of the input rides the dict as
    // a named kind, for the Python layer to raise as its typed exception.
    let dict = PyDict::new(py);
    let components = match empyrean::split_gaussian(&m, &c, k) {
        Ok(components) => components,
        Err(e) => match e.split_refusal() {
            Some(refusal) => {
                let (kind, kk, max) = match refusal {
                    empyrean::GaussianSplitRefusal::InvalidK => ("invalid_k", 0, 0),
                    empyrean::GaussianSplitRefusal::KAboveLibrary { k, max } => {
                        ("k_above_library", k, max)
                    }
                    empyrean::GaussianSplitRefusal::InvalidDirection => ("invalid_direction", 0, 0),
                    empyrean::GaussianSplitRefusal::NonFiniteInput => ("non_finite_input", 0, 0),
                    empyrean::GaussianSplitRefusal::NegativeVarianceAlongDirection => {
                        ("negative_variance_along_direction", 0, 0)
                    }
                    empyrean::GaussianSplitRefusal::DegenerateVarianceAlongDirection => {
                        ("degenerate_variance_along_direction", 0, 0)
                    }
                };
                let refusal = PyDict::new(py);
                refusal.set_item("kind", kind)?;
                refusal.set_item("k", kk)?;
                refusal.set_item("max", max)?;
                refusal.set_item("message", e.message.clone())?;
                dict.set_item("refusal", refusal)?;
                return Ok(dict);
            }
            None => return Err(to_pyerr(e)),
        },
    };
    let n = components.len();
    let mut weights = Array1::<f64>::zeros(n);
    let mut means = Array2::<f64>::zeros((n, 6));
    let mut covs = Array3::<f64>::zeros((n, 6, 6));
    for (idx, comp) in components.iter().enumerate() {
        weights[idx] = comp.weight;
        for i in 0..6 {
            means[[idx, i]] = comp.mean[i];
            for j in 0..6 {
                covs[[idx, i, j]] = comp.covariance[i][j];
            }
        }
    }
    dict.set_item("refusal", py.None())?;
    dict.set_item("weights", PyArray1::from_owned_array(py, weights))?;
    dict.set_item("means", PyArray2::from_owned_array(py, means))?;
    dict.set_item("covariances", PyArray3::from_owned_array(py, covs))?;
    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  _eigenvector_max_6x6
// ══════════════════════════════════════════════════════════

#[pyfunction]
fn _eigenvector_max_6x6<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let arr = matrix.as_array();
    if arr.shape() != [6, 6] {
        return Err(PyValueError::new_err("matrix must be 6x6"));
    }

    let mut m = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m[i][j] = arr[[i, j]];
        }
    }

    let (eigenvalue, eigenvector) = empyrean::eigenvector_max_6x6(&m).map_err(to_pyerr)?;
    let ev_array = Array1::from_vec(eigenvector.to_vec());
    PyTuple::new(
        py,
        &[
            eigenvalue.into_pyobject(py)?.into_any(),
            PyArray1::from_owned_array(py, ev_array).into_any(),
        ],
    )
}

// ══════════════════════════════════════════════════════════
//  Module
// ══════════════════════════════════════════════════════════

// ══════════════════════════════════════════════════════════
//  OrbitBatch <-> Python dict conversion
// ══════════════════════════════════════════════════════════

fn orbit_batch_to_pydict<'py>(
    py: Python<'py>,
    batch: &empyrean::OrbitBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let n = batch.len();
    let mut epoch = Array1::<f64>::zeros(n);
    let mut elements = Array2::<f64>::zeros((n, 6));
    // The orbit's covariance is the one packed joint; its leading 6×6 is the
    // derived state block, so no separate flat covariance rides this wire.
    let mut joint = JointColumns::with_capacity(n);
    let mut representation: Vec<String> = Vec::with_capacity(n);
    let mut frame: Vec<String> = Vec::with_capacity(n);
    let mut origin = Array1::<i32>::zeros(n);
    let mut a1 = Array1::<f64>::zeros(n);
    let mut a2 = Array1::<f64>::zeros(n);
    let mut a3 = Array1::<f64>::zeros(n);
    let mut ng_alpha = Array1::<f64>::zeros(n);
    let mut ng_r0 = Array1::<f64>::zeros(n);
    let mut ng_m = Array1::<f64>::zeros(n);
    let mut ng_n = Array1::<f64>::zeros(n);
    let mut ng_k = Array1::<f64>::zeros(n);
    // NaN = "no thermal-lag delay" (distinct from a real 0.0-day delay).
    let mut non_grav_dt = Array1::<f64>::from_elem(n, f64::NAN);
    // SRP force slot. has_srp = 0 = "no SRP" (amrat/cr then NaN sentinels).
    // The AMRAT prior rides the packed joint.
    let mut has_srp = Array1::<u8>::zeros(n);
    let mut srp_amrat = Array1::<f64>::from_elem(n, f64::NAN);
    let mut srp_cr = Array1::<f64>::from_elem(n, f64::NAN);
    let mut phot_h = Array1::<f64>::from_elem(n, f64::NAN);
    let mut phot_slope1 = Array1::<f64>::zeros(n);
    let mut phot_slope2 = Array1::<f64>::zeros(n);
    let mut phot_system: Vec<Option<String>> = Vec::with_capacity(n);
    // Photometric 3×3 over (H, slope1, slope2): explicit per-row presence
    // mask, so an all-zero 3×3 on an absent row cannot be mistaken for a
    // supplied zero covariance.
    let mut has_phot_covariance = Array1::<bool>::default(n);
    let mut phot_covariance = Array3::<f64>::zeros((n, 3, 3));
    for (i, orbit) in batch.orbits.iter().enumerate() {
        epoch[i] = orbit.state.epoch.mjd_tdb().map_err(to_pyerr)?;
        for j in 0..6 {
            elements[[i, j]] = orbit.state.elements[j];
        }
        joint.push(orbit.covariance.clone());
        representation.push(
            match orbit.state.representation {
                empyrean::Representation::Cartesian => "cartesian",
                empyrean::Representation::Keplerian => "keplerian",
                empyrean::Representation::Cometary => "cometary",
                empyrean::Representation::Spherical => "spherical",
            }
            .to_string(),
        );
        frame.push(
            match orbit.state.frame {
                empyrean::Frame::ICRF => "icrf",
                empyrean::Frame::EclipticJ2000 => "ecliptic_j2000",
                empyrean::Frame::ITRF93 => "itrf93",
            }
            .to_string(),
        );
        origin[i] = orbit.state.origin.naif_id();
        a1[i] = orbit.a1;
        a2[i] = orbit.a2;
        a3[i] = orbit.a3;
        ng_alpha[i] = orbit.ng_alpha;
        ng_r0[i] = orbit.ng_r0;
        ng_m[i] = orbit.ng_m;
        ng_n[i] = orbit.ng_n;
        ng_k[i] = orbit.ng_k;
        non_grav_dt[i] = orbit.non_grav_dt.unwrap_or(f64::NAN);
        if let Some(s) = orbit.srp {
            has_srp[i] = 1;
            srp_amrat[i] = s.amrat;
            srp_cr[i] = s.cr;
        }
        match orbit.phot_system {
            Some(empyrean::PhaseFunction::HG) => {
                phot_h[i] = orbit.h_mag;
                phot_slope1[i] = orbit.slope1;
                phot_slope2[i] = orbit.slope2;
                phot_system.push(Some("HG".to_string()));
            }
            Some(empyrean::PhaseFunction::HG1G2) => {
                phot_h[i] = orbit.h_mag;
                phot_slope1[i] = orbit.slope1;
                phot_slope2[i] = orbit.slope2;
                phot_system.push(Some("HG1G2".to_string()));
            }
            Some(empyrean::PhaseFunction::HG12) => {
                phot_h[i] = orbit.h_mag;
                phot_slope1[i] = orbit.slope1;
                phot_slope2[i] = orbit.slope2;
                phot_system.push(Some("HG12".to_string()));
            }
            None => {
                phot_system.push(None);
            }
        }
        if let Some(cov) = orbit.phot_covariance {
            has_phot_covariance[i] = true;
            for r in 0..3 {
                for c in 0..3 {
                    phot_covariance[[i, r, c]] = cov[r][c];
                }
            }
        }
    }
    let dict = PyDict::new(py);
    dict.set_item("orbit_ids", batch.orbit_ids.clone())?;
    dict.set_item("object_ids", batch.object_ids.clone())?;
    dict.set_item("epoch_mjd_tdb", PyArray1::from_owned_array(py, epoch))?;
    dict.set_item("elements", PyArray2::from_owned_array(py, elements))?;
    dict.set_item("representation", representation)?;
    dict.set_item("frame", frame)?;
    dict.set_item("origin", PyArray1::from_owned_array(py, origin))?;
    dict.set_item("a1", PyArray1::from_owned_array(py, a1))?;
    dict.set_item("a2", PyArray1::from_owned_array(py, a2))?;
    dict.set_item("a3", PyArray1::from_owned_array(py, a3))?;
    dict.set_item("ng_alpha", PyArray1::from_owned_array(py, ng_alpha))?;
    dict.set_item("ng_r0", PyArray1::from_owned_array(py, ng_r0))?;
    dict.set_item("ng_m", PyArray1::from_owned_array(py, ng_m))?;
    dict.set_item("ng_n", PyArray1::from_owned_array(py, ng_n))?;
    dict.set_item("ng_k", PyArray1::from_owned_array(py, ng_k))?;
    dict.set_item("non_grav_dt", PyArray1::from_owned_array(py, non_grav_dt))?;
    dict.set_item("has_srp", PyArray1::from_owned_array(py, has_srp))?;
    dict.set_item("srp_amrat", PyArray1::from_owned_array(py, srp_amrat))?;
    dict.set_item("srp_cr", PyArray1::from_owned_array(py, srp_cr))?;
    dict.set_item("phot_h", PyArray1::from_owned_array(py, phot_h))?;
    dict.set_item("phot_slope1", PyArray1::from_owned_array(py, phot_slope1))?;
    dict.set_item("phot_slope2", PyArray1::from_owned_array(py, phot_slope2))?;
    dict.set_item("phot_system", phot_system)?;
    dict.set_item(
        "has_phot_covariance",
        PyArray1::from_owned_array(py, has_phot_covariance),
    )?;
    dict.set_item(
        "phot_covariance",
        PyArray3::from_owned_array(py, phot_covariance),
    )?;
    // The one packed joint per orbit, the covariance authority. No key at
    // all when no orbit carried a joint.
    joint.set_on(py, &dict, "")?;
    Ok(dict)
}

fn pydict_to_orbit_batch<'py>(dict: &Bound<'py, PyDict>) -> PyResult<empyrean::OrbitBatch> {
    let orbit_ids: Vec<String> = dict
        .get_item("orbit_ids")?
        .ok_or_else(|| PyValueError::new_err("missing 'orbit_ids' key"))?
        .extract()?;
    let object_ids: Vec<Option<String>> = dict
        .get_item("object_ids")?
        .ok_or_else(|| PyValueError::new_err("missing 'object_ids' key"))?
        .extract()?;
    let epoch_arr: PyReadonlyArray1<f64> = dict
        .get_item("epoch_mjd_tdb")?
        .ok_or_else(|| PyValueError::new_err("missing 'epoch_mjd_tdb' key"))?
        .extract()?;
    let elements_arr: PyReadonlyArray2<f64> = dict
        .get_item("elements")?
        .ok_or_else(|| PyValueError::new_err("missing 'elements' key"))?
        .extract()?;
    // The orbit's covariance is the one packed joint; its leading 6×6 is the
    // derived state block, so no separate flat covariance rides this wire.
    let joint_rows = joint_rows_from_dict(dict)?;
    let representation: Vec<String> = dict
        .get_item("representation")?
        .ok_or_else(|| PyValueError::new_err("missing 'representation' key"))?
        .extract()?;
    let frame: Vec<String> = dict
        .get_item("frame")?
        .ok_or_else(|| PyValueError::new_err("missing 'frame' key"))?
        .extract()?;
    let origin_arr: PyReadonlyArray1<i32> = dict
        .get_item("origin")?
        .ok_or_else(|| PyValueError::new_err("missing 'origin' key"))?
        .extract()?;
    let n = orbit_ids.len();
    if object_ids.len() != n {
        return Err(PyValueError::new_err(
            "orbit_ids / object_ids length mismatch",
        ));
    }

    joint_rows.validate_lengths(n)?;
    let epoch = epoch_arr.as_array();
    let elements = elements_arr.as_array();
    let origin = origin_arr.as_array();
    let a1_view = read_array_or_zero(dict, "a1", n)?;
    let a2_view = read_array_or_zero(dict, "a2", n)?;
    let a3_view = read_array_or_zero(dict, "a3", n)?;
    let g_alpha_view = read_array_or_zero(dict, "ng_alpha", n)?;
    let g_r0_view = read_array_or_zero(dict, "ng_r0", n)?;
    let g_m_view = read_array_or_zero(dict, "ng_m", n)?;
    let g_n_view = read_array_or_zero(dict, "ng_n", n)?;
    let g_k_view = read_array_or_zero(dict, "ng_k", n)?;
    let dt_view = read_array_or_nan(dict, "non_grav_dt", n)?;
    let srp_has_view = read_u8_array_or_zero(dict, "has_srp", n)?;
    let srp_amrat_view = read_array_or_nan(dict, "srp_amrat", n)?;
    let srp_cr_view = read_array_or_nan(dict, "srp_cr", n)?;
    // Photometry. The batch dict has carried the (system, H, slope1,
    // slope2) quad in the orbits→dict direction all along; this
    // direction dropped it on the floor, so an orbit batch written
    // through the Python I/O surface lost its photometry entirely.
    let phot_system_col: Vec<Option<String>> = match dict.get_item("phot_system")? {
        Some(obj) => obj.extract()?,
        None => vec![None; n],
    };
    if phot_system_col.len() != n {
        return Err(PyValueError::new_err(format!(
            "'phot_system' length {} != n {n}",
            phot_system_col.len()
        )));
    }
    let phot_h_view = read_array_or_nan(dict, "phot_h", n)?;
    let phot_slope1_view = read_array_or_zero(dict, "phot_slope1", n)?;
    let phot_slope2_view = read_array_or_zero(dict, "phot_slope2", n)?;
    let has_phot_cov_arr: Option<PyReadonlyArray1<bool>> = dict
        .get_item("has_phot_covariance")?
        .map(|o| o.extract())
        .transpose()?;
    let phot_cov_arr: Option<PyReadonlyArray3<f64>> = dict
        .get_item("phot_covariance")?
        .map(|o| o.extract())
        .transpose()?;
    let has_phot_cov_owned = has_phot_cov_arr.as_ref().map(|a| a.as_array().to_owned());
    let phot_cov_owned = phot_cov_arr.as_ref().map(|a| a.as_array().to_owned());

    let mut orbits = Vec::with_capacity(n);
    for i in 0..n {
        let rep = match representation[i].to_ascii_lowercase().as_str() {
            "cartesian" => empyrean::Representation::Cartesian,
            "keplerian" => empyrean::Representation::Keplerian,
            "cometary" => empyrean::Representation::Cometary,
            "spherical" => empyrean::Representation::Spherical,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown representation '{other}'"
                )));
            }
        };
        let f = match frame[i].to_ascii_lowercase().as_str() {
            "icrf" => empyrean::Frame::ICRF,
            "ecliptic_j2000" | "eclipticj2000" | "ecliptic" => empyrean::Frame::EclipticJ2000,
            "itrf93" | "itrf_93" => empyrean::Frame::ITRF93,
            other => return Err(PyValueError::new_err(format!("unknown frame '{other}'"))),
        };
        let elements_row = [
            elements[[i, 0]],
            elements[[i, 1]],
            elements[[i, 2]],
            elements[[i, 3]],
            elements[[i, 4]],
            elements[[i, 5]],
        ];
        // The orbit's covariance is the packed joint; the flat state 6×6 is
        // its derived view and is not round-tripped separately here.
        let state = empyrean::CoordinateState {
            epoch: empyrean::Epoch::from_mjd_tdb(epoch[i]),
            elements: elements_row,
            covariance: None,
            representation: rep,
            frame: f,
            origin: origin_from_naif(origin[i])?,
        };
        orbits.push(assemble_orbit(
            // The batch's own identifiers ride the orbit as well as the
            // batch's parallel arrays, so an entry point that takes the orbits
            // alone (the transform) hands the engine each orbit's real ids. An
            // empty string is the batch's "no identifier" and stays unset: the
            // boundary then names that orbit by its position, as it always has.
            Some(orbit_ids[i].clone()).filter(|s| !s.is_empty()),
            object_ids[i].clone().filter(|s| !s.is_empty()),
            state,
            a1_view[i],
            a2_view[i],
            a3_view[i],
            // Carry the full g(r) the batch schema stored; all-zero exponents
            // are the inverse-square sentinel `assemble_orbit` also maps None
            // to, so a gravity-only row round-trips identically either way.
            Some((
                g_alpha_view[i],
                g_r0_view[i],
                g_m_view[i],
                g_n_view[i],
                g_k_view[i],
            )),
            // Finite = real thermal-lag delay (incl. a meaningful 0.0);
            // NaN / absent column = no delay (None).
            dt_view[i].is_finite().then_some(dt_view[i]),
            // Photometry, including its optional 3×3. An unrecognized
            // phase-function tag is an error, not a silent "no
            // photometry": the tag came from the batch's own writer, so
            // a value this reader cannot name is a real inconsistency.
            phot_at(
                phot_system_col[i].as_deref(),
                phot_h_view[i],
                phot_slope1_view[i],
                phot_slope2_view[i],
                covariance_3x3_at(has_phot_cov_owned.as_ref(), phot_cov_owned.as_ref(), i),
            )?,
            // Continuous-thrust is input-only and variable-length; supply
            // it via `propagate`'s `thrust_arcs`.
            None,
            // SRP force slot, carried through the OrbitBatch I/O surface via
            // the explicit `has_srp` switch (never value-inferred). The AMRAT
            // prior rides the packed joint.
            (srp_has_view[i] != 0).then(|| (srp_amrat_view[i], srp_cr_view[i])),
            // The orbit's covariance, as one packed joint.
            joint_rows.joint_at(i),
        ));
    }
    empyrean::OrbitBatch::new(orbits, orbit_ids, object_ids).map_err(to_pyerr)
}

fn read_array_or_zero(dict: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<f64>> {
    match dict.get_item(key)? {
        Some(obj) => {
            let arr: PyReadonlyArray1<f64> = obj.extract()?;
            let v = arr.as_array().to_vec();
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "'{key}' length {} != orbit count {n}",
                    v.len()
                )));
            }
            Ok(v)
        }
        None => Ok(vec![0.0; n]),
    }
}

/// Read a `uint8` per-orbit array (e.g. the `has_srp` explicit switch) from
/// the batch dict, defaulting to all-zeros when the key is absent.
fn read_u8_array_or_zero(dict: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<u8>> {
    match dict.get_item(key)? {
        Some(obj) => {
            let arr: PyReadonlyArray1<u8> = obj.extract()?;
            let v = arr.as_array().to_vec();
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "'{key}' length {} != orbit count {n}",
                    v.len()
                )));
            }
            Ok(v)
        }
        None => Ok(vec![0u8; n]),
    }
}

// ══════════════════════════════════════════════════════════
//  File I/O: orbits (read + write × parquet/JSON/CSV)
// ══════════════════════════════════════════════════════════

#[pyfunction]
fn _read_orbits_parquet<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let batch = py
        .detach(|| empyrean::read_orbits_parquet(path))
        .map_err(err_to_pyerr)?;
    orbit_batch_to_pydict(py, &batch)
}

#[pyfunction]
fn _read_orbits_json<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let batch = py
        .detach(|| empyrean::read_orbits_json(path))
        .map_err(err_to_pyerr)?;
    orbit_batch_to_pydict(py, &batch)
}

#[pyfunction]
fn _read_orbits_csv<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let batch = py
        .detach(|| empyrean::read_orbits_csv(path))
        .map_err(err_to_pyerr)?;
    orbit_batch_to_pydict(py, &batch)
}

#[pyfunction]
fn _write_orbits_parquet<'py>(
    py: Python<'py>,
    path: &str,
    batch: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_orbit_batch(batch)?;
    py.detach(|| empyrean::write_orbits_parquet(path, &owned))
        .map_err(err_to_pyerr)
}

#[pyfunction]
fn _write_orbits_json<'py>(
    py: Python<'py>,
    path: &str,
    batch: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_orbit_batch(batch)?;
    py.detach(|| empyrean::write_orbits_json(path, &owned))
        .map_err(err_to_pyerr)
}

#[pyfunction]
fn _write_orbits_csv<'py>(py: Python<'py>, path: &str, batch: &Bound<'py, PyDict>) -> PyResult<()> {
    let owned = pydict_to_orbit_batch(batch)?;
    py.detach(|| empyrean::write_orbits_csv(path, &owned))
        .map_err(err_to_pyerr)
}

// ══════════════════════════════════════════════════════════
//  File I/O: ephemeris write × parquet/JSON/CSV
// ══════════════════════════════════════════════════════════

fn pydict_to_ephemeris(dict: &Bound<'_, PyDict>) -> PyResult<Vec<empyrean::EphemerisEntry>> {
    let orbit_ids: Vec<String> = dict
        .get_item("orbit_ids")?
        .ok_or_else(|| PyValueError::new_err("missing 'orbit_ids'"))?
        .extract()?;
    let obs_codes: Vec<String> = dict
        .get_item("obs_codes")?
        .ok_or_else(|| PyValueError::new_err("missing 'obs_codes'"))?
        .extract()?;
    let epochs: PyReadonlyArray1<f64> = dict
        .get_item("epoch_mjd_tdb")?
        .ok_or_else(|| PyValueError::new_err("missing 'epoch_mjd_tdb'"))?
        .extract()?;
    let ra: PyReadonlyArray1<f64> = dict
        .get_item("ra_deg")?
        .ok_or_else(|| PyValueError::new_err("missing 'ra_deg'"))?
        .extract()?;
    let dec: PyReadonlyArray1<f64> = dict
        .get_item("dec_deg")?
        .ok_or_else(|| PyValueError::new_err("missing 'dec_deg'"))?
        .extract()?;
    let n = orbit_ids.len();
    // The object each row belongs to, and the row's sky joint (the 6x6 sky
    // covariance with its tags and expansion index), both optional per row: a
    // row whose orbit carried no object id or no covariance has `None`.
    let object_ids: Vec<Option<String>> = match dict.get_item("object_ids")? {
        Some(v) => v.extract()?,
        None => vec![None; n],
    };
    if object_ids.len() != n {
        return Err(PyValueError::new_err(format!(
            "'object_ids' has {} entries for {n} rows",
            object_ids.len()
        )));
    }
    let joints: Vec<Option<empyrean::PackedJoint>> = match dict.get_item("joints")? {
        Some(v) => {
            let items: Vec<Bound<'_, PyAny>> = v.extract()?;
            items
                .iter()
                .map(|o| {
                    if o.is_none() {
                        Ok(None)
                    } else {
                        packed_joint_from_pyobj(o).map(Some)
                    }
                })
                .collect::<PyResult<Vec<_>>>()?
        }
        None => vec![None; n],
    };
    if joints.len() != n {
        return Err(PyValueError::new_err(format!(
            "'joints' has {} entries for {n} rows",
            joints.len()
        )));
    }
    // The row covariance kind rides as its wire code; it is required, like
    // the angles above, so a caller that omits it is refused by name rather
    // than having its rows labelled Linear. A retired / unknown code is
    // refused by name too.
    let cov_kind_codes: PyReadonlyArray1<u8> = dict
        .get_item("cov_kind")?
        .ok_or_else(|| PyValueError::new_err("missing 'cov_kind'"))?
        .extract()?;
    let cov_kinds: Vec<empyrean::CovarianceKind> = cov_kind_codes
        .as_array()
        .iter()
        .map(|&c| {
            empyrean::CovarianceKind::from_u8(c).map_err(|e| PyValueError::new_err(e.to_string()))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let rho = read_array_or_zero(dict, "rho_au", n)?;
    let vrho = read_array_or_zero(dict, "vrho_au_day", n)?;
    let vra = read_array_or_zero(dict, "vra_deg_day", n)?;
    let vdec = read_array_or_zero(dict, "vdec_deg_day", n)?;
    let lt = read_array_or_nan(dict, "light_time_days", n)?;
    let pa = read_array_or_nan(dict, "phase_angle_deg", n)?;
    let elong = read_array_or_nan(dict, "elongation_deg", n)?;
    let hdist = read_array_or_nan(dict, "heliocentric_distance_au", n)?;
    let mag = read_array_or_nan(dict, "mag", n)?;
    let mag_s = read_array_or_nan(dict, "mag_sigma", n)?;
    let zenith = read_array_or_nan(dict, "zenith_angle", n)?;
    let azimuth = read_array_or_nan(dict, "azimuth", n)?;
    let hour_angle = read_array_or_nan(dict, "hour_angle", n)?;
    let lunar_elong = read_array_or_nan(dict, "lunar_elongation", n)?;
    let position_angle = read_array_or_nan(dict, "position_angle", n)?;
    let sky_rate = read_array_or_nan(dict, "sky_rate", n)?;
    // The six pre-retention mixture tallies ride through this file-write path
    // the same way `cov_kind` does: required keys (a dict without them is
    // refused by name, never defaulted to absent), each in its wire form; a
    // `-1` count / NaN weight means "not carried". Presence is read off
    // `mix_n_components_total >= 0`: a real mixture always carries a
    // non-negative component count and `-1` is the dedicated absent sentinel,
    // so this one convention round-trips without ambiguity and needs no
    // separate has-flag column.
    let mix_n_components_total: PyReadonlyArray1<i64> = dict
        .get_item("mix_n_components_total")?
        .ok_or_else(|| PyValueError::new_err("missing 'mix_n_components_total'"))?
        .extract()?;
    let mix_weight_delivered: PyReadonlyArray1<f64> = dict
        .get_item("mix_weight_delivered")?
        .ok_or_else(|| PyValueError::new_err("missing 'mix_weight_delivered'"))?
        .extract()?;
    let mix_n_failed: PyReadonlyArray1<i64> = dict
        .get_item("mix_n_failed")?
        .ok_or_else(|| PyValueError::new_err("missing 'mix_n_failed'"))?
        .extract()?;
    let mix_n_unresolved: PyReadonlyArray1<i64> = dict
        .get_item("mix_n_unresolved")?
        .ok_or_else(|| PyValueError::new_err("missing 'mix_n_unresolved'"))?
        .extract()?;
    let mix_n_curvature_refused: PyReadonlyArray1<i64> = dict
        .get_item("mix_n_curvature_refused")?
        .ok_or_else(|| PyValueError::new_err("missing 'mix_n_curvature_refused'"))?
        .extract()?;
    let mix_n_sky_linearization_refused: PyReadonlyArray1<i64> = dict
        .get_item("mix_n_sky_linearization_refused")?
        .ok_or_else(|| PyValueError::new_err("missing 'mix_n_sky_linearization_refused'"))?
        .extract()?;
    let mix_n_components_total = mix_n_components_total.as_array();
    let mix_weight_delivered = mix_weight_delivered.as_array();
    let mix_n_failed = mix_n_failed.as_array();
    let mix_n_unresolved = mix_n_unresolved.as_array();
    let mix_n_curvature_refused = mix_n_curvature_refused.as_array();
    let mix_n_sky_linearization_refused = mix_n_sky_linearization_refused.as_array();
    let epochs = epochs.as_array();
    let ra = ra.as_array();
    let dec = dec.as_array();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(empyrean::EphemerisEntry {
            orbit_id: orbit_ids[i].clone(),
            epoch: empyrean::Epoch::from_mjd_tdb(epochs[i]),
            ra_deg: ra[i],
            dec_deg: dec[i],
            rho_au: rho[i],
            vrho_au_day: vrho[i],
            vra_deg_day: vra[i],
            vdec_deg_day: vdec[i],
            light_time_days: lt[i],
            phase_angle_deg: pa[i],
            elongation_deg: elong[i],
            heliocentric_distance_au: hdist[i],
            mag: mag[i],
            mag_sigma: mag_s[i],
            zenith_angle_deg: zenith[i],
            azimuth_deg: azimuth[i],
            hour_angle_deg: hour_angle[i],
            lunar_elongation_deg: lunar_elong[i],
            position_angle_deg: position_angle[i],
            sky_rate_deg_day: sky_rate[i],
            obs_code: obs_codes[i].clone(),
            // The ephemeris file writers (parquet/JSON/CSV) carry the row's
            // sky covariance (its 6x6, the joint's state block), its kind and
            // its expansion index, the object id, and the mixture tally (the
            // six mix_* columns): `has_mixture_tally` is
            // `mixture_tally.is_some()` at the FFI marshal, set below. The
            // aberrated state and its covariance stay in-memory only.
            covariance: joints[i].as_ref().map(|j| j.state_block()),
            aberrated_state: [f64::NAN; 6],
            aberrated_covariance: None,
            cov_kind: cov_kinds[i],
            joint: joints[i].clone(),
            object_id: object_ids[i].clone(),
            mixture_tally: {
                // Present when the row carries a non-negative component count;
                // `-1` is the absent sentinel. Each refusal / failure count is
                // engine-`None` (not carried) when its own value is `-1`,
                // distinct from a real `0`.
                let opt = |v: i64| -> Option<u32> { (v >= 0).then_some(v as u32) };
                (mix_n_components_total[i] >= 0).then(|| empyrean::MixtureTally {
                    n_components_total: mix_n_components_total[i] as u32,
                    weight_delivered: mix_weight_delivered[i],
                    n_failed: opt(mix_n_failed[i]),
                    n_unresolved: opt(mix_n_unresolved[i]),
                    n_curvature_refused: opt(mix_n_curvature_refused[i]),
                    n_sky_linearization_refused: opt(mix_n_sky_linearization_refused[i]),
                    n_zone_missed: None,
                    weight_flown: None,
                })
            },
        });
    }
    Ok(out)
}

fn read_array_or_nan(dict: &Bound<'_, PyDict>, key: &str, n: usize) -> PyResult<Vec<f64>> {
    match dict.get_item(key)? {
        Some(obj) => {
            let arr: PyReadonlyArray1<f64> = obj.extract()?;
            let v = arr.as_array().to_vec();
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "'{key}' length {} != n {n}",
                    v.len()
                )));
            }
            Ok(v)
        }
        None => Ok(vec![f64::NAN; n]),
    }
}

#[pyfunction]
fn _write_ephemeris_parquet<'py>(
    py: Python<'py>,
    path: &str,
    entries: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_ephemeris(entries)?;
    py.detach(|| empyrean::write_ephemeris_parquet(path, &owned))
        .map_err(to_pyerr)
}

#[pyfunction]
fn _write_ephemeris_json<'py>(
    py: Python<'py>,
    path: &str,
    entries: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_ephemeris(entries)?;
    py.detach(|| empyrean::write_ephemeris_json(path, &owned))
        .map_err(to_pyerr)
}

#[pyfunction]
fn _write_ephemeris_csv<'py>(
    py: Python<'py>,
    path: &str,
    entries: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_ephemeris(entries)?;
    py.detach(|| empyrean::write_ephemeris_csv(path, &owned))
        .map_err(to_pyerr)
}

// ══════════════════════════════════════════════════════════
//  File I/O: events write × parquet/JSON/CSV
// ══════════════════════════════════════════════════════════

/// Rebuild the engine's events from the flat column dict
/// `empyrean.io.events` builds out of an `Events` result. Every column is
/// required and every code is checked: a column that is absent, a length
/// that disagrees, or a code this build has no name for is refused, never
/// filled with a default.
fn pydict_to_events(dict: &Bound<'_, PyDict>) -> PyResult<Vec<empyrean::Event>> {
    fn missing(key: &str) -> PyErr {
        PyValueError::new_err(format!("the events dict has no '{key}' column"))
    }
    fn strs(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<String>> {
        dict.get_item(key)?.ok_or_else(|| missing(key))?.extract()
    }
    fn f64s(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
        let obj = dict.get_item(key)?.ok_or_else(|| missing(key))?;
        let a: PyReadonlyArray1<f64> = obj.extract()?;
        Ok(a.as_array().to_vec())
    }
    fn i64s(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i64>> {
        let obj = dict.get_item(key)?.ok_or_else(|| missing(key))?;
        let a: PyReadonlyArray1<i64> = obj.extract()?;
        Ok(a.as_array().to_vec())
    }
    fn same_len<T>(key: &str, v: Vec<T>, n: usize) -> PyResult<Vec<T>> {
        if v.len() == n {
            Ok(v)
        } else {
            Err(PyValueError::new_err(format!(
                "the events column '{key}' holds {} rows, 'orbit_ids' holds {n}",
                v.len()
            )))
        }
    }
    let orbit_ids = strs(dict, "orbit_ids")?;
    let n = orbit_ids.len();
    let st = |k: &str| -> PyResult<Vec<String>> { same_len(k, strs(dict, k)?, n) };
    let fl = |k: &str| -> PyResult<Vec<f64>> { same_len(k, f64s(dict, k)?, n) };
    let it = |k: &str| -> PyResult<Vec<i64>> { same_len(k, i64s(dict, k)?, n) };
    let object_ids = st("object_ids")?;
    let event_types = st("event_types")?;
    let bodies = st("bodies")?;
    let body_naif_ids = it("body_naif_ids")?;
    let epochs = fl("epochs")?;
    let distance_au = fl("distance_au")?;
    let distance_km = fl("distance_km")?;
    let relative_velocity_au_day = fl("relative_velocity_au_day")?;
    let two_body_energy = fl("two_body_energy")?;
    let jacobi_constant = fl("jacobi_constant")?;
    let jacobi_constant_sigma = fl("jacobi_constant_sigma")?;
    let jacobi_constant_l1 = fl("jacobi_constant_l1")?;
    let jacobi_constant_l2 = fl("jacobi_constant_l2")?;
    let n_periapses = it("n_periapses")?;
    let impact_latitude_deg = fl("impact_latitude_deg")?;
    let impact_longitude_deg = fl("impact_longitude_deg")?;
    let impact_altitude_km = fl("impact_altitude_km")?;
    let shadow_fraction = fl("shadow_fraction")?;
    let illumination = fl("illumination")?;
    let relative_x = fl("relative_x")?;
    let relative_y = fl("relative_y")?;
    let relative_z = fl("relative_z")?;
    let relative_vx = fl("relative_vx")?;
    let relative_vy = fl("relative_vy")?;
    let relative_vz = fl("relative_vz")?;
    let effective_radius_au = fl("effective_radius_au")?;
    let effective_radius_km = fl("effective_radius_km")?;
    let sigma_distance_au = fl("sigma_distance_au")?;
    let ip_linear = fl("ip_linear")?;
    let ip_second_order = fl("ip_second_order")?;
    let nonlinearity = fl("nonlinearity")?;
    let ip_agm = fl("ip_agm")?;
    let ip_mc = fl("ip_mc")?;
    let previous_kind = it("previous_kind")?;
    let regime_resolved_kind = it("regime_resolved_kind")?;
    let kappa = fl("kappa")?;
    let threshold_below = fl("threshold_below")?;
    let threshold_above = fl("threshold_above")?;
    let capture_criterion = st("capture_criterion")?;
    let episode_start = fl("episode_start_mjd_tdb")?;
    let starts_captured = it("starts_captured")?;
    let episode_end = fl("end_epoch_mjd_tdb")?;
    let episode_method = it("episode_method")?;
    let episode_status = it("episode_status")?;
    let episode_probability = fl("episode_probability")?;
    let episode_interval_lo = fl("episode_interval_lo")?;
    let episode_interval_hi = fl("episode_interval_hi")?;
    let contact_surface = it("contact_surface")?;
    let sample_method = it("sample_method")?;
    let tally_impactors = it("tally_impactors")?;
    let tally_atmospheric_entries = it("tally_atmospheric_entries")?;
    let tally_periapsis_misses = it("tally_periapsis_misses")?;
    let tally_wide_misses = it("tally_wide_misses")?;
    let tally_absorbed = it("tally_absorbed")?;
    let tally_unresolved = it("tally_unresolved")?;
    let tally_failed = it("tally_failed")?;
    let tally_bound_to_body = it("tally_bound_to_body")?;
    let tally_near_parabolic = it("tally_near_parabolic")?;
    let drawn = it("drawn")?;
    let contact_kind = it("contact_kind")?;
    let member_index = it("member_index")?;
    let unattributed_reason = it("unattributed_reason")?;
    let reason_start = fl("reason_start_mjd_tdb")?;
    let reason_end = fl("reason_end_mjd_tdb")?;
    let periapsis_probability = fl("periapsis_probability")?;
    let validity_kind = it("validity_kind")?;
    let validity_index = fl("validity_index")?;
    let validity_bound = fl("validity_bound")?;
    let diagnostic_value = fl("diagnostic_value")?;
    let diagnostic_threshold = fl("diagnostic_threshold")?;
    let keyhole_width_km = fl("keyhole_width_km")?;
    let detail = st("detail")?;
    let periapsis_below_surface = it("periapsis_below_surface")?;
    let plane_region = it("plane_region")?;
    let plane_disc_refusal = it("plane_disc_refusal")?;
    let plane_state_point = it("plane_state_point")?;
    let plane_center_1_km = fl("plane_center_1_km")?;
    let plane_center_2_km = fl("plane_center_2_km")?;
    let plane_radius_km = fl("plane_radius_km")?;
    let plane_axis_1_x = fl("plane_axis_1_x")?;
    let plane_axis_1_y = fl("plane_axis_1_y")?;
    let plane_axis_1_z = fl("plane_axis_1_z")?;
    let plane_axis_2_x = fl("plane_axis_2_x")?;
    let plane_axis_2_y = fl("plane_axis_2_y")?;
    let plane_axis_2_z = fl("plane_axis_2_z")?;
    let plane_state_crossing_radius_au = fl("plane_state_crossing_radius_au")?;
    let plane_state_epoch_mjd_tdb = fl("plane_state_epoch_mjd_tdb")?;
    let plane_state_x = fl("plane_state_x")?;
    let plane_state_y = fl("plane_state_y")?;
    let plane_state_z = fl("plane_state_z")?;
    let plane_state_vx = fl("plane_state_vx")?;
    let plane_state_vy = fl("plane_state_vy")?;
    let plane_state_vz = fl("plane_state_vz")?;

    // `-1` is "not applicable"; any other negative is refused.
    let count = |key: &str, v: i64| -> PyResult<Option<u64>> {
        match v {
            -1 => Ok(None),
            v if v >= 0 => Ok(Some(v as u64)),
            other => Err(PyValueError::new_err(format!(
                "the events column '{key}' holds {other}; a count is -1 (not applicable) or >= 0"
            ))),
        }
    };
    let kind = |key: &str, v: i64| -> PyResult<Option<empyrean::CovarianceKind>> {
        if v == -1 {
            return Ok(None);
        }
        u8::try_from(v)
            .map_err(|_| {
                PyValueError::new_err(format!("the events column '{key}' holds {v}, not a kind"))
            })
            .and_then(|t| empyrean::CovarianceKind::from_u8(t).map_err(to_pyerr))
            .map(Some)
    };
    let code = |key: &str, v: i64| -> PyResult<i32> {
        i32::try_from(v).map_err(|_| {
            PyValueError::new_err(format!("the events column '{key}' holds {v}, not a code"))
        })
    };
    let epoch = |m: f64| (!m.is_nan()).then(|| empyrean::Epoch::from_mjd_tdb(m));

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let body = if body_naif_ids[i] > 0 {
            let id = code("body_naif_ids", body_naif_ids[i])?;
            Some(empyrean::Origin::from_naif_id(id).ok_or_else(|| {
                PyValueError::new_err(format!("row {i}: no body has NAIF id {id}"))
            })?)
        } else if !bodies[i].is_empty() {
            Some(bodies[i].parse().map_err(|_| {
                PyValueError::new_err(format!("row {i}: '{}' names no body", bodies[i]))
            })?)
        } else {
            None
        };
        out.push(empyrean::Event {
            event_type: event_types[i].clone(),
            orbit_id: orbit_ids[i].clone(),
            object_id: object_ids[i].clone(),
            body,
            epoch: empyrean::Epoch::from_mjd_tdb(epochs[i]),
            distance_au: distance_au[i],
            distance_km: distance_km[i],
            relative_velocity_au_day: relative_velocity_au_day[i],
            two_body_energy: two_body_energy[i],
            jacobi_constant: jacobi_constant[i],
            jacobi_constant_sigma: jacobi_constant_sigma[i],
            jacobi_constant_l1: jacobi_constant_l1[i],
            jacobi_constant_l2: jacobi_constant_l2[i],
            n_periapses: count("n_periapses", n_periapses[i])?.map(|v| v as u32),
            impact_latitude_deg: impact_latitude_deg[i],
            impact_longitude_deg: impact_longitude_deg[i],
            impact_altitude_km: impact_altitude_km[i],
            shadow_fraction: shadow_fraction[i],
            illumination: illumination[i],
            relative_x: relative_x[i],
            relative_y: relative_y[i],
            relative_z: relative_z[i],
            relative_vx: relative_vx[i],
            relative_vy: relative_vy[i],
            relative_vz: relative_vz[i],
            effective_radius_au: effective_radius_au[i],
            effective_radius_km: effective_radius_km[i],
            sigma_distance_au: sigma_distance_au[i],
            ip_linear: ip_linear[i],
            ip_second_order: ip_second_order[i],
            nonlinearity: nonlinearity[i],
            ip_agm: ip_agm[i],
            ip_mc: ip_mc[i],
            previous_kind: kind("previous_kind", previous_kind[i])?,
            regime_resolved_kind: kind("regime_resolved_kind", regime_resolved_kind[i])?,
            kappa: kappa[i],
            threshold_below: threshold_below[i],
            threshold_above: threshold_above[i],
            capture_criterion: match capture_criterion[i].as_str() {
                "" => None,
                "population" => Some(empyrean::CaptureCriterion::Population),
                "individual" => Some(empyrean::CaptureCriterion::Individual),
                "energy_only" => Some(empyrean::CaptureCriterion::EnergyOnly),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "row {i}: unknown capture criterion '{other}'"
                    )));
                }
            },
            episode_start: epoch(episode_start[i]),
            starts_captured: match starts_captured[i] {
                -1 => None,
                0 => Some(false),
                1 => Some(true),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "row {i}: starts_captured holds {other}, not -1, 0 or 1"
                    )));
                }
            },
            episode_end: epoch(episode_end[i]),
            episode_method: kind("episode_method", episode_method[i])?,
            episode_status: empyrean::EpisodeProbabilityStatus::from_code(code(
                "episode_status",
                episode_status[i],
            )?)
            .map_err(to_pyerr)?,
            episode_probability: episode_probability[i],
            episode_interval_lo: episode_interval_lo[i],
            episode_interval_hi: episode_interval_hi[i],
            contact_surface: empyrean::ContactSurface::from_code(code(
                "contact_surface",
                contact_surface[i],
            )?)
            .map_err(to_pyerr)?,
            sample_method: empyrean::SampleMethod::from_code(code(
                "sample_method",
                sample_method[i],
            )?)
            .map_err(to_pyerr)?,
            tally_impactors: count("tally_impactors", tally_impactors[i])?,
            tally_atmospheric_entries: count(
                "tally_atmospheric_entries",
                tally_atmospheric_entries[i],
            )?,
            tally_periapsis_misses: count("tally_periapsis_misses", tally_periapsis_misses[i])?,
            tally_wide_misses: count("tally_wide_misses", tally_wide_misses[i])?,
            tally_absorbed: count("tally_absorbed", tally_absorbed[i])?,
            tally_unresolved: count("tally_unresolved", tally_unresolved[i])?,
            tally_failed: count("tally_failed", tally_failed[i])?,
            tally_bound_to_body: count("tally_bound_to_body", tally_bound_to_body[i])?,
            tally_near_parabolic: count("tally_near_parabolic", tally_near_parabolic[i])?,
            drawn: count("drawn", drawn[i])?,
            contact_kind: empyrean::ContactKind::from_code(code("contact_kind", contact_kind[i])?)
                .map_err(to_pyerr)?,
            member_index: count("member_index", member_index[i])?,
            unattributed_reason: empyrean::UnattributedContactReason::from_code(code(
                "unattributed_reason",
                unattributed_reason[i],
            )?)
            .map_err(to_pyerr)?,
            reason_start: epoch(reason_start[i]),
            reason_end: epoch(reason_end[i]),
            periapsis_probability: periapsis_probability[i],
            validity_kind: empyrean::ExpansionValidityKind::from_code(code(
                "validity_kind",
                validity_kind[i],
            )?)
            .map_err(to_pyerr)?,
            validity_index: validity_index[i],
            validity_bound: validity_bound[i],
            diagnostic_value: diagnostic_value[i],
            diagnostic_threshold: diagnostic_threshold[i],
            keyhole_width_km: keyhole_width_km[i],
            detail: detail[i].clone(),
            periapsis_below_surface: match periapsis_below_surface[i] {
                -1 => None,
                0 => Some(false),
                1 => Some(true),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "the events column 'periapsis_below_surface' holds {other}; it is -1, 0 or 1"
                    )));
                }
            },
            plane_region: empyrean::PlaneRegion::from_code(code("plane_region", plane_region[i])?)
                .map_err(to_pyerr)?,
            plane_disc_refusal: empyrean::DiscRefusalKind::from_wire(code(
                "plane_disc_refusal",
                plane_disc_refusal[i],
            )?)
            .map_err(to_pyerr)?,
            plane_center_1_km: plane_center_1_km[i],
            plane_center_2_km: plane_center_2_km[i],
            plane_radius_km: plane_radius_km[i],
            plane_axis_1: [plane_axis_1_x[i], plane_axis_1_y[i], plane_axis_1_z[i]],
            plane_axis_2: [plane_axis_2_x[i], plane_axis_2_y[i], plane_axis_2_z[i]],
            plane_state_point: empyrean::PlaneStatePoint::from_code(code(
                "plane_state_point",
                plane_state_point[i],
            )?)
            .map_err(to_pyerr)?,
            plane_state_crossing_radius_au: plane_state_crossing_radius_au[i],
            plane_state_epoch: epoch(plane_state_epoch_mjd_tdb[i]),
            plane_state_position_au: [plane_state_x[i], plane_state_y[i], plane_state_z[i]],
            plane_state_velocity_au_day: [plane_state_vx[i], plane_state_vy[i], plane_state_vz[i]],
        });
    }
    Ok(out)
}

/// The integer tag of an uncertainty method, the one the impact and B-plane
/// tables carry in `method_tag`.
fn uncertainty_method_tag(m: &empyrean::UncertaintyMethod) -> i32 {
    match m {
        empyrean::UncertaintyMethod::FirstOrder => 0,
        empyrean::UncertaintyMethod::SecondOrder => 1,
        empyrean::UncertaintyMethod::SigmaPoint => 2,
        empyrean::UncertaintyMethod::MonteCarlo { .. } => 3,
        empyrean::UncertaintyMethod::Auto => 4,
        empyrean::UncertaintyMethod::Mixture { .. } => 5,
    }
}

/// The warnings an impact or B-plane run raised, one dict each with the
/// method whose propagation raised it under `raised_by_method_tag`.
fn method_warnings_to_pylist<'py>(
    py: Python<'py>,
    warnings: &[empyrean::MethodWarning],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for w in warnings {
        let d = warnings::propagation_warning_to_pydict(py, &w.warning)?;
        d.set_item("raised_by_method_tag", uncertainty_method_tag(&w.method))?;
        if let Some(id) = w.warning.kind.orbit_id() {
            d.set_item("orbit_id", id)?;
        }
        out.append(d)?;
    }
    Ok(out)
}

/// The name of every code of the nominal-encounter and plane-refusal enums,
/// read from the wrapper so Python keeps no second copy of the tables. A
/// code is looked up through the wrapper's own decoder; a code with no name
/// is simply absent.
#[pyfunction]
fn _encounter_enum_names<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let region = PyDict::new(py);
    let state_point = PyDict::new(py);
    let disc = PyDict::new(py);
    let plane = PyDict::new(py);
    for code in 0..64 {
        if let Ok(Some(v)) = empyrean::PlaneRegion::from_code(code) {
            region.set_item(code, v.name())?;
        }
        if let Ok(Some(v)) = empyrean::PlaneStatePoint::from_code(code) {
            state_point.set_item(code, v.name())?;
        }
    }
    for (code, name) in empyrean::DiscRefusalKind::named_codes() {
        disc.set_item(code, name)?;
    }
    for (code, name) in empyrean::PlaneRefusalKind::named_codes() {
        plane.set_item(code, name)?;
    }
    out.set_item("plane_region", region)?;
    out.set_item("plane_state_point", state_point)?;
    out.set_item("disc_refusal", disc)?;
    out.set_item("plane_refusal", plane)?;
    Ok(out)
}

#[pyfunction]
fn _write_events_parquet<'py>(
    py: Python<'py>,
    path: &str,
    events: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_events(events)?;
    py.detach(|| empyrean::write_events_parquet(path, &owned))
        .map_err(to_pyerr)
}

#[pyfunction]
fn _write_events_json<'py>(
    py: Python<'py>,
    path: &str,
    events: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_events(events)?;
    py.detach(|| empyrean::write_events_json(path, &owned))
        .map_err(to_pyerr)
}

#[pyfunction]
fn _write_events_csv<'py>(
    py: Python<'py>,
    path: &str,
    events: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_events(events)?;
    py.detach(|| empyrean::write_events_csv(path, &owned))
        .map_err(to_pyerr)
}

// ══════════════════════════════════════════════════════════
//  File I/O: residuals write × parquet/JSON/CSV
// ══════════════════════════════════════════════════════════

fn pydict_to_residuals(dict: &Bound<'_, PyDict>) -> PyResult<Vec<empyrean::ObservationResidual>> {
    // Every column the ObservationResults table carries crosses here.
    // A projection would silently write a residual file whose rejection
    // attribution, influence diagnostics and join keys are all empty.
    let strs = |key: &str| -> PyResult<Vec<String>> {
        Ok(match dict.get_item(key)? {
            Some(v) => v.extract::<Vec<Option<String>>>()?,
            None => Vec::new(),
        }
        .into_iter()
        .map(|o| o.unwrap_or_default())
        .collect())
    };
    let floats = |key: &str| -> PyResult<Vec<f64>> {
        Ok(match dict.get_item(key)? {
            Some(v) => v.extract::<PyReadonlyArray1<f64>>()?.as_array().to_vec(),
            None => Vec::new(),
        })
    };

    let ra = floats("ra_residuals_arcsec")?;
    let dec = floats("dec_residuals_arcsec")?;
    let chi2 = floats("chi2")?;
    let prob = floats("probability")?;
    let selected: Vec<u8> = dict
        .get_item("selected")?
        .ok_or_else(|| PyValueError::new_err("missing 'selected'"))?
        .extract::<PyReadonlyArray1<u8>>()?
        .as_array()
        .to_vec();
    let n = ra.len();

    let obs_ids = strs("obs_ids")?;
    let object_ids = strs("object_ids")?;
    let obs_codes = strs("obs_codes")?;
    let ast_cats = strs("ast_cats")?;
    let rejection_reasons = strs("rejection_reasons")?;
    let radar_kinds = strs("radar_kinds")?;
    // Optional: a table written before the column existed reads as stating
    // its own types.
    let type_readings: Vec<String> = match dict.get_item("type_readings")? {
        Some(v) => v
            .extract::<Vec<Option<String>>>()?
            .into_iter()
            .map(|x| x.unwrap_or_default())
            .collect(),
        None => Vec::new(),
    };
    let not_debiased_names: Vec<String> = match dict.get_item("not_debiased")? {
        Some(v) => v
            .extract::<Vec<Option<String>>>()?
            .into_iter()
            .map(|x| x.unwrap_or_default())
            .collect(),
        None => Vec::new(),
    };
    let radar_mdbs: Vec<f64> = match dict.get_item("radar_minimal_detectable_biases")? {
        Some(_) => floats("radar_minimal_detectable_biases")?,
        None => Vec::new(),
    };
    let radar_set_stats: Vec<f64> = match dict.get_item("radar_set_statistics")? {
        Some(_) => floats("radar_set_statistics")?,
        None => Vec::new(),
    };
    // The time's part of the weight: a table written before these columns
    // existed reads them as absent (NaN on the two pre-timing sigmas).
    let optional_floats = |key: &str| -> PyResult<Vec<f64>> {
        match dict.get_item(key)? {
            Some(_) => floats(key),
            None => Ok(Vec::new()),
        }
    };
    let rms_times = optional_floats("rms_time_s")?;
    let stamp_resolutions = optional_floats("stamp_resolution_s")?;
    let sigma_ra_pre_timings = optional_floats("sigma_ra_pre_timing")?;
    let sigma_dec_pre_timings = optional_floats("sigma_dec_pre_timing")?;
    let sigma_radar_pre_timings = optional_floats("sigma_radar_pre_timing")?;
    let obs_time_mjds = optional_floats("obs_time_mjds")?;
    let time_scales: Vec<Option<String>> = match dict.get_item("time_scales")? {
        Some(v) => v.extract()?,
        None => Vec::new(),
    };
    let noise_models = strs("noise_models")?;
    let noise_model_nus = floats("noise_model_nus")?;
    let robust_weights = floats("robust_weights")?;
    let sigma_ra_used = floats("sigma_ra_used")?;
    let sigma_dec_used = floats("sigma_dec_used")?;
    let sigma_eff_ra = floats("sigma_eff_ra")?;
    let sigma_eff_dec = floats("sigma_eff_dec")?;
    let sigma_sources = strs("sigma_sources")?;
    let sigma_scales = floats("sigma_scales")?;
    let epochs = floats("epochs")?;
    let dofs: Vec<u32> = match dict.get_item("dofs")? {
        Some(v) => v.extract::<Vec<u32>>()?,
        None => Vec::new(),
    };
    let radar_dofs: Vec<u32> = match dict.get_item("radar_dofs")? {
        Some(v) => v.extract::<Vec<u32>>()?,
        None => Vec::new(),
    };
    let cov_ra = floats("residual_cov_ras")?;
    let cov_dec = floats("residual_cov_decs")?;
    let cov_corr = floats("residual_cov_corrs")?;
    let rej_crit = floats("rejection_criterions")?;
    let rej_thr = floats("rejection_thresholds")?;
    let rej_eff = floats("rejection_effective_thresholds")?;
    let rej_loss = floats("rejection_information_losses")?;
    let cooks = floats("cooks_distances")?;
    let leverage = floats("leverages")?;
    let frac_info = floats("fractional_informations")?;
    let at = floats("along_tracks")?;
    let ct = floats("cross_tracks")?;
    let at_err = floats("along_track_errors")?;
    let ct_err = floats("cross_track_errors")?;
    let pa = floats("track_position_angles")?;
    let infl_loss = floats("influence_information_losses")?;
    let at_ct_cov = floats("along_cross_covariances")?;
    let radar_res = floats("radar_residuals")?;
    let radar_chi2 = floats("radar_chi2s")?;
    let radar_prob = floats("radar_probabilities")?;
    let radar_var = floats("radar_variances")?;

    // A column the caller omitted reads as absent (NaN / empty), never
    // as a value: `at(i)` is None-shaped rather than 0.0.
    let f = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(f64::NAN);
    let t = |v: &[String], i: usize| v.get(i).cloned().unwrap_or_default();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let ast_cat = t(&ast_cats, i);
        let radar_kind = t(&radar_kinds, i);
        let radar = (!radar_kind.is_empty()).then(|| empyrean::RadarResidual {
            kind: if radar_kind.eq_ignore_ascii_case("doppler") {
                empyrean::RadarResidualKind::Doppler
            } else {
                empyrean::RadarResidualKind::Delay
            },
            residual: f(&radar_res, i),
            chi2: f(&radar_chi2, i),
            dof: radar_dofs.get(i).copied().unwrap_or(0),
            probability: f(&radar_prob, i),
            variance: {
                let v = f(&radar_var, i);
                v.is_finite().then_some(v)
            },
        });
        out.push(empyrean::ObservationResidual {
            obs_id: t(&obs_ids, i),
            object_id: {
                let v = t(&object_ids, i);
                (!v.is_empty()).then_some(v)
            },
            obs_code: t(&obs_codes, i),
            ast_cat: (!ast_cat.is_empty()).then_some(ast_cat),
            epoch: empyrean::Epoch::from_mjd_tdb(f(&epochs, i)),
            ra_residual_arcsec: f(&ra, i),
            dec_residual_arcsec: f(&dec, i),
            chi2: f(&chi2, i),
            dof: dofs.get(i).copied().unwrap_or(2),
            probability: f(&prob, i),
            selected: selected.get(i).copied().unwrap_or(0) != 0,
            residual_cov_ra: f(&cov_ra, i),
            residual_cov_dec: f(&cov_dec, i),
            residual_cov_corr: f(&cov_corr, i),
            rejection_reason: rejection_reason_from_str(&t(&rejection_reasons, i))?,
            rejection_criterion: f(&rej_crit, i),
            rejection_threshold: f(&rej_thr, i),
            rejection_effective_threshold: f(&rej_eff, i),
            rejection_information_loss: f(&rej_loss, i),
            cooks_distance: f(&cooks, i),
            leverage: f(&leverage, i),
            fractional_information: f(&frac_info, i),
            along_track_arcsec: f(&at, i),
            cross_track_arcsec: f(&ct, i),
            along_track_error_arcsec: f(&at_err, i),
            cross_track_error_arcsec: f(&ct_err, i),
            track_position_angle_deg: f(&pa, i),
            influence_information_loss: f(&infl_loss, i),
            along_cross_covariance_arcsec2: f(&at_ct_cov, i),
            radar,
            // The table carries the weight each row was fitted with; a
            // column it does not hold (a table written before it existed)
            // reads as absent, never as a fabricated value.
            noise_model: match noise_models.get(i) {
                Some(name) if !name.is_empty() => {
                    empyrean::DeliveredNoiseModel::from_name(name, f(&noise_model_nus, i))
                }
                _ => empyrean::DeliveredNoiseModel::Known(empyrean::NoiseModel::Gaussian),
            },
            robust_weight: f(&robust_weights, i),
            sigma_ra_used_arcsec: f(&sigma_ra_used, i),
            sigma_dec_used_arcsec: f(&sigma_dec_used, i),
            sigma_eff_ra_arcsec: f(&sigma_eff_ra, i),
            sigma_eff_dec_arcsec: f(&sigma_eff_dec, i),
            sigma_source: match sigma_sources.get(i) {
                Some(name) if !name.is_empty() => empyrean::SigmaSource::from_name(name),
                _ => empyrean::SigmaSource::NotWeighted,
            },
            sigma_scale_applied: f(&sigma_scales, i),
            radar_minimal_detectable_bias: radar_mdbs.get(i).copied().filter(|v| !v.is_nan()),
            radar_set_statistic: radar_set_stats.get(i).copied().filter(|v| !v.is_nan()),
            rms_time_s: rms_times.get(i).copied().filter(|v| !v.is_nan()),
            stamp_resolution_s: stamp_resolutions.get(i).copied().filter(|v| !v.is_nan()),
            sigma_ra_pre_timing_arcsec: sigma_ra_pre_timings.get(i).copied().unwrap_or(f64::NAN),
            sigma_dec_pre_timing_arcsec: sigma_dec_pre_timings.get(i).copied().unwrap_or(f64::NAN),
            sigma_radar_pre_timing: sigma_radar_pre_timings
                .get(i)
                .copied()
                .filter(|v| !v.is_nan()),
            obs_time: match (
                obs_time_mjds.get(i).copied().filter(|v| !v.is_nan()),
                time_scales
                    .get(i)
                    .and_then(|s| s.as_deref())
                    .filter(|s| !s.is_empty()),
            ) {
                (Some(m), Some("utc")) => Some(empyrean::ObservationStamp::Utc(m)),
                (Some(m), Some("ut")) => Some(empyrean::ObservationStamp::Ut(m)),
                (None, None) => None,
                (mjd, scale) => {
                    return Err(PyValueError::new_err(format!(
                        "residual row {i}: obs_time_mjd {mjd:?} with time_scale {scale:?}; a \
                         stated time has both, and its scale is \"utc\" or \"ut\""
                    )));
                }
            },
            not_debiased: match not_debiased_names.get(i).map(String::as_str) {
                None | Some("") => None,
                Some(name) => Some(empyrean::NotDebiased::from_name(name)),
            },
            type_reading: match type_readings.get(i).map(String::as_str) {
                None | Some("") => None,
                Some("unk_as_photographic") => Some(empyrean::TypeReading::UnknownAsPhotographic),
                Some(_) => Some(empyrean::TypeReading::Unrecognised),
            },
        });
    }
    Ok(out)
}

/// Inverse of the wrapper's rejection-reason naming, so a residual
/// table that crossed into Python and back keeps its attribution instead
/// of collapsing to "not evaluated".
fn rejection_reason_from_str(name: &str) -> PyResult<empyrean::RejectionReason> {
    use empyrean::RejectionReason as R;
    Ok(match name {
        "accepted" => R::Accepted,
        "chi_squared" => R::ChiSquared,
        "sigma_clip" => R::SigmaClip,
        "adaptive" => R::Adaptive,
        "unsupported_observatory" => R::UnsupportedObservatory,
        "cmc2003" => R::CMC2003,
        "radar_observations_unsupported" => R::RadarObservationsUnsupported,
        "occultation_observations_unsupported" => R::OccultationObservationsUnsupported,
        "outside_arc" => R::OutsideArc,
        "non_finite_chi2" => R::NonFiniteChi2,
        "missing_jacobian" => R::MissingJacobian,
        "blunder" => R::Blunder,
        "deprecated_observation" => R::DeprecatedObservation,
        "spacecraft_kernel_missing" => R::SpacecraftKernelMissing,
        "observer_construction_failed" => R::ObserverConstructionFailed,
        "never_absorbed" => R::NeverAbsorbed,
        "per_observation_site_required" => R::PerObservationSiteRequired,
        "not_evaluated" => R::NotEvaluated,
        other => match other.strip_prefix("unknown_").map(str::parse::<i32>) {
            Some(Ok(code)) => R::Unknown(code),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "rejection_reason \"{other}\" is not a name this build writes; \
                     the table cannot be read back without changing what the row says"
                )));
            }
        },
    })
}

#[pyfunction]
fn _write_residuals_parquet<'py>(
    py: Python<'py>,
    path: &str,
    residuals: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_residuals(residuals)?;
    py.detach(|| empyrean::write_residuals_parquet(path, &owned))
        .map_err(to_pyerr)
}

#[pyfunction]
fn _write_residuals_json<'py>(
    py: Python<'py>,
    path: &str,
    residuals: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_residuals(residuals)?;
    py.detach(|| empyrean::write_residuals_json(path, &owned))
        .map_err(to_pyerr)
}

#[pyfunction]
fn _write_residuals_csv<'py>(
    py: Python<'py>,
    path: &str,
    residuals: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let owned = pydict_to_residuals(residuals)?;
    py.detach(|| empyrean::write_residuals_csv(path, &owned))
        .map_err(to_pyerr)
}

// ══════════════════════════════════════════════════════════
//  Session: stateful OD with mask + history
// ══════════════════════════════════════════════════════════

/// Stateful orbit-determination session.
///
/// Wraps `empyrean::Session`. Owns its observation set (consumed at
/// construction from a Python dict that was previously read via
/// `_read_ades`), the mask state, and the fit history. The session is
/// **not** thread-safe; Python's GIL is sufficient for single-threaded
/// use; share via `multiprocessing` rather than threads.
#[pyclass(name = "Session", unsendable)]
struct PySession {
    inner: empyrean::Session,
}

#[pymethods]
impl PySession {
    /// Construct a session by parsing ADES PSV / MPC80 content.
    /// `config_dict` is the full `ODConfig` wire dict `_determine`
    /// consumes, resolved by the same builder, so weighting, debiasing,
    /// rejection and the rest apply to a session exactly as they do to
    /// the one-shot surface. A malformed weighting layer raises here,
    /// at construction, rather than at the first refine.
    #[new]
    #[pyo3(signature = (ades_path_or_content, config_dict))]
    fn new(ades_path_or_content: &str, config_dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let ctx = get_context()?;
        let observations = ctx.read_ades(ades_path_or_content).map_err(to_pyerr)?;
        let cfg = build_od_config_from_dict(config_dict)?;
        let session = empyrean::Session::new(observations, cfg).map_err(to_pyerr)?;
        Ok(Self { inner: session })
    }

    /// Construct a session from a pre-parsed observations flat-dict
    /// (the same shape `_determine` consumes). Used by the Python
    /// :class:`Session` to accept an :class:`ADESObservations` quivr
    /// table directly without an ADES-PSV round-trip.
    #[staticmethod]
    #[pyo3(signature = (obs_dict, config_dict, radar_dict = None))]
    fn from_observations_dict(
        obs_dict: &Bound<'_, PyDict>,
        config_dict: &Bound<'_, PyDict>,
        radar_dict: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let ctx = get_context()?;
        let observations = build_observations_with_radar(ctx, obs_dict, radar_dict)?;
        let cfg = build_od_config_from_dict(config_dict)?;
        let session = empyrean::Session::new(observations, cfg).map_err(to_pyerr)?;
        Ok(Self { inner: session })
    }

    fn n_observations(&self) -> usize {
        self.inner.n_observations()
    }

    fn n_masked(&self) -> usize {
        self.inner.n_masked()
    }

    fn n_active(&self) -> usize {
        self.inner.n_active()
    }

    fn mask(&mut self, idx: usize) -> PyResult<()> {
        self.inner.mask(idx).map_err(to_pyerr)
    }

    fn unmask(&mut self, idx: usize) -> PyResult<()> {
        self.inner.unmask(idx).map_err(to_pyerr)
    }

    fn unmask_all(&mut self) -> PyResult<()> {
        self.inner.unmask_all().map_err(to_pyerr)
    }

    fn is_masked(&self, idx: usize) -> bool {
        self.inner.is_masked(idx)
    }

    /// Run an OD refine using the current mask state. Pushes the new
    /// fit onto the session's history and returns it as a dict matching
    /// the `_determine` output shape.
    fn refine<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ctx = get_context()?;
        let result = py.detach(|| self.inner.refine(ctx)).map_err(to_pyerr)?;
        determine_result_to_pydict(py, &result)
    }

    fn history_len(&self) -> usize {
        self.inner.history_len()
    }

    fn history<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyDict>> {
        let entry = self.inner.history(idx).map_err(to_pyerr)?;
        determine_result_to_pydict(py, &entry)
    }

    /// Diff the current fit against the prior_idx-th history entry.
    /// Returns a dict with keys: reduced_chi2_delta, iterations_delta,
    /// n_observations_delta, update_norm_current, update_norm_prior.
    ///
    /// The two update-norms are each fit's μ-DAMPED last accepted step,
    /// **not** a convergence metric and not comparable to
    /// `convergence_tol`; they are a damping-trajectory diagnostic
    /// between two fits of the same arc. For whether either fit
    /// converged, read that fit's `termination` / `gn_step_qnorm`.
    fn diff<'py>(&self, py: Python<'py>, prior_idx: usize) -> PyResult<Bound<'py, PyDict>> {
        let diff = self.inner.diff(prior_idx).map_err(to_pyerr)?;
        let dict = PyDict::new(py);
        dict.set_item("reduced_chi2_delta", diff.reduced_chi2_delta)?;
        dict.set_item("iterations_delta", diff.iterations_delta)?;
        dict.set_item("n_observations_delta", diff.n_observations_delta)?;
        dict.set_item("update_norm_current", diff.update_norm_current)?;
        dict.set_item("update_norm_prior", diff.update_norm_prior)?;
        Ok(dict)
    }
}

// ══════════════════════════════════════════════════════════
//  BuiltSystem: reusable pre-built force-model handle
// ══════════════════════════════════════════════════════════

/// Map a C-ABI force-model tier code (0/1/2) to the wrapper
/// [`empyrean::ForceModelTier`]. An unknown code is a loud error, never
/// a silent fallback into a wrong tier.
fn force_model_tier_from_int(v: i32) -> PyResult<empyrean::ForceModelTier> {
    match v {
        0 => Ok(empyrean::ForceModelTier::Approximate),
        1 => Ok(empyrean::ForceModelTier::Basic),
        2 => Ok(empyrean::ForceModelTier::Standard),
        _ => Err(PyRuntimeError::new_err(format!(
            "unknown or unsupported force model tier: {v}"
        ))),
    }
}

/// Map a wrapper [`empyrean::ForceModelTier`] back to its C-ABI code.
/// Explicit match (never an enum-as-int cast) so a reordering of the
/// wrapper enum can't silently desync the Python-side code.
fn force_model_tier_to_int(t: empyrean::ForceModelTier) -> i32 {
    match t {
        empyrean::ForceModelTier::Approximate => 0,
        empyrean::ForceModelTier::Basic => 1,
        empyrean::ForceModelTier::Standard => 2,
    }
}

/// Convert a wrapper guard rejection into a loud, axis-specific
/// Python exception. A [`empyrean::BuiltSystem`] never silently rebuilds:
/// a data / frame / force-model / encounter-floor / staleness mismatch, and a
/// config that would move the frozen key mid-call, each
/// surfaces as a distinct `ValueError`. Non-guard errors fall through to
/// the ordinary runtime-error mapping.
fn builtsystem_guard_err(e: empyrean::Error) -> PyErr {
    match e.builtsystem_guard() {
        Some(axis) => {
            let detail = match axis {
                empyrean::BuiltSystemGuardError::DataMismatch => {
                    "data mismatch, this handle was built from different ephemeris \
                     data than the active context; rebuild the handle after any \
                     data (re)load"
                }
                empyrean::BuiltSystemGuardError::KeyMismatchFrame => {
                    "frame mismatch, the frame the call integrates in differs from the \
                     handle's frozen frame; a propagation integrates in \
                     PropagationConfig.frame, an orbit-determination fit always in \
                     EclipticJ2000 whatever ODConfig.frame says (that field only picks the \
                     frame the result is delivered in, and the `config.frame` the engine \
                     names below is that integration frame); rebuild the handle for this \
                     frame, od_system() freezes the one a fit runs in"
                }
                empyrean::BuiltSystemGuardError::KeyMismatchForceModel => {
                    "force-model mismatch, the call's force model differs from the \
                     handle's frozen force model; rebuild the handle for this \
                     force model"
                }
                empyrean::BuiltSystemGuardError::KeyMismatchEncounterFloor => {
                    "encounter-floor mismatch, the call's encounter-floor angle \
                     differs from the handle's frozen angle; rebuild the handle"
                }
                empyrean::BuiltSystemGuardError::Stale => {
                    "stale handle, the context's data changed after this handle \
                     was built; rebuild the handle"
                }
                empyrean::BuiltSystemGuardError::ConfigMutatesKey => {
                    "the config would move the frozen key mid-call, \
                     ODConfig.auto_force_model lets the fit re-pick its own \
                     force-model tier part-way through, which no frozen handle \
                     can follow; clear auto_force_model, or drop the handle and \
                     use the module-level call, which is free to choose the tier"
                }
            };
            // Through the shared attach, not straight out: the guard
            // raises its own exception type, and the positional
            // attributes are promised on every wrapper failure.
            Python::attach(|py| {
                let err =
                    PyValueError::new_err(format!("BuiltSystem identity guard: {detail} ({e})"));
                attach_error_location(py, err, &e)
            })
        }
        // Not an identity-guard axis: route it through the one push-error
        // translation point so a packed-joint refusal (−40…−50) reaching a
        // BuiltSystem-handle call surfaces as the same `PushError` variant a
        // module-level call would raise, and anything else as a runtime error.
        None => err_to_pyerr(e),
    }
}

/// Map a wrapper [`empyrean::KernelKind`] to its stable lowercase tag.
fn kernel_kind_str(k: empyrean::KernelKind) -> &'static str {
    match k {
        empyrean::KernelKind::SPK => "spk",
        empyrean::KernelKind::BPC => "bpc",
        empyrean::KernelKind::TPC => "tpc",
        empyrean::KernelKind::Gravity => "gravity",
        empyrean::KernelKind::ObsCodes => "obscodes",
        empyrean::KernelKind::EopSigma => "eop_sigma",
    }
}

/// Marshal a wrapper [`empyrean::SystemDescription`] into the flat dict
/// the Python `SystemDescription` dataclass consumes. Every provenance
/// field is copied: no dropped or defaulted field; a `None` cell only
/// where the native provenance genuinely has no value for that variant.
fn system_description_to_pydict<'py>(
    py: Python<'py>,
    d: &empyrean::SystemDescription,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("force_model", force_model_tier_to_int(d.force_model))?;
    dict.set_item("frame", empyrean::frame_to_int(d.frame))?;
    dict.set_item("encounter_floor_angle", d.encounter_floor_angle)?;
    dict.set_item("relativistic", d.relativistic)?;
    dict.set_item("asteroids", d.asteroids)?;
    dict.set_item("has_bpc", d.has_bpc)?;
    dict.set_item("perturber_origins", d.perturber_origins.clone())?;

    let kernels = pyo3::types::PyList::empty(py);
    for rec in &d.kernels {
        let k = PyDict::new(py);
        k.set_item("kind", kernel_kind_str(rec.kind))?;
        match &rec.provenance {
            empyrean::KernelProvenance::File {
                path,
                sha256,
                bytes,
            } => {
                k.set_item("provenance", "file")?;
                k.set_item("path", path.to_string_lossy().into_owned())?;
                k.set_item("sha256", sha256.clone())?;
                k.set_item("bytes", *bytes)?;
                k.set_item("name", Option::<String>::None)?;
            }
            empyrean::KernelProvenance::InMemory => {
                k.set_item("provenance", "in_memory")?;
                k.set_item("path", Option::<String>::None)?;
                k.set_item("sha256", Option::<String>::None)?;
                k.set_item("bytes", Option::<u64>::None)?;
                k.set_item("name", Option::<String>::None)?;
            }
            empyrean::KernelProvenance::BuiltIn { name } => {
                k.set_item("provenance", "built_in")?;
                k.set_item("path", Option::<String>::None)?;
                k.set_item("sha256", Option::<String>::None)?;
                k.set_item("bytes", Option::<u64>::None)?;
                k.set_item("name", name.clone())?;
            }
        }
        kernels.append(k)?;
    }
    dict.set_item("kernels", kernels)?;
    Ok(dict)
}

/// Opaque reusable force-model handle exposed to Python.
///
/// Wraps the safe-wrapper [`empyrean::BuiltSystem`], which is
/// `Send + Sync`; the pyclass is therefore NOT `unsendable` and is
/// `frozen`, so one handle can be shared by reference across Python
/// threads. Each forward-model call (routed through `_propagate` /
/// `_generate_ephemeris` with `builtsystem=self`) releases the GIL
/// (`py.detach`) around the native propagation, so the shared `Sync`
/// handle actually runs concurrently instead of being serialized by the
/// GIL. The forward-model dispatch validates the handle's frozen key and
/// the source-data identity on every call; any mismatch is a loud,
/// distinct error, never a silent rebuild.
#[pyclass(name = "BuiltSystem", frozen)]
struct PyBuiltSystem {
    inner: empyrean::BuiltSystem,
    force_model: i32,
    frame: i32,
    encounter_floor_angle: f64,
}

#[pymethods]
impl PyBuiltSystem {
    /// Assemble the force model once for `(force_model, frame)`. The engine
    /// picks the encounter-floor angle and freezes it into the key; read it
    /// back with [`encounter_floor_angle`](Self::encounter_floor_angle). Uses
    /// the module-global context; rebuild the handle after any data (re)load.
    #[new]
    #[pyo3(signature = (force_model, frame))]
    fn new(force_model: i32, frame: i32) -> PyResult<Self> {
        let ctx = get_context()?;
        let tier = force_model_tier_from_int(force_model)?;
        let fr = empyrean::int_to_frame(frame).map_err(to_pyerr)?;
        let inner = ctx.built_system(tier, fr).map_err(to_pyerr)?;
        // Read the engine-frozen encounter-floor angle back so the recorded
        // key reflects the resolved value.
        let encounter_floor_angle = inner
            .describe()
            .map(|d| d.encounter_floor_angle)
            .unwrap_or(0.0);
        Ok(Self {
            inner,
            force_model,
            frame,
            encounter_floor_angle,
        })
    }

    /// Assemble a handle keyed for the orbit-determination entry points.
    ///
    /// The frame and the encounter-timescale divisor come from the engine
    /// rather than from the caller: a fit picks both itself, and naming
    /// them here would duplicate a recipe that must not drift. Reads the
    /// resolved key back off the handle so the Python-side record is the
    /// engine's answer, not a second copy of it.
    #[staticmethod]
    fn for_od(force_model: i32) -> PyResult<Self> {
        let ctx = get_context()?;
        let tier = force_model_tier_from_int(force_model)?;
        let inner = empyrean::BuiltSystem::new_for_od(ctx, tier).map_err(to_pyerr)?;
        let desc = inner.describe().map_err(to_pyerr)?;
        Ok(Self {
            force_model: force_model_tier_to_int(desc.force_model),
            frame: empyrean::frame_to_int(desc.frame),
            encounter_floor_angle: desc.encounter_floor_angle,
            inner,
        })
    }

    /// The frozen force-model tier code (0 = Approximate, 1 = Basic,
    /// 2 = Standard).
    #[getter]
    fn force_model(&self) -> i32 {
        self.force_model
    }

    /// The frozen frame code.
    #[getter]
    fn frame(&self) -> i32 {
        self.frame
    }

    /// The frozen encounter-floor angle (radians), resolved by the engine.
    #[getter]
    fn encounter_floor_angle(&self) -> f64 {
        self.encounter_floor_angle
    }

    /// Full reproducibility summary of the frozen force model plus the
    /// captured kernel manifest. Every field is populated; nothing is
    /// defaulted.
    fn describe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let desc = self.inner.describe().map_err(to_pyerr)?;
        system_description_to_pydict(py, &desc)
    }

    fn __repr__(&self) -> String {
        format!(
            "BuiltSystem(force_model={}, frame={}, encounter_floor_angle={})",
            self.force_model, self.frame, self.encounter_floor_angle
        )
    }
}

fn photometry_model_str(m: empyrean::PhotometryModel) -> &'static str {
    match m {
        empyrean::PhotometryModel::Auto => "auto",
        empyrean::PhotometryModel::HOnly => "honly",
        empyrean::PhotometryModel::HG => "hg",
        empyrean::PhotometryModel::HG12 => "hg12",
        empyrean::PhotometryModel::HG1G2 => "hg1g2",
    }
}

/// Tagged solved-parameter covariance → nested dict. `matrix` is
/// row-major `width × width`; parameters are located by the slot fields.
fn solved_covariance_to_dict<'py>(
    py: Python<'py>,
    cov: &empyrean::SolvedCovariance,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let flat: Vec<f64> = cov.matrix.iter().flatten().copied().collect();
    d.set_item("matrix", flat)?;
    d.set_item("width", cov.width)?;
    // One entry per coefficient (A1, A2, A3); `None` for a coefficient the
    // fit did not solve.
    d.set_item("marsden_slots", cov.marsden_slots.to_vec())?;
    if let Some(s) = cov.dt_slot {
        d.set_item("dt_slot", s)?;
    }
    if let Some(s) = cov.amrat_slot {
        d.set_item("amrat_slot", s)?;
    }
    let thrust: Vec<Vec<usize>> = cov.thrust_slots.iter().map(|s| s.to_vec()).collect();
    d.set_item("thrust_slots", thrust)?;
    Ok(d)
}

/// Post-OD photometric solution → nested dict. Per-band / gate arrays use
/// the struct-of-arrays convention (parallel keys), matching the rest of
/// the OD result surface.
fn photometry_to_dict<'py>(
    py: Python<'py>,
    p: &empyrean::PhotometryResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("h", p.h)?;
    d.set_item("slope1", p.slope1)?;
    d.set_item("slope2", p.slope2)?;
    if let Some(c) = &p.covariance {
        let flat: Vec<f64> = c.iter().flatten().copied().collect();
        d.set_item("covariance", flat)?;
    }
    d.set_item("model_used", photometry_model_str(p.model_used))?;
    d.set_item("reduced_chi2", p.reduced_chi2)?;
    d.set_item("constraint_active", p.constraint_active)?;
    d.set_item("n_mags_used", p.n_mags_used)?;
    d.set_item("n_mags_rejected_photometric", p.n_mags_rejected_photometric)?;
    d.set_item("n_obs_without_mags", p.n_obs_without_mags)?;
    d.set_item(
        "n_mags_from_astrometric_selected",
        p.n_mags_from_astrometric_selected,
    )?;
    d.set_item(
        "n_mags_from_astrometric_rejected",
        p.n_mags_from_astrometric_rejected,
    )?;
    d.set_item("alpha_min_deg", p.alpha_min_deg)?;
    d.set_item("alpha_max_deg", p.alpha_max_deg)?;
    d.set_item("alpha_span_deg", p.alpha_span_deg)?;
    d.set_item(
        "n_mags_dropped_unconvertible",
        p.n_mags_dropped_unconvertible,
    )?;
    d.set_item("dropped_bands", p.dropped_bands.clone())?;
    // Per-band statistics (struct-of-arrays).
    let bands: Vec<String> = p.per_band.iter().map(|b| b.band.clone()).collect();
    let band_n: Vec<usize> = p.per_band.iter().map(|b| b.n).collect();
    d.set_item("band", bands)?;
    d.set_item("band_n", band_n)?;
    d.set_item(
        "band_offset_applied",
        PyArray1::from_vec(py, p.per_band.iter().map(|b| b.offset_applied).collect()),
    )?;
    d.set_item(
        "band_mean_residual",
        PyArray1::from_vec(py, p.per_band.iter().map(|b| b.mean_residual).collect()),
    )?;
    d.set_item(
        "band_rms",
        PyArray1::from_vec(py, p.per_band.iter().map(|b| b.rms).collect()),
    )?;
    // Model-ladder gate records (struct-of-arrays).
    let gate_model: Vec<&str> = p
        .gates
        .iter()
        .map(|g| photometry_model_str(g.model))
        .collect();
    let gate_passed: Vec<bool> = p.gates.iter().map(|g| g.passed).collect();
    let gate_reason: Vec<String> = p.gates.iter().map(|g| g.reason.clone()).collect();
    d.set_item("gate_model", gate_model)?;
    d.set_item("gate_passed", gate_passed)?;
    d.set_item("gate_reason", gate_reason)?;
    Ok(d)
}

fn add_station_biases_to_dict(
    dict: &Bound<'_, PyDict>,
    biases: &[empyrean::StationBias],
) -> PyResult<()> {
    let py = dict.py();
    let n = biases.len();
    let mut obs_codes: Vec<String> = Vec::with_capacity(n);
    let mut n_obs: Vec<usize> = Vec::with_capacity(n);
    let mut bias_ras = Vec::with_capacity(n);
    let mut sigma_ras = Vec::with_capacity(n);
    let mut bias_decs = Vec::with_capacity(n);
    let mut sigma_decs = Vec::with_capacity(n);
    let mut bias_timings: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut sigma_timings: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut significances = Vec::with_capacity(n);
    for b in biases {
        obs_codes.push(b.obs_code.clone());
        n_obs.push(b.n_obs);
        bias_ras.push(b.bias_ra_arcsec);
        sigma_ras.push(b.sigma_ra_arcsec);
        bias_decs.push(b.bias_dec_arcsec);
        sigma_decs.push(b.sigma_dec_arcsec);
        bias_timings.push(b.bias_timing_sec);
        sigma_timings.push(b.sigma_timing_sec);
        significances.push(b.significance);
    }
    dict.set_item("station_bias_obs_codes", obs_codes)?;
    dict.set_item("station_bias_n_obs", n_obs)?;
    dict.set_item("station_bias_ra_arcsec", PyArray1::from_vec(py, bias_ras))?;
    dict.set_item(
        "station_bias_sigma_ra_arcsec",
        PyArray1::from_vec(py, sigma_ras),
    )?;
    dict.set_item("station_bias_dec_arcsec", PyArray1::from_vec(py, bias_decs))?;
    dict.set_item(
        "station_bias_sigma_dec_arcsec",
        PyArray1::from_vec(py, sigma_decs),
    )?;
    dict.set_item("station_bias_timing_sec", bias_timings)?;
    dict.set_item("station_bias_sigma_timing_sec", sigma_timings)?;
    dict.set_item(
        "station_bias_significance",
        PyArray1::from_vec(py, significances),
    )?;
    Ok(())
}

/// A typed fit warning as a dict: `kind` (snake_case), `message`, and the
/// kind's own fields; fields that do not apply to the kind are omitted.
fn od_warning_to_pydict<'py>(
    py: Python<'py>,
    w: &empyrean::ODWarning,
) -> PyResult<Bound<'py, PyDict>> {
    use empyrean::ODWarningKind as K;
    let d = PyDict::new(py);
    d.set_item("message", &w.message)?;
    // The engine's own name for the variant: set on every warning, including
    // one these bindings have no typed kind for.
    d.set_item("variant", &w.name)?;
    let kind = match &w.kind {
        K::MaskedSlotCrossDropped {
            orbit_id,
            slot,
            n_terms,
        } => {
            d.set_item("orbit_id", orbit_id)?;
            d.set_item("slot", slot)?;
            d.set_item("n_terms", n_terms)?;
            "masked_slot_cross_dropped"
        }
        K::AutoUncertaintyResolvedToFirstOrder => "auto_uncertainty_resolved_to_first_order",
        K::EngineWarning {
            stage,
            kind,
            orbit_id,
            detail,
        } => {
            d.set_item("stage", stage)?;
            d.set_item("name", kind)?;
            if let Some(id) = orbit_id {
                d.set_item("orbit_id", id)?;
            }
            d.set_item("detail", detail)?;
            "engine_warning"
        }
        K::PhotometricFitFailed { reason, detail } => {
            d.set_item("reason", reason)?;
            d.set_item("detail", detail)?;
            "photometric_fit_failed"
        }
        K::PriorDroppedAsInconsistent {
            orbit_id,
            group_index,
            detail,
        } => {
            d.set_item("orbit_id", orbit_id)?;
            d.set_item("group_index", group_index)?;
            d.set_item("detail", detail)?;
            "prior_dropped_as_inconsistent"
        }
        K::RejectionCapReached {
            removed,
            still_over_gate,
        } => {
            d.set_item("removed", removed)?;
            d.set_item("still_over_gate", still_over_gate)?;
            "rejection_cap_reached"
        }
        K::EarthCaptureUndetermined { orbit_id, detail } => {
            d.set_item("orbit_id", orbit_id)?;
            d.set_item("detail", detail)?;
            "earth_capture_undetermined"
        }
        K::StatedSigmaRuleSkipped { obs_code, n_rows } => {
            d.set_item("obs_code", obs_code)?;
            d.set_item("n_rows", n_rows)?;
            "stated_sigma_rule_skipped"
        }
        K::MultipleSolutions { count } => {
            d.set_item("count", count)?;
            "multiple_solutions"
        }
        K::SeedGateSoftened {
            quantity,
            fractional_sigma,
            threshold,
            window_rows,
            arc_rows,
        } => {
            if let Some(q) = quantity {
                d.set_item(
                    "quantity",
                    match q {
                        empyrean::SeedGateQuantity::SemiMajorAxis => "semi_major_axis",
                        empyrean::SeedGateQuantity::PerihelionDistance => "perihelion_distance",
                        empyrean::SeedGateQuantity::Unrecognized => "unrecognized",
                        _ => {
                            return Err(PyValueError::new_err(
                                "the engine reported a seed-gate quantity these bindings do not name",
                            ));
                        }
                    },
                )?;
            }
            if let Some(f) = fractional_sigma {
                d.set_item("fractional_sigma", f)?;
            }
            d.set_item("threshold", threshold)?;
            d.set_item("window_rows", window_rows)?;
            d.set_item("arc_rows", arc_rows)?;
            "seed_gate_softened"
        }
        K::ArcBlockDiscarded {
            from_mjd_tdb,
            to_mjd_tdb,
            rows,
            nights,
            reasons,
        } => {
            d.set_item("from_mjd_tdb", from_mjd_tdb)?;
            d.set_item("to_mjd_tdb", to_mjd_tdb)?;
            d.set_item("rows", rows)?;
            d.set_item("nights", nights)?;
            let list = PyList::empty(py);
            for (why, n) in reasons {
                let item = PyDict::new(py);
                item.set_item("reason", why.map(rejection_reason_str))?;
                item.set_item("rows", n)?;
                list.append(item)?;
            }
            d.set_item("reasons", list)?;
            "arc_block_discarded"
        }
        K::CaptureCheckFailed { kind, detail } => {
            d.set_item("name", kind)?;
            d.set_item("detail", detail)?;
            "capture_check_failed"
        }
        K::OutputEpochAutoResolvedAsMidArc { orbit_id, detail } => {
            d.set_item("orbit_id", orbit_id)?;
            d.set_item("detail", detail)?;
            "output_epoch_auto_resolved_as_mid_arc"
        }
        K::CovarianceTrustNotJudged { orbit_id, detail } => {
            d.set_item("orbit_id", orbit_id)?;
            d.set_item("detail", detail)?;
            "covariance_trust_not_judged"
        }
        K::RadarRowUntestable {
            row,
            leverage,
            minimal_detectable_bias,
        } => {
            d.set_item("row", row)?;
            d.set_item("leverage", leverage)?;
            d.set_item("minimal_detectable_bias", minimal_detectable_bias)?;
            "radar_row_untestable"
        }
        K::RadarMisfitNotRemoved {
            rows,
            worst_q,
            strikes,
            tracks,
        } => {
            d.set_item("row_ids", rows)?;
            d.set_item("worst_q", worst_q)?;
            d.set_item("strikes", strikes)?;
            d.set_item("tracks", tracks)?;
            "radar_misfit_not_removed"
        }
        K::RadarRowsInseparable { rows, rho, tracks } => {
            d.set_item("row_ids", rows)?;
            d.set_item("rho", rho)?;
            d.set_item("tracks", tracks)?;
            "radar_rows_inseparable"
        }
        K::EveryRadarRowRemoved { rows } => {
            d.set_item("row_ids", rows)?;
            "every_radar_row_removed"
        }
        K::RadarBlundersAmbiguous {
            removed,
            coupled,
            tracks,
        } => {
            d.set_item("row_ids", removed)?;
            d.set_item("other_row_ids", coupled)?;
            d.set_item("tracks", tracks)?;
            "radar_blunders_ambiguous"
        }
        K::RadarRemovalsCouldBeMissingForce {
            rows,
            tracks,
            chi2_every_row_in,
            bar_every_row_in,
            refine,
        } => {
            d.set_item("row_ids", rows)?;
            d.set_item("tracks", tracks)?;
            d.set_item("chi2_every_row_in", chi2_every_row_in)?;
            d.set_item("bar_every_row_in", bar_every_row_in)?;
            d.set_item("refine", refine)?;
            "radar_removals_could_be_missing_force"
        }
        K::PriorUsedUntested {
            orbit_id,
            group_index,
            axes_without_prior,
        } => {
            d.set_item("orbit_id", orbit_id)?;
            d.set_item("group_index", group_index)?;
            d.set_item("axes_without_prior", axes_without_prior)?;
            "prior_used_untested"
        }
        K::Unrecognized => "unrecognized",
        _ => {
            return Err(PyValueError::new_err(
                "the engine reported a warning kind these bindings do not name",
            ));
        }
    };
    d.set_item("kind", kind)?;
    Ok(d)
}

/// The other solutions of a batch fit as dicts: `candidate`, `outcome`
/// (snake_case) and the outcome's own fields, the delivered fit nested as
/// `fit`.
fn alternate_solutions_to_pylist<'py>(
    py: Python<'py>,
    alternates: &[empyrean::AlternateSolution],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for a in alternates {
        let d = PyDict::new(py);
        d.set_item("candidate", a.candidate)?;
        match &a.outcome {
            empyrean::AlternateOutcome::Delivered { fit, delta_chi2 } => {
                d.set_item("outcome", "delivered")?;
                d.set_item("delta_chi2", delta_chi2)?;
                d.set_item("fit", determine_result_to_pydict(py, fit)?)?;
            }
            empyrean::AlternateOutcome::SameSolution { distance2 } => {
                d.set_item("outcome", "same_solution")?;
                d.set_item("distance2", distance2)?;
            }
            empyrean::AlternateOutcome::Refused { message, error } => {
                d.set_item("outcome", "refused")?;
                d.set_item("message", message)?;
                if let Some(e) = error {
                    d.set_item("error", format!("{e:?}"))?;
                }
            }
            empyrean::AlternateOutcome::Unrecognized => {
                d.set_item("outcome", "unrecognized")?;
            }
            _ => {
                return Err(PyValueError::new_err(
                    "the engine reported an alternate-solution outcome these bindings do not name",
                ));
            }
        }
        list.append(d)?;
    }
    Ok(list)
}

/// The fit's judgement of a wider (non-gravitational) fit as a dict. Every
/// value the engine did not form is `None`, never zero.
fn non_grav_significance_to_pydict<'py>(
    py: Python<'py>,
    s: &empyrean::NonGravSignificance,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("test", s.test.as_str())?;
    d.set_item("statistic", s.statistic)?;
    d.set_item("critical", s.critical)?;
    d.set_item("level", s.level)?;
    d.set_item("coefficients", s.coefficients)?;
    d.set_item("scale", s.scale)?;
    d.set_item("radar_scale", s.radar_scale)?;
    d.set_item("cap", s.cap)?;
    d.set_item("narrow_score", s.narrow_score)?;
    d.set_item("wide_score", s.wide_score)?;
    d.set_item("rows", s.rows)?;
    d.set_item("coefficient_snr", s.coefficient_snr.to_vec())?;
    d.set_item("unscored", s.unscored.map(|u| u.as_str()))?;
    d.set_item("unscored_message", s.unscored_message.clone())?;
    d.set_item("delivered", s.delivered)?;
    Ok(d)
}

fn magnitude_to_pydict<'py>(
    py: Python<'py>,
    m: &empyrean::MagnitudeCheck,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("h", m.h)?;
    d.set_item("sigma_h", m.sigma_h)?;
    d.set_item("min_diameter_m", m.min_diameter_m)?;
    d.set_item("max_a1", m.max_a1)?;
    d.set_item("cr_area_to_mass", m.cr_area_to_mass)?;
    Ok(d)
}

fn model_to_pydict<'py>(
    py: Python<'py>,
    m: &empyrean::CandidateModel,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", m.name())?;
    if let empyrean::CandidateModel::Radial(law) = m {
        d.set_item("alpha", law.alpha)?;
        d.set_item("r0", law.r0)?;
        d.set_item("m", law.m)?;
        d.set_item("n", law.n)?;
        d.set_item("k", law.k)?;
    }
    Ok(d)
}

/// The captured-object record as a dict: nested `capture`, `candidates`,
/// `test` and `delivered` dicts; every kind carries exactly its own fields.
fn non_grav_selection_to_pydict<'py>(
    py: Python<'py>,
    s: &empyrean::NonGravSelection,
) -> PyResult<Bound<'py, PyDict>> {
    use empyrean::{
        CandidateNonConvergence as N, CandidateOutcome as O, CandidateRefusal as R,
        CaptureCheck as C,
    };
    let d = PyDict::new(py);
    let cap = PyDict::new(py);
    cap.set_item("kind", s.capture.name())?;
    match &s.capture {
        C::Bound {
            body_naif_id,
            epoch_mjd_tdb,
            found,
        } => {
            cap.set_item("body_naif_id", body_naif_id)?;
            cap.set_item("epoch_mjd_tdb", epoch_mjd_tdb)?;
            cap.set_item("found", found.as_str())?;
        }
        C::Failed { kind, detail } => {
            cap.set_item("failure", kind)?;
            cap.set_item("detail", detail)?;
        }
        _ => {}
    }
    d.set_item("capture", cap)?;
    let candidates = PyList::empty(py);
    for c in &s.candidates {
        let cd = PyDict::new(py);
        cd.set_item("model", model_to_pydict(py, &c.model)?)?;
        cd.set_item("outcome", c.outcome.name())?;
        cd.set_item("fits", c.fits)?;
        match &c.outcome {
            O::Refused(r) => {
                match r {
                    R::StatisticsDisagree {
                        likelihood_ratio,
                        wald,
                    } => {
                        cd.set_item("refusal", "statistics_disagree")?;
                        cd.set_item("likelihood_ratio", likelihood_ratio)?;
                        cd.set_item("wald", wald)?;
                    }
                    R::ImplausibleMagnitude(m) => {
                        cd.set_item("refusal", "implausible_magnitude")?;
                        cd.set_item("magnitude", magnitude_to_pydict(py, m)?)?;
                    }
                    R::BrightnessUnknown { reason, detail } => {
                        cd.set_item("refusal", "brightness_unknown")?;
                        cd.set_item("reason", reason)?;
                        cd.set_item("detail", detail)?;
                    }
                    R::Unscored { detail } => {
                        cd.set_item("refusal", "unscored")?;
                        cd.set_item("detail", detail)?;
                    }
                    R::CorrelationScaleUnavailable => {
                        cd.set_item("refusal", "correlation_scale_unavailable")?;
                    }
                    _ => cd.set_item("refusal", "unrecognized")?,
                };
            }
            O::DidNotConverge(n) => match n {
                N::Fit { stage, detail } => {
                    cd.set_item("non_convergence", "fit")?;
                    cd.set_item("reason", stage)?;
                    cd.set_item("detail", detail)?;
                }
                N::NotSettled { refits } => {
                    cd.set_item("non_convergence", "not_settled")?;
                    cd.set_item("refits", refits)?;
                }
                _ => cd.set_item("non_convergence", "unrecognized")?,
            },
            _ => {}
        }
        candidates.append(cd)?;
    }
    d.set_item("candidates", candidates)?;
    d.set_item("gravity_only_fits", s.gravity_only_fits)?;
    d.set_item("gravity_only_refit_improved", s.gravity_only_refit_improved)?;
    d.set_item("solves", s.solves)?;
    d.set_item("delivered", model_to_pydict(py, &s.delivered)?)?;
    if let Some(t) = &s.test {
        let td = PyDict::new(py);
        td.set_item("likelihood_ratio", t.likelihood_ratio)?;
        td.set_item("one_sided", t.one_sided)?;
        td.set_item("c_hat_night", t.c_hat_night)?;
        td.set_item("c_hat_month", t.c_hat_month)?;
        td.set_item("c_hat", t.c_hat)?;
        td.set_item("statistic", t.statistic)?;
        td.set_item("wald", t.wald)?;
        td.set_item("critical", t.critical)?;
        td.set_item("level", t.level)?;
        td.set_item("a1", t.a1)?;
        td.set_item("sigma_a1", t.sigma_a1)?;
        td.set_item("scale", t.scale)?;
        td.set_item("radar_scale", t.radar_scale)?;
        td.set_item("cap", t.cap)?;
        td.set_item("rows", t.rows)?;
        td.set_item("gravity_only_score", t.gravity_only_score)?;
        td.set_item("radial_score", t.radial_score)?;
        td.set_item(
            "magnitude",
            t.magnitude
                .as_ref()
                .map(|m| magnitude_to_pydict(py, m))
                .transpose()?,
        )?;
        d.set_item("test", td)?;
    }
    Ok(d)
}

/// One geodesic decline as a dict: its `kind` and exactly the fields that
/// kind carries (the others are absent).
fn geodesic_decline_to_pydict<'py>(
    py: Python<'py>,
    decline: &empyrean::GeodesicDecline,
) -> PyResult<Bound<'py, PyDict>> {
    use empyrean::GeodesicDecline as G;
    let d = PyDict::new(py);
    d.set_item("kind", decline.name())?;
    match decline {
        G::NotStalled {
            stall_trials,
            threshold,
        } => {
            d.set_item("stall_trials", stall_trials)?;
            d.set_item("threshold", threshold)?;
        }
        G::ForceModelParametersSolved { width } => d.set_item("width", width)?,
        G::StepBelowStateResolution | G::SystemUnavailable | G::NoCommittedGeometry => {}
        G::ObservationPastImpact {
            epoch_mjd_tdb,
            impact_epoch_mjd_tdb,
            body_naif_id,
        } => {
            d.set_item("epoch_mjd_tdb", epoch_mjd_tdb)?;
            d.set_item("impact_epoch_mjd_tdb", impact_epoch_mjd_tdb)?;
            d.set_item("body_naif_id", body_naif_id)?;
        }
        G::ObservationPinnedStateWithoutBpc {
            epoch_mjd_tdb,
            impact_epoch_mjd_tdb,
            body_naif_id,
            bpc_loaded,
        } => {
            d.set_item("epoch_mjd_tdb", epoch_mjd_tdb)?;
            d.set_item("impact_epoch_mjd_tdb", impact_epoch_mjd_tdb)?;
            d.set_item("body_naif_id", body_naif_id)?;
            d.set_item("bpc_loaded", bpc_loaded)?;
        }
        G::ObservationBeforeEgress {
            epoch_mjd_tdb,
            egress_epoch_mjd_tdb,
            body_naif_id,
        } => {
            d.set_item("epoch_mjd_tdb", epoch_mjd_tdb)?;
            d.set_item("egress_epoch_mjd_tdb", egress_epoch_mjd_tdb)?;
            d.set_item("body_naif_id", body_naif_id)?;
        }
        G::ObservationPinnedStateBeforeEgressWithoutBpc {
            epoch_mjd_tdb,
            egress_epoch_mjd_tdb,
            body_naif_id,
            bpc_loaded,
        } => {
            d.set_item("epoch_mjd_tdb", epoch_mjd_tdb)?;
            d.set_item("egress_epoch_mjd_tdb", egress_epoch_mjd_tdb)?;
            d.set_item("body_naif_id", body_naif_id)?;
            d.set_item("bpc_loaded", bpc_loaded)?;
        }
    }
    Ok(d)
}

/// The removal schedule as a dict: `kind` and, for a simultaneous schedule,
/// its pass and the counts the engine chose it on (`None` when the caller set it).
fn rejection_schedule_to_pydict<'py>(
    py: Python<'py>,
    r: &empyrean::RejectionScheduleRun,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", r.tag())?;
    if let empyrean::RejectionScheduleRun::Simultaneous {
        from_pass,
        violators_before,
        violators_after,
    } = r
    {
        d.set_item("from_pass", from_pass)?;
        d.set_item("violators_before", violators_before)?;
        d.set_item("violators_after", violators_after)?;
    }
    Ok(d)
}

fn nuisance_covariance_to_pydict<'py>(
    py: Python<'py>,
    c: &empyrean::NuisanceCovariance,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let cols = PyList::empty(py);
    for col in &c.columns {
        let cd = PyDict::new(py);
        cd.set_item("kind", col.kind.as_str())?;
        cd.set_item("window_index", col.window_index)?;
        cd.set_item("obs_code", col.obs_code.clone())?;
        cd.set_item("unit", col.unit.as_str())?;
        cols.append(cd)?;
    }
    d.set_item("columns", cols)?;
    d.set_item("packed", c.packed.clone())?;
    d.set_item("solved_cross", c.solved_cross.clone())?;
    d.set_item("solved_width", c.solved_width)?;
    Ok(d)
}

fn tt_minus_ut1_offset_to_pydict<'py>(
    py: Python<'py>,
    o: &empyrean::TTMinusUT1Offset,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("window_index", o.window_index)?;
    d.set_item("window_start_mjd_ut", o.window_start_mjd_ut)?;
    d.set_item("window_end_mjd_ut", o.window_end_mjd_ut)?;
    d.set_item("offset_s", o.offset_s)?;
    d.set_item("sigma_s", o.sigma_s)?;
    d.set_item("prior_sigma_s", o.prior_sigma_s)?;
    d.set_item("model_sigma_s", o.model_sigma_s)?;
    d.set_item("common_fraction", o.common_fraction)?;
    d.set_item("correlation_series", o.correlation_series.clone())?;
    d.set_item("correlation_resolution_days", o.correlation_resolution_days)?;
    d.set_item("n_rows", o.n_rows)?;
    d.set_item("n_rows_fit", o.n_rows_fit)?;
    d.set_item("significance", o.significance)?;
    d.set_item("method", o.method.clone())?;
    d.set_item("orbit_conditioning", o.orbit_conditioning.as_str())?;
    d.set_item("nuisance_column", o.nuisance_column)?;
    Ok(d)
}

/// The fit's re-feedable force records and whole joint on a result dict under
/// `prefix` (`orbit_` for the delivered orbit, `fitted_` for the fit).
fn add_fit_orbit_records(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    o: &empyrean::Orbit,
    prefix: &str,
) -> PyResult<()> {
    if o.a1 != 0.0 || o.a2 != 0.0 || o.a3 != 0.0 {
        dict.set_item(format!("{prefix}a1"), o.a1)?;
        dict.set_item(format!("{prefix}a2"), o.a2)?;
        dict.set_item(format!("{prefix}a3"), o.a3)?;
        dict.set_item(format!("{prefix}ng_alpha"), o.ng_alpha)?;
        dict.set_item(format!("{prefix}ng_r0"), o.ng_r0)?;
        dict.set_item(format!("{prefix}ng_m"), o.ng_m)?;
        dict.set_item(format!("{prefix}ng_n"), o.ng_n)?;
        dict.set_item(format!("{prefix}ng_k"), o.ng_k)?;
        if let Some(dt) = o.non_grav_dt {
            dict.set_item(format!("{prefix}non_grav_dt"), dt)?;
        }
        // The fitted non-grav 3×3 covariance now rides the orbit's packed
        // joint (its Marsden axes), emitted once below.
    }
    // Fitted / carried SRP slot: absolute AMRAT + fixed Cr, plus the
    // fitted AMRAT posterior variance when AMRAT was solved. Independent of
    // the Marsden non-grav above (a State+AMRAT fit has no A1/A2/A3), so
    // this is deliberately outside that block: a solved-AMRAT orbit
    // re-feeds its SRP slot into propagate / refine.
    if let Some(srp) = o.srp {
        dict.set_item(format!("{prefix}srp_amrat"), srp.amrat)?;
        dict.set_item(format!("{prefix}srp_cr"), srp.cr)?;
        // The fitted AMRAT posterior variance now rides the packed joint
        // (its AMRAT axis), emitted once below.
    }
    // The fit's whole joint, the same matrix whose state block is
    // `covariance` below. Emitted through the same per-row packed-joint
    // shape a propagated state uses, so a fitted orbit and a propagated
    // one re-feed by the identical transcription.
    let mut joint = JointColumns::with_capacity(1);
    joint.push(o.covariance.clone());
    joint.set_on(py, dict, prefix)?;
    Ok(())
}

/// One `AutoRowBasis` as the dict the Python layer reads: the base rung, the
/// window and what climbed the row.
fn fill_auto_basis_dict(
    py: Python<'_>,
    rd: &Bound<'_, PyDict>,
    b: &empyrean::AutoRowBasis,
) -> PyResult<()> {
    rd.set_item("base", b.base.name())?;
    if let Some(w) = b.window {
        rd.set_item("window_index", w)?;
    }
    match &b.climb {
        None => {}
        Some(empyrean::AutoClimbTrigger::RowVerdict) => {
            rd.set_item("climb", "row_verdict")?;
        }
        Some(empyrean::AutoClimbTrigger::RowsPastPossibleDestruction {
            encounter_epoch,
            body,
            destruction_probability,
            destruction_probability_upper,
        }) => {
            rd.set_item("climb", "rows_past_possible_destruction")?;
            rd.set_item(
                "climb_encounter_epoch_mjd_tdb",
                encounter_epoch.mjd_tdb().map_err(to_pyerr)?,
            )?;
            rd.set_item("climb_body", body.to_string())?;
            rd.set_item("climb_destruction_probability", *destruction_probability)?;
            rd.set_item(
                "climb_destruction_probability_upper",
                *destruction_probability_upper,
            )?;
        }
        Some(empyrean::AutoClimbTrigger::DestructionProbabilityNotMeasured {
            encounter_epoch,
            body,
        }) => {
            rd.set_item("climb", "destruction_probability_not_measured")?;
            rd.set_item(
                "climb_encounter_epoch_mjd_tdb",
                encounter_epoch.mjd_tdb().map_err(to_pyerr)?,
            )?;
            rd.set_item("climb_body", body.to_string())?;
        }
        Some(empyrean::AutoClimbTrigger::ComponentVerdict { component, index }) => {
            rd.set_item("climb", "component_verdict")?;
            rd.set_item("climb_component", *component)?;
            if let Some(i) = index {
                let nd = expansion_index_to_pydict(py, i)?;
                rd.set_item("climb_index_verdict", nd.get_item("verdict")?)?;
                rd.set_item("climb_index_kind", nd.get_item("kind")?)?;
                rd.set_item("climb_index_first", nd.get_item("first")?)?;
                rd.set_item("climb_index_second", nd.get_item("second")?)?;
            }
        }
    }
    Ok(())
}

/// How the orbit was delivered: the fit's epoch, solved or transported, the
/// first moment and the destruction probability at each encounter.
fn add_delivery_to_dict(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    result: &empyrean::DetermineResult,
) -> PyResult<()> {
    dict.set_item("fit_epoch", result.fit_epoch.mjd_tdb().map_err(to_pyerr)?)?;
    let d = PyDict::new(py);
    match &result.delivery {
        empyrean::Delivery::Solved => {
            d.set_item("transported", false)?;
        }
        empyrean::Delivery::Transported {
            kind,
            auto_basis,
            possible_destructions,
        } => {
            d.set_item("transported", true)?;
            d.set_item("kind", covariance_kind_to_u8(*kind))?;
            if let Some(b) = auto_basis {
                let rd = PyDict::new(py);
                fill_auto_basis_dict(py, &rd, b)?;
                d.set_item("auto_basis", rd)?;
            }
            let list = PyList::empty(py);
            for p in possible_destructions {
                let pd = PyDict::new(py);
                pd.set_item("body", p.body.to_string())?;
                pd.set_item(
                    "encounter_epoch",
                    p.encounter_epoch.mjd_tdb().map_err(to_pyerr)?,
                )?;
                pd.set_item("destruction_probability", p.destruction_probability)?;
                pd.set_item(
                    "destruction_probability_upper",
                    p.destruction_probability_upper,
                )?;
                list.append(pd)?;
            }
            d.set_item("possible_destructions", list)?;
        }
        other => {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "this build has no name for the delivery {other:?}"
            )));
        }
    }
    dict.set_item("delivery", d)?;
    if let Some(m) = &result.covariance_mean_offset {
        dict.set_item("covariance_mean_offset", m.to_vec())?;
    }
    Ok(())
}

fn determine_result_to_pydict<'py>(
    py: Python<'py>,
    result: &empyrean::DetermineResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    // Flat state snapshot (orbit_x/y/z/vx/vy/vz, covariance, frame, origin).
    add_propagated_to_dict(&dict, "", "", &result.state(), "orbit_")?;
    // Fitted **absolute** non-grav so the Python orbit is re-feedable
    // (A1/A2/A3 + g(r) exponents + optional thermal-lag dt). Mirrors the
    // re-feedable `Orbit` the Rust wrapper now returns.
    add_fit_orbit_records(py, &dict, &result.orbit, "orbit_")?;
    add_propagated_to_dict(&dict, "", "", &result.posterior_state(), "fitted_")?;
    add_fit_orbit_records(py, &dict, &result.posterior, "fitted_")?;
    dict.set_item("fitted_elements", result.posterior.state.elements.to_vec())?;
    add_delivery_to_dict(py, &dict, result)?;
    // The representation the fit was delivered in and its elements (angles in
    // degrees), the same basis the covariance joint above is stated in. The
    // Cartesian snapshot above is always present beside them.
    dict.set_item(
        "orbit_representation",
        match result.orbit.state.representation {
            empyrean::Representation::Cartesian => "cartesian",
            empyrean::Representation::Keplerian => "keplerian",
            empyrean::Representation::Cometary => "cometary",
            empyrean::Representation::Spherical => "spherical",
        },
    )?;
    dict.set_item("orbit_elements", result.orbit.state.elements.to_vec())?;
    add_residuals_to_dict(&dict, &result.residuals)?;
    add_summary_to_dict(&dict, &result.summary, "summary_")?;
    add_acceptability_to_dict(&dict, &result.acceptability, "acceptability_")?;
    dict.set_item("iterations", result.iterations)?;
    dict.set_item("update_norm", result.update_norm)?;
    dict.set_item("converged", result.converged)?;
    // The kind of covariance this fit delivered, as its
    // `EMPYREAN_COVARIANCE_KIND_*` code (Python decodes it to CovarianceKind,
    // the one vocabulary every covariance-bearing result is tagged in).
    // Always the linear kind on the OD seam; an `Auto` request also lands a
    // resolution note on `warnings`.
    dict.set_item(
        "resolved_method",
        covariance_kind_to_u8(result.resolved_method),
    )?;
    // How the solve that produced the published state stopped, and how
    // far from stationary it was when it did. An absent reading omits
    // its key entirely rather than emitting 0 / NaN; the loud-None
    // contract the wide-fitting surface already follows.
    if let Some(stop) = result.termination {
        dict.set_item("termination", stop.as_str())?;
    }
    if let Some(q) = result.gn_step_qnorm {
        dict.set_item("gn_step_qnorm", q)?;
    }
    if let Some(mu) = result.mu_final {
        dict.set_item("mu_final", mu)?;
    }
    dict.set_item("accepted_steps", result.accepted_steps)?;
    if let Some(n) = result.final_solve_iterations {
        dict.set_item("final_solve_iterations", n)?;
    }

    // 6×6 fitted covariance, flat row-major.
    let mut cov_flat: Vec<f64> = Vec::with_capacity(36);
    for r in 0..6 {
        for c in 0..6 {
            cov_flat.push(result.covariance[r][c]);
        }
    }
    dict.set_item("covariance", cov_flat)?;
    let cov_rep = match result.covariance_representation {
        empyrean::CovarianceRepresentation::Cartesian => "cartesian",
        empyrean::CovarianceRepresentation::Keplerian => "keplerian",
        empyrean::CovarianceRepresentation::Cometary => "cometary",
        empyrean::CovarianceRepresentation::Spherical => "spherical",
    };
    dict.set_item("covariance_representation", cov_rep)?;

    if let Some(c9) = &result.covariance_9x9 {
        let mut flat = Vec::with_capacity(81);
        for r in 0..9 {
            for c in 0..9 {
                flat.push(c9[r][c]);
            }
        }
        dict.set_item("covariance_9x9", flat)?;
    }
    if let Some(d) = &result.non_grav_delta {
        dict.set_item("non_grav_delta", vec![d[0], d[1], d[2]])?;
    }

    dict.set_item("rejection_passes", result.rejection_passes)?;
    dict.set_item("num_oppositions_fit", result.num_oppositions_fit)?;
    let force_model_str = match result.force_model_used {
        empyrean::ForceModelTier::Approximate => "approximate",
        empyrean::ForceModelTier::Basic => "basic",
        empyrean::ForceModelTier::Standard => "standard",
    };
    dict.set_item("force_model_used", force_model_str)?;
    let solve_for_str = match result.solve_for_used {
        empyrean::SolveForParams::StateOnly => "state_only",
        empyrean::SolveForParams::StateAndNonGrav => "state_and_nongrav",
        empyrean::SolveForParams::Auto => "auto",
        // The exact axes are carried on `solved_covariance` (slot tags).
        empyrean::SolveForParams::Explicit(_) => "explicit",
    };
    dict.set_item("solve_for_used", solve_for_str)?;

    add_station_biases_to_dict(&dict, &result.station_biases)?;

    // ── Wide fitting surface (v0.9.0) ───────────────────────────────
    if let Some(cov) = &result.solved_covariance {
        dict.set_item("solved_covariance", solved_covariance_to_dict(py, cov)?)?;
    }
    if let Some(d) = result.dt_delta {
        dict.set_item("dt_delta", d)?;
    }
    if let Some(a) = result.amrat_delta {
        dict.set_item("amrat_delta", a)?;
    }
    if !result.thrust_delta_m_per_s.is_empty() {
        // DECLARED-indexed, and an unsolved burn is null rather than a
        // zero vector; a zero would read as a fitted correction of
        // exactly zero. Shares one index space with the posterior
        // covariances and the dispositions below.
        let thrust: Vec<Option<Vec<f64>>> = result
            .thrust_delta_m_per_s
            .iter()
            .map(|d| d.map(|v| v.to_vec()))
            .collect();
        dict.set_item("thrust_delta_m_per_s", thrust)?;
    }
    if !result.thrust_correction_covariances.is_empty() {
        let cov: Vec<Option<Vec<f64>>> = result
            .thrust_correction_covariances
            .iter()
            .map(|m| m.map(|b| b.iter().flatten().copied().collect()))
            .collect();
        dict.set_item("thrust_correction_covariances", cov)?;
    }
    // The partition the fit actually ran, and the warnings it raised
    // about covariance it was given and did not use.
    let disp = PyDict::new(py);
    disp.set_item(
        "marsden",
        result
            .dispositions
            .marsden
            .iter()
            .map(|m| m.as_tag())
            .collect::<Vec<_>>(),
    )?;
    disp.set_item("dt", result.dispositions.dt.as_tag())?;
    disp.set_item("amrat", result.dispositions.amrat.as_tag())?;
    disp.set_item(
        "thrust",
        result
            .dispositions
            .thrust
            .iter()
            .map(|d| d.as_tag())
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("dispositions", disp)?;
    dict.set_item("orbit_dv_corrections", result.orbit_dv_corrections.clone())?;
    dict.set_item("warnings", result.warnings.clone())?;
    let typed = PyList::empty(py);
    for w in &result.od_warnings {
        typed.append(od_warning_to_pydict(py, w)?)?;
    }
    dict.set_item("od_warnings", typed)?;
    dict.set_item(
        "not_debiased_counts",
        not_debiased_counts_to_pylist(py, &result.not_debiased)?,
    )?;
    // The fit's record of how it decided. Absent where the engine formed
    // no judgement or the fit carries no nuisance parameter.
    if let Some(sig) = &result.non_grav_significance {
        dict.set_item(
            "non_grav_significance",
            non_grav_significance_to_pydict(py, sig)?,
        )?;
    }
    if let Some(sel) = &result.non_grav_selection {
        dict.set_item("non_grav_selection", non_grav_selection_to_pydict(py, sel)?)?;
    }
    if let Some(c) = &result.cr_area_to_mass {
        dict.set_item("cr_area_to_mass", c.value)?;
        dict.set_item("cr_area_to_mass_sigma", c.sigma)?;
    }
    dict.set_item("geodesic_decline_count", result.geodesic_declines.count)?;
    if let Some(last) = &result.geodesic_declines.last {
        dict.set_item(
            "geodesic_decline_last",
            geodesic_decline_to_pydict(py, last)?,
        )?;
    }
    dict.set_item(
        "rejection_schedule",
        rejection_schedule_to_pydict(py, &result.rejection_schedule)?,
    )?;
    dict.set_item("prior_outcome", result.prior_outcome.as_str())?;
    dict.set_item("rejection_enabled", result.rejection_enabled)?;
    dict.set_item(
        "rejection_kind",
        match result.rejection_kind {
            empyrean::DeliveredRejectionKind::Known(empyrean::RejectionKind::Adaptive) => {
                "adaptive".to_string()
            }
            empyrean::DeliveredRejectionKind::Known(empyrean::RejectionKind::CMC2003) => {
                "cmc2003".to_string()
            }
            empyrean::DeliveredRejectionKind::Known(empyrean::RejectionKind::Blunder) => {
                "blunder".to_string()
            }
            empyrean::DeliveredRejectionKind::Unknown(tag) => format!("unrecognized({tag})"),
        },
    )?;
    {
        let used = &result.weighting_used;
        let w = PyDict::new(py);
        w.set_item("table", used.table.name())?;
        w.set_item(
            "table_revision",
            match used.table {
                empyrean::WeightingTable::Empyrean { revision } => Some(revision),
                _ => None,
            },
        )?;
        w.set_item("sigma_policy", used.sigma_policy.name())?;
        match &used.nightly {
            Some(n) => {
                let nd = PyDict::new(py);
                nd.set_item("scheme", n.scheme.name())?;
                nd.set_item("scope", n.scope.name())?;
                nd.set_item("max_gap_days", n.max_gap_days)?;
                w.set_item("nightly", nd)?;
            }
            None => w.set_item("nightly", py.None())?,
        }
        dict.set_item("weighting_used", w)?;
    }
    if let Some(c) = &result.nuisance_covariance {
        dict.set_item("nuisance_covariance", nuisance_covariance_to_pydict(py, c)?)?;
    }
    let offsets = PyList::empty(py);
    for o in &result.tt_minus_ut1_offsets {
        offsets.append(tt_minus_ut1_offset_to_pydict(py, o)?)?;
    }
    dict.set_item("tt_minus_ut1_offsets", offsets)?;
    fit_path::add_fit_path(py, &dict, result)?;
    // Present (possibly empty) only where the engine looked for other
    // solutions; absent on a path that does not.
    if let Some(alternates) = &result.alternate_solutions {
        dict.set_item(
            "alternate_solutions",
            alternate_solutions_to_pylist(py, alternates)?,
        )?;
    }
    if let Some(f) = result.dv_frame {
        let fs = match f {
            empyrean::Frame::ICRF => "icrf",
            empyrean::Frame::EclipticJ2000 => "ecliptic_j2000",
            empyrean::Frame::ITRF93 => "itrf93",
        };
        dict.set_item("dv_frame", fs)?;
    }
    if let Some(p) = &result.photometry {
        dict.set_item("photometry", photometry_to_dict(py, p)?)?;
    }
    // Covariance-trust verdict: key omitted entirely when the call path
    // ran no trust gate (absence of a verdict is not trust).
    if let Some(trust) = &result.covariance_trust {
        let t = PyDict::new(py);
        match trust {
            empyrean::CovarianceTrust::Trusted => {
                t.set_item("verdict", "trusted")?;
            }
            empyrean::CovarianceTrust::EncounterIntervenes {
                event,
                solved_width,
                second_order_recoverable,
            } => {
                t.set_item("verdict", "encounter_intervenes")?;
                t.set_item("solved_width", *solved_width)?;
                t.set_item("second_order_recoverable", *second_order_recoverable)?;
                let e = PyDict::new(py);
                match event {
                    empyrean::TrustGateEvent::CloseApproach {
                        body,
                        epoch,
                        distance_au,
                    } => {
                        e.set_item("kind", "close_approach")?;
                        e.set_item("body", body)?;
                        e.set_item("epoch_mjd_tdb", epoch.mjd_tdb().map_err(to_pyerr)?)?;
                        e.set_item("distance_au", *distance_au)?;
                    }
                    empyrean::TrustGateEvent::HighNonlinearity {
                        epoch,
                        nonlinearity,
                        threshold,
                    } => {
                        e.set_item("kind", "high_nonlinearity")?;
                        e.set_item("epoch_mjd_tdb", epoch.mjd_tdb().map_err(to_pyerr)?)?;
                        e.set_item("nonlinearity", *nonlinearity)?;
                        e.set_item("threshold", *threshold)?;
                    }
                }
                t.set_item("event", e)?;
            }
            empyrean::CovarianceTrust::WeaklyDeterminedHighN { solved_width } => {
                t.set_item("verdict", "weakly_determined_high_n")?;
                t.set_item("solved_width", *solved_width)?;
            }
        }
        dict.set_item("covariance_trust", t)?;
    }
    // Stall delivery: key omitted entirely on the ordinary path, where
    // the solver met one of its own criteria and there is no stall to
    // describe.
    if let Some(sd) = &result.stall_delivery {
        let d = PyDict::new(py);
        d.set_item("underlying_stop", sd.underlying_stop.as_str())?;
        d.set_item("gn_qnorm", sd.gn_qnorm)?;
        d.set_item("convergence_tol", sd.convergence_tol)?;
        d.set_item("optical_reduced_chi2", sd.optical_reduced_chi2)?;
        dict.set_item("stall_delivery", d)?;
    }

    Ok(dict)
}

// ══════════════════════════════════════════════════════════
//  Module
// ══════════════════════════════════════════════════════════

#[pymodule]
fn _empyrean_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_initialize, m)?)?;
    m.add_function(wrap_pyfunction!(_download_data, m)?)?;
    m.add_function(wrap_pyfunction!(_default_data_dir, m)?)?;
    m.add_function(wrap_pyfunction!(_earth_orientation_kernel_coverage, m)?)?;
    m.add_function(wrap_pyfunction!(_version_string, m)?)?;
    m.add_function(wrap_pyfunction!(_versions, m)?)?;
    m.add_function(wrap_pyfunction!(_transform_coordinates, m)?)?;
    m.add_function(wrap_pyfunction!(_transform_orbits, m)?)?;
    m.add("PushError", m.py().get_type::<PushError>())?;
    m.add("AdesParseError", m.py().get_type::<AdesParseError>())?;
    m.add_function(wrap_pyfunction!(_query_sbdb, m)?)?;
    m.add_function(wrap_pyfunction!(_query_horizons, m)?)?;
    m.add_function(wrap_pyfunction!(_query_horizons_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(_query_observations, m)?)?;
    m.add_function(wrap_pyfunction!(_query_radar, m)?)?;
    m.add_function(wrap_pyfunction!(_default_epsilons, m)?)?;
    m.add_function(wrap_pyfunction!(_propagate, m)?)?;
    m.add_function(wrap_pyfunction!(_compute_impact_probabilities, m)?)?;
    m.add_function(wrap_pyfunction!(_compute_b_planes, m)?)?;
    m.add_function(wrap_pyfunction!(_get_observers, m)?)?;
    m.add_function(wrap_pyfunction!(_generate_ephemeris, m)?)?;
    m.add_function(wrap_pyfunction!(_get_states, m)?)?;
    m.add_function(wrap_pyfunction!(_read_ades, m)?)?;
    m.add_function(wrap_pyfunction!(_determine, m)?)?;
    m.add_function(wrap_pyfunction!(_evaluate_single, m)?)?;
    m.add_function(wrap_pyfunction!(_refine_single, m)?)?;
    m.add_function(wrap_pyfunction!(_evaluate_plan, m)?)?;
    m.add_function(wrap_pyfunction!(_compute_visibility, m)?)?;
    m.add_function(wrap_pyfunction!(_convert_epochs, m)?)?;
    m.add_function(wrap_pyfunction!(_iso_to_mjd, m)?)?;
    m.add_function(wrap_pyfunction!(_mjd_to_iso, m)?)?;
    m.add_function(wrap_pyfunction!(_split_gaussian, m)?)?;
    m.add_function(wrap_pyfunction!(_eigenvector_max_6x6, m)?)?;
    m.add_function(wrap_pyfunction!(_read_orbits_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(_read_orbits_json, m)?)?;
    m.add_function(wrap_pyfunction!(_read_orbits_csv, m)?)?;
    m.add_function(wrap_pyfunction!(_write_orbits_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(_write_orbits_json, m)?)?;
    m.add_function(wrap_pyfunction!(_write_orbits_csv, m)?)?;
    m.add_function(wrap_pyfunction!(_write_ephemeris_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(_write_ephemeris_json, m)?)?;
    m.add_function(wrap_pyfunction!(_write_ephemeris_csv, m)?)?;
    m.add_function(wrap_pyfunction!(_write_events_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(_encounter_enum_names, m)?)?;
    m.add_function(wrap_pyfunction!(_write_events_json, m)?)?;
    m.add_function(wrap_pyfunction!(_write_events_csv, m)?)?;
    m.add_function(wrap_pyfunction!(_write_residuals_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(_write_residuals_json, m)?)?;
    m.add_function(wrap_pyfunction!(_write_residuals_csv, m)?)?;
    m.add_class::<PySession>()?;
    m.add_class::<PyBuiltSystem>()?;
    Ok(())
}
