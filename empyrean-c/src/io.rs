//! C ABI exports for file I/O.
//!
//! Three formats × five data types:
//!
//! - **Orbits** (read + write): parquet, JSON, CSV.
//! - **Ephemeris** (write): parquet, JSON, CSV.
//! - **Events** (write): parquet, JSON, CSV.
//! - **Residuals** (write): parquet, JSON, CSV.
//! - **Fit summary** (write): parquet, JSON, CSV; one row per object a
//!   batch orbit determination attempted, delivered or failed.
//!
//! All readers populate a flat C-ABI struct or array; writers consume
//! the same types. Caller-allocated results (e.g. `EmpyreanOrbitBatch`
//! produced by a reader) must be released with the matching
//! `*_free()` helper. JSON / CSV use the schemas documented inline; the
//! parquet schemas are villeneuve-native (round-trips with the rest of
//! the empyrean ecosystem).
//!
//! # The covariance, by orbit format
//!
//! **Parquet and JSON both carry the full packed joint**, the whole
//! \\((6+P) \times (6+P)\\) covariance, state↔parameter and
//! parameter↔parameter cross terms included, so a fitted orbit round-trips
//! through either with the joint the fit computed rather than its diagonal
//! blocks. Parquet carries it in villeneuve's tagged `cov_*` columns; JSON
//! carries the same value in `OrbitRow`'s `cov_*` fields (the packed lower
//! triangle `cov_tri` plus the scalar tags), under the same names.
//!
//! **CSV carries the state 6×6 only**, the joint's leading block, and a
//! joint carrying solved-parameter axes is **refused by name** by the
//! engine's own CSV writer, pointing at parquet, rather than written short:
//! a file written short reads back as a block-diagonal joint, a tighter claim
//! than the caller held, with nothing in the round trip to signal it.
//!
//! A carrier holding continuous-thrust \\(\Delta v\\) terms is refused
//! wherever it is offered, because no orbit-file format can serialize the
//! thrust arcs those terms describe. Note the engine additionally has a
//! **JSONL** orbit format keyed by a widened `cov_dim`; that format is not
//! exposed through this ABI, and this crate's `JSON` is a different, flat
//! shape; do not describe this boundary in the engine's `cov_dim` terms.

use std::ffi::{CStr, CString, c_char};
use std::fs::File;
use std::panic::AssertUnwindSafe;
use std::path::Path;

use empyrean_core::convert::{
    coordinate_state_to_coordinates, coordinates_to_coordinate_state, frame_to_int, int_to_frame,
    int_to_representation, representation_to_int,
};
use empyrean_core::coordinates::AU;
use empyrean_core::nongrav::{GFunction, NonGravModel};
use empyrean_core::orbits::Orbits;
use empyrean_core::propagation::events::DynamicalEvent;
use serde::{Deserialize, Serialize};

use crate::ephemeris::EmpyreanEphemerisEntry;
use crate::od::EmpyreanObservationResult;
use crate::propagate::{EmpyreanEvent, EmpyreanOrbit};
use crate::time::EmpyreanTimeScale;
use crate::{CoordinateState, set_last_error};

mod orbit_record;

// ────────────────────────────────────────────────────────────────────
// Orbit batch type
// ────────────────────────────────────────────────────────────────────

/// A batch of orbits with their identifiers.
///
/// Returned by every `empyrean_orbits_read_*` and consumed by every
/// `empyrean_orbits_write_*`. `orbit_ids` and `object_ids` are parallel
/// to `orbits` (same length); each `object_ids[i]` may be null when the
/// underlying orbit had no object designation.
///
/// # Ownership of the packed-joint covariance
///
/// On a batch the library **hands you**, each orbit's
/// [`covariance`](EmpyreanOrbit::covariance) packed joint owns its `tri`
/// triangle, and [`empyrean_orbits_batch_free`] releases it with
/// everything else. That is the opposite of the same field on an
/// `EmpyreanOrbit` you **build**, where the triangle is caller-owned and
/// merely borrowed for the call, the identical asymmetry `orbit_id`
/// already has. A caller re-feeding a read orbit into a propagate/OD call
/// before freeing the batch may pass the joint straight through; one that
/// frees the batch first must copy the triangle.
///
/// Free with [`empyrean_orbits_batch_free`] when done.
#[repr(C)]
pub struct EmpyreanOrbitBatch {
    /// Heap-allocated array of `EmpyreanOrbit`. Null when `num_orbits == 0`.
    pub orbits: *mut EmpyreanOrbit,
    /// Heap-allocated array of orbit identifiers (null-terminated UTF-8).
    /// Each `orbit_ids[i]` is non-null when `i < num_orbits`.
    pub orbit_ids: *mut *mut c_char,
    /// Heap-allocated array of optional object identifiers
    /// (null-terminated UTF-8 or null pointer when absent).
    pub object_ids: *mut *mut c_char,
    /// Number of orbits in the batch.
    pub num_orbits: usize,
}

impl EmpyreanOrbitBatch {
    pub(crate) fn empty() -> Self {
        Self {
            orbits: std::ptr::null_mut(),
            orbit_ids: std::ptr::null_mut(),
            object_ids: std::ptr::null_mut(),
            num_orbits: 0,
        }
    }
}

/// Free a batch previously returned by an `empyrean_orbits_read_*`
/// function. Passing null is a no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_batch_free(batch: *mut EmpyreanOrbitBatch) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if batch.is_null() {
            return;
        }
        let b = unsafe { &mut *batch };
        let n = b.num_orbits;
        if !b.orbit_ids.is_null() && n > 0 {
            for i in 0..n {
                let p = unsafe { *b.orbit_ids.add(i) };
                if !p.is_null() {
                    drop(unsafe { CString::from_raw(p) });
                }
            }
            let layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
            unsafe { std::alloc::dealloc(b.orbit_ids as *mut u8, layout) };
        }
        if !b.object_ids.is_null() && n > 0 {
            for i in 0..n {
                let p = unsafe { *b.object_ids.add(i) };
                if !p.is_null() {
                    drop(unsafe { CString::from_raw(p) });
                }
            }
            let layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
            unsafe { std::alloc::dealloc(b.object_ids as *mut u8, layout) };
        }
        if !b.orbits.is_null() && n > 0 {
            // Each orbit's packed-joint triangle is library-owned on a
            // batch the library produced, so it is released here rather
            // than left to the caller. Freed before the orbit array
            // itself, since the triangle lives inside it.
            for i in 0..n {
                let o = unsafe { &mut *b.orbits.add(i) };
                unsafe { crate::joint::free_packed_joint(&mut o.covariance) };
            }
            let layout = std::alloc::Layout::array::<EmpyreanOrbit>(n).unwrap();
            unsafe { std::alloc::dealloc(b.orbits as *mut u8, layout) };
        }
        b.orbits = std::ptr::null_mut();
        b.orbit_ids = std::ptr::null_mut();
        b.object_ids = std::ptr::null_mut();
        b.num_orbits = 0;
    }));
}

// ────────────────────────────────────────────────────────────────────
// Internal Rust row types (used for serde + transit).
//
// Mirror of the EmpyreanOrbit / EmpyreanEvent / EmpyreanEphemerisEntry
// flat structs with serde derives, chosen as the row-level type for
// JSON serialization and for round-tripping through villeneuve's
// parquet I/O.
// ────────────────────────────────────────────────────────────────────

/// The schema version of the JSON orbit covariance block, mirroring the
/// parquet covariance wire's `cov_schema` column (villeneuve's
/// `COV_WIRE_SCHEMA`). Written on every joint-bearing row and refused by name
/// on read if a future version ever disagrees, never silently accepted.
const JSON_COV_SCHEMA: i32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OrbitRow {
    orbit_id: String,
    object_id: Option<String>,
    epoch_mjd_tdb: f64,
    elements: [f64; 6],
    representation: String,
    frame: String,
    origin: i32,
    // The removed flat 6×6 `covariance` field. Files written before 0.11.0
    // carried the state block here, as a `[[f64; 6]; 6]`; 0.11.0 carries the
    // full packed joint in the `cov_*` fields below and derives the state 6×6
    // from the joint's leading block. This slot stays only to DETECT such an
    // old file and refuse it by name on read (there is no migration shim); it
    // is never written (`skip_serializing`).
    #[serde(default, skip_serializing)]
    covariance: Option<serde_json::Value>,
    // ── The packed joint: one JSON representation of the orbit's whole
    //    (6+P)×(6+P) covariance, the same value parquet's `cov_*` columns
    //    carry, with the same names, for every width the joint can have.
    //    `cov_tri` is the packed lower triangle in parquet's order; the scalar
    //    tags ride beside it. Absent (every field `None`) when the orbit has
    //    no covariance. The flat 6×6 is the joint's leading block, derived on
    //    read, never stored twice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_schema: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_state_width: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_layout_present: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_layout_considered: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_layout_marginalized: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_tri: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_kind: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_quality: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_rank: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_null_axes: Option<u32>,
    // The minimum correlation-space eigenvalue is `NaN` (the ABI's
    // not-available sentinel) for a positive-(semi)definite joint; JSON carries
    // that absence as a missing field and restores it to `NaN` on read, rather
    // than writing a bare `NaN` serde renders as `null`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_min_eig_corr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_functional: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_provenance: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cov_asserted_source: Option<u8>,
    #[serde(default)]
    a1: f64,
    #[serde(default)]
    a2: f64,
    #[serde(default)]
    a3: f64,
    #[serde(default)]
    ng_alpha: f64,
    #[serde(default)]
    ng_r0: f64,
    #[serde(default)]
    ng_m: f64,
    #[serde(default)]
    ng_n: f64,
    #[serde(default)]
    ng_k: f64,
    /// The model values beside the force terms above: the non-grav delay, the
    /// photometry and its covariance, the SRP slot. Each is absent when the
    /// orbit carries none, and a file that predates them reads as none.
    #[serde(flatten)]
    model: ModelWire,
    /// The joint's expansion index in the engine's `cov_nonlin_*` /
    /// `cov_expansion_*` columns; all absent when the row carries none.
    #[serde(flatten)]
    index: crate::expansion_wire::IndexColumns,
}

/// The model values of an orbit row beyond the Marsden terms: the SBDB
/// non-grav delay, the photometric block with its optional covariance, and the
/// SRP slot, in parquet's column names. A value the orbit does not carry is
/// absent, never a zero, and reads back as not carried.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub(crate) struct ModelWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) non_grav_dt: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_system: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) h_mag: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) slope1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) slope2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) srp_amrat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) srp_cr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_cov_00: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_cov_10: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_cov_11: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_cov_20: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_cov_21: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phot_cov_22: Option<f64>,
}

impl ModelWire {
    /// The values an orbit carries.
    pub(crate) fn of(o: &EmpyreanOrbit) -> Self {
        let phot = o.phot_system >= 0;
        let cov = |on: bool, v: f64| on.then_some(v);
        let pc = o.has_phot_covariance != 0;
        Self {
            non_grav_dt: o.non_grav_dt.is_finite().then_some(o.non_grav_dt),
            phot_system: phot.then_some(o.phot_system),
            h_mag: (phot && o.h_mag.is_finite()).then_some(o.h_mag),
            slope1: cov(phot, o.slope1),
            slope2: cov(phot, o.slope2),
            srp_amrat: cov(o.has_srp != 0, o.srp_amrat),
            srp_cr: cov(o.has_srp != 0, o.srp_cr),
            phot_cov_00: cov(pc, o.phot_covariance[0][0]),
            phot_cov_10: cov(pc, o.phot_covariance[1][0]),
            phot_cov_11: cov(pc, o.phot_covariance[1][1]),
            phot_cov_20: cov(pc, o.phot_covariance[2][0]),
            phot_cov_21: cov(pc, o.phot_covariance[2][1]),
            phot_cov_22: cov(pc, o.phot_covariance[2][2]),
        }
    }

    /// Put the values onto an orbit that carries none yet.
    fn apply(&self, o: &mut EmpyreanOrbit) -> Result<(), String> {
        o.non_grav_dt = self.non_grav_dt.unwrap_or(f64::NAN);
        match self.phot_system {
            Some(sys) => {
                o.phot_system = sys;
                o.h_mag = self.h_mag.unwrap_or(f64::NAN);
                o.slope1 = self.slope1.unwrap_or(0.0);
                o.slope2 = self.slope2.unwrap_or(0.0);
            }
            None => {
                if self.h_mag.is_some() || self.slope1.is_some() || self.slope2.is_some() {
                    return Err(
                        "the orbit row carries photometry values without a phot_system".to_string(),
                    );
                }
            }
        }
        match (self.srp_amrat, self.srp_cr) {
            (Some(amrat), Some(cr)) => {
                o.has_srp = 1;
                o.srp_amrat = amrat;
                o.srp_cr = cr;
            }
            (None, None) => {}
            _ => {
                return Err(
                    "the orbit row carries one of srp_amrat and srp_cr without the other"
                        .to_string(),
                );
            }
        }
        let pc = [
            self.phot_cov_00,
            self.phot_cov_10,
            self.phot_cov_11,
            self.phot_cov_20,
            self.phot_cov_21,
            self.phot_cov_22,
        ];
        if pc.iter().all(Option::is_some) {
            let p = pc.map(|v| v.unwrap_or(0.0));
            o.has_phot_covariance = 1;
            o.phot_covariance = [[p[0], p[1], p[3]], [p[1], p[2], p[4]], [p[3], p[4], p[5]]];
        } else if pc.iter().any(Option::is_some) {
            return Err(
                "the orbit row carries part of the photometric covariance, not all six entries"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// The packed-joint fields of an [`OrbitRow`], in parquet's `cov_*` names. All
/// `None` is "no covariance"; every field `Some` is a present joint.
#[derive(Default)]
struct CovWire {
    schema: Option<i32>,
    state_width: Option<u8>,
    layout_present: Option<u32>,
    layout_considered: Option<u32>,
    layout_marginalized: Option<u32>,
    tri: Option<Vec<f64>>,
    kind: Option<u8>,
    quality: Option<u8>,
    rank: Option<u8>,
    null_axes: Option<u32>,
    min_eig_corr: Option<f64>,
    functional: Option<u8>,
    provenance: Option<u8>,
    asserted_source: Option<u8>,
}

/// The dense symmetric 6×6 state block read off a packed triangle's leading
/// 21 entries and mirrored across the diagonal. The caller guarantees
/// `tri.len() ≥ 21` (a present joint is width ≥ 6).
#[allow(clippy::needless_range_loop)]
fn state_block_from_tri(tri: &[f64]) -> [[f64; 6]; 6] {
    let mut m = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let v = tri[i * (i + 1) / 2 + j];
            m[i][j] = v;
            m[j][i] = v;
        }
    }
    m
}

/// Read a C [`EmpyreanPackedJoint`]'s fields into the JSON wire form: the
/// packed triangle (copied), the layout bitsets, and every tag read straight
/// off the joint. The leading state-block width is the joint width less its
/// present parameter axes (mirroring parquet's `cov_state_width`); the minimum
/// correlation-space eigenvalue rides only when finite (a PSD joint's NaN
/// sentinel is carried as the absent field, restored to NaN on read).
///
/// # Safety
///
/// `joint.tri` must be non-null and valid for `joint.tri_len` doubles.
unsafe fn cov_wire_from_c_joint(joint: &crate::joint::EmpyreanPackedJoint) -> CovWire {
    let tri = unsafe { std::slice::from_raw_parts(joint.tri, joint.tri_len) }.to_vec();
    CovWire {
        schema: Some(JSON_COV_SCHEMA),
        state_width: Some(
            joint
                .width
                .saturating_sub(joint.layout_present.count_ones() as u8),
        ),
        layout_present: Some(joint.layout_present),
        layout_considered: Some(joint.layout_considered),
        layout_marginalized: Some(joint.layout_marginalized),
        tri: Some(tri),
        kind: Some(joint.kind),
        quality: Some(joint.quality),
        rank: Some(joint.cov_rank),
        null_axes: Some(joint.cov_null_axes),
        min_eig_corr: joint
            .cov_min_eig_corr
            .is_finite()
            .then_some(joint.cov_min_eig_corr),
        functional: Some(joint.functional),
        provenance: Some(joint.provenance),
        asserted_source: Some(joint.asserted_source),
    }
}

/// Read the orbit's covariance as the JSON packed-joint wire fields.
///
/// The packed joint on [`EmpyreanOrbit::covariance`] is the one covariance
/// home: a present joint (width > 0) is serialized whole: its packed triangle
/// and every tag, the same value parquet carries.
///
/// An orbit with only the flat state 6×6 and no joint (a hand-built C orbit) is
/// converted through the SAME engine path the parquet / CSV writers use
/// ([`coordinate_state_to_coordinates`] → `state_uncertainty_from_flat`), so
/// its tags are identical across all three formats: an externally supplied
/// flat matrix is an ASSERTED moment from `AssertedSource::ExternalFile`, its
/// quality is the engine's definiteness check, and an asymmetric block is
/// refused BY NAME exactly as on a parquet / CSV write, not stamped a
/// fabricated `Derived` / positive-definite. An orbit with neither covariance
/// leaves every `cov_*` field absent.
fn cov_wire_from_orbit(orbit: &EmpyreanOrbit) -> Result<CovWire, String> {
    let joint = &orbit.covariance;
    if joint.width > 0 && !joint.tri.is_null() {
        let mut wire = unsafe { cov_wire_from_c_joint(joint) };
        // A joint's quality is output-only: the file states what the
        // triangle it holds says, not the tag a caller put on the struct, so
        // a file never contradicts its own matrix.
        let derived = crate::joint::stated_quality(joint).map_err(|e| e.to_string())?;
        let (quality, rank, null_axes) = crate::joint::quality_tags(&derived);
        wire.quality = Some(quality);
        wire.rank = (quality == 1).then_some(rank);
        wire.null_axes = (quality == 1).then_some(null_axes);
        wire.min_eig_corr = match derived {
            empyrean_core::propagation::Quality::Indefinite { min_eig_corr }
            | empyrean_core::propagation::Quality::Repaired { min_eig_corr } => Some(min_eig_corr),
            _ => None,
        };
        return Ok(wire);
    }
    if orbit.state.has_covariance == 0 {
        return Ok(CovWire::default());
    }
    // Flat-only: route the state 6×6 through the engine conversion the
    // parquet / CSV writers use, so provenance (Asserted / ExternalFile),
    // quality and the by-name asymmetry refusal are byte-for-byte identical
    // across the three orbit formats. The resulting joint is marshaled back to
    // the ABI's degree basis, read into the wire form, and its library-owned
    // triangle freed.
    let state = orbit.state.to_empyrean();
    let (_coords, state_cov) =
        coordinate_state_to_coordinates(&state).map_err(|e| format!("orbit covariance: {e}"))?;
    match state_cov {
        Some(unc) => {
            let mut c = crate::joint::orbit_uncertainty_to_c(&unc);
            let wire = unsafe { cov_wire_from_c_joint(&c) };
            unsafe { crate::joint::free_packed_joint(&mut c) };
            Ok(wire)
        }
        // `has_covariance != 0` but the engine produced no uncertainty: the
        // state carried no representable covariance, so carry none rather than
        // fabricate one.
        None => Ok(CovWire::default()),
    }
}

fn orbit_to_row(
    orbit: &EmpyreanOrbit,
    orbit_id: &str,
    object_id: Option<&str>,
) -> Result<OrbitRow, String> {
    let cov = cov_wire_from_orbit(orbit)?;
    Ok(OrbitRow {
        orbit_id: orbit_id.to_string(),
        object_id: object_id.map(str::to_string),
        epoch_mjd_tdb: orbit.state.epoch_mjd_tdb,
        elements: orbit.state.elements,
        representation: rep_int_to_str(orbit.state.representation)?.to_string(),
        frame: frame_int_to_str(orbit.state.frame)?.to_string(),
        origin: orbit.state.origin,
        covariance: None,
        cov_schema: cov.schema,
        cov_state_width: cov.state_width,
        cov_layout_present: cov.layout_present,
        cov_layout_considered: cov.layout_considered,
        cov_layout_marginalized: cov.layout_marginalized,
        cov_tri: cov.tri,
        cov_kind: cov.kind,
        cov_quality: cov.quality,
        cov_rank: cov.rank,
        cov_null_axes: cov.null_axes,
        cov_min_eig_corr: cov.min_eig_corr,
        cov_functional: cov.functional,
        cov_provenance: cov.provenance,
        cov_asserted_source: cov.asserted_source,
        a1: orbit.a1,
        a2: orbit.a2,
        a3: orbit.a3,
        ng_alpha: orbit.ng_alpha,
        ng_r0: orbit.ng_r0,
        ng_m: orbit.ng_m,
        ng_n: orbit.ng_n,
        ng_k: orbit.ng_k,
        model: ModelWire::of(orbit),
        index: if orbit.covariance.width > 0 {
            crate::expansion_wire::IndexColumns::encode(&orbit.covariance.expansion_index)
                .map_err(|e| format!("orbit {orbit_id}: {e}"))?
        } else {
            crate::expansion_wire::IndexColumns::default()
        },
    })
}

/// Reconstruct the orbit's covariance from an [`OrbitRow`]'s packed-joint
/// fields: the library-owned [`EmpyreanPackedJoint`], its derived flat 6×6
/// state block, and the `has_covariance` flag.
///
/// A row carrying the removed flat `covariance` field (a file written before
/// 0.11.0, when the row held the state block alone) is refused BY NAME; there
/// is no migration shim. A present joint (`cov_tri` set) is restored verbatim:
/// the triangle is copied into a library-owned buffer (released with the
/// batch), the tags are the bytes the file carried (never re-derived), and the
/// flat 6×6 is the joint's leading block. A row with no covariance yields the
/// absent joint and no flat block. A declared width that disagrees with the
/// triangle length, or an unknown schema version, is refused by name rather
/// than zero-filled.
#[allow(clippy::type_complexity)]
fn joint_from_row(
    row: &OrbitRow,
) -> Result<(crate::joint::EmpyreanPackedJoint, [[f64; 6]; 6], u8), String> {
    if row.covariance.is_some() {
        return Err(
            "the JSON orbit file carries the removed flat 6×6 `covariance` field; \
             0.11.0 carries the full packed joint as `cov_tri` plus its `cov_*` tags \
             and derives the state 6×6 from the joint's leading block. Re-export the \
             file from parquet or re-run the fit, there is no migration shim for the \
             old flat shape."
                .to_string(),
        );
    }
    let Some(tri) = row.cov_tri.as_ref() else {
        // No joint and (guarded above) no flat field: the orbit has no
        // covariance of any kind.
        return Ok((crate::joint::empty_packed_joint(), [[0.0; 6]; 6], 0));
    };
    if let Some(schema) = row.cov_schema
        && schema != JSON_COV_SCHEMA
    {
        return Err(format!(
            "the JSON orbit covariance declares cov_schema {schema}, which this build \
             does not read (it writes and reads cov_schema {JSON_COV_SCHEMA})"
        ));
    }
    let present = row.cov_layout_present.unwrap_or(0);
    let state_width = row.cov_state_width.unwrap_or(6) as usize;
    let width = state_width + present.count_ones() as usize;
    let expected = width * (width + 1) / 2;
    if width < 6 || tri.len() != expected {
        return Err(format!(
            "the JSON orbit covariance declares a width-{width} joint (state_width \
             {state_width} + {} present axes), which needs a {expected}-entry lower \
             triangle, but `cov_tri` carries {}",
            present.count_ones(),
            tri.len(),
        ));
    }
    // The leading 6×6 is the joint's state block, the flat view, derived, not
    // a second stored covariance.
    let flat = state_block_from_tri(tri);
    let joint = crate::joint::packed_joint_from_json_wire(
        present,
        row.cov_layout_considered.unwrap_or(0),
        row.cov_layout_marginalized.unwrap_or(0),
        width as u8,
        tri.clone(),
        row.cov_kind
            .unwrap_or(crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR),
        row.cov_quality
            .unwrap_or(crate::joint::wire_tags::EMPYREAN_JOINT_QUALITY_POSITIVE_DEFINITE),
        row.cov_rank.unwrap_or(0),
        row.cov_null_axes.unwrap_or(0),
        row.cov_min_eig_corr.unwrap_or(f64::NAN),
        row.cov_functional
            .unwrap_or(crate::joint::wire_tags::EMPYREAN_JOINT_FUNCTIONAL_STATE),
        row.cov_provenance
            .unwrap_or(crate::joint::wire_tags::EMPYREAN_JOINT_PROVENANCE_DERIVED),
        row.cov_asserted_source
            .unwrap_or(crate::joint::wire_tags::EMPYREAN_JOINT_ASSERTED_SOURCE_NONE),
    );
    // A stored definiteness tag the row's own triangle contradicts is
    // refused by name, the rule the engine's parquet and CSV readers meet in
    // `refuse_retagged_rows`: one rule for every orbit file format. A row
    // that states no tag claims nothing and reads as what its triangle is.
    let derived = crate::joint::derived_quality_tags(&joint).map_err(|e| e.to_string())?;
    let mut joint = joint;
    match row.cov_quality {
        Some(stored) => {
            let stored = (
                stored,
                row.cov_rank.unwrap_or(0),
                row.cov_null_axes.unwrap_or(0),
            );
            if !crate::joint::quality_tags_agree(stored, derived) {
                unsafe { crate::joint::free_packed_joint(&mut joint) };
                return Err(quality_mismatch_text(&row.orbit_id, stored, derived));
            }
        }
        None => {
            joint.quality = derived.0;
            joint.cov_rank = derived.1;
            joint.cov_null_axes = derived.2;
        }
    }
    Ok((joint, flat, 1))
}

/// The text of a refused stored-quality tag: the orbit, the tag the file
/// carries and the definiteness its own triangle has.
fn quality_mismatch_text(orbit_id: &str, stored: (u8, u8, u32), derived: (u8, u8, u32)) -> String {
    let name = |t: (u8, u8, u32)| match t.0 {
        0 => "positive definite".to_string(),
        1 => format!("positive semidefinite (rank {}, null axes {:#b})", t.1, t.2),
        2 => "indefinite".to_string(),
        3 => "repaired".to_string(),
        other => format!("unknown tag {other}"),
    };
    format!(
        "orbit {orbit_id}: the stored covariance quality is {}, but the definiteness re-derived \
         from the row's own triangle is {}; QualityMismatch: the file is corrupt or foreign and \
         is refused, not re-tagged",
        name(stored),
        name(derived)
    )
}

/// Refuse an engine-read orbit file whose stored covariance quality tag
/// disagreed with the definiteness re-derived from a row's own triangle. The
/// engine reads such a row and hands the disagreement back as a read warning;
/// no channel above the file readers can carry a warning back, so the
/// disagreement is a refusal, naming the orbit. A CSV row that carries a
/// triangle wider than the state states its tags for that whole joint, which
/// the engine's block-only reader cannot judge: those rows
/// (`whole_joint_rows`) are judged against their own triangle by
/// [`apply_csv_full_joint`].
fn refuse_retagged_rows(orbits: &Orbits<AU>, whole_joint_rows: &[usize]) -> Result<(), String> {
    use empyrean_core::io::ReadWarning;
    for w in orbits.read_warnings() {
        match w {
            ReadWarning::QualityRetagged { row, .. } if whole_joint_rows.contains(row) => {}
            ReadWarning::QualityRetagged {
                row,
                stored,
                derived,
                ..
            } => {
                let id = orbits.orbit_ids().get(*row).map_or("?", String::as_str);
                let tags = crate::joint::quality_tags;
                return Err(quality_mismatch_text(id, tags(stored), tags(derived)));
            }
            other => return Err(format!("the orbit file reader reports: {other}")),
        }
    }
    Ok(())
}

fn row_to_orbit(row: &OrbitRow) -> Result<(EmpyreanOrbit, String, Option<String>), String> {
    let representation = rep_str_to_int(&row.representation)?;
    let frame = frame_str_to_int(&row.frame)?;
    // The packed joint is the one covariance home; the flat 6×6 is its derived
    // leading block. An old-shape flat `covariance` field is refused here.
    let (mut covariance, flat_covariance, has_covariance) = joint_from_row(row)?;
    // The row's own expansion index; a row that carries none (an older file,
    // or an orbit built without one) reads as not applicable, never as an
    // index formed with the value zero.
    if covariance.width > 0 {
        covariance.expansion_index = row
            .index
            .decode()
            .map_err(|e| format!("orbit {}: {e}", row.orbit_id))?;
    } else if !row.index.is_empty() {
        return Err(format!(
            "orbit {}: the row carries an expansion index but no covariance",
            row.orbit_id
        ));
    }
    let state = CoordinateState {
        epoch_mjd_tdb: row.epoch_mjd_tdb,
        elements: row.elements,
        covariance: flat_covariance,
        has_covariance,
        representation,
        frame,
        origin: row.origin,
    };
    // The IO path returns the row's orbit_id / object_id in the tuple
    // alongside the EmpyreanOrbit; the caller binds them via
    // EmpyreanOrbitBatch's parallel arrays. The orbit struct's own
    // orbit_id / object_id pointers stay null here; they're for the
    // direct-call path (propagate, generate_ephemeris) where the caller
    // owns the CString storage.
    let mut orbit = EmpyreanOrbit {
        state,
        orbit_id: std::ptr::null(),
        object_id: std::ptr::null(),
        a1: row.a1,
        a2: row.a2,
        a3: row.a3,
        ng_alpha: row.ng_alpha,
        ng_r0: row.ng_r0,
        ng_m: row.ng_m,
        ng_n: row.ng_n,
        ng_k: row.ng_k,
        // OrbitRow JSON/parquet schema does not carry the SBDB
        // non-grav DT yet; round-trip restores NaN (no delay) until
        // villeneuve::io::orbit_row gets a `non_grav_dt` field.
        non_grav_dt: f64::NAN,
        // OrbitRow JSON/parquet schema does not carry photometry yet;
        // round-tripped orbits come back without it.
        phot_system: -1,
        h_mag: f64::NAN,
        slope1: 0.0,
        slope2: 0.0,
        // OrbitRow JSON/parquet schema does not carry continuous-thrust
        // arcs; round-tripped orbits come back gravity/non-grav only. The
        // side arrays are caller-owned on input, so the read path leaves
        // them null/0.
        thrust_arcs: std::ptr::null(),
        n_thrust_arcs: 0,
        dv_corrections: std::ptr::null(),
        n_dv_corrections: 0,
        dv_frame: crate::propagate::EMPYREAN_THRUST_FRAME_UNSET,
        // OrbitRow JSON/parquet schema does not carry the SRP slot yet (same
        // documented limitation as DT / thrust / photometry above); round-trip
        // restores no SRP. Tracked for a unified lossless-orbit-file follow-up.
        has_srp: 0,
        srp_amrat: 0.0,
        srp_cr: 0.0,
        // The orbit's full covariance as one packed joint, reconstructed
        // from the row's `cov_*` fields (`joint_from_row`), library-owned and
        // released with the batch. 0.11.0 carries the whole joint in JSON, so
        // a round-tripped orbit comes back with the joint it was written with,
        // not an absent one; the flat `state.covariance` above is its derived
        // leading block.
        covariance,
        // This crate's own flat JSON row shape carries no photometry at
        // all (see `phot_system` above), so there is no covariance to
        // carry either. The engine's own parquet / CSV formats DO carry
        // both, and reach the batch through `orbits_to_batch`.
        has_phot_covariance: 0,
        phot_covariance: [[0.0; 3]; 3],
    };
    row.model
        .apply(&mut orbit)
        .map_err(|e| format!("orbit {}: {e}", row.orbit_id))?;
    Ok((orbit, row.orbit_id.clone(), row.object_id.clone()))
}

fn rep_int_to_str(val: i32) -> Result<&'static str, String> {
    match val {
        0 => Ok("cartesian"),
        1 => Ok("keplerian"),
        2 => Ok("cometary"),
        3 => Ok("spherical"),
        // A representation code outside the table is refused: writing it
        // as Cartesian would mislabel the six elements.
        other => Err(format!("unknown representation code {other}")),
    }
}

fn rep_str_to_int(s: &str) -> Result<i32, String> {
    match s.to_ascii_lowercase().as_str() {
        "cartesian" => Ok(0),
        "keplerian" => Ok(1),
        "cometary" => Ok(2),
        "spherical" => Ok(3),
        other => Err(format!("unknown representation: {other}")),
    }
}

fn frame_int_to_str(val: i32) -> Result<&'static str, String> {
    match val {
        0 => Ok("icrf"),
        1 => Ok("ecliptic_j2000"),
        // A frame code outside the table is refused: writing it as ICRF
        // would silently relabel the orbit's frame.
        other => Err(format!("unknown frame code {other}")),
    }
}

fn frame_str_to_int(s: &str) -> Result<i32, String> {
    match s.to_ascii_lowercase().as_str() {
        "icrf" => Ok(0),
        "ecliptic_j2000" | "eclipticj2000" | "ecliptic" => Ok(1),
        other => Err(format!("unknown frame: {other}")),
    }
}

// ────────────────────────────────────────────────────────────────────
// Helpers: assemble batches from row collections / rich types
// ────────────────────────────────────────────────────────────────────

fn rows_to_batch(rows: Vec<OrbitRow>) -> Result<EmpyreanOrbitBatch, String> {
    let n = rows.len();
    if n == 0 {
        return Ok(EmpyreanOrbitBatch::empty());
    }
    let orbits_layout = std::alloc::Layout::array::<EmpyreanOrbit>(n).unwrap();
    let ids_layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
    let orbits_ptr = unsafe { std::alloc::alloc(orbits_layout) } as *mut EmpyreanOrbit;
    let orbit_ids_ptr = unsafe { std::alloc::alloc(ids_layout) } as *mut *mut c_char;
    let object_ids_ptr = unsafe { std::alloc::alloc(ids_layout) } as *mut *mut c_char;
    if orbits_ptr.is_null() || orbit_ids_ptr.is_null() || object_ids_ptr.is_null() {
        return Err("allocation failed for orbit batch".into());
    }
    // Each row now reconstructs a library-owned packed-joint triangle, so a
    // failure partway through the batch has live allocations (triangles + id
    // CStrings) to release. `written` is what the unwind walks; returning
    // straight out would leak every joint and string already marshaled plus
    // the three arrays.
    let mut written = 0usize;
    for row in rows.iter() {
        match row_to_orbit(row) {
            Ok((orbit, orbit_id, object_id)) => unsafe {
                orbits_ptr.add(written).write(orbit);
                let id_c = CString::new(orbit_id.as_bytes()).unwrap_or_default();
                orbit_ids_ptr.add(written).write(id_c.into_raw());
                let obj_c = match object_id {
                    Some(s) => CString::new(s.as_bytes()).unwrap_or_default().into_raw(),
                    None => std::ptr::null_mut(),
                };
                object_ids_ptr.add(written).write(obj_c);
                written += 1;
            },
            Err(e) => {
                unsafe {
                    free_partial_batch(
                        orbits_ptr,
                        orbit_ids_ptr,
                        object_ids_ptr,
                        written,
                        orbits_layout,
                        ids_layout,
                    );
                }
                return Err(e);
            }
        }
    }
    Ok(EmpyreanOrbitBatch {
        orbits: orbits_ptr,
        orbit_ids: orbit_ids_ptr,
        object_ids: object_ids_ptr,
        num_orbits: n,
    })
}

fn batch_to_rows(batch: &EmpyreanOrbitBatch) -> Result<Vec<OrbitRow>, String> {
    if batch.num_orbits == 0 {
        return Ok(Vec::new());
    }
    if batch.orbits.is_null() || batch.orbit_ids.is_null() {
        return Err("null pointer in orbit batch".into());
    }
    let mut rows = Vec::with_capacity(batch.num_orbits);
    for i in 0..batch.num_orbits {
        let orbit = unsafe { &*batch.orbits.add(i) };
        // 0.11.0: this format carries the FULL packed joint at every width,
        // the same value parquet stores (`cov_tri` plus the `cov_*` tags), so
        // a joint carrying solved-parameter axes is no longer refused here.
        // `orbit_to_row` serializes the whole joint; a width wider than the
        // state is written, not dropped short. (CSV still refuses a wider
        // joint by name, through the engine's own writer.)
        let id_ptr = unsafe { *batch.orbit_ids.add(i) };
        if id_ptr.is_null() {
            return Err(format!("null orbit_id at index {i}"));
        }
        let orbit_id = unsafe { CStr::from_ptr(id_ptr) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in orbit_id[{i}]: {e}"))?;
        let object_id = if !batch.object_ids.is_null() {
            let obj_ptr = unsafe { *batch.object_ids.add(i) };
            if obj_ptr.is_null() {
                None
            } else {
                Some(
                    unsafe { CStr::from_ptr(obj_ptr) }
                        .to_str()
                        .map_err(|e| format!("invalid UTF-8 in object_id[{i}]: {e}"))?
                        .to_string(),
                )
            }
        } else {
            None
        };
        rows.push(orbit_to_row(orbit, orbit_id, object_id.as_deref())?);
    }
    Ok(rows)
}

/// Convert an [`EmpyreanOrbitBatch`] into a villeneuve `Orbits<AU>`,
/// preserving non-grav parameters and non-Cartesian representations.
pub(crate) fn batch_to_orbits(
    batch: &EmpyreanOrbitBatch,
) -> Result<Orbits<AU>, crate::joint::AbiError> {
    let mut out: Orbits<AU> = Orbits::empty();
    for i in 0..batch.num_orbits {
        let orbit = unsafe { &*batch.orbits.add(i) };
        let id_ptr = unsafe { *batch.orbit_ids.add(i) };
        let orbit_id = unsafe { CStr::from_ptr(id_ptr) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in orbit_id[{i}]: {e}"))?
            .to_string();
        let object_id = if !batch.object_ids.is_null() {
            let p = unsafe { *batch.object_ids.add(i) };
            if p.is_null() {
                None
            } else {
                Some(
                    unsafe { CStr::from_ptr(p) }
                        .to_str()
                        .map_err(|e| format!("invalid UTF-8 in object_id[{i}]: {e}"))?
                        .to_string(),
                )
            }
        } else {
            None
        };
        let state = orbit.state.to_empyrean();
        let (coords, state_cov) =
            coordinate_state_to_coordinates(&state).map_err(|e| format!("orbit {i}: {e}"))?;
        // The write direction is the fifth site that turns a C-ABI orbit
        // into an engine `Orbits`, and it lost the covariance in exactly
        // the same way the four reader paths did. It gets the same
        // treatment: the joint is attached, and the writers then decide
        // what they can represent; parquet carries the carrier, the
        // engine's CSV writer refuses a wider-than-state joint by name, and a
        // thrust-bearing carrier is refused wherever it is offered, because no
        // orbit format can serialize a thrust arc to hang it on. (The JSON
        // path does not come through here at all: it is this crate's own flat
        // row shape, and `batch_to_rows` serializes the full joint directly,
        // parquet and JSON are the two formats that carry it whole.) Refusing
        // at the writer is the point: a carrier dropped here would be written
        // short and read back as a block-diagonal joint.
        crate::joint::push_orbit_with_joint(&mut out, orbit_id, coords, state_cov, orbit)
            .map_err(|e| e.prefixed(&format!("orbit {i}")))?;
        // The wire builder stamps the untransported index, an index formed with
        // the value zero, on every joint it builds. A file records the row's
        // own: the index the orbit carries, or, for one that carries none, the
        // named reason that nothing was propagated, never "within bound".
        if let Some(built) = out.uncertainty(i).cloned() {
            let index = crate::joint::c_to_expansion_index(&orbit.covariance.expansion_index)
                .map_err(|e| e.prefixed(&format!("orbit {i}")))?
                .unwrap_or(empyrean_core::propagation::ExpansionIndex::NoCurvaturePropagated);
            let stamped = crate::joint::with_expansion_index(built, index)
                .map_err(|e| e.prefixed(&format!("orbit {i}")))?;
            out.set_uncertainty(i, Some(stamped));
        }
        out.set_object_id(i, object_id);
        if let Some(params) = crate::propagate::empyrean_orbit_non_grav_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            out.set_non_grav_params(i, Some(params));
        }
        // Photometry, including its optional 3×3 covariance. Every other
        // marshal into an engine `Orbits` sets this; this one never did,
        // so `empyrean_orbits_write_parquet` / `_write_csv` wrote NULL
        // photometry for a caller-supplied batch while the CSV writer's
        // own doc claimed to carry it.
        if let Some(ph) = crate::propagate::empyrean_orbit_photometric_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            out.set_photometric_params(i, Some(ph));
        }
        if let Some(tp) = crate::propagate::empyrean_orbit_thrust_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            out.set_thrust_params(i, Some(tp));
        }
        if let Some(srp) = crate::propagate::empyrean_orbit_srp_params(orbit)
            .map_err(|e| format!("orbit {i}: {e}"))?
        {
            out.set_srp_params(i, Some(srp));
        }
    }
    Ok(out)
}

/// Check every packed joint of a batch that is about to be written as a
/// RECORD of a delivered result: every structural refusal the push boundary
/// makes (layout, triangle length, width, epoch, state-block disagreement,
/// unknown or retired discriminant) is made here, by name and by code, and a
/// live non-linear kind is accepted. The validation product is dropped; no
/// file is written from it, so no kind is ever relabelled.
pub(crate) fn validate_batch_joints(
    batch: &EmpyreanOrbitBatch,
) -> Result<(), crate::joint::AbiError> {
    let mut scratch: Orbits<AU> = Orbits::empty();
    for i in 0..batch.num_orbits {
        let orbit = unsafe { &*batch.orbits.add(i) };
        if orbit.covariance.width == 0 {
            continue;
        }
        let state = orbit.state.to_empyrean();
        let (coords, state_cov) =
            coordinate_state_to_coordinates(&state).map_err(|e| format!("orbit {i}: {e}"))?;
        crate::joint::push_orbit_with_joint_for(
            crate::joint::JointUse::Record,
            &mut scratch,
            format!("orbit {i}"),
            coords,
            state_cov,
            orbit,
        )
        .map_err(|e| e.prefixed(&format!("orbit {i}")))?;
    }
    Ok(())
}

/// Release a partially-built batch: the carrier arrays and identifier
/// strings of the first `written` rows, then the three arrays.
///
/// The batch's own free function cannot be used here because the batch
/// struct does not exist yet; the rows are still loose in raw arrays,
/// and only the first `written` of them are initialized. Freeing the
/// arrays alone would leak everything they point at.
///
/// # Safety
///
/// The three pointers must be the allocations described by the two
/// layouts, with exactly `written` initialized rows.
unsafe fn free_partial_batch(
    orbits_ptr: *mut EmpyreanOrbit,
    orbit_ids_ptr: *mut *mut c_char,
    object_ids_ptr: *mut *mut c_char,
    written: usize,
    orbits_layout: std::alloc::Layout,
    ids_layout: std::alloc::Layout,
) {
    for k in 0..written {
        unsafe {
            let o = &mut *orbits_ptr.add(k);
            crate::joint::free_packed_joint(&mut o.covariance);
            let id = *orbit_ids_ptr.add(k);
            if !id.is_null() {
                drop(CString::from_raw(id));
            }
            let obj = *object_ids_ptr.add(k);
            if !obj.is_null() {
                drop(CString::from_raw(obj));
            }
        }
    }
    unsafe {
        std::alloc::dealloc(orbits_ptr as *mut u8, orbits_layout);
        std::alloc::dealloc(orbit_ids_ptr as *mut u8, ids_layout);
        std::alloc::dealloc(object_ids_ptr as *mut u8, ids_layout);
    }
}

/// The batch an orbit PARQUET read hands back.
///
/// The engine's parquet carries the expansion index in its verdict columns and
/// decodes it, so a joint read here reports the index the file stored: a value
/// with its kind, or the named reason none was formed.
pub(crate) fn orbits_read_from_parquet(orbits: &Orbits<AU>) -> Result<EmpyreanOrbitBatch, String> {
    orbits_to_batch(orbits)
}

/// The columns this crate appends to the engine's CSV rows to carry each
/// row's expansion index (the engine's CSV has none).
const CSV_INDEX_COLUMNS: [&str; 5] = [
    "cov_nonlin_kind",
    "cov_nonlin_a",
    "cov_nonlin_b",
    "cov_expansion_verdict",
    "cov_expansion_bound",
];

/// The batch an orbit CSV read hands back.
///
/// The engine's CSV rows carry the covariance's triangle and tags but no
/// expansion index: the engine builds the read joint with a default index,
/// which the marshal would publish as an index formed with the value zero, a
/// claim that the stored covariance is perfectly linear that nothing in the
/// file supports. A joint read here reports the index the file's appended
/// `cov_expansion_*` columns state, and not applicable where the file has none
/// (a file written without them).
pub(crate) fn orbits_read_from_csv(
    orbits: &Orbits<AU>,
    path: &Path,
) -> Result<EmpyreanOrbitBatch, String> {
    let batch = orbits_to_batch(orbits)?;
    if batch.orbits.is_null() {
        return Ok(batch);
    }
    let rows = unsafe { std::slice::from_raw_parts_mut(batch.orbits, batch.num_orbits) };
    for row in rows.iter_mut() {
        row.covariance.expansion_index = crate::joint::EmpyreanExpansionIndex::NOT_APPLICABLE;
    }
    apply_csv_full_joint(rows, orbits.orbit_ids(), path)?;
    if let Some(cols) = read_csv_index_columns(path)? {
        if cols.len() != rows.len() {
            return Err(format!(
                "the CSV carries {} expansion-index rows for {} orbits",
                cols.len(),
                rows.len()
            ));
        }
        for (i, (row, c)) in rows.iter_mut().zip(cols).enumerate() {
            if row.covariance.width > 0 {
                row.covariance.expansion_index =
                    c.decode().map_err(|e| format!("orbit {i}: {e}"))?;
            } else if !c.is_empty() {
                return Err(format!(
                    "orbit {i}: the CSV row carries an expansion index but no covariance"
                ));
            }
        }
    }
    Ok(batch)
}

/// The expansion-index columns of an engine-written CSV, one entry per row, or
/// `None` where the file has no such columns.
fn read_csv_index_columns(
    path: &Path,
) -> Result<Option<Vec<crate::expansion_wire::IndexColumns>>, String> {
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let headers: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .iter()
        .map(str::to_string)
        .collect();
    let at: Vec<Option<usize>> = CSV_INDEX_COLUMNS
        .iter()
        .map(|n| headers.iter().position(|h| h == n))
        .collect();
    if at.iter().all(Option::is_none) {
        return Ok(None);
    }
    if at.iter().any(Option::is_none) {
        return Err(
            "the CSV carries part of the expansion-index columns, not all five".to_string(),
        );
    }
    let at: Vec<usize> = at.into_iter().flatten().collect();
    let num = |name: &str, text: &str| -> Result<Option<f64>, String> {
        if text.is_empty() {
            Ok(None)
        } else {
            text.parse::<f64>()
                .map(Some)
                .map_err(|_| format!("csv column {name:?} holds {text:?}, which is not a number"))
        }
    };
    let small = |name: &str, text: &str| -> Result<Option<u8>, String> {
        if text.is_empty() {
            Ok(None)
        } else {
            text.parse::<u8>()
                .map(Some)
                .map_err(|_| format!("csv column {name:?} holds {text:?}, which is not a code"))
        }
    };
    let mut out = Vec::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        let cell = |k: usize| rec.get(at[k]).unwrap_or("");
        out.push(crate::expansion_wire::IndexColumns {
            kind: small(CSV_INDEX_COLUMNS[0], cell(0))?,
            a: num(CSV_INDEX_COLUMNS[1], cell(1))?,
            b: num(CSV_INDEX_COLUMNS[2], cell(2))?,
            verdict: small(CSV_INDEX_COLUMNS[3], cell(3))?,
            bound: num(CSV_INDEX_COLUMNS[4], cell(4))?,
        });
    }
    Ok(Some(out))
}

/// The CSV columns that carry the whole packed joint beside the engine's
/// 6x6 state block: the triangle, text, `;`-separated, every entry at the
/// shortest decimal that reads back to the same bits, and the three layout
/// bitsets that say which solved-parameter axes follow the state. The other
/// tags (kind, quality, rank, axes, functional, provenance) are the engine's
/// own columns.
const CSV_JOINT_COLUMNS: [&str; 4] = [
    "cov_tri",
    "cov_layout_present",
    "cov_layout_considered",
    "cov_layout_marginalized",
];

/// A copy of the batch's orbits whose every joint is cut to its leading state
/// block (the 21 first entries of the packed triangle, no solved axes): what
/// the engine's CSV row can hold. The tags stay the joint's own. The copy
/// borrows the triangles and strings of the batch, and owns nothing to free.
fn state_block_orbits(batch: &EmpyreanOrbitBatch) -> Vec<EmpyreanOrbit> {
    if batch.orbits.is_null() {
        return Vec::new();
    }
    let mut copy: Vec<EmpyreanOrbit> = (0..batch.num_orbits)
        .map(|i| unsafe { std::ptr::read(batch.orbits.add(i)) })
        .collect();
    for o in copy.iter_mut() {
        if o.covariance.width > 6 {
            o.covariance.width = 6;
            o.covariance.layout_present = 0;
            o.covariance.layout_considered = 0;
            o.covariance.layout_marginalized = 0;
            o.covariance.tri_len = 21;
        }
    }
    copy
}

/// Append the whole-joint columns to a CSV the engine just wrote, one value
/// per orbit in the batch's order (empty where an orbit has no covariance).
/// The file is rewritten beside itself and moved into place.
fn append_csv_full_joint(path: &Path, batch: &EmpyreanOrbitBatch) -> Result<(), String> {
    let mut cells: Vec<[String; 4]> = Vec::with_capacity(batch.num_orbits);
    for i in 0..batch.num_orbits {
        let o = unsafe { &*batch.orbits.add(i) };
        let j = &o.covariance;
        cells.push(if j.width > 0 && !j.tri.is_null() {
            let tri = unsafe { std::slice::from_raw_parts(j.tri, j.tri_len) };
            [
                tri.iter()
                    .map(|v| format!("{v:e}"))
                    .collect::<Vec<_>>()
                    .join(";"),
                j.layout_present.to_string(),
                j.layout_considered.to_string(),
                j.layout_marginalized.to_string(),
            ]
        } else {
            Default::default()
        });
    }
    let tmp = path.with_extension("csv.part");
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let mut wtr = csv::Writer::from_path(&tmp).map_err(|e| format!("csv create: {e}"))?;
    let mut header: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .iter()
        .map(str::to_string)
        .collect();
    // The engine wrote its quality columns from the state block it was given;
    // for a joint wider than the state they would state the block's
    // definiteness beside a triangle that has another, so those rows get the
    // whole joint's own tags.
    let at = |name: &str| header.iter().position(|h| h == name);
    let quality_at = [
        at("cov_quality"),
        at("cov_rank"),
        at("cov_null_axes"),
        at("cov_min_eig_corr"),
    ];
    header.extend(CSV_JOINT_COLUMNS.iter().map(|n| n.to_string()));
    wtr.write_record(&header)
        .map_err(|e| format!("csv write: {e}"))?;
    let mut n = 0usize;
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        let c = cells.get(n).ok_or_else(|| {
            "the engine's CSV has more rows than the batch has orbits".to_string()
        })?;
        let mut fields: Vec<String> = rec.iter().map(str::to_string).collect();
        let j = unsafe { &(*batch.orbits.add(n)).covariance };
        if j.width > 6 && !j.tri.is_null() {
            let [Some(q), Some(r), Some(a), Some(m)] = quality_at else {
                return Err(
                    "the engine's CSV has no cov_quality, cov_rank, cov_null_axes and \
                     cov_min_eig_corr columns to carry the whole joint's definiteness"
                        .to_string(),
                );
            };
            let derived = crate::joint::stated_quality(j).map_err(|e| e.to_string())?;
            let (quality, rank, null_axes) = crate::joint::quality_tags(&derived);
            let psd = quality == 1;
            fields[q] = quality.to_string();
            fields[r] = if psd { rank.to_string() } else { String::new() };
            fields[a] = if psd {
                null_axes.to_string()
            } else {
                String::new()
            };
            fields[m] = match derived {
                empyrean_core::propagation::Quality::Indefinite { min_eig_corr }
                | empyrean_core::propagation::Quality::Repaired { min_eig_corr } => {
                    min_eig_corr.to_string()
                }
                _ => String::new(),
            };
        }
        fields.extend(c.iter().cloned());
        wtr.write_record(&fields)
            .map_err(|e| format!("csv write: {e}"))?;
        n += 1;
    }
    if n != cells.len() {
        return Err(format!(
            "the engine's CSV has {n} rows for {} orbits",
            cells.len()
        ));
    }
    wtr.flush().map_err(|e| format!("csv flush: {e}"))?;
    drop(wtr);
    std::fs::rename(&tmp, path).map_err(|e| format!("csv replace: {e}"))
}

/// The rows of a CSV whose `cov_tri` holds a triangle wider than the state's
/// 21 entries: the rows that state their quality tags for a whole joint.
fn csv_whole_joint_rows(path: &Path) -> Result<Vec<usize>, String> {
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let at = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .iter()
        .position(|h| h == CSV_JOINT_COLUMNS[0]);
    let Some(at) = at else {
        return Ok(Vec::new());
    };
    let mut rows = Vec::new();
    for (i, rec) in rdr.records().enumerate() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        if rec.get(at).unwrap_or("").split(';').count() > 21 {
            rows.push(i);
        }
    }
    Ok(rows)
}

/// Give each row read from a CSV the whole joint its `cov_tri` column holds.
///
/// The engine read the 6x6 state block from its own columns; where the file
/// also carries the whole triangle, the triangle replaces that joint's, bit
/// for bit, with the layout the file states, and its leading state block must
/// agree with the block the engine read (the 6x6 columns are what a human
/// edits, so a file whose two disagree is refused by name rather than read as
/// either). A file without the columns is an earlier file and reads as it
/// always did.
fn apply_csv_full_joint(
    rows: &mut [EmpyreanOrbit],
    ids: &[String],
    path: &Path,
) -> Result<(), String> {
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let headers: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .iter()
        .map(str::to_string)
        .collect();
    let at: Vec<Option<usize>> = CSV_JOINT_COLUMNS
        .iter()
        .map(|n| headers.iter().position(|h| h == n))
        .collect();
    if at.iter().all(Option::is_none) {
        return Ok(());
    }
    if at.iter().any(Option::is_none) {
        return Err(format!(
            "the CSV carries part of the whole-covariance columns {CSV_JOINT_COLUMNS:?}, not all four"
        ));
    }
    let at: Vec<usize> = at.into_iter().flatten().collect();
    let tag_at: Vec<Option<usize>> = [
        "cov_quality",
        "cov_rank",
        "cov_null_axes",
        "cov_min_eig_corr",
    ]
    .iter()
    .map(|n| headers.iter().position(|h| h == n))
    .collect();
    let mut n = 0usize;
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        let i = n;
        n += 1;
        let Some(row) = rows.get_mut(i) else {
            return Err("the CSV has more rows than the engine read".to_string());
        };
        let cell = |k: usize| rec.get(at[k]).unwrap_or("");
        // An empty `cov_tri` states the covariance by the 6x6 columns alone: an
        // orbit whose covariance was declared on its coordinates and carries no
        // packed joint, or a row whose triangle was deleted by hand.
        if cell(0).is_empty() {
            continue;
        }
        if row.covariance.width == 0 {
            return Err(format!(
                "orbit {i}: the CSV row has a `cov_tri` but no covariance in its 6x6 columns"
            ));
        }
        let tri: Vec<f64> = cell(0)
            .split(';')
            .map(|t| {
                t.parse::<f64>()
                    .map_err(|_| format!("orbit {i}: `cov_tri` holds {t:?}, which is not a number"))
            })
            .collect::<Result<_, _>>()?;
        let mut mask = [0u32; 3];
        for (k, m) in mask.iter_mut().enumerate() {
            *m = cell(k + 1).parse::<u32>().map_err(|_| {
                format!(
                    "orbit {i}: column {:?} holds {:?}, which is not a layout bitset",
                    CSV_JOINT_COLUMNS[k + 1],
                    cell(k + 1)
                )
            })?;
        }
        let width = 6 + mask[0].count_ones() as usize;
        if tri.len() != width * (width + 1) / 2 {
            return Err(format!(
                "orbit {i}: `cov_tri` holds {} entries but a width-{width} joint (the state \
                 and {} solved axes) has {}",
                tri.len(),
                mask[0].count_ones(),
                width * (width + 1) / 2
            ));
        }
        let read =
            unsafe { std::slice::from_raw_parts(row.covariance.tri, row.covariance.tri_len) };
        for (k, (a, b)) in tri.iter().zip(read.iter()).take(21).enumerate() {
            let scale = a.abs().max(b.abs());
            if (a - b).abs() > 1e-9 * scale + 1e-300 {
                return Err(format!(
                    "orbit {i}: the 6x6 covariance columns and `cov_tri` disagree at \
                     triangle entry {k} ({b:e} against {a:e}); edit both, or delete `cov_tri` \
                     and its three layout columns to state the covariance by the 6x6 columns alone"
                ));
            }
        }
        unsafe { crate::joint::free_packed_joint(&mut row.covariance) };
        let boxed: Box<[f64]> = tri.into_boxed_slice();
        row.covariance.tri_len = boxed.len();
        row.covariance.tri = Box::into_raw(boxed) as *const f64;
        row.covariance.width = width as u8;
        row.covariance.layout_present = mask[0];
        row.covariance.layout_considered = mask[1];
        row.covariance.layout_marginalized = mask[2];
        if width > 6 {
            // The tags the file states for the whole joint, judged against
            // its own triangle as every orbit file's are: a contradiction is
            // refused, and a row that states none reads as what it is.
            let derived =
                crate::joint::derived_quality_tags(&row.covariance).map_err(|e| e.to_string())?;
            let tag = |k: usize| tag_at[k].and_then(|c| rec.get(c)).filter(|v| !v.is_empty());
            let id = ids.get(i).map_or("?", String::as_str);
            let number = |k: usize, v: &str| {
                v.parse::<u32>().map_err(|_| {
                    format!(
                        "orbit {id}: the CSV column holds {v:?}, which is not a quality tag ({k})"
                    )
                })
            };
            match tag(0) {
                Some(q) => {
                    let stored = (
                        number(0, q)? as u8,
                        tag(1).map_or(Ok(0), |v| number(1, v))? as u8,
                        tag(2).map_or(Ok(0), |v| number(2, v))?,
                    );
                    if !crate::joint::quality_tags_agree(stored, derived) {
                        return Err(quality_mismatch_text(id, stored, derived));
                    }
                    row.covariance.quality = stored.0;
                    row.covariance.cov_rank = stored.1;
                    row.covariance.cov_null_axes = stored.2;
                    if let Some(v) = tag(3) {
                        row.covariance.cov_min_eig_corr = v.parse::<f64>().map_err(|_| {
                            format!("orbit {id}: cov_min_eig_corr holds {v:?}, not a number")
                        })?;
                    }
                }
                None => {
                    row.covariance.quality = derived.0;
                    row.covariance.cov_rank = derived.1;
                    row.covariance.cov_null_axes = derived.2;
                }
            }
        }
    }
    if n != rows.len() {
        return Err(format!(
            "the CSV has {n} rows, the engine read {}",
            rows.len()
        ));
    }
    Ok(())
}

/// Append the expansion-index columns to a CSV the engine just wrote, one value
/// per orbit in the batch's order. The engine's CSV cannot hold the index; the
/// file is rewritten whole beside itself and moved into place, so a failure
/// leaves the engine's file as it was.
fn append_csv_index_columns(path: &Path, batch: &EmpyreanOrbitBatch) -> Result<(), String> {
    let mut cols = Vec::with_capacity(batch.num_orbits);
    for i in 0..batch.num_orbits {
        let o = unsafe { &*batch.orbits.add(i) };
        cols.push(if o.covariance.width > 0 {
            crate::expansion_wire::IndexColumns::encode(&o.covariance.expansion_index)
                .map_err(|e| format!("orbit {i}: {e}"))?
        } else {
            crate::expansion_wire::IndexColumns::default()
        });
    }
    let tmp = path.with_extension("csv.part");
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let mut wtr = csv::Writer::from_path(&tmp).map_err(|e| format!("csv create: {e}"))?;
    let mut header: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .iter()
        .map(str::to_string)
        .collect();
    header.extend(CSV_INDEX_COLUMNS.iter().map(|n| n.to_string()));
    wtr.write_record(&header)
        .map_err(|e| format!("csv write: {e}"))?;
    let mut n = 0usize;
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        let c = cols.get(n).ok_or_else(|| {
            "the engine's CSV has more rows than the batch has orbits".to_string()
        })?;
        let f = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
        let u = |v: Option<u8>| v.map(|x| x.to_string()).unwrap_or_default();
        let mut fields: Vec<String> = rec.iter().map(str::to_string).collect();
        fields.extend([u(c.kind), f(c.a), f(c.b), u(c.verdict), f(c.bound)]);
        wtr.write_record(&fields)
            .map_err(|e| format!("csv write: {e}"))?;
        n += 1;
    }
    if n != cols.len() {
        return Err(format!(
            "the engine's CSV has {n} rows for {} orbits",
            cols.len()
        ));
    }
    wtr.flush().map_err(|e| format!("csv flush: {e}"))?;
    drop(wtr);
    std::fs::rename(&tmp, path).map_err(|e| format!("csv replace: {e}"))
}

/// Convert a villeneuve `Orbits<AU>` into an [`EmpyreanOrbitBatch`].
pub(crate) fn orbits_to_batch(orbits: &Orbits<AU>) -> Result<EmpyreanOrbitBatch, String> {
    let n = orbits.len();
    if n == 0 {
        return Ok(EmpyreanOrbitBatch::empty());
    }
    let orbits_layout = std::alloc::Layout::array::<EmpyreanOrbit>(n).unwrap();
    let ids_layout = std::alloc::Layout::array::<*mut c_char>(n).unwrap();
    let orbits_ptr = unsafe { std::alloc::alloc(orbits_layout) } as *mut EmpyreanOrbit;
    let orbit_ids_ptr = unsafe { std::alloc::alloc(ids_layout) } as *mut *mut c_char;
    let object_ids_ptr = unsafe { std::alloc::alloc(ids_layout) } as *mut *mut c_char;
    if orbits_ptr.is_null() || orbit_ids_ptr.is_null() || object_ids_ptr.is_null() {
        return Err("allocation failed for orbit batch".into());
    }
    // Rows are written one at a time and each may own two heap arrays,
    // so every failure past the first write has live allocations to
    // release. `written` is what the unwind below walks; returning
    // straight out of the loop would leak every carrier already
    // marshaled plus the three arrays.
    let mut written = 0usize;
    let build = |i: usize| -> Result<(EmpyreanOrbit, *mut c_char, *mut c_char), String> {
        // Read the stored coordinate (engine radian basis) and convert its
        // angular elements to the ABI's degree basis. The orbit's full
        // uncertainty is ONE packed joint read off the orbit; the flat
        // `CoordinateState.covariance` is DERIVED from that joint's state
        // block below, never a second stored covariance.
        let coord_ref = orbits
            .coordinates()
            .get(i)
            .ok_or_else(|| format!("orbit {i}: index out of range reading the coordinate"))?;
        let coord = (*coord_ref).into_angular::<empyrean_core::coordinates::Degrees>();
        let uncertainty = orbits.uncertainty(i);
        // Fallible since the engine stopped panicking on an origin with
        // no NAIF id (an MPC site code). Surface it; a fabricated
        // sentinel written into a Parquet/JSON/CSV orbit file would read
        // back as a different body. The flat 6×6 is the joint's state
        // block scaled to degrees when the orbit carries a joint, absent
        // otherwise.
        let cs = coordinates_to_coordinate_state(&coord, uncertainty)
            .map_err(|e| format!("orbit {i}: {e}"))?;
        // The full solved-parameter joint, the single covariance home,
        // marshaled from the orbit's `OrbitUncertainty` (a library-owned
        // triangle, released by `empyrean_orbits_batch_free`), or the
        // absent joint when the orbit carries none.
        let covariance = match uncertainty {
            Some(u) => crate::joint::orbit_uncertainty_to_c(u),
            None => crate::joint::empty_packed_joint(),
        };
        let mut orbit = EmpyreanOrbit {
            state: CoordinateState::from_empyrean(&cs),
            // Same as the read path: per-orbit id pointers stay null in
            // the IO context; the orbit_id / object_id strings live in
            // the parallel `orbit_ids` / `object_ids` arrays of the
            // batch instead.
            orbit_id: std::ptr::null(),
            object_id: std::ptr::null(),
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            ng_alpha: 0.0,
            ng_r0: 0.0,
            ng_m: 0.0,
            ng_n: 0.0,
            ng_k: 0.0,
            non_grav_dt: f64::NAN,
            // Absent defaults; back-filled from the villeneuve orbit
            // below when it carries photometry. An orbit with none keeps
            // `phot_system = -1` and ephemeris generation downstream
            // emits `mag = NaN`.
            phot_system: -1,
            h_mag: f64::NAN,
            slope1: 0.0,
            slope2: 0.0,
            // Thrust arcs are a caller-owned input side array; the
            // orbits→batch output path emits null/0 (the burn-prior
            // covariance rides the packed joint's thrust axes).
            thrust_arcs: std::ptr::null(),
            n_thrust_arcs: 0,
            dv_corrections: std::ptr::null(),
            n_dv_corrections: 0,
            dv_frame: crate::propagate::EMPYREAN_THRUST_FRAME_UNSET,
            // SRP slot carried from the villeneuve orbit below (parity with
            // non-grav / photometry), when present.
            has_srp: 0,
            srp_amrat: 0.0,
            srp_cr: 0.0,
            // The single covariance home: the whole (6+P)-wide joint.
            // Library-owned on this direction (see the batch's own docs)
            // and released by `empyrean_orbits_batch_free`.
            covariance,
            // Carried from the villeneuve orbit below when present. Every
            // engine-side producer of a photometric covariance (the
            // post-OD photometry fit, the SBDB `phys_par` ingest, and
            // the orbit-file readers) reaches the C ABI through this
            // one function, so dropping it here would strip the H/G
            // uncertainty from all three at once.
            has_phot_covariance: 0,
            phot_covariance: [[0.0; 3]; 3],
        };
        if let Some(ph) = orbits.photometric_params(i) {
            orbit.h_mag = ph.h();
            orbit.phot_system = match ph.phase_function {
                empyrean_core::photometry::PhaseFunction::HG => 0,
                empyrean_core::photometry::PhaseFunction::HG1G2 => 1,
                empyrean_core::photometry::PhaseFunction::HG12 => 2,
            };
            orbit.slope1 = ph.p2;
            orbit.slope2 = ph.p3;
            if let Some(cov) = ph.covariance {
                orbit.has_phot_covariance = 1;
                orbit.phot_covariance = cov;
            }
        }
        if let Some(ng) = orbits.non_grav_params(i) {
            orbit.a1 = ng.a1;
            orbit.a2 = ng.a2;
            orbit.a3 = ng.a3;
            orbit.non_grav_dt = ng.dt.unwrap_or(f64::NAN);
            // The non-grav prior covariance and the DT prior variance ride
            // the packed joint's Marsden / DT axes now, not scalar fields,
            // there is nothing to copy here beyond the model values.
            // NonGravModel is Marsden-only in v1.20.0; irrefutable.
            let NonGravModel::MarsdenSekanina(g) = &ng.model;
            orbit.ng_alpha = g.alpha;
            orbit.ng_r0 = g.r0;
            orbit.ng_m = g.m;
            orbit.ng_n = g.n;
            orbit.ng_k = g.k;
        }
        if let Some(srp) = orbits.srp_params(i) {
            orbit.has_srp = 1;
            orbit.srp_amrat = srp.amrat;
            orbit.srp_cr = srp.cr;
            // The AMRAT prior variance rides the packed joint's AMRAT axis.
        }
        let id_c =
            CString::new(orbits.orbit_ids()[i].as_str()).unwrap_or_else(|_| CString::default());
        let obj_ptr = match orbits.object_ids()[i].as_ref() {
            Some(s) => CString::new(s.as_str())
                .unwrap_or_else(|_| CString::default())
                .into_raw(),
            None => std::ptr::null_mut(),
        };
        Ok((orbit, id_c.into_raw(), obj_ptr))
    };
    for i in 0..n {
        match build(i) {
            Ok((orbit, id_ptr, obj_ptr)) => unsafe {
                orbits_ptr.add(i).write(orbit);
                orbit_ids_ptr.add(i).write(id_ptr);
                object_ids_ptr.add(i).write(obj_ptr);
                written += 1;
            },
            Err(e) => {
                unsafe {
                    free_partial_batch(
                        orbits_ptr,
                        orbit_ids_ptr,
                        object_ids_ptr,
                        written,
                        orbits_layout,
                        ids_layout,
                    );
                }
                return Err(e);
            }
        }
    }
    Ok(EmpyreanOrbitBatch {
        orbits: orbits_ptr,
        orbit_ids: orbit_ids_ptr,
        object_ids: object_ids_ptr,
        num_orbits: n,
    })
}

// ────────────────────────────────────────────────────────────────────
// Orbit I/O: parquet
// ────────────────────────────────────────────────────────────────────

/// Read an orbits parquet file. Caller frees the result with
/// [`empyrean_orbits_batch_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_read_parquet(
    path: *const c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    file_op(path, out, |p, o| {
        if orbit_record::parquet_is_record(p)? {
            *o = orbit_record::read_parquet(p)?;
            return Ok(());
        }
        // The `_with_non_grav` reader, for the same reason the CSV path
        // uses it: the plain reader attaches the `ExtendedCovariance` to
        // every `cov_dim = 9` row but leaves `NonGravParams` unset, so
        // the file's own A1/A2/A3 are dropped AND the Marsden 3×3 the
        // border needs is never back-filled. The row's own g(r)
        // exponents win; the model passed here is only the fallback for
        // a row that carried none, and an all-zero exponent set IS the
        // inverse-square asteroid default.
        let orbits: Orbits<AU> = empyrean_core::io::parquet::read_orbits_with_non_grav(
            p,
            NonGravModel::MarsdenSekanina(GFunction::inverse_square()),
        )
        .map_err(|e| format!("parquet read failed: {e:?}"))?;
        refuse_retagged_rows(&orbits, &[])?;
        *o = orbits_read_from_parquet(&orbits)?;
        Ok(())
    })
}

/// Write an orbit batch to a parquet file.
///
/// A batch holding a joint whose kind is not linear is written as an orbit
/// record (see [`empyrean_orbits_write_csv`]); the file carries a metadata key
/// that [`empyrean_orbits_read_parquet`] reads it back by.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_write_parquet(
    path: *const c_char,
    batch: *const EmpyreanOrbitBatch,
) -> i32 {
    file_in_op(path, batch, |p, b| {
        if orbit_record::batch_needs_record(b) {
            return orbit_record::write_parquet(p, b);
        }
        let orbits = batch_to_orbits(b)?;
        empyrean_core::io::parquet::write_orbits(p, &orbits)
            .map_err(|e| crate::joint::AbiError::from(format!("parquet write failed: {e:?}")))
    })
}

// ────────────────────────────────────────────────────────────────────
// Orbit I/O: JSON
// ────────────────────────────────────────────────────────────────────

/// Read an orbits JSON file (array of orbit-row objects). Caller frees
/// with [`empyrean_orbits_batch_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_read_json(
    path: *const c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    file_op(path, out, |p, o| {
        let f = File::open(p).map_err(|e| format!("open: {e}"))?;
        let rows: Vec<OrbitRow> =
            serde_json::from_reader(f).map_err(|e| format!("json parse: {e}"))?;
        *o = rows_to_batch(rows)?;
        Ok(())
    })
}

/// Write an orbit batch to JSON.
///
/// This is **not** the engine's orbit schema; it is this crate's own
/// flat row shape (`OrbitRow`). It carries the state, the full packed
/// joint covariance, and the Marsden coefficients with their g(r)
/// exponents.
///
/// 0.11.0: the covariance is the **full packed joint** at every width,
/// the same value parquet stores, in the same `cov_*` field names (the
/// packed lower triangle `cov_tri` plus the scalar tags). A joint carrying
/// solved-parameter axes is written, not refused; the flat 6×6 is the
/// joint's leading block, derived on read, never stored twice. (CSV still
/// refuses a wider-than-state joint by name; see
/// [`empyrean_orbits_write_csv`].)
///
/// The row carries what the parquet row carries of the orbit: the state, the
/// whole joint, the Marsden coefficients with their g(r) exponents, the non-grav
/// delay, the SRP slot, the photometric block with its covariance, and the
/// joint's expansion index in the engine's `cov_nonlin_*` / `cov_expansion_*`
/// columns. A value the orbit does not carry is absent from the row and reads
/// back as not carried; a file written before any of these fields reads as an
/// orbit that carries none. The non-grav model's name is not written: the
/// exponents are its definition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_write_json(
    path: *const c_char,
    batch: *const EmpyreanOrbitBatch,
) -> i32 {
    file_in_op(path, batch, |p, b| {
        validate_batch_joints(b)?;
        let rows = batch_to_rows(b)?;
        let f = File::create(p).map_err(|e| format!("create: {e}"))?;
        serde_json::to_writer_pretty(f, &rows)
            .map_err(|e| crate::joint::AbiError::from(format!("json write: {e}")))
    })
}

// ────────────────────────────────────────────────────────────────────
// Orbit I/O: CSV
// ────────────────────────────────────────────────────────────────────

/// Read an orbits CSV file.
///
/// Uses the engine's own CSV reader, so the file is the same schema the
/// parquet path round-trips, covariance included. The
/// `_with_non_grav` reader is the one used: the plain reader drops the
/// Marsden A1/A2/A3 block, and an orbit that loses its non-gravitational
/// parameters on a round trip is silently a different orbit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_read_csv(
    path: *const c_char,
    out: *mut EmpyreanOrbitBatch,
) -> i32 {
    file_op(path, out, |p, o| {
        if orbit_record::csv_is_record(p)? {
            *o = orbit_record::read_csv(p)?;
            return Ok(());
        }
        // The row's own g(r) exponents win; the model passed here is only
        // the fallback for a row that carried none, and an all-zero
        // exponent set IS the inverse-square asteroid default.
        let orbits: Orbits<AU> = empyrean_core::io::read_orbits_csv_with_non_grav(
            p,
            NonGravModel::MarsdenSekanina(GFunction::inverse_square()),
        )
        .map_err(|e| format!("csv read failed: {e:?}"))?;
        refuse_retagged_rows(&orbits, &csv_whole_joint_rows(p)?)?;
        *o = orbits_read_from_csv(&orbits, p)?;
        Ok(())
    })
}

/// The text of a failed CSV orbit write.
///
/// A covariance that carries solved parameters beyond the state has no
/// columns in the CSV orbit file, so the write is refused; the text says
/// which orbit, why, and which files hold it, in words a caller on any
/// channel can act on. Every other failure keeps its engine form.
pub(crate) fn csv_write_error_text(e: &empyrean_core::io::IoError) -> String {
    match e {
        empyrean_core::io::IoError::ParameterCovarianceNotWritable { orbit_id } => format!(
            "ParameterCovarianceNotWritable: orbit {orbit_id} carries a covariance wider than \
             the state (solved parameters and their cross terms with the state), and a CSV \
             orbit file has columns only for the 6x6 state covariance; writing it would drop \
             those terms silently, so the write is refused. Parquet and JSON hold the whole \
             covariance: write one of those"
        ),
        other => format!("csv write failed: {other:?}"),
    }
}

/// Write an orbit batch to CSV.
///
/// Routed through the engine's writer, the same orbit batch the
/// parquet path writes, so CSV carries the full column set (state,
/// covariance as the packed joint, non-grav including `dt`, photometry,
/// SRP) rather than a flattened projection of it. A batch whose joint is
/// wider than the state-only row schema can express is refused by name
/// before the file is created rather than written short.
///
/// A batch holding a joint whose kind is not linear (a propagated second
/// order, sigma-point, Monte Carlo or mixture result) is written as an orbit
/// record instead: the state, the model values and the whole packed joint
/// with its kind, width, axes and every tag, read back with the same bits by
/// [`empyrean_orbits_read_csv`]. Using such a joint as an input prior is
/// refused by the engine, by name, where it is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_orbits_write_csv(
    path: *const c_char,
    batch: *const EmpyreanOrbitBatch,
) -> i32 {
    file_in_op(path, batch, |p, b| {
        // A batch holding a non-linear joint is a record of a delivered
        // result: the engine's csv rows cannot hold it, so it is written as
        // an orbit record (see `orbit_record`). Everything else keeps the
        // engine writer.
        if orbit_record::batch_needs_record(b) {
            return orbit_record::write_csv(p, b);
        }
        // The engine's rows hold the state block; a joint that carries
        // solved parameters is handed to it as that block alone, and the
        // whole packed triangle goes into the `cov_tri` column beside it.
        // Every joint is checked whole, as the other writers check it, before
        // it is cut to the block the engine's row can hold.
        validate_batch_joints(b)?;
        let mut state_only = state_block_orbits(b);
        let view = EmpyreanOrbitBatch {
            orbits: if state_only.is_empty() {
                b.orbits
            } else {
                state_only.as_mut_ptr()
            },
            orbit_ids: b.orbit_ids,
            object_ids: b.object_ids,
            num_orbits: b.num_orbits,
        };
        let orbits = batch_to_orbits(&view)?;
        empyrean_core::io::write_orbits_csv(p, &orbits)
            .map_err(|e| crate::joint::AbiError::from(csv_write_error_text(&e)))?;
        append_csv_index_columns(p, b).map_err(crate::joint::AbiError::from)?;
        append_csv_full_joint(p, b).map_err(crate::joint::AbiError::from)
    })
}

// ────────────────────────────────────────────────────────────────────
// Ephemeris I/O: write only (parquet/JSON/CSV)
// ────────────────────────────────────────────────────────────────────

#[derive(Debug, Serialize, Deserialize)]
struct EphemerisRow {
    orbit_id: String,
    obs_code: String,
    epoch_mjd_tdb: f64,
    ra_deg: f64,
    dec_deg: f64,
    rho_au: f64,
    vrho_au_day: f64,
    vra_deg_day: f64,
    vdec_deg_day: f64,
    light_time_days: f64,
    phase_angle_deg: f64,
    elongation_deg: f64,
    heliocentric_distance_au: f64,
    mag: f64,
    mag_sigma: f64,
    // Topocentric / sky-motion angles: present on EmpyreanEphemerisEntry
    // (the wrapper fills them) but previously omitted by every file writer.
    zenith_angle_deg: f64,
    azimuth_deg: f64,
    hour_angle_deg: f64,
    lunar_elongation_deg: f64,
    position_angle_deg: f64,
    sky_rate_deg_day: f64,
    // The row's covariance-kind wire code, mirroring the events writer's
    // `resolved_kind`: `kind_code(e.cov_kind)`: `-1` for the `0xFF` sentinel,
    // else the `EMPYREAN_COVARIANCE_KIND_*` value (a no-covariance row carries
    // `Linear`, so this is a real kind, never the sentinel, in practice).
    // Appended last so the file schemas grow append-only. The packed joint is
    // NOT carried in the files (the propagation file writers carry none
    // either), so the bare 6×6 angular columns stay the covariance a file row
    // holds.
    cov_kind: i32,
    // The engine's pre-retention Gaussian-mixture accounting for the row's
    // covariance, appended after `cov_kind` (so the schema still grows only at
    // the tail). Absent on every non-mixture row: each count is the `-1`
    // "not carried" sentinel and `mix_weight_delivered` is NaN, never a
    // fabricated `0`. The engine's i64 counts narrow to i32 here (component
    // counts are small), mirroring `cov_kind`'s Int32 file column.
    mix_n_components_total: i32,
    mix_weight_delivered: f64,
    mix_n_failed: i32,
    mix_n_unresolved: i32,
    mix_n_curvature_refused: i32,
    mix_n_sky_linearization_refused: i32,
    // Appended after the mixture tallies, so the schema still grows only at
    // the tail. The object the row belongs to, null where its orbit carried no
    // object id, so the rows of a batch join to the same keys the propagated
    // states and the fit summary carry.
    object_id: Option<String>,
    // The row's sky covariance: the lower triangle of the 6x6 over
    // (rho au, RA deg, Dec deg, vrho au/day, vRA deg/day, vDec deg/day), row
    // by row (`sky_cov_<i><j>`, i >= j), the moment `cov_kind` names. Null on
    // a row whose orbit carried no covariance, never a block of zeros.
    sky_cov_00: Option<f64>,
    sky_cov_10: Option<f64>,
    sky_cov_11: Option<f64>,
    sky_cov_20: Option<f64>,
    sky_cov_21: Option<f64>,
    sky_cov_22: Option<f64>,
    sky_cov_30: Option<f64>,
    sky_cov_31: Option<f64>,
    sky_cov_32: Option<f64>,
    sky_cov_33: Option<f64>,
    sky_cov_40: Option<f64>,
    sky_cov_41: Option<f64>,
    sky_cov_42: Option<f64>,
    sky_cov_43: Option<f64>,
    sky_cov_44: Option<f64>,
    sky_cov_50: Option<f64>,
    sky_cov_51: Option<f64>,
    sky_cov_52: Option<f64>,
    sky_cov_53: Option<f64>,
    sky_cov_54: Option<f64>,
    sky_cov_55: Option<f64>,
    // The sky joint's expansion index, the way the Python `ExpansionIndex`
    // states it; null where the row carries none.
    expansion_verdict: Option<String>,
    expansion_kind: Option<String>,
    expansion_first: Option<f64>,
    expansion_second: Option<f64>,
}

/// JSON has no infinity: `serde_json` writes one as `null`, which reads back
/// as an absent value. A row that holds an infinity is refused by name here,
/// naming its orbit, its position and its column; parquet and CSV hold the
/// infinity itself.
fn refuse_infinite_for_json(rows: &[EphemerisRow]) -> Result<(), String> {
    let mut wtr = csv::Writer::from_writer(Vec::new());
    for row in rows {
        wtr.serialize(row).map_err(|e| format!("csv write: {e}"))?;
    }
    let bytes = wtr.into_inner().map_err(|e| format!("csv flush: {e}"))?;
    let mut rdr = csv::Reader::from_reader(bytes.as_slice());
    let header = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .clone();
    for (i, rec) in rdr.records().enumerate() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        for (name, value) in header.iter().zip(rec.iter()) {
            if matches!(value, "inf" | "-inf" | "+inf") {
                return Err(format!(
                    "ephemeris row {i} (orbit {:?}): column {name} is {value}, and JSON cannot \
                     hold an infinity (it would read back as null); write parquet or CSV, \
                     which hold it",
                    rows[i].orbit_id
                ));
            }
        }
    }
    Ok(())
}

fn ephemeris_to_rows(entries: &[EmpyreanEphemerisEntry]) -> Vec<EphemerisRow> {
    entries
        .iter()
        .map(|e| {
            let orbit_id = if e.orbit_id.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(e.orbit_id) }
                    .to_string_lossy()
                    .into_owned()
            };
            let obs_code = obs_code_bytes_to_string(&e.obs_code);
            // The engine's pre-retention mixture accounting rides the row when
            // its covariance was a mixture; absent (every count -1, weight NaN)
            // otherwise, never fabricated zeros.
            let (
                mix_n_components_total,
                mix_weight_delivered,
                mix_n_failed,
                mix_n_unresolved,
                mix_n_curvature_refused,
                mix_n_sky_linearization_refused,
            ) = if e.has_mixture_tally != 0 {
                let t = e.mixture_tally;
                (
                    t.n_components_total as i32,
                    t.weight_delivered,
                    t.n_failed as i32,
                    t.n_unresolved as i32,
                    t.n_curvature_refused as i32,
                    t.n_sky_linearization_refused as i32,
                )
            } else {
                (-1, f64::NAN, -1, -1, -1, -1)
            };
            let object_id = if e.object_id.is_null() {
                None
            } else {
                Some(
                    unsafe { CStr::from_ptr(e.object_id) }
                        .to_string_lossy()
                        .into_owned(),
                )
            };
            let cov = |i: usize, j: usize| (e.has_covariance != 0).then(|| e.covariance[i][j]);
            let index = if e.joint.width > 0 {
                crate::expansion_wire::IndexNames::of(&e.joint.expansion_index)
            } else {
                crate::expansion_wire::IndexNames::default()
            };
            EphemerisRow {
                orbit_id,
                obs_code,
                epoch_mjd_tdb: e.epoch_mjd_tdb,
                ra_deg: e.ra_deg,
                dec_deg: e.dec_deg,
                rho_au: e.rho_au,
                vrho_au_day: e.vrho_au_day,
                vra_deg_day: e.vra_deg_day,
                vdec_deg_day: e.vdec_deg_day,
                light_time_days: e.light_time_days,
                phase_angle_deg: e.phase_angle_deg,
                elongation_deg: e.elongation_deg,
                heliocentric_distance_au: e.heliocentric_distance_au,
                mag: e.mag,
                mag_sigma: e.mag_sigma,
                zenith_angle_deg: e.zenith_angle_deg,
                azimuth_deg: e.azimuth_deg,
                hour_angle_deg: e.hour_angle_deg,
                lunar_elongation_deg: e.lunar_elongation_deg,
                position_angle_deg: e.position_angle_deg,
                sky_rate_deg_day: e.sky_rate_deg_day,
                cov_kind: kind_code(e.cov_kind),
                mix_n_components_total,
                mix_weight_delivered,
                mix_n_failed,
                mix_n_unresolved,
                mix_n_curvature_refused,
                mix_n_sky_linearization_refused,
                object_id,
                sky_cov_00: cov(0, 0),
                sky_cov_10: cov(1, 0),
                sky_cov_11: cov(1, 1),
                sky_cov_20: cov(2, 0),
                sky_cov_21: cov(2, 1),
                sky_cov_22: cov(2, 2),
                sky_cov_30: cov(3, 0),
                sky_cov_31: cov(3, 1),
                sky_cov_32: cov(3, 2),
                sky_cov_33: cov(3, 3),
                sky_cov_40: cov(4, 0),
                sky_cov_41: cov(4, 1),
                sky_cov_42: cov(4, 2),
                sky_cov_43: cov(4, 3),
                sky_cov_44: cov(4, 4),
                sky_cov_50: cov(5, 0),
                sky_cov_51: cov(5, 1),
                sky_cov_52: cov(5, 2),
                sky_cov_53: cov(5, 3),
                sky_cov_54: cov(5, 4),
                sky_cov_55: cov(5, 5),
                expansion_verdict: index.verdict,
                expansion_kind: index.kind,
                expansion_first: index.first,
                expansion_second: index.second,
            }
        })
        .collect()
}

fn obs_code_bytes_to_string(bytes: &[u8; 4]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Write ephemeris entries to parquet using the villeneuve schema.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_ephemeris_write_parquet(
    path: *const c_char,
    entries_ptr: *const EmpyreanEphemerisEntry,
    num_entries: usize,
) -> i32 {
    array_in_op(path, entries_ptr, num_entries, |p, slice| {
        let rows = ephemeris_to_rows(slice);
        write_rows_parquet_generic(p, &rows, &EPHEMERIS_PARQUET_FIELDS, |row, builders| {
            ephemeris_append(row, builders)
        })
    })
}

/// Write ephemeris entries to JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_ephemeris_write_json(
    path: *const c_char,
    entries_ptr: *const EmpyreanEphemerisEntry,
    num_entries: usize,
) -> i32 {
    array_in_op(path, entries_ptr, num_entries, |p, slice| {
        let rows = ephemeris_to_rows(slice);
        refuse_infinite_for_json(&rows)?;
        write_json(p, &rows)
    })
}

/// Write ephemeris entries to CSV.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_ephemeris_write_csv(
    path: *const c_char,
    entries_ptr: *const EmpyreanEphemerisEntry,
    num_entries: usize,
) -> i32 {
    array_in_op(path, entries_ptr, num_entries, |p, slice| {
        let rows = ephemeris_to_rows(slice);
        write_csv(p, &rows)
    })
}

// ────────────────────────────────────────────────────────────────────
// Events I/O: write only
// ────────────────────────────────────────────────────────────────────

// Carries the full per-event-type payload, mirroring `EmpyreanEvent`,
// previously common-fields-only, which silently dropped every type-specific
// field on the file path. Inapplicable fields are NaN /
// `-1` sentinels for a given event type, matching the in-memory Event.
#[derive(Debug, Serialize, Deserialize)]
struct EventRow {
    orbit_id: String,
    event_type: String,
    body: String,
    body_naif_id: i32,
    epoch_mjd_tdb: f64,
    distance_au: f64,
    distance_km: f64,
    relative_velocity_au_day: f64,
    // capture
    two_body_energy: f64,
    jacobi_constant: f64,
    jacobi_constant_sigma: f64,
    jacobi_constant_l1: f64,
    jacobi_constant_l2: f64,
    n_periapses: i32,
    // impact / atmospheric planetodetic
    impact_latitude_deg: f64,
    impact_longitude_deg: f64,
    impact_altitude_km: f64,
    // shadow
    shadow_fraction: f64,
    illumination: f64,
    // periapsis relative state
    relative_x: f64,
    relative_y: f64,
    relative_z: f64,
    relative_vx: f64,
    relative_vy: f64,
    relative_vz: f64,
    // possible-impact probability payload
    effective_radius_au: f64,
    effective_radius_km: f64,
    sigma_distance_au: f64,
    ip_linear: f64,
    ip_second_order: f64,
    nonlinearity: f64,
    ip_agm: f64,
    ip_mc: f64,
    // covariance-regime-change (kind codes: -1 = N/A, else 0..4)
    previous_kind: i32,
    resolved_kind: i32,
    kappa: f64,
    threshold_below: f64,
    threshold_above: f64,
    // capture episodes, sampled contacts, diagnostics (-1 / NaN = N/A)
    capture_criterion: i32,
    episode_start_mjd_tdb: f64,
    starts_captured: i32,
    end_epoch_mjd_tdb: f64,
    episode_method: i32,
    episode_status: i32,
    episode_probability: f64,
    episode_interval_lo: f64,
    episode_interval_hi: f64,
    contact_surface: i32,
    sample_method: i32,
    tally_impactors: i64,
    tally_atmospheric_entries: i64,
    tally_periapsis_misses: i64,
    tally_wide_misses: i64,
    tally_absorbed: i64,
    tally_unresolved: i64,
    tally_failed: i64,
    tally_bound_to_body: i64,
    tally_near_parabolic: i64,
    drawn: i64,
    contact_kind: i32,
    member_index: i64,
    unattributed_reason: i32,
    reason_start_mjd_tdb: f64,
    reason_end_mjd_tdb: f64,
    periapsis_probability: f64,
    validity_kind: i32,
    validity_index: f64,
    validity_bound: f64,
    diagnostic_value: f64,
    diagnostic_threshold: f64,
    keyhole_width_km: f64,
    detail: String,
    object_id: String,
    periapsis_below_surface: i32,
    plane_region: i32,
    plane_disc_refusal: i32,
    plane_center_1_km: f64,
    plane_center_2_km: f64,
    plane_radius_km: f64,
    plane_axis_1_x: f64,
    plane_axis_1_y: f64,
    plane_axis_1_z: f64,
    plane_axis_2_x: f64,
    plane_axis_2_y: f64,
    plane_axis_2_z: f64,
    plane_state_point: i32,
    plane_state_crossing_radius_au: f64,
    plane_state_epoch_mjd_tdb: f64,
    plane_state_x: f64,
    plane_state_y: f64,
    plane_state_z: f64,
    plane_state_vx: f64,
    plane_state_vy: f64,
    plane_state_vz: f64,
}

/// Covariance-kind u8 (`0xFF` sentinel) -> i32 code (`-1` = N/A).
fn kind_code(k: u8) -> i32 {
    if k == 0xFF { -1 } else { k as i32 }
}

fn events_to_rows(events: &[EmpyreanEvent]) -> Vec<EventRow> {
    events
        .iter()
        .map(|e| EventRow {
            orbit_id: cstr_to_string(e.orbit_id),
            event_type: cstr_to_string(e.event_type),
            body: cstr_to_string(e.body),
            body_naif_id: e.body_naif_id,
            epoch_mjd_tdb: e.epoch_mjd_tdb,
            distance_au: e.distance_au,
            distance_km: e.distance_km,
            relative_velocity_au_day: e.relative_velocity_au_day,
            two_body_energy: e.two_body_energy,
            jacobi_constant: e.jacobi_constant,
            jacobi_constant_sigma: e.jacobi_constant_sigma,
            jacobi_constant_l1: e.jacobi_constant_l1,
            jacobi_constant_l2: e.jacobi_constant_l2,
            n_periapses: e.n_periapses,
            impact_latitude_deg: e.impact_latitude_deg,
            impact_longitude_deg: e.impact_longitude_deg,
            impact_altitude_km: e.impact_altitude_km,
            shadow_fraction: e.shadow_fraction,
            illumination: e.illumination,
            relative_x: e.relative_x,
            relative_y: e.relative_y,
            relative_z: e.relative_z,
            relative_vx: e.relative_vx,
            relative_vy: e.relative_vy,
            relative_vz: e.relative_vz,
            effective_radius_au: e.effective_radius_au,
            effective_radius_km: e.effective_radius_km,
            sigma_distance_au: e.sigma_distance_au,
            ip_linear: e.ip_linear,
            ip_second_order: e.ip_second_order,
            nonlinearity: e.nonlinearity,
            ip_agm: e.ip_agm,
            ip_mc: e.ip_mc,
            previous_kind: kind_code(e.previous_kind),
            resolved_kind: kind_code(e.resolved_kind),
            kappa: e.kappa,
            threshold_below: e.threshold_below,
            threshold_above: e.threshold_above,
            capture_criterion: e.capture_criterion,
            episode_start_mjd_tdb: e.episode_start_mjd_tdb,
            starts_captured: e.starts_captured,
            end_epoch_mjd_tdb: e.end_epoch_mjd_tdb,
            episode_method: kind_code(e.episode_method),
            episode_status: e.episode_status,
            episode_probability: e.episode_probability,
            episode_interval_lo: e.episode_interval_lo,
            episode_interval_hi: e.episode_interval_hi,
            contact_surface: e.contact_surface,
            sample_method: e.sample_method,
            tally_impactors: e.tally_impactors,
            tally_atmospheric_entries: e.tally_atmospheric_entries,
            tally_periapsis_misses: e.tally_periapsis_misses,
            tally_wide_misses: e.tally_wide_misses,
            tally_absorbed: e.tally_absorbed,
            tally_unresolved: e.tally_unresolved,
            tally_failed: e.tally_failed,
            tally_bound_to_body: e.tally_bound_to_body,
            tally_near_parabolic: e.tally_near_parabolic,
            drawn: e.drawn,
            contact_kind: e.contact_kind,
            member_index: e.member_index,
            unattributed_reason: e.unattributed_reason,
            reason_start_mjd_tdb: e.reason_start_mjd_tdb,
            reason_end_mjd_tdb: e.reason_end_mjd_tdb,
            periapsis_probability: e.periapsis_probability,
            validity_kind: e.validity_kind,
            validity_index: e.validity_index,
            validity_bound: e.validity_bound,
            diagnostic_value: e.diagnostic_value,
            diagnostic_threshold: e.diagnostic_threshold,
            keyhole_width_km: e.keyhole_width_km,
            detail: cstr_to_string(e.detail),
            object_id: cstr_to_string(e.object_id),
            periapsis_below_surface: e.periapsis_below_surface,
            plane_region: e.plane_region,
            plane_disc_refusal: e.plane_disc_refusal,
            plane_center_1_km: e.plane_center_1_km,
            plane_center_2_km: e.plane_center_2_km,
            plane_radius_km: e.plane_radius_km,
            plane_axis_1_x: e.plane_axis_1_x,
            plane_axis_1_y: e.plane_axis_1_y,
            plane_axis_1_z: e.plane_axis_1_z,
            plane_axis_2_x: e.plane_axis_2_x,
            plane_axis_2_y: e.plane_axis_2_y,
            plane_axis_2_z: e.plane_axis_2_z,
            plane_state_point: e.plane_state_point,
            plane_state_crossing_radius_au: e.plane_state_crossing_radius_au,
            plane_state_epoch_mjd_tdb: e.plane_state_epoch_mjd_tdb,
            plane_state_x: e.plane_state_x,
            plane_state_y: e.plane_state_y,
            plane_state_z: e.plane_state_z,
            plane_state_vx: e.plane_state_vx,
            plane_state_vy: e.plane_state_vy,
            plane_state_vz: e.plane_state_vz,
        })
        .collect()
}

fn cstr_to_string(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Write events to parquet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_events_write_parquet(
    path: *const c_char,
    events_ptr: *const EmpyreanEvent,
    num_events: usize,
) -> i32 {
    array_in_op(path, events_ptr, num_events, |p, slice| {
        let rows = events_to_rows(slice);
        write_rows_parquet_generic(p, &rows, &EVENT_PARQUET_FIELDS, |row, builders| {
            event_append(row, builders)
        })
    })
}

/// Write events to JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_events_write_json(
    path: *const c_char,
    events_ptr: *const EmpyreanEvent,
    num_events: usize,
) -> i32 {
    array_in_op(path, events_ptr, num_events, |p, slice| {
        let rows = events_to_rows(slice);
        write_json(p, &rows)
    })
}

/// Write events to CSV.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_events_write_csv(
    path: *const c_char,
    events_ptr: *const EmpyreanEvent,
    num_events: usize,
) -> i32 {
    array_in_op(path, events_ptr, num_events, |p, slice| {
        let rows = events_to_rows(slice);
        write_csv(p, &rows)
    })
}

// ────────────────────────────────────────────────────────────────────
// Residuals I/O: write only
// ────────────────────────────────────────────────────────────────────

/// One per-observation residual row, owned and format-independent.
///
/// Mirrors [`EmpyreanObservationResult`] field for field: the whole
/// surface reaches disk, not a projection of it. Field names here are
/// storage; the **wire** names and their order live in exactly one
/// place, [`RESIDUAL_COLUMNS`], which drives all three writers so the
/// formats cannot disagree about what a residual file contains.
#[derive(Debug, Clone)]
struct ResidualRow {
    object_id: String,
    obs_id: String,
    obs_code: String,
    ast_cat: String,
    epoch_mjd_tdb: f64,
    ra_residual_arcsec: f64,
    dec_residual_arcsec: f64,
    chi2: f64,
    dof: i32,
    probability: f64,
    selected: bool,
    residual_cov_ra: f64,
    residual_cov_dec: f64,
    residual_cov_corr: f64,
    rejection_reason: String,
    rejection_criterion: f64,
    rejection_threshold: f64,
    rejection_effective_threshold: f64,
    rejection_information_loss: f64,
    cooks_distance: f64,
    leverage: f64,
    fractional_information: f64,
    along_track_arcsec: f64,
    cross_track_arcsec: f64,
    along_track_error_arcsec: f64,
    cross_track_error_arcsec: f64,
    track_position_angle_deg: f64,
    influence_information_loss: f64,
    along_cross_covariance_arcsec2: f64,
    radar_residual: f64,
    radar_chi2: f64,
    radar_probability: f64,
    radar_variance: f64,
    // Absent on a row with no radar reading, not a zero count.
    radar_dof: Option<i32>,
    has_radar: bool,
    radar_kind: String,
    // The weight each row was fitted with, beside the reading behind its
    // observation type.
    noise_model: String,
    noise_model_nu: f64,
    robust_weight: f64,
    sigma_ra_used_arcsec: f64,
    sigma_dec_used_arcsec: f64,
    sigma_eff_ra_arcsec: f64,
    sigma_eff_dec_arcsec: f64,
    sigma_source: String,
    sigma_scale_applied: f64,
    type_reading: String,
    // Absent (null) on an optical row, never a zero reading.
    radar_minimal_detectable_bias: Option<f64>,
    radar_set_statistic: Option<f64>,
    // Empty when the row was debiased, and on a radar row.
    not_debiased: String,
    // The time's part of the weight: absent (null) where the row states or
    // has none, never a zero.
    rms_time_s: Option<f64>,
    stamp_resolution_s: Option<f64>,
    sigma_ra_pre_timing_arcsec: f64,
    sigma_dec_pre_timing_arcsec: f64,
    sigma_radar_pre_timing: Option<f64>,
    // The time as stated and its scale: both null on a row that states none.
    time_scale: Option<&'static str>,
    obs_time_mjd: Option<f64>,
}

/// The file name of a row's error law.
fn noise_model_str(code: u8) -> &'static str {
    match code {
        crate::od::EMPYREAN_NOISE_MODEL_GAUSSIAN => "gaussian",
        crate::od::EMPYREAN_NOISE_MODEL_STUDENT_T => "student_t",
        crate::od::EMPYREAN_NOISE_MODEL_NIGHT_SCALE => "night_scale",
        _ => "unrecognised",
    }
}

/// The file name of the branch that supplied a row's base σ.
fn sigma_source_str(code: u8) -> &'static str {
    match code {
        crate::od::EMPYREAN_SIGMA_SOURCE_REPORTED => "reported",
        crate::od::EMPYREAN_SIGMA_SOURCE_PRESET => "preset",
        crate::od::EMPYREAN_SIGMA_SOURCE_LAYER => "layer",
        crate::od::EMPYREAN_SIGMA_SOURCE_DEFAULT => "default",
        crate::od::EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED => "not_weighted",
        _ => "unrecognised",
    }
}

/// The file name of a row's observation-type reading: empty when the row
/// stated its own type or no VFCC2017 rule weighted it.
fn type_reading_str(code: u8) -> &'static str {
    match code {
        crate::od::EMPYREAN_TYPE_READING_NONE => "",
        crate::od::EMPYREAN_TYPE_READING_UNK_AS_PHOTOGRAPHIC => "unk_as_photographic",
        _ => "unrecognised",
    }
}

/// The file name of a row's not-debiased reason; empty when it was debiased.
fn not_debiased_str(code: u8) -> &'static str {
    use crate::od as o;
    match code {
        o::EMPYREAN_NOT_DEBIASED_NONE => "",
        o::EMPYREAN_NOT_DEBIASED_DEBIASING_OFF => "debiasing_off",
        o::EMPYREAN_NOT_DEBIASED_NO_CATALOGUE => "no_catalogue",
        o::EMPYREAN_NOT_DEBIASED_CATALOGUE_UNKNOWN => "catalogue_unknown",
        o::EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_DEBIASED_BY_JPL => "catalogue_not_debiased_by_jpl",
        o::EMPYREAN_NOT_DEBIASED_REFERENCE_CATALOGUE => "reference_catalogue",
        o::EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_IN_TABLE => "catalogue_not_in_table",
        o::EMPYREAN_NOT_DEBIASED_NO_VALUE_FOR_SKY_CELL => "no_value_for_sky_cell",
        _ => "unrecognised",
    }
}

/// The stable name of a rejection code, for the file's attribution
/// taxonomy. An integer on disk would make the column unreadable without
/// the header; the names match the Python `ObservationResults`
/// `rejection_reason` column exactly. `-1` is `not_evaluated` (no rejection
/// pass ran); a code this build does not name is `unknown_<code>`, never
/// another reason.
fn rejection_reason_str(code: i32) -> std::borrow::Cow<'static, str> {
    use std::borrow::Cow;
    Cow::Borrowed(match code {
        crate::od::EMPYREAN_REJECTION_ACCEPTED => "accepted",
        crate::od::EMPYREAN_REJECTION_CHI_SQUARED => "chi_squared",
        crate::od::EMPYREAN_REJECTION_SIGMA_CLIP => "sigma_clip",
        crate::od::EMPYREAN_REJECTION_ADAPTIVE => "adaptive",
        crate::od::EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY => "unsupported_observatory",
        crate::od::EMPYREAN_REJECTION_CMC2003 => "cmc2003",
        crate::od::EMPYREAN_REJECTION_RADAR_UNSUPPORTED => "radar_observations_unsupported",
        crate::od::EMPYREAN_REJECTION_OCCULTATION_UNSUPPORTED => {
            "occultation_observations_unsupported"
        }
        crate::od::EMPYREAN_REJECTION_OUTSIDE_ARC => "outside_arc",
        crate::od::EMPYREAN_REJECTION_NON_FINITE_CHI2 => "non_finite_chi2",
        crate::od::EMPYREAN_REJECTION_MISSING_JACOBIAN => "missing_jacobian",
        crate::od::EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING => "spacecraft_kernel_missing",
        crate::od::EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED => {
            "observer_construction_failed"
        }
        crate::od::EMPYREAN_REJECTION_NEVER_ABSORBED => "never_absorbed",
        crate::od::EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED => {
            "per_observation_site_required"
        }
        crate::od::EMPYREAN_REJECTION_BLUNDER => "blunder",
        crate::od::EMPYREAN_REJECTION_DEPRECATED_OBSERVATION => "deprecated_observation",
        crate::od::EMPYREAN_REJECTION_NOT_EVALUATED => "not_evaluated",
        other => return Cow::Owned(format!("unknown_{other}")),
    })
}

/// The file name of a stated time's scale, as the orbit files write theirs.
fn observation_scale_str(code: i32) -> Result<&'static str, String> {
    match code {
        c if c == EmpyreanTimeScale::UTC as i32 => Ok("utc"),
        c if c == EmpyreanTimeScale::UT as i32 => Ok("ut"),
        other => Err(format!(
            "time_scale {other} is not the scale of a stated observation time (expected 0=UTC, 2=UT)"
        )),
    }
}

fn residuals_to_rows(
    observations: &[EmpyreanObservationResult],
) -> Result<Vec<ResidualRow>, String> {
    observations
        .iter()
        .map(|o| {
            Ok(ResidualRow {
                object_id: cstr_or_empty(o.object_id),
                obs_id: cstr_or_empty(o.obs_id),
                // Fixed 4-byte NUL-padded field, not a pointer.
                obs_code: String::from_utf8_lossy(&o.obs_code)
                    .trim_end_matches('\0')
                    .to_string(),
                ast_cat: cstr_or_empty(o.ast_cat),
                epoch_mjd_tdb: o.epoch_mjd_tdb,
                ra_residual_arcsec: o.ra_residual_arcsec,
                dec_residual_arcsec: o.dec_residual_arcsec,
                chi2: o.chi2,
                dof: o.dof as i32,
                probability: o.probability,
                selected: o.selected != 0,
                residual_cov_ra: o.residual_cov_ra,
                residual_cov_dec: o.residual_cov_dec,
                residual_cov_corr: o.residual_cov_corr,
                rejection_reason: rejection_reason_str(o.rejection_reason).into_owned(),
                rejection_criterion: o.rejection_criterion,
                rejection_threshold: o.rejection_threshold,
                rejection_effective_threshold: o.rejection_effective_threshold,
                rejection_information_loss: o.rejection_information_loss,
                cooks_distance: o.cooks_distance,
                leverage: o.leverage,
                fractional_information: o.fractional_information,
                along_track_arcsec: o.along_track_arcsec,
                cross_track_arcsec: o.cross_track_arcsec,
                along_track_error_arcsec: o.along_track_error_arcsec,
                cross_track_error_arcsec: o.cross_track_error_arcsec,
                track_position_angle_deg: o.track_position_angle_deg,
                influence_information_loss: o.influence_information_loss,
                along_cross_covariance_arcsec2: o.along_cross_covariance_arcsec2,
                radar_residual: o.radar_residual,
                radar_chi2: o.radar_chi2,
                radar_probability: o.radar_probability,
                radar_variance: o.radar_variance,
                radar_dof: (o.has_radar != 0).then_some(o.radar_dof as i32),
                has_radar: o.has_radar != 0,
                // Empty on optical rows: the discriminator is `has_radar`,
                // and naming a kind for a row that has none would be a lie.
                radar_kind: if o.has_radar == 0 {
                    String::new()
                } else if o.radar_kind == crate::od::EMPYREAN_RADAR_KIND_DOPPLER {
                    "doppler".to_string()
                } else {
                    "delay".to_string()
                },
                noise_model: noise_model_str(o.noise_model).to_string(),
                noise_model_nu: o.noise_model_nu,
                robust_weight: o.robust_weight,
                sigma_ra_used_arcsec: o.sigma_ra_used_arcsec,
                sigma_dec_used_arcsec: o.sigma_dec_used_arcsec,
                sigma_eff_ra_arcsec: o.sigma_eff_ra_arcsec,
                sigma_eff_dec_arcsec: o.sigma_eff_dec_arcsec,
                sigma_source: sigma_source_str(o.sigma_source).to_string(),
                sigma_scale_applied: o.sigma_scale_applied,
                type_reading: type_reading_str(o.type_reading).to_string(),
                radar_minimal_detectable_bias: Some(o.radar_minimal_detectable_bias)
                    .filter(|v| !v.is_nan()),
                radar_set_statistic: Some(o.radar_set_statistic).filter(|v| !v.is_nan()),
                not_debiased: not_debiased_str(o.not_debiased).to_string(),
                rms_time_s: Some(o.rms_time_s).filter(|v| !v.is_nan()),
                stamp_resolution_s: Some(o.stamp_resolution_s).filter(|v| !v.is_nan()),
                sigma_ra_pre_timing_arcsec: o.sigma_ra_pre_timing_arcsec,
                sigma_dec_pre_timing_arcsec: o.sigma_dec_pre_timing_arcsec,
                sigma_radar_pre_timing: Some(o.sigma_radar_pre_timing).filter(|v| !v.is_nan()),
                time_scale: if o.obs_time_mjd.is_nan() {
                    None
                } else {
                    Some(observation_scale_str(o.time_scale)?)
                },
                obs_time_mjd: Some(o.obs_time_mjd).filter(|v| !v.is_nan()),
            })
        })
        .collect()
}

/// Owned `String` from an owned C string pointer; empty for null.
fn cstr_or_empty(p: *mut c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// One cell of a residual row, in the only three storage classes the
/// residual surface uses.
enum Cell<'a> {
    F64(f64),
    I32(i32),
    // A value that can be absent: null in parquet and JSON, an empty cell in
    // CSV, never a zero that reads as a measurement.
    OptF64(Option<f64>),
    OptI32(Option<i32>),
    Bool(bool),
    Str(&'a str),
    OptStr(Option<&'a str>),
}

/// A residual file column: its wire name, its parquet type, and how to
/// read it off a row.
struct ResidualColumn {
    name: &'static str,
    data_type: DataType,
    get: fn(&ResidualRow) -> Cell<'_>,
}

/// **The** residual file schema. Parquet, CSV, and JSON are all emitted
/// from this list, so "the three formats carry the same columns" is a
/// property of the code rather than something a test has to police,
/// the test then only has to confirm it.
///
/// Every field [`EmpyreanObservationResult`] carries appears here.
/// Non-computable numbers are NaN (JSON writes `null`, its established
/// encoding for the same thing, because JSON has no NaN literal).
static RESIDUAL_COLUMNS: &[ResidualColumn] = &[
    ResidualColumn {
        name: "object_id",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.object_id),
    },
    ResidualColumn {
        name: "obs_id",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.obs_id),
    },
    ResidualColumn {
        name: "obs_code",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.obs_code),
    },
    ResidualColumn {
        name: "ast_cat",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.ast_cat),
    },
    ResidualColumn {
        name: "epoch_mjd_tdb",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.epoch_mjd_tdb),
    },
    ResidualColumn {
        name: "ra_residual_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.ra_residual_arcsec),
    },
    ResidualColumn {
        name: "dec_residual_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.dec_residual_arcsec),
    },
    ResidualColumn {
        name: "chi2",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.chi2),
    },
    ResidualColumn {
        name: "dof",
        data_type: DataType::Int32,
        get: |r| Cell::I32(r.dof),
    },
    ResidualColumn {
        name: "probability",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.probability),
    },
    ResidualColumn {
        name: "selected",
        data_type: DataType::Boolean,
        get: |r| Cell::Bool(r.selected),
    },
    ResidualColumn {
        name: "residual_cov_ra",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.residual_cov_ra),
    },
    ResidualColumn {
        name: "residual_cov_dec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.residual_cov_dec),
    },
    ResidualColumn {
        name: "residual_cov_corr",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.residual_cov_corr),
    },
    ResidualColumn {
        name: "rejection_reason",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.rejection_reason),
    },
    ResidualColumn {
        name: "rejection_criterion",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.rejection_criterion),
    },
    ResidualColumn {
        name: "rejection_threshold",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.rejection_threshold),
    },
    ResidualColumn {
        name: "rejection_effective_threshold",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.rejection_effective_threshold),
    },
    ResidualColumn {
        name: "rejection_information_loss",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.rejection_information_loss),
    },
    ResidualColumn {
        name: "cooks_distance",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.cooks_distance),
    },
    ResidualColumn {
        name: "leverage",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.leverage),
    },
    ResidualColumn {
        name: "fractional_information",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.fractional_information),
    },
    ResidualColumn {
        name: "along_track_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.along_track_arcsec),
    },
    ResidualColumn {
        name: "cross_track_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.cross_track_arcsec),
    },
    ResidualColumn {
        name: "along_track_error_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.along_track_error_arcsec),
    },
    ResidualColumn {
        name: "cross_track_error_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.cross_track_error_arcsec),
    },
    ResidualColumn {
        name: "track_position_angle_deg",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.track_position_angle_deg),
    },
    ResidualColumn {
        name: "influence_information_loss",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.influence_information_loss),
    },
    ResidualColumn {
        name: "along_cross_covariance_arcsec2",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.along_cross_covariance_arcsec2),
    },
    ResidualColumn {
        name: "radar_residual",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.radar_residual),
    },
    ResidualColumn {
        name: "radar_chi2",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.radar_chi2),
    },
    ResidualColumn {
        name: "radar_probability",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.radar_probability),
    },
    ResidualColumn {
        name: "radar_variance",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.radar_variance),
    },
    ResidualColumn {
        name: "radar_dof",
        data_type: DataType::Int32,
        get: |r| Cell::OptI32(r.radar_dof),
    },
    ResidualColumn {
        name: "has_radar",
        data_type: DataType::Boolean,
        get: |r| Cell::Bool(r.has_radar),
    },
    ResidualColumn {
        name: "radar_kind",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.radar_kind),
    },
    ResidualColumn {
        name: "noise_model",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.noise_model),
    },
    ResidualColumn {
        name: "noise_model_nu",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(Some(r.noise_model_nu).filter(|v| !v.is_nan())),
    },
    ResidualColumn {
        name: "robust_weight",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.robust_weight),
    },
    ResidualColumn {
        name: "sigma_ra_used_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_ra_used_arcsec),
    },
    ResidualColumn {
        name: "sigma_dec_used_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_dec_used_arcsec),
    },
    ResidualColumn {
        name: "sigma_eff_ra_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_eff_ra_arcsec),
    },
    ResidualColumn {
        name: "sigma_eff_dec_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_eff_dec_arcsec),
    },
    ResidualColumn {
        name: "sigma_source",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.sigma_source),
    },
    ResidualColumn {
        name: "sigma_scale_applied",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_scale_applied),
    },
    ResidualColumn {
        name: "type_reading",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.type_reading),
    },
    ResidualColumn {
        name: "radar_minimal_detectable_bias",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(r.radar_minimal_detectable_bias),
    },
    ResidualColumn {
        name: "radar_set_statistic",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(r.radar_set_statistic),
    },
    ResidualColumn {
        name: "not_debiased",
        data_type: DataType::Utf8,
        get: |r| Cell::Str(&r.not_debiased),
    },
    ResidualColumn {
        name: "rms_time_s",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(r.rms_time_s),
    },
    ResidualColumn {
        name: "stamp_resolution_s",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(r.stamp_resolution_s),
    },
    ResidualColumn {
        name: "sigma_ra_pre_timing_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_ra_pre_timing_arcsec),
    },
    ResidualColumn {
        name: "sigma_dec_pre_timing_arcsec",
        data_type: DataType::Float64,
        get: |r| Cell::F64(r.sigma_dec_pre_timing_arcsec),
    },
    ResidualColumn {
        name: "sigma_radar_pre_timing",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(r.sigma_radar_pre_timing),
    },
    ResidualColumn {
        name: "time_scale",
        data_type: DataType::Utf8,
        get: |r| Cell::OptStr(r.time_scale),
    },
    ResidualColumn {
        name: "obs_time_mjd",
        data_type: DataType::Float64,
        get: |r| Cell::OptF64(r.obs_time_mjd),
    },
];

/// The residual columns that can be absent: the radar degrees of freedom on
/// a row with no radar reading, the Student-t degrees of freedom of a
/// Gaussian row, and the time fields a row states or has none of.
const RESIDUAL_NULLABLE_COLUMNS: [&str; 9] = [
    "radar_dof",
    "noise_model_nu",
    "radar_minimal_detectable_bias",
    "radar_set_statistic",
    "rms_time_s",
    "stamp_resolution_s",
    "sigma_radar_pre_timing",
    "time_scale",
    "obs_time_mjd",
];

fn write_residual_rows_parquet(path: &Path, rows: &[ResidualRow]) -> Result<(), String> {
    let fields: Vec<ParquetField> = RESIDUAL_COLUMNS
        .iter()
        .map(|c| ParquetField {
            name: c.name,
            data_type: c.data_type.clone(),
            nullable: RESIDUAL_NULLABLE_COLUMNS.contains(&c.name),
        })
        .collect();
    write_rows_parquet_generic(path, rows, &fields, |row, builders| {
        for (i, col) in RESIDUAL_COLUMNS.iter().enumerate() {
            match ((col.get)(row), &mut builders[i]) {
                (Cell::OptF64(v), Builder::F64(b)) => b.append_option(v),
                (Cell::OptI32(v), Builder::I32(b)) => b.append_option(v),
                (Cell::F64(v), Builder::F64(b)) => b.append_value(v),
                (Cell::I32(v), Builder::I32(b)) => b.append_value(v),
                (Cell::Bool(v), Builder::Bool(b)) => b.append_value(v),
                (Cell::Str(v), Builder::Str(b)) => b.append_value(v),
                (Cell::OptStr(v), Builder::Str(b)) => b.append_option(v),
                _ => return Err(format!("residual column {} type mismatch", col.name)),
            }
        }
        Ok(())
    })
}

fn write_residual_rows_csv(path: &Path, rows: &[ResidualRow]) -> Result<(), String> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| format!("csv create: {e}"))?;
    wtr.write_record(RESIDUAL_COLUMNS.iter().map(|c| c.name))
        .map_err(|e| format!("csv header: {e}"))?;
    for row in rows {
        // CSV keeps the literal `NaN`; it has no null, and an empty
        // cell would be indistinguishable from a missing column.
        let record: Vec<String> = RESIDUAL_COLUMNS
            .iter()
            .map(|c| match (c.get)(row) {
                Cell::F64(v) => v.to_string(),
                Cell::I32(v) => v.to_string(),
                Cell::OptF64(v) => v.map(|v| v.to_string()).unwrap_or_default(),
                Cell::OptI32(v) => v.map(|v| v.to_string()).unwrap_or_default(),
                Cell::Bool(v) => v.to_string(),
                Cell::Str(v) => v.to_string(),
                Cell::OptStr(v) => v.unwrap_or_default().to_string(),
            })
            .collect();
        wtr.write_record(&record)
            .map_err(|e| format!("csv write: {e}"))?;
    }
    wtr.flush().map_err(|e| format!("csv flush: {e}"))
}

fn write_residual_rows_json(path: &Path, rows: &[ResidualRow]) -> Result<(), String> {
    let values: Vec<serde_json::Value> = rows
        .iter()
        .map(|row| {
            let mut map = serde_json::Map::with_capacity(RESIDUAL_COLUMNS.len());
            for col in RESIDUAL_COLUMNS {
                let v = match (col.get)(row) {
                    // JSON has no NaN literal; `null` is the established
                    // encoding for the same "not computable" state.
                    Cell::F64(v) => serde_json::Number::from_f64(v)
                        .map(serde_json::Value::Number)
                        .unwrap_or(serde_json::Value::Null),
                    Cell::I32(v) => serde_json::Value::Number(v.into()),
                    Cell::OptF64(v) => v
                        .and_then(serde_json::Number::from_f64)
                        .map(serde_json::Value::Number)
                        .unwrap_or(serde_json::Value::Null),
                    Cell::OptI32(v) => v
                        .map(|v| serde_json::Value::Number(v.into()))
                        .unwrap_or(serde_json::Value::Null),
                    Cell::Bool(v) => serde_json::Value::Bool(v),
                    Cell::Str(v) => serde_json::Value::String(v.to_string()),
                    Cell::OptStr(v) => v
                        .map(|v| serde_json::Value::String(v.to_string()))
                        .unwrap_or(serde_json::Value::Null),
                };
                map.insert(col.name.to_string(), v);
            }
            serde_json::Value::Object(map)
        })
        .collect();
    let f = File::create(path).map_err(|e| format!("create: {e}"))?;
    serde_json::to_writer_pretty(f, &values).map_err(|e| format!("json write: {e}"))
}

/// Write OD residuals to parquet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_residuals_write_parquet(
    path: *const c_char,
    obs_ptr: *const EmpyreanObservationResult,
    num_obs: usize,
) -> i32 {
    array_in_op(path, obs_ptr, num_obs, |p, slice| {
        write_residual_rows_parquet(p, &residuals_to_rows(slice)?)
    })
}

/// Write OD residuals to JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_residuals_write_json(
    path: *const c_char,
    obs_ptr: *const EmpyreanObservationResult,
    num_obs: usize,
) -> i32 {
    array_in_op(path, obs_ptr, num_obs, |p, slice| {
        write_residual_rows_json(p, &residuals_to_rows(slice)?)
    })
}

/// Write OD residuals to CSV.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_residuals_write_csv(
    path: *const c_char,
    obs_ptr: *const EmpyreanObservationResult,
    num_obs: usize,
) -> i32 {
    array_in_op(path, obs_ptr, num_obs, |p, slice| {
        write_residual_rows_csv(p, &residuals_to_rows(slice)?)
    })
}

// ────────────────────────────────────────────────────────────────────
// Fit summary I/O: write only
// ────────────────────────────────────────────────────────────────────

/// One row of the per-object fit summary: what a batch orbit
/// determination did with **one** input object, delivered or not.
///
/// This is the row shape of the `fit_summary` table every distribution
/// channel emits, so the file the CLI writes and the table the Python
/// API returns describe a fit with the same column names.
///
/// A failed object still gets a row; that is the point of the table.
/// Its numeric columns are NaN (never 0.0, which would read as a
/// measurement), its `_ok` booleans are false, and `error` carries the
/// reason. `status` is `"delivered"` or `"failed"`.
///
/// Both string fields are borrowed for the duration of the call: the
/// writer copies what it needs and frees nothing.
#[repr(C)]
pub struct EmpyreanFitSummary {
    /// ADES object identifier. Never null.
    pub object_id: *const c_char,
    /// `"delivered"` or `"failed"`. Never null.
    pub status: *const c_char,
    /// 1 when the differential correction reached its stopping
    /// criterion. 0 on a failed object.
    pub converged: u8,
    /// DC iterations used. 0 on a failed object.
    pub iterations: u32,
    /// Observations this object contributed.
    pub n_obs: usize,
    /// Observations the fit retained.
    pub n_selected: usize,
    pub rms_ra_arcsec: f64,
    pub rms_dec_arcsec: f64,
    pub reduced_chi2: f64,
    pub fit_acceptable: u8,
    pub extrapolation_acceptable: u8,
    pub selection_fraction_ok: u8,
    pub selection_fraction: f64,
    pub selection_fraction_threshold: f64,
    pub selected_arc_coverage_ok: u8,
    pub selected_arc_days: f64,
    pub selected_arc_fraction: f64,
    pub selected_arc_fraction_threshold: f64,
    pub trailing_gap_ok: u8,
    pub trailing_gap_days: f64,
    pub trailing_gap_threshold_days: f64,
    pub fractional_sigma_a_ok: u8,
    pub fractional_sigma_a: f64,
    pub fractional_sigma_a_threshold: f64,
    /// Width of the solved-parameter set (6 for a state-only fit). 0 on
    /// a failed object.
    pub solve_for_width: u32,
    /// Failure message. Null on a delivered object.
    pub error: *const c_char,
    /// Warnings the fit raised: a count on a delivered object, `-1` on a
    /// failed one (it has no fit to warn about). Never 0 for "unknown".
    pub n_warnings: i64,
    /// The fit's warning messages joined with `"; "`. Null when the object
    /// failed or raised none.
    pub warnings: *const c_char,
    /// Other solutions the initial orbit's window held (see
    /// `EmpyreanAlternateSolution`): a count on a delivered object whose
    /// path looked for them (0 means none found), `-1` otherwise.
    pub n_alternate_solutions: i64,
    /// The test that decided whether the fit was delivered with its
    /// non-gravitational coefficients solved (`"capped_likelihood_ratio"` or
    /// `"wald"`). Null when no wider fit was judged and on a failed object.
    pub non_grav_significance_test: *const c_char,
    /// That test's statistic; NaN when none was judged or it could not be
    /// formed.
    pub non_grav_significance_statistic: f64,
    /// The statistic's critical value; NaN when none was judged.
    pub non_grav_significance_critical: f64,
    /// What the delivered fit did with the supplied prior (`"unused"`,
    /// `"applied"` or `"dropped_as_inconsistent"`). Null on a failed object.
    pub prior_outcome: *const c_char,
    /// The removal schedule the rejection ran (`"not_run"`, `"worst_first"`
    /// or `"simultaneous"`). Null on a failed object.
    pub rejection_schedule: *const c_char,
    /// Trials on which the geodesic-acceleration correction was declined: a
    /// count on a delivered object (0 means never), `-1` on a failed one.
    pub n_geodesic_declines: i64,
    /// Nuisance parameters of the fit: a count on a delivered object (0
    /// means the fit has none), `-1` on a failed one.
    pub n_nuisance_columns: i64,
    /// TT minus UT1 correlation windows the arc touches: a count on a
    /// delivered object (0 means no row read the model), `-1` on a failed
    /// one.
    pub n_tt_minus_ut1_offsets: i64,
    /// The coverage the fit kept (0 to 1); NaN on a failed object.
    pub kept_coverage: f64,
    /// The least coverage the gate required; NaN on a failed object.
    pub kept_coverage_threshold: f64,
    /// The residual gates alone passed.
    pub residuals_acceptable: u8,
    /// The rows kept cover enough of the submitted arc.
    pub kept_coverage_ok: u8,
    /// The capture check of the captured-object model (`"bound"`,
    /// `"not_bound"` or `"failed"`). Null when the fit ran no selection and
    /// on a failed object.
    pub non_grav_capture: *const c_char,
    /// The model the selection delivered (`"gravity_only"` or `"radial"`).
    /// Null when the fit ran no selection and on a failed object.
    pub non_grav_delivered_model: *const c_char,
    /// Radiation-pressure coefficient times area over mass the delivered A1
    /// implies (m^2/kg); NaN when the fit has none.
    pub cr_area_to_mass: f64,
    /// Its one-sigma uncertainty; NaN when the fit has none.
    pub cr_area_to_mass_sigma: f64,
    /// The published table the fit's station rules came from (`"custom"`,
    /// `"vfcc2017"` or `"empyrean"`); null on a failed object.
    pub weighting_table: *const c_char,
    /// How a rule's sigma combined with a stated one (`"default_only"`,
    /// `"floor"` or `"replace"`); null on a failed object.
    pub sigma_policy: *const c_char,
    /// The law the nights were deweighted by (`"vfcc2017"` or
    /// `"full_batch"`); null when the chain had no nightly layer and on a
    /// failed object.
    pub nightly_scheme: *const c_char,
    /// The rows the nightly law covered (`"every_row"` or `"ccd_rows"`);
    /// null as above.
    pub nightly_scope: *const c_char,
    /// The gap (days) that separated two nights; NaN as above.
    pub nightly_gap_days: f64,
    /// The outlier rejection that ran (`"adaptive"`, `"cmc2003"`,
    /// `"blunder"`, or `"off"`); null on a failed object.
    pub rejection: *const c_char,
    /// How the delivered orbit was produced: `"solved"` at the date asked or
    /// `"transported"` (the engine's flight of the posterior to it); null on
    /// a failed object.
    pub delivery: *const c_char,
    /// The epoch the fit was solved at (MJD TDB); NaN on a failed object.
    pub fit_epoch_mjd_tdb: f64,
    /// The covariance kind a transported row carries (`"linear"`,
    /// `"second_order"`, `"sigma_point"`, `"monte_carlo"`, `"mixture"`); null
    /// when solved and on a failed object.
    pub transport_kind: *const c_char,
    /// Why an `Auto` transported row carries its rung (the base rung's name);
    /// null under an explicit method, when solved, and on a failed object.
    pub transport_auto_basis: *const c_char,
    /// What climbed an `Auto` transported row to Monte Carlo (`"row_verdict"`,
    /// `"component_verdict"` or `"rows_past_possible_destruction"`); null when it was
    /// certified and in the cases above.
    pub transport_climb: *const c_char,
    /// The bodies of the encounters at which a transported posterior may have destroyed the
    /// object, as a JSON array of names; null when solved and on a failed object (a
    /// transported fit with no such encounter is `[]`).
    pub destruction_bodies: *const c_char,
    /// Their epochs (MJD TDB), a JSON array of numbers; null as above.
    pub destruction_epochs_mjd_tdb: *const c_char,
    /// Their destruction probabilities (the best estimates), a JSON array of numbers in
    /// [0, 1], `null` for a destruction probability that was not measured; null as
    /// above.
    pub destruction_probabilities: *const c_char,
    /// Their upper bounds, the numbers a decision reads, a JSON array as
    /// `destruction_probabilities`; equal to it unless the object is captured, or an
    /// encounter's target-plane covariance is stretched so far that its determinant is
    /// rounding error and the bound also covers the minor axis the rounding hides.
    /// Null as above.
    pub destruction_probabilities_upper: *const c_char,

    // ── The path the fit took (appended, 0.12) ──────────────────────────
    //
    // Named after the `EmpyreanODResult` fields they state. Every one is null
    // or `-1` on a failed object and where the engine gave none, never zero
    // and never an empty string.
    /// Where the delivered non-gravitational law came from (`"explicit"`,
    /// `"starting_orbit"`, `"fit_comparison"` or `"default"`); null when the
    /// fit carries no A1, A2, A3.
    pub non_grav_model_source: *const c_char,
    /// The verdict of the two-law comparison (`"water_ice_decisive"`,
    /// `"inverse_square_decisive"`, `"not_decisive"`, `"refused"` or
    /// `"failed"`); null when none ran.
    pub non_grav_model_comparison: *const c_char,
    /// The comparison's record as a JSON object (`verdict`,
    /// `summed_scaled_difference`, `threshold`, `reason`, `not_delivered`,
    /// `families`); null when none ran.
    pub non_grav_model_comparison_detail: *const c_char,
    /// Undamped Gauss-Newton restarts the delivered fit took (0 is real);
    /// `-1` on a failed object.
    pub gn_rescues: i64,
    /// Merges the outward ladder made before its first fit (0 is real); `-1`
    /// on a failed object.
    pub n_ladder_merges: i64,
    /// The merges as a JSON array of objects (`[]` when none); null on a failed
    /// object.
    pub ladder_merges: *const c_char,
    /// What came of the arc-truncation escalation (`"not_triggered"`,
    /// `"delivered"`, `"refused"` or `"failed"`); null when the policy never
    /// looked.
    pub truncation_escalation: *const c_char,
    /// The escalation's record as a JSON object; null as above.
    pub truncation_escalation_detail: *const c_char,
    /// The other law's converged fit as a JSON object (`converged`,
    /// `iterations`, `n_obs`, `n_selected`, `reduced_chi2`, `rms_ra_arcsec`,
    /// `rms_dec_arcsec`, `fit_acceptable`); null when the fit has none.
    pub alternate_law_fit: *const c_char,
}

#[derive(Debug, Serialize, Deserialize)]
struct FitSummaryRow {
    object_id: String,
    status: String,
    converged: bool,
    iterations: i32,
    n_obs: i32,
    n_selected: i32,
    rms_ra_arcsec: f64,
    rms_dec_arcsec: f64,
    reduced_chi2: f64,
    fit_acceptable: bool,
    extrapolation_acceptable: bool,
    selection_fraction_ok: bool,
    selection_fraction: f64,
    selection_fraction_threshold: f64,
    selected_arc_coverage_ok: bool,
    selected_arc_days: f64,
    selected_arc_fraction: f64,
    selected_arc_fraction_threshold: f64,
    trailing_gap_ok: bool,
    trailing_gap_days: f64,
    trailing_gap_threshold_days: f64,
    fractional_sigma_a_ok: bool,
    fractional_sigma_a: f64,
    fractional_sigma_a_threshold: f64,
    solve_for_width: i32,
    error: String,
    n_warnings: Option<i64>,
    warnings: Option<String>,
    n_alternate_solutions: Option<i64>,
    non_grav_significance_test: Option<String>,
    non_grav_significance_statistic: Option<f64>,
    non_grav_significance_critical: Option<f64>,
    prior_outcome: Option<String>,
    rejection_schedule: Option<String>,
    n_geodesic_declines: Option<i64>,
    n_nuisance_columns: Option<i64>,
    n_tt_minus_ut1_offsets: Option<i64>,
    kept_coverage: f64,
    kept_coverage_threshold: f64,
    residuals_acceptable: bool,
    kept_coverage_ok: bool,
    non_grav_capture: Option<String>,
    non_grav_delivered_model: Option<String>,
    cr_area_to_mass: Option<f64>,
    cr_area_to_mass_sigma: Option<f64>,
    weighting_table: Option<String>,
    sigma_policy: Option<String>,
    nightly_scheme: Option<String>,
    nightly_scope: Option<String>,
    nightly_gap_days: Option<f64>,
    rejection: Option<String>,
    delivery: Option<String>,
    fit_epoch_mjd_tdb: Option<f64>,
    transport_kind: Option<String>,
    transport_auto_basis: Option<String>,
    transport_climb: Option<String>,
    destruction_bodies: Option<String>,
    destruction_epochs_mjd_tdb: Option<String>,
    destruction_probabilities: Option<String>,
    destruction_probabilities_upper: Option<String>,
    non_grav_model_source: Option<String>,
    non_grav_model_comparison: Option<String>,
    non_grav_model_comparison_detail: Option<String>,
    gn_rescues: Option<i64>,
    n_ladder_merges: Option<i64>,
    ladder_merges: Option<String>,
    truncation_escalation: Option<String>,
    truncation_escalation_detail: Option<String>,
    alternate_law_fit: Option<String>,
}

fn fit_summaries_to_rows(summaries: &[EmpyreanFitSummary]) -> Vec<FitSummaryRow> {
    summaries
        .iter()
        .map(|s| FitSummaryRow {
            object_id: cstr_const_or_empty(s.object_id),
            status: cstr_const_or_empty(s.status),
            converged: s.converged != 0,
            iterations: s.iterations as i32,
            n_obs: s.n_obs as i32,
            n_selected: s.n_selected as i32,
            rms_ra_arcsec: s.rms_ra_arcsec,
            rms_dec_arcsec: s.rms_dec_arcsec,
            reduced_chi2: s.reduced_chi2,
            fit_acceptable: s.fit_acceptable != 0,
            extrapolation_acceptable: s.extrapolation_acceptable != 0,
            selection_fraction_ok: s.selection_fraction_ok != 0,
            selection_fraction: s.selection_fraction,
            selection_fraction_threshold: s.selection_fraction_threshold,
            selected_arc_coverage_ok: s.selected_arc_coverage_ok != 0,
            selected_arc_days: s.selected_arc_days,
            selected_arc_fraction: s.selected_arc_fraction,
            selected_arc_fraction_threshold: s.selected_arc_fraction_threshold,
            trailing_gap_ok: s.trailing_gap_ok != 0,
            trailing_gap_days: s.trailing_gap_days,
            trailing_gap_threshold_days: s.trailing_gap_threshold_days,
            fractional_sigma_a_ok: s.fractional_sigma_a_ok != 0,
            fractional_sigma_a: s.fractional_sigma_a,
            fractional_sigma_a_threshold: s.fractional_sigma_a_threshold,
            solve_for_width: s.solve_for_width as i32,
            error: cstr_const_or_empty(s.error),
            n_warnings: (s.n_warnings >= 0).then_some(s.n_warnings),
            warnings: (!s.warnings.is_null()).then(|| cstr_const_or_empty(s.warnings)),
            n_alternate_solutions: (s.n_alternate_solutions >= 0)
                .then_some(s.n_alternate_solutions),
            non_grav_significance_test: (!s.non_grav_significance_test.is_null())
                .then(|| cstr_const_or_empty(s.non_grav_significance_test)),
            non_grav_significance_statistic: (!s.non_grav_significance_statistic.is_nan())
                .then_some(s.non_grav_significance_statistic),
            non_grav_significance_critical: (!s.non_grav_significance_critical.is_nan())
                .then_some(s.non_grav_significance_critical),
            prior_outcome: (!s.prior_outcome.is_null())
                .then(|| cstr_const_or_empty(s.prior_outcome)),
            rejection_schedule: (!s.rejection_schedule.is_null())
                .then(|| cstr_const_or_empty(s.rejection_schedule)),
            n_geodesic_declines: (s.n_geodesic_declines >= 0).then_some(s.n_geodesic_declines),
            n_nuisance_columns: (s.n_nuisance_columns >= 0).then_some(s.n_nuisance_columns),
            n_tt_minus_ut1_offsets: (s.n_tt_minus_ut1_offsets >= 0)
                .then_some(s.n_tt_minus_ut1_offsets),
            kept_coverage: s.kept_coverage,
            kept_coverage_threshold: s.kept_coverage_threshold,
            residuals_acceptable: s.residuals_acceptable != 0,
            kept_coverage_ok: s.kept_coverage_ok != 0,
            non_grav_capture: (!s.non_grav_capture.is_null())
                .then(|| cstr_const_or_empty(s.non_grav_capture)),
            non_grav_delivered_model: (!s.non_grav_delivered_model.is_null())
                .then(|| cstr_const_or_empty(s.non_grav_delivered_model)),
            cr_area_to_mass: (!s.cr_area_to_mass.is_nan()).then_some(s.cr_area_to_mass),
            cr_area_to_mass_sigma: (!s.cr_area_to_mass_sigma.is_nan())
                .then_some(s.cr_area_to_mass_sigma),
            weighting_table: (!s.weighting_table.is_null())
                .then(|| cstr_const_or_empty(s.weighting_table)),
            sigma_policy: (!s.sigma_policy.is_null()).then(|| cstr_const_or_empty(s.sigma_policy)),
            nightly_scheme: (!s.nightly_scheme.is_null())
                .then(|| cstr_const_or_empty(s.nightly_scheme)),
            nightly_scope: (!s.nightly_scope.is_null())
                .then(|| cstr_const_or_empty(s.nightly_scope)),
            nightly_gap_days: (!s.nightly_gap_days.is_nan()).then_some(s.nightly_gap_days),
            rejection: (!s.rejection.is_null()).then(|| cstr_const_or_empty(s.rejection)),
            delivery: (!s.delivery.is_null()).then(|| cstr_const_or_empty(s.delivery)),
            fit_epoch_mjd_tdb: (!s.fit_epoch_mjd_tdb.is_nan()).then_some(s.fit_epoch_mjd_tdb),
            transport_kind: (!s.transport_kind.is_null())
                .then(|| cstr_const_or_empty(s.transport_kind)),
            transport_auto_basis: (!s.transport_auto_basis.is_null())
                .then(|| cstr_const_or_empty(s.transport_auto_basis)),
            transport_climb: (!s.transport_climb.is_null())
                .then(|| cstr_const_or_empty(s.transport_climb)),
            destruction_bodies: (!s.destruction_bodies.is_null())
                .then(|| cstr_const_or_empty(s.destruction_bodies)),
            destruction_epochs_mjd_tdb: (!s.destruction_epochs_mjd_tdb.is_null())
                .then(|| cstr_const_or_empty(s.destruction_epochs_mjd_tdb)),
            destruction_probabilities: (!s.destruction_probabilities.is_null())
                .then(|| cstr_const_or_empty(s.destruction_probabilities)),
            destruction_probabilities_upper: (!s.destruction_probabilities_upper.is_null())
                .then(|| cstr_const_or_empty(s.destruction_probabilities_upper)),
            non_grav_model_source: (!s.non_grav_model_source.is_null())
                .then(|| cstr_const_or_empty(s.non_grav_model_source)),
            non_grav_model_comparison: (!s.non_grav_model_comparison.is_null())
                .then(|| cstr_const_or_empty(s.non_grav_model_comparison)),
            non_grav_model_comparison_detail: (!s.non_grav_model_comparison_detail.is_null())
                .then(|| cstr_const_or_empty(s.non_grav_model_comparison_detail)),
            gn_rescues: (s.gn_rescues >= 0).then_some(s.gn_rescues),
            n_ladder_merges: (s.n_ladder_merges >= 0).then_some(s.n_ladder_merges),
            ladder_merges: (!s.ladder_merges.is_null())
                .then(|| cstr_const_or_empty(s.ladder_merges)),
            truncation_escalation: (!s.truncation_escalation.is_null())
                .then(|| cstr_const_or_empty(s.truncation_escalation)),
            truncation_escalation_detail: (!s.truncation_escalation_detail.is_null())
                .then(|| cstr_const_or_empty(s.truncation_escalation_detail)),
            alternate_law_fit: (!s.alternate_law_fit.is_null())
                .then(|| cstr_const_or_empty(s.alternate_law_fit)),
        })
        .collect()
}

/// Owned `String` from a borrowed C string pointer; empty for null.
fn cstr_const_or_empty(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Write the per-object fit summary to parquet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_fit_summary_write_parquet(
    path: *const c_char,
    summaries_ptr: *const EmpyreanFitSummary,
    num_summaries: usize,
) -> i32 {
    array_in_op(path, summaries_ptr, num_summaries, |p, slice| {
        let rows = fit_summaries_to_rows(slice);
        write_rows_parquet_generic(p, &rows, &FIT_SUMMARY_PARQUET_FIELDS, |row, builders| {
            fit_summary_append(row, builders)
        })
    })
}

/// Write the per-object fit summary to JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_fit_summary_write_json(
    path: *const c_char,
    summaries_ptr: *const EmpyreanFitSummary,
    num_summaries: usize,
) -> i32 {
    array_in_op(path, summaries_ptr, num_summaries, |p, slice| {
        let rows = fit_summaries_to_rows(slice);
        write_json(p, &rows)
    })
}

/// Write the per-object fit summary to CSV.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_fit_summary_write_csv(
    path: *const c_char,
    summaries_ptr: *const EmpyreanFitSummary,
    num_summaries: usize,
) -> i32 {
    array_in_op(path, summaries_ptr, num_summaries, |p, slice| {
        let rows = fit_summaries_to_rows(slice);
        write_csv(p, &rows)
    })
}

// ────────────────────────────────────────────────────────────────────
// The fit's nuisance tables: nuisance covariance and TT minus UT1 offsets
// ────────────────────────────────────────────────────────────────────
//
// One row per nuisance parameter and one row per correlation window, each
// keyed by the orbit it belongs to. The rows are the engine's own row types
// and the files are written by the engine's own writers, so a file written
// here and one written by the engine for the same fit are the same file.

/// One row of `nuisance_covariance`: a nuisance parameter of one orbit's
/// fit, its row of the posterior nuisance covariance and its row of the
/// cross with the solved parameters.
///
/// The caller keeps ownership of every pointer; the writer copies.
#[repr(C)]
pub struct EmpyreanNuisanceCovarianceRow {
    /// The orbit the fit belongs to. Never null.
    pub orbit_id: *const c_char,
    /// The parameter's position in the fit's column order.
    pub column: u32,
    /// `EMPYREAN_NUISANCE_COLUMN_*`.
    pub kind: i32,
    /// `EMPYREAN_NUISANCE_UNIT_*`.
    pub unit: i32,
    /// The correlation window of a TT minus UT1 window column; -1 otherwise.
    pub window_index: i64,
    /// The station of a station column; null otherwise.
    pub obs_code: *const c_char,
    /// This parameter's row of the covariance over every parameter, in
    /// column order.
    pub cov_row: *const f64,
    pub num_cov_row: usize,
    /// This parameter's row of the cross with the solved parameters; empty
    /// (null, 0) on an evaluation.
    pub cov_solved: *const f64,
    pub num_cov_solved: usize,
}

/// One row of `tt_minus_ut1_offsets`: a correlation window of one orbit's
/// fit.
#[repr(C)]
pub struct EmpyreanTTMinusUT1OffsetRow {
    /// The orbit the fit belongs to. Never null.
    pub orbit_id: *const c_char,
    /// The window record, as the fit delivers it.
    pub offset: crate::od::EmpyreanTTMinusUT1Offset,
}

fn nuisance_rows_from_c(
    rows: &[EmpyreanNuisanceCovarianceRow],
) -> Result<Vec<empyrean_core::io::results::NuisanceCovarianceRow>, String> {
    use crate::od::{
        EMPYREAN_NUISANCE_COLUMN_STATION_DEC, EMPYREAN_NUISANCE_COLUMN_STATION_RA,
        EMPYREAN_NUISANCE_COLUMN_STATION_TIMING, EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW,
        EMPYREAN_NUISANCE_UNIT_ARCSEC, EMPYREAN_NUISANCE_UNIT_SECONDS,
    };
    use empyrean_core::determination::{NuisanceColumnKind, NuisanceUnit};
    rows.iter()
        .map(|r| {
            let kind = match r.kind {
                EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW => {
                    NuisanceColumnKind::TTMinusUT1Window
                }
                EMPYREAN_NUISANCE_COLUMN_STATION_RA => NuisanceColumnKind::StationRA,
                EMPYREAN_NUISANCE_COLUMN_STATION_DEC => NuisanceColumnKind::StationDec,
                EMPYREAN_NUISANCE_COLUMN_STATION_TIMING => NuisanceColumnKind::StationTiming,
                other => return Err(format!("unknown nuisance column kind code {other}")),
            };
            let unit = match r.unit {
                EMPYREAN_NUISANCE_UNIT_SECONDS => NuisanceUnit::S,
                EMPYREAN_NUISANCE_UNIT_ARCSEC => NuisanceUnit::Arcsec,
                other => return Err(format!("unknown nuisance unit code {other}")),
            };
            let window_index = match r.window_index {
                -1 => None,
                w => Some(
                    u32::try_from(w).map_err(|_| format!("window index {w} is out of range"))?,
                ),
            };
            let floats = |p: *const f64, n: usize| -> Vec<f64> {
                if p.is_null() || n == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
                }
            };
            Ok(empyrean_core::io::results::NuisanceCovarianceRow {
                orbit_id: cstr_const_or_empty(r.orbit_id),
                column: r.column,
                kind,
                window_index,
                obs_code: (!r.obs_code.is_null()).then(|| cstr_const_or_empty(r.obs_code)),
                unit,
                cov_row: floats(r.cov_row, r.num_cov_row),
                cov_solved: floats(r.cov_solved, r.num_cov_solved),
            })
        })
        .collect()
}

fn offset_rows_from_c(
    rows: &[EmpyreanTTMinusUT1OffsetRow],
) -> Result<Vec<empyrean_core::io::results::TTMinusUT1OffsetRow>, String> {
    use crate::od::{
        EMPYREAN_OFFSET_CONDITIONING_FIXED, EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED,
    };
    use empyrean_core::determination::OffsetConditioning;
    rows.iter()
        .map(|r| {
            let o = &r.offset;
            let orbit_conditioning = match o.orbit_conditioning {
                EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED => OffsetConditioning::Marginalized,
                EMPYREAN_OFFSET_CONDITIONING_FIXED => OffsetConditioning::Fixed,
                other => return Err(format!("unknown offset conditioning code {other}")),
            };
            Ok(empyrean_core::io::results::TTMinusUT1OffsetRow {
                orbit_id: cstr_const_or_empty(r.orbit_id),
                window_index: o.window_index,
                window_start_mjd_ut: o.window_start_mjd_ut,
                window_end_mjd_ut: o.window_end_mjd_ut,
                offset_s: o.offset_s,
                sigma_s: o.sigma_s,
                prior_sigma_s: o.prior_sigma_s,
                model_sigma_s: o.model_sigma_s,
                common_fraction: o.common_fraction,
                correlation_series: cstr_const_or_empty(o.correlation_series),
                correlation_resolution_days: o.correlation_resolution_days,
                n_rows: o.n_rows as usize,
                n_rows_fit: o.n_rows_fit as usize,
                significance: (!o.significance.is_nan()).then_some(o.significance),
                method: cstr_const_or_empty(o.method),
                orbit_conditioning,
                nuisance_column: o.nuisance_column,
            })
        })
        .collect()
}

/// Write the nuisance covariance of the fits to parquet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_nuisance_covariance_write_parquet(
    path: *const c_char,
    rows_ptr: *const EmpyreanNuisanceCovarianceRow,
    num_rows: usize,
) -> i32 {
    array_in_op(path, rows_ptr, num_rows, |p, slice| {
        let rows = nuisance_rows_from_c(slice)?;
        empyrean_core::io::results::parquet::write_nuisance_covariance_parquet(p, &rows)
            .map_err(|e| e.to_string())
    })
}

/// Write the nuisance covariance of the fits to JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_nuisance_covariance_write_json(
    path: *const c_char,
    rows_ptr: *const EmpyreanNuisanceCovarianceRow,
    num_rows: usize,
) -> i32 {
    array_in_op(path, rows_ptr, num_rows, |p, slice| {
        write_json(p, &nuisance_rows_from_c(slice)?)
    })
}

/// Write the nuisance covariance of the fits to CSV (the two list columns
/// as JSON arrays).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_nuisance_covariance_write_csv(
    path: *const c_char,
    rows_ptr: *const EmpyreanNuisanceCovarianceRow,
    num_rows: usize,
) -> i32 {
    array_in_op(path, rows_ptr, num_rows, |p, slice| {
        let rows = nuisance_rows_from_c(slice)?;
        empyrean_core::io::results::csv::write_nuisance_covariance_csv(p, &rows)
            .map_err(|e| e.to_string())
    })
}

/// Write the TT minus UT1 window offsets of the fits to parquet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_tt_minus_ut1_offsets_write_parquet(
    path: *const c_char,
    rows_ptr: *const EmpyreanTTMinusUT1OffsetRow,
    num_rows: usize,
) -> i32 {
    array_in_op(path, rows_ptr, num_rows, |p, slice| {
        let rows = offset_rows_from_c(slice)?;
        empyrean_core::io::results::parquet::write_tt_minus_ut1_offsets_parquet(p, &rows)
            .map_err(|e| e.to_string())
    })
}

/// Write the TT minus UT1 window offsets of the fits to JSON.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_tt_minus_ut1_offsets_write_json(
    path: *const c_char,
    rows_ptr: *const EmpyreanTTMinusUT1OffsetRow,
    num_rows: usize,
) -> i32 {
    array_in_op(path, rows_ptr, num_rows, |p, slice| {
        write_json(p, &offset_rows_from_c(slice)?)
    })
}

/// Write the TT minus UT1 window offsets of the fits to CSV.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_tt_minus_ut1_offsets_write_csv(
    path: *const c_char,
    rows_ptr: *const EmpyreanTTMinusUT1OffsetRow,
    num_rows: usize,
) -> i32 {
    array_in_op(path, rows_ptr, num_rows, |p, slice| {
        let rows = offset_rows_from_c(slice)?;
        empyrean_core::io::results::csv::write_tt_minus_ut1_offsets_csv(p, &rows)
            .map_err(|e| e.to_string())
    })
}

// ────────────────────────────────────────────────────────────────────
// Generic JSON / CSV / parquet helpers
// ────────────────────────────────────────────────────────────────────

fn write_json<T: Serialize>(path: &Path, rows: &[T]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create: {e}"))?;
    serde_json::to_writer_pretty(f, rows).map_err(|e| format!("json write: {e}"))
}

fn write_csv<T: Serialize>(path: &Path, rows: &[T]) -> Result<(), String> {
    let mut wtr = csv::Writer::from_path(path).map_err(|e| format!("csv create: {e}"))?;
    for row in rows {
        wtr.serialize(row).map_err(|e| format!("csv write: {e}"))?;
    }
    wtr.flush().map_err(|e| format!("csv flush: {e}"))
}

// Per-row-type parquet plumbing. Rather than introduce a row trait we
// inline the schema descriptors and append closures, same effect, no
// extra abstractions.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

struct ParquetField {
    name: &'static str,
    data_type: DataType,
    nullable: bool,
}

enum Builder {
    F64(Float64Builder),
    Bool(BooleanBuilder),
    I32(Int32Builder),
    I64(Int64Builder),
    Str(StringBuilder),
}

impl Builder {
    fn finish(self) -> ArrayRef {
        match self {
            Builder::F64(mut b) => Arc::new(b.finish()),
            Builder::Bool(mut b) => Arc::new(b.finish()),
            Builder::I32(mut b) => Arc::new(b.finish()),
            Builder::I64(mut b) => Arc::new(b.finish()),
            Builder::Str(mut b) => Arc::new(b.finish()),
        }
    }
}

fn make_builder(f: &ParquetField, capacity: usize) -> Builder {
    match &f.data_type {
        DataType::Float64 => Builder::F64(Float64Builder::with_capacity(capacity)),
        DataType::Boolean => Builder::Bool(BooleanBuilder::with_capacity(capacity)),
        DataType::Int32 => Builder::I32(Int32Builder::with_capacity(capacity)),
        DataType::Int64 => Builder::I64(Int64Builder::with_capacity(capacity)),
        DataType::Utf8 => Builder::Str(StringBuilder::with_capacity(capacity, capacity * 16)),
        _ => unreachable!("unsupported parquet column type {:?}", f.data_type),
    }
}

fn write_rows_parquet_generic<T>(
    path: &Path,
    rows: &[T],
    fields: &[ParquetField],
    mut append: impl FnMut(&T, &mut [Builder]) -> Result<(), String>,
) -> Result<(), String> {
    let schema_fields: Vec<Field> = fields
        .iter()
        .map(|f| Field::new(f.name, f.data_type.clone(), f.nullable))
        .collect();
    let schema = Arc::new(Schema::new(schema_fields));
    let mut builders: Vec<Builder> = fields.iter().map(|f| make_builder(f, rows.len())).collect();
    for row in rows {
        append(row, &mut builders)?;
    }
    let cols: Vec<ArrayRef> = builders.into_iter().map(|b| b.finish()).collect();
    let batch =
        RecordBatch::try_new(schema.clone(), cols).map_err(|e| format!("record batch: {e}"))?;
    let f = File::create(path).map_err(|e| format!("create: {e}"))?;
    let mut writer =
        ArrowWriter::try_new(f, schema, None).map_err(|e| format!("parquet writer: {e}"))?;
    writer
        .write(&batch)
        .map_err(|e| format!("parquet write: {e}"))?;
    writer.close().map_err(|e| format!("parquet close: {e}"))?;
    Ok(())
}

// Schema descriptors + append fns per row type.

const EPHEMERIS_PARQUET_FIELDS: [ParquetField; 54] = [
    ParquetField {
        name: "orbit_id",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "obs_code",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "epoch_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "ra_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "dec_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "rho_au",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "vrho_au_day",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "vra_deg_day",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "vdec_deg_day",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "light_time_days",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "phase_angle_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "elongation_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "heliocentric_distance_au",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "mag",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "mag_sigma",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "zenith_angle_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "azimuth_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "hour_angle_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "lunar_elongation_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "position_angle_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "sky_rate_deg_day",
        data_type: DataType::Float64,
        nullable: false,
    },
    // Appended last (the 22nd field) so a reader of an older 21-column file
    // still parses; the schema grows only at the tail, every prior column
    // keeps its name, type and position.
    ParquetField {
        name: "cov_kind",
        data_type: DataType::Int32,
        nullable: false,
    },
    // The six mixture tallies, appended after cov_kind so the schema still
    // grows only at the tail; every prior column keeps its name, type and
    // position. Absent on a non-mixture row (counts -1, weight NaN).
    ParquetField {
        name: "mix_n_components_total",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "mix_weight_delivered",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "mix_n_failed",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "mix_n_unresolved",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "mix_n_curvature_refused",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "mix_n_sky_linearization_refused",
        data_type: DataType::Int32,
        nullable: false,
    },
    // Appended after the mixture tallies: the object id, the sky covariance's
    // lower triangle, and the sky joint's expansion index. Nullable: a row
    // whose orbit carried no object id or no covariance leaves them null.
    ParquetField {
        name: "object_id",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_00",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_10",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_11",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_20",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_21",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_22",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_30",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_31",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_32",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_33",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_40",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_41",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_42",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_43",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_44",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_50",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_51",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_52",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_53",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_54",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "sky_cov_55",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "expansion_verdict",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "expansion_kind",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "expansion_first",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "expansion_second",
        data_type: DataType::Float64,
        nullable: true,
    },
];

fn ephemeris_append(row: &EphemerisRow, b: &mut [Builder]) -> Result<(), String> {
    if let Builder::Str(s) = &mut b[0] {
        s.append_value(&row.orbit_id);
    }
    if let Builder::Str(s) = &mut b[1] {
        s.append_value(&row.obs_code);
    }
    if let Builder::F64(f) = &mut b[2] {
        f.append_value(row.epoch_mjd_tdb);
    }
    if let Builder::F64(f) = &mut b[3] {
        f.append_value(row.ra_deg);
    }
    if let Builder::F64(f) = &mut b[4] {
        f.append_value(row.dec_deg);
    }
    if let Builder::F64(f) = &mut b[5] {
        f.append_value(row.rho_au);
    }
    if let Builder::F64(f) = &mut b[6] {
        f.append_value(row.vrho_au_day);
    }
    if let Builder::F64(f) = &mut b[7] {
        f.append_value(row.vra_deg_day);
    }
    if let Builder::F64(f) = &mut b[8] {
        f.append_value(row.vdec_deg_day);
    }
    if let Builder::F64(f) = &mut b[9] {
        f.append_value(row.light_time_days);
    }
    if let Builder::F64(f) = &mut b[10] {
        f.append_value(row.phase_angle_deg);
    }
    if let Builder::F64(f) = &mut b[11] {
        f.append_value(row.elongation_deg);
    }
    if let Builder::F64(f) = &mut b[12] {
        f.append_value(row.heliocentric_distance_au);
    }
    if let Builder::F64(f) = &mut b[13] {
        f.append_value(row.mag);
    }
    if let Builder::F64(f) = &mut b[14] {
        f.append_value(row.mag_sigma);
    }
    if let Builder::F64(f) = &mut b[15] {
        f.append_value(row.zenith_angle_deg);
    }
    if let Builder::F64(f) = &mut b[16] {
        f.append_value(row.azimuth_deg);
    }
    if let Builder::F64(f) = &mut b[17] {
        f.append_value(row.hour_angle_deg);
    }
    if let Builder::F64(f) = &mut b[18] {
        f.append_value(row.lunar_elongation_deg);
    }
    if let Builder::F64(f) = &mut b[19] {
        f.append_value(row.position_angle_deg);
    }
    if let Builder::F64(f) = &mut b[20] {
        f.append_value(row.sky_rate_deg_day);
    }
    if let Builder::I32(i) = &mut b[21] {
        i.append_value(row.cov_kind);
    }
    if let Builder::I32(i) = &mut b[22] {
        i.append_value(row.mix_n_components_total);
    }
    if let Builder::F64(f) = &mut b[23] {
        f.append_value(row.mix_weight_delivered);
    }
    if let Builder::I32(i) = &mut b[24] {
        i.append_value(row.mix_n_failed);
    }
    if let Builder::I32(i) = &mut b[25] {
        i.append_value(row.mix_n_unresolved);
    }
    if let Builder::I32(i) = &mut b[26] {
        i.append_value(row.mix_n_curvature_refused);
    }
    if let Builder::I32(i) = &mut b[27] {
        i.append_value(row.mix_n_sky_linearization_refused);
    }
    if let Builder::Str(sb) = &mut b[28] {
        sb.append_option(row.object_id.as_deref());
    }
    let sky = [
        row.sky_cov_00,
        row.sky_cov_10,
        row.sky_cov_11,
        row.sky_cov_20,
        row.sky_cov_21,
        row.sky_cov_22,
        row.sky_cov_30,
        row.sky_cov_31,
        row.sky_cov_32,
        row.sky_cov_33,
        row.sky_cov_40,
        row.sky_cov_41,
        row.sky_cov_42,
        row.sky_cov_43,
        row.sky_cov_44,
        row.sky_cov_50,
        row.sky_cov_51,
        row.sky_cov_52,
        row.sky_cov_53,
        row.sky_cov_54,
        row.sky_cov_55,
    ];
    for (k, v) in sky.into_iter().enumerate() {
        if let Builder::F64(f) = &mut b[29 + k] {
            f.append_option(v);
        }
    }
    if let Builder::Str(sb) = &mut b[50] {
        sb.append_option(row.expansion_verdict.as_deref());
    }
    if let Builder::Str(sb) = &mut b[51] {
        sb.append_option(row.expansion_kind.as_deref());
    }
    if let Builder::F64(f) = &mut b[52] {
        f.append_option(row.expansion_first);
    }
    if let Builder::F64(f) = &mut b[53] {
        f.append_option(row.expansion_second);
    }
    Ok(())
}

const EVENT_PARQUET_FIELDS: [ParquetField; 94] = [
    ParquetField {
        name: "orbit_id",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "event_type",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "body",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "body_naif_id",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "epoch_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "distance_au",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "distance_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_velocity_au_day",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "two_body_energy",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "jacobi_constant",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "jacobi_constant_sigma",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "jacobi_constant_l1",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "jacobi_constant_l2",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "n_periapses",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "impact_latitude_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "impact_longitude_deg",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "impact_altitude_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "shadow_fraction",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "illumination",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_x",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_y",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_z",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_vx",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_vy",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "relative_vz",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "effective_radius_au",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "effective_radius_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "sigma_distance_au",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "ip_linear",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "ip_second_order",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "nonlinearity",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "ip_agm",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "ip_mc",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "previous_kind",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "resolved_kind",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "kappa",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "threshold_below",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "threshold_above",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "capture_criterion",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "episode_start_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "starts_captured",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "end_epoch_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "episode_method",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "episode_status",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "episode_probability",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "episode_interval_lo",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "episode_interval_hi",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "contact_surface",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "sample_method",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "tally_impactors",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_atmospheric_entries",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_periapsis_misses",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_wide_misses",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_absorbed",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_unresolved",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_failed",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_bound_to_body",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "tally_near_parabolic",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "drawn",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "contact_kind",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "member_index",
        data_type: DataType::Int64,
        nullable: false,
    },
    ParquetField {
        name: "unattributed_reason",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "reason_start_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "reason_end_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "periapsis_probability",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "validity_kind",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "validity_index",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "validity_bound",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "diagnostic_value",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "diagnostic_threshold",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "keyhole_width_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "detail",
        data_type: DataType::Utf8,
        nullable: false,
    },
    // Appended last so every earlier column keeps its position. Empty when
    // the input carried no object id.
    ParquetField {
        name: "object_id",
        data_type: DataType::Utf8,
        nullable: false,
    },
    // Nominal-encounter record, appended after `object_id`. Absent is `-1`
    // for a code and NaN for a number.
    ParquetField {
        name: "periapsis_below_surface",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "plane_region",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "plane_disc_refusal",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "plane_center_1_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_center_2_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_radius_km",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_axis_1_x",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_axis_1_y",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_axis_1_z",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_axis_2_x",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_axis_2_y",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_axis_2_z",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_point",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_crossing_radius_au",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_epoch_mjd_tdb",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_x",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_y",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_z",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_vx",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_vy",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "plane_state_vz",
        data_type: DataType::Float64,
        nullable: false,
    },
];

fn event_append(row: &EventRow, b: &mut [Builder]) -> Result<(), String> {
    macro_rules! f64_at {
        ($idx:expr, $val:expr) => {
            if let Builder::F64(f) = &mut b[$idx] {
                f.append_value($val);
            }
        };
    }
    macro_rules! i32_at {
        ($idx:expr, $val:expr) => {
            if let Builder::I32(i) = &mut b[$idx] {
                i.append_value($val);
            }
        };
    }
    macro_rules! i64_at {
        ($idx:expr, $val:expr) => {
            if let Builder::I64(i) = &mut b[$idx] {
                i.append_value($val);
            }
        };
    }
    if let Builder::Str(s) = &mut b[0] {
        s.append_value(&row.orbit_id);
    }
    if let Builder::Str(s) = &mut b[1] {
        s.append_value(&row.event_type);
    }
    if let Builder::Str(s) = &mut b[2] {
        s.append_value(&row.body);
    }
    i32_at!(3, row.body_naif_id);
    f64_at!(4, row.epoch_mjd_tdb);
    f64_at!(5, row.distance_au);
    f64_at!(6, row.distance_km);
    f64_at!(7, row.relative_velocity_au_day);
    f64_at!(8, row.two_body_energy);
    f64_at!(9, row.jacobi_constant);
    f64_at!(10, row.jacobi_constant_sigma);
    f64_at!(11, row.jacobi_constant_l1);
    f64_at!(12, row.jacobi_constant_l2);
    i32_at!(13, row.n_periapses);
    f64_at!(14, row.impact_latitude_deg);
    f64_at!(15, row.impact_longitude_deg);
    f64_at!(16, row.impact_altitude_km);
    f64_at!(17, row.shadow_fraction);
    f64_at!(18, row.illumination);
    f64_at!(19, row.relative_x);
    f64_at!(20, row.relative_y);
    f64_at!(21, row.relative_z);
    f64_at!(22, row.relative_vx);
    f64_at!(23, row.relative_vy);
    f64_at!(24, row.relative_vz);
    f64_at!(25, row.effective_radius_au);
    f64_at!(26, row.effective_radius_km);
    f64_at!(27, row.sigma_distance_au);
    f64_at!(28, row.ip_linear);
    f64_at!(29, row.ip_second_order);
    f64_at!(30, row.nonlinearity);
    f64_at!(31, row.ip_agm);
    f64_at!(32, row.ip_mc);
    i32_at!(33, row.previous_kind);
    i32_at!(34, row.resolved_kind);
    f64_at!(35, row.kappa);
    f64_at!(36, row.threshold_below);
    f64_at!(37, row.threshold_above);
    i32_at!(38, row.capture_criterion);
    f64_at!(39, row.episode_start_mjd_tdb);
    i32_at!(40, row.starts_captured);
    f64_at!(41, row.end_epoch_mjd_tdb);
    i32_at!(42, row.episode_method);
    i32_at!(43, row.episode_status);
    f64_at!(44, row.episode_probability);
    f64_at!(45, row.episode_interval_lo);
    f64_at!(46, row.episode_interval_hi);
    i32_at!(47, row.contact_surface);
    i32_at!(48, row.sample_method);
    i64_at!(49, row.tally_impactors);
    i64_at!(50, row.tally_atmospheric_entries);
    i64_at!(51, row.tally_periapsis_misses);
    i64_at!(52, row.tally_wide_misses);
    i64_at!(53, row.tally_absorbed);
    i64_at!(54, row.tally_unresolved);
    i64_at!(55, row.tally_failed);
    i64_at!(56, row.tally_bound_to_body);
    i64_at!(57, row.tally_near_parabolic);
    i64_at!(58, row.drawn);
    i32_at!(59, row.contact_kind);
    i64_at!(60, row.member_index);
    i32_at!(61, row.unattributed_reason);
    f64_at!(62, row.reason_start_mjd_tdb);
    f64_at!(63, row.reason_end_mjd_tdb);
    f64_at!(64, row.periapsis_probability);
    i32_at!(65, row.validity_kind);
    f64_at!(66, row.validity_index);
    f64_at!(67, row.validity_bound);
    f64_at!(68, row.diagnostic_value);
    f64_at!(69, row.diagnostic_threshold);
    f64_at!(70, row.keyhole_width_km);
    if let Builder::Str(s) = &mut b[71] {
        s.append_value(&row.detail);
    }
    if let Builder::Str(s) = &mut b[72] {
        s.append_value(&row.object_id);
    }
    i32_at!(73, row.periapsis_below_surface);
    i32_at!(74, row.plane_region);
    i32_at!(75, row.plane_disc_refusal);
    f64_at!(76, row.plane_center_1_km);
    f64_at!(77, row.plane_center_2_km);
    f64_at!(78, row.plane_radius_km);
    f64_at!(79, row.plane_axis_1_x);
    f64_at!(80, row.plane_axis_1_y);
    f64_at!(81, row.plane_axis_1_z);
    f64_at!(82, row.plane_axis_2_x);
    f64_at!(83, row.plane_axis_2_y);
    f64_at!(84, row.plane_axis_2_z);
    i32_at!(85, row.plane_state_point);
    f64_at!(86, row.plane_state_crossing_radius_au);
    f64_at!(87, row.plane_state_epoch_mjd_tdb);
    f64_at!(88, row.plane_state_x);
    f64_at!(89, row.plane_state_y);
    f64_at!(90, row.plane_state_z);
    f64_at!(91, row.plane_state_vx);
    f64_at!(92, row.plane_state_vy);
    f64_at!(93, row.plane_state_vz);
    Ok(())
}

const FIT_SUMMARY_PARQUET_FIELDS: [ParquetField; 69] = [
    ParquetField {
        name: "object_id",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "status",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "converged",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "iterations",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "n_obs",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "n_selected",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "rms_ra_arcsec",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "rms_dec_arcsec",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "reduced_chi2",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "fit_acceptable",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "extrapolation_acceptable",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "selection_fraction_ok",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "selection_fraction",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "selection_fraction_threshold",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "selected_arc_coverage_ok",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "selected_arc_days",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "selected_arc_fraction",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "selected_arc_fraction_threshold",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "trailing_gap_ok",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "trailing_gap_days",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "trailing_gap_threshold_days",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "fractional_sigma_a_ok",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "fractional_sigma_a",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "fractional_sigma_a_threshold",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "solve_for_width",
        data_type: DataType::Int32,
        nullable: false,
    },
    ParquetField {
        name: "error",
        data_type: DataType::Utf8,
        nullable: false,
    },
    ParquetField {
        name: "n_warnings",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "warnings",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "n_alternate_solutions",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_significance_test",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_significance_statistic",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_significance_critical",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "prior_outcome",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "rejection_schedule",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "n_geodesic_declines",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "n_nuisance_columns",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "n_tt_minus_ut1_offsets",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "residuals_acceptable",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "kept_coverage_ok",
        data_type: DataType::Boolean,
        nullable: false,
    },
    ParquetField {
        name: "kept_coverage",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "kept_coverage_threshold",
        data_type: DataType::Float64,
        nullable: false,
    },
    ParquetField {
        name: "non_grav_capture",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_delivered_model",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "cr_area_to_mass",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "cr_area_to_mass_sigma",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "weighting_table",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "sigma_policy",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "nightly_scheme",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "nightly_scope",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "nightly_gap_days",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "rejection",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "delivery",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "fit_epoch_mjd_tdb",
        data_type: DataType::Float64,
        nullable: true,
    },
    ParquetField {
        name: "transport_kind",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "transport_auto_basis",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "transport_climb",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "destruction_bodies",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "destruction_epochs_mjd_tdb",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "destruction_probabilities",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "destruction_probabilities_upper",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_model_source",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_model_comparison",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "non_grav_model_comparison_detail",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "gn_rescues",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "n_ladder_merges",
        data_type: DataType::Int64,
        nullable: true,
    },
    ParquetField {
        name: "ladder_merges",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "truncation_escalation",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "truncation_escalation_detail",
        data_type: DataType::Utf8,
        nullable: true,
    },
    ParquetField {
        name: "alternate_law_fit",
        data_type: DataType::Utf8,
        nullable: true,
    },
];

fn fit_summary_append(row: &FitSummaryRow, b: &mut [Builder]) -> Result<(), String> {
    macro_rules! str_at {
        ($idx:expr, $val:expr) => {
            if let Builder::Str(s) = &mut b[$idx] {
                s.append_value($val);
            }
        };
    }
    macro_rules! bool_at {
        ($idx:expr, $val:expr) => {
            if let Builder::Bool(x) = &mut b[$idx] {
                x.append_value($val);
            }
        };
    }
    macro_rules! i32_at {
        ($idx:expr, $val:expr) => {
            if let Builder::I32(i) = &mut b[$idx] {
                i.append_value($val);
            }
        };
    }
    macro_rules! f64_at {
        ($idx:expr, $val:expr) => {
            if let Builder::F64(f) = &mut b[$idx] {
                f.append_value($val);
            }
        };
    }
    str_at!(0, &row.object_id);
    str_at!(1, &row.status);
    bool_at!(2, row.converged);
    i32_at!(3, row.iterations);
    i32_at!(4, row.n_obs);
    i32_at!(5, row.n_selected);
    f64_at!(6, row.rms_ra_arcsec);
    f64_at!(7, row.rms_dec_arcsec);
    f64_at!(8, row.reduced_chi2);
    bool_at!(9, row.fit_acceptable);
    bool_at!(10, row.extrapolation_acceptable);
    bool_at!(11, row.selection_fraction_ok);
    f64_at!(12, row.selection_fraction);
    f64_at!(13, row.selection_fraction_threshold);
    bool_at!(14, row.selected_arc_coverage_ok);
    f64_at!(15, row.selected_arc_days);
    f64_at!(16, row.selected_arc_fraction);
    f64_at!(17, row.selected_arc_fraction_threshold);
    bool_at!(18, row.trailing_gap_ok);
    f64_at!(19, row.trailing_gap_days);
    f64_at!(20, row.trailing_gap_threshold_days);
    bool_at!(21, row.fractional_sigma_a_ok);
    f64_at!(22, row.fractional_sigma_a);
    f64_at!(23, row.fractional_sigma_a_threshold);
    i32_at!(24, row.solve_for_width);
    str_at!(25, &row.error);
    if let Builder::I64(i) = &mut b[26] {
        i.append_option(row.n_warnings);
    }
    if let Builder::Str(x) = &mut b[27] {
        x.append_option(row.warnings.as_deref());
    }
    if let Builder::I64(i) = &mut b[28] {
        i.append_option(row.n_alternate_solutions);
    }
    if let Builder::Str(x) = &mut b[29] {
        x.append_option(row.non_grav_significance_test.as_deref());
    }
    if let Builder::F64(x) = &mut b[30] {
        x.append_option(row.non_grav_significance_statistic);
    }
    if let Builder::F64(x) = &mut b[31] {
        x.append_option(row.non_grav_significance_critical);
    }
    if let Builder::Str(x) = &mut b[32] {
        x.append_option(row.prior_outcome.as_deref());
    }
    if let Builder::Str(x) = &mut b[33] {
        x.append_option(row.rejection_schedule.as_deref());
    }
    if let Builder::I64(i) = &mut b[34] {
        i.append_option(row.n_geodesic_declines);
    }
    if let Builder::I64(i) = &mut b[35] {
        i.append_option(row.n_nuisance_columns);
    }
    if let Builder::I64(i) = &mut b[36] {
        i.append_option(row.n_tt_minus_ut1_offsets);
    }
    bool_at!(37, row.residuals_acceptable);
    bool_at!(38, row.kept_coverage_ok);
    f64_at!(39, row.kept_coverage);
    f64_at!(40, row.kept_coverage_threshold);
    if let Builder::Str(x) = &mut b[41] {
        x.append_option(row.non_grav_capture.as_deref());
    }
    if let Builder::Str(x) = &mut b[42] {
        x.append_option(row.non_grav_delivered_model.as_deref());
    }
    if let Builder::F64(x) = &mut b[43] {
        x.append_option(row.cr_area_to_mass);
    }
    if let Builder::F64(x) = &mut b[44] {
        x.append_option(row.cr_area_to_mass_sigma);
    }
    if let Builder::Str(x) = &mut b[45] {
        x.append_option(row.weighting_table.as_deref());
    }
    if let Builder::Str(x) = &mut b[46] {
        x.append_option(row.sigma_policy.as_deref());
    }
    if let Builder::Str(x) = &mut b[47] {
        x.append_option(row.nightly_scheme.as_deref());
    }
    if let Builder::Str(x) = &mut b[48] {
        x.append_option(row.nightly_scope.as_deref());
    }
    if let Builder::F64(x) = &mut b[49] {
        x.append_option(row.nightly_gap_days);
    }
    if let Builder::Str(x) = &mut b[50] {
        x.append_option(row.rejection.as_deref());
    }
    if let Builder::Str(x) = &mut b[51] {
        x.append_option(row.delivery.as_deref());
    }
    if let Builder::F64(x) = &mut b[52] {
        x.append_option(row.fit_epoch_mjd_tdb);
    }
    if let Builder::Str(x) = &mut b[53] {
        x.append_option(row.transport_kind.as_deref());
    }
    if let Builder::Str(x) = &mut b[54] {
        x.append_option(row.transport_auto_basis.as_deref());
    }
    if let Builder::Str(x) = &mut b[55] {
        x.append_option(row.transport_climb.as_deref());
    }
    if let Builder::Str(x) = &mut b[56] {
        x.append_option(row.destruction_bodies.as_deref());
    }
    if let Builder::Str(x) = &mut b[57] {
        x.append_option(row.destruction_epochs_mjd_tdb.as_deref());
    }
    if let Builder::Str(x) = &mut b[58] {
        x.append_option(row.destruction_probabilities.as_deref());
    }
    if let Builder::Str(x) = &mut b[59] {
        x.append_option(row.destruction_probabilities_upper.as_deref());
    }
    if let Builder::Str(x) = &mut b[60] {
        x.append_option(row.non_grav_model_source.as_deref());
    }
    if let Builder::Str(x) = &mut b[61] {
        x.append_option(row.non_grav_model_comparison.as_deref());
    }
    if let Builder::Str(x) = &mut b[62] {
        x.append_option(row.non_grav_model_comparison_detail.as_deref());
    }
    if let Builder::I64(i) = &mut b[63] {
        i.append_option(row.gn_rescues);
    }
    if let Builder::I64(i) = &mut b[64] {
        i.append_option(row.n_ladder_merges);
    }
    if let Builder::Str(x) = &mut b[65] {
        x.append_option(row.ladder_merges.as_deref());
    }
    if let Builder::Str(x) = &mut b[66] {
        x.append_option(row.truncation_escalation.as_deref());
    }
    if let Builder::Str(x) = &mut b[67] {
        x.append_option(row.truncation_escalation_detail.as_deref());
    }
    if let Builder::Str(x) = &mut b[68] {
        x.append_option(row.alternate_law_fit.as_deref());
    }
    Ok(())
}

// ────────────────────────────────────────────────────────────────────
// Wrapper helpers: null-check, panic-catch, error propagation.
// ────────────────────────────────────────────────────────────────────

fn file_op<F>(path: *const c_char, out: *mut EmpyreanOrbitBatch, op: F) -> i32
where
    F: FnOnce(&Path, &mut EmpyreanOrbitBatch) -> Result<(), String>,
{
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() || out.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let path = match unsafe { CStr::from_ptr(path) }.to_str() {
            Ok(s) => Path::new(s).to_path_buf(),
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in path: {e}"));
                return -1;
            }
        };
        let out_ref = unsafe { &mut *out };
        *out_ref = EmpyreanOrbitBatch::empty();
        match op(&path, out_ref) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(&e);
                -2
            }
        }
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in I/O");
            -99
        }
    }
}

fn file_in_op<F>(path: *const c_char, batch: *const EmpyreanOrbitBatch, op: F) -> i32
where
    F: FnOnce(&Path, &EmpyreanOrbitBatch) -> Result<(), crate::joint::AbiError>,
{
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() || batch.is_null() {
            set_last_error("null pointer argument");
            return -1;
        }
        let path = match unsafe { CStr::from_ptr(path) }.to_str() {
            Ok(s) => Path::new(s).to_path_buf(),
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in path: {e}"));
                return -1;
            }
        };
        // A malformed packed-joint wire row at this file-write boundary is the
        // SAME refusal as at a direct push, so it returns the same per-variant
        // code (−40…−49) carried on the `AbiError`; any other op error keeps
        // the writer's own default (−2).
        match op(&path, unsafe { &*batch }) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(&e.message);
                e.code.unwrap_or(-2)
            }
        }
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in I/O");
            -99
        }
    }
}

fn array_in_op<T, F>(path: *const c_char, array: *const T, n: usize, op: F) -> i32
where
    F: FnOnce(&Path, &[T]) -> Result<(), String>,
{
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() {
            set_last_error("null path argument");
            return -1;
        }
        let path = match unsafe { CStr::from_ptr(path) }.to_str() {
            Ok(s) => Path::new(s).to_path_buf(),
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 in path: {e}"));
                return -1;
            }
        };
        let slice = if n == 0 || array.is_null() {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(array, n) }
        };
        match op(&path, slice) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(&e);
                -2
            }
        }
    }));
    match result {
        Ok(c) => c,
        Err(_) => {
            set_last_error("panic in I/O");
            -99
        }
    }
}

// Reference imports: `int_to_frame` / `int_to_representation` /
// `frame_to_int` / `representation_to_int` are part of the conversion
// boundary used elsewhere in this module via `coordinate_state_to_*`;
// keeping the imports avoids accidental drift when the row schemas grow
// to handle non-Cartesian or non-ICRF cases.
#[allow(dead_code)]
fn _suppress_unused() {
    let _ = int_to_frame(0);
    let _ = int_to_representation(0);
    let _ = frame_to_int as fn(_) -> _;
    let _ = representation_to_int as fn(_) -> _;
    let _ = std::mem::size_of::<DynamicalEvent>();
}

#[cfg(test)]
mod residual_writer_tests {
    use super::*;
    use crate::od::EmpyreanObservationResult;

    /// The 4-byte obs-code field is read back in full: a 4-character code
    /// (no terminator) returns all four characters; a shorter code is read
    /// up to its NUL. This is the read side of the query / ephemeris-entry
    /// carrier. (Narrowing the reader to a 3-byte prefix reddens this.)
    #[test]
    fn obs_code_bytes_to_string_reads_the_full_four_byte_field() {
        assert_eq!(obs_code_bytes_to_string(b"W68a"), "W68a");
        assert_eq!(obs_code_bytes_to_string(b"703\0"), "703");
        assert_eq!(obs_code_bytes_to_string(b"W68\0"), "W68");
    }

    /// Every field the residual surface carries, by wire name. This list
    /// is the contract: it is written out here independently of
    /// [`RESIDUAL_COLUMNS`], so dropping a column from the schema fails
    /// the test rather than quietly shortening the file.
    const EXPECTED_COLUMNS: [&str; 56] = [
        "object_id",
        "obs_id",
        "obs_code",
        "ast_cat",
        "epoch_mjd_tdb",
        "ra_residual_arcsec",
        "dec_residual_arcsec",
        "chi2",
        "dof",
        "probability",
        "selected",
        "residual_cov_ra",
        "residual_cov_dec",
        "residual_cov_corr",
        "rejection_reason",
        "rejection_criterion",
        "rejection_threshold",
        "rejection_effective_threshold",
        "rejection_information_loss",
        "cooks_distance",
        "leverage",
        "fractional_information",
        "along_track_arcsec",
        "cross_track_arcsec",
        "along_track_error_arcsec",
        "cross_track_error_arcsec",
        "track_position_angle_deg",
        "influence_information_loss",
        "along_cross_covariance_arcsec2",
        "radar_residual",
        "radar_chi2",
        "radar_probability",
        "radar_variance",
        "radar_dof",
        "has_radar",
        "radar_kind",
        "noise_model",
        "noise_model_nu",
        "robust_weight",
        "sigma_ra_used_arcsec",
        "sigma_dec_used_arcsec",
        "sigma_eff_ra_arcsec",
        "sigma_eff_dec_arcsec",
        "sigma_source",
        "sigma_scale_applied",
        "type_reading",
        "radar_minimal_detectable_bias",
        "radar_set_statistic",
        "not_debiased",
        "rms_time_s",
        "stamp_resolution_s",
        "sigma_ra_pre_timing_arcsec",
        "sigma_dec_pre_timing_arcsec",
        "sigma_radar_pre_timing",
        "time_scale",
        "obs_time_mjd",
    ];

    pub(super) fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "empyrean-residual-writer-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&d).expect("create temp dir");
        d
    }

    /// One optical row with a rejection decision and a NaN in a field
    /// that is genuinely not computable, plus one radar row.
    fn sample_rows() -> Vec<EmpyreanObservationResult> {
        let mut optical: EmpyreanObservationResult = unsafe { std::mem::zeroed() };
        optical.obs_id = crate::od::alloc_cstring_for_test("obs-1");
        optical.object_id = crate::od::alloc_cstring_for_test("2024 YR4");
        optical.obs_code = *b"703\0";
        optical.ast_cat = crate::od::alloc_cstring_for_test("Gaia3");
        optical.epoch_mjd_tdb = 60320.5;
        optical.ra_residual_arcsec = 0.31;
        optical.dec_residual_arcsec = -0.12;
        optical.chi2 = 1.4;
        optical.dof = 2;
        optical.probability = 0.49;
        optical.selected = 1;
        optical.rejection_reason = crate::od::EMPYREAN_REJECTION_CHI_SQUARED;
        optical.rejection_criterion = 9.1;
        optical.rejection_threshold = 8.0;
        // No AT/CT decomposition available for this row.
        optical.along_track_arcsec = f64::NAN;
        optical.cross_track_arcsec = f64::NAN;
        optical.radar_residual = f64::NAN;
        optical.radar_chi2 = f64::NAN;
        optical.radar_probability = f64::NAN;
        optical.radar_variance = f64::NAN;

        let mut radar: EmpyreanObservationResult = unsafe { std::mem::zeroed() };
        radar.obs_id = crate::od::alloc_cstring_for_test("obs-2");
        radar.object_id = crate::od::alloc_cstring_for_test("2024 YR4");
        radar.obs_code = *b"251\0";
        radar.epoch_mjd_tdb = 60321.0;
        radar.ra_residual_arcsec = f64::NAN;
        radar.dec_residual_arcsec = f64::NAN;
        radar.chi2 = 0.8;
        radar.has_radar = 1;
        radar.radar_kind = crate::od::EMPYREAN_RADAR_KIND_DOPPLER;
        radar.radar_residual = -0.4;
        radar.radar_dof = 1;
        radar.rejection_reason = crate::od::EMPYREAN_REJECTION_ACCEPTED;

        vec![optical, radar]
    }

    fn write_all(dir: &std::path::Path, rows: &[EmpyreanObservationResult]) {
        write_residual_rows_parquet(
            &dir.join("r.parquet"),
            &residuals_to_rows(rows).expect("rows"),
        )
        .expect("parquet");
        write_residual_rows_csv(&dir.join("r.csv"), &residuals_to_rows(rows).expect("rows"))
            .expect("csv");
        write_residual_rows_json(&dir.join("r.json"), &residuals_to_rows(rows).expect("rows"))
            .expect("json");
    }

    fn parquet_columns(path: &std::path::Path) -> Vec<String> {
        let file = File::open(path).expect("open parquet");
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet reader");
        reader
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    fn csv_columns(path: &std::path::Path) -> Vec<String> {
        let text = std::fs::read_to_string(path).expect("read csv");
        text.lines()
            .next()
            .expect("header")
            .split(',')
            .map(|s| s.to_string())
            .collect()
    }

    fn json_rows(path: &std::path::Path) -> Vec<serde_json::Map<String, serde_json::Value>> {
        let text = std::fs::read_to_string(path).expect("read json");
        let v: Vec<serde_json::Value> = serde_json::from_str(&text).expect("parse json");
        v.into_iter()
            .map(|x| x.as_object().expect("object row").clone())
            .collect()
    }

    /// The whole in-memory residual surface reaches disk. A projection
    /// is what this replaced: five columns out of thirty-six.
    #[test]
    fn every_residual_field_reaches_disk() {
        let dir = tmp_dir("all-fields");
        let rows = sample_rows();
        write_all(&dir, &rows);

        assert_eq!(
            csv_columns(&dir.join("r.csv")),
            EXPECTED_COLUMNS.to_vec(),
            "the CSV schema is the full residual surface, in order"
        );
        // The schema table and the expectation list agree, so neither can
        // drift alone.
        let from_table: Vec<&str> = RESIDUAL_COLUMNS.iter().map(|c| c.name).collect();
        assert_eq!(from_table, EXPECTED_COLUMNS.to_vec());

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Parquet, CSV, and JSON describe the same rows with the same
    /// columns. Format-specific value encodings are allowed; the column
    /// set is not.
    #[test]
    fn all_three_formats_emit_the_same_columns() {
        let dir = tmp_dir("parity");
        let rows = sample_rows();
        write_all(&dir, &rows);

        let pq = parquet_columns(&dir.join("r.parquet"));
        let csv = csv_columns(&dir.join("r.csv"));
        let json = json_rows(&dir.join("r.json"));

        assert_eq!(pq, csv, "parquet and CSV must carry the same columns");
        assert_eq!(json.len(), rows.len(), "one JSON object per row");
        for row in &json {
            let mut names: Vec<&str> = row.keys().map(|s| s.as_str()).collect();
            names.sort_unstable();
            let mut expected: Vec<&str> = csv.iter().map(|s| s.as_str()).collect();
            expected.sort_unstable();
            assert_eq!(names, expected, "JSON must carry the same columns");
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A non-computable number is NaN in CSV (which has no null) and
    /// `null` in JSON (which has no NaN). Both mean "not computable",
    /// neither is ever written as `0.0`.
    #[test]
    fn non_computable_numbers_encode_per_format_never_as_zero() {
        let dir = tmp_dir("nan");
        let rows = sample_rows();
        write_all(&dir, &rows);

        let csv_text = std::fs::read_to_string(dir.join("r.csv")).expect("read csv");
        let header = csv_columns(&dir.join("r.csv"));
        let at_idx = header
            .iter()
            .position(|c| c == "along_track_arcsec")
            .expect("column present");
        let first_data = csv_text.lines().nth(1).expect("a data row");
        assert_eq!(
            first_data.split(',').nth(at_idx),
            Some("NaN"),
            "CSV keeps the literal NaN\n{csv_text}"
        );

        let json = json_rows(&dir.join("r.json"));
        assert!(
            json[0]["along_track_arcsec"].is_null(),
            "JSON encodes NaN as null: {}",
            json[0]["along_track_arcsec"]
        );
        assert!(!json[0]["along_track_arcsec"].is_number());

        std::fs::remove_dir_all(&dir).ok();
    }

    /// The rejection code is written as its name, so the attribution
    /// taxonomy is readable without a lookup table, and the radar
    /// discriminator never labels an optical row.
    #[test]
    fn rejection_reason_and_radar_kind_are_written_as_names() {
        let dir = tmp_dir("names");
        let rows = sample_rows();
        write_all(&dir, &rows);

        let json = json_rows(&dir.join("r.json"));
        assert_eq!(json[0]["rejection_reason"], "chi_squared");
        assert_eq!(json[1]["rejection_reason"], "accepted");
        // Optical row: no radar, so no kind is claimed.
        assert_eq!(json[0]["has_radar"], false);
        assert_eq!(json[0]["radar_kind"], "");
        assert_eq!(json[1]["has_radar"], true);
        assert_eq!(json[1]["radar_kind"], "doppler");
        // The grouping key survives to every row.
        assert_eq!(json[0]["object_id"], "2024 YR4");
        assert_eq!(json[1]["object_id"], "2024 YR4");

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A one-orbit batch with a populated covariance, for the orbit
    /// writers.
    fn sample_orbit_batch() -> EmpyreanOrbitBatch {
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = CoordinateState {
            epoch_mjd_tdb: 60320.0,
            elements: [1.1, 0.2, 0.03, -0.004, 0.017, 0.0006],
            covariance: {
                let mut c = [[0.0f64; 6]; 6];
                for (i, row) in c.iter_mut().enumerate() {
                    row[i] = 1.0e-9 * (i as f64 + 1.0);
                }
                c
            },
            has_covariance: 1,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 0,
            origin: 10,
        };
        orbit.non_grav_dt = f64::NAN;
        orbit.h_mag = f64::NAN;
        orbit.slope1 = f64::NAN;
        orbit.slope2 = f64::NAN;

        let id = crate::od::alloc_cstring_for_test("test-orbit");
        let orbits = Box::into_raw(Box::new(orbit));
        let ids = Box::into_raw(Box::new(id));
        let object_ids = Box::into_raw(Box::new(std::ptr::null_mut::<c_char>()));
        EmpyreanOrbitBatch {
            orbits,
            orbit_ids: ids,
            object_ids,
            num_orbits: 1,
        }
    }

    /// Both orbit writers carry the state covariance; neither is the
    /// covariance-free projection CSV once was, when `--format csv`
    /// silently discarded the uncertainty the whole engine exists to
    /// propagate.
    ///
    /// The two schemas are the engine's own and differ by design in
    /// 0.11.0: parquet carries the packed joint wire (`cov_tri`, the
    /// layout bitsets, and the full second-order / mixture / Monte-Carlo
    /// metadata), while CSV carries the explicit lower-triangle cells
    /// (`covt_00`..`covt_55`) with the core tags. So this pins that each
    /// FORMAT carries a real covariance, not a column-set parity the
    /// engine never promised. (A CSV write of a joint carrying
    /// solved-parameter axes is refused upstream by name; the
    /// packed-joint round-trip contract tests exercise that.)
    #[test]
    fn orbit_csv_and_parquet_both_carry_the_covariance() {
        let dir = tmp_dir("orbit-parity");
        let batch = sample_orbit_batch();
        let pq_path = dir.join("o.parquet");
        let csv_path = dir.join("o.csv");
        let c_pq = CString::new(pq_path.display().to_string()).unwrap();
        let c_csv = CString::new(csv_path.display().to_string()).unwrap();

        let rc_pq = unsafe { empyrean_orbits_write_parquet(c_pq.as_ptr(), &batch) };
        let rc_csv = unsafe { empyrean_orbits_write_csv(c_csv.as_ptr(), &batch) };
        assert_eq!(rc_pq, 0, "parquet write");
        assert_eq!(rc_csv, 0, "csv write");

        let pq_cols = parquet_columns(&pq_path);
        let csv_cols = csv_columns(&csv_path);

        // Each format carries a real covariance. Parquet carries the packed
        // joint triangle `cov_tri`; CSV carries the explicit lower-triangle
        // cells `covt_00`..`covt_55`. The column SETS legitimately differ
        // (parquet additionally carries the layout bitsets and the
        // second-order / mixture / Monte-Carlo metadata CSV omits), so this
        // asserts presence of the covariance in each, not set equality.
        assert!(
            pq_cols.iter().any(|c| c == "cov_tri"),
            "parquet carries the packed joint triangle: {pq_cols:?}"
        );
        assert!(
            csv_cols.iter().any(|c| c == "covt_00"),
            "CSV carries the state covariance cells: {csv_cols:?}"
        );

        // The covariance actually reached the CSV, with a value.
        let text = std::fs::read_to_string(&csv_path).expect("read csv");
        let first = text.lines().nth(1).expect("a data row");
        let idx = csv_cols
            .iter()
            .position(|c| c == "covt_00")
            .expect("covt_00 column");
        let cell = first.split(',').nth(idx).expect("covt_00 cell");
        assert!(
            cell.parse::<f64>().is_ok_and(|v| v > 0.0),
            "CSV must carry a real covariance, got {cell:?}"
        );

        std::fs::remove_dir_all(&dir).ok();
        unsafe { empyrean_orbits_batch_free(&batch as *const _ as *mut _) };
    }

    /// Every rejection code maps to a distinct name; a collision would
    /// merge two causes in the attribution census.
    #[test]
    fn rejection_reason_names_are_distinct() {
        let codes = [
            crate::od::EMPYREAN_REJECTION_ACCEPTED,
            crate::od::EMPYREAN_REJECTION_CHI_SQUARED,
            crate::od::EMPYREAN_REJECTION_SIGMA_CLIP,
            crate::od::EMPYREAN_REJECTION_ADAPTIVE,
            crate::od::EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY,
            crate::od::EMPYREAN_REJECTION_CMC2003,
            crate::od::EMPYREAN_REJECTION_RADAR_UNSUPPORTED,
            crate::od::EMPYREAN_REJECTION_OCCULTATION_UNSUPPORTED,
            crate::od::EMPYREAN_REJECTION_OUTSIDE_ARC,
            crate::od::EMPYREAN_REJECTION_NON_FINITE_CHI2,
            crate::od::EMPYREAN_REJECTION_MISSING_JACOBIAN,
            crate::od::EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING,
            crate::od::EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED,
            crate::od::EMPYREAN_REJECTION_NEVER_ABSORBED,
            crate::od::EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED,
            crate::od::EMPYREAN_REJECTION_BLUNDER,
            crate::od::EMPYREAN_REJECTION_DEPRECATED_OBSERVATION,
            crate::od::EMPYREAN_REJECTION_NOT_EVALUATED,
        ];
        let mut names: Vec<String> = codes
            .iter()
            .map(|c| rejection_reason_str(*c).into_owned())
            .collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "each code needs its own name");
        assert!(
            names.iter().all(|n| !n.starts_with("unknown_")),
            "every published code has a name of its own: {names:?}"
        );
    }

    /// A code the build does not name is written as unknown with its
    /// number, never as `not_evaluated`; `-1` stays `not_evaluated`.
    #[test]
    fn an_unknown_rejection_code_is_written_as_unknown_with_its_number() {
        assert_eq!(rejection_reason_str(99), "unknown_99");
        assert_eq!(rejection_reason_str(3), "unknown_3");
        assert_eq!(rejection_reason_str(-7), "unknown_-7");
        assert_eq!(
            rejection_reason_str(crate::od::EMPYREAN_REJECTION_NOT_EVALUATED),
            "not_evaluated"
        );
        assert_eq!(rejection_reason_str(15), "per_observation_site_required");
    }
}

// DELETED (0.11.0): module `orbit_file_joint_tests` (`bordered_batch`,
// `a_bordered_orbit_round_trips_through_parquet_with_its_3x3`,
// `a_border_reaching_the_batch_without_its_3x3_is_impossible`,
// `an_orbit_read_from_parquet_propagates`). It built a state+Marsden joint
// through the removed `CoordinateState` border + `EmpyreanOrbit`
// `has_non_grav_covariance`/`non_grav_covariance` C fields and
// `ExtendedCovariance`/`coordinates_with_extended`. RULING-REMOVED:
// `a_border_reaching_the_batch_without_its_3x3_is_impossible` pinned the
// border/3x3 belt-and-braces, which no longer exists (the packed joint is
// ONE atomic matrix: a border cannot reach a batch without its block).
// LIVE SUCCESSOR for the lead to re-add on the FILE seam: write an orbit
// whose `covariance` is a width-9 Marsden joint to parquet, read it back,
// assert layout_present/width/tri survive, and that it propagates; the
// parquet dual of the packed-joint push round-trip ruling test.

#[cfg(test)]
mod photometry_batch_tests {
    use super::residual_writer_tests::tmp_dir;
    use super::*;

    /// The 3×3 the fixture carries: a real HG fit's shape, with the
    /// strong negative H-G correlation such fits produce, so a
    /// transposed or partially-copied round trip is visible.
    const PHOT_COV: [[f64; 3]; 3] = [
        [0.0900, -0.0042, 0.0],
        [-0.0042, 0.0025, 0.0],
        [0.0, 0.0, 0.0],
    ];

    /// A one-orbit batch carrying HG photometry with its 3×3.
    fn photometric_batch() -> EmpyreanOrbitBatch {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = CoordinateState {
            epoch_mjd_tdb: 60320.0,
            elements: [1.1, 0.2, 0.03, -0.004, 0.017, 0.0006],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 0,
            origin: 10,
        };
        orbit.non_grav_dt = f64::NAN;
        orbit.phot_system = crate::propagate::EMPYREAN_PHASE_FUNCTION_HG;
        orbit.h_mag = 19.7;
        orbit.slope1 = 0.15;
        orbit.slope2 = 0.0;
        orbit.has_phot_covariance = 1;
        orbit.phot_covariance = PHOT_COV;

        let id = crate::od::alloc_cstring_for_test("photometric-orbit");
        EmpyreanOrbitBatch {
            orbits: Box::into_raw(Box::new(orbit)),
            orbit_ids: Box::into_raw(Box::new(id)),
            object_ids: Box::into_raw(Box::new(std::ptr::null_mut::<c_char>())),
            num_orbits: 1,
        }
    }

    /// A one-orbit batch built the `memset(0)` way, with only the state
    /// filled in, no photometry of any kind.
    fn zero_initialized_batch() -> EmpyreanOrbitBatch {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = CoordinateState {
            epoch_mjd_tdb: 60320.0,
            elements: [1.1, 0.2, 0.03, -0.004, 0.017, 0.0006],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 0,
            origin: 10,
        };
        // The three NaN sentinels a C caller sets for "absent"; leaving
        // them zero is a separate (pre-existing) question, and this test
        // is about photometry.
        orbit.non_grav_dt = f64::NAN;

        let id = crate::od::alloc_cstring_for_test("zero-init-orbit");
        EmpyreanOrbitBatch {
            orbits: Box::into_raw(Box::new(orbit)),
            orbit_ids: Box::into_raw(Box::new(id)),
            object_ids: Box::into_raw(Box::new(std::ptr::null_mut::<c_char>())),
            num_orbits: 1,
        }
    }

    fn assert_photometry_survived(got: &EmpyreanOrbit, what: &str) {
        assert_eq!(
            got.phot_system,
            crate::propagate::EMPYREAN_PHASE_FUNCTION_HG,
            "{what}: the phase function must survive"
        );
        assert!(
            (got.h_mag - 19.7).abs() < 1e-12,
            "{what}: H must survive (got {})",
            got.h_mag
        );
        assert!(
            (got.slope1 - 0.15).abs() < 1e-12,
            "{what}: the slope must survive (got {})",
            got.slope1
        );
        assert_eq!(
            got.has_phot_covariance, 1,
            "{what}: the photometric 3×3 must survive"
        );
        for (i, (got_row, want_row)) in got.phot_covariance.iter().zip(PHOT_COV).enumerate() {
            for (j, (g, w)) in got_row.iter().zip(want_row).enumerate() {
                assert!(
                    (g - w).abs() < 1e-15,
                    "{what}: phot_covariance[{i}][{j}] must round-trip exactly"
                );
            }
        }
    }

    /// The in-memory marshal pair, both directions in one call.
    ///
    /// This FAILS on the pre-fix code at BOTH ends: `batch_to_orbits`
    /// never called `set_photometric_params` at all (so nothing reached
    /// the engine `Orbits`), and `orbits_to_batch` dropped
    /// `ph.covariance` on the way back out.
    #[test]
    fn photometry_and_its_covariance_round_trip_through_the_marshal_pair() {
        let batch = photometric_batch();
        let orbits = batch_to_orbits(&batch).expect("batch → orbits");

        let ph = orbits
            .photometric_params(0)
            .expect("batch_to_orbits must attach photometry, not drop it");
        assert!((ph.h() - 19.7).abs() < 1e-12);
        assert_eq!(
            ph.covariance,
            Some(PHOT_COV),
            "the 3×3 must reach the engine orbit, this is the input that makes \
             magnitude_uncertainty's σ_photo term reachable at all"
        );

        let back = orbits_to_batch(&orbits).expect("orbits → batch");
        assert_photometry_survived(unsafe { &*back.orbits }, "marshal pair");

        unsafe { empyrean_orbits_batch_free(&back as *const _ as *mut _) };
        unsafe { empyrean_orbits_batch_free(&batch as *const _ as *mut _) };
    }

    /// Both engine orbit-file formats carry photometry + its covariance.
    ///
    /// The write side is what `batch_to_orbits` used to break: the CSV
    /// writer's own doc claims to carry photometry, and it wrote NULL.
    #[test]
    fn photometry_and_its_covariance_round_trip_through_parquet_and_csv() {
        for (label, ext, write, read) in [
            (
                "parquet",
                "parquet",
                empyrean_orbits_write_parquet
                    as unsafe extern "C" fn(*const c_char, *const EmpyreanOrbitBatch) -> i32,
                empyrean_orbits_read_parquet
                    as unsafe extern "C" fn(*const c_char, *mut EmpyreanOrbitBatch) -> i32,
            ),
            (
                "csv",
                "csv",
                empyrean_orbits_write_csv
                    as unsafe extern "C" fn(*const c_char, *const EmpyreanOrbitBatch) -> i32,
                empyrean_orbits_read_csv
                    as unsafe extern "C" fn(*const c_char, *mut EmpyreanOrbitBatch) -> i32,
            ),
        ] {
            let dir = tmp_dir(&format!("photometric-{label}"));
            let path = dir.join(format!("photometric.{ext}"));
            let c_path = CString::new(path.display().to_string()).unwrap();

            let written = photometric_batch();
            let rc = unsafe { write(c_path.as_ptr(), &written) };
            let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
            assert_eq!(rc, 0, "{label}: writing must succeed: {err}");

            let mut read_back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
            let rc = unsafe { read(c_path.as_ptr(), &mut read_back) };
            let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
            assert_eq!(rc, 0, "{label}: reading back must succeed: {err}");
            assert_eq!(read_back.num_orbits, 1);

            assert_photometry_survived(unsafe { &*read_back.orbits }, label);

            unsafe { empyrean_orbits_batch_free(&mut read_back) };
            unsafe { empyrean_orbits_batch_free(&written as *const _ as *mut _) };
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    /// Absence survives the write path too.
    ///
    /// `EmpyreanOrbit o = {0}` names a phase function (HG is 0) with a
    /// finite H (0.0), so the moment `batch_to_orbits` started attaching
    /// photometry, a zero-initialized orbit began WRITING HG H = 0 into
    /// orbit files, an absolute magnitude ~20 mag too bright, in a file
    /// that previously carried NULL and that reads back as fact.
    ///
    /// FAILS with `phot_system == HG` and `h_mag == 0.0` on the
    /// finite-only presence predicate.
    #[test]
    fn a_zero_initialized_orbit_writes_no_photometry() {
        let dir = tmp_dir("photometric-zero-init");
        let path = dir.join("zero-init.parquet");
        let c_path = CString::new(path.display().to_string()).unwrap();

        // Zero-init, state filled in, photometry never touched, the
        // idiom `EmpyreanOrbit`'s own docs present as supported.
        let written = zero_initialized_batch();
        assert_eq!(
            unsafe { (*written.orbits).phot_system },
            crate::propagate::EMPYREAN_PHASE_FUNCTION_HG,
            "the trap this guards: memset(0) leaves phot_system naming HG"
        );

        let rc = unsafe { empyrean_orbits_write_parquet(c_path.as_ptr(), &written) };
        let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
        assert_eq!(rc, 0, "writing must succeed: {err}");

        let mut read_back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        let rc = unsafe { empyrean_orbits_read_parquet(c_path.as_ptr(), &mut read_back) };
        let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
        assert_eq!(rc, 0, "reading back must succeed: {err}");
        assert_eq!(read_back.num_orbits, 1);

        let got = unsafe { &*read_back.orbits };
        assert_eq!(
            got.phot_system,
            crate::propagate::EMPYREAN_PHASE_FUNCTION_NONE,
            "an orbit that was never given photometry must read back with none, not with \
             a fabricated HG H = 0"
        );
        assert_eq!(
            got.has_phot_covariance, 0,
            "and no photometric covariance either"
        );

        unsafe { empyrean_orbits_batch_free(&mut read_back) };
        unsafe { empyrean_orbits_batch_free(&written as *const _ as *mut _) };
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod ephemeris_cov_kind_writer_tests {
    use super::residual_writer_tests::tmp_dir;
    use super::*;
    use arrow::array::Int32Array;

    /// The 21 ephemeris columns that predate the `cov_kind` append, in order.
    /// The writers must grow only at the tail, so a reader of an older file
    /// still parses every one of these by name and position.
    const PRIOR_EPHEMERIS_COLUMNS: [&str; 21] = [
        "orbit_id",
        "obs_code",
        "epoch_mjd_tdb",
        "ra_deg",
        "dec_deg",
        "rho_au",
        "vrho_au_day",
        "vra_deg_day",
        "vdec_deg_day",
        "light_time_days",
        "phase_angle_deg",
        "elongation_deg",
        "heliocentric_distance_au",
        "mag",
        "mag_sigma",
        "zenith_angle_deg",
        "azimuth_deg",
        "hour_angle_deg",
        "lunar_elongation_deg",
        "position_angle_deg",
        "sky_rate_deg_day",
    ];

    /// A zeroed ephemeris entry carrying a chosen covariance-kind wire value.
    fn entry(epoch: f64, cov_kind: u8) -> EmpyreanEphemerisEntry {
        let mut e: EmpyreanEphemerisEntry = unsafe { std::mem::zeroed() };
        e.epoch_mjd_tdb = epoch;
        e.ra_deg = 123.5;
        e.dec_deg = -4.25;
        e.cov_kind = cov_kind;
        e
    }

    /// An infinity in an ephemeris row is written as an infinity in parquet
    /// and CSV, and refused by name in JSON, which cannot hold one.
    #[test]
    fn an_infinity_is_written_as_one_or_refused_by_name() {
        let dir = tmp_dir("eph_inf");
        let mut hi = entry(61000.0, 0);
        hi.mag = f64::INFINITY;
        let mut lo = entry(61001.0, 0);
        lo.elongation_deg = f64::NEG_INFINITY;
        let entries = [hi, lo];
        let path =
            |ext: &str| CString::new(dir.join(format!("e.{ext}")).to_str().unwrap()).unwrap();
        let (pq, cs, js) = (path("parquet"), path("csv"), path("json"));
        assert_eq!(
            unsafe { empyrean_ephemeris_write_parquet(pq.as_ptr(), entries.as_ptr(), 2) },
            0
        );
        assert_eq!(
            unsafe { empyrean_ephemeris_write_csv(cs.as_ptr(), entries.as_ptr(), 2) },
            0
        );
        let text = std::fs::read_to_string(dir.join("e.csv")).unwrap();
        let header: Vec<&str> = text.lines().next().unwrap().split(',').collect();
        let mag_at = header.iter().position(|h| *h == "mag").unwrap();
        let el_at = header.iter().position(|h| *h == "elongation_deg").unwrap();
        let rows: Vec<Vec<&str>> = text
            .lines()
            .skip(1)
            .map(|l| l.split(',').collect())
            .collect();
        assert_eq!(rows[0][mag_at], "inf");
        assert_eq!(rows[1][el_at], "-inf");
        let file = File::open(dir.join("e.parquet")).unwrap();
        let mut reader =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .build()
                .unwrap();
        let batch = reader.next().unwrap().unwrap();
        let col = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Float64Array>()
                .unwrap()
                .clone()
        };
        assert_eq!(col("mag").value(0), f64::INFINITY);
        assert_eq!(col("elongation_deg").value(1), f64::NEG_INFINITY);

        let code = unsafe { empyrean_ephemeris_write_json(js.as_ptr(), entries.as_ptr(), 2) };
        assert_ne!(code, 0, "JSON cannot hold an infinity");
        let msg = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            msg.contains("row 0") && msg.contains("column mag") && msg.contains("inf"),
            "{msg}"
        );
        assert!(
            !dir.join("e.json").exists(),
            "no half-written JSON file is left"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The ephemeris files carry the object id and the sky covariance, in
    /// every format, null (empty) where the row has none, never a zero.
    ///
    /// Mutation: leaving `object_id` or the covariance out of `ephemeris_to_rows`
    /// drops the values and every assertion below goes red.
    #[test]
    fn the_object_id_and_the_sky_covariance_reach_every_file() {
        let dir = tmp_dir("ephemeris-sky-cov");
        let object = std::ffi::CString::new("obj-7").unwrap();
        let mut with = entry(60000.0, 0);
        with.has_covariance = 1;
        for i in 0..6 {
            for j in 0..6 {
                with.covariance[i][j] = (10 * i + j) as f64 + 0.5;
            }
        }
        with.object_id = object.as_ptr() as *mut std::ffi::c_char;
        let without = entry(60001.0, 0);
        let entries = [with, without];

        let pq = dir.join("e.parquet");
        let js = dir.join("e.json");
        let cs = dir.join("e.csv");
        let c = |p: &std::path::Path| std::ffi::CString::new(p.to_str().unwrap()).unwrap();
        let (c_pq, c_js, c_cs) = (c(&pq), c(&js), c(&cs));
        unsafe {
            assert_eq!(
                empyrean_ephemeris_write_parquet(c_pq.as_ptr(), entries.as_ptr(), 2),
                0
            );
            assert_eq!(
                empyrean_ephemeris_write_json(c_js.as_ptr(), entries.as_ptr(), 2),
                0
            );
            assert_eq!(
                empyrean_ephemeris_write_csv(c_cs.as_ptr(), entries.as_ptr(), 2),
                0
            );
        }
        // Lower triangle of the 6x6, row by row: cell (3, 1) is 31.5.
        let json: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(&js).unwrap()).unwrap();
        assert_eq!(json[0]["object_id"], "obj-7");
        assert_eq!(json[0]["sky_cov_31"], 31.5);
        assert_eq!(json[0]["sky_cov_55"], 55.5);
        assert!(json[1]["object_id"].is_null());
        assert!(
            json[1]["sky_cov_31"].is_null(),
            "no covariance is null, not 0"
        );

        let mut rdr = csv::Reader::from_path(&cs).unwrap();
        let header: Vec<String> = rdr.headers().unwrap().iter().map(String::from).collect();
        let at = |n: &str| header.iter().position(|h| h == n).unwrap();
        let rows: Vec<csv::StringRecord> = rdr.records().map(|r| r.unwrap()).collect();
        assert_eq!(&rows[0][at("object_id")], "obj-7");
        assert_eq!(&rows[0][at("sky_cov_31")], "31.5");
        assert_eq!(&rows[1][at("object_id")], "");
        assert_eq!(&rows[1][at("sky_cov_31")], "");

        let file = File::open(&pq).unwrap();
        let mut reader =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                .unwrap()
                .build()
                .unwrap();
        let batch = reader.next().unwrap().unwrap();
        let col = batch
            .column(batch.schema().index_of("sky_cov_31").unwrap())
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(col.value(0), 31.5);
        assert!(arrow::array::Array::is_null(col, 1));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Each writer carries a per-row `cov_kind` column that round-trips
    /// through the matching reader, and the file schemas grow ONLY by that
    /// appended column: the 21 prior columns keep their names and order.
    ///
    /// Mutation: dropping the `cov_kind` field from `EphemerisRow` /
    /// `EPHEMERIS_PARQUET_FIELDS` / `ephemeris_append` drops the column and
    /// every `cov_kind` lookup below goes red.
    #[test]
    fn each_writer_carries_cov_kind_appended_and_round_trips() {
        let dir = tmp_dir("ephemeris-cov-kind");
        // Linear, SecondOrder, Mixture, three distinct wire codes.
        let entries = [entry(60000.0, 0), entry(60001.0, 1), entry(60002.0, 3)];
        let expected: Vec<i32> = vec![0, 1, 3];

        let pq = dir.join("e.parquet");
        let js = dir.join("e.json");
        let cs = dir.join("e.csv");
        let c_pq = std::ffi::CString::new(pq.to_str().unwrap()).unwrap();
        let c_js = std::ffi::CString::new(js.to_str().unwrap()).unwrap();
        let c_cs = std::ffi::CString::new(cs.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe {
                empyrean_ephemeris_write_parquet(c_pq.as_ptr(), entries.as_ptr(), entries.len())
            },
            0
        );
        assert_eq!(
            unsafe {
                empyrean_ephemeris_write_json(c_js.as_ptr(), entries.as_ptr(), entries.len())
            },
            0
        );
        assert_eq!(
            unsafe { empyrean_ephemeris_write_csv(c_cs.as_ptr(), entries.as_ptr(), entries.len()) },
            0
        );

        // Parquet: the schema is the 21 prior columns in order, then cov_kind,
        // and the Int32 column carries the per-row kinds.
        let file = File::open(&pq).expect("open parquet");
        let mut reader =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("parquet reader")
                .build()
                .expect("build reader");
        let batch = reader.next().expect("one batch").expect("batch ok");
        let names: Vec<String> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            &names[..21],
            &PRIOR_EPHEMERIS_COLUMNS,
            "the 21 prior columns keep their names and order"
        );
        assert_eq!(
            names[21], "cov_kind",
            "cov_kind keeps its position after the 21 prior columns"
        );
        assert_eq!(
            names.len(),
            54,
            "cov_kind, the six mixture tallies, then the object id, the 21 sky \
             covariance cells and the four expansion-index columns"
        );
        assert_eq!(names[28], "object_id");
        assert_eq!(names[29], "sky_cov_00");
        assert_eq!(names[49], "sky_cov_55");
        assert_eq!(
            &names[50..],
            [
                "expansion_verdict",
                "expansion_kind",
                "expansion_first",
                "expansion_second"
            ]
        );
        let idx = batch
            .schema()
            .index_of("cov_kind")
            .expect("cov_kind column");
        let col = batch
            .column(idx)
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("cov_kind is Int32");
        let got: Vec<i32> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, expected, "parquet cov_kind round-trips per row");

        // CSV: cov_kind is the last header column and each data row ends with
        // its kind.
        let csv_text = std::fs::read_to_string(&cs).expect("read csv");
        let mut lines = csv_text.lines();
        let header: Vec<&str> = lines.next().expect("header").split(',').collect();
        assert_eq!(&header[..21], &PRIOR_EPHEMERIS_COLUMNS);
        assert_eq!(header[21], "cov_kind");
        for (line, want) in lines.zip(expected.iter()) {
            let field = line.split(',').nth(21).expect("cov_kind field");
            assert_eq!(field, want.to_string(), "csv cov_kind round-trips per row");
        }

        // JSON: every object carries the cov_kind key with its kind.
        let json_text = std::fs::read_to_string(&js).expect("read json");
        let rows: Vec<serde_json::Value> = serde_json::from_str(&json_text).expect("json");
        for (row, want) in rows.iter().zip(expected.iter()) {
            let v = row
                .get("cov_kind")
                .and_then(|x| x.as_i64())
                .expect("cov_kind key present");
            assert_eq!(v as i32, *want, "json cov_kind round-trips per row");
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// An entry whose sky covariance was a mixture, carrying the engine's six
    /// tallies (with `n_unresolved` / `n_sky_linearization_refused` engine-None
    /// → `-1`).
    fn mixture_entry(epoch: f64) -> EmpyreanEphemerisEntry {
        let mut e = entry(epoch, 3);
        e.has_mixture_tally = 1;
        e.mixture_tally = crate::joint::EmpyreanMixtureTally {
            n_components_total: 7,
            weight_delivered: 0.9,
            n_failed: 2,
            n_unresolved: -1,
            n_curvature_refused: 3,
            n_sky_linearization_refused: -1,
            n_zone_missed: -1,
            weight_flown: f64::NAN,
        };
        e
    }

    /// The ephemeris writers carry the six mixture-tally columns, appended
    /// after `cov_kind`: a mixture row reports the engine's tallies and a
    /// non-mixture row reports the absent sentinel (`-1` counts, NaN weight),
    /// never fabricated zeros.
    ///
    /// Mutation: writing `0` instead of the `-1` / NaN sentinel for a
    /// non-mixture row in `ephemeris_to_rows` turns the absent-row asserts red;
    /// dropping any `mix_*` field from `EphemerisRow` / the parquet field array
    /// / `ephemeris_append` drops the column and the lookups go red.
    #[test]
    fn each_writer_carries_mixture_tally_appended_and_round_trips() {
        use arrow::array::Float64Array;
        let dir = tmp_dir("ephemeris-mixture-tally");
        // Row 0: a mixture. Row 1: no mixture (absent tally).
        let entries = [mixture_entry(60000.0), entry(60001.0, 0)];

        let pq = dir.join("e.parquet");
        let js = dir.join("e.json");
        let cs = dir.join("e.csv");
        let c_pq = std::ffi::CString::new(pq.to_str().unwrap()).unwrap();
        let c_js = std::ffi::CString::new(js.to_str().unwrap()).unwrap();
        let c_cs = std::ffi::CString::new(cs.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe {
                empyrean_ephemeris_write_parquet(c_pq.as_ptr(), entries.as_ptr(), entries.len())
            },
            0
        );
        assert_eq!(
            unsafe {
                empyrean_ephemeris_write_json(c_js.as_ptr(), entries.as_ptr(), entries.len())
            },
            0
        );
        assert_eq!(
            unsafe { empyrean_ephemeris_write_csv(c_cs.as_ptr(), entries.as_ptr(), entries.len()) },
            0
        );

        // Parquet: the six mixture columns follow cov_kind (positions 22..28).
        let file = File::open(&pq).expect("open parquet");
        let mut reader =
            parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("parquet reader")
                .build()
                .expect("build reader");
        let batch = reader.next().expect("one batch").expect("batch ok");
        let names: Vec<String> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            &names[22..28],
            &[
                "mix_n_components_total",
                "mix_weight_delivered",
                "mix_n_failed",
                "mix_n_unresolved",
                "mix_n_curvature_refused",
                "mix_n_sky_linearization_refused",
            ],
            "the six mixture columns follow cov_kind, in order"
        );
        let i32_col = |name: &str| -> Vec<i32> {
            let idx = batch.schema().index_of(name).expect("column");
            let c = batch
                .column(idx)
                .as_any()
                .downcast_ref::<Int32Array>()
                .expect("Int32");
            (0..c.len()).map(|i| c.value(i)).collect()
        };
        assert_eq!(
            i32_col("mix_n_components_total"),
            vec![7, -1],
            "mixture row 7, absent row -1"
        );
        assert_eq!(i32_col("mix_n_failed"), vec![2, -1]);
        assert_eq!(
            i32_col("mix_n_unresolved"),
            vec![-1, -1],
            "engine-None on the mixture row is -1, and the absent row is -1"
        );
        assert_eq!(i32_col("mix_n_curvature_refused"), vec![3, -1]);
        assert_eq!(
            i32_col("mix_n_sky_linearization_refused"),
            vec![-1, -1],
            "sky-linearization refusals are carried as -1 (absent), never 0"
        );
        let widx = batch.schema().index_of("mix_weight_delivered").unwrap();
        let wcol = batch
            .column(widx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("Float64");
        assert_eq!(wcol.value(0), 0.9, "mixture row carries the delivered mass");
        assert!(
            wcol.value(1).is_nan(),
            "an absent weight is NaN, never a fabricated 0"
        );

        // JSON: the absent row carries -1 counts (never 0) by name.
        let json_text = std::fs::read_to_string(&js).expect("read json");
        let rows: Vec<serde_json::Value> = serde_json::from_str(&json_text).expect("json");
        assert_eq!(
            rows[0].get("mix_n_components_total").unwrap().as_i64(),
            Some(7)
        );
        assert_eq!(
            rows[1]
                .get("mix_n_sky_linearization_refused")
                .unwrap()
                .as_i64(),
            Some(-1),
            "an absent row reads -1 by name, not 0"
        );

        // CSV: the six columns are present in the header, after cov_kind.
        let csv_text = std::fs::read_to_string(&cs).expect("read csv");
        let header: Vec<&str> = csv_text
            .lines()
            .next()
            .expect("header")
            .split(',')
            .collect();
        assert_eq!(header[22], "mix_n_components_total");
        assert_eq!(header[27], "mix_n_sky_linearization_refused");

        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod orbit_json_joint_tests {
    use super::residual_writer_tests::tmp_dir;
    use super::*;

    /// A one-orbit batch whose covariance is a width-9 Cartesian joint (6
    /// state + the 3 Marsden axes) with a distinctive entry in every cell of
    /// its triangle, so a transposed, truncated or mis-tagged round trip is
    /// visible. The joint is library-owned (built through the JSON-wire
    /// helper), so `empyrean_orbits_batch_free` releases it.
    fn wide_joint_batch() -> EmpyreanOrbitBatch {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = CoordinateState {
            epoch_mjd_tdb: 60320.0,
            elements: [1.1, 0.2, 0.03, -0.004, 0.017, 0.0006],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 0,
            origin: 10,
        };
        orbit.non_grav_dt = f64::NAN;
        orbit.h_mag = f64::NAN;
        // A covariance with a distinctive entry everywhere (a diagonally
        // dominant matrix, so positive definite as the quality tag below
        // states): a transposed or truncated round trip shows.
        let tri: Vec<f64> = (0..9usize)
            .flat_map(|i| {
                (0..=i).map(move |j| {
                    if i == j {
                        10.0 + i as f64
                    } else {
                        0.01 * (i * 9 + j + 1) as f64
                    }
                })
            })
            .collect();
        orbit.covariance = crate::joint::packed_joint_from_json_wire(
            0b111, // A1/A2/A3 present → width 6 + 3 = 9
            0,
            0,
            9,
            tri,
            crate::propagate::EMPYREAN_COVARIANCE_KIND_LINEAR,
            crate::joint::wire_tags::EMPYREAN_JOINT_QUALITY_POSITIVE_DEFINITE,
            0,
            0,
            f64::NAN,
            crate::joint::wire_tags::EMPYREAN_JOINT_FUNCTIONAL_STATE,
            crate::joint::wire_tags::EMPYREAN_JOINT_PROVENANCE_DERIVED,
            crate::joint::wire_tags::EMPYREAN_JOINT_ASSERTED_SOURCE_NONE,
        );

        let id = crate::od::alloc_cstring_for_test("wide-joint-orbit");
        EmpyreanOrbitBatch {
            orbits: Box::into_raw(Box::new(orbit)),
            orbit_ids: Box::into_raw(Box::new(id)),
            object_ids: Box::into_raw(Box::new(std::ptr::null_mut::<c_char>())),
            num_orbits: 1,
        }
    }

    /// The JSON orbit format now carries a joint wider than the state 6×6,
    /// no refusal, and restores its packed triangle and every tag
    /// bit-identically. Before 0.11.0 this width was refused by name at the
    /// writer; the state-only 6×6 was all the row could hold.
    #[test]
    fn json_carries_and_restores_a_width9_joint() {
        let dir = tmp_dir("json-wide-joint");
        let path = dir.join("wide.json");
        let c_path = CString::new(path.display().to_string()).unwrap();

        let written = wide_joint_batch();
        let rc = unsafe { empyrean_orbits_write_json(c_path.as_ptr(), &written) };
        let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
        assert_eq!(
            rc, 0,
            "a width-9 joint must now WRITE to JSON, not be refused: {err}"
        );

        let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        let rc = unsafe { empyrean_orbits_read_json(c_path.as_ptr(), &mut back) };
        let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }.to_string_lossy();
        assert_eq!(rc, 0, "reading the JSON back must succeed: {err}");
        assert_eq!(back.num_orbits, 1);

        let got = unsafe { &*back.orbits };
        let want = unsafe { &*written.orbits };
        assert_eq!(
            got.covariance.width, 9,
            "the wide joint's width must survive"
        );
        assert_eq!(
            got.covariance.layout_present, 0b111,
            "the Marsden axes survive"
        );
        assert_eq!(got.covariance.tri_len, want.covariance.tri_len);
        assert_eq!(got.covariance.kind, want.covariance.kind);
        assert_eq!(got.covariance.quality, want.covariance.quality);
        assert_eq!(got.covariance.functional, want.covariance.functional);
        assert_eq!(got.covariance.provenance, want.covariance.provenance);
        assert_eq!(
            got.covariance.asserted_source,
            want.covariance.asserted_source
        );
        assert!(
            got.covariance.cov_min_eig_corr.is_nan(),
            "a positive-definite joint restores its NaN min-eig sentinel, not 0"
        );
        let got_tri =
            unsafe { std::slice::from_raw_parts(got.covariance.tri, got.covariance.tri_len) };
        let want_tri =
            unsafe { std::slice::from_raw_parts(want.covariance.tri, want.covariance.tri_len) };
        for (i, (g, w)) in got_tri.iter().zip(want_tri).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "cov_tri[{i}] must round-trip bit-identical"
            );
        }
        // The flat 6×6 is the joint's derived leading block.
        assert_eq!(
            got.state.has_covariance, 1,
            "the derived flat 6×6 is present"
        );
        assert_eq!(got.state.covariance[0][0].to_bits(), want_tri[0].to_bits());

        unsafe { empyrean_orbits_batch_free(&mut back) };
        unsafe { empyrean_orbits_batch_free(&written as *const _ as *mut _) };
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The text of the last error on this thread.
    fn last_error() -> String {
        unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    /// A JSON file whose stored quality contradicts its own triangle is
    /// refused by name on read, naming the orbit; the same file untouched
    /// reads. The write states what the triangle says, not the tag the
    /// caller put on the struct.
    #[test]
    fn json_refuses_a_stored_quality_its_triangle_contradicts() {
        let dir = tmp_dir("json-false-quality");
        let path = dir.join("wide.json");
        let c_path = CString::new(path.display().to_string()).unwrap();
        let written = wide_joint_batch();
        assert_eq!(
            unsafe { empyrean_orbits_write_json(c_path.as_ptr(), &written) },
            0
        );
        let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { empyrean_orbits_read_json(c_path.as_ptr(), &mut back) },
            0,
            "the untouched file reads: {}",
            last_error()
        );
        unsafe { empyrean_orbits_batch_free(&mut back) };

        let mut rows: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        rows[0]["cov_quality"] = 1.into();
        rows[0]["cov_rank"] = 5.into();
        rows[0]["cov_null_axes"] = 32.into();
        std::fs::write(&path, serde_json::to_string(&rows).unwrap()).unwrap();
        let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        assert_ne!(
            unsafe { empyrean_orbits_read_json(c_path.as_ptr(), &mut back) },
            0,
            "a false quality tag must be refused"
        );
        let err = last_error();
        assert!(
            err.contains("QualityMismatch") && err.contains("wide-joint-orbit"),
            "the refusal names the cause and the orbit: {err}"
        );
        unsafe { empyrean_orbits_batch_free(&written as *const _ as *mut _) };
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A caller who states the wrong quality on the struct gets a file that
    /// states the right one: here a wide joint with A3 held exactly is
    /// positive semidefinite of rank 8, whatever the struct said.
    #[test]
    fn json_and_csv_state_the_quality_the_triangle_has() {
        let dir = tmp_dir("quality-written");
        let written = wide_joint_batch();
        // A3 held exactly: zero its variance and its cross terms.
        let joint = unsafe { &mut (*written.orbits).covariance };
        let tri = unsafe { std::slice::from_raw_parts_mut(joint.tri as *mut f64, joint.tri_len) };
        for (k, v) in tri.iter_mut().enumerate() {
            // Packed lower triangle: row 8 starts at 8 * 9 / 2 = 36.
            if k >= 36 {
                *v = 0.0;
            }
        }
        assert_eq!(joint.quality, 0, "the struct states positive definite");
        for ext in ["json", "csv"] {
            let path = dir.join(format!("wide.{ext}"));
            let c_path = CString::new(path.display().to_string()).unwrap();
            let rc = unsafe {
                if ext == "json" {
                    empyrean_orbits_write_json(c_path.as_ptr(), &written)
                } else {
                    empyrean_orbits_write_csv(c_path.as_ptr(), &written)
                }
            };
            assert_eq!(rc, 0, "{ext} write: {}", last_error());
            let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                if ext == "json" {
                    empyrean_orbits_read_json(c_path.as_ptr(), &mut back)
                } else {
                    empyrean_orbits_read_csv(c_path.as_ptr(), &mut back)
                }
            };
            assert_eq!(rc, 0, "{ext} read: {}", last_error());
            let got = unsafe { &(*back.orbits).covariance };
            assert_eq!(
                (got.quality, got.cov_rank, got.cov_null_axes),
                (1, 8, 0b100),
                "{ext} states what the joint says"
            );
            unsafe { empyrean_orbits_batch_free(&mut back) };
        }
        unsafe { empyrean_orbits_batch_free(&written as *const _ as *mut _) };
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A JSON file written before 0.11.0, carrying the removed flat 6×6
    /// `covariance` field, is refused BY NAME on read, with a message naming
    /// the old shape. No silent acceptance, no migration shim.
    #[test]
    fn json_refuses_the_removed_flat_covariance_field_by_name() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/orbit_legacy_flat_covariance.json");
        let c_path = CString::new(fixture.display().to_string()).unwrap();
        let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        let rc = unsafe { empyrean_orbits_read_json(c_path.as_ptr(), &mut back) };
        assert_ne!(
            rc, 0,
            "the legacy flat-covariance file must be refused, not read"
        );
        let err = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            err.contains("flat") && err.contains("covariance") && err.contains("packed joint"),
            "the refusal must name the removed flat covariance shape: {err}"
        );
        assert_eq!(back.num_orbits, 0, "nothing is read on refusal");
    }

    /// A flat state 6×6 symmetric covariance (the shape `state_block_guard`
    /// uses): positive-definite, with one symmetric off-diagonal pair.
    fn symmetric_state_6x6() -> [[f64; 6]; 6] {
        let diag = [4.8e-10, 2.0e-10, 1.9e-10, 1.4e-14, 1.5e-13, 6.0e-15];
        let mut m = [[0.0f64; 6]; 6];
        for (i, d) in diag.iter().enumerate() {
            m[i][i] = *d;
        }
        m[0][1] = 3.0e-11;
        m[1][0] = 3.0e-11;
        m
    }

    /// A one-orbit Cartesian batch carrying ONLY a flat state 6×6 (no packed
    /// joint): the hand-built C orbit the reviewer flagged. `std::mem::zeroed`
    /// leaves `covariance` the width-0 absent joint.
    fn flat_only_batch(cov: [[f64; 6]; 6]) -> EmpyreanOrbitBatch {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = CoordinateState {
            epoch_mjd_tdb: 60320.0,
            elements: [1.1, 0.2, 0.03, -0.004, 0.017, 0.0006],
            covariance: cov,
            has_covariance: 1,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 1,
            origin: 10,
        };
        orbit.non_grav_dt = f64::NAN;
        orbit.h_mag = f64::NAN;
        let id = crate::od::alloc_cstring_for_test("flat-only-orbit");
        EmpyreanOrbitBatch {
            orbits: Box::into_raw(Box::new(orbit)),
            orbit_ids: Box::into_raw(Box::new(id)),
            object_ids: Box::into_raw(Box::new(std::ptr::null_mut::<c_char>())),
            num_orbits: 1,
        }
    }

    /// A flat-only orbit (no joint, just a state 6×6) is converted through the
    /// SAME engine path the parquet writer uses, so JSON stamps the covariance
    /// `provenance = ASSERTED` from `asserted_source = EXTERNAL_FILE`, never a
    /// fabricated `DERIVED`, and its tags equal the parquet writer's for the
    /// identical batch.
    #[test]
    fn flat_only_orbit_json_stamps_asserted_external_file_matching_parquet() {
        let dir = tmp_dir("flat-only-parity");
        let jpath = dir.join("flat.json");
        let ppath = dir.join("flat.parquet");
        let cj = CString::new(jpath.display().to_string()).unwrap();
        let cp = CString::new(ppath.display().to_string()).unwrap();

        let batch = flat_only_batch(symmetric_state_6x6());
        assert_eq!(
            unsafe { empyrean_orbits_write_json(cj.as_ptr(), &batch) },
            0,
            "flat-only JSON write"
        );
        assert_eq!(
            unsafe { empyrean_orbits_write_parquet(cp.as_ptr(), &batch) },
            0,
            "flat-only parquet write"
        );

        let mut from_json: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        let mut from_pq: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { empyrean_orbits_read_json(cj.as_ptr(), &mut from_json) },
            0
        );
        assert_eq!(
            unsafe { empyrean_orbits_read_parquet(cp.as_ptr(), &mut from_pq) },
            0
        );

        let jc = &unsafe { &*from_json.orbits }.covariance;
        let pc = &unsafe { &*from_pq.orbits }.covariance;
        assert_eq!(
            jc.provenance,
            crate::joint::wire_tags::EMPYREAN_JOINT_PROVENANCE_ASSERTED,
            "a flat external 6×6 is an ASSERTED moment, never fabricated as DERIVED"
        );
        assert_eq!(
            jc.asserted_source,
            crate::joint::wire_tags::EMPYREAN_JOINT_ASSERTED_SOURCE_EXTERNAL_FILE,
            "its source is EXTERNAL_FILE, matching the engine's flat path"
        );
        // Every tag equals the parquet writer's for the identical input.
        assert_eq!(jc.kind, pc.kind, "kind parity json vs parquet");
        assert_eq!(jc.quality, pc.quality, "quality parity json vs parquet");
        assert_eq!(jc.functional, pc.functional, "functional parity");
        assert_eq!(jc.provenance, pc.provenance, "provenance parity");
        assert_eq!(
            jc.asserted_source, pc.asserted_source,
            "asserted-source parity"
        );
        assert_eq!(jc.width, pc.width, "both are the width-6 state joint");

        unsafe { empyrean_orbits_batch_free(&mut from_json) };
        unsafe { empyrean_orbits_batch_free(&mut from_pq) };
        unsafe { empyrean_orbits_batch_free(&batch as *const _ as *mut _) };
        std::fs::remove_dir_all(&dir).ok();
    }

    /// An asymmetric flat 6×6 is refused BY NAME on the JSON write exactly as
    /// on the parquet write, both route through the engine's flat conversion,
    /// which refuses an `AsymmetricStateBlock`. JSON no longer accepts a
    /// matrix parquet would reject.
    #[test]
    fn an_asymmetric_flat_6x6_is_refused_by_name_on_json_like_parquet() {
        let mut cov = symmetric_state_6x6();
        cov[1][0] = -cov[0][1]; // break symmetry on an off-diagonal pair

        let dir = tmp_dir("flat-asym");
        let jpath = dir.join("asym.json");
        let ppath = dir.join("asym.parquet");
        let cj = CString::new(jpath.display().to_string()).unwrap();
        let cp = CString::new(ppath.display().to_string()).unwrap();

        let batch = flat_only_batch(cov);
        let rc_j = unsafe { empyrean_orbits_write_json(cj.as_ptr(), &batch) };
        let err_j = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned();
        let rc_p = unsafe { empyrean_orbits_write_parquet(cp.as_ptr(), &batch) };
        let err_p = unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned();

        assert_ne!(rc_j, 0, "JSON must refuse an asymmetric 6×6: {err_j}");
        assert_ne!(rc_p, 0, "parquet must refuse an asymmetric 6×6: {err_p}");
        assert!(
            err_j.contains("AsymmetricStateBlock"),
            "JSON refuses by name: {err_j}"
        );
        assert!(
            err_p.contains("AsymmetricStateBlock"),
            "parquet refuses by the same name: {err_p}"
        );
        assert!(!jpath.exists(), "no JSON file is written on refusal");

        unsafe { empyrean_orbits_batch_free(&batch as *const _ as *mut _) };
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod explicit_code_tests {
    use super::*;

    /// Codes outside the representation and frame tables are refused, never
    /// relabelled Cartesian / ICRF. Mutation: restoring the wildcard arms
    /// goes red.
    #[test]
    fn unknown_representation_and_frame_codes_are_refused() {
        assert_eq!(rep_int_to_str(2), Ok("cometary"));
        assert_eq!(frame_int_to_str(1), Ok("ecliptic_j2000"));
        assert!(rep_int_to_str(9).is_err());
        assert!(frame_int_to_str(9).is_err());
    }
}

#[cfg(test)]
mod fit_summary_destruction_columns {
    use super::*;
    use std::ffi::CString;
    use std::fs::File;

    /// The summary parquet carries the best estimate and the bound of a
    /// destruction probability past a possible destruction as two columns,
    /// each its own list.
    #[test]
    fn the_summary_parquet_writes_the_estimate_and_the_bound_columns() {
        let est = CString::new("[0.125]").unwrap();
        let upper = CString::new("[0.5]").unwrap();
        // SAFETY: `#[repr(C)]` scalars and pointers; zero is a valid
        // all-absent summary.
        let mut s: EmpyreanFitSummary = unsafe { std::mem::zeroed() };
        s.destruction_probabilities = est.as_ptr();
        s.destruction_probabilities_upper = upper.as_ptr();
        let dir = std::env::temp_dir().join(format!("empyrean-summary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("summary.parquet");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe { empyrean_fit_summary_write_parquet(c_path.as_ptr(), &s, 1) },
            0
        );
        let mut reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            File::open(&path).unwrap(),
        )
        .unwrap()
        .build()
        .unwrap();
        let batch = reader.next().unwrap().unwrap();
        let col = |name: &str| -> String {
            let i = batch.schema().index_of(name).unwrap();
            let a = batch
                .column(i)
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .or(None)
                .map(|a| a.value(0).to_string());
            a.or_else(|| {
                batch
                    .column(i)
                    .as_any()
                    .downcast_ref::<arrow::array::LargeStringArray>()
                    .map(|a| a.value(0).to_string())
            })
            .unwrap_or_else(|| panic!("{name} is a string column"))
        };
        assert_eq!(col("destruction_probabilities"), "[0.125]");
        assert_eq!(col("destruction_probabilities_upper"), "[0.5]");
        std::fs::remove_dir_all(&dir).ok();
    }
}
