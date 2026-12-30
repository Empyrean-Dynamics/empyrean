//! The orbit record: an orbit file that holds every covariance kind the
//! engine delivers.
//!
//! The engine's own csv and parquet orbit rows cannot hold a joint whose kind
//! is not linear: csv states that by design, and parquet needs the derivation
//! payload (second-order tensors, ensemble moments, mixture components) that
//! the C joint does not carry. The engine's writers are the INPUT-prior gate,
//! and a file written for a propagated state is a record of a delivered
//! result, not a prior. So a batch that carries a non-linear joint is written
//! here, in the distribution's own row (the fields the json writer already
//! uses, plus the delta-v-free model slots json drops): the state, the model
//! values, and the whole packed joint with its kind, width, axes, marginalised
//! set and every tag, read back with the same bits.
//!
//! A batch whose joints are all linear or absent keeps the engine writers
//! (full engine column set, unchanged). Readers tell the two apart by an
//! explicit marker: a parquet file metadata key, a csv `cov_state_width` column. A
//! file without the marker is the engine's and is read by the engine.
//!
//! Using a record's joint as an input prior is a different act, and the
//! engine refuses it there by name (`UnsupportedInputKind`), exactly as for a
//! json file.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, Float64Array, Float64Builder, Int64Array, Int64Builder, ListArray,
    ListBuilder, StringArray, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::{
    EmpyreanOrbitBatch, ModelWire, OrbitRow, batch_to_rows, rows_to_batch, validate_batch_joints,
};
use crate::expansion_wire::IndexColumns;
use crate::joint::AbiError;
use crate::propagate::{EMPYREAN_COVARIANCE_KIND_LINEAR, EmpyreanOrbit};

/// The parquet file-metadata key that marks a file as an orbit record.
pub(super) const RECORD_METADATA_KEY: &str = "empyrean.orbit_record";
/// The record layout version stored under [`RECORD_METADATA_KEY`].
pub(super) const RECORD_METADATA_VALUE: &str = "1";
/// The csv column that marks a file as an orbit record.
pub(super) const RECORD_CSV_MARKER: &str = "cov_state_width";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    /// A required float (NaN allowed).
    F,
    /// An optional float.
    OF,
    /// An optional integer.
    I,
    /// A required string.
    S,
    /// An optional string.
    SN,
    /// An optional list of floats.
    L,
}

#[derive(Clone, Debug)]
enum Cell {
    F(f64),
    OF(Option<f64>),
    I(Option<i64>),
    S(Option<String>),
    L(Option<Vec<f64>>),
}

/// The record's columns, in file order.
const COLUMNS: &[(&str, Ty)] = &[
    ("orbit_id", Ty::S),
    ("object_id", Ty::SN),
    ("t", Ty::F),
    ("time_scale", Ty::S),
    ("x", Ty::F),
    ("y", Ty::F),
    ("z", Ty::F),
    ("vx", Ty::F),
    ("vy", Ty::F),
    ("vz", Ty::F),
    ("frame", Ty::S),
    ("origin", Ty::I),
    ("a1", Ty::F),
    ("a2", Ty::F),
    ("a3", Ty::F),
    ("ng_alpha", Ty::F),
    ("ng_r0", Ty::F),
    ("ng_m", Ty::F),
    ("ng_n", Ty::F),
    ("ng_k", Ty::F),
    ("non_grav_dt", Ty::F),
    ("phot_system", Ty::I),
    ("h_mag", Ty::F),
    ("slope1", Ty::F),
    ("slope2", Ty::F),
    ("srp_amrat", Ty::OF),
    ("srp_cr", Ty::OF),
    ("phot_cov_00", Ty::OF),
    ("phot_cov_10", Ty::OF),
    ("phot_cov_11", Ty::OF),
    ("phot_cov_20", Ty::OF),
    ("phot_cov_21", Ty::OF),
    ("phot_cov_22", Ty::OF),
    ("cov_schema", Ty::I),
    ("cov_state_width", Ty::I),
    ("cov_layout_present", Ty::I),
    ("cov_layout_considered", Ty::I),
    ("cov_layout_marginalized", Ty::I),
    ("cov_tri", Ty::L),
    ("cov_kind", Ty::I),
    ("cov_quality", Ty::I),
    ("cov_rank", Ty::I),
    ("cov_null_axes", Ty::I),
    ("cov_min_eig_corr", Ty::OF),
    ("cov_functional", Ty::I),
    ("cov_provenance", Ty::I),
    ("cov_asserted_source", Ty::I),
    // The joint's expansion index, in the engine's own columns and codes (see
    // `expansion_wire`). All five empty: the row carries no index.
    ("cov_nonlin_kind", Ty::I),
    ("cov_nonlin_a", Ty::OF),
    ("cov_nonlin_b", Ty::OF),
    ("cov_expansion_verdict", Ty::I),
    ("cov_expansion_bound", Ty::OF),
];

/// The columns a file written before the expansion index was recorded does not
/// have; they read as empty, which is "no index carried".
const OPTIONAL_ON_READ: &[&str] = &[
    "cov_nonlin_kind",
    "cov_nonlin_a",
    "cov_nonlin_b",
    "cov_expansion_verdict",
    "cov_expansion_bound",
];

/// The engine orbit file's columns that have no counterpart in this record
/// because the C joint carries no value for them: the derivation payload
/// (second-order shift and skewness, the sigma-point node count, the
/// Monte-Carlo accounting, the mixture components and tallies), the basis and
/// centring stamps, and the model labels. A record writes each one, empty, so
/// a propagated state has the same columns whichever method produced it; an
/// empty cell means "the record does not carry it", never a measured zero.
fn payload_fields() -> Vec<Field> {
    let f64s = || DataType::List(Arc::new(Field::new("item", DataType::Float64, true)));
    let component = DataType::Struct(
        vec![
            Field::new("weight", DataType::Float64, true),
            Field::new("mean", f64s(), true),
            Field::new("layout_present", DataType::UInt32, true),
            Field::new("layout_considered", DataType::UInt32, true),
            Field::new("layout_marginalized", DataType::UInt32, true),
            Field::new("tri", f64s(), true),
            Field::new("basis_frame", DataType::Utf8, true),
            Field::new("basis_origin", DataType::Utf8, true),
            Field::new("basis_epoch", DataType::Float64, true),
            Field::new("status_kind", DataType::UInt8, true),
            Field::new("status_rho", DataType::Float64, true),
            Field::new("disc_radius_km", DataType::Float64, true),
            Field::new("nonlin_kind", DataType::UInt8, true),
            Field::new("nonlin_a", DataType::Float64, true),
            Field::new("nonlin_b", DataType::Float64, true),
            Field::new("validity_verdict", DataType::UInt8, true),
            Field::new("validity_a", DataType::Float64, true),
            Field::new("validity_b", DataType::Float64, true),
            Field::new("validity_bound", DataType::Float64, true),
        ]
        .into(),
    );
    let mut v = Vec::new();
    let mut add = |name: &str, dt: DataType| v.push(Field::new(name, dt, true));
    add("cov_shift", f64s());
    add("cov_skew", f64s());
    add("cov_centring", DataType::Utf8);
    add("cov_obs_derivative", DataType::UInt8);
    add("cov_basis_frame", DataType::Utf8);
    add("cov_basis_origin", DataType::Utf8);
    add("cov_epoch", DataType::Float64);
    for n in [
        "cov_mc_seed",
        "cov_mc_n_samples",
        "cov_mc_n_impacted",
        "cov_mc_n_failed",
        "cov_mc_n_unresolved",
        "cov_sp_n_nodes",
    ] {
        add(n, DataType::UInt64);
    }
    add(
        "cov_mix_components",
        DataType::List(Arc::new(Field::new("item", component, true))),
    );
    add("cov_mix_component_epoch", DataType::Float64);
    add("cov_mix_collapse_shift", f64s());
    add("cov_mix_weight_delivered", DataType::Float64);
    for n in [
        "cov_mix_n_failed",
        "cov_mix_n_unresolved",
        "cov_mix_n_curvature_refused",
        "cov_mix_n_sky_linearization_refused",
        "cov_mix_n_zone_missed",
    ] {
        add(n, DataType::UInt64);
    }
    add("cov_mix_retained_depth", DataType::UInt8);
    add("cov_mix_n_components_total", DataType::UInt64);
    add("cov_mix_split_criterion", DataType::Float64);
    add("cov_mix_weight_flown", DataType::Float64);
    add("ng_model", DataType::Utf8);
    add("object_class", DataType::Utf8);
    v
}

fn is_payload_column(name: &str) -> bool {
    payload_fields().iter().any(|f| f.name() == name)
}

fn col(name: &str) -> usize {
    COLUMNS
        .iter()
        .position(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("orbit record has no column {name}"))
}

/// The model values an orbit carries beside its state and joint.
#[derive(Clone, Debug, PartialEq)]
struct Extras {
    non_grav_dt: f64,
    phot_system: i32,
    h_mag: f64,
    slope1: f64,
    slope2: f64,
    has_srp: u8,
    srp_amrat: f64,
    srp_cr: f64,
    has_phot_cov: u8,
    phot_cov: [[f64; 3]; 3],
}

impl Extras {
    fn of(o: &EmpyreanOrbit) -> Self {
        Self {
            non_grav_dt: o.non_grav_dt,
            phot_system: o.phot_system,
            h_mag: o.h_mag,
            slope1: o.slope1,
            slope2: o.slope2,
            has_srp: o.has_srp,
            srp_amrat: o.srp_amrat,
            srp_cr: o.srp_cr,
            has_phot_cov: o.has_phot_covariance,
            phot_cov: o.phot_covariance,
        }
    }

    fn apply(&self, o: &mut EmpyreanOrbit) {
        o.non_grav_dt = self.non_grav_dt;
        o.phot_system = self.phot_system;
        o.h_mag = self.h_mag;
        o.slope1 = self.slope1;
        o.slope2 = self.slope2;
        o.has_srp = self.has_srp;
        o.srp_amrat = self.srp_amrat;
        o.srp_cr = self.srp_cr;
        o.has_phot_covariance = self.has_phot_cov;
        o.phot_covariance = self.phot_cov;
    }
}

struct Cells(Vec<Option<Cell>>);

impl Cells {
    fn new() -> Self {
        Self(vec![None; COLUMNS.len()])
    }
    fn set(&mut self, name: &str, c: Cell) {
        self.0[col(name)] = Some(c);
    }
    fn take(&mut self, name: &str) -> Cell {
        self.0[col(name)]
            .take()
            .unwrap_or_else(|| panic!("orbit record cell {name} read twice or never set"))
    }
    fn f(&mut self, name: &str) -> f64 {
        match self.take(name) {
            Cell::F(v) => v,
            c => panic!("column {name} is not a float: {c:?}"),
        }
    }
    fn of(&mut self, name: &str) -> Option<f64> {
        match self.take(name) {
            Cell::OF(v) => v,
            c => panic!("column {name} is not an optional float: {c:?}"),
        }
    }
    fn i(&mut self, name: &str) -> Option<i64> {
        match self.take(name) {
            Cell::I(v) => v,
            c => panic!("column {name} is not an integer: {c:?}"),
        }
    }
    fn s(&mut self, name: &str) -> Option<String> {
        match self.take(name) {
            Cell::S(v) => v,
            c => panic!("column {name} is not a string: {c:?}"),
        }
    }
    fn l(&mut self, name: &str) -> Option<Vec<f64>> {
        match self.take(name) {
            Cell::L(v) => v,
            c => panic!("column {name} is not a list: {c:?}"),
        }
    }
}

fn row_to_cells(row: &OrbitRow, ex: &Extras) -> Cells {
    let mut c = Cells::new();
    c.set("orbit_id", Cell::S(Some(row.orbit_id.clone())));
    c.set("object_id", Cell::S(row.object_id.clone()));
    c.set("t", Cell::F(row.epoch_mjd_tdb));
    c.set("time_scale", Cell::S(Some("tdb".to_string())));
    for (k, name) in ["x", "y", "z", "vx", "vy", "vz"].iter().enumerate() {
        c.set(name, Cell::F(row.elements[k]));
    }
    c.set("frame", Cell::S(Some(row.frame.clone())));
    c.set("origin", Cell::I(Some(row.origin as i64)));
    c.set("a1", Cell::F(row.a1));
    c.set("a2", Cell::F(row.a2));
    c.set("a3", Cell::F(row.a3));
    c.set("ng_alpha", Cell::F(row.ng_alpha));
    c.set("ng_r0", Cell::F(row.ng_r0));
    c.set("ng_m", Cell::F(row.ng_m));
    c.set("ng_n", Cell::F(row.ng_n));
    c.set("ng_k", Cell::F(row.ng_k));
    c.set("non_grav_dt", Cell::F(ex.non_grav_dt));
    c.set("phot_system", Cell::I(Some(ex.phot_system as i64)));
    c.set("h_mag", Cell::F(ex.h_mag));
    c.set("slope1", Cell::F(ex.slope1));
    c.set("slope2", Cell::F(ex.slope2));
    // An absent slot is an empty cell, not a value: the file has no
    // `has_*` flags, the presence of the value is the flag.
    let srp = |v: f64| (ex.has_srp != 0).then_some(v);
    let phot = |v: f64| (ex.has_phot_cov != 0).then_some(v);
    c.set("srp_amrat", Cell::OF(srp(ex.srp_amrat)));
    c.set("srp_cr", Cell::OF(srp(ex.srp_cr)));
    c.set("phot_cov_00", Cell::OF(phot(ex.phot_cov[0][0])));
    c.set("phot_cov_10", Cell::OF(phot(ex.phot_cov[1][0])));
    c.set("phot_cov_11", Cell::OF(phot(ex.phot_cov[1][1])));
    c.set("phot_cov_20", Cell::OF(phot(ex.phot_cov[2][0])));
    c.set("phot_cov_21", Cell::OF(phot(ex.phot_cov[2][1])));
    c.set("phot_cov_22", Cell::OF(phot(ex.phot_cov[2][2])));
    c.set("cov_schema", Cell::I(row.cov_schema.map(i64::from)));
    c.set(
        "cov_state_width",
        Cell::I(row.cov_state_width.map(i64::from)),
    );
    c.set(
        "cov_layout_present",
        Cell::I(row.cov_layout_present.map(i64::from)),
    );
    c.set(
        "cov_layout_considered",
        Cell::I(row.cov_layout_considered.map(i64::from)),
    );
    c.set(
        "cov_layout_marginalized",
        Cell::I(row.cov_layout_marginalized.map(i64::from)),
    );
    c.set("cov_tri", Cell::L(row.cov_tri.clone()));
    c.set("cov_kind", Cell::I(row.cov_kind.map(i64::from)));
    c.set("cov_quality", Cell::I(row.cov_quality.map(i64::from)));
    c.set("cov_rank", Cell::I(row.cov_rank.map(i64::from)));
    c.set("cov_null_axes", Cell::I(row.cov_null_axes.map(i64::from)));
    c.set("cov_min_eig_corr", Cell::OF(row.cov_min_eig_corr));
    c.set("cov_functional", Cell::I(row.cov_functional.map(i64::from)));
    c.set("cov_provenance", Cell::I(row.cov_provenance.map(i64::from)));
    c.set(
        "cov_asserted_source",
        Cell::I(row.cov_asserted_source.map(i64::from)),
    );
    c.set("cov_nonlin_kind", Cell::I(row.index.kind.map(i64::from)));
    c.set("cov_nonlin_a", Cell::OF(row.index.a));
    c.set("cov_nonlin_b", Cell::OF(row.index.b));
    c.set(
        "cov_expansion_verdict",
        Cell::I(row.index.verdict.map(i64::from)),
    );
    c.set("cov_expansion_bound", Cell::OF(row.index.bound));
    c
}

fn narrow<T: TryFrom<i64>>(name: &str, v: Option<i64>) -> Result<Option<T>, String> {
    match v {
        None => Ok(None),
        Some(x) => T::try_from(x)
            .map(Some)
            .map_err(|_| format!("orbit record column {name} holds {x}, which is out of range")),
    }
}

fn cells_to_row(mut c: Cells) -> Result<(OrbitRow, Extras), String> {
    let req_i = |c: &mut Cells, name: &str| -> Result<i64, String> {
        c.i(name)
            .ok_or_else(|| format!("orbit record column {name} is empty in a row that needs it"))
    };
    let orbit_id = c
        .s("orbit_id")
        .ok_or("orbit record column orbit_id is empty")?;
    let object_id = c.s("object_id");
    let epoch_mjd_tdb = c.f("t");
    let time_scale = c
        .s("time_scale")
        .ok_or("orbit record column time_scale is empty")?;
    if time_scale != "tdb" {
        return Err(format!(
            "orbit record time_scale is {time_scale:?}; a record is written in tdb"
        ));
    }
    let elements = [
        c.f("x"),
        c.f("y"),
        c.f("z"),
        c.f("vx"),
        c.f("vy"),
        c.f("vz"),
    ];
    let representation = "cartesian".to_string();
    let frame = c.s("frame").ok_or("orbit record column frame is empty")?;
    let origin = narrow::<i32>("origin", Some(req_i(&mut c, "origin")?))?.unwrap_or_default();
    let a1 = c.f("a1");
    let a2 = c.f("a2");
    let a3 = c.f("a3");
    let ng_alpha = c.f("ng_alpha");
    let ng_r0 = c.f("ng_r0");
    let ng_m = c.f("ng_m");
    let ng_n = c.f("ng_n");
    let ng_k = c.f("ng_k");
    let ex = Extras {
        non_grav_dt: c.f("non_grav_dt"),
        phot_system: narrow::<i32>("phot_system", Some(req_i(&mut c, "phot_system")?))?
            .unwrap_or_default(),
        h_mag: c.f("h_mag"),
        slope1: c.f("slope1"),
        slope2: c.f("slope2"),
        has_srp: 0,
        srp_amrat: 0.0,
        srp_cr: 0.0,
        has_phot_cov: 0,
        phot_cov: [[0.0; 3]; 3],
    };
    // The slots are present when their values are.
    let mut ex = ex;
    if let (Some(amrat), Some(cr)) = (c.of("srp_amrat"), c.of("srp_cr")) {
        ex.has_srp = 1;
        ex.srp_amrat = amrat;
        ex.srp_cr = cr;
    }
    let phot_names = [
        "phot_cov_00",
        "phot_cov_10",
        "phot_cov_11",
        "phot_cov_20",
        "phot_cov_21",
        "phot_cov_22",
    ];
    let phot: Vec<Option<f64>> = phot_names.iter().map(|n| c.of(n)).collect();
    if phot.iter().all(Option::is_some) {
        let p: Vec<f64> = phot.into_iter().map(|v| v.unwrap_or_default()).collect();
        ex.has_phot_cov = 1;
        ex.phot_cov = [[p[0], p[1], p[3]], [p[1], p[2], p[4]], [p[3], p[4], p[5]]];
    } else if phot.iter().any(Option::is_some) {
        return Err("orbit record carries part of a photometric covariance".to_string());
    }
    let cov_schema = narrow::<i32>("cov_schema", c.i("cov_schema"))?;
    let cov_state_width = narrow::<u8>("cov_state_width", c.i("cov_state_width"))?;
    let cov_layout_present = narrow::<u32>("cov_layout_present", c.i("cov_layout_present"))?;
    let cov_layout_considered =
        narrow::<u32>("cov_layout_considered", c.i("cov_layout_considered"))?;
    let cov_layout_marginalized =
        narrow::<u32>("cov_layout_marginalized", c.i("cov_layout_marginalized"))?;
    let cov_tri = c.l("cov_tri");
    let cov_kind = narrow::<u8>("cov_kind", c.i("cov_kind"))?;
    let cov_quality = narrow::<u8>("cov_quality", c.i("cov_quality"))?;
    let cov_rank = narrow::<u8>("cov_rank", c.i("cov_rank"))?;
    let cov_null_axes = narrow::<u32>("cov_null_axes", c.i("cov_null_axes"))?;
    let cov_min_eig_corr = c.of("cov_min_eig_corr");
    let cov_functional = narrow::<u8>("cov_functional", c.i("cov_functional"))?;
    let cov_provenance = narrow::<u8>("cov_provenance", c.i("cov_provenance"))?;
    let cov_asserted_source = narrow::<u8>("cov_asserted_source", c.i("cov_asserted_source"))?;
    let index = IndexColumns {
        kind: narrow::<u8>("cov_nonlin_kind", c.i("cov_nonlin_kind"))?,
        a: c.of("cov_nonlin_a"),
        b: c.of("cov_nonlin_b"),
        verdict: narrow::<u8>("cov_expansion_verdict", c.i("cov_expansion_verdict"))?,
        bound: c.of("cov_expansion_bound"),
    };
    let row = OrbitRow {
        orbit_id,
        object_id,
        epoch_mjd_tdb,
        elements,
        representation,
        frame,
        origin,
        covariance: None,
        cov_schema,
        cov_state_width,
        cov_layout_present,
        cov_layout_considered,
        cov_layout_marginalized,
        cov_tri,
        cov_kind,
        cov_quality,
        cov_rank,
        cov_null_axes,
        cov_min_eig_corr,
        cov_functional,
        cov_provenance,
        cov_asserted_source,
        a1,
        a2,
        a3,
        ng_alpha,
        ng_r0,
        ng_m,
        ng_n,
        ng_k,
        // The record's model values travel in `Extras`.
        model: ModelWire::default(),
        index,
    };
    Ok((row, ex))
}

/// Does this batch hold a joint that only a record can carry: a present
/// joint whose kind is not linear?
pub(super) fn batch_needs_record(batch: &EmpyreanOrbitBatch) -> bool {
    (0..batch.num_orbits).any(|i| {
        let o = unsafe { &*batch.orbits.add(i) };
        o.covariance.width > 0 && o.covariance.kind != EMPYREAN_COVARIANCE_KIND_LINEAR
    })
}

/// Validate the batch as a record and build its rows. Every structural
/// refusal the push boundary makes (layout, triangle length, width, epoch,
/// state-block disagreement, unknown or retired discriminant) is made here,
/// by name and by code; only a live non-linear kind is accepted.
fn records_for_write(batch: &EmpyreanOrbitBatch) -> Result<Vec<(OrbitRow, Extras)>, AbiError> {
    // The validation product is dropped: the file is written from the C joint.
    validate_batch_joints(batch)?;
    let mut out = Vec::with_capacity(batch.num_orbits);
    for (i, row) in batch_to_rows(batch)?.into_iter().enumerate() {
        let o = unsafe { &*batch.orbits.add(i) };
        if row.representation != "cartesian" {
            return Err(AbiError::from(format!(
                "orbit {i}: a record carries a Cartesian state, the engine's own orbit \
                 columns; this orbit is {}",
                row.representation
            )));
        }
        if o.n_thrust_arcs > 0 || o.n_dv_corrections > 0 {
            return Err(AbiError::from(format!(
                "orbit {i}: a continuous-thrust arc cannot be written to an orbit file; \
                 no orbit format serializes one"
            )));
        }
        out.push((row, Extras::of(o)));
    }
    Ok(out)
}

fn render_f64(v: f64) -> String {
    if v.is_finite() && v != 0.0 && (v.abs() >= 1.0e16 || v.abs() < 1.0e-5) {
        format!("{v:e}")
    } else {
        format!("{v}")
    }
}

fn parse_f64(name: &str, s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|e| format!("orbit record column {name}: cannot read {s:?} as a float ({e})"))
}

fn render_cell(c: &Cell) -> String {
    match c {
        Cell::F(v) => render_f64(*v),
        Cell::OF(v) => v.map(render_f64).unwrap_or_default(),
        Cell::I(v) => v.map(|x| x.to_string()).unwrap_or_default(),
        Cell::S(v) => v.clone().unwrap_or_default(),
        Cell::L(v) => v
            .as_ref()
            .map(|l| {
                l.iter()
                    .map(|x| render_f64(*x))
                    .collect::<Vec<_>>()
                    .join(";")
            })
            .unwrap_or_default(),
    }
}

fn parse_cell(name: &str, ty: Ty, s: &str) -> Result<Cell, String> {
    Ok(match ty {
        Ty::F => Cell::F(parse_f64(name, s)?),
        Ty::OF => Cell::OF(if s.is_empty() {
            None
        } else {
            Some(parse_f64(name, s)?)
        }),
        Ty::I => Cell::I(if s.is_empty() {
            None
        } else {
            Some(s.parse::<i64>().map_err(|e| {
                format!("orbit record column {name}: cannot read {s:?} as an integer ({e})")
            })?)
        }),
        Ty::S => Cell::S(Some(s.to_string())),
        Ty::SN => Cell::S(if s.is_empty() {
            None
        } else {
            Some(s.to_string())
        }),
        Ty::L => Cell::L(if s.is_empty() {
            None
        } else {
            Some(
                s.split(';')
                    .map(|t| parse_f64(name, t))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        }),
    })
}

/// Write the batch as a csv orbit record.
pub(super) fn write_csv(path: &Path, batch: &EmpyreanOrbitBatch) -> Result<(), AbiError> {
    let records = records_for_write(batch)?;
    let mut wtr = csv::Writer::from_path(path).map_err(|e| format!("csv create: {e}"))?;
    let payload = payload_fields();
    wtr.write_record(
        COLUMNS
            .iter()
            .map(|(n, _)| *n)
            .chain(payload.iter().map(|f| f.name().as_str())),
    )
    .map_err(|e| format!("csv write: {e}"))?;
    for (row, ex) in &records {
        let cells = row_to_cells(row, ex);
        let mut fields: Vec<String> = cells
            .0
            .iter()
            .map(|c| render_cell(c.as_ref().expect("every record cell is set")))
            .collect();
        fields.extend(payload.iter().map(|_| String::new()));
        wtr.write_record(&fields)
            .map_err(|e| format!("csv write: {e}"))?;
    }
    wtr.flush().map_err(|e| format!("csv flush: {e}"))?;
    Ok(())
}

/// Is this csv file an orbit record (its header carries the record marker)?
pub(super) fn csv_is_record(path: &Path) -> Result<bool, String> {
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let headers = rdr.headers().map_err(|e| format!("csv header: {e}"))?;
    Ok(headers.iter().any(|h| h == RECORD_CSV_MARKER))
}

/// Read a csv orbit record.
pub(super) fn read_csv(path: &Path) -> Result<EmpyreanOrbitBatch, String> {
    let mut rdr = csv::Reader::from_path(path).map_err(|e| format!("csv open: {e}"))?;
    let headers: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("csv header: {e}"))?
        .iter()
        .map(str::to_string)
        .collect();
    for h in &headers {
        if !COLUMNS.iter().any(|(n, _)| n == h) && !is_payload_column(h) {
            return Err(format!("orbit record csv has an unknown column {h:?}"));
        }
    }
    let mut position: Vec<Option<usize>> = Vec::with_capacity(COLUMNS.len());
    for (name, _) in COLUMNS {
        let at = headers.iter().position(|h| h == name);
        if at.is_none() && !OPTIONAL_ON_READ.contains(name) {
            return Err(format!("orbit record csv is missing the column {name:?}"));
        }
        position.push(at);
    }
    let mut rows = Vec::new();
    let mut extras = Vec::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| format!("csv read: {e}"))?;
        let mut cells = Cells::new();
        for (k, (name, ty)) in COLUMNS.iter().enumerate() {
            // A column an older file lacks reads as empty.
            let text = match position[k] {
                Some(at) => rec
                    .get(at)
                    .ok_or_else(|| format!("orbit record csv row is short of column {name:?}"))?,
                None => "",
            };
            cells.set(name, parse_cell(name, *ty, text)?);
        }
        let (row, ex) = cells_to_row(cells)?;
        rows.push(row);
        extras.push(ex);
    }
    finish(rows, extras)
}

fn finish(rows: Vec<OrbitRow>, extras: Vec<Extras>) -> Result<EmpyreanOrbitBatch, String> {
    let batch = rows_to_batch(rows)?;
    for (i, ex) in extras.iter().enumerate() {
        let o = unsafe { &mut *batch.orbits.add(i) };
        ex.apply(o);
    }
    Ok(batch)
}

fn arrow_type(ty: Ty) -> DataType {
    match ty {
        Ty::F | Ty::OF => DataType::Float64,
        Ty::I => DataType::Int64,
        Ty::S | Ty::SN => DataType::Utf8,
        Ty::L => DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
    }
}

/// Write the batch as a parquet orbit record.
pub(super) fn write_parquet(path: &Path, batch: &EmpyreanOrbitBatch) -> Result<(), AbiError> {
    let records = records_for_write(batch)?;
    let all_cells: Vec<Cells> = records.iter().map(|(r, e)| row_to_cells(r, e)).collect();
    let payload = payload_fields();
    let mut fields: Vec<Field> = COLUMNS
        .iter()
        .map(|(n, ty)| Field::new(*n, arrow_type(*ty), !matches!(ty, Ty::F | Ty::S)))
        .collect();
    fields.extend(payload.iter().cloned());
    let mut metadata = HashMap::new();
    metadata.insert(
        RECORD_METADATA_KEY.to_string(),
        RECORD_METADATA_VALUE.to_string(),
    );
    let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(COLUMNS.len());
    for (k, (_name, ty)) in COLUMNS.iter().enumerate() {
        let cell = |r: usize| {
            all_cells[r].0[k]
                .as_ref()
                .expect("every record cell is set")
        };
        let n = all_cells.len();
        let array: ArrayRef = match ty {
            Ty::F | Ty::OF => {
                let mut b = Float64Builder::with_capacity(n);
                for r in 0..n {
                    match cell(r) {
                        Cell::F(v) => b.append_value(*v),
                        Cell::OF(v) => b.append_option(*v),
                        c => unreachable!("float column holds {c:?}"),
                    }
                }
                Arc::new(b.finish())
            }
            Ty::I => {
                let mut b = Int64Builder::with_capacity(n);
                for r in 0..n {
                    match cell(r) {
                        Cell::I(v) => b.append_option(*v),
                        c => unreachable!("integer column holds {c:?}"),
                    }
                }
                Arc::new(b.finish())
            }
            Ty::S | Ty::SN => {
                let mut b = StringBuilder::with_capacity(n, n * 16);
                for r in 0..n {
                    match cell(r) {
                        Cell::S(v) => b.append_option(v.as_deref()),
                        c => unreachable!("string column holds {c:?}"),
                    }
                }
                Arc::new(b.finish())
            }
            Ty::L => {
                let mut b = ListBuilder::new(Float64Builder::new());
                for r in 0..n {
                    match cell(r) {
                        Cell::L(Some(v)) => {
                            b.values().append_slice(v);
                            b.append(true);
                        }
                        Cell::L(None) => b.append(false),
                        c => unreachable!("list column holds {c:?}"),
                    }
                }
                Arc::new(b.finish())
            }
        };
        arrays.push(array);
    }
    for f in &payload {
        arrays.push(arrow::array::new_null_array(f.data_type(), all_cells.len()));
    }
    let rb = RecordBatch::try_new(schema.clone(), arrays)
        .map_err(|e| AbiError::from(format!("record batch: {e}")))?;
    let f = File::create(path).map_err(|e| format!("create: {e}"))?;
    let mut writer =
        ArrowWriter::try_new(f, schema, None).map_err(|e| format!("parquet writer: {e}"))?;
    writer
        .write(&rb)
        .map_err(|e| format!("parquet write: {e}"))?;
    writer.close().map_err(|e| format!("parquet close: {e}"))?;
    Ok(())
}

/// Is this parquet file an orbit record (its metadata carries the marker)?
pub(super) fn parquet_is_record(path: &Path) -> Result<bool, String> {
    let f = File::open(path).map_err(|e| format!("open: {e}"))?;
    let b =
        ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| format!("parquet open: {e}"))?;
    Ok(b.schema()
        .metadata()
        .get(RECORD_METADATA_KEY)
        .map(String::as_str)
        == Some(RECORD_METADATA_VALUE))
}

fn column<'a, T: 'static>(rb: &'a RecordBatch, name: &str) -> Result<&'a T, String> {
    let a = rb
        .column_by_name(name)
        .ok_or_else(|| format!("orbit record parquet is missing the column {name:?}"))?;
    a.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| format!("orbit record parquet column {name:?} has the wrong type"))
}

/// Read a parquet orbit record.
pub(super) fn read_parquet(path: &Path) -> Result<EmpyreanOrbitBatch, String> {
    let f = File::open(path).map_err(|e| format!("open: {e}"))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(f)
        .map_err(|e| format!("parquet open: {e}"))?
        .build()
        .map_err(|e| format!("parquet build: {e}"))?;
    let mut rows = Vec::new();
    let mut extras = Vec::new();
    for rb in reader {
        let rb = rb.map_err(|e| format!("parquet read: {e}"))?;
        for field in rb.schema().fields() {
            if !COLUMNS.iter().any(|(n, _)| *n == field.name()) && !is_payload_column(field.name())
            {
                return Err(format!(
                    "orbit record parquet has an unknown column {:?}",
                    field.name()
                ));
            }
        }
        for r in 0..rb.num_rows() {
            let mut cells = Cells::new();
            for (name, ty) in COLUMNS {
                // A column an older file lacks reads as empty.
                if OPTIONAL_ON_READ.contains(name) && rb.column_by_name(name).is_none() {
                    cells.set(
                        name,
                        match ty {
                            Ty::OF => Cell::OF(None),
                            _ => Cell::I(None),
                        },
                    );
                    continue;
                }
                let cell = match ty {
                    Ty::F | Ty::OF => {
                        let a: &Float64Array = column(&rb, name)?;
                        let v = (!a.is_null(r)).then(|| a.value(r));
                        if *ty == Ty::F {
                            Cell::F(v.ok_or_else(|| {
                                format!(
                                    "orbit record parquet column {name:?} is null in a required row"
                                )
                            })?)
                        } else {
                            Cell::OF(v)
                        }
                    }
                    Ty::I => {
                        let a: &Int64Array = column(&rb, name)?;
                        Cell::I((!a.is_null(r)).then(|| a.value(r)))
                    }
                    Ty::S | Ty::SN => {
                        let a: &StringArray = column(&rb, name)?;
                        Cell::S((!a.is_null(r)).then(|| a.value(r).to_string()))
                    }
                    Ty::L => {
                        let a: &ListArray = column(&rb, name)?;
                        if a.is_null(r) {
                            Cell::L(None)
                        } else {
                            let inner = a.value(r);
                            let v = inner.as_any().downcast_ref::<Float64Array>().ok_or_else(
                                || {
                                    format!(
                                        "orbit record parquet column {name:?} is not a float list"
                                    )
                                },
                            )?;
                            Cell::L(Some(v.values().to_vec()))
                        }
                    }
                };
                cells.set(name, cell);
            }
            let (row, ex) = cells_to_row(cells)?;
            rows.push(row);
            extras.push(ex);
        }
    }
    finish(rows, extras)
}

#[cfg(test)]
mod tests {
    use super::super::residual_writer_tests::tmp_dir;
    use super::super::*;
    use super::*;
    use crate::joint::wire_tags::*;
    use crate::propagate::{
        EMPYREAN_COVARIANCE_KIND_LINEAR, EMPYREAN_COVARIANCE_KIND_MIXTURE,
        EMPYREAN_COVARIANCE_KIND_MONTE_CARLO, EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
        EMPYREAN_COVARIANCE_KIND_SIGMA_POINT,
    };

    /// A one-orbit batch whose joint has `kind`, `present` parameter axes and a
    /// strictly increasing triangle, so a transposed, truncated or mis-tagged
    /// round trip is visible. The orbit also carries model values (photometry,
    /// SRP, a non-grav delay) the record must keep.
    fn batch(kind: u8, present: u32, tri_len_delta: isize) -> EmpyreanOrbitBatch {
        // SAFETY: `#[repr(C)]` POD plus pointers that zero-init to null.
        let mut orbit: EmpyreanOrbit = unsafe { std::mem::zeroed() };
        orbit.state = CoordinateState {
            epoch_mjd_tdb: 63340.25,
            elements: [1.1, 0.2, 0.03, -0.004, 0.017, 0.0006],
            covariance: [[0.0; 6]; 6],
            has_covariance: 0,
            representation: crate::od::EMPYREAN_REPRESENTATION_CARTESIAN,
            frame: 0,
            origin: 10,
        };
        orbit.non_grav_dt = 1.5;
        orbit.phot_system = 0;
        orbit.h_mag = 18.5;
        orbit.slope1 = 0.15;
        orbit.slope2 = 0.0;
        orbit.has_srp = 1;
        orbit.srp_amrat = 0.02;
        orbit.srp_cr = 1.3;
        orbit.a1 = 1.0e-9;
        let width = 6 + present.count_ones() as usize;
        let n = (width * (width + 1) / 2) as isize + tri_len_delta;
        // A positive-definite, strictly diagonal-dominant triangle with
        // distinct entries: diagonal 1e-3 * (k + 1), off-diagonal tiny.
        let mut tri = Vec::new();
        let mut k = 0usize;
        for i in 0..width {
            for j in 0..=i {
                tri.push(if i == j {
                    1.0e-3 * (i as f64 + 1.0)
                } else {
                    1.0e-9 * (1.0 + k as f64)
                });
                k += 1;
            }
        }
        tri.truncate(n as usize);
        orbit.covariance = crate::joint::packed_joint_from_json_wire(
            present,
            0,
            0,
            width as u8,
            tri,
            kind,
            EMPYREAN_JOINT_QUALITY_POSITIVE_DEFINITE,
            0,
            0,
            f64::NAN,
            EMPYREAN_JOINT_FUNCTIONAL_STATE,
            EMPYREAN_JOINT_PROVENANCE_DERIVED,
            EMPYREAN_JOINT_ASSERTED_SOURCE_NONE,
        );
        let id = crate::od::alloc_cstring_for_test("rec-orbit");
        EmpyreanOrbitBatch {
            orbits: Box::into_raw(Box::new(orbit)),
            orbit_ids: Box::into_raw(Box::new(id)),
            object_ids: Box::into_raw(Box::new(std::ptr::null_mut::<c_char>())),
            num_orbits: 1,
        }
    }

    type Write = unsafe extern "C" fn(*const c_char, *const EmpyreanOrbitBatch) -> i32;
    type Read = unsafe extern "C" fn(*const c_char, *mut EmpyreanOrbitBatch) -> i32;

    fn formats() -> [(&'static str, Write, Read); 3] {
        [
            ("csv", empyrean_orbits_write_csv, empyrean_orbits_read_csv),
            (
                "parquet",
                empyrean_orbits_write_parquet,
                empyrean_orbits_read_parquet,
            ),
            (
                "json",
                empyrean_orbits_write_json,
                empyrean_orbits_read_json,
            ),
        ]
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Every live non-linear kind, at the state width and with parameter
    /// axes, writes to every format and reads back with the same kind, width,
    /// axes, tags, triangle bits and model values.
    #[test]
    fn every_live_kind_round_trips_bit_for_bit_in_every_format() {
        let dir = tmp_dir("record-roundtrip");
        for kind in [
            EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
            EMPYREAN_COVARIANCE_KIND_MIXTURE,
            EMPYREAN_COVARIANCE_KIND_MONTE_CARLO,
            EMPYREAN_COVARIANCE_KIND_SIGMA_POINT,
        ] {
            for present in [0u32, 0b111] {
                let written = batch(kind, present, 0);
                for (fname, write, read) in formats() {
                    let what = format!("kind {kind} present {present:#b} {fname}");
                    let path = dir.join(format!("{kind}_{present}.{fname}"));
                    let c_path = CString::new(path.display().to_string()).unwrap();
                    let rc = unsafe { write(c_path.as_ptr(), &written) };
                    assert_eq!(rc, 0, "{what}: write: {}", last_error());
                    let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
                    let rc = unsafe { read(c_path.as_ptr(), &mut back) };
                    assert_eq!(rc, 0, "{what}: read: {}", last_error());
                    assert_eq!(back.num_orbits, 1, "{what}");
                    let (got, want) = unsafe { (&*back.orbits, &*written.orbits) };
                    assert_eq!(got.covariance.kind, kind, "{what}: kind");
                    assert_eq!(got.covariance.width, want.covariance.width, "{what}: width");
                    assert_eq!(got.covariance.layout_present, present, "{what}: axes");
                    assert_eq!(got.covariance.quality, want.covariance.quality, "{what}");
                    assert_eq!(
                        got.covariance.functional, want.covariance.functional,
                        "{what}"
                    );
                    assert_eq!(
                        got.covariance.provenance, want.covariance.provenance,
                        "{what}"
                    );
                    let (g, w) = unsafe {
                        (
                            std::slice::from_raw_parts(got.covariance.tri, got.covariance.tri_len),
                            std::slice::from_raw_parts(
                                want.covariance.tri,
                                want.covariance.tri_len,
                            ),
                        )
                    };
                    assert_eq!(g.len(), w.len(), "{what}: triangle length");
                    for (i, (a, b)) in g.iter().zip(w).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{what}: triangle entry {i}");
                    }
                    assert_eq!(
                        got.state.epoch_mjd_tdb.to_bits(),
                        want.state.epoch_mjd_tdb.to_bits()
                    );
                    for k in 0..6 {
                        assert_eq!(
                            got.state.elements[k].to_bits(),
                            want.state.elements[k].to_bits(),
                            "{what}: element {k}"
                        );
                    }
                    if fname != "json" {
                        // The record also holds the model values json drops.
                        assert_eq!(got.non_grav_dt, 1.5, "{what}: non-grav delay");
                        assert_eq!(got.h_mag, 18.5, "{what}: photometry");
                        assert_eq!((got.has_srp, got.srp_cr), (1, 1.3), "{what}: srp");
                    }
                    unsafe { empyrean_orbits_batch_free(&mut back) };
                }
                let mut written = written;
                unsafe { empyrean_orbits_batch_free(&mut written) };
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn index_of(
        verdict: i32,
        kind: i32,
        first: f64,
        second: f64,
    ) -> crate::joint::EmpyreanExpansionIndex {
        crate::joint::EmpyreanExpansionIndex {
            verdict,
            kind,
            first,
            second,
        }
    }

    /// A row's own expansion index survives a write and a read in every
    /// format and for the linear (engine) and non-linear (record) writers
    /// alike: the value with its kind, or the named reason. A row that carries
    /// none is never read back as an index formed with the value zero; the
    /// engine's parquet cannot state "not applicable", so it states the
    /// nearest named reason, that nothing was propagated.
    #[test]
    fn a_rows_expansion_index_round_trips_in_every_format() {
        use crate::joint::*;
        let whitened = EMPYREAN_NONLINEARITY_KIND_STATE_EXPANSION_WHITENED;
        let dir = tmp_dir("record-index");
        let cases = [
            index_of(
                EMPYREAN_EXPANSION_INDEX_FORMED,
                whitened,
                5.332016772916742,
                0.31796098012734514,
            ),
            index_of(EMPYREAN_EXPANSION_INDEX_FORMED, whitened, 1.0e-5, 2.0e-5),
            index_of(EMPYREAN_EXPANSION_INDEX_FORMED, whitened, 0.2, 7.5),
            index_of(
                EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED,
                0,
                f64::NAN,
                f64::NAN,
            ),
            index_of(
                EMPYREAN_EXPANSION_INDEX_CURVATURE_NOT_RETAINED,
                0,
                f64::NAN,
                f64::NAN,
            ),
            index_of(
                EMPYREAN_EXPANSION_INDEX_ASSESSMENT_FAILED,
                0,
                f64::NAN,
                f64::NAN,
            ),
            index_of(
                EMPYREAN_EXPANSION_INDEX_BOTH_BLOCKS_NOT_POSITIVE_DEFINITE,
                0,
                f64::NAN,
                f64::NAN,
            ),
            EmpyreanExpansionIndex::NOT_APPLICABLE,
        ];
        let bits =
            |i: &EmpyreanExpansionIndex| (i.verdict, i.kind, i.first.to_bits(), i.second.to_bits());
        for kind in [
            EMPYREAN_COVARIANCE_KIND_LINEAR,
            EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
            EMPYREAN_COVARIANCE_KIND_MONTE_CARLO,
        ] {
            for (n, want) in cases.iter().enumerate() {
                let mut written = batch(kind, 0, 0);
                unsafe { (*written.orbits).covariance.expansion_index = *want };
                for (fname, write, read) in formats() {
                    let what = format!("kind {kind} index {n} {fname}");
                    let path = dir.join(format!("{kind}_{n}.{fname}"));
                    let c_path = CString::new(path.display().to_string()).unwrap();
                    let rc = unsafe { write(c_path.as_ptr(), &written) };
                    assert_eq!(rc, 0, "{what}: write: {}", last_error());
                    let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
                    let rc = unsafe { read(c_path.as_ptr(), &mut back) };
                    assert_eq!(rc, 0, "{what}: read: {}", last_error());
                    let got = unsafe { (*back.orbits).covariance.expansion_index };
                    let expected = if want.verdict == EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE
                        && fname == "parquet"
                        && kind == EMPYREAN_COVARIANCE_KIND_LINEAR
                    {
                        index_of(
                            EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED,
                            0,
                            f64::NAN,
                            f64::NAN,
                        )
                    } else {
                        *want
                    };
                    assert_eq!(bits(&got), bits(&expected), "{what}");
                    unsafe { empyrean_orbits_batch_free(&mut back) };
                }
                unsafe { empyrean_orbits_batch_free(&mut written) };
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A file written before the index was recorded (no index columns) reads
    /// as not applicable, in the record and JSON formats.
    #[test]
    fn a_record_without_index_columns_still_reads_as_not_applicable() {
        let dir = tmp_dir("record-old");
        let mut written = batch(EMPYREAN_COVARIANCE_KIND_SECOND_ORDER, 0, 0);
        unsafe {
            (*written.orbits).covariance.expansion_index =
                crate::joint::EmpyreanExpansionIndex::NOT_APPLICABLE
        };
        let csv = dir.join("old.csv");
        let c = CString::new(csv.display().to_string()).unwrap();
        assert_eq!(
            unsafe { empyrean_orbits_write_csv(c.as_ptr(), &written) },
            0
        );
        // Strip the five index columns the way an older writer would have
        // left them out.
        let text = std::fs::read_to_string(&csv).unwrap();
        let mut rdr = csv::Reader::from_reader(text.as_bytes());
        let headers: Vec<String> = rdr.headers().unwrap().iter().map(str::to_string).collect();
        let keep: Vec<usize> = (0..headers.len())
            .filter(|&k| {
                !headers[k].starts_with("cov_nonlin_") && !headers[k].starts_with("cov_expansion_")
            })
            .collect();
        let mut wtr = csv::Writer::from_path(&csv).unwrap();
        wtr.write_record(keep.iter().map(|&k| headers[k].as_str()))
            .unwrap();
        for rec in rdr.records() {
            let rec = rec.unwrap();
            wtr.write_record(keep.iter().map(|&k| rec.get(k).unwrap()))
                .unwrap();
        }
        wtr.flush().unwrap();
        drop(wtr);
        let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { empyrean_orbits_read_csv(c.as_ptr(), &mut back) },
            0,
            "{}",
            last_error()
        );
        assert_eq!(
            unsafe { (*back.orbits).covariance.expansion_index.verdict },
            crate::joint::EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE
        );
        unsafe { empyrean_orbits_batch_free(&mut back) };
        unsafe { empyrean_orbits_batch_free(&mut written) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every non-linear record carries the engine's full covariance column
    /// block, whichever method produced it, so a propagated state has the same
    /// covariance columns for second-order, sigma-point, Monte Carlo and mixture
    /// as for first-order.
    #[test]
    fn every_record_carries_the_engines_covariance_columns() {
        let dir = tmp_dir("record-schema");
        // The engine's own file, for a linear joint, names the columns every
        // method must write: the same names, whichever kind produced the row.
        let engine_names: std::collections::BTreeSet<String> = {
            let mut linear = batch(EMPYREAN_COVARIANCE_KIND_LINEAR, 0, 0);
            let path = dir.join("linear.parquet");
            let c = CString::new(path.display().to_string()).unwrap();
            assert_eq!(
                unsafe { empyrean_orbits_write_parquet(c.as_ptr(), &linear) },
                0
            );
            let f = File::open(&path).unwrap();
            let schema = ParquetRecordBatchReaderBuilder::try_new(f)
                .unwrap()
                .schema()
                .clone();
            unsafe { empyrean_orbits_batch_free(&mut linear) };
            schema.fields().iter().map(|f| f.name().clone()).collect()
        };
        for kind in [
            EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
            EMPYREAN_COVARIANCE_KIND_SIGMA_POINT,
            EMPYREAN_COVARIANCE_KIND_MONTE_CARLO,
            EMPYREAN_COVARIANCE_KIND_MIXTURE,
        ] {
            let mut written = batch(kind, 0, 0);
            let path = dir.join(format!("{kind}.parquet"));
            let c = CString::new(path.display().to_string()).unwrap();
            assert_eq!(
                unsafe { empyrean_orbits_write_parquet(c.as_ptr(), &written) },
                0
            );
            let f = File::open(&path).unwrap();
            let schema = ParquetRecordBatchReaderBuilder::try_new(f)
                .unwrap()
                .schema()
                .clone();
            let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            let got: std::collections::BTreeSet<String> =
                names.iter().map(|n| n.to_string()).collect();
            assert_eq!(
                got, engine_names,
                "kind {kind}: the record's columns are not the engine's"
            );
            for want in [
                "cov_shift",
                "cov_skew",
                "cov_nonlin_kind",
                "cov_expansion_verdict",
                "cov_expansion_bound",
                "cov_mc_seed",
                "cov_mc_n_samples",
                "cov_sp_n_nodes",
                "cov_mix_components",
                "cov_mix_weight_flown",
                "ng_model",
                "object_class",
            ] {
                assert!(names.contains(&want), "kind {kind}: no column {want}");
            }
            unsafe { empyrean_orbits_batch_free(&mut written) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A JSON orbit file carries everything the parquet row carries of the
    /// orbit's model: the non-grav delay, the SRP slot, the photometric block
    /// and its covariance. An orbit with none of them reads back with none.
    #[test]
    fn json_round_trips_the_model_values_parquet_carries() {
        let dir = tmp_dir("json-model");
        for kind in [
            EMPYREAN_COVARIANCE_KIND_LINEAR,
            EMPYREAN_COVARIANCE_KIND_SECOND_ORDER,
        ] {
            let mut written = batch(kind, 0, 0);
            unsafe {
                let o = &mut *written.orbits;
                o.has_phot_covariance = 1;
                o.phot_covariance = [
                    [0.01, 0.002, 0.003],
                    [0.002, 0.04, 0.005],
                    [0.003, 0.005, 0.09],
                ];
            }
            let path = dir.join(format!("m{kind}.json"));
            let c = CString::new(path.display().to_string()).unwrap();
            assert_eq!(
                unsafe { empyrean_orbits_write_json(c.as_ptr(), &written) },
                0
            );
            let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
            assert_eq!(
                unsafe { empyrean_orbits_read_json(c.as_ptr(), &mut back) },
                0,
                "{}",
                last_error()
            );
            let (g, w) = unsafe { (&*back.orbits, &*written.orbits) };
            assert_eq!(
                g.non_grav_dt.to_bits(),
                w.non_grav_dt.to_bits(),
                "kind {kind}"
            );
            assert_eq!(g.phot_system, w.phot_system);
            assert_eq!(g.h_mag.to_bits(), w.h_mag.to_bits());
            assert_eq!(g.slope1.to_bits(), w.slope1.to_bits());
            assert_eq!(g.slope2.to_bits(), w.slope2.to_bits());
            assert_eq!(
                (g.has_srp, g.srp_amrat.to_bits(), g.srp_cr.to_bits()),
                (w.has_srp, w.srp_amrat.to_bits(), w.srp_cr.to_bits())
            );
            assert_eq!(g.has_phot_covariance, 1);
            assert_eq!(g.phot_covariance, w.phot_covariance);
            unsafe { empyrean_orbits_batch_free(&mut back) };
            unsafe { empyrean_orbits_batch_free(&mut written) };
        }
        // An orbit with no model values writes none and reads none.
        let mut bare = batch(EMPYREAN_COVARIANCE_KIND_LINEAR, 0, 0);
        unsafe {
            let o = &mut *bare.orbits;
            o.non_grav_dt = f64::NAN;
            o.phot_system = -1;
            o.h_mag = f64::NAN;
            o.slope1 = 0.0;
            o.has_srp = 0;
            o.srp_amrat = 0.0;
            o.srp_cr = 0.0;
        }
        let path = dir.join("bare.json");
        let c = CString::new(path.display().to_string()).unwrap();
        assert_eq!(unsafe { empyrean_orbits_write_json(c.as_ptr(), &bare) }, 0);
        let text = std::fs::read_to_string(&path).unwrap();
        for key in [
            "srp_amrat",
            "non_grav_dt",
            "phot_system",
            "h_mag",
            "phot_cov_00",
        ] {
            assert!(!text.contains(key), "a bare orbit writes no {key}");
        }
        let mut back: EmpyreanOrbitBatch = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { empyrean_orbits_read_json(c.as_ptr(), &mut back) },
            0
        );
        let g = unsafe { &*back.orbits };
        assert!(g.non_grav_dt.is_nan() && g.phot_system == -1 && g.has_srp == 0);
        unsafe { empyrean_orbits_batch_free(&mut back) };
        unsafe { empyrean_orbits_batch_free(&mut bare) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A linear batch keeps the engine's own files: the record marker is not
    /// there, so every existing file and reader behaves as before.
    #[test]
    fn a_linear_batch_is_not_written_as_a_record() {
        let dir = tmp_dir("record-linear");
        let mut written = batch(EMPYREAN_COVARIANCE_KIND_LINEAR, 0, 0);
        assert!(!batch_needs_record(&written));
        let pq = dir.join("l.parquet");
        let csv = dir.join("l.csv");
        for (p, w) in [
            (&pq, empyrean_orbits_write_parquet as Write),
            (&csv, empyrean_orbits_write_csv),
        ] {
            let c = CString::new(p.display().to_string()).unwrap();
            assert_eq!(unsafe { w(c.as_ptr(), &written) }, 0, "{}", last_error());
        }
        assert!(
            !parquet_is_record(&pq).unwrap(),
            "a linear parquet is the engine's"
        );
        assert!(
            !csv_is_record(&csv).unwrap(),
            "a linear csv is the engine's"
        );
        unsafe { empyrean_orbits_batch_free(&mut written) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A non-linear batch is a record, marked as one.
    #[test]
    fn a_non_linear_batch_is_written_as_a_marked_record() {
        let dir = tmp_dir("record-marked");
        let mut written = batch(EMPYREAN_COVARIANCE_KIND_MONTE_CARLO, 0, 0);
        assert!(batch_needs_record(&written));
        for (name, w) in [
            ("m.parquet", empyrean_orbits_write_parquet as Write),
            ("m.csv", empyrean_orbits_write_csv),
        ] {
            let p = dir.join(name);
            let c = CString::new(p.display().to_string()).unwrap();
            assert_eq!(unsafe { w(c.as_ptr(), &written) }, 0, "{}", last_error());
        }
        assert!(parquet_is_record(&dir.join("m.parquet")).unwrap());
        assert!(csv_is_record(&dir.join("m.csv")).unwrap());
        unsafe { empyrean_orbits_batch_free(&mut written) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Structural damage is refused by name when a record is written, in every
    /// format: a triangle one entry short, and a retired kind discriminant.
    #[test]
    fn structural_damage_is_refused_by_name_in_every_format() {
        let dir = tmp_dir("record-damage");
        for (what, kind, delta, needle) in [
            (
                "short triangle",
                EMPYREAN_COVARIANCE_KIND_MONTE_CARLO,
                -1,
                "triangle",
            ),
            ("retired kind", 2u8, 0, "retired"),
        ] {
            let mut written = batch(kind, 0, delta);
            for (fname, write, _) in formats() {
                let p = dir.join(format!("d.{fname}"));
                let c = CString::new(p.display().to_string()).unwrap();
                let rc = unsafe { write(c.as_ptr(), &written) };
                assert_ne!(rc, 0, "{what} {fname}: must be refused");
                let e = last_error();
                assert!(
                    e.to_lowercase().contains(needle),
                    "{what} {fname}: the refusal must name the cause, got {e}"
                );
            }
            unsafe { empyrean_orbits_batch_free(&mut written) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The prior gate is unchanged: the same non-linear joint is refused as
    /// an input prior, by name, at the point of use.
    #[test]
    fn a_non_linear_joint_is_still_refused_as_an_input_prior() {
        let mut written = batch(EMPYREAN_COVARIANCE_KIND_SECOND_ORDER, 0, 0);
        let err = batch_to_orbits(&written).expect_err("a prior must be linear");
        assert_eq!(
            err.code,
            Some(crate::joint::EMPYREAN_PUSH_UNSUPPORTED_INPUT_KIND),
            "{}",
            err.message
        );
        unsafe { empyrean_orbits_batch_free(&mut written) };
    }
}
