//! The library's typed result rows as [`Table`]s, under the column names the
//! Python tables flatten to (`epochs.mjd`, `coordinates.x`, ...), so a file
//! written here and a table Python returns read the same.
//!
//! Python keeps a time scale, a frame and the like as attributes of the
//! table rather than as columns. A file has no attributes in every format,
//! so each of them is written as a column of its own beside the value it
//! qualifies (`epochs.scale`, `coordinates.epochs.scale`,
//! `coordinates.frame`): the column names Python has are all present, with
//! the same values, and the only additions are those.

use anyhow::Result;
use empyrean::{EncounterPoint, Epoch, TimeScale};

use super::table::{Column, Table};

pub fn scale_name(s: TimeScale) -> &'static str {
    match s {
        TimeScale::UTC => "utc",
        TimeScale::TDB => "tdb",
    }
}

/// The two columns of an epoch: its MJD in its own scale, and the scale.
pub fn epoch_columns(table: Table, prefix: &str, epochs: &[Epoch]) -> Table {
    table
        .with(
            &format!("{prefix}.mjd"),
            Column::F64(epochs.iter().map(|e| Some(e.mjd())).collect()),
        )
        .with(
            &format!("{prefix}.scale"),
            Column::Str(
                epochs
                    .iter()
                    .map(|e| Some(scale_name(e.scale()).to_string()))
                    .collect(),
            ),
        )
}

/// The names of the 21 lower-triangle covariance entries, in the order the
/// Python coordinate tables flatten them: row by row, each row left to
/// right, named `cov_<column axis>_<row axis>`.
pub fn covariance_names() -> Vec<String> {
    const AXES: [&str; 6] = ["x", "y", "z", "vx", "vy", "vz"];
    let mut out = Vec::with_capacity(21);
    for (i, row) in AXES.iter().enumerate() {
        for column in &AXES[..=i] {
            out.push(format!("cov_{column}_{row}"));
        }
    }
    out
}

/// Dense encounter points, as the Python `EncounterPoints` table.
pub fn encounters_table(points: &[EncounterPoint]) -> Result<Table> {
    let epochs: Vec<Epoch> = points.iter().map(|p| p.epoch).collect();
    let mut t = Table::new()
        .with(
            "orbit_id",
            Column::Str(points.iter().map(|p| Some(p.orbit_id.clone())).collect()),
        )
        .with(
            "object_id",
            Column::Str(points.iter().map(|p| p.object_id.clone()).collect()),
        )
        .with(
            "body",
            Column::Str(points.iter().map(|p| Some(p.body.to_string())).collect()),
        )
        .with(
            "encounter",
            Column::I64(points.iter().map(|p| Some(p.encounter as i64)).collect()),
        );
    t = epoch_columns(t, "coordinates.epochs", &epochs);
    let comp = |f: &dyn Fn(&EncounterPoint) -> f64| -> Column {
        Column::F64(points.iter().map(|p| Some(f(p))).collect())
    };
    t = t
        .with("coordinates.x", comp(&|p| p.position[0]))
        .with("coordinates.y", comp(&|p| p.position[1]))
        .with("coordinates.z", comp(&|p| p.position[2]))
        .with("coordinates.vx", comp(&|p| p.velocity[0]))
        .with("coordinates.vy", comp(&|p| p.velocity[1]))
        .with("coordinates.vz", comp(&|p| p.velocity[2]));
    let names = covariance_names();
    let mut k = 0;
    for i in 0..6 {
        for j in 0..=i {
            t = t.with(
                &format!("coordinates.covariance.{}", names[k]),
                Column::F64(
                    points
                        .iter()
                        .map(|p| p.covariance.map(|c| c[i][j]))
                        .collect(),
                ),
            );
            k += 1;
        }
    }
    Ok(t.with(
        "coordinates.origin",
        Column::Str(points.iter().map(|p| Some(p.origin.to_string())).collect()),
    )
    .with(
        "coordinates.frame",
        Column::Str(points.iter().map(|p| Some(p.frame.to_string())).collect()),
    )
    .with(
        "distance_km",
        Column::F64(points.iter().map(|p| p.distance_km).collect()),
    ))
}

// ── Impact probabilities and B-planes ───────────────────────────────

fn method_label(m: &empyrean::UncertaintyMethod) -> &'static str {
    use empyrean::UncertaintyMethod as M;
    match m {
        M::FirstOrder => "first_order",
        M::SecondOrder => "second_order",
        M::SigmaPoint => "sigma_point",
        M::MonteCarlo { .. } => "monte_carlo",
        M::Auto => "auto",
        M::Mixture { .. } => "gaussian_mixture",
    }
}

/// A NaN sentinel is a null, as in the Python tables.
fn nan_null(v: impl Iterator<Item = f64>) -> Column {
    Column::F64(v.map(|x| (!x.is_nan()).then_some(x)).collect())
}

/// A count of zero is a null: the row's method drew no sample.
fn zero_null(v: impl Iterator<Item = u64>) -> Column {
    Column::U64(v.map(|x| (x != 0).then_some(x)).collect())
}

/// Impact probabilities, as the Python `ImpactProbabilities` table: the
/// closest-approach epoch is in the scale of the request.
pub fn impact_table(rows: &[empyrean::ImpactProbability]) -> Table {
    let epochs: Vec<Epoch> = rows.iter().map(|r| r.epoch).collect();
    let mut t = Table::new()
        .with(
            "method",
            Column::Str(
                rows.iter()
                    .map(|r| Some(method_label(&r.method).into()))
                    .collect(),
            ),
        )
        .with(
            "orbit_id",
            Column::Str(rows.iter().map(|r| Some(r.orbit_id.clone())).collect()),
        )
        .with(
            "object_id",
            Column::Str(
                rows.iter()
                    .map(|r| (!r.object_id.is_empty()).then(|| r.object_id.clone()))
                    .collect(),
            ),
        )
        .with(
            "body",
            Column::Str(rows.iter().map(|r| Some(r.body.to_string())).collect()),
        );
    t = epoch_columns(t, "epochs", &epochs);
    let f = |g: &dyn Fn(&empyrean::ImpactProbability) -> f64| -> Column {
        Column::F64(rows.iter().map(|r| Some(g(r))).collect())
    };
    let n = |g: &dyn Fn(&empyrean::ImpactProbability) -> f64| nan_null(rows.iter().map(g));
    t.with("miss_distance_au", f(&|r| r.miss_distance_au))
        .with("miss_distance_km", f(&|r| r.miss_distance_km))
        .with("effective_radius_au", f(&|r| r.effective_radius_au))
        .with("effective_radius_km", f(&|r| r.effective_radius_km))
        .with("sigma_distance_au", f(&|r| r.sigma_distance_au))
        .with("sigma_distance_km", f(&|r| r.sigma_distance_km))
        .with("ip_linear", f(&|r| r.ip_linear))
        .with(
            "relative_velocity_au_day",
            f(&|r| r.relative_velocity_au_day),
        )
        .with("ip_second_order", n(&|r| r.ip_second_order))
        .with("nonlinearity", n(&|r| r.nonlinearity))
        .with("ip_agm", n(&|r| r.ip_agm))
        .with("ip_mc", n(&|r| r.ip_mc))
        .with(
            "mc_n_samples",
            zero_null(rows.iter().map(|r| r.mc_n_samples)),
        )
        .with(
            "mc_n_impacts",
            Column::U64(
                rows.iter()
                    .map(|r| (r.mc_n_samples != 0).then_some(r.mc_n_impacts))
                    .collect(),
            ),
        )
        .with("impact_latitude_deg", n(&|r| r.impact_latitude_deg))
        .with("impact_longitude_deg", n(&|r| r.impact_longitude_deg))
        .with("impact_altitude_km", n(&|r| r.impact_altitude_km))
        .with("mc_interval_lo", n(&|r| r.mc_interval_lo))
        .with("mc_interval_hi", n(&|r| r.mc_interval_hi))
        .with(
            "mean_distance_second_order_au",
            n(&|r| r.mean_distance_second_order_au),
        )
        .with(
            "sigma_distance_second_order_au",
            n(&|r| r.sigma_distance_second_order_au),
        )
        .with("skewness", n(&|r| r.skewness))
        .with(
            "gradient",
            Column::ListF64(rows.iter().map(|r| Some(r.gradient.to_vec())).collect()),
        )
        .with(
            "distance_hessian",
            Column::ListF64(
                rows.iter()
                    .map(|r| {
                        let flat: Vec<f64> = r.distance_hessian.iter().flatten().copied().collect();
                        // The absent sentinel is a whole matrix of NaN.
                        (!flat.iter().all(|x| x.is_nan())).then_some(flat)
                    })
                    .collect(),
            ),
        )
        .with(
            "agm_components",
            zero_null(rows.iter().map(|r| r.agm_components)),
        )
        .with("ip_sigma_point", n(&|r| r.ip_sigma_point))
}

/// B-planes, as the Python `BPlanes` table.
pub fn b_plane_table(rows: &[empyrean::BPlane]) -> Table {
    let epochs: Vec<Epoch> = rows.iter().map(|r| r.epoch).collect();
    let mut t = Table::new()
        .with(
            "orbit_id",
            Column::Str(rows.iter().map(|r| Some(r.orbit_id.clone())).collect()),
        )
        .with(
            "uncertainty_status",
            Column::Str(
                rows.iter()
                    .map(|r| Some(r.uncertainty_status.as_str().to_string()))
                    .collect(),
            ),
        )
        .with(
            "method",
            Column::Str(
                rows.iter()
                    .map(|r| Some(method_label(&r.method).into()))
                    .collect(),
            ),
        )
        .with(
            "body",
            Column::Str(rows.iter().map(|r| Some(r.body.to_string())).collect()),
        );
    t = epoch_columns(t, "epochs", &epochs);
    let f = |g: &dyn Fn(&empyrean::BPlane) -> f64| -> Column {
        Column::F64(rows.iter().map(|r| Some(g(r))).collect())
    };
    let n = |g: &dyn Fn(&empyrean::BPlane) -> f64| nan_null(rows.iter().map(g));
    t.with("b_dot_t_km", f(&|r| r.b_dot_t_km))
        .with("b_dot_r_km", f(&|r| r.b_dot_r_km))
        .with("b_mag_km", f(&|r| r.b_mag_km))
        .with("v_inf_km_s", f(&|r| r.v_inf_km_s))
        .with("effective_radius_km", f(&|r| r.effective_radius_km))
        .with("body_radius_km", f(&|r| r.body_radius_km))
        .with("cov_tt_km2", n(&|r| r.cov_b_plane[0]))
        .with("cov_tr_km2", n(&|r| r.cov_b_plane[1]))
        .with("cov_rr_km2", n(&|r| r.cov_b_plane[2]))
        .with("semi_major_3sig_km", n(&|r| r.semi_major_3sig_km))
        .with("semi_minor_3sig_km", n(&|r| r.semi_minor_3sig_km))
        .with("ellipse_angle_rad", n(&|r| r.ellipse_angle_rad))
        .with("ip_linear", n(&|r| r.ip_linear))
        .with(
            "plane_refusal",
            Column::Str(
                rows.iter()
                    .map(|r| r.plane_refusal.as_ref().map(|p| p.kind.name().to_string()))
                    .collect(),
            ),
        )
        .with(
            "plane_disc_refusal",
            Column::Str(
                rows.iter()
                    .map(|r| {
                        r.plane_refusal
                            .as_ref()
                            .and_then(|p| p.disc.map(|d| d.name().to_string()))
                    })
                    .collect(),
            ),
        )
        .with(
            "plane_refusal_message",
            Column::Str(
                rows.iter()
                    .map(|r| r.plane_refusal.as_ref().map(|p| p.message.clone()))
                    .collect(),
            ),
        )
}
