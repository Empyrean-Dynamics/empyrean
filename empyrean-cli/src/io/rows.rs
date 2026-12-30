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

// ── Joints ──────────────────────────────────────────────────────────

/// A statement the library may not have made: a NaN is a null, as in the
/// Python tables.
pub fn opt_null(v: impl Iterator<Item = Option<f64>>) -> Column {
    Column::F64(v.map(|x| x.filter(|x| !x.is_nan())).collect())
}

/// A covariance kind as the Python tables spell it, or a null.
pub fn kind_name(k: Option<empyrean::CovarianceKind>) -> Option<String> {
    k.map(|k| k.name().to_string())
}

/// The quality of a joint as its tag and the three numbers beside it, which
/// mean something only for the tag that carries them.
fn quality_cells(q: &empyrean::JointQuality) -> (&'static str, u64, u64, f64) {
    use empyrean::JointQuality as Q;
    match q {
        Q::PositiveDefinite => ("positive_definite", 0, 0, f64::NAN),
        Q::PositiveSemidefinite { rank, null_axes } => (
            "positive_semidefinite",
            u64::from(*rank),
            u64::from(*null_axes),
            f64::NAN,
        ),
        Q::Indefinite { min_eig_corr } => ("indefinite", 0, 0, *min_eig_corr),
        Q::Repaired { min_eig_corr } => ("repaired", 0, 0, *min_eig_corr),
    }
}

/// An expansion index as the four cells the Python `ExpansionIndex` has: the
/// verdict, and for a formed index its kind and its one or two values.
pub struct ExpansionCells {
    pub verdict: String,
    pub kind: Option<String>,
    pub first: Option<f64>,
    pub second: Option<f64>,
}

pub fn expansion_cells(i: &empyrean::ExpansionIndex) -> ExpansionCells {
    match i {
        empyrean::ExpansionIndex::Formed(n) => {
            let (first, second) = n.values();
            ExpansionCells {
                verdict: i.verdict_name().to_string(),
                kind: Some(n.kind_name().to_string()),
                first: Some(first),
                second,
            }
        }
        reason => ExpansionCells {
            verdict: reason.verdict_name().to_string(),
            kind: None,
            first: None,
            second: None,
        },
    }
}

/// The packed joints of a table as the columns the Python `PackedJoints`
/// column flattens to (`<prefix>.layout_present`, `<prefix>.tri`, ...): a row
/// with no joint is null in every one of them.
pub fn joint_columns(
    table: Table,
    prefix: &str,
    joints: &[Option<&empyrean::PackedJoint>],
) -> Table {
    use empyrean::{AssertedSource, JointFunctional, JointProvenance};
    let get = |f: &dyn Fn(&empyrean::PackedJoint) -> Option<String>| -> Column {
        Column::Str(joints.iter().map(|j| j.and_then(f)).collect())
    };
    let uint = |f: &dyn Fn(&empyrean::PackedJoint) -> u64| -> Column {
        Column::U64(joints.iter().map(|j| j.map(f)).collect())
    };
    let quality = |j: &empyrean::PackedJoint| quality_cells(&j.quality);
    let cells = |j: &Option<&empyrean::PackedJoint>| {
        j.and_then(|j| j.expansion_index.as_ref())
            .map(expansion_cells)
    };
    let index = |f: &dyn Fn(ExpansionCells) -> Option<String>| -> Column {
        Column::Str(joints.iter().map(|j| cells(j).and_then(f)).collect())
    };
    let index_value = |f: &dyn Fn(ExpansionCells) -> Option<f64>| -> Column {
        Column::F64(joints.iter().map(|j| cells(j).and_then(f)).collect())
    };
    table
        .with(
            &format!("{prefix}.layout_present"),
            uint(&|j| u64::from(j.layout.present)),
        )
        .with(
            &format!("{prefix}.layout_considered"),
            uint(&|j| u64::from(j.layout.considered)),
        )
        .with(
            &format!("{prefix}.layout_marginalized"),
            uint(&|j| u64::from(j.layout.marginalized)),
        )
        .with(&format!("{prefix}.width"), uint(&|j| u64::from(j.width)))
        .with(
            &format!("{prefix}.tri"),
            Column::ListF64(joints.iter().map(|j| j.map(|j| j.tri.clone())).collect()),
        )
        .with(
            &format!("{prefix}.kind"),
            get(&|j| Some(j.kind.name().to_string())),
        )
        .with(
            &format!("{prefix}.quality"),
            get(&|j| Some(quality(j).0.to_string())),
        )
        .with(&format!("{prefix}.cov_rank"), uint(&|j| quality(j).1))
        .with(&format!("{prefix}.cov_null_axes"), uint(&|j| quality(j).2))
        .with(
            &format!("{prefix}.cov_min_eig_corr"),
            Column::F64(joints.iter().map(|j| j.map(|j| quality(j).3)).collect()),
        )
        .with(
            &format!("{prefix}.functional"),
            get(&|j| {
                Some(
                    match j.functional {
                        JointFunctional::State => "state",
                        JointFunctional::Sky => "sky",
                        JointFunctional::DelayDoppler => "delay_doppler",
                    }
                    .to_string(),
                )
            }),
        )
        .with(
            &format!("{prefix}.provenance"),
            get(&|j| {
                Some(
                    match j.provenance {
                        JointProvenance::Derived => "derived",
                        JointProvenance::Asserted => "asserted",
                    }
                    .to_string(),
                )
            }),
        )
        .with(
            &format!("{prefix}.asserted_source"),
            get(&|j| {
                j.asserted_source.map(|s| {
                    match s {
                        AssertedSource::SBDB => "sbdb",
                        AssertedSource::ExternalFile => "external_file",
                    }
                    .to_string()
                })
            }),
        )
        .with(
            &format!("{prefix}.expansion_verdict"),
            index(&|c| Some(c.verdict)),
        )
        .with(&format!("{prefix}.expansion_kind"), index(&|c| c.kind))
        .with(
            &format!("{prefix}.expansion_first"),
            index_value(&|c| c.first),
        )
        .with(
            &format!("{prefix}.expansion_second"),
            index_value(&|c| c.second),
        )
}

// ── Visibility ──────────────────────────────────────────────────────

/// Epochs that may be absent, in the scale of the request: the MJD is null
/// where there is none, and the scale column (an attribute of the Python
/// table) is present on every row.
pub fn optional_epoch_columns(
    table: Table,
    prefix: &str,
    epochs: &[Option<Epoch>],
    scale: TimeScale,
) -> Result<Table> {
    let mjd = epochs
        .iter()
        .map(|e| {
            e.map(|e| e.to_scale(scale).map(|e| e.mjd()))
                .transpose()
                .map_err(anyhow::Error::from)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(table.with(&format!("{prefix}.mjd"), Column::F64(mjd)).with(
        &format!("{prefix}.scale"),
        Column::Str(
            epochs
                .iter()
                .map(|_| Some(scale_name(scale).into()))
                .collect(),
        ),
    ))
}

pub fn present_epoch_columns(
    table: Table,
    prefix: &str,
    epochs: &[Epoch],
    scale: TimeScale,
) -> Result<Table> {
    let some: Vec<Option<Epoch>> = epochs.iter().copied().map(Some).collect();
    optional_epoch_columns(table, prefix, &some, scale)
}

fn gate_name(g: Option<empyrean::Gate>) -> Option<String> {
    g.map(|g| {
        match g {
            empyrean::Gate::Elongation => "elongation",
            empyrean::Gate::Magnitude => "magnitude",
            empyrean::Gate::Elevation => "elevation",
            empyrean::Gate::Darkness => "darkness",
            empyrean::Gate::EndOfNight => "end_of_night",
        }
        .to_string()
    })
}

fn policy_name(p: &empyrean::AnchorPolicy) -> &'static str {
    match p {
        empyrean::AnchorPolicy::NearestObservableToMidnight => "nearest_observable_to_midnight",
        empyrean::AnchorPolicy::Midnight => "midnight",
        empyrean::AnchorPolicy::Transit => "transit",
        empyrean::AnchorPolicy::ExplicitUTC(_) => "explicit_utc",
    }
}

/// The tables `compute_visibility` returns, under the names of the Python
/// result's fields.
pub struct VisibilityTables {
    pub points: Table,
    pub windows: Table,
    pub nights: Table,
    pub anchors: Table,
    pub observatories: Table,
}

/// One observatory's survey of one orbit, with the names that key its rows.
struct Survey<'a> {
    orbit_id: &'a str,
    resolved_method: empyrean::CovarianceKind,
    earth_orientation: Option<empyrean::EarthOrientationSummary>,
    site: &'a empyrean::ObservatoryVisibility,
}

pub fn str_col<'a>(v: impl Iterator<Item = &'a str>) -> Column {
    Column::Str(v.map(|s| Some(s.to_string())).collect())
}

/// Every table of the surveys of several orbits, row for row the Python
/// result: an orbit's observatories in order, and within each the points,
/// the whole-survey windows and then each night's intervals.
pub fn visibility_tables(
    results: &[empyrean::VisibilityResult],
    scale: TimeScale,
) -> Result<VisibilityTables> {
    let surveys: Vec<Survey> = results
        .iter()
        .flat_map(|r| {
            r.observatory_visibility.iter().map(|site| Survey {
                orbit_id: &r.orbit_id,
                resolved_method: r.resolved_method,
                earth_orientation: r.earth_orientation,
                site,
            })
        })
        .collect();

    // Points.
    let points: Vec<(&Survey, &empyrean::VisibilityPoint)> = surveys
        .iter()
        .flat_map(|s| s.site.points.iter().map(move |p| (s, p)))
        .collect();
    let flag = |f: &dyn Fn(&empyrean::VisibilityPoint) -> bool| -> Column {
        Column::Bool(points.iter().map(|(_, p)| Some(f(p))).collect())
    };
    let real = |f: &dyn Fn(&empyrean::VisibilityPoint) -> f64| -> Column {
        Column::F64(points.iter().map(|(_, p)| Some(f(p))).collect())
    };
    let nullable = |f: &dyn Fn(&empyrean::VisibilityPoint) -> Option<f64>| -> Column {
        opt_null(points.iter().map(|(_, p)| f(p)))
    };
    let t = Table::new()
        .with("orbit_id", str_col(points.iter().map(|(s, _)| s.orbit_id)))
        .with(
            "obs_code",
            str_col(points.iter().map(|(s, _)| s.site.obs_code.as_str())),
        );
    let epochs: Vec<Epoch> = points.iter().map(|(_, p)| p.epoch).collect();
    let dp = |p: &empyrean::VisibilityPoint| p.destruction_probability;
    let points_table = present_epoch_columns(t, "epochs", &epochs, scale)?
        .with("solar_elongation_deg", real(&|p| p.solar_elongation_deg))
        .with("elevation_deg", nullable(&|p| p.elevation_deg))
        .with("sun_altitude_deg", nullable(&|p| p.sun_altitude_deg))
        .with("observable", flag(&|p| p.observable))
        .with("elongation_ok", flag(&|p| p.elongation_ok))
        .with("mag", nullable(&|p| p.mag))
        .with("magnitude_ok", flag(&|p| p.magnitude_ok))
        .with("elevation_ok", flag(&|p| p.elevation_ok))
        .with("darkness_ok", flag(&|p| p.darkness_ok))
        .with("moon_altitude_deg", nullable(&|p| p.moon_altitude_deg))
        .with("moon_azimuth_deg", nullable(&|p| p.moon_azimuth_deg))
        .with(
            "moon_illuminated_fraction",
            nullable(&|p| p.moon_illuminated_fraction),
        )
        .with("lunar_elongation_deg", real(&|p| p.lunar_elongation_deg))
        .with(
            "covariance_kind",
            Column::Str(
                points
                    .iter()
                    .map(|(_, p)| kind_name(p.covariance_kind))
                    .collect(),
            ),
        )
        .with(
            "destruction_probability",
            opt_null(
                points
                    .iter()
                    .map(|(_, p)| dp(p).map(|d| d.destruction_probability)),
            ),
        )
        .with(
            "destruction_probability_upper",
            opt_null(
                points
                    .iter()
                    .map(|(_, p)| dp(p).map(|d| d.destruction_probability_upper)),
            ),
        )
        .with(
            "destruction_probability_rung",
            Column::Str(
                points
                    .iter()
                    .map(|(_, p)| kind_name(dp(p).map(|d| d.rung)))
                    .collect(),
            ),
        )
        .with(
            "destruction_probability_conditioned",
            Column::Bool(
                points
                    .iter()
                    .map(|(_, p)| dp(p).map(|d| d.conditioned))
                    .collect(),
            ),
        );

    // Windows: the whole survey's (night index -1), then each night's.
    let mut windows: Vec<(&Survey, i64, &empyrean::VisibilityWindow)> = Vec::new();
    for s in &surveys {
        windows.extend(s.site.windows.iter().map(|w| (s, -1, w)));
        for (n, night) in s.site.nights.iter().enumerate() {
            windows.extend(night.intervals.iter().map(|w| (s, n as i64, w)));
        }
    }
    let wreal = |f: &dyn Fn(&empyrean::VisibilityWindow) -> f64| -> Column {
        Column::F64(windows.iter().map(|(_, _, w)| Some(f(w))).collect())
    };
    let wnull = |f: &dyn Fn(&empyrean::VisibilityWindow) -> Option<f64>| -> Column {
        opt_null(windows.iter().map(|(_, _, w)| f(w)))
    };
    let t = Table::new()
        .with(
            "orbit_id",
            str_col(windows.iter().map(|(s, _, _)| s.orbit_id)),
        )
        .with(
            "obs_code",
            str_col(windows.iter().map(|(s, _, _)| s.site.obs_code.as_str())),
        )
        .with(
            "night_index",
            Column::I64(windows.iter().map(|(_, n, _)| Some(*n)).collect()),
        );
    let starts: Vec<Epoch> = windows.iter().map(|(_, _, w)| w.start_epoch).collect();
    let ends: Vec<Epoch> = windows.iter().map(|(_, _, w)| w.end_epoch).collect();
    let peaks: Vec<Option<Epoch>> = windows
        .iter()
        .map(|(_, _, w)| w.max_altitude_epoch)
        .collect();
    let t = present_epoch_columns(t, "start_epochs", &starts, scale)?;
    let t = present_epoch_columns(t, "end_epochs", &ends, scale)?;
    let t = t
        .with("peak_elongation_deg", wreal(&|w| w.peak_elongation_deg))
        .with("brightest_mag", wnull(&|w| w.brightest_mag))
        .with("hours_observable", wreal(&|w| w.hours_observable))
        .with("max_altitude_deg", wnull(&|w| w.max_altitude_deg));
    let windows_table = optional_epoch_columns(t, "max_altitude_epochs", &peaks, scale)?.with(
        "closing_gate",
        Column::Str(
            windows
                .iter()
                .map(|(_, _, w)| gate_name(w.closing_gate))
                .collect(),
        ),
    );

    // Nights.
    let nights: Vec<(&Survey, i64, &empyrean::Night)> = surveys
        .iter()
        .flat_map(|s| {
            s.site
                .nights
                .iter()
                .enumerate()
                .map(move |(n, night)| (s, n as i64, night))
        })
        .collect();
    let t = Table::new()
        .with(
            "orbit_id",
            str_col(nights.iter().map(|(s, _, _)| s.orbit_id)),
        )
        .with(
            "obs_code",
            str_col(nights.iter().map(|(s, _, _)| s.site.obs_code.as_str())),
        )
        .with(
            "night_index",
            Column::I64(nights.iter().map(|(_, n, _)| Some(*n)).collect()),
        )
        .with(
            "local_date_year",
            Column::I64(
                nights
                    .iter()
                    .map(|(_, _, n)| Some(n.local_date.0))
                    .collect(),
            ),
        )
        .with(
            "local_date_month",
            Column::I64(
                nights
                    .iter()
                    .map(|(_, _, n)| Some(i64::from(n.local_date.1)))
                    .collect(),
            ),
        )
        .with(
            "local_date_day",
            Column::I64(
                nights
                    .iter()
                    .map(|(_, _, n)| Some(i64::from(n.local_date.2)))
                    .collect(),
            ),
        );
    let night_epochs = |f: &dyn Fn(&empyrean::Night) -> Option<Epoch>| -> Vec<Option<Epoch>> {
        nights.iter().map(|(_, _, n)| f(n)).collect()
    };
    let t = present_epoch_columns(
        t,
        "noon_start_epochs",
        &nights
            .iter()
            .map(|(_, _, n)| n.noon_start)
            .collect::<Vec<_>>(),
        scale,
    )?;
    let mut t = present_epoch_columns(
        t,
        "noon_end_epochs",
        &nights
            .iter()
            .map(|(_, _, n)| n.noon_end)
            .collect::<Vec<_>>(),
        scale,
    )?;
    type NightField = fn(&empyrean::Night) -> Option<Epoch>;
    let fields: [(&str, NightField); 9] = [
        ("sunset_epochs", |n| n.sunset),
        ("civil_dusk_epochs", |n| n.civil_dusk),
        ("nautical_dusk_epochs", |n| n.nautical_dusk),
        ("astronomical_dusk_epochs", |n| n.astronomical_dusk),
        ("local_solar_midnight_epochs", |n| n.local_solar_midnight),
        ("astronomical_dawn_epochs", |n| n.astronomical_dawn),
        ("nautical_dawn_epochs", |n| n.nautical_dawn),
        ("civil_dawn_epochs", |n| n.civil_dawn),
        ("sunrise_epochs", |n| n.sunrise),
    ];
    for (name, field) in fields {
        t = optional_epoch_columns(t, name, &night_epochs(&field), scale)?;
    }
    let nights_table = t.with(
        "note",
        Column::Str(nights.iter().map(|(_, _, n)| n.note.clone()).collect()),
    );

    // Anchors.
    let anchors: Vec<(&Survey, i64, &empyrean::Anchor)> = surveys
        .iter()
        .flat_map(|s| {
            s.site
                .nights
                .iter()
                .enumerate()
                .flat_map(move |(n, night)| night.anchors.iter().map(move |a| (s, n as i64, a)))
        })
        .collect();
    let circ = |f: &dyn Fn(&empyrean::AnchorCircumstances) -> Option<f64>| -> Column {
        opt_null(
            anchors
                .iter()
                .map(|(_, _, a)| a.circumstances.as_ref().and_then(f)),
        )
    };
    let t = Table::new()
        .with(
            "orbit_id",
            str_col(anchors.iter().map(|(s, _, _)| s.orbit_id)),
        )
        .with(
            "obs_code",
            str_col(anchors.iter().map(|(s, _, _)| s.site.obs_code.as_str())),
        )
        .with(
            "night_index",
            Column::I64(anchors.iter().map(|(_, n, _)| Some(*n)).collect()),
        )
        .with(
            "policy",
            Column::Str(
                anchors
                    .iter()
                    .map(|(_, _, a)| Some(policy_name(&a.policy).to_string()))
                    .collect(),
            ),
        );
    let anchor_epochs: Vec<Option<Epoch>> = anchors.iter().map(|(_, _, a)| a.epoch).collect();
    let t = optional_epoch_columns(t, "epochs", &anchor_epochs, scale)?
        .with(
            "observable",
            Column::Bool(anchors.iter().map(|(_, _, a)| Some(a.observable)).collect()),
        )
        .with("altitude_deg", circ(&|c| Some(c.altitude_deg)))
        .with("azimuth_deg", circ(&|c| Some(c.azimuth_deg)))
        .with("sun_altitude_deg", circ(&|c| Some(c.sun_altitude_deg)))
        .with(
            "solar_elongation_deg",
            circ(&|c| Some(c.solar_elongation_deg)),
        )
        .with("phase_angle_deg", circ(&|c| Some(c.phase_angle_deg)))
        .with(
            "lunar_elongation_deg",
            circ(&|c| Some(c.lunar_elongation_deg)),
        )
        .with("moon_altitude_deg", circ(&|c| c.moon_altitude_deg))
        .with(
            "moon_illuminated_fraction",
            circ(&|c| c.moon_illuminated_fraction),
        )
        .with("mag", circ(&|c| c.mag))
        .with("sigma_mag", circ(&|c| c.sigma_mag))
        .with("sky_rate", circ(&|c| c.sky_rate))
        .with("position_angle_deg", circ(&|c| c.position_angle_deg))
        .with("hour_angle_deg", circ(&|c| c.hour_angle))
        .with(
            "sky_covariance_kind",
            Column::Str(
                anchors
                    .iter()
                    .map(|(_, _, a)| {
                        kind_name(a.circumstances.as_ref().and_then(|c| c.sky_covariance_kind))
                    })
                    .collect(),
            ),
        );
    let joints: Vec<Option<&empyrean::PackedJoint>> = anchors
        .iter()
        .map(|(_, _, a)| {
            a.circumstances
                .as_ref()
                .and_then(|c| c.sky_covariance.as_ref())
        })
        .collect();
    let anchors_table = joint_columns(t, "joint", &joints);

    // Per-observatory provenance.
    let count = |f: &dyn Fn(empyrean::EarthOrientationSummary) -> usize| -> Column {
        Column::I64(
            surveys
                .iter()
                .map(|s| Some(s.earth_orientation.map_or(0, f) as i64))
                .collect(),
        )
    };
    let observatories_table = Table::new()
        .with("orbit_id", str_col(surveys.iter().map(|s| s.orbit_id)))
        .with(
            "obs_code",
            str_col(surveys.iter().map(|s| s.site.obs_code.as_str())),
        )
        .with(
            "note",
            Column::Str(surveys.iter().map(|s| s.site.note.clone()).collect()),
        )
        .with(
            "resolved_method",
            Column::Str(
                surveys
                    .iter()
                    .map(|s| Some(s.resolved_method.name().to_string()))
                    .collect(),
            ),
        )
        .with(
            "earth_orientation_present",
            Column::Bool(
                surveys
                    .iter()
                    .map(|s| Some(s.earth_orientation.is_some()))
                    .collect(),
            ),
        )
        .with("earth_orientation_bpc_epochs", count(&|e| e.bpc_epochs))
        .with(
            "earth_orientation_analytic_iau_2006_epochs",
            count(&|e| e.analytic_iau_2006_epochs),
        );

    Ok(VisibilityTables {
        points: points_table,
        windows: windows_table,
        nights: nights_table,
        anchors: anchors_table,
        observatories: observatories_table,
    })
}
