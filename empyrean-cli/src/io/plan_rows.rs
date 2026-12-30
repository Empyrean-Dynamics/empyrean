//! The result of an observation plan as tables and a record, under the names
//! the Python `PlanResult` has.
//!
//! Python returns one result per call and keeps the orbit's id on the result,
//! not on the rows. A file may hold several plans, so every table here begins
//! with an `orbit_id` column, and the scalars and nested statements of the
//! results are one JSON record per orbit.

use anyhow::{Result, bail};
use empyrean::{CandidateKind, Epoch, PlanResult};

use super::rows::{expansion_cells, kind_name, opt_null, present_epoch_columns, str_col};
use super::status::json_escape;
use super::table::{Column, Table};

/// Every table of the plans, one row set per result in the order given.
pub struct PlanTables {
    pub metrics: Table,
    pub candidates: Table,
    pub ephemeris: Table,
    pub survival: Table,
    pub escalation_triggers: Table,
    pub branch_gains: Table,
    pub planning_warnings: Table,
    pub products: Table,
}

fn tdb(e: &Epoch) -> Result<f64> {
    Ok(e.mjd_tdb()?)
}

fn withheld(m: &empyrean::CovarianceMetrics) -> (&'static str, Option<String>) {
    match m.log_det_withheld {
        None => ("none", None),
        Some(empyrean::LogDetWithheld::SecondOrderMoment) => ("second_order_moment", None),
        Some(empyrean::LogDetWithheld::SampledMoment { method }) => {
            ("sampled_moment", Some(method.name().to_string()))
        }
        Some(empyrean::LogDetWithheld::MixtureMoment) => ("mixture_moment", None),
    }
}

fn u(n: usize) -> Option<u64> {
    Some(n as u64)
}

pub fn plan_tables(plans: &[PlanResult]) -> Result<PlanTables> {
    // Metrics: the prior and the posterior of each plan.
    let stages: Vec<(&PlanResult, &str, &empyrean::CovarianceMetrics)> = plans
        .iter()
        .flat_map(|p| [(p, "prior", &p.prior), (p, "posterior", &p.posterior)])
        .collect();
    let m = |f: &dyn Fn(&empyrean::CovarianceMetrics) -> f64| -> Column {
        Column::F64(stages.iter().map(|(_, _, c)| Some(f(c))).collect())
    };
    let metrics = Table::new()
        .with(
            "orbit_id",
            str_col(stages.iter().map(|(p, _, _)| p.orbit_id.as_str())),
        )
        .with("stage", str_col(stages.iter().map(|(_, s, _)| *s)))
        .with("position_sigma_km", m(&|c| c.position_sigma_km))
        .with("velocity_sigma_m_s", m(&|c| c.velocity_sigma_m_s))
        .with("semi_major_km", m(&|c| c.semi_major_km))
        .with("semi_minor_km", m(&|c| c.semi_minor_km))
        .with("log_det", m(&|c| c.log_det.unwrap_or(f64::NAN)))
        .with(
            "log_det_withheld",
            str_col(stages.iter().map(|(_, _, c)| withheld(c).0)),
        )
        .with(
            "log_det_withheld_method",
            Column::Str(stages.iter().map(|(_, _, c)| withheld(c).1).collect()),
        );

    // Candidates.
    let cands: Vec<(&PlanResult, &empyrean::PlanCandidate)> = plans
        .iter()
        .flat_map(|p| p.candidates.iter().map(move |c| (p, c)))
        .collect();
    let real = |f: &dyn Fn(&empyrean::PlanCandidate) -> f64| -> Column {
        Column::F64(cands.iter().map(|(_, c)| Some(f(c))).collect())
    };
    let null = |f: &dyn Fn(&empyrean::PlanCandidate) -> Option<f64>| -> Column {
        opt_null(cands.iter().map(|(_, c)| f(c)))
    };
    let radar = |f: &dyn Fn(f64, f64) -> f64| -> Column {
        opt_null(cands.iter().map(|(_, c)| match &c.kind {
            CandidateKind::Radar { snr, range_km, .. } => Some(f(*snr, *range_km)),
            _ => None,
        }))
    };
    // A radar candidate is weighted at its own sigma, with no weighting: null.
    let w_null = |f: &dyn Fn(&empyrean::CandidateWeighting) -> Option<f64>| -> Column {
        opt_null(cands.iter().map(|(_, c)| c.weighting.as_ref().and_then(f)))
    };
    let dp = |c: &empyrean::PlanCandidate| c.destruction_probability;
    let pair = |f: &dyn Fn(&empyrean::PlanCandidate) -> Option<[f64; 2]>| -> Column {
        // A pair the engine did not measure is a null row, never two zeros.
        Column::ListF64(
            cands
                .iter()
                .map(|(_, c)| f(c).map(|p| p.to_vec()))
                .collect(),
        )
    };
    let candidates = Table::new()
        .with(
            "orbit_id",
            str_col(cands.iter().map(|(p, _)| p.orbit_id.as_str())),
        )
        .with(
            "index",
            Column::U64(cands.iter().map(|(_, c)| u(c.index)).collect()),
        )
        .with(
            "obs_code",
            str_col(cands.iter().map(|(_, c)| c.obs_code.as_str())),
        )
        .with(
            "kind",
            str_col(cands.iter().map(|(_, c)| match c.kind {
                CandidateKind::Optical => "optical",
                _ => "radar",
            })),
        )
        .with(
            "observable",
            Column::Bool(cands.iter().map(|(_, c)| Some(c.observable)).collect()),
        )
        .with(
            "marginal_volume_reduction",
            real(&|c| c.marginal_volume_reduction),
        )
        .with(
            "marginal_position_improvement",
            real(&|c| c.marginal_position_improvement),
        )
        .with(
            "active_width",
            Column::U64(cands.iter().map(|(_, c)| u(c.active_width)).collect()),
        )
        .with(
            "cumulative_position_sigma_km",
            real(&|c| c.cumulative.position_sigma_km),
        )
        .with(
            "cumulative_velocity_sigma_m_s",
            real(&|c| c.cumulative.velocity_sigma_m_s),
        )
        .with(
            "cumulative_semi_major_km",
            real(&|c| c.cumulative.semi_major_km),
        )
        .with(
            "cumulative_semi_minor_km",
            real(&|c| c.cumulative.semi_minor_km),
        )
        .with(
            "cumulative_log_det",
            real(&|c| c.cumulative.log_det.unwrap_or(f64::NAN)),
        )
        .with(
            "along_track_sigma_arcsec",
            null(&|c| c.along_track_sigma_arcsec),
        )
        .with(
            "cross_track_sigma_arcsec",
            null(&|c| c.cross_track_sigma_arcsec),
        )
        .with("ra_sigma_arcsec", null(&|c| c.ra_sigma_arcsec))
        .with("dec_sigma_arcsec", null(&|c| c.dec_sigma_arcsec))
        .with("position_angle_deg", null(&|c| c.position_angle_deg))
        .with(
            "post_along_track_sigma_arcsec",
            null(&|c| c.post_along_track_sigma_arcsec),
        )
        .with(
            "post_cross_track_sigma_arcsec",
            null(&|c| c.post_cross_track_sigma_arcsec),
        )
        .with(
            "radar_mode",
            Column::Str(
                cands
                    .iter()
                    .map(|(_, c)| match &c.kind {
                        CandidateKind::Radar { mode, .. } => Some(
                            match mode {
                                empyrean::RadarMode::Delay => "delay",
                                empyrean::RadarMode::Doppler => "doppler",
                                empyrean::RadarMode::Both => "both",
                            }
                            .to_string(),
                        ),
                        _ => None,
                    })
                    .collect(),
            ),
        )
        .with("radar_snr", radar(&|snr, _| snr))
        .with("radar_range_km", radar(&|_, range| range))
        .with(
            "radar_provenance",
            Column::ListStr(
                cands
                    .iter()
                    .map(|(_, c)| {
                        Some(match &c.kind {
                            CandidateKind::Radar { provenance, .. } => provenance.clone(),
                            _ => Vec::new(),
                        })
                    })
                    .collect(),
            ),
        )
        .with(
            "destruction_probability",
            opt_null(
                cands
                    .iter()
                    .map(|(_, c)| dp(c).map(|d| d.destruction_probability)),
            ),
        )
        .with(
            "destruction_probability_upper",
            opt_null(
                cands
                    .iter()
                    .map(|(_, c)| dp(c).map(|d| d.destruction_probability_upper)),
            ),
        )
        .with(
            "destruction_probability_rung",
            Column::Str(
                cands
                    .iter()
                    .map(|(_, c)| kind_name(dp(c).map(|d| d.rung)))
                    .collect(),
            ),
        )
        .with(
            "destruction_probability_conditioned",
            Column::Bool(
                cands
                    .iter()
                    .map(|(_, c)| dp(c).map(|d| d.conditioned))
                    .collect(),
            ),
        )
        .with("sky_mean_shift_arcsec", pair(&|c| c.sky_mean_shift_arcsec))
        .with("curvature_index", pair(&|c| c.curvature_index))
        .with(
            "sigma_ra_stated_arcsec",
            w_null(&|w| Some(w.sigma_ra_stated_arcsec)),
        )
        .with(
            "sigma_dec_stated_arcsec",
            w_null(&|w| Some(w.sigma_dec_stated_arcsec)),
        )
        .with(
            "sigma_ra_used_arcsec",
            w_null(&|w| Some(w.sigma_ra_used_arcsec)),
        )
        .with(
            "sigma_dec_used_arcsec",
            w_null(&|w| Some(w.sigma_dec_used_arcsec)),
        )
        .with(
            "sigma_scale_applied",
            w_null(&|w| Some(w.sigma_scale_applied)),
        )
        .with(
            "sigma_source",
            Column::Str(
                cands
                    .iter()
                    .map(|(_, c)| {
                        c.weighting
                            .as_ref()
                            .map(|w| w.sigma_source.name().to_string())
                    })
                    .collect(),
            ),
        )
        .with(
            "weighting_catalog",
            Column::Str(
                cands
                    .iter()
                    .map(|(_, c)| c.weighting.as_ref().and_then(|w| w.catalog.clone()))
                    .collect(),
            ),
        )
        .with(
            "weighting_program",
            Column::Str(
                cands
                    .iter()
                    .map(|(_, c)| c.weighting.as_ref().and_then(|w| w.program.clone()))
                    .collect(),
            ),
        );

    // The predicted sky position of each optical candidate, in TDB.
    let points: Vec<(&PlanResult, &empyrean::PlanEphemerisPoint)> = plans
        .iter()
        .flat_map(|p| p.ephemeris.iter().map(move |e| (p, e)))
        .collect();
    let eph_epochs: Vec<Epoch> = points.iter().map(|(_, e)| e.epoch).collect();
    let ephemeris = present_epoch_columns(
        Table::new().with(
            "orbit_id",
            str_col(points.iter().map(|(p, _)| p.orbit_id.as_str())),
        ),
        "epochs",
        &eph_epochs,
        empyrean::TimeScale::TDB,
    )?
    .with(
        "ra_deg",
        Column::F64(points.iter().map(|(_, e)| Some(e.ra_deg)).collect()),
    )
    .with(
        "dec_deg",
        Column::F64(points.iter().map(|(_, e)| Some(e.dec_deg)).collect()),
    );

    // The encounters of the survival statement.
    let enc: Vec<(&PlanResult, &empyrean::PlanPossibleDestruction)> = plans
        .iter()
        .flat_map(|p| {
            p.survival
                .iter()
                .flat_map(|s| s.encounters.iter())
                .map(move |e| (p, e))
        })
        .collect();
    let survival = Table::new()
        .with(
            "orbit_id",
            str_col(enc.iter().map(|(p, _)| p.orbit_id.as_str())),
        )
        .with(
            "body",
            Column::Str(enc.iter().map(|(_, e)| Some(e.body.to_string())).collect()),
        )
        .with(
            "epoch_mjd_tdb",
            Column::F64(enc.iter().map(|(_, e)| tdb(&e.epoch).ok()).collect()),
        )
        .with(
            "onset_epoch_mjd_tdb",
            Column::F64(enc.iter().map(|(_, e)| tdb(&e.onset_epoch).ok()).collect()),
        )
        .with("leg", str_col(enc.iter().map(|(_, e)| e.leg.name())))
        .with(
            "destruction_probability",
            Column::F64(
                enc.iter()
                    .map(|(_, e)| Some(e.destruction_probability))
                    .collect(),
            ),
        )
        .with(
            "destruction_probability_upper",
            Column::F64(
                enc.iter()
                    .map(|(_, e)| Some(e.destruction_probability_upper))
                    .collect(),
            ),
        )
        .with("rung", str_col(enc.iter().map(|(_, e)| e.rung.name())));

    // Escalation triggers, flattened as the Python `EscalationTrigger` is.
    let mut triggers: Vec<(&str, TriggerRow)> = Vec::new();
    for p in plans {
        for t in &p.escalation_triggers {
            triggers.push((p.orbit_id.as_str(), trigger_row(t)?));
        }
    }
    let tcol = |f: &dyn Fn(&TriggerRow) -> Option<f64>| -> Column {
        Column::F64(triggers.iter().map(|(_, t)| f(t)).collect())
    };
    let escalation_triggers = Table::new()
        .with("orbit_id", str_col(triggers.iter().map(|(o, _)| *o)))
        .with("kind", str_col(triggers.iter().map(|(_, t)| t.kind)))
        .with("kappa_probe", tcol(&|t| t.kappa_probe))
        .with("kappa_2", tcol(&|t| t.kappa_2))
        .with("kappa_3", tcol(&|t| t.kappa_3))
        .with("epoch_mjd_tdb", tcol(&|t| t.epoch_mjd_tdb))
        .with(
            "body",
            Column::Str(triggers.iter().map(|(_, t)| t.body.clone()).collect()),
        )
        .with(
            "destruction_probability",
            tcol(&|t| t.destruction_probability),
        )
        .with(
            "destruction_probability_upper",
            tcol(&|t| t.destruction_probability_upper),
        )
        .with(
            "node",
            Column::I64(triggers.iter().map(|(_, t)| t.node).collect()),
        )
        .with(
            "climb",
            Column::Str(
                triggers
                    .iter()
                    .map(|(_, t)| t.climb.map(str::to_string))
                    .collect(),
            ),
        )
        .with(
            "climb_component",
            Column::I64(triggers.iter().map(|(_, t)| t.climb_component).collect()),
        )
        .with(
            "climb_index.verdict",
            Column::Str(
                triggers
                    .iter()
                    .map(|(_, t)| t.climb_index.as_ref().map(|c| c.verdict.clone()))
                    .collect(),
            ),
        )
        .with(
            "climb_index.kind",
            Column::Str(
                triggers
                    .iter()
                    .map(|(_, t)| t.climb_index.as_ref().and_then(|c| c.kind.clone()))
                    .collect(),
            ),
        )
        .with(
            "climb_index.first",
            tcol(&|t| t.climb_index.as_ref().and_then(|c| c.first)),
        )
        .with(
            "climb_index.second",
            tcol(&|t| t.climb_index.as_ref().and_then(|c| c.second)),
        );

    // Branch gains.
    let gains: Vec<(&PlanResult, &empyrean::PlanBranchGain)> = plans
        .iter()
        .flat_map(|p| p.branch_gains.iter().map(move |g| (p, g)))
        .collect();
    let branch_gains = Table::new()
        .with(
            "orbit_id",
            str_col(gains.iter().map(|(p, _)| p.orbit_id.as_str())),
        )
        .with(
            "through",
            Column::I64(
                gains
                    .iter()
                    .map(|(_, g)| g.through.map(|t| t as i64))
                    .collect(),
            ),
        )
        .with(
            "weight",
            Column::F64(gains.iter().map(|(_, g)| Some(g.weight)).collect()),
        )
        .with(
            "gain_nats",
            Column::F64(gains.iter().map(|(_, g)| Some(g.gain_nats)).collect()),
        );

    // Planning warnings, and the products each qualifies.
    let mut warns: Vec<(&str, usize, WarningRow)> = Vec::new();
    for p in plans {
        for (i, w) in p.planning_warnings.iter().enumerate() {
            warns.push((p.orbit_id.as_str(), i, warning_row(w)?));
        }
    }
    let wf = |f: &dyn Fn(&WarningRow) -> Option<f64>| -> Column {
        Column::F64(warns.iter().map(|(_, _, w)| f(w)).collect())
    };
    let wi = |f: &dyn Fn(&WarningRow) -> Option<u64>| -> Column {
        Column::U64(warns.iter().map(|(_, _, w)| f(w)).collect())
    };
    let planning_warnings = Table::new()
        .with("orbit_id", str_col(warns.iter().map(|(o, _, _)| *o)))
        .with(
            "warning",
            Column::U64(warns.iter().map(|(_, i, _)| u(*i)).collect()),
        )
        .with("kind", str_col(warns.iter().map(|(_, _, w)| w.kind)))
        .with(
            "message",
            str_col(warns.iter().map(|(_, _, w)| w.message.as_str())),
        )
        .with(
            "stage",
            Column::Str(
                warns
                    .iter()
                    .map(|(_, _, w)| w.stage.map(str::to_string))
                    .collect(),
            ),
        )
        .with("candidate_index", wi(&|w| w.candidate_index))
        .with("epoch_mjd_tdb", wf(&|w| w.epoch_mjd_tdb))
        .with("samples_survived", wi(&|w| w.samples_survived))
        .with("samples_impacted", wi(&|w| w.samples_impacted))
        .with("samples_expected", wi(&|w| w.samples_expected))
        .with("members_conditioned", wi(&|w| w.members_conditioned))
        .with("members_total", wi(&|w| w.members_total))
        .with("egress_epoch_mjd_tdb", wf(&|w| w.egress_epoch_mjd_tdb))
        .with(
            "encounter_epoch_mjd_tdb",
            wf(&|w| w.encounter_epoch_mjd_tdb),
        )
        .with("onset_epoch_mjd_tdb", wf(&|w| w.onset_epoch_mjd_tdb))
        .with(
            "body",
            Column::Str(warns.iter().map(|(_, _, w)| w.body.clone()).collect()),
        )
        .with(
            "destruction_probability",
            wf(&|w| w.destruction_probability),
        )
        .with(
            "destruction_probability_upper",
            wf(&|w| w.destruction_probability_upper),
        )
        .with(
            "rung",
            Column::Str(
                warns
                    .iter()
                    .map(|(_, _, w)| w.rung.map(str::to_string))
                    .collect(),
            ),
        );
    let prods: Vec<(&str, usize, &empyrean::PlanProduct)> = plans
        .iter()
        .flat_map(|p| {
            p.planning_warnings
                .iter()
                .enumerate()
                .flat_map(move |(i, w)| {
                    warning_products(w)
                        .iter()
                        .map(move |pr| (p.orbit_id.as_str(), i, pr))
                })
        })
        .collect();
    let products = Table::new()
        .with("orbit_id", str_col(prods.iter().map(|(o, _, _)| *o)))
        .with(
            "warning",
            Column::U64(prods.iter().map(|(_, i, _)| u(*i)).collect()),
        )
        .with(
            "kind",
            str_col(prods.iter().map(|(_, _, p)| match p {
                empyrean::PlanProduct::Candidate(_) => "candidate",
                empyrean::PlanProduct::ReportPair => "report_pair",
                empyrean::PlanProduct::EncounterBlock => "encounter_block",
            })),
        )
        .with(
            "candidate_index",
            Column::U64(
                prods
                    .iter()
                    .map(|(_, _, p)| match p {
                        empyrean::PlanProduct::Candidate(i) => u(*i),
                        _ => None,
                    })
                    .collect(),
            ),
        );

    Ok(PlanTables {
        metrics,
        candidates,
        ephemeris,
        survival,
        escalation_triggers,
        branch_gains,
        planning_warnings,
        products,
    })
}

fn warning_products(w: &empyrean::PlanningWarning) -> &[empyrean::PlanProduct] {
    match w {
        empyrean::PlanningWarning::ProductsPastPossibleDestruction { products, .. }
        | empyrean::PlanningWarning::ProductsDestructionProbabilityNotMeasured {
            products, ..
        } => products,
        _ => &[],
    }
}

#[derive(Default)]
struct TriggerRow {
    kind: &'static str,
    kappa_probe: Option<f64>,
    kappa_2: Option<f64>,
    kappa_3: Option<f64>,
    epoch_mjd_tdb: Option<f64>,
    body: Option<String>,
    destruction_probability: Option<f64>,
    destruction_probability_upper: Option<f64>,
    node: Option<i64>,
    climb: Option<&'static str>,
    climb_component: Option<i64>,
    climb_index: Option<super::rows::ExpansionCells>,
}

fn trigger_row(t: &empyrean::EscalationTrigger) -> Result<TriggerRow> {
    use empyrean::EscalationTrigger as T;
    let mut row = TriggerRow {
        kind: t.name(),
        ..TriggerRow::default()
    };
    match t {
        T::MeasurementCurvature { kappa_probe } => row.kappa_probe = Some(*kappa_probe),
        T::TransportCurvature { kappa_2, kappa_3 } => {
            row.kappa_2 = *kappa_2;
            row.kappa_3 = *kappa_3;
        }
        T::DestructionProbability {
            epoch,
            body,
            destruction_probability,
            destruction_probability_upper,
        } => {
            row.epoch_mjd_tdb = Some(tdb(epoch)?);
            row.body = Some(body.to_string());
            row.destruction_probability = Some(*destruction_probability);
            row.destruction_probability_upper = Some(*destruction_probability_upper);
        }
        T::SigmaNodeStruck { node, epoch, body } => {
            row.node = Some(*node as i64);
            row.epoch_mjd_tdb = Some(tdb(epoch)?);
            row.body = Some(body.to_string());
        }
        T::EngineCertification(climb) => {
            use empyrean::AutoClimbTrigger as C;
            row.climb = Some(climb.name());
            match climb {
                C::RowVerdict => {}
                C::ComponentVerdict { component, index } => {
                    row.climb_component = Some(*component as i64);
                    row.climb_index = index.as_ref().map(expansion_cells);
                }
                C::RowsPastPossibleDestruction {
                    encounter_epoch,
                    body,
                    destruction_probability,
                    destruction_probability_upper,
                } => {
                    row.epoch_mjd_tdb = Some(tdb(encounter_epoch)?);
                    row.body = Some(body.to_string());
                    row.destruction_probability = Some(*destruction_probability);
                    row.destruction_probability_upper = Some(*destruction_probability_upper);
                }
                C::DestructionProbabilityNotMeasured {
                    encounter_epoch,
                    body,
                } => {
                    row.epoch_mjd_tdb = Some(tdb(encounter_epoch)?);
                    row.body = Some(body.to_string());
                }
            }
        }
    }
    Ok(row)
}

#[derive(Default)]
struct WarningRow {
    kind: &'static str,
    message: String,
    stage: Option<&'static str>,
    candidate_index: Option<u64>,
    epoch_mjd_tdb: Option<f64>,
    samples_survived: Option<u64>,
    samples_impacted: Option<u64>,
    samples_expected: Option<u64>,
    members_conditioned: Option<u64>,
    members_total: Option<u64>,
    egress_epoch_mjd_tdb: Option<f64>,
    encounter_epoch_mjd_tdb: Option<f64>,
    onset_epoch_mjd_tdb: Option<f64>,
    body: Option<String>,
    destruction_probability: Option<f64>,
    destruction_probability_upper: Option<f64>,
    rung: Option<&'static str>,
}

fn warning_row(w: &empyrean::PlanningWarning) -> Result<WarningRow> {
    use empyrean::PlanningWarning as W;
    let mut row = WarningRow {
        kind: w.name(),
        message: w.message().to_string(),
        ..WarningRow::default()
    };
    match w {
        W::MonteCarloConditionedOnSurvival {
            stage,
            candidate_index,
            epoch,
            samples_survived,
            samples_impacted,
            samples_expected,
            ..
        } => {
            row.stage = Some(stage.name());
            row.candidate_index = u(*candidate_index);
            row.epoch_mjd_tdb = Some(tdb(epoch)?);
            row.samples_survived = u(*samples_survived);
            row.samples_impacted = u(*samples_impacted);
            row.samples_expected = u(*samples_expected);
        }
        W::MonteCarloConditionedOnPhysicalHistory {
            members_conditioned,
            members_total,
            egress_epoch,
            body,
            ..
        } => {
            row.members_conditioned = u(*members_conditioned);
            row.members_total = u(*members_total);
            row.egress_epoch_mjd_tdb = Some(tdb(egress_epoch)?);
            row.body = Some(body.to_string());
        }
        W::ProductsPastPossibleDestruction {
            encounter_epoch,
            onset_epoch,
            body,
            destruction_probability,
            destruction_probability_upper,
            rung,
            ..
        } => {
            row.encounter_epoch_mjd_tdb = Some(tdb(encounter_epoch)?);
            row.onset_epoch_mjd_tdb = Some(tdb(onset_epoch)?);
            row.body = Some(body.to_string());
            row.destruction_probability = Some(*destruction_probability);
            row.destruction_probability_upper = Some(*destruction_probability_upper);
            row.rung = Some(rung.name());
        }
        W::ProductsDestructionProbabilityNotMeasured {
            encounter_epoch,
            body,
            rung,
            ..
        } => {
            row.encounter_epoch_mjd_tdb = Some(tdb(encounter_epoch)?);
            row.body = Some(body.to_string());
            row.rung = Some(rung.name());
        }
        other => bail!("a planning warning this CLI cannot write: {}", other.name()),
    }
    Ok(row)
}

// ── The record of each plan ─────────────────────────────────────────

fn json_f64(x: f64) -> String {
    if x.is_finite() {
        format!("{x:?}")
    } else {
        "null".to_string()
    }
}

fn json_opt(x: Option<f64>) -> String {
    x.map_or("null".into(), json_f64)
}

fn json_epoch(e: &Epoch) -> Result<String> {
    Ok(format!(
        "{{\"mjd\": {}, \"scale\": \"tdb\"}}",
        json_f64(tdb(e)?)
    ))
}

fn json_census(c: &Option<empyrean::SurvivalCensus>) -> String {
    match c {
        None => "null".into(),
        Some(c) => format!(
            "{{\"drawn\": {}, \"destroyed\": {}, \"survived\": {}}}",
            c.drawn, c.destroyed, c.survived
        ),
    }
}

/// The scalars and the nested statements of each plan, one JSON object per
/// orbit: what the tables do not hold. The survival statement's encounters are
/// the rows of `plan_survival`.
pub fn plan_records_json(plans: &[PlanResult]) -> Result<String> {
    let mut records = Vec::with_capacity(plans.len());
    for p in plans {
        let empyrean::DetectionInformation::NotModelled { bound_nats } = p.detection_information;
        let survival = match &p.survival {
            None => "null".to_string(),
            Some(s) => format!(
                "{{\"destruction_probability\": {}, \"destruction_probability_upper\": {}, \
                 \"conditioned\": {}, \"census\": {}}}",
                json_f64(s.destruction_probability),
                json_f64(s.destruction_probability_upper),
                s.conditioned,
                json_census(&s.census)
            ),
        };
        let window = match &p.conditioned_through {
            None => "null".to_string(),
            Some(w) => format!(
                "{{\"forward_mjd_tdb\": {}, \"backward_mjd_tdb\": {}}}",
                json_opt(w.forward.as_ref().map(tdb).transpose()?),
                json_opt(w.backward.as_ref().map(tdb).transpose()?)
            ),
        };
        records.push(format!(
            "  {{\"orbit_id\": \"{}\", \"active_width\": {}, \"log_det_gain\": {}, \
             \"resolved_method\": \"{}\", \"resolved_report_method\": \"{}\", \
             \"report_epoch\": {}, \"prior_epoch\": {}, \"prior_sigma_a2\": {}, \
             \"posterior_sigma_a2\": {}, \"detection_information\": {{\"bound_nats\": {}, \
             \"modelled\": false}}, \"survival\": {}, \"conditioned_through\": {}, \
             \"posterior_support_census\": {}}}",
            json_escape(&p.orbit_id),
            p.active_width,
            json_f64(p.log_det_gain),
            p.resolved_method.name(),
            p.resolved_report_method.name(),
            json_epoch(&p.report_epoch)?,
            json_epoch(&p.prior_epoch)?,
            json_opt(p.prior_sigma_a2),
            json_opt(p.posterior_sigma_a2),
            json_f64(bound_nats),
            survival,
            window,
            json_census(&p.posterior_support_census),
        ));
    }
    Ok(format!("[\n{}\n]\n", records.join(",\n")))
}
