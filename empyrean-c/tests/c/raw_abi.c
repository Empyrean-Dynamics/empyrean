/* A raw C client of the C ABI: includes the generated header, links the
 * library and calls the exported symbols directly, with no Rust wrapper in
 * between. It pins the layouts the C compiler sees for the structs this
 * release changed (the same numbers the Rust-side contract test pins from
 * the other side) and exercises the numeric time conversion. Exit status is
 * the number of failed checks. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "empyrean.h"

static int failures = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            failures++;                                               \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);               \
            printf(__VA_ARGS__);                                      \
            printf("\n");                                             \
        }                                                             \
    } while (0)

/* Read a whole file; NULL when it cannot be read. */
static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (buf && fread(buf, 1, (size_t)n, f) == (size_t)n) {
        buf[n] = 0;
    } else {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    return buf;
}

/* A fit that warns, and an arc that holds a second solution, say so on the
 * result: the typed warning records beside the strings, and the alternates
 * beside the delivered fit. Needs EMPYREAN_DATA_DIR and EMPYREAN_RAW_FIXTURES. */
static void check_warnings_and_alternates(void) {
    const char *data = getenv("EMPYREAN_DATA_DIR");
    const char *fixtures = getenv("EMPYREAN_RAW_FIXTURES");
    CHECK(data != NULL && fixtures != NULL, "EMPYREAN_DATA_DIR and EMPYREAN_RAW_FIXTURES are set");
    if (!data || !fixtures) return;
    char path[4096];
    snprintf(path, sizeof path, "%s/double_solution.psv", fixtures);
    char *content = read_file(path);
    CHECK(content != NULL, "read %s", path);
    if (!content) return;

    EmpyreanContext *ctx = empyrean_context_from_data_dir(data);
    CHECK(ctx != NULL, "context: %s", empyrean_last_error());
    struct EmpyreanObservation *obs = NULL;
    uintptr_t n_obs = 0;
    struct EmpyreanRadarObservation *radar = NULL;
    uintptr_t n_radar = 0;
    int32_t rc = empyrean_read_ades(content, &obs, &n_obs, &radar, &n_radar);
    CHECK(rc == 0 && n_obs == 7, "read_ades rc %d rows %zu", rc, (size_t)n_obs);
    free(content);
    if (!ctx || rc != 0) return;

    struct EmpyreanODConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.uncertainty_method.tag = EMPYREAN_UNCERTAINTY_AUTO;
    cfg.origin.policy = EMPYREAN_ORIGIN_POLICY_EXPLICIT;
    cfg.origin.explicit_naif = 10;
    cfg.iod.max_iod_arc_days = 2.5;
    struct EmpyreanDetermineResults res;
    memset(&res, 0, sizeof res);
    rc = empyrean_determine(ctx, obs, n_obs, radar, n_radar, NULL, 0, &cfg, &res);
    CHECK(rc == 0 && res.num_objects == 1, "determine rc %d: %s", rc, empyrean_last_error());
    if (rc == 0 && res.num_objects == 1) {
        struct EmpyreanODObjectResult *o = &res.objects[0];
        CHECK(o->delivered == 1, "the object delivered");
        /* The typed warnings and the strings are one list. */
        CHECK(o->result.num_warnings == 1 && o->result.num_od_warnings == 1,
              "warnings %zu typed %zu", (size_t)o->result.num_warnings,
              (size_t)o->result.num_od_warnings);
        if (o->result.num_od_warnings == 1) {
            const struct EmpyreanODWarning *w = &o->result.od_warnings[0];
            CHECK(w->code == EMPYREAN_OD_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER,
                  "warning code %d", w->code);
            CHECK(w->message != NULL && o->result.warnings[0] != NULL &&
                      strcmp(w->message, o->result.warnings[0]) == 0,
                  "the typed message is the string");
            CHECK(w->count == EMPYREAN_COUNT_NOT_APPLICABLE, "an absent count is not zero");
            CHECK(isnan(w->threshold), "an absent threshold is NaN");
        }
        /* The other solution: candidate 1, the same orbit. */
        CHECK(o->num_alternate_solutions == 1, "alternates %zu", (size_t)o->num_alternate_solutions);
        if (o->num_alternate_solutions == 1) {
            const struct EmpyreanAlternateSolution *a = &o->alternate_solutions[0];
            CHECK(a->candidate == 1, "candidate %llu", (unsigned long long)a->candidate);
            CHECK(a->outcome == EMPYREAN_ALTERNATE_OUTCOME_SAME_SOLUTION, "outcome %d", a->outcome);
            CHECK(a->distance2 > 0.0 && a->distance2 <= 1.0e-4, "distance2 %.3e", a->distance2);
            CHECK(isnan(a->delta_chi2), "a same-solution carries no chi-square difference");
            CHECK(a->error == NULL && a->od_error_code == EMPYREAN_OD_ERROR_NONE, "no error");
        }
    }
    /* The radar arguments of refine, evaluate and session_new: a null pointer with a count is
     * refused by name, and a session with the radar rows of no optical row is too. */
    {
        struct EmpyreanOrbit orbit;
        memset(&orbit, 0, sizeof orbit);
        struct EmpyreanEvaluateResult ev;
        memset(&ev, 0, sizeof ev);
        rc = empyrean_evaluate(ctx, &orbit, obs, n_obs, NULL, 3, &cfg, &ev);
        CHECK(rc == -1 && strstr(empyrean_last_error(), "radar pointer is null but num_radar > 0") != NULL,
              "evaluate: radar null with a count: rc %d: %s", rc, empyrean_last_error());
        struct EmpyreanODResult od;
        memset(&od, 0, sizeof od);
        rc = empyrean_refine(ctx, &orbit, obs, n_obs, NULL, 3, &cfg, &od);
        CHECK(rc == -1 && strstr(empyrean_last_error(), "radar pointer is null but num_radar > 0") != NULL,
              "refine: radar null with a count: rc %d: %s", rc, empyrean_last_error());
        EmpyreanSession *sess = empyrean_session_new(obs, n_obs, NULL, 3, &cfg);
        CHECK(sess == NULL && strstr(empyrean_last_error(), "radar pointer is null") != NULL,
              "session_new: radar null with a count: %s", empyrean_last_error());
        sess = empyrean_session_new(obs, n_obs, NULL, 0, &cfg);
        CHECK(sess != NULL && empyrean_session_n_observations(sess) == n_obs,
              "session_new: no radar: %s", empyrean_last_error());
        if (sess) empyrean_session_free(sess);
    }
    /* An orbit whose joint carries burn axes and that carries no thrust arcs is refused by name
     * wherever it is flown or refitted: its covariance would claim a burn no force acts. */
    {
        double tri[45];
        memset(tri, 0, sizeof tri);
        for (int k = 0; k < 9; k++) tri[k * (k + 1) / 2 + k] = k < 6 ? 1e-10 : 1e-8;
        struct EmpyreanOrbit orbit;
        memset(&orbit, 0, sizeof orbit);
        orbit.state.epoch_mjd_tdb = 60200.0;
        orbit.state.elements[0] = 1.0;
        orbit.state.elements[4] = 0.017;
        orbit.state.origin = 10;
        orbit.phot_system = -1;
        orbit.non_grav_dt = NAN;
        orbit.covariance.layout_present = 7u << 5;
        orbit.covariance.width = 9;
        orbit.covariance.tri = tri;
        orbit.covariance.tri_len = 45;
        orbit.covariance.asserted_source = EMPYREAN_JOINT_ASSERTED_SOURCE_NONE;
        struct EmpyreanODResult od;
        memset(&od, 0, sizeof od);
        rc = empyrean_refine(ctx, &orbit, obs, n_obs, NULL, 0, &cfg, &od);
        CHECK(rc != 0 && strstr(empyrean_last_error(), "no thrust arcs") != NULL &&
                  strstr(empyrean_last_error(), "thrust[0].x") != NULL,
              "refine: burn axes with no arcs: rc %d: %s", rc, empyrean_last_error());
    }
    empyrean_determine_results_free(&res);
    empyrean_observations_free(obs, n_obs);
    empyrean_context_free(ctx);
}

/* Read a fixture and determine it under `cfg`; the caller frees `res`. */
static int determine_fixture(EmpyreanContext *ctx, const char *name, const struct EmpyreanODConfig *cfg,
                             struct EmpyreanDetermineResults *res) {
    const char *fixtures = getenv("EMPYREAN_RAW_FIXTURES");
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", fixtures, name);
    char *content = read_file(path);
    CHECK(content != NULL, "read %s", path);
    if (!content) return -1;
    struct EmpyreanObservation *obs = NULL;
    uintptr_t n_obs = 0;
    struct EmpyreanRadarObservation *radar = NULL;
    uintptr_t n_radar = 0;
    int32_t rc = empyrean_read_ades(content, &obs, &n_obs, &radar, &n_radar);
    free(content);
    CHECK(rc == 0, "read_ades %s rc %d", name, rc);
    if (rc != 0) return -1;
    memset(res, 0, sizeof *res);
    rc = empyrean_determine(ctx, obs, n_obs, radar, n_radar, NULL, 0, cfg, res);
    CHECK(rc == 0 && res->num_objects == 1, "determine %s rc %d: %s", name, rc, empyrean_last_error());
    empyrean_observations_free(obs, n_obs);
    return (rc == 0 && res->num_objects == 1) ? 0 : -1;
}

static void default_fit_config(struct EmpyreanODConfig *cfg) {
    memset(cfg, 0, sizeof *cfg);
    cfg->uncertainty_method.tag = EMPYREAN_UNCERTAINTY_FIRST;
    cfg->max_iterations = 100;
    cfg->convergence_tol = 1.0e-5;
    cfg->allow_arc_truncation = 1;
    cfg->coorbital_enabled = 1;
    cfg->solve_for = EMPYREAN_SOLVE_FOR_AUTO;
    /* The default fit weights its rows by the empyrean preset. A zeroed
     * weighting block is uniform weighting: one sigma on every row. */
    cfg->weighting.enabled = 1;
    cfg->weighting.preset = EMPYREAN_WEIGHTING_PRESET_EMPYREAN;
    cfg->auto_escalation.reduced_chi2 = 10.0;
    cfg->auto_escalation.at_ct_ratio = 3.0;
    cfg->auto_escalation.min_arc_days = 30.0;
    cfg->auto_escalation.min_n_obs = 50;
    cfg->station_radec.sigma_prior_arcsec = 0.5;
    cfg->station_radec.min_obs_per_station = 5;
}

/* ADES rmsTime and precTime from a raw C client: the reader fills both fields
 * (NaN when a row states none), the fit reports them on each residual row
 * with the sigma before the timing terms, and a stated clock error moves the
 * fitted orbit. The arc is the weights arc with the two columns appended:
 * data row 0 states 0.5 s and 10 millionths of a day, then every even row a
 * 30 s clock error and every third row 1000 millionths of a day. Needs
 * EMPYREAN_DATA_DIR and EMPYREAN_RAW_FIXTURES. */
static void check_timing_inputs(void) {
    const char *fixtures = getenv("EMPYREAN_RAW_FIXTURES");
    char path[4096];
    snprintf(path, sizeof path, "%s/weights_arc.psv", fixtures ? fixtures : ".");
    char *plain = read_file(path);
    CHECK(plain != NULL, "read %s", path);
    if (!plain) return;
    size_t cap = strlen(plain) * 2 + 1024, len = 0;
    char *timed = malloc(cap);
    int line = 0;
    for (char *p = plain; *p;) {
        char *eol = strchr(p, '\n');
        size_t n = eol ? (size_t)(eol - p) : strlen(p);
        if (n == 0 && !eol) break;
        len += (size_t)snprintf(timed + len, cap - len, "%.*s", (int)n, p);
        int k = line - 2;
        if (line == 1) {
            len += (size_t)snprintf(timed + len, cap - len, "|rmsTime|precTime");
        } else if (line == 2) {
            len += (size_t)snprintf(timed + len, cap - len, "|0.5|10");
        } else if (line > 2) {
            len += (size_t)snprintf(timed + len, cap - len, "|%s|%s", k % 2 == 0 ? "30" : "", k % 3 == 0 ? "1000" : "");
        }
        len += (size_t)snprintf(timed + len, cap - len, "\n");
        line++;
        p = eol ? eol + 1 : p + n;
    }
    EmpyreanContext *ctx = empyrean_context_from_data_dir(getenv("EMPYREAN_DATA_DIR"));
    CHECK(ctx != NULL, "context: %s", empyrean_last_error());
    struct EmpyreanODConfig cfg;
    default_fit_config(&cfg);
    double state[2][3] = {{0}};
    const char *texts[2] = {timed, plain};
    for (int t = 0; ctx && t < 2; t++) {
        struct EmpyreanObservation *obs = NULL;
        uintptr_t n_obs = 0;
        struct EmpyreanRadarObservation *radar = NULL;
        uintptr_t n_radar = 0;
        int32_t rc = empyrean_read_ades(texts[t], &obs, &n_obs, &radar, &n_radar);
        CHECK(rc == 0 && n_obs > 3, "read_ades rc %d", rc);
        if (rc != 0) continue;
        if (t == 0) {
            CHECK(obs[0].rms_time_s == 0.5 && obs[0].prec_time_microday == 10.0, "row 0 reads both");
            CHECK(isnan(obs[1].rms_time_s) && isnan(obs[1].prec_time_microday), "row 1 states none");
            CHECK(obs[2].rms_time_s == 30.0 && obs[3].prec_time_microday == 1000.0, "rows 2 and 3");
        } else {
            CHECK(isnan(obs[0].rms_time_s) && isnan(obs[0].prec_time_microday), "no columns, no values");
        }
        struct EmpyreanDetermineResults res;
        memset(&res, 0, sizeof res);
        rc = empyrean_determine(ctx, obs, n_obs, radar, n_radar, NULL, 0, &cfg, &res);
        CHECK(rc == 0 && res.num_objects == 1 && res.objects[0].delivered == 1, "determine rc %d: %s", rc,
              empyrean_last_error());
        if (rc == 0 && res.num_objects == 1 && res.objects[0].delivered == 1) {
            const struct EmpyreanODResult *r = &res.objects[0].result;
            state[t][0] = r->orbit.x;
            state[t][1] = r->orbit.y;
            state[t][2] = r->orbit.z;
            const struct EmpyreanObservationResult *o = r->observations;
            if (t == 0) {
                CHECK(o[0].rms_time_s == 0.5 && o[0].stamp_resolution_s == 10.0 * 0.0864, "row 0 time fields");
                CHECK(isnan(o[1].rms_time_s), "row 1 states no clock error");
                CHECK(o[2].sigma_ra_used_arcsec > o[2].sigma_ra_pre_timing_arcsec, "a 30 s clock error widens row 2");
                CHECK(isnan(o[0].sigma_radar_pre_timing), "no radar row");
                CHECK(o[0].time_scale == EMPYREAN_TIME_SCALE_UTC &&
                          fabs((o[0].epoch_mjd_tdb - o[0].obs_time_mjd) * 86400.0 - 69.184) < 0.01,
                      "the time as stated: scale %d, MJD %f", o[0].time_scale, o[0].obs_time_mjd);
            }
        }
        empyrean_determine_results_free(&res);
        empyrean_observations_free(obs, n_obs);
    }
    double moved = 0.0;
    for (int k = 0; k < 3; k++) moved = fmax(moved, fabs(state[0][k] - state[1][k]));
    CHECK(moved > 1.0e-9, "the stated time errors move the fit by %g au", moved);
    if (ctx) empyrean_context_free(ctx);
    free(timed);
    free(plain);
}

/* The fit's own record of how it decided: the significance test of a wider fit,
 * the geodesic declines, the removal schedule, the prior outcome, the nuisance
 * covariance and the TT minus UT1 window offsets, and the two tables written
 * from them. Needs EMPYREAN_DATA_DIR and EMPYREAN_RAW_FIXTURES. */
static void check_fit_result_fields(void) {
    const char *data = getenv("EMPYREAN_DATA_DIR");
    CHECK(data != NULL && getenv("EMPYREAN_RAW_FIXTURES") != NULL, "environment is set");
    if (!data) return;
    EmpyreanContext *ctx = empyrean_context_from_data_dir(data);
    CHECK(ctx != NULL, "context: %s", empyrean_last_error());
    if (!ctx) return;
    struct EmpyreanODConfig cfg;
    struct EmpyreanDetermineResults res;

    /* A comet-like arc whose truth carries a radial non-gravitational term:
     * the automatic fit judges the wider fit and delivers it. */
    default_fit_config(&cfg);
    if (determine_fixture(ctx, "synng_marsden.psv", &cfg, &res) == 0) {
        const struct EmpyreanODResult *r = &res.objects[0].result;
        CHECK(res.objects[0].delivered == 1, "the Marsden arc delivered");
        /* The delivered joint states the engine's expansion index: a formed
         * whitened state value (the kind with it), not a bare number. */
        const struct EmpyreanExpansionIndex *ei = &r->orbit.orbit_cov.expansion_index;
        CHECK(ei->verdict == EMPYREAN_EXPANSION_INDEX_FORMED && ei->kind == EMPYREAN_NONLINEARITY_KIND_STATE_EXPANSION_WHITENED &&
                  !isnan(ei->first) && !isnan(ei->second),
              "joint expansion index verdict %d kind %d", ei->verdict, ei->kind);
        const struct EmpyreanNonGravSignificance *s = r->non_grav_significance;
        CHECK(s != NULL, "a judged wider fit is reported");
        if (s) {
            CHECK(s->test == EMPYREAN_NON_GRAV_TEST_CAPPED_LIKELIHOOD_RATIO, "test %d", s->test);
            CHECK(s->delivered == 1, "the wider fit was delivered");
            CHECK(s->unscored_kind == EMPYREAN_NON_GRAV_UNSCORED_NOT_APPLICABLE && s->unscored_message == NULL,
                  "the judgement was formed");
            CHECK(s->statistic >= s->critical && s->critical > 0.0, "statistic %g critical %g", s->statistic,
                  s->critical);
            CHECK(s->coefficients == 3 && s->rows == 75, "coefficients %llu rows %llu",
                  (unsigned long long)s->coefficients, (unsigned long long)s->rows);
            CHECK(s->coefficient_snr[0] > 10.0 && !isnan(s->coefficient_snr[1]) && !isnan(s->coefficient_snr[2]),
                  "coefficient SNRs");
            CHECK(isnan(s->radar_scale), "no radar rows: the radar scale is NaN, not zero");
            CHECK(s->narrow_score > s->wide_score, "the wider fit scores lower");
        }
        CHECK(r->prior_outcome == EMPYREAN_PRIOR_OUTCOME_UNUSED, "prior outcome %d", r->prior_outcome);
        CHECK(r->rejection_schedule == EMPYREAN_REJECTION_SCHEDULE_WORST_FIRST ||
                  r->rejection_schedule == EMPYREAN_REJECTION_SCHEDULE_NOT_RUN,
              "rejection schedule %d", r->rejection_schedule);
        CHECK(r->rejection_schedule_from_pass == EMPYREAN_COUNT_NOT_APPLICABLE, "no pass on this schedule");
        /* The default fit declined the geodesic step before: a count, and the last reason with its own numbers. */
        CHECK(r->geodesic_decline_count > 0 && r->geodesic_decline_count != EMPYREAN_COUNT_NOT_APPLICABLE,
              "declines %llu", (unsigned long long)r->geodesic_decline_count);
        CHECK(r->geodesic_decline_last != NULL && r->geodesic_decline_last->kind == EMPYREAN_GEODESIC_DECLINE_NOT_STALLED,
              "the last decline is the not-stalled reason");
        if (r->geodesic_decline_last) {
            CHECK(r->geodesic_decline_last->other_count != EMPYREAN_COUNT_NOT_APPLICABLE &&
                      r->geodesic_decline_last->count < r->geodesic_decline_last->other_count,
                  "stalled trials %llu under the threshold %llu", (unsigned long long)r->geodesic_decline_last->count,
                  (unsigned long long)r->geodesic_decline_last->other_count);
            CHECK(isnan(r->geodesic_decline_last->epoch_mjd_tdb) && r->geodesic_decline_last->body_naif_id == EMPYREAN_NAIF_ID_NOT_APPLICABLE &&
                      r->geodesic_decline_last->bpc_loaded == -1,
                  "a not-stalled reason has no epoch, body or kernel flag");
        }
        CHECK(r->nuisance_covariance == NULL && r->tt_minus_ut1_offsets == NULL && r->num_tt_minus_ut1_offsets == 0,
              "a fit with no nuisance parameter has neither");
    }
    empyrean_determine_results_free(&res);

    /* Rows below the Earth-orientation floor from two stations, with the
     * per-station bias fit on: a nuisance covariance and one window offset per
     * correlation window. */
    /* The comet-like arc: the path the fit took is on its result. */
    /* The library's own default, so this is the fit the Rust call returns for the same arc: the
     * Rust test pins 75 optical rows, a delivered escalation and a structural fraction after of 0. */
    CHECK(empyrean_od_config_default(&cfg) == 0, "library default config");
    if (determine_fixture(ctx, "synng_marsden.psv", &cfg, &res) == 0) {
        const struct EmpyreanODResult *r = &res.objects[0].result;
        CHECK(r->non_grav_model_source == EMPYREAN_NON_GRAV_MODEL_SOURCE_FIT_COMPARISON, "model source %d",
              (int)r->non_grav_model_source);
        const struct EmpyreanNonGravModelComparison *cmp = r->non_grav_model_comparison;
        CHECK(cmp != NULL, "comparison present");
        if (cmp) {
            CHECK(cmp->num_families == 1 && cmp->families[0].family == EMPYREAN_OBSERVATION_FAMILY_OPTICAL &&
                      cmp->families[0].row_count == 75 && r->num_observations == 75,
                  "comparison families %zu family %d rows %zu of %zu", (size_t)cmp->num_families,
                  (int)cmp->families[0].family, (size_t)cmp->families[0].row_count, (size_t)r->num_observations);
            CHECK(isfinite(cmp->summed_scaled_difference) && cmp->reason == NULL, "comparison sum %g verdict %d",
                  cmp->summed_scaled_difference, (int)cmp->verdict);
        }
        const struct EmpyreanTruncationEscalation *tr = r->truncation_escalation;
        CHECK(tr != NULL, "truncation escalation present");
        if (tr) {
            CHECK(tr->triggered == 1 && tr->outcome == EMPYREAN_TRUNCATION_OUTCOME_DELIVERED &&
                      tr->structural_fraction_after == 0.0 && tr->message == NULL,
                  "truncation triggered %d outcome %d after %g", (int)tr->triggered, (int)tr->outcome,
                  tr->structural_fraction_after);
        }
        CHECK(r->alternate_law_fit != NULL && r->alternate_law_fit->alternate_law_fit == NULL &&
                  r->alternate_law_fit->num_observations == r->num_observations,
              "alternate law fit");
        CHECK(r->gn_rescues == 0 && r->num_ladder_merges == 0 && r->ladder_merges == NULL, "no rescue, no merge");
        empyrean_determine_results_free(&res);
    }
    default_fit_config(&cfg);
    cfg.fit_station_biases = 1;
    if (determine_fixture(ctx, "syn1960_timing.psv", &cfg, &res) == 0) {
        CHECK(res.objects[0].result.non_grav_model_source == EMPYREAN_FIT_PATH_CODE_ABSENT &&
                  res.objects[0].result.non_grav_model_comparison == NULL &&
                  res.objects[0].result.alternate_law_fit == NULL &&
                  res.objects[0].result.truncation_escalation != NULL &&
                  res.objects[0].result.truncation_escalation->outcome == EMPYREAN_TRUNCATION_OUTCOME_NOT_TRIGGERED,
              "a fit with no model has the absent forms");
        const struct EmpyreanODResult *r = &res.objects[0].result;
        CHECK(res.objects[0].delivered == 1, "the timing arc delivered");
        CHECK(r->non_grav_significance == NULL, "no wider fit was judged");
        const struct EmpyreanNuisanceCovariance *c = r->nuisance_covariance;
        CHECK(c != NULL, "a nuisance fit carries its covariance");
        CHECK(r->num_tt_minus_ut1_offsets == 3 && r->tt_minus_ut1_offsets != NULL, "offsets %zu",
              (size_t)r->num_tt_minus_ut1_offsets);
        if (c && r->num_tt_minus_ut1_offsets == 3) {
            size_t n = c->num_columns;
            CHECK(n == 7, "columns %zu", n);
            CHECK(c->num_packed == n * (n + 1) / 2, "packed %zu", (size_t)c->num_packed);
            CHECK(c->solved_width == 6 && c->num_solved_cross == n * 6, "cross %zu width %zu",
                  (size_t)c->num_solved_cross, (size_t)c->solved_width);
            CHECK(c->columns[0].kind == EMPYREAN_NUISANCE_COLUMN_STATION_RA && c->columns[1].kind == EMPYREAN_NUISANCE_COLUMN_STATION_DEC &&
                      c->columns[0].unit == EMPYREAN_NUISANCE_UNIT_ARCSEC && c->columns[0].window_index == -1 &&
                      c->columns[0].obs_code != NULL && strcmp(c->columns[0].obs_code, "675") == 0,
                  "first station columns");
            for (size_t i = 4; i < n; i++) {
                CHECK(c->columns[i].kind == EMPYREAN_NUISANCE_COLUMN_TT_MINUS_UT1_WINDOW &&
                          c->columns[i].unit == EMPYREAN_NUISANCE_UNIT_SECONDS && c->columns[i].obs_code == NULL &&
                          c->columns[i].window_index >= 0,
                      "window column %zu", i);
            }
            for (size_t k = 0; k < 3; k++) {
                const struct EmpyreanTTMinusUT1Offset *o = &r->tt_minus_ut1_offsets[k];
                CHECK(o->nuisance_column == 4 + k && (int64_t)o->window_index == c->columns[4 + k].window_index,
                      "offset %zu points at its column", k);
                size_t d = (4 + k) * (4 + k + 1) / 2 + (4 + k);
                CHECK(fabs(o->sigma_s - sqrt(c->packed[d])) < 1.0e-12, "sigma_s is the diagonal's root");
                CHECK(o->orbit_conditioning == EMPYREAN_OFFSET_CONDITIONING_MARGINALIZED, "conditioning");
                CHECK(o->correlation_series != NULL && o->method != NULL && o->n_rows_fit <= o->n_rows,
                      "strings and counts");
            }

            /* The two tables, from the result's own arrays. */
            double *full = malloc(n * n * sizeof(double));
            struct EmpyreanNuisanceCovarianceRow *crow = calloc(n, sizeof *crow);
            struct EmpyreanTTMinusUT1OffsetRow offrow[3];
            for (size_t i = 0; i < n; i++) {
                for (size_t j = 0; j < n; j++) {
                    size_t a = i >= j ? i : j, b = i >= j ? j : i;
                    full[i * n + j] = c->packed[a * (a + 1) / 2 + b];
                }
                crow[i].orbit_id = "SYN1960";
                crow[i].column = (uint32_t)i;
                crow[i].kind = c->columns[i].kind;
                crow[i].unit = c->columns[i].unit;
                crow[i].window_index = c->columns[i].window_index;
                crow[i].obs_code = c->columns[i].obs_code;
                crow[i].cov_row = full + i * n;
                crow[i].num_cov_row = n;
                crow[i].cov_solved = c->solved_cross + i * c->solved_width;
                crow[i].num_cov_solved = c->solved_width;
            }
            for (size_t k = 0; k < 3; k++) {
                offrow[k].orbit_id = "SYN1960";
                offrow[k].offset = r->tt_minus_ut1_offsets[k];
            }
            const char *dir = getenv("EMPYREAN_RAW_OUT");
            CHECK(dir != NULL, "EMPYREAN_RAW_OUT is set");
            if (dir) {
                char p1[4096], p2[4096];
                snprintf(p1, sizeof p1, "%s/nuisance_covariance.csv", dir);
                snprintf(p2, sizeof p2, "%s/tt_minus_ut1_offsets.csv", dir);
                CHECK(empyrean_nuisance_covariance_write_csv(p1, crow, n) == 0, "write nuisance csv: %s", empyrean_last_error());
                CHECK(empyrean_tt_minus_ut1_offsets_write_csv(p2, offrow, 3) == 0, "write offsets csv: %s", empyrean_last_error());
                snprintf(p1, sizeof p1, "%s/nuisance_covariance.parquet", dir);
                snprintf(p2, sizeof p2, "%s/tt_minus_ut1_offsets.parquet", dir);
                CHECK(empyrean_nuisance_covariance_write_parquet(p1, crow, n) == 0, "write nuisance parquet");
                CHECK(empyrean_tt_minus_ut1_offsets_write_parquet(p2, offrow, 3) == 0, "write offsets parquet");
                snprintf(p1, sizeof p1, "%s/nuisance_covariance.json", dir);
                snprintf(p2, sizeof p2, "%s/tt_minus_ut1_offsets.json", dir);
                CHECK(empyrean_nuisance_covariance_write_json(p1, crow, n) == 0, "write nuisance json");
                CHECK(empyrean_tt_minus_ut1_offsets_write_json(p2, offrow, 3) == 0, "write offsets json");
            }
            /* A code outside the table is refused, not defaulted. */
            crow[0].kind = 99;
            CHECK(empyrean_nuisance_covariance_write_csv("/dev/null", crow, n) != 0, "an unknown column kind is refused");
            free(full);
            free(crow);
        }
    }
    empyrean_determine_results_free(&res);
    empyrean_context_free(ctx);

    /* Layouts: the new structs and the fields appended to the OD result and the fit summary. */
    CHECK(sizeof(struct EmpyreanExpansionIndex) == 24 && offsetof(struct EmpyreanExpansionIndex, kind) == 4 &&
              offsetof(struct EmpyreanExpansionIndex, first) == 8 && offsetof(struct EmpyreanExpansionIndex, second) == 16,
          "EmpyreanExpansionIndex layout");
    CHECK(offsetof(struct EmpyreanPackedJoint, expansion_index) + sizeof(struct EmpyreanExpansionIndex) ==
              sizeof(struct EmpyreanPackedJoint),
          "joint expansion_index is the tail");
    CHECK(offsetof(struct EmpyreanMixtureComponent, validity_index) ==
                  offsetof(struct EmpyreanMixtureComponent, expansion_index) + 24 &&
              offsetof(struct EmpyreanMixtureComponent, disc_radius_km) ==
                  offsetof(struct EmpyreanMixtureComponent, expansion_index) + 48 &&
              sizeof(struct EmpyreanMixtureComponent) == offsetof(struct EmpyreanMixtureComponent, expansion_index) + 56,
          "mixture component index layout");
    CHECK(offsetof(struct EmpyreanODResult, non_grav_significance) == 8304, "non_grav_significance offset");
    CHECK(offsetof(struct EmpyreanODResult, geodesic_decline_count) == 8312, "geodesic_decline_count offset");
    CHECK(offsetof(struct EmpyreanODResult, rejection_schedule) == 8328, "rejection_schedule offset");
    CHECK(offsetof(struct EmpyreanODResult, prior_outcome) == 8332, "prior_outcome offset");
    CHECK(offsetof(struct EmpyreanODResult, nuisance_covariance) == 8360, "nuisance_covariance offset");
    CHECK(offsetof(struct EmpyreanODResult, tt_minus_ut1_offsets) == 8368, "tt_minus_ut1_offsets offset");
    CHECK(offsetof(struct EmpyreanODResult, non_grav_selection) == 8384, "non_grav_selection offset");
    CHECK(offsetof(struct EmpyreanODResult, cr_area_to_mass_sigma) == 8400, "cr_area_to_mass_sigma offset");
    CHECK(offsetof(struct EmpyreanODResult, weighting_table) == 8408, "weighting_table offset");
    CHECK(offsetof(struct EmpyreanODResult, weighting_nightly_gap_days) == 8432, "weighting_nightly_gap_days offset");
    CHECK(offsetof(struct EmpyreanODResult, fit_epoch_mjd_tdb) == 8440, "fit_epoch_mjd_tdb offset");
    CHECK(offsetof(struct EmpyreanODResult, delivery) == 8448, "delivery offset");
    CHECK(offsetof(struct EmpyreanODResult, transport_kind) == 8452, "transport_kind offset");
    CHECK(offsetof(struct EmpyreanODResult, transport_auto_basis) == 8456, "transport_auto_basis offset");
    CHECK(offsetof(struct EmpyreanODResult, possible_destructions) == 8544, "possible_destructions offset");
    CHECK(offsetof(struct EmpyreanODResult, covariance_mean_offset) == 8568, "covariance_mean_offset offset");
    CHECK(offsetof(struct EmpyreanODResult, posterior_elements) == 8616, "posterior_elements offset");
    CHECK(offsetof(struct EmpyreanODResult, posterior) == 8664, "posterior offset");
    CHECK(sizeof(struct EmpyreanPossibleDestruction) == 32, "sizeof EmpyreanPossibleDestruction");
    CHECK(offsetof(struct EmpyreanODResult, non_grav_model_source) == 11240, "non_grav_model_source offset");
    CHECK(offsetof(struct EmpyreanODResult, gn_rescues) == 11248, "gn_rescues offset");
    CHECK(offsetof(struct EmpyreanODResult, ladder_merges) == 11256, "ladder_merges offset");
    CHECK(offsetof(struct EmpyreanODResult, num_ladder_merges) == 11264, "num_ladder_merges offset");
    CHECK(offsetof(struct EmpyreanODResult, non_grav_model_comparison) == 11272, "non_grav_model_comparison offset");
    CHECK(offsetof(struct EmpyreanODResult, truncation_escalation) == 11280, "truncation_escalation offset");
    CHECK(offsetof(struct EmpyreanODResult, alternate_law_fit) == 11288, "alternate_law_fit offset");
    CHECK(offsetof(struct EmpyreanODResult, not_debiased_counts) == 11296 &&
              offsetof(struct EmpyreanODResult, num_not_debiased_counts) == 11304 &&
              offsetof(struct EmpyreanODResult, n_orbit_dv_corrections) == 11312 &&
              offsetof(struct EmpyreanODResult, orbit_dv_corrections) == 11320,
          "the not-debiased counts and the returned burns are appended after the fit-path fields");
    CHECK(sizeof(struct EmpyreanODResult) == 11392, "sizeof EmpyreanODResult = %zu", sizeof(struct EmpyreanODResult));
    /* Appended in this release; every earlier offset above is unchanged. */
    CHECK(sizeof(struct EmpyreanThrustArc) == 104 && offsetof(struct EmpyreanThrustArc, steering_frame) == 100,
          "EmpyreanThrustArc layout = %zu", sizeof(struct EmpyreanThrustArc));
    CHECK(sizeof(struct EmpyreanOrbit) == 704 && offsetof(struct EmpyreanOrbit, dv_frame) == 696,
          "EmpyreanOrbit layout = %zu", sizeof(struct EmpyreanOrbit));
    CHECK(sizeof(struct EmpyreanODWarning) == 200 && offsetof(struct EmpyreanODWarning, name) == 128,
          "EmpyreanODWarning layout = %zu", sizeof(struct EmpyreanODWarning));
    CHECK(sizeof(struct EmpyreanODConfig) == 560 && offsetof(struct EmpyreanODConfig, seed_prior) == 553,
          "EmpyreanODConfig layout = %zu", sizeof(struct EmpyreanODConfig));
    CHECK(sizeof(struct EmpyreanPlannedObservation) == 136 &&
              offsetof(struct EmpyreanPlannedObservation, optical_catalog) == 120 &&
              offsetof(struct EmpyreanPlannedObservation, optical_program) == 128,
          "EmpyreanPlannedObservation layout = %zu", sizeof(struct EmpyreanPlannedObservation));
    CHECK(sizeof(struct EmpyreanPlanningConfig) == 168 && offsetof(struct EmpyreanPlanningConfig, weighting) == 104,
          "EmpyreanPlanningConfig layout = %zu", sizeof(struct EmpyreanPlanningConfig));
    CHECK(sizeof(struct EmpyreanPlanCandidate) == 320 && offsetof(struct EmpyreanPlanCandidate, has_weighting) == 248,
          "EmpyreanPlanCandidate layout = %zu", sizeof(struct EmpyreanPlanCandidate));
    CHECK(sizeof(struct EmpyreanObservationResult) == 424 &&
              offsetof(struct EmpyreanObservationResult, radar_minimal_detectable_bias) == 344 &&
              offsetof(struct EmpyreanObservationResult, rms_time_s) == 368 &&
              offsetof(struct EmpyreanObservationResult, stamp_resolution_s) == 376 &&
              offsetof(struct EmpyreanObservationResult, sigma_ra_pre_timing_arcsec) == 384 &&
              offsetof(struct EmpyreanObservationResult, sigma_dec_pre_timing_arcsec) == 392 &&
              offsetof(struct EmpyreanObservationResult, sigma_radar_pre_timing) == 400 &&
              offsetof(struct EmpyreanObservationResult, obs_time_mjd) == 408 &&
              offsetof(struct EmpyreanObservationResult, time_scale) == 416,
          "EmpyreanObservationResult layout = %zu", sizeof(struct EmpyreanObservationResult));
    CHECK(sizeof(struct EmpyreanObservation) == 352 && offsetof(struct EmpyreanObservation, rms_time_s) == 336 &&
              offsetof(struct EmpyreanObservation, prec_time_microday) == 344,
          "EmpyreanObservation layout = %zu", sizeof(struct EmpyreanObservation));
    CHECK(sizeof(struct EmpyreanResidualSummary) == 248 && offsetof(struct EmpyreanResidualSummary, optical_chi2) == 168,
          "EmpyreanResidualSummary layout = %zu", sizeof(struct EmpyreanResidualSummary));
    CHECK(sizeof(struct EmpyreanEvaluateResult) == 296 && offsetof(struct EmpyreanEvaluateResult, od_warnings) == 264 &&
              sizeof(struct EmpyreanNotDebiasedCount) == 16,
          "EmpyreanEvaluateResult layout = %zu", sizeof(struct EmpyreanEvaluateResult));
    CHECK(EMPYREAN_THRUST_FRAME_UNSET == 0 && EMPYREAN_THRUST_FRAME_ICRF == 1 && EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000 == 2 &&
              EMPYREAN_SEED_PRIOR_STARTING_POINT == 0 && EMPYREAN_SEED_PRIOR_PARAMETERS == 1,
          "thrust frame and seed prior codes");
    CHECK(sizeof(struct EmpyreanNonGravFamilyScore) == 64 && sizeof(struct EmpyreanNonGravModelComparison) == 56 &&
              sizeof(struct EmpyreanLadderMerge) == 80 && sizeof(struct EmpyreanTruncationEscalation) == 64,
          "sizes of the fit-path structs");
    CHECK(EMPYREAN_NON_GRAV_MODEL_SOURCE_EXPLICIT == 1 && EMPYREAN_NON_GRAV_MODEL_SOURCE_DEFAULT == 4 &&
              EMPYREAN_NON_GRAV_VERDICT_FAILED == 5 && EMPYREAN_TRUNCATION_OUTCOME_FAILED == 4 &&
              EMPYREAN_FIT_PATH_CODE_ABSENT == -1,
          "fit-path codes");
    CHECK(sizeof(struct EmpyreanNonGravSignificance) == 128, "sizeof EmpyreanNonGravSignificance");
    CHECK(offsetof(struct EmpyreanNonGravSignificance, coefficient_snr) == 72, "coefficient_snr offset");
    CHECK(sizeof(struct EmpyreanGeodesicDecline) == 48, "sizeof EmpyreanGeodesicDecline");
    CHECK(sizeof(struct EmpyreanNuisanceColumn) == 24, "sizeof EmpyreanNuisanceColumn");
    CHECK(sizeof(struct EmpyreanNuisanceCovariance) == 56, "sizeof EmpyreanNuisanceCovariance");
    CHECK(sizeof(struct EmpyreanTTMinusUT1Offset) == 120, "sizeof EmpyreanTTMinusUT1Offset");
    CHECK(sizeof(struct EmpyreanNuisanceCovarianceRow) == 72, "sizeof EmpyreanNuisanceCovarianceRow");
    CHECK(sizeof(struct EmpyreanTTMinusUT1OffsetRow) == 128, "sizeof EmpyreanTTMinusUT1OffsetRow");
    CHECK(sizeof(struct EmpyreanFitSummary) == 520, "sizeof EmpyreanFitSummary = %zu", sizeof(struct EmpyreanFitSummary));
    CHECK(offsetof(struct EmpyreanFitSummary, weighting_table) == 328, "fit summary weighting_table offset");
    CHECK(offsetof(struct EmpyreanFitSummary, nightly_gap_days) == 360, "fit summary nightly_gap_days offset");
    CHECK(offsetof(struct EmpyreanFitSummary, rejection) == 368, "fit summary rejection offset");
    CHECK(offsetof(struct EmpyreanFitSummary, delivery) == 376, "fit summary delivery offset");
    CHECK(offsetof(struct EmpyreanFitSummary, fit_epoch_mjd_tdb) == 384, "fit summary fit_epoch offset");
    CHECK(offsetof(struct EmpyreanFitSummary, destruction_probabilities) == 432, "fit summary destruction_probabilities offset");
    CHECK(offsetof(struct EmpyreanFitSummary, destruction_probabilities_upper) == 440, "fit summary destruction_probabilities_upper offset");
    /* The observer record grew at its tail by the stamp; no earlier offset moved. */
    CHECK(offsetof(struct EmpyreanObserver, observing_night) == 64 && offsetof(struct EmpyreanObserver, frame) == 68 &&
              offsetof(struct EmpyreanObserver, origin) == 72 && offsetof(struct EmpyreanObserver, stamp_scale) == 76 &&
              offsetof(struct EmpyreanObserver, stamp_mjd) == 80 && sizeof(struct EmpyreanObserver) == 88,
          "EmpyreanObserver layout = %zu", sizeof(struct EmpyreanObserver));
    /* The weighting and rejection requests grew at their tails; a zeroed record is the default. */
    CHECK(offsetof(struct EmpyreanWeightingLayer, sigma_scope) == 81 && offsetof(struct EmpyreanWeightingLayer, nightly_scheme) == 82 &&
              sizeof(struct EmpyreanWeightingLayer) == 88,
          "EmpyreanWeightingLayer layout");
    CHECK(offsetof(struct EmpyreanWeightingConfig, preset_nightly_off) == 57 && sizeof(struct EmpyreanWeightingConfig) == 64,
          "EmpyreanWeightingConfig layout");
    CHECK(offsetof(struct EmpyreanRejectionConfig, schedule) == 48 && offsetof(struct EmpyreanRejectionConfig, has_max_rejected_rows) == 49 &&
              offsetof(struct EmpyreanRejectionConfig, max_rejected_rows) == 56 && sizeof(struct EmpyreanRejectionConfig) == 64,
          "EmpyreanRejectionConfig layout");
    CHECK(sizeof(struct EmpyreanSplitError) == 24, "EmpyreanSplitError layout");
    CHECK(offsetof(struct EmpyreanFitSummary, kept_coverage) == 272, "kept_coverage offset");
    CHECK(offsetof(struct EmpyreanFitSummary, residuals_acceptable) == 288, "residuals_acceptable offset");
    CHECK(offsetof(struct EmpyreanFitSummary, non_grav_capture) == 296, "non_grav_capture offset");
    CHECK(offsetof(struct EmpyreanFitSummary, cr_area_to_mass_sigma) == 320, "cr_area_to_mass_sigma offset");
    CHECK(offsetof(struct EmpyreanFitSummary, n_tt_minus_ut1_offsets) == 264, "n_tt_minus_ut1_offsets offset");
}

/* ---- The events files: every field of EmpyreanEvent must reach each file. ----
 *
 * Row r in {0, 1} sets numeric field number k to 100*r + k; row 2 is the
 * "not applicable" row (NaN, -1, 0xFF, criterion 0). The Rust driver reads
 * the three files back and compares every column. The field list is the
 * struct's, in declaration order; the driver parses include/empyrean.h and
 * refuses a run whose list differs from the struct's.
 */
#define EVENT_NUMERIC_FIELDS(X) \
    X(body_naif_id, I) \
    X(epoch_mjd_tdb, D) \
    X(distance_au, D) \
    X(distance_km, D) \
    X(relative_velocity_au_day, D) \
    X(previous_kind, U) \
    X(resolved_kind, U) \
    X(kappa, D) \
    X(threshold_below, D) \
    X(threshold_above, D) \
    X(two_body_energy, D) \
    X(jacobi_constant, D) \
    X(jacobi_constant_sigma, D) \
    X(jacobi_constant_l1, D) \
    X(jacobi_constant_l2, D) \
    X(n_periapses, I) \
    X(impact_latitude_deg, D) \
    X(impact_longitude_deg, D) \
    X(impact_altitude_km, D) \
    X(shadow_fraction, D) \
    X(illumination, D) \
    X(relative_x, D) \
    X(relative_y, D) \
    X(relative_z, D) \
    X(relative_vx, D) \
    X(relative_vy, D) \
    X(relative_vz, D) \
    X(effective_radius_au, D) \
    X(effective_radius_km, D) \
    X(sigma_distance_au, D) \
    X(ip_linear, D) \
    X(ip_second_order, D) \
    X(nonlinearity, D) \
    X(ip_agm, D) \
    X(ip_mc, D) \
    X(capture_criterion, I) \
    X(episode_start_mjd_tdb, D) \
    X(starts_captured, I) \
    X(end_epoch_mjd_tdb, D) \
    X(episode_method, U) \
    X(episode_status, I) \
    X(episode_probability, D) \
    X(episode_interval_lo, D) \
    X(episode_interval_hi, D) \
    X(contact_surface, I) \
    X(sample_method, I) \
    X(tally_impactors, I) \
    X(tally_atmospheric_entries, I) \
    X(tally_periapsis_misses, I) \
    X(tally_wide_misses, I) \
    X(tally_absorbed, I) \
    X(tally_unresolved, I) \
    X(tally_failed, I) \
    X(tally_bound_to_body, I) \
    X(tally_near_parabolic, I) \
    X(drawn, I) \
    X(contact_kind, I) \
    X(member_index, I) \
    X(unattributed_reason, I) \
    X(reason_start_mjd_tdb, D) \
    X(reason_end_mjd_tdb, D) \
    X(periapsis_probability, D) \
    X(validity_kind, I) \
    X(validity_index, D) \
    X(validity_bound, D) \
    X(diagnostic_value, D) \
    X(diagnostic_threshold, D) \
    X(keyhole_width_km, D) \
    X(periapsis_below_surface, I) \
    X(plane_region, I) \
    X(plane_disc_refusal, I) \
    X(plane_center_1_km, D) \
    X(plane_center_2_km, D) \
    X(plane_radius_km, D) \
    X(plane_axis_1_x, D) \
    X(plane_axis_1_y, D) \
    X(plane_axis_1_z, D) \
    X(plane_axis_2_x, D) \
    X(plane_axis_2_y, D) \
    X(plane_axis_2_z, D) \
    X(plane_state_point, I) \
    X(plane_state_crossing_radius_au, D) \
    X(plane_state_epoch_mjd_tdb, D) \
    X(plane_state_x, D) \
    X(plane_state_y, D) \
    X(plane_state_z, D) \
    X(plane_state_vx, D) \
    X(plane_state_vy, D) \
    X(plane_state_vz, D)

static void fill_event(struct EmpyreanEvent *e, int r, char *type, char *orbit, char *object,
                       char *body, char *detail) {
    memset(e, 0, sizeof *e);
    e->event_type = type;
    e->orbit_id = orbit;
    e->object_id = object;
    e->body = body;
    e->detail = detail;
    int k = 0;
#define SET_D(f) e->f = (r == 2) ? NAN : (double)(100 * r + k);
#define SET_I(f) e->f = (r == 2) ? -1 : (int64_t)(100 * r + k);
#define SET_U(f) e->f = (r == 2) ? 0xFF : (uint8_t)(100 * r + k);
#define X(f, kind) SET_##kind(f) k++;
    EVENT_NUMERIC_FIELDS(X)
#undef X
    if (r == 2) {
        e->capture_criterion = 0;
    }
}

static void check_events_files(const char *dir) {
    char orbit[3][16], object[3][16], type[3][16], body[3][16], detail[3][16];
    struct EmpyreanEvent ev[3];
    for (int r = 0; r < 3; r++) {
        snprintf(orbit[r], 16, "orbit-%d", r);
        snprintf(object[r], 16, "%s%d", r == 2 ? "" : "object-", r == 2 ? 0 : r);
        if (r == 2) {
            object[r][0] = '\0';
        }
        snprintf(type[r], 16, "type_%d", r);
        snprintf(body[r], 16, "%s", r == 2 ? "" : "Earth");
        snprintf(detail[r], 16, "detail %d", r);
        fill_event(&ev[r], r, type[r], orbit[r], object[r], body[r], detail[r]);
    }
    char path[1024];
    snprintf(path, sizeof path, "%s/events.parquet", dir);
    CHECK(empyrean_events_write_parquet(path, ev, 3) == 0, "events parquet write");
    snprintf(path, sizeof path, "%s/events.json", dir);
    CHECK(empyrean_events_write_json(path, ev, 3) == 0, "events json write");
    snprintf(path, sizeof path, "%s/events.csv", dir);
    CHECK(empyrean_events_write_csv(path, ev, 3) == 0, "events csv write");
    snprintf(path, sizeof path, "%s/fields.txt", dir);
    FILE *f = fopen(path, "w");
    CHECK(f != NULL, "fields.txt");
    if (f != NULL) {
#define X(name, kind) fprintf(f, "%s %s\n", #name, #kind);
        EVENT_NUMERIC_FIELDS(X)
#undef X
        fclose(f);
    }
}

/* A caller starts from the initialiser, not from memset(0): the struct it
 * fills is what the other channels send when nothing is set. */
static void check_config_initialisers(void) {
    struct EmpyreanODConfig od;
    memset(&od, 0xA5, sizeof od);
    CHECK(empyrean_od_config_default(&od) == 0, "od initialiser");
    CHECK(od.force_model == 2, "od force_model is the standard tier");
    CHECK(od.epsilon == 1.0e-7, "od epsilon");
    CHECK(od.weighting.enabled == 1 && od.weighting.preset == EMPYREAN_WEIGHTING_PRESET_EMPYREAN,
          "od weighting is the empyrean preset");
    CHECK(od.debiasing.enabled == 1, "od debiasing is on");
    CHECK(od.solve_for == EMPYREAN_SOLVE_FOR_AUTO, "od solve_for is auto");
    CHECK(od.selection_gates.min_selected_fraction == 0.5, "min_selected_fraction");
    CHECK(od.selection_gates.min_selected_arc_fraction == 0.8, "min_selected_arc_fraction");
    CHECK(od.selection_gates.max_trailing_gap_days == 30.0, "max_trailing_gap_days");
    CHECK(od.excluded_perturbers_naif == NULL && od.num_excluded_perturbers == 0,
          "pointers the initialiser does not fill are null");

    struct EmpyreanPropagationConfig prop;
    CHECK(empyrean_propagation_config_default(&prop) == 0, "propagation initialiser");
    CHECK(prop.force_model == 2 && prop.frame == 1, "propagation tier and frame");
    CHECK(prop.events.close_approaches == 1 && prop.events.impacts == 1, "events are on");

    struct EmpyreanEphemerisConfig eph;
    CHECK(empyrean_ephemeris_config_default(&eph) == 0, "ephemeris initialiser");
    CHECK(eph.compute_diagnostics == 1 && eph.propagation.events.impacts == 0,
          "ephemeris has diagnostics and no events");

    struct EmpyreanPlanningConfig plan;
    CHECK(empyrean_planning_config_default(&plan) == 0, "planning initialiser");
    CHECK(plan.force_model == 2 && plan.num_threads == -1, "planning tier and threads");
    CHECK(plan.observatories == NULL && plan.num_observatories == 0, "no observatory is invented");

    CHECK(empyrean_od_config_default(NULL) == -1, "a null pointer is refused");
}

int main(void) {
    check_config_initialisers();
    /* B-plane row: gained `uncertainty_status` and `orbit_id`. */
    CHECK(offsetof(struct EmpyreanBPlane, method_tag) == 0, "method_tag");
    CHECK(offsetof(struct EmpyreanBPlane, uncertainty_status) == 1, "uncertainty_status");
    CHECK(offsetof(struct EmpyreanBPlane, orbit_id) == 8, "orbit_id");
    CHECK(offsetof(struct EmpyreanBPlane, body) == 16, "body");
    CHECK(offsetof(struct EmpyreanBPlane, epoch_mjd_tdb) == 24, "epoch");
    CHECK(offsetof(struct EmpyreanBPlane, cov_b_plane) == 80, "cov_b_plane");
    CHECK(offsetof(struct EmpyreanBPlane, ip_linear) == 128, "ip_linear");
    CHECK(offsetof(struct EmpyreanBPlane, plane_refusal) == 136, "plane_refusal");
    CHECK(offsetof(struct EmpyreanBPlane, plane_disc_refusal) == 140, "plane_disc_refusal");
    CHECK(offsetof(struct EmpyreanBPlane, plane_refusal_message) == 144, "plane_refusal_message");
    CHECK(sizeof(struct EmpyreanBPlane) == 152, "sizeof EmpyreanBPlane = %zu", sizeof(struct EmpyreanBPlane));
    CHECK(EMPYREAN_BPLANE_UNCERTAINTY_DELIVERED == 0, "delivered code");
    CHECK(EMPYREAN_BPLANE_UNCERTAINTY_NO_COVARIANCE_DECLARED == 1, "no-covariance code");
    CHECK(EMPYREAN_BPLANE_UNCERTAINTY_WITHHELD == 2, "withheld code");

    /* Mixture tally: gained `n_zone_missed` and `weight_flown`. */
    CHECK(offsetof(struct EmpyreanMixtureTally, n_zone_missed) == 48, "n_zone_missed");
    CHECK(offsetof(struct EmpyreanMixtureTally, weight_flown) == 56, "weight_flown");
    CHECK(sizeof(struct EmpyreanMixtureTally) == 64, "sizeof EmpyreanMixtureTally = %zu", sizeof(struct EmpyreanMixtureTally));

    /* Typed warnings: the record, its nested refusal, and the two results that gained the array. */
    CHECK(offsetof(struct EmpyreanCovarianceRefusal, code) == 0, "EmpyreanCovarianceRefusal.code");
    CHECK(offsetof(struct EmpyreanCovarianceRefusal, detail) == 64, "EmpyreanCovarianceRefusal.detail");
    CHECK(offsetof(struct EmpyreanCovarianceRefusal, epochs) == 72, "EmpyreanCovarianceRefusal.epochs");
    CHECK(offsetof(struct EmpyreanPropagationWarning, orbit_id) == 32, "EmpyreanPropagationWarning.orbit_id");
    CHECK(offsetof(struct EmpyreanPropagationWarning, message) == 80, "EmpyreanPropagationWarning.message");
    CHECK(offsetof(struct EmpyreanPropagationWarning, epoch) == 88, "EmpyreanPropagationWarning.epoch");
    CHECK(offsetof(struct EmpyreanPropagationWarning, index) == 128, "EmpyreanPropagationWarning.index");
    CHECK(offsetof(struct EmpyreanPropagationWarning, member_indices) == 176, "EmpyreanPropagationWarning.member_indices");
    CHECK(offsetof(struct EmpyreanPropagationWarning, refusal) == 224, "EmpyreanPropagationWarning.refusal");
    CHECK(offsetof(struct EmpyreanPropagationResult, outcomes) == 72, "EmpyreanPropagationResult.outcomes");
    CHECK(offsetof(struct EmpyreanPropagationResult, warnings) == 80, "EmpyreanPropagationResult.warnings");
    CHECK(offsetof(struct EmpyreanPropagationResult, num_warnings) == 88, "EmpyreanPropagationResult.num_warnings");
    CHECK(offsetof(struct EmpyreanAutoWindow, start_mjd_tdb) == 8, "EmpyreanAutoWindow.start_mjd_tdb");
    CHECK(offsetof(struct EmpyreanAutoWindow, resolved) == 40, "EmpyreanAutoWindow.resolved");
    CHECK(offsetof(struct EmpyreanAutoDecision, pass2) == 8, "EmpyreanAutoDecision.pass2");
    CHECK(offsetof(struct EmpyreanAutoDecision, gate_threshold) == 24, "EmpyreanAutoDecision.gate_threshold");
    CHECK(offsetof(struct EmpyreanAutoDecision, mc_seed) == 56, "EmpyreanAutoDecision.mc_seed");
    CHECK(offsetof(struct EmpyreanAutoDecision, windows) == 104, "EmpyreanAutoDecision.windows");
    CHECK(offsetof(struct EmpyreanAutoDecision, num_windows) == 112, "EmpyreanAutoDecision.num_windows");
    CHECK(offsetof(struct EmpyreanAutoRowBasis, base) == 4, "EmpyreanAutoRowBasis.base");
    CHECK(offsetof(struct EmpyreanAutoRowBasis, window) == 16, "EmpyreanAutoRowBasis.window");
    CHECK(offsetof(struct EmpyreanAutoRowBasis, climb_index) == 32, "EmpyreanAutoRowBasis.climb_index");
    CHECK(offsetof(struct EmpyreanPropagationResult, auto_decisions) == 96, "EmpyreanPropagationResult.auto_decisions");
    CHECK(offsetof(struct EmpyreanPropagationResult, num_auto_decisions) == 104, "EmpyreanPropagationResult.num_auto_decisions");
    CHECK(offsetof(struct EmpyreanPropagationResult, auto_row_bases) == 112, "EmpyreanPropagationResult.auto_row_bases");
    CHECK(offsetof(struct EmpyreanPropagationResult, num_auto_row_bases) == 120, "EmpyreanPropagationResult.num_auto_row_bases");
    CHECK(sizeof(struct EmpyreanAutoWindow) == 48, "sizeof EmpyreanAutoWindow = %zu", sizeof(struct EmpyreanAutoWindow));
    CHECK(sizeof(struct EmpyreanAutoDecision) == 120, "sizeof EmpyreanAutoDecision = %zu", sizeof(struct EmpyreanAutoDecision));
    CHECK(offsetof(struct EmpyreanAutoRowBasis, climb_encounter_epoch_mjd_tdb) == 56, "climb_encounter_epoch_mjd_tdb");
    CHECK(offsetof(struct EmpyreanAutoRowBasis, climb_body) == 64, "climb_body");
    CHECK(offsetof(struct EmpyreanAutoRowBasis, climb_destruction_probability) == 72, "climb_destruction_probability");
    CHECK(offsetof(struct EmpyreanAutoRowBasis, climb_destruction_probability_upper) == 80, "climb_destruction_probability_upper");
    CHECK(offsetof(struct EmpyreanPossibleDestruction, destruction_probability_upper) == 24, "PossibleDestruction.destruction_probability_upper");
    CHECK(EMPYREAN_PROPAGATION_WARNING_DESTRUCTION_PROBABILITY_NOT_MEASURED == 48, "destruction_probability_not_measured code");
    CHECK(EMPYREAN_AUTO_CLIMB_DESTRUCTION_PROBABILITY_NOT_MEASURED == 4, "auto climb destruction probability not measured");
    CHECK(sizeof(struct EmpyreanRowRefusal) == 32, "sizeof EmpyreanRowRefusal = %zu", sizeof(struct EmpyreanRowRefusal));
    CHECK(EMPYREAN_ROW_REFUSAL_PAST_NOMINAL_IMPACT == 1 && EMPYREAN_ROW_REFUSAL_BEFORE_NOMINAL_EGRESS == 2 && EMPYREAN_ROW_REFUSAL_PAST_STRUCK_COMPONENT == 3 && EMPYREAN_ROW_REFUSAL_AUTO_MONTE_CARLO_UNAVAILABLE == 4, "row refusal codes");
    CHECK(EMPYREAN_PROPAGATION_WARNING_ROWS_PAST_POSSIBLE_DESTRUCTION == 47, "rows_past_possible_destruction code");
    CHECK(EMPYREAN_AUTO_CLIMB_ROWS_PAST_POSSIBLE_DESTRUCTION == 3, "auto climb destruction probability");
    /* The plan's survival and its names. */
    CHECK(offsetof(struct EmpyreanPlanResult, report_epoch_mjd_tdb) == 376 &&
              offsetof(struct EmpyreanPlanResult, prior_epoch_mjd_tdb) == 384 &&
              offsetof(struct EmpyreanPlanResult, prior_sigma_a2) == 392 &&
              offsetof(struct EmpyreanPlanResult, posterior_sigma_a2) == 400,
          "plan result epoch and A2 offsets");
    CHECK(offsetof(struct EmpyreanPlanCandidate, sky_mean_shift_arcsec) == 216 &&
              offsetof(struct EmpyreanPlanCandidate, curvature_index) == 232,
          "plan candidate pair offsets");
    CHECK(sizeof(struct EmpyreanPlanResult) == 408, "sizeof EmpyreanPlanResult = %zu", sizeof(struct EmpyreanPlanResult));
    CHECK(sizeof(struct EmpyreanPlanCandidate) == 320, "sizeof EmpyreanPlanCandidate = %zu", sizeof(struct EmpyreanPlanCandidate));
    CHECK(sizeof(struct EmpyreanVisibilityPoint) == 152, "sizeof EmpyreanVisibilityPoint = %zu", sizeof(struct EmpyreanVisibilityPoint));
    CHECK(sizeof(struct EmpyreanPlanPossibleDestruction) == 40, "sizeof EmpyreanPlanPossibleDestruction");
    CHECK(sizeof(struct EmpyreanSurvivalCensus) == 32, "sizeof EmpyreanSurvivalCensus");
    CHECK(sizeof(struct EmpyreanEscalationTrigger) == 104, "sizeof EmpyreanEscalationTrigger");
    CHECK(sizeof(struct EmpyreanPlanBranchGain) == 24, "sizeof EmpyreanPlanBranchGain");
    CHECK(sizeof(struct EmpyreanPlanProduct) == 16, "sizeof EmpyreanPlanProduct");
    CHECK(sizeof(struct EmpyreanPlanningWarning) == 120, "sizeof EmpyreanPlanningWarning");
    CHECK(EMPYREAN_PLANNING_ERROR_SAMPLED_COVARIANCE_AS_PRIOR == 22 && EMPYREAN_PLANNING_ERROR_MEMBER_DESTROYED_BEFORE_EPOCH == 23 &&
              EMPYREAN_PLANNING_ERROR_DESTRUCTION_PROBABILITY_FLIGHT_FAILED == 24 && EMPYREAN_PLANNING_ERROR_MONTE_CARLO_SURVIVORS_BELOW_FLOOR == 25,
          "planning refusal codes");
    CHECK(EMPYREAN_OD_WARNING_RADAR_REMOVALS_COULD_BE_MISSING_FORCE == 20 && EMPYREAN_OD_WARNING_PRIOR_USED_UNTESTED == 21,
          "fit warning codes");
    CHECK(EMPYREAN_PLANNING_WARNING_MONTE_CARLO_CONDITIONED_ON_SURVIVAL == 1 && EMPYREAN_PLANNING_WARNING_PRODUCTS_DESTRUCTION_PROBABILITY_NOT_MEASURED == 4,
          "planning warning codes");
    CHECK(EMPYREAN_PUSH_ROW_PAST_STRUCK_COMPONENT == -52, "push -52");
    CHECK(sizeof(struct EmpyreanAutoRowBasis) == 88, "sizeof EmpyreanAutoRowBasis = %zu", sizeof(struct EmpyreanAutoRowBasis));
    CHECK(offsetof(struct EmpyreanEphemerisResult, warnings) == 32, "EmpyreanEphemerisResult.warnings");
    CHECK(offsetof(struct EmpyreanEphemerisResult, num_warnings) == 40, "EmpyreanEphemerisResult.num_warnings");
    CHECK(sizeof(struct EmpyreanCovarianceRefusal) == 88, "sizeof EmpyreanCovarianceRefusal = %zu", sizeof(struct EmpyreanCovarianceRefusal));
    CHECK(sizeof(struct EmpyreanPropagationWarning) == 312, "sizeof EmpyreanPropagationWarning = %zu", sizeof(struct EmpyreanPropagationWarning));
    CHECK(offsetof(struct EmpyreanPropagationResult, encounters) == 128, "EmpyreanPropagationResult.encounters");
    CHECK(offsetof(struct EmpyreanPropagationResult, num_encounters) == 136, "EmpyreanPropagationResult.num_encounters");
    CHECK(sizeof(struct EmpyreanPropagationResult) == 144, "sizeof EmpyreanPropagationResult = %zu", sizeof(struct EmpyreanPropagationResult));
    CHECK(offsetof(struct EmpyreanEncounterPoint, object_id) == 8, "EmpyreanEncounterPoint.object_id");
    CHECK(offsetof(struct EmpyreanEncounterPoint, encounter) == 16, "EmpyreanEncounterPoint.encounter");
    CHECK(offsetof(struct EmpyreanEncounterPoint, distance_km) == 80, "EmpyreanEncounterPoint.distance_km");
    CHECK(offsetof(struct EmpyreanEncounterPoint, covariance) == 88, "EmpyreanEncounterPoint.covariance");
    CHECK(offsetof(struct EmpyreanEncounterPoint, body) == 376, "EmpyreanEncounterPoint.body");
    CHECK(offsetof(struct EmpyreanEncounterPoint, has_covariance) == 388, "EmpyreanEncounterPoint.has_covariance");
    CHECK(sizeof(struct EmpyreanEncounterPoint) == 392, "sizeof EmpyreanEncounterPoint = %zu", sizeof(struct EmpyreanEncounterPoint));
    CHECK(sizeof(struct EmpyreanEphemerisResult) == 64, "sizeof EmpyreanEphemerisResult = %zu", sizeof(struct EmpyreanEphemerisResult));
    CHECK(EMPYREAN_PROPAGATION_WARNING_UNRECOGNIZED == 0, "unrecognized code");
    CHECK(EMPYREAN_EPHEMERIS_WARNING_AUTO_MONTE_CARLO_TARGET_NOT_MET == 114, "last ephemeris code");

    /* The distribution's default GR15 tolerance, as the header states it. */
    CHECK(EMPYREAN_DEFAULT_GR15_EPSILON == 1e-7, "default GR15 epsilon");
    CHECK(EMPYREAN_DEFAULT_DOP853_EPSILON == 1e-9, "default DOP853 epsilon");

    /* The ABI version is a nonzero scheme number. */
    CHECK(empyrean_abi_version() >= 1000, "abi version %u", (unsigned)empyrean_abi_version());

    /* Numeric time conversion: UTC to TDB at MJD 60000 (2023-02-25) is
     * TAI-UTC (37 s) + 32.184 s + the periodic TDB-TT term (< 2 ms). */
    double tdb = 0.0;
    int32_t rc = empyrean_mjd_to_mjd(60000.0, EMPYREAN_TIME_SCALE_UTC, EMPYREAN_TIME_SCALE_TDB, &tdb);
    CHECK(rc == 0, "utc->tdb rc %d", rc);
    double delta_s = (tdb - 60000.0) * 86400.0;
    CHECK(fabs(delta_s - 69.184) < 2.0e-3, "utc->tdb offset %.6f s", delta_s);
    double back = 0.0;
    rc = empyrean_mjd_to_mjd(tdb, EMPYREAN_TIME_SCALE_TDB, EMPYREAN_TIME_SCALE_UTC, &back);
    CHECK(rc == 0, "tdb->utc rc %d", rc);
    CHECK(fabs(back - 60000.0) * 86400.0 < 1.0e-6, "round trip error %.3e s", (back - 60000.0) * 86400.0);

    /* Universal Time is read as UT1 before 1960: UT to TDB at MJD 30000
     * (1941-01-26) is Delta T (about 25 s then) plus the periodic TDB-TT term. */
    double ut_tdb = 0.0;
    rc = empyrean_mjd_to_mjd(30000.0, EMPYREAN_TIME_SCALE_UT, EMPYREAN_TIME_SCALE_TDB, &ut_tdb);
    CHECK(rc == 0, "ut->tdb rc %d", rc);
    double ut_offset_s = (ut_tdb - 30000.0) * 86400.0;
    CHECK(ut_offset_s > 24.0 && ut_offset_s < 26.0, "ut->tdb offset %.3f s", ut_offset_s);

    /* Same scale returns the stamp unchanged. */
    double same = 0.0;
    rc = empyrean_mjd_to_mjd(60000.25, EMPYREAN_TIME_SCALE_TDB, EMPYREAN_TIME_SCALE_TDB, &same);
    CHECK(rc == 0 && same == 60000.25, "same-scale identity rc %d value %.17g", rc, same);

    /* Refusals are by code, with a message: null out pointer and unknown
     * scale are -1, a non-finite stamp is -3. */
    CHECK(empyrean_mjd_to_mjd(60000.0, 0, 1, NULL) == -1, "null out pointer");
    CHECK(empyrean_mjd_to_mjd(60000.0, 7, 1, &tdb) == -1, "unknown scale");
    CHECK(empyrean_mjd_to_mjd(NAN, 0, 1, &tdb) == -3, "non-finite stamp");
    const char *msg = empyrean_last_error();
    CHECK(msg != NULL && strlen(msg) > 0, "the refusal carries a message");

    /* Typed warning and alternate-solution records: layouts, then a live fit. */
    CHECK(offsetof(struct EmpyreanODWarning, code) == 0, "warning code offset");
    CHECK(offsetof(struct EmpyreanODWarning, orbit_id) == 8, "warning orbit_id offset");
    CHECK(offsetof(struct EmpyreanODWarning, message) == 48, "warning message offset");
    CHECK(offsetof(struct EmpyreanODWarning, index) == 56, "warning index offset");
    CHECK(offsetof(struct EmpyreanODWarning, fractional_sigma) == 80, "warning sigma offset");
    CHECK(offsetof(struct EmpyreanODWarning, from_mjd_tdb) == 96, "warning from_mjd_tdb offset");
    CHECK(offsetof(struct EmpyreanODWarning, reasons) == 112, "warning reasons offset");
    CHECK(sizeof(struct EmpyreanODWarning) == 200, "sizeof EmpyreanODWarning = %zu", sizeof(struct EmpyreanODWarning));
    CHECK(sizeof(struct EmpyreanDiscardReason) == 16, "sizeof EmpyreanDiscardReason");
    CHECK(sizeof(struct EmpyreanMagnitudeCheck) == 40, "sizeof EmpyreanMagnitudeCheck");
    CHECK(offsetof(struct EmpyreanNonGravCandidate, magnitude) == 48, "candidate magnitude offset");
    CHECK(sizeof(struct EmpyreanNonGravCandidate) == 144, "sizeof EmpyreanNonGravCandidate");
    CHECK(sizeof(struct EmpyreanRadialTest) == 184, "sizeof EmpyreanRadialTest");
    CHECK(offsetof(struct EmpyreanNonGravSelection, test) == 104, "selection test offset");
    CHECK(offsetof(struct EmpyreanNonGravSelection, candidates) == 288, "selection candidates offset");
    CHECK(sizeof(struct EmpyreanNonGravSelection) == 304, "sizeof EmpyreanNonGravSelection");
    CHECK(offsetof(struct EmpyreanAlternateSolution, candidate) == 0, "alternate candidate offset");
    CHECK(offsetof(struct EmpyreanAlternateSolution, outcome) == 8, "alternate outcome offset");
    CHECK(offsetof(struct EmpyreanAlternateSolution, result) == 32, "alternate result offset");
    CHECK(EMPYREAN_ALTERNATE_OUTCOME_DELIVERED == 1 && EMPYREAN_ALTERNATE_OUTCOME_SAME_SOLUTION == 2 &&
              EMPYREAN_ALTERNATE_OUTCOME_REFUSED == 3,
          "alternate outcome codes");
    CHECK(EMPYREAN_OD_WARNING_SEED_GATE_SOFTENED == 10, "last warning code");
    check_warnings_and_alternates();
    check_fit_result_fields();
    check_timing_inputs();

    /* Every field of an event reaches the parquet, json and csv files. */
    const char *out = getenv("EMPYREAN_RAW_OUT");
    CHECK(out != NULL, "EMPYREAN_RAW_OUT names the scratch directory");
    if (out != NULL) {
        check_events_files(out);
    }

    printf("raw_abi: %d failure(s)\n", failures);
    return failures;
}
