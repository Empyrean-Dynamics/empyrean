/* A raw C client of the burn fit: the synthetic craft of the burn-fit tests
 * (synburn.psv) refined through the C ABI alone, with the burn solved or
 * considered in the frame the record names. Every number the fit returns is
 * printed as a line `key value...` in `%.17g`, which reads back as the same
 * bits; the Rust test that runs this program compares them with the wrapper's
 * own fit, bit for bit.
 *
 * usage: burn_fit <data-dir> <synburn.psv> <frame: icrf|ecliptic_j2000> <solved|considered> */
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "empyrean.h"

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

/* The craft: the same numbers as empyrean/tests/burn_scenario/mod.rs. */
static const double SEED_STATE[6] = {1.030032012,  -0.136074755, -0.062001435,
                                     0.004817447, 0.012473324,  0.007707839};
static const double STATE_VARIANCES[6] = {1e-10, 1e-10, 1e-10, 1e-12, 1e-12, 1e-12};
static const double BURN_VARIANCE = 1e-10;

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: burn_fit <data-dir> <psv> <icrf|ecliptic_j2000> <solved|considered>\n");
        return 2;
    }
    int frame = strcmp(argv[3], "icrf") == 0 ? EMPYREAN_THRUST_FRAME_ICRF
                                              : EMPYREAN_THRUST_FRAME_ECLIPTIC_J2000;
    int disposition = strcmp(argv[4], "solved") == 0 ? EMPYREAN_PARAM_SOLVED : EMPYREAN_PARAM_CONSIDERED;

    EmpyreanContext *ctx = empyrean_context_from_data_dir(argv[1]);
    if (!ctx) {
        fprintf(stderr, "context: %s\n", empyrean_last_error());
        return 1;
    }
    char *content = read_file(argv[2]);
    if (!content) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    struct EmpyreanObservation *obs = NULL;
    uintptr_t n_obs = 0;
    struct EmpyreanRadarObservation *radar = NULL;
    uintptr_t n_radar = 0;
    int32_t rc = empyrean_read_ades(content, &obs, &n_obs, &radar, &n_radar);
    free(content);
    if (rc != 0) {
        fprintf(stderr, "read_ades: %s\n", empyrean_last_error());
        return 1;
    }

    /* The seed: state, its prior and the burn's, one zero-thrust arc. */
    struct EmpyreanThrustArc arc;
    memset(&arc, 0, sizeof arc);
    arc.start_mjd_tdb = 60220.0;
    arc.end_mjd_tdb = 60221.0;
    arc.thrust_n = 0.0;
    arc.mass_kg = 1000.0;
    arc.isp_s = NAN;
    arc.steering_law = EMPYREAN_STEERING_LAW_VELOCITY_TANGENT;
    arc.sharpness = 100.0;
    arc.central_body_naif_id = 10;
    arc.steering_frame = EMPYREAN_THRUST_FRAME_UNSET;
    const double dv[1][3] = {{0.0, 0.0, 0.0}};

    double diag[9];
    memcpy(diag, STATE_VARIANCES, sizeof STATE_VARIANCES);
    for (int k = 6; k < 9; k++) diag[k] = BURN_VARIANCE;
    double tri[45];
    memset(tri, 0, sizeof tri);
    for (int i = 0; i < 9; i++) tri[i * (i + 1) / 2 + i] = diag[i];

    struct EmpyreanOrbit orbit;
    memset(&orbit, 0, sizeof orbit);
    orbit.state.epoch_mjd_tdb = 60200.0;
    memcpy(orbit.state.elements, SEED_STATE, sizeof SEED_STATE);
    orbit.state.has_covariance = 0;
    orbit.state.representation = EMPYREAN_REPRESENTATION_CARTESIAN;
    orbit.state.frame = 0; /* ICRF */
    orbit.state.origin = 10;
    orbit.orbit_id = "BURN";
    orbit.object_id = "BURN";
    orbit.non_grav_dt = NAN;
    orbit.phot_system = -1;
    orbit.h_mag = NAN;
    orbit.thrust_arcs = &arc;
    orbit.n_thrust_arcs = 1;
    orbit.dv_corrections = dv;
    orbit.n_dv_corrections = 1;
    orbit.dv_frame = frame;
    orbit.covariance.layout_present = 7u << 5;
    orbit.covariance.width = 9;
    orbit.covariance.tri = tri;
    orbit.covariance.tri_len = 45;
    orbit.covariance.kind = EMPYREAN_COVARIANCE_KIND_LINEAR;
    orbit.covariance.asserted_source = EMPYREAN_JOINT_ASSERTED_SOURCE_NONE;

    /* One fit of the rows as they are: no rejection, no debiasing. */
    struct EmpyreanODConfig cfg;
    empyrean_od_config_default(&cfg);
    cfg.rejection.enabled = EMPYREAN_REJECTION_ENABLED_OFF;
    cfg.debiasing.enabled = 0;
    cfg.solve_for = EMPYREAN_SOLVE_FOR_EXPLICIT;
    cfg.solve_for_flags.thrust_dispositions[0] = (uint8_t)disposition;

    struct EmpyreanODResult res;
    memset(&res, 0, sizeof res);
    rc = empyrean_refine(ctx, &orbit, obs, n_obs, radar, n_radar, &cfg, &res);
    if (rc != 0) {
        fprintf(stderr, "refine rc %d: %s\n", rc, empyrean_last_error());
        return 1;
    }
    printf("dv_frame %d\n", res.dv_frame);
    printf("n_orbit_dv %zu\n", (size_t)res.n_orbit_dv_corrections);
    printf("disposition %u\n", (unsigned)res.dispositions.thrust_dispositions[0]);
    printf("corrections %.17g %.17g %.17g\n", res.orbit_dv_corrections[0][0],
           res.orbit_dv_corrections[0][1], res.orbit_dv_corrections[0][2]);
    printf("delta_m_per_s %.17g %.17g %.17g\n", res.thrust_delta_m_per_s[0][0],
           res.thrust_delta_m_per_s[0][1], res.thrust_delta_m_per_s[0][2]);
    printf("burn_covariance");
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) printf(" %.17g", res.thrust_correction_covariances[0][i][j]);
    printf("\n");
    printf("state %.17g %.17g %.17g %.17g %.17g %.17g\n", res.orbit.x, res.orbit.y, res.orbit.z,
           res.orbit.vx, res.orbit.vy, res.orbit.vz);
    printf("rms %.17g %.17g\n", res.summary.rms_ra_arcsec, res.summary.rms_dec_arcsec);
    empyrean_od_result_free(&res);
    empyrean_observations_free(obs, n_obs);
    empyrean_context_free(ctx);
    return 0;
}
