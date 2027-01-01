//! The new options of `propagate` and `ephemeris` through a running daemon:
//! a served run writes what the same command writes in this process, and a
//! refused option is refused with the same words either way.

mod common;

use common::*;

fn propagate_args(input: &std::path::Path, out: &std::path::Path) -> Vec<String> {
    [
        "propagate",
        "--input",
        &s(input),
        "--epoch",
        "62300",
        "--scale",
        "tdb",
        "--out-dir",
        &s(out),
        "--format",
        "json",
        "--uncertainty-method",
        "monte-carlo",
        "--samples",
        "30",
        "--seed",
        "9",
        "--epsilon",
        "1e-9",
        "--exclude-perturber",
        "jupiter",
        "--dense-output",
        "--dense-output-cadence-days",
        "0.0416666666666667",
        "--dense-origin",
        "barycentric",
    ]
    .iter()
    .map(|x| x.to_string())
    .collect()
}

fn refs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn same_rows(a: &std::path::Path, b: &std::path::Path, columns: &[&str]) -> (usize, f64) {
    let (x, y) = (read_table(a), read_table(b));
    assert_eq!(x.rows, y.rows, "{a:?} against {b:?}");
    let mut diff = 0.0f64;
    for c in columns {
        diff = diff.max(largest_difference(&x.f64s(c), &y.f64s(c)));
    }
    (x.rows, diff)
}

#[test]
fn a_served_propagate_with_the_new_options_matches_the_run_in_this_process() {
    let home = short_home("fp");
    let dir = tmp_dir("fd_prop");
    let input = {
        let mut o = orbit("apophis", 0.0);
        o.state = empyrean::CoordinateState::cartesian(
            empyrean::Epoch::from_mjd_tdb(61000.0),
            [
                -0.07852649149069046,
                -0.8197480519020646,
                0.04189395153233909,
                0.01987510249688846,
                0.001322088445361402,
                0.0003994960444223522,
            ],
            empyrean::Frame::EclipticJ2000,
            empyrean::Origin::SUN,
        )
        .with_covariance({
            let mut c = [[0.0; 6]; 6];
            for (k, row) in c.iter_mut().enumerate() {
                row[k] = if k < 3 { 1e-10 } else { 1e-16 };
            }
            c
        });
        write_orbits(&dir, vec![o])
    };
    let local = dir.join("local");
    let local_args = propagate_args(&input, &local);
    ok(&run_cli(&refs(&local_args)));

    let _daemon = start_daemon(&home);
    let remote = dir.join("remote");
    let remote_args = propagate_args(&input, &remote);
    let r = served(&home, &refs(&remote_args));
    ok(&r);
    assert!(
        !stderr(&r).contains("Loaded context"),
        "the run was not served by the daemon:\n{}",
        stderr(&r)
    );

    let enc = [
        "coordinates.x",
        "coordinates.y",
        "coordinates.z",
        "coordinates.vx",
        "coordinates.vy",
        "coordinates.vz",
        "coordinates.covariance.cov_x_x",
        "distance_km",
    ];
    let (rows, diff) = same_rows(
        &local.join("encounters.json"),
        &remote.join("encounters.json"),
        &enc,
    );
    assert!(rows > 10, "dense points were written: {rows}");
    parity_line("propagate daemon encounters", "json", rows, diff);
    assert!(diff == 0.0, "served encounters differ by {diff:e}");

    let lib_local = empyrean::read_orbits_json(local.join("states.json")).unwrap();
    let lib_remote = empyrean::read_orbits_json(remote.join("states.json")).unwrap();
    assert_eq!(
        lib_local.orbits[0].state.elements, lib_remote.orbits[0].state.elements,
        "served state"
    );
    assert_eq!(
        lib_local.orbits[0].state.covariance, lib_remote.orbits[0].state.covariance,
        "served covariance"
    );

    // A refused option is refused before the daemon is asked, in its words.
    let refused_local = run_cli(&[
        "propagate",
        "--input",
        &s(&input),
        "--epoch",
        "62300",
        "--scale",
        "tdb",
        "--samples",
        "5",
    ]);
    let refused_served = served(
        &home,
        &[
            "propagate",
            "--input",
            &s(&input),
            "--epoch",
            "62300",
            "--scale",
            "tdb",
            "--samples",
            "5",
        ],
    );
    assert!(!refused_local.status.success() && !refused_served.status.success());
    let first = |o: &std::process::Output| {
        stderr(o)
            .lines()
            .find(|l| l.contains("--samples"))
            .map(String::from)
    };
    assert!(first(&refused_local).is_some());
    assert_eq!(first(&refused_local), first(&refused_served));

    // --spk always runs in this process, daemon or not, and says so by loading.
    let bad = served(
        &home,
        &[
            "propagate",
            "--input",
            &s(&input),
            "--epoch",
            "62300",
            "--scale",
            "tdb",
            "--spk",
            "/nonexistent/x.bsp",
        ],
    );
    assert!(!bad.status.success() && stderr(&bad).contains("--spk"));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_served_ephemeris_with_the_new_options_matches_the_run_in_this_process() {
    let home = short_home("fe");
    let dir = tmp_dir("fd_eph");
    let input = write_orbits(&dir, vec![orbit("A", 0.0), orbit("B", 0.02)]);
    let args = |out: &std::path::Path| -> Vec<String> {
        [
            "ephemeris",
            "--input",
            &s(&input),
            "--observers",
            "500,F51",
            "--epoch",
            "60010",
            "--scale",
            "tdb",
            "--out-dir",
            &s(out),
            "--format",
            "json",
            "--uncertainty-method",
            "monte-carlo",
            "--samples",
            "25",
            "--seed",
            "3",
            "--epsilon",
            "1e-9",
            "--exclude-perturber",
            "jupiter",
        ]
        .iter()
        .map(|x| x.to_string())
        .collect()
    };
    let local = dir.join("local");
    ok(&run_cli(&refs(&args(&local))));
    let _daemon = start_daemon(&home);
    let remote = dir.join("remote");
    let r = served(&home, &refs(&args(&remote)));
    ok(&r);
    assert!(
        !stderr(&r).contains("Loaded context"),
        "the run was not served by the daemon:\n{}",
        stderr(&r)
    );
    let (rows, diff) = same_rows(
        &local.join("ephemeris.json"),
        &remote.join("ephemeris.json"),
        &["ra_deg", "dec_deg", "rho_au", "sky_cov_00", "sky_cov_11"],
    );
    assert_eq!(rows, 4);
    parity_line("ephemeris daemon", "json", rows, diff);
    assert!(diff == 0.0, "the served ephemeris differs by {diff:e}");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home);
}
