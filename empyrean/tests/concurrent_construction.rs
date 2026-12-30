//! Regression: native context construction must be safe to call concurrently.
//!
//! The engine's first-init provisioning does writable-cache file I/O. With an
//! incomplete data directory, several `from_data_dir` calls at once raced to
//! re-provision the missing file and ~all failed with a path-less
//! `I/O error: ... No such file or directory (os error 2)`. The wrapper now
//! serializes native *construction*; concurrent *use* stays unserialized.
//!
//! This test reproduces the race cheaply: it seeds a temp dir with every kernel
//! symlinked from the populated default dir EXCEPT `bias.dat`, then races eight
//! constructions to re-fetch that one small file.
//!
//! Ignored by default, because the race needs the network twice: to provision
//! the default directory and to re-fetch the omitted `bias.dat`. The hosted
//! workflow runs it by name with `-- --ignored`. Asked for on a machine that
//! cannot reach the network, it fails; it never passes without racing.

#![cfg(unix)]

use std::path::PathBuf;
use std::thread;

/// Seed a temp data dir = the default dir minus `bias.dat`. Fails, naming the
/// cause, if the default dir can't be provisioned (e.g. no network).
fn seed_temp_missing_bias() -> PathBuf {
    // Provision the default dir once, serially, as the symlink source.
    let src = empyrean::download_data(None)
        .unwrap_or_else(|e| panic!("cannot run: provisioning the default data dir failed: {e}"));
    assert!(
        src.join("de440.bsp").exists(),
        "cannot run: no de440.bsp under the provisioned data dir {}",
        src.display(),
    );

    let tmp = std::env::temp_dir().join(format!("empyrean-conc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create the temp data dir");
    for entry in std::fs::read_dir(&src).expect("list the data dir") {
        let entry = entry.expect("read a data dir entry");
        let name = entry.file_name();
        // Omit bias.dat (+ its .meta.json) so it must be re-fetched concurrently.
        if name.to_string_lossy().starts_with("bias.dat") {
            continue;
        }
        std::os::unix::fs::symlink(entry.path(), tmp.join(&name)).expect("link a kernel");
    }
    assert!(
        !tmp.join("bias.dat").exists(),
        "the seeded dir must lack bias.dat, or there is nothing to race for",
    );
    tmp
}

#[test]
#[ignore = "reaches the network (re-fetches bias.dat); run with -- --ignored"]
fn concurrent_construction_reprovisions_without_racing() {
    let tmp = seed_temp_missing_bias();

    const THREADS: usize = 8;
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let dir = tmp.clone();
            thread::spawn(move || empyrean::Context::from_data_dir(Some(&dir)).map(|_| ()))
        })
        .collect();

    let mut failures = Vec::new();
    for (i, h) in handles.into_iter().enumerate() {
        match h.join().expect("construction thread panicked") {
            Ok(()) => {}
            Err(e) => failures.push(format!("thread {i}: {e}")),
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);

    assert!(
        failures.is_empty(),
        "{}/{THREADS} concurrent constructions raced:\n{}",
        failures.len(),
        failures.join("\n"),
    );
}
