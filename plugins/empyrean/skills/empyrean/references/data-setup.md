<!-- generated from empyrean-py/docs/cookbook/data-setup.md by agentdocs.py; do not edit -->

# Data setup

empyrean propagation needs SPICE kernels (planetary ephemerides, Earth
orientation, asteroid perturbers, observatory codes). A fresh
`pip install empyrean` pulls the large kernels as PyPI dependencies, so
those are present with no network fetch; the smaller lazy-fetched
extras (below) are downloaded on demand the first time you initialize.

## What ships via PyPI

| Package                        | File                              | Size    |
|--------------------------------|-----------------------------------|---------|
| `naif-de440`                   | `de440.bsp`                       | 114 MB  |
| `jpl-small-bodies-de441-n16`   | `sb441-n16.bsp`                   | 616 MB  |
| `naif-eop-high-prec`           | `earth_latest_high_prec.bpc`      | 5 MB    |
| `naif-eop-historical`          | `earth_620120_*.bpc`              | 8 MB    |
| `naif-eop-predict`             | `earth_*_predict.bpc`             | 9 MB    |
| `mpc-obscodes`                 | `obscodes_extended.json`          | <1 MB   |

All are maintained by the
[B612 Asteroid Institute](https://b612.ai).

> **Note:**
> **SB441 vs DE441 vs DE440.** SB441 is JPL's asteroid mass-perturber
> kernel family, released paired with DE441 (the long-arc planetary
> ephemeris). empyrean ships SB441 alongside **DE440** (the
> shorter-span DE441 sibling, identical in dynamics within its support
> window). Using SB441 with DE440 is standard practice in NEO work and
> the difference is below the 16-perturber accuracy floor; the
> ``jpl-small-bodies-de441-n16`` package name reflects SB441's
> *release pairing*, not a constraint on which planetary kernel you
> load it with.

## Discovery and caching

`empyrean.initialize` checks whether each B612 package is
installed, then symlinks the files into a B612-cache directory under
the OS-appropriate XDG-compliant data root:

| Platform | Cache directory                                            |
|----------|------------------------------------------------------------|
| Linux    | `$XDG_DATA_HOME/empyrean/b612-cache/`                      |
| macOS    | `~/Library/Application Support/empyrean/b612-cache/`       |
| Windows  | `%APPDATA%\empyrean\b612-cache\`                           |

Override the data root with the `EMPYREAN_DATA_DIR` environment
variable:

```bash
export EMPYREAN_DATA_DIR=/scratch/shared/empyrean
```

## Bundled assets

`gm_de440.tpc` (gravitational parameters) ships inside the empyrean
wheel itself; it isn't on PyPI separately.

## Lazy-fetched extras

A few files not packaged on PyPI are downloaded on demand and cached
under the same XDG data dir. A fresh install downloads the first four on
its first `empyrean.initialize`: 32 MB over the network, 59 MB on
disk.

| File                             | When fetched                                                      | Source                                                    |
|----------------------------------|-------------------------------------------------------------------|-----------------------------------------------------------|
| `moon_pa_de440_*.bpc`            | First `empyrean.initialize` (13 MB)                         | `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/` |
| `bias.dat`                       | First `empyrean.initialize` (10 MB archive, 37 MB unpacked) | `https://ssd.jpl.nasa.gov/ftp/ssd/debias/`                |
| `eopc04.1962-now`                | First `empyrean.initialize` (5 MB)                          | `https://hpiers.obspm.fr/iers/eop/eopc04/`                |
| `finals2000A.all`                | First `empyrean.initialize` (4 MB)                          | `https://maia.usno.navy.mil/ser7/`                        |
| Spacecraft SPK (JWST, Gaia)      | Only when an observation cites that observatory code              | `https://naif.jpl.nasa.gov/pub/naif/…`                    |

The last two of the four hold the published errors of the Earth's orientation,
which a fit needs to weight ground observations. They are updated daily, so an
`initialize` with the network on refreshes them.

A fit fetches the spacecraft kernel its observations cite. Asking for a
spacecraft's own position, with `Observers.from_codes(["274"], ...)`, fetches
nothing: attach the kernel yourself, in the call that builds the context
(see the next section).

The Moon-orientation file is named for its release date; whichever dated
release is present is resolved by the loader's glob, so a mirror does not
have to match one exact filename.
`bias.dat` is the star-catalog debiasing table that orbit determination
applies to astrometry reduced against pre-Gaia catalogs.

## Attaching a spacecraft kernel

Pass the SPK file to `empyrean.initialize`. The files are attached
before the context is shared, so give every one of them in the first call:

```python
import empyrean
from empyrean import Epochs, Observers

empyrean.initialize(spk=["jwst_rec.bsp"])
times = Epochs.from_mjd([60000.0, 60001.0], scale="tdb")
jwst = Observers.from_codes(["274"], times)   # 258 is Gaia, with its own file
```

A path that is not a file, a file that is not an SPK, and an SPK with no
body empyrean can place (the planets, the Sun, the Moon, the barycentres,
numbered asteroids, JWST, Gaia and WISE) are each refused by name, and
nothing is loaded. A second `initialize` call is a no-op, as it always was,
when it names no file or only files the first call loaded; one that names
another file raises `RuntimeError` naming it, because a kernel cannot be
attached to a context already in use. Restart the process, or pass every
file in the first call.

The engine reads SPK segments of type 2 (Chebyshev position) and type 13
(Hermite, unequal steps). JWST and Gaia kernels are of those types and work.
The registered HST kernel (code `250`) stores the telescope as type 10
two-line element segments: it attaches, but the engine does not read that
type, so `Observers.from_codes(["250"], ...)` and a fit that cites `250` are
refused, naming the segment type and the code, and no other source stands in.

## Offline and air-gapped operation

Mirroring every file into ``EMPYREAN_DATA_DIR`` ahead of time is
necessary but **not sufficient**: with a fully populated directory,
`empyrean.initialize` still reaches out to check whether the
lazy-fetched extras are stale, so an egress-restricted host sees
outbound requests that hang until they time out:

```text
Warning: staleness check failed for obscodes_extended.json:
HTTP error: HEAD https://minorplanetcenter.net/... : timeout: connect
```

Ask for strict offline instead. It resolves the tier's kernel set from
the data directory alone and never opens a socket:

```python
import empyrean

empyrean.initialize(refresh=False)
```

There is no try-the-network-and-tolerate path and no
degrade-to-a-lower-tier path: the context either has everything the
tier needs on disk or it is not built. A failure names **every** absent
file, not just the first one hit, as structured data on the exception:

```python
try:
    empyrean.initialize(refresh=False)
except FileNotFoundError as exc:
    for name in exc.missing_data_files:
        print("missing:", name)
```

Two files are the exception. A directory with neither ``eopc04.1962-now`` nor
``finals2000A.all`` loads and propagates, and each fit of ground observations
is refused, naming both. A directory that 0.11.0 filled has neither: run
``empyrean init`` once with the network on, or copy the two files in. With only
one of them the context is not built, and the error names the other.

Set ``EMPYREAN_OFFLINE=1`` in the environment to make it the floor for
the whole process. It is a floor, never an override: it can only ever
*remove* network access, it announces on stderr whenever it downgrades a
request, and only the exact value ``1`` asserts it. It reaches
`empyrean.initialize` and every CLI command:

```bash
export EMPYREAN_OFFLINE=1
empyrean init                # verifies the data dir, downloads nothing
```

The same switch is spelled ``--no-refresh`` as an explicit CLI flag, and
``Context::from_data_dir_with(dir, DataDirOptions { refresh: false, .. })``
in Rust.

> **Note:**
> The explicit-paths branch, passing ``de440_path`` / ``gm_path`` to
> `empyrean.initialize`, never fetched anything to begin with, so
> ``refresh`` does not apply there.

## Time scales

empyrean does not use a SPICE leap-second kernel. UTC↔TDB conversion
(leap seconds plus the TDB−TT periodic terms) is built into the engine,
so `Epochs.to_tdb` and the other scale conversions work with no
separate kernel install.

## Bypassing PyPI

If you have your own kernel set:

```python
empyrean.initialize(data_dir="/path/to/my/kernels")
```

The directory must contain files under empyrean's expected
filenames. `empyrean.default_data_dir` returns the path where
empyrean would put them by default.

## Network-query caches

The `empyrean.query_sbdb`,
`empyrean.query_horizons`, and
`empyrean.query_observations` helpers all cache JSON / PSV
responses on disk so repeat calls don't hit the upstream service. By
default, responses go under ``$EMPYREAN_CACHE_DIR/<service>`` (or
``~/.empyrean/cache/<service>`` if ``EMPYREAN_CACHE_DIR`` is unset).

```python
# Default: cache under EMPYREAN_CACHE_DIR.
orbits = empyrean.query_sbdb(["99942"])

# Force a fresh fetch (no cache read or write):
orbits = empyrean.query_sbdb(["99942"], cache_dir=False)

# Pin to a specific cache directory:
orbits = empyrean.query_sbdb(["99942"], cache_dir="sbdb-cache")
```

Cache directories are safe to delete to force a refresh; SBDB and
the MPC apply rate limits that the cache helps avoid.
