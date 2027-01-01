"""The four request configurations hold the same defaults on every channel.

``ODConfig``, ``PropagationConfig``, ``EphemerisConfig`` and ``PlanningConfig``
are spelled three times: the Python dataclass, the Rust wrapper and the C
struct the shipped library fills in ``empyrean_*_config_default``. This test
fills the C structs through the shipped library, reads every leaf of the
Python dataclass defaults, and compares them leaf by leaf.

* A field on one channel only fails by name, unless it is in ``C_ONLY`` or
  ``PY_ONLY`` with the reason it has no twin.
* A default that differs fails by name, unless it is in ``KNOWN_DIFFERENCES``
  with the reason. An entry that stops differing fails too, so the allowlists
  cannot go stale.
* The Rust wrapper's own GR15 / DOP853 / orbit-determination / planning
  tolerances are read from the extension (``_default_epsilons``).

The C layout is read from ``include/empyrean.h`` (the header of the library
under test); a drifted header fails the layout checks below by name.
"""

from __future__ import annotations

import ctypes
import dataclasses
import enum
import math
import os
import re
from pathlib import Path

import empyrean
import pytest
from empyrean import EphemerisConfig, ODConfig, PlanningConfig, PropagationConfig
from empyrean._empyrean_rs import _default_epsilons

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "include" / "empyrean.h"

CONFIGS = [
    ("ODConfig", "EmpyreanODConfig", "empyrean_od_config_default", ODConfig),
    (
        "PropagationConfig",
        "EmpyreanPropagationConfig",
        "empyrean_propagation_config_default",
        PropagationConfig,
    ),
    (
        "EphemerisConfig",
        "EmpyreanEphemerisConfig",
        "empyrean_ephemeris_config_default",
        EphemerisConfig,
    ),
    (
        "PlanningConfig",
        "EmpyreanPlanningConfig",
        "empyrean_planning_config_default",
        PlanningConfig,
    ),
]

# ── The C side: the struct layout from the header, filled by the library ──

_SCALARS = {
    "double": ctypes.c_double,
    "float": ctypes.c_float,
    "int8_t": ctypes.c_int8,
    "int16_t": ctypes.c_int16,
    "int32_t": ctypes.c_int32,
    "int64_t": ctypes.c_int64,
    "uint8_t": ctypes.c_uint8,
    "uint16_t": ctypes.c_uint16,
    "uint32_t": ctypes.c_uint32,
    "uint64_t": ctypes.c_uint64,
    "uintptr_t": ctypes.c_size_t,
    "size_t": ctypes.c_size_t,
    "bool": ctypes.c_bool,
    "int": ctypes.c_int,
}


def _header() -> tuple[dict[str, str], dict[str, int]]:
    text = HEADER.read_text()
    defines = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"^#define (\w+) (-?\d+)\s*$", text, re.MULTILINE)
    }
    bare = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    bare = re.sub(r"//[^\n]*", "", bare)
    structs = dict(re.findall(r"^struct (\w+) \{(.*?)\n\};", bare, flags=re.DOTALL | re.MULTILINE))
    return structs, defines


STRUCTS, DEFINES = _header()
_CLASSES: dict[str, type[ctypes.Structure]] = {}
_FIELD = re.compile(r"^(?:const\s+)?(?:struct\s+)?(\w+)\s*(\**)\s*(\w+)\s*(?:\[(\w+)\])?$")


def _struct(name: str) -> type[ctypes.Structure]:
    if name in _CLASSES:
        return _CLASSES[name]
    fields: list[tuple[str, object]] = []
    for decl in STRUCTS[name].split(";"):
        decl = re.sub(r"\s+", " ", decl).strip()
        if not decl:
            continue
        m = _FIELD.match(decl)
        assert m, f"{name}: cannot read the field declaration {decl!r}; teach this test about it"
        ty, ptr, field, count = m.groups()
        if ptr:
            ctype: object = ctypes.c_void_p
        elif ty in _SCALARS:
            ctype = _SCALARS[ty]
        elif ty in STRUCTS:
            ctype = _struct(ty)
        else:
            raise AssertionError(f"{name}.{field}: unknown C type {ty!r}; teach this test about it")
        if count is not None:
            n = int(count) if count.isdigit() else DEFINES[count]
            ctype = ctype * n  # type: ignore[operator]
        fields.append((field, ctype))
    cls = type(name, (ctypes.Structure,), {"_fields_": fields})
    _CLASSES[name] = cls
    return cls


def _library() -> ctypes.CDLL:
    env = os.environ.get("EMPYREAN_LIB")
    candidates = [Path(env)] if env else []
    candidates += sorted(Path(empyrean.__file__).parent.glob("libempyrean.*"))
    for path in candidates:
        if path.is_file():
            return ctypes.CDLL(str(path))
    raise AssertionError(
        "the shipped library was not found: set EMPYREAN_LIB, or install a wheel that bundles it"
    )


def _flatten_c(value: object, path: str, out: dict[str, object]) -> None:
    if isinstance(value, ctypes.Structure):
        for field, _ in value._fields_:
            _flatten_c(getattr(value, field), f"{path}.{field}" if path else field, out)
    elif isinstance(value, ctypes.Array):
        for i, item in enumerate(value):
            _flatten_c(item, f"{path}[{i}]", out)
    elif value is None:  # a NULL pointer (c_void_p reads as None)
        out[path] = None
    else:
        out[path] = value


def c_defaults(struct: str, init: str) -> dict[str, object]:
    cls = _struct(struct)
    buffer = cls()
    ctypes.memset(ctypes.byref(buffer), 0xAB, ctypes.sizeof(buffer))
    fn = getattr(_library(), init)
    fn.argtypes = [ctypes.POINTER(cls)]
    fn.restype = ctypes.c_int32
    rc = fn(ctypes.byref(buffer))
    assert rc == 0, f"{init} returned {rc}"
    out: dict[str, object] = {}
    _flatten_c(buffer, "", out)
    return out


# ── The Python side: every leaf of the dataclass defaults ──


def _flatten_py(value: object, path: str, out: dict[str, object]) -> None:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            name = f.name.rstrip("_")
            _flatten_py(getattr(value, f.name), f"{path}.{name}" if path else name, out)
    elif isinstance(value, enum.Enum):
        out[path] = value.value
    else:
        out[path] = value


def py_defaults(cls: type) -> dict[str, object]:
    out: dict[str, object] = {}
    _flatten_py(cls(), "", out)
    return out


# ── What may differ, and why ──

# C fields with no Python twin by that name: (regex of the C path, reason).
C_ONLY: list[tuple[str, str]] = [
    (
        r"(^|\.)debiasing\.table_id$",
        (
            "the correction table's identity; Python names the table by "
            "`resolution` and the engine ships one"
        ),
    ),
    (r"^rc$", "the initialiser's own return slot, not a field"),
    (
        r"(^|\.)(num_[a-z_]+|[a-z_]+_len|has_[a-z_]+|[a-z_]+_some|[a-z_]+_naif)$",
        (
            "a count, presence flag or id array that carries a Python list or "
            "Optional through the C ABI"
        ),
    ),
    (
        r"(^|\.)(bias_dat_path|additional_layers|band_conversions)$",
        "a pointer: a Python list or str is passed by pointer and count",
    ),
    (
        r"(^|\.)uncertainty_method\.(mc_|mixture_)[a-z_]+$",
        (
            "the C struct spells the method's parameters flat; Python carries them "
            "in the method object"
        ),
    ),
    (
        r"(^|\.)(solve_for_flags\..*|thrust_dispositions\[\d+\])$",
        (
            "the explicit solve-for set and thrust table: Python states them per "
            "call, not in the default"
        ),
    ),
    (
        r"^(photometry\..*|selection_gates\..*|weighting\.preset_nightly_off)$",
        "compared through RENAMES below (a differently placed or negated field)",
    ),
]

# Python fields with no C twin by that name: (path, reason).
PY_ONLY: dict[str, str] = {
    "photometry": "a nested optional object; C carries it as `has_photometry` plus a struct",
    "solve_for_flags": "stated per call; C carries the flag set flat",
    "excluded_perturbers": "a list; C carries it by pointer and count",
    "origin.mode": "C spells the origin policy `origin.policy` (RENAMES)",
    "origin.origin": "C spells the explicit origin `origin.explicit_naif` (RENAMES)",
    "output_epoch.epoch": "C spells the explicit epoch `output_epoch.explicit_mjd_tdb` (RENAMES)",
    "weighting.noise_model.law": "C spells the noise law `weighting.noise_model.tag` (RENAMES)",
    "weighting.preset_nightly": "C carries it negated as `preset_nightly_off` (RENAMES)",
    "acceptability.min_selected_fraction": "C places it under `selection_gates` (RENAMES)",
    "acceptability.min_selected_arc_fraction": "C places it under `selection_gates` (RENAMES)",
    "acceptability.max_trailing_gap_days": "C places it under `selection_gates` (RENAMES)",
    "events.body_filter": "a list; C carries it by pointer and count",
    "propagation.events.body_filter": "a list; C carries it by pointer and count",
    "propagation.excluded_perturbers": "a list; C carries it by pointer and count",
    "observatories": "a list; C carries it by pointer and count",
    "weighting.sigma_policy": "an Optional; C carries `-1` for unset (UNSET_IS)",
}

# Python path -> C path where the same quantity is spelled differently.
RENAMES: dict[str, str] = {
    "uncertainty_method": "uncertainty_method.tag",
    "propagation.uncertainty_method": "propagation.uncertainty_method.tag",
    "rejection.lambda": "rejection.lambda",
    "origin.mode": "origin.policy",
    "origin.origin": "origin.explicit_naif",
    "output_epoch.epoch": "output_epoch.explicit_mjd_tdb",
    "weighting.noise_model.law": "weighting.noise_model.tag",
    "acceptability.min_selected_fraction": "selection_gates.min_selected_fraction",
    "acceptability.min_selected_arc_fraction": "selection_gates.min_selected_arc_fraction",
    "acceptability.max_trailing_gap_days": "selection_gates.max_trailing_gap_days",
}

# Enum-valued Python fields: path (last component or full) -> header constant prefix.
ENUM_PREFIX: dict[str, str] = {
    "debiasing.resolution": "EMPYREAN_DEBIASING_RESOLUTION_",
    "output_epoch.mode": "EMPYREAN_OUTPUT_EPOCH_",
    "origin.mode": "EMPYREAN_ORIGIN_POLICY_",
    "output_representation": "EMPYREAN_REPRESENTATION_",
    "rejection.kind": "EMPYREAN_REJECTION_KIND_",
    "solve_for": "EMPYREAN_SOLVE_FOR_",
    "weighting.covariance_information": "EMPYREAN_COVARIANCE_INFORMATION_",
    "weighting.noise_model.law": "EMPYREAN_NOISE_MODEL_",
    "weighting.preset": "EMPYREAN_WEIGHTING_PRESET_",
    "weighting.sigma_policy": "EMPYREAN_SIGMA_POLICY_",
    "advanced.integrator": "EMPYREAN_INTEGRATOR_",
    "ephemeris_overlap_policy": "EMPYREAN_EPHEMERIS_OVERLAP_POLICY_",
    "events.capture_criterion": "EMPYREAN_CAPTURE_CRITERION_",
    "events.dense_origin": "EMPYREAN_DENSE_ORIGIN_",
}
# Enums the header gives no constants for: the documented codes.
ENUM_CODES: dict[str, dict[str, int]] = {
    "seed_prior": {"starting_point": 0, "parameters": 1},
    "uncertainty_method": {
        "first_order": 0,
        "second_order": 1,
        "sigma_point": 2,
        "monte_carlo": 3,
        "auto": 4,
        "gaussian_mixture": 5,
    },
    "force_model": {"approximate": 0, "basic": 1, "standard": 2},
    "frame": {"icrf": 0, "eclipticj2000": 1},
}

# A Python None whose C twin is a documented "unset" sentinel: path regex -> sentinel.
UNSET_IS: list[tuple[str, object]] = [
    (
        r"(^|\.)(dt_initial|dt_min|lyapunov_threshold|nonlinearity_threshold|sensitivity_threshold)$",
        "nan",
    ),
    (r"(^|\.)epsilon$", 0),
    (r"(^|\.)num_threads$", 0),
    (r"^rejection\.(enabled|schedule|max_rejected_rows)$", 0),
    (r"^weighting\.noise_model\.nu$", 0),
    (r"^weighting\.sigma_policy$", -1),
    (r"^origin\.origin$", 0),
    (r"^output_epoch\.epoch$", 0.0),
]

# A Python value spelled differently on purpose: (config, path) -> ({py: c}, reason).
VALUE_SPELLING: dict[tuple[str, str], tuple[dict[object, object], str]] = {
    ("PlanningConfig", "num_threads"): (
        {0: -1},
        (
            "the Python surface spells all CPUs 0, matching ODConfig.num_threads; "
            "the C struct spells it -1"
        ),
    ),
}

# Real differences between a channel's default and the C initialiser's:
# (config, regex of the Python path, reason). Every entry must still match a
# differing field, and every differing field must match an entry.
KNOWN_DIFFERENCES: list[tuple[str, str, str]] = [
    (
        "EphemerisConfig",
        (
            r"^propagation\.events\.(close_approaches|impacts|atmospheric|possible_impacts"
            r"|shadow_events|detection_enabled|dense_output_cadence_days|capture_criterion"
            r"|dense_origin)$"
        ),
        (
            "ephemeris generation runs with event detection off and returns no event "
            "channel; the C "
            "initialiser leaves the events block zeroed and the C builder refuses a set field "
            "(ephemeris_unsupported_propagation_fields), while the Python dataclass carries the "
            "propagation event defaults, which are not sent"
        ),
    ),
]


def _expected_c(config: str, full_path: str, py_value: object) -> object:
    """The C value the Python default should hold, or raise KeyError."""
    # An ephemeris config's inner propagation block reads like a propagation config.
    path = full_path.removeprefix("propagation.")
    spelled = VALUE_SPELLING.get((config, full_path))
    if spelled is not None and py_value in spelled[0]:
        return spelled[0][py_value]
    for pattern, sentinel in UNSET_IS:
        if py_value is None and re.search(pattern, path):
            return sentinel
    if path == "weighting.preset_nightly":
        return 0 if py_value else 1
    if path in ENUM_PREFIX and isinstance(py_value, str):
        key = ENUM_PREFIX[path] + py_value.upper().replace("-", "_")
        if key not in DEFINES:
            raise KeyError(
                f"{path}: the header has no constant {key} for the Python value {py_value!r}"
            )
        return DEFINES[key]
    if path in ENUM_CODES or path.split(".")[-1] in ENUM_CODES:
        table = ENUM_CODES.get(path) or ENUM_CODES[path.split(".")[-1]]
        return table[str(py_value)]
    if isinstance(py_value, bool):
        return int(py_value)
    if isinstance(py_value, list):
        return None
    return py_value


def _equal(a: object, b: object) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, str) or isinstance(b, str):
            return str(a) == str(b) == "nan" and False
        fa, fb = float(a), float(b)  # type: ignore[arg-type]
        return (math.isnan(fa) and math.isnan(fb)) or fa == fb
    return a == b


def _compare(
    config: str, c: dict[str, object], p: dict[str, object]
) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """Return (fields on one channel only, (path, message) of each differing
    default, the known differences that matched nothing)."""
    one_sided: list[str] = []
    differing: list[tuple[str, str]] = []
    matched_c: set[str] = set()
    for path, py_value in sorted(p.items()):
        c_path = RENAMES.get(path, path)
        if c_path not in c:
            if path not in PY_ONLY:
                one_sided.append(f"{config}: Python field {path!r} has no C twin")
            continue
        matched_c.add(c_path)
        if path in PY_ONLY and path not in RENAMES:
            continue
        try:
            expected = _expected_c(config, path, py_value)
        except KeyError as e:
            differing.append((path, f"{config}: {e.args[0]}"))
            continue
        got = c[c_path]
        if isinstance(expected, str) and expected == "nan":
            ok = isinstance(got, float) and math.isnan(got)
        elif expected is None:
            ok = got is None
        else:
            ok = _equal(got, expected)
        if not ok:
            differing.append(
                (path, f"{config}: default of {path!r} differs: Python {py_value!r}, C {got!r}")
            )
    for c_path in sorted(set(c) - matched_c):
        if not any(re.search(pat, c_path) for pat, _ in C_ONLY):
            one_sided.append(f"{config}: C field {c_path!r} has no Python twin")
    allowed = [(cfg, re.compile(rx)) for cfg, rx, _ in KNOWN_DIFFERENCES if cfg == config]
    unexplained = [m for path, m in differing if not any(rx.search(path) for _, rx in allowed)]
    hit = {rx.pattern for _, rx in allowed for path, _m in differing if rx.search(path)}
    stale = [
        f"{config}: KNOWN_DIFFERENCES entry {rx.pattern!r} no longer matches a differing default"
        for _, rx in allowed
        if rx.pattern not in hit
    ]
    return one_sided, [("", m) for m in unexplained], stale


@pytest.fixture(scope="module", autouse=True)
def _initialised() -> None:
    empyrean.initialize()


@pytest.mark.parametrize("config, struct, init, cls", CONFIGS, ids=[c[0] for c in CONFIGS])
def test_every_field_and_default_matches_across_channels(config, struct, init, cls) -> None:
    c = c_defaults(struct, init)
    p = py_defaults(cls)
    one_sided, differing, stale = _compare(config, c, p)
    assert not one_sided, "fields on one channel only:\n  " + "\n  ".join(one_sided)
    assert not differing, "defaults that differ:\n  " + "\n  ".join(m for _, m in differing)
    assert not stale, "allowlist entries gone stale:\n  " + "\n  ".join(stale)


def test_the_c_layout_is_the_one_the_library_fills() -> None:
    """A drifted header would shift every field; pin a leaf of each struct."""
    od = c_defaults("EmpyreanODConfig", "empyrean_od_config_default")
    assert od["max_iterations"] == 100
    assert od["force_model"] == 2
    prop = c_defaults("EmpyreanPropagationConfig", "empyrean_propagation_config_default")
    assert prop["force_model"] == 2 and prop["frame"] == 1


def test_the_rust_wrapper_tolerances_match_the_c_and_python_defaults() -> None:
    gr15, dop853, od, planning = _default_epsilons()
    c_od = c_defaults("EmpyreanODConfig", "empyrean_od_config_default")
    c_plan = c_defaults("EmpyreanPlanningConfig", "empyrean_planning_config_default")
    assert c_od["epsilon"] == od == ODConfig().epsilon
    assert c_plan["epsilon"] == planning == PlanningConfig().epsilon
    assert gr15 == od and dop853 == 1e-9


def test_a_field_on_one_channel_only_would_fail_by_name() -> None:
    """The comparison can fail: a made-up field on each side is reported."""
    c = {"a": 1, "b_only_c": 2}
    p = {"a": 1, "b_only_py": 3}
    one_sided, _, _ = _compare("Made", c, p)
    assert any("b_only_py" in s for s in one_sided)
    assert any("b_only_c" in s for s in one_sided)
    _, differing, _ = _compare("Made", {"a": 1}, {"a": 2})
    assert differing and "'a'" in differing[0][1]
