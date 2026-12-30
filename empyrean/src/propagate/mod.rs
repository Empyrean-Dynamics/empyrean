//! Orbit propagation and event detection.
//!
//! [`Context::propagate`] takes a batch of [`Orbit`]
//! values and a list of target epochs (MJD TDB) and returns a
//! [`PropagationResult`] carrying propagated states, detected events
//! (close approaches, periapses, SOI crossings, occultations, eclipses,
//! atmospheric entries, …), and, when the configured
//! [`UncertaintyMethod`] populates them, STMs and STTs on each state.
//!
//! # Example: multi-epoch propagation with events
//!
//! ```no_run
//! use empyrean::{Context, EventConfig, Origin, PropagationConfig};
//!
//! let ctx = Context::from_data_dir(None)?;
//! let batch = empyrean::query_sbdb(&["99942"], None)?;
//!
//! // Apophis through the 2029 flyby. EventConfig defaults monitor
//! // every body; restrict to Earth + Moon for a focused readout.
//! let mut cfg = PropagationConfig::default();
//! cfg.events = EventConfig {
//!     body_filter: vec![Origin::EARTH, Origin::MOON],
//!     ..EventConfig::default()
//! };
//!
//! let epochs: Vec<empyrean::Epoch> = (60500..=63500)
//!     .step_by(180)
//!     .map(|d| empyrean::Epoch::from_mjd_tdb(d as f64))
//!     .collect();
//! let result = ctx.propagate(&batch.orbits, &epochs, &cfg)?;
//!
//! for e in result.events.iter().filter(|e| e.event_type == "close_approach_start") {
//!     println!("CA @ MJD {:.2}, distance {:.0} km", e.epoch.mjd_tdb()?, e.distance_km);
//! }
//! # Ok::<(), empyrean::Error>(())
//! ```
//!
//! # Choosing an uncertainty method
//!
//! See [`UncertaintyMethod`]. The default is
//! [`UncertaintyMethod::FirstOrder`] (linear covariance via STM,
//! adequate for the bulk of NEO work). [`UncertaintyMethod::Auto`]
//! chooses per row and climbs a row whose expansion cannot be trusted to
//! Monte Carlo, which can take hundreds or thousands of times longer; a
//! named method keeps the cost fixed. Use
//! [`UncertaintyMethod::SecondOrder`] near a planetary close approach
//! (for the second-order impact-probability correction);
//! [`UncertaintyMethod::SigmaPoint`] /
//! [`UncertaintyMethod::MonteCarlo`] when you need tail probabilities
//! or want to exercise the full distribution.
//!
//! # Reading back the mixture
//!
//! Under [`UncertaintyMethod::Mixture`] (and inside
//! [`UncertaintyMethod::Auto`]'s
//! close-approach windows) the engine splits the input Gaussian and
//! retains the resulting components at every close approach where the
//! splitter actually fired. Those components come back on
//! [`PropagationResult::mixtures`], one [`MixtureChain`] per input
//! orbit, and per-epoch via
//! [`PropagationResult::mixture_at`]. They are the mixture itself, not
//! its moment collapse: a consumer can evaluate
//! \\(\\sum_k w_k \\, \\mathcal{N}(x \\mid \\mu_k, \\Sigma_k)\\)
//! directly at the CA epoch. See [`MixtureChain`] for the four limits
//! on what is retained.
//!
//! Note the module path: [`MixtureComponent`] here is the basis-tagged
//! read-back component, distinct from the crate-root
//! [`crate::MixtureComponent`], which is the
//! [`split_gaussian`](crate::split_gaussian) primitive at \\(t_0\\).
//!
//! # Composing STMs between non-initial epochs
//!
//! [`PropagatedState::stm`] is the cumulative state-transition matrix
//! \\(\\Phi(t_i, t_0)\\) at each output epoch \\(t_i\\), referenced
//! to the orbit's *initial* epoch \\(t_0\\). To get the segment STM
//! between two non-initial epochs, compose:
//!
//! \\[
//!   \\Phi(t_b, t_a) = \\Phi(t_b, t_0)\\, \\Phi(t_a, t_0)^{-1}
//! \\]

mod config;
mod result;

pub use config::{
    AdvancedIntegratorConfig, CaptureCriterion, DOP853_DEFAULT_EPSILON, DenseOrigin,
    DiagnosticsConfig, EphemerisOverlapPolicy, EventConfig, ForceModelTier, GR15_DEFAULT_EPSILON,
    IntegratorChoice, OriginSwitchingConfig, PropagationConfig, UncertaintyMethod,
};
pub use result::{
    ComponentStatus, ContactKind, ContactSurface, CovarianceKind, EncounterPoint,
    EpisodeProbabilityStatus, Event, ExpansionValidityKind, MixtureChain, MixtureComponent,
    MixtureTally, OrbitOutcome, PropagatedState, PropagationResult, SampleMethod, TaggedCovariance,
    UnattributedContactReason,
};

// Internal types other modules in this crate reach for via the
// `crate::propagate::` path, re-exported here so the move into
// submodules does not break callers (ephemeris, od, session).
pub(crate) use config::PropConfigKeep;

use std::ffi::CStr;

use crate::context::Context;
use crate::error::{Error, Result};
use crate::orbit::Orbit;

impl Context {
    /// Propagate one or more orbits to a list of target epochs.
    ///
    /// Returns a [`PropagationResult`] containing the propagated states,
    /// the object IDs (matched to the orbits input), and any detected
    /// events (close approach, periapsis, SOI entry, etc.) along each
    /// trajectory.
    ///
    /// # State ordering
    ///
    /// Within each orbit, states come back in **ascending epoch order,
    /// always** (engine guarantee since villeneuve v1.18.0), regardless of
    /// the order the epochs were requested in. Positional pairing against
    /// an ascending, duplicate-free request grid is therefore exact; for
    /// any other request shape, join on
    /// [`PropagatedState::epoch`](crate::propagate::PropagatedState::epoch).
    pub fn propagate(
        &self,
        orbits: &[Orbit],
        epochs: &[crate::Epoch],
        config: &PropagationConfig,
    ) -> Result<PropagationResult> {
        // Hold the per-orbit identifier CStrings alive across the FFI
        // call; `EmpyreanOrbit.orbit_id` / `.object_id` borrow into
        // their backing storage.
        // Refuse an unserviceable pairing before any work starts, so a
        // caller never receives a silently downgraded uncertainty.
        config.validate()?;
        let request = crate::time::request_scale(epochs)?;
        let (ffi_orbits, _orbit_keep) = crate::orbit::orbits_to_ffi(orbits)?;
        let (ffi_config, _config_keep) = config.to_ffi_with();
        let epochs_mjd_tdb: Vec<f64> = epochs
            .iter()
            .map(|e| e.mjd_tdb())
            .collect::<Result<Vec<_>>>()?;
        let mut ffi_result = empyrean_sys::EmpyreanPropagationResult {
            states: std::ptr::null_mut(),
            num_states: 0,
            object_ids: std::ptr::null_mut(),
            events: std::ptr::null_mut(),
            num_events: 0,
            mixtures: std::ptr::null_mut(),
            num_mixtures: 0,
            // Opaque retained-result handle, filled by empyrean_propagate
            // and freed by empyrean_propagation_result_free.
            lazy_handle: std::ptr::null_mut(),
            // Per-orbit delivery channel, filled by empyrean_propagate.
            num_orbits: 0,
            outcomes: std::ptr::null_mut(),
            // Typed warnings, filled by empyrean_propagate.
            warnings: std::ptr::null_mut(),
            num_warnings: 0,
            auto_decisions: std::ptr::null_mut(),
            num_auto_decisions: 0,
            auto_row_bases: std::ptr::null_mut(),
            num_auto_row_bases: 0,
            encounters: std::ptr::null_mut(),
            num_encounters: 0,
        };
        let code = unsafe {
            empyrean_sys::empyrean_propagate(
                self.as_raw(),
                ffi_orbits.as_ptr(),
                ffi_orbits.len(),
                epochs_mjd_tdb.as_ptr(),
                epochs_mjd_tdb.len(),
                &ffi_config,
                &mut ffi_result,
            )
        };
        if code != 0 {
            return Err(Error::capture(code));
        }
        marshal_propagation_result(ffi_result, orbits.len(), request)
    }
}

/// Marshal a populated FFI propagation result into the safe
/// [`PropagationResult`], retaining the raw result so the lazy
/// tagged-covariance accessors stay callable (it is freed when the returned
/// value drops).
///
/// Shared by the one-shot [`Context::propagate`] and the pre-built
/// [`BuiltSystem::propagate`](crate::BuiltSystem::propagate) so both produce
/// byte-identical output; the handle only changes *when* the force model is
/// assembled, never the marshaling. `num_orbits` is the INPUT orbit count,
/// used to size the per-orbit mixture-chain padding; the object-id array is
/// sized by the C side at `num_states` (one id per delivered state row,
/// parallel to `states`), not per input orbit.
pub(crate) fn marshal_propagation_result(
    ffi_result: empyrean_sys::EmpyreanPropagationResult,
    num_orbits: usize,
    request: crate::TimeScale,
) -> Result<PropagationResult> {
    // `slice::from_raw_parts` requires a non-null pointer even for
    // length 0, but the C ABI hands back a null pointer for an empty
    // array (e.g. no detected events), so guard each one.
    let mut states: Vec<PropagatedState> = if ffi_result.states.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ffi_result.states, ffi_result.num_states) }
            .iter()
            .map(|s| PropagatedState::from_ffi(s, request))
            .collect::<Result<_>>()?
    };
    // Why each row carries its rung under `Auto`: parallel to `states`, absent
    // (null) when no row came from an `Auto` orbit.
    if !ffi_result.auto_row_bases.is_null() {
        if ffi_result.num_auto_row_bases != states.len() {
            return Err(Error::invalid_input(format!(
                "C ABI returned {} Auto row bases for {} states",
                ffi_result.num_auto_row_bases,
                states.len()
            )));
        }
        for (state, b) in states.iter_mut().zip(unsafe {
            std::slice::from_raw_parts(ffi_result.auto_row_bases, ffi_result.num_auto_row_bases)
        }) {
            state.auto_basis = crate::AutoRowBasis::from_ffi(b, request)?.map(Box::new);
        }
    }
    let auto_decisions: Vec<Option<crate::AutoDecision>> = if ffi_result.auto_decisions.is_null() {
        vec![None; num_orbits]
    } else {
        if ffi_result.num_auto_decisions != num_orbits {
            return Err(Error::invalid_input(format!(
                "C ABI returned {} Auto decisions for {num_orbits} input orbits",
                ffi_result.num_auto_decisions
            )));
        }
        unsafe {
            std::slice::from_raw_parts(ffi_result.auto_decisions, ffi_result.num_auto_decisions)
        }
        .iter()
        .map(|d| crate::AutoDecision::from_ffi(d, request))
        .collect::<Result<_>>()?
    };
    let object_ids = if ffi_result.object_ids.is_null() {
        Vec::new()
    } else {
        // The C side sizes this array at `num_states`: one id per delivered
        // state row, parallel to `states`, NOT at `num_orbits`. Reading
        // `num_orbits` entries runs past the allocation whenever
        // `num_states < num_orbits`, which is exactly a mixed batch (a failed
        // orbit contributes no rows) resolved to a single epoch; the read
        // then dereferences one element of uninitialized/foreign heap as a
        // `*const c_char` and segfaults in release (debug survived by heap
        // luck). Size it by the field the C side allocated, wrote and frees by.
        unsafe { std::slice::from_raw_parts(ffi_result.object_ids, ffi_result.num_states) }
            .iter()
            .map(|&p| {
                if p.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                }
            })
            .collect()
    };
    let events = if ffi_result.events.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ffi_result.events, ffi_result.num_events) }
            .iter()
            .map(|e| Event::from_ffi(e, request))
            .collect::<Result<Vec<_>>>()?
    };

    // The dense points of every encounter: null unless dense output was asked.
    let encounters: Vec<EncounterPoint> = if ffi_result.encounters.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ffi_result.encounters, ffi_result.num_encounters) }
            .iter()
            .map(|p| EncounterPoint::from_ffi(p, request))
            .collect::<Result<_>>()?
    };

    // Per-orbit AGM mixture chains. The C ABI emits one row per input
    // orbit (empty for an orbit whose splitter never fired), EXCEPT
    // when no orbit in the batch produced sensitivity tensors at all, in
    // which case the engine empties the vector wholesale and the C ABI
    // hands back zero rows. Copied eagerly, like the three arrays above:
    // the flat components are owned by the retained `ffi_result` and
    // freed on drop, so a borrow would outlive its storage.
    let mixtures: Vec<MixtureChain> = if ffi_result.mixtures.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ffi_result.mixtures, ffi_result.num_mixtures) }
            .iter()
            .enumerate()
            .map(|(i, c)| unsafe { MixtureChain::from_ffi(c, i, request) })
            .collect::<Result<_>>()?
    };
    // Pad that wholesale-empty case to one EMPTY chain per input orbit,
    // so `mixtures` is positional with the input batch for EVERY method
    // and every batch, which is what the field documents and what a
    // `zip` against the input orbits silently gets wrong otherwise (zero
    // iterations reads as "every orbit processed"). An empty chain is
    // not a fabrication: empty components is exactly how "this orbit
    // split nothing" is spelled everywhere else in this array. A padded
    // row carries no `orbit_id`, because the engine emitted no chain to
    // name; join positionally, as the field says. Any other length is a
    // C-ABI contract violation and is named, not padded over.
    let mixtures = match mixtures.len() {
        n if n == num_orbits => mixtures,
        0 => (0..num_orbits).map(|_| MixtureChain::empty()).collect(),
        n => {
            return Err(Error::invalid_input(format!(
                "C ABI returned {n} mixture chains for {num_orbits} input orbits; the \
                 contract is one chain per orbit, or none at all when the run produced no \
                 sensitivity data"
            )));
        }
    };

    // Per-input-orbit delivery outcomes. One entry per input orbit; a failed
    // orbit is carried here rather than ending the batch. Copied eagerly like
    // the arrays above: the owning C strings are freed with the retained
    // `ffi_result` on drop, so a borrow would outlive its storage.
    let outcomes: Vec<OrbitOutcome> = if ffi_result.outcomes.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ffi_result.outcomes, ffi_result.num_orbits) }
            .iter()
            .map(|o| {
                if o.status == empyrean_sys::EMPYREAN_ORBIT_OUTCOME_FAILED {
                    let message = if o.error_message.is_null() {
                        String::new()
                    } else {
                        unsafe { CStr::from_ptr(o.error_message) }
                            .to_string_lossy()
                            .into_owned()
                    };
                    OrbitOutcome::Failed {
                        code: o.error_code,
                        message,
                    }
                } else {
                    OrbitOutcome::Delivered {
                        first_row: o.first_row,
                        num_rows: o.num_rows,
                    }
                }
            })
            .collect()
    };

    // Retain the FFI result (rather than freeing it here) so the lazy
    // tagged-covariance accessors stay callable; it is freed when the
    // returned `PropagationResult` drops. The owned `states` / `object_ids`
    // / `events` / `mixtures` above are independent copies.
    let warnings =
        crate::warnings::read_warnings(ffi_result.warnings, ffi_result.num_warnings, request)?;

    Ok(PropagationResult::new(
        states,
        object_ids,
        events,
        mixtures,
        outcomes,
        warnings,
        auto_decisions,
        encounters,
        ffi_result,
        request,
    ))
}
