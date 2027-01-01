//! C-compatible math utilities.

use std::panic::AssertUnwindSafe;

use std::cell::Cell;

use empyrean_core::uncertainty::{GaussianSplitError, eigenvector_max_6x6, split_gaussian};

use crate::set_last_error;

/// No refusal: the last `empyrean_split_gaussian` call on this thread did not
/// refuse its input.
pub const EMPYREAN_SPLIT_ERROR_NONE: i32 = 0;
/// `k` was zero: a split must produce at least one component.
pub const EMPYREAN_SPLIT_ERROR_INVALID_K: i32 = 1;
/// `k` exceeds the splitting library's widest entry (`max`).
pub const EMPYREAN_SPLIT_ERROR_K_ABOVE_LIBRARY: i32 = 2;
/// The split direction is the zero vector or holds a NaN or infinity.
pub const EMPYREAN_SPLIT_ERROR_INVALID_DIRECTION: i32 = 3;
/// The mean or the covariance holds a NaN or infinity.
pub const EMPYREAN_SPLIT_ERROR_NON_FINITE_INPUT: i32 = 4;
/// The covariance has negative variance along the split direction.
pub const EMPYREAN_SPLIT_ERROR_NEGATIVE_VARIANCE_ALONG_DIRECTION: i32 = 5;
/// The variance along the split direction is too small to deflate by
/// without overflow.
pub const EMPYREAN_SPLIT_ERROR_DEGENERATE_VARIANCE_ALONG_DIRECTION: i32 = 6;

/// The refusal of the most recent `empyrean_split_gaussian` call on this
/// thread, as a code and its two numbers.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmpyreanSplitError {
    /// One of the `EMPYREAN_SPLIT_ERROR_*` codes; `EMPYREAN_SPLIT_ERROR_NONE`
    /// (0) when the call did not refuse.
    pub kind: i32,
    /// The `k` requested, set for `EMPYREAN_SPLIT_ERROR_K_ABOVE_LIBRARY`, else 0.
    pub k: u64,
    /// The widest split the library has, set for
    /// `EMPYREAN_SPLIT_ERROR_K_ABOVE_LIBRARY`, else 0.
    pub max: u64,
}

thread_local! {
    static LAST_SPLIT_ERROR: Cell<EmpyreanSplitError> = const {
        Cell::new(EmpyreanSplitError {
            kind: EMPYREAN_SPLIT_ERROR_NONE,
            k: 0,
            max: 0,
        })
    };
}

/// The typed refusal for a [`GaussianSplitError`]. Exhaustive: a variant the
/// engine grows is a compile break here, not a silent miscode.
fn split_error_to_c(e: GaussianSplitError) -> EmpyreanSplitError {
    let (kind, k, max) = match e {
        GaussianSplitError::InvalidK => (EMPYREAN_SPLIT_ERROR_INVALID_K, 0, 0),
        GaussianSplitError::KAboveLibrary { k, max } => {
            (EMPYREAN_SPLIT_ERROR_K_ABOVE_LIBRARY, k as u64, max as u64)
        }
        GaussianSplitError::InvalidDirection => (EMPYREAN_SPLIT_ERROR_INVALID_DIRECTION, 0, 0),
        GaussianSplitError::NonFiniteInput => (EMPYREAN_SPLIT_ERROR_NON_FINITE_INPUT, 0, 0),
        GaussianSplitError::NegativeVarianceAlongDirection => {
            (EMPYREAN_SPLIT_ERROR_NEGATIVE_VARIANCE_ALONG_DIRECTION, 0, 0)
        }
        GaussianSplitError::DegenerateVarianceAlongDirection => (
            EMPYREAN_SPLIT_ERROR_DEGENERATE_VARIANCE_ALONG_DIRECTION,
            0,
            0,
        ),
    };
    EmpyreanSplitError { kind, k, max }
}

/// The typed refusal of the most recent `empyrean_split_gaussian` call on
/// this thread: its kind, and `k` and `max` for a `k` above the library.
///
/// Cleared at the start of every `empyrean_split_gaussian` call, so a read
/// after a call that succeeded reports `EMPYREAN_SPLIT_ERROR_NONE`. The call
/// itself returns `-1` for a refusal, with the engine's message on
/// `empyrean_last_error()`. Returns 0, or `-1` for a null `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_split_gaussian_error(out: *mut EmpyreanSplitError) -> i32 {
    if out.is_null() {
        set_last_error("null out pointer");
        return -1;
    }
    unsafe { *out = LAST_SPLIT_ERROR.with(Cell::get) };
    0
}

/// Find the dominant eigenvalue and eigenvector of a 6x6 symmetric matrix.
///
/// Returns 0 on success. `eigenvalue_out` receives the eigenvalue,
/// `eigenvector_out` receives the 6-element eigenvector.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_eigenvector_max_6x6(
    matrix: *const [[f64; 6]; 6],
    eigenvalue_out: *mut f64,
    eigenvector_out: *mut [f64; 6],
) -> i32 {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if matrix.is_null() || eigenvalue_out.is_null() || eigenvector_out.is_null() {
            return -1;
        }
        let m = unsafe { &*matrix };
        let (eigenvector, eigenvalue) = eigenvector_max_6x6(m);
        unsafe {
            *eigenvalue_out = eigenvalue;
            *eigenvector_out = eigenvector;
        }
        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_eigenvector_max_6x6");
            -99
        }
    }
}

/// Split a 6D Gaussian into K weighted components along the dominant
/// eigenvector of the covariance.
///
/// `weights_out`, `means_out`, `covariances_out` must point to arrays
/// of size K, K×6, and K×6×6 respectively. Returns 0 on success; `-1` for a
/// null pointer and for a refusal of the input, which
/// `empyrean_split_gaussian_error` names (a `k` of zero or above the library,
/// a non-finite input, a covariance with no usable variance along the split
/// direction).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn empyrean_split_gaussian(
    mean: *const [f64; 6],
    covariance: *const [[f64; 6]; 6],
    k: usize,
    weights_out: *mut f64,
    means_out: *mut [f64; 6],
    covariances_out: *mut [[f64; 6]; 6],
) -> i32 {
    LAST_SPLIT_ERROR.with(|c| c.set(EmpyreanSplitError::default()));
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if mean.is_null()
            || covariance.is_null()
            || weights_out.is_null()
            || means_out.is_null()
            || covariances_out.is_null()
        {
            set_last_error("null pointer argument");
            return -1;
        }

        let m = unsafe { &*mean };
        let c = unsafe { &*covariance };

        // split_gaussian needs a direction vector along which to split
        // the distribution. The dominant covariance eigenvector is the
        // standard choice (preserves the most uncertainty mass per
        // component); match villeneuve's AGM splitter behavior.
        let (direction, _) = eigenvector_max_6x6(c);
        let components = match split_gaussian(m, c, &direction, k) {
            Ok(components) => components,
            Err(e) => {
                set_last_error(&format!("split_gaussian refused its input: {e}"));
                LAST_SPLIT_ERROR.with(|c| c.set(split_error_to_c(e)));
                return -1;
            }
        };

        let weights_slice = unsafe { std::slice::from_raw_parts_mut(weights_out, k) };
        let means_slice = unsafe { std::slice::from_raw_parts_mut(means_out, k) };
        let covs_slice = unsafe { std::slice::from_raw_parts_mut(covariances_out, k) };

        for (i, (w, mean, cov)) in components.into_iter().enumerate() {
            weights_slice[i] = w;
            means_slice[i] = mean;
            covs_slice[i] = cov;
        }

        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => {
            set_last_error("panic in empyrean_split_gaussian");
            -99
        }
    }
}

#[cfg(test)]
mod split_refusal_tests {
    use super::*;

    fn split(mean: [f64; 6], cov: [[f64; 6]; 6], k: usize) -> (i32, EmpyreanSplitError) {
        let mut w = vec![0.0; k.max(1)];
        let mut m = vec![[0.0; 6]; k.max(1)];
        let mut c = vec![[[0.0; 6]; 6]; k.max(1)];
        let rc = unsafe {
            empyrean_split_gaussian(
                &mean,
                &cov,
                k,
                w.as_mut_ptr(),
                m.as_mut_ptr(),
                c.as_mut_ptr(),
            )
        };
        let mut e = EmpyreanSplitError::default();
        assert_eq!(unsafe { empyrean_split_gaussian_error(&mut e) }, 0);
        (rc, e)
    }

    fn eye() -> [[f64; 6]; 6] {
        let mut c = [[0.0; 6]; 6];
        for (i, row) in c.iter_mut().enumerate() {
            row[i] = 1.0 + i as f64;
        }
        c
    }

    /// Each refusal the engine names comes back as its own code with its
    /// numbers, the call returns `-1`, and a call that succeeds clears it.
    #[test]
    fn each_refusal_is_its_own_code() {
        let mean = [0.0; 6];
        assert_eq!(split(mean, eye(), 3).1.kind, EMPYREAN_SPLIT_ERROR_NONE);
        assert_eq!(
            split(mean, eye(), 0),
            (
                -1,
                EmpyreanSplitError {
                    kind: EMPYREAN_SPLIT_ERROR_INVALID_K,
                    k: 0,
                    max: 0
                }
            )
        );
        let (rc, e) = split(mean, eye(), 10_000);
        assert_eq!(
            (rc, e.kind, e.k),
            (-1, EMPYREAN_SPLIT_ERROR_K_ABOVE_LIBRARY, 10_000)
        );
        assert!(
            e.max >= 3 && e.max < 10_000,
            "the library's widest split: {}",
            e.max
        );
        let mut nan = eye();
        nan[0][0] = f64::NAN;
        assert_eq!(
            split(mean, nan, 3).1.kind,
            EMPYREAN_SPLIT_ERROR_NON_FINITE_INPUT
        );
        let mut nan_mean = mean;
        nan_mean[2] = f64::INFINITY;
        assert_eq!(
            split(nan_mean, eye(), 3).1.kind,
            EMPYREAN_SPLIT_ERROR_NON_FINITE_INPUT
        );
        // The split direction is the covariance's own dominant eigenvector, so
        // the three direction and variance refusals are not reachable from a
        // finite input here; the mapping test below pins their codes.
        // And the success afterwards clears the thread's last refusal.
        assert_eq!(split(mean, eye(), 3).1.kind, EMPYREAN_SPLIT_ERROR_NONE);
    }

    /// Every variant maps to its own code, and none to another's.
    #[test]
    fn every_engine_variant_has_a_distinct_code() {
        let all = [
            GaussianSplitError::InvalidK,
            GaussianSplitError::KAboveLibrary { k: 99, max: 7 },
            GaussianSplitError::InvalidDirection,
            GaussianSplitError::NonFiniteInput,
            GaussianSplitError::NegativeVarianceAlongDirection,
            GaussianSplitError::DegenerateVarianceAlongDirection,
        ];
        let kinds: Vec<i32> = all.iter().map(|&e| split_error_to_c(e).kind).collect();
        assert_eq!(kinds, [1, 2, 3, 4, 5, 6]);
        let wide = split_error_to_c(all[1]);
        assert_eq!((wide.k, wide.max), (99, 7));
    }
}
