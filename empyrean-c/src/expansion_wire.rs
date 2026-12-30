//! A row's expansion index in the distribution's own file formats.
//!
//! The JSON orbit row, the orbit record (parquet and CSV) and the CSV columns
//! appended beside the engine's own rows carry a joint's expansion index in the
//! same five columns the engine's parquet carries, with the same meaning:
//! `cov_nonlin_kind`, `cov_nonlin_a`, `cov_nonlin_b`, `cov_expansion_verdict`
//! and `cov_expansion_bound`. A row that carries no index leaves all five
//! empty; that is the not-applicable verdict, and it is distinct from every
//! named reason.
//!
//! The codes are the engine's: a state row's assessed verdict is 0 (both blocks
//! within the bound), 1 (position beyond), 2 (velocity beyond) or 3 (both
//! beyond), read against the stored bound; 4 is "no curvature propagated", 5
//! "curvature not retained", 6 "assessment failed", and 7 names the linear
//! block that is not positive definite in the two block flags.

use serde::{Deserialize, Serialize};

use empyrean_core::propagation::{
    EXPANSION_VALIDITY_BOUND, ExpansionIndex, ExpansionValidity, Nonlinearity,
};

#[cfg(test)]
use crate::joint::EMPYREAN_NONLINEARITY_KIND_STATE_EXPANSION_WHITENED;
use crate::joint::{EmpyreanExpansionIndex, expansion_index_to_c};

/// The engine's `cov_nonlin_kind` code of the whitened state index.
const STATE_EXPANSION_WHITENED_KIND: u8 = 4;

/// The five columns of one row's expansion index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct IndexColumns {
    #[serde(
        rename = "cov_nonlin_kind",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub kind: Option<u8>,
    #[serde(
        rename = "cov_nonlin_a",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub a: Option<f64>,
    #[serde(
        rename = "cov_nonlin_b",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub b: Option<f64>,
    #[serde(
        rename = "cov_expansion_verdict",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub verdict: Option<u8>,
    #[serde(
        rename = "cov_expansion_bound",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub bound: Option<f64>,
}

impl IndexColumns {
    /// The columns of a joint's index, or the by-name refusal of one a state
    /// row cannot carry.
    pub(crate) fn encode(index: &EmpyreanExpansionIndex) -> Result<Self, String> {
        let engine = crate::joint::c_to_expansion_index(index).map_err(|e| e.to_string())?;
        let Some(engine) = engine else {
            return Ok(Self::default());
        };
        let reason = |code: u8| Self {
            verdict: Some(code),
            ..Self::default()
        };
        Ok(match engine {
            ExpansionIndex::Formed(
                n @ Nonlinearity::StateExpansionWhitened { position, velocity },
            ) => {
                let validity = ExpansionValidity::Assessed {
                    index: n,
                    bound: EXPANSION_VALIDITY_BOUND,
                };
                Self {
                    kind: Some(STATE_EXPANSION_WHITENED_KIND),
                    a: Some(position),
                    b: Some(velocity),
                    verdict: Some(validity.wire_discriminant()),
                    bound: Some(EXPANSION_VALIDITY_BOUND),
                }
            }
            ExpansionIndex::Formed(other) => {
                return Err(format!(
                    "an orbit row carries a state index, but this joint's index is {other:?}"
                ));
            }
            ExpansionIndex::NoCurvaturePropagated => reason(4),
            ExpansionIndex::CurvatureNotRetained => reason(5),
            ExpansionIndex::AssessmentFailed => reason(6),
            ExpansionIndex::LinearBlockNotPositiveDefinite { position, velocity } => Self {
                kind: Some(STATE_EXPANSION_WHITENED_KIND),
                a: Some(f64::from(u8::from(position))),
                b: Some(f64::from(u8::from(velocity))),
                verdict: Some(7),
                bound: None,
            },
        })
    }

    /// Whether any of the five columns is present.
    pub(crate) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The joint's index these columns state, every disagreement refused by
    /// name; no column at all is the not-applicable verdict.
    pub(crate) fn decode(&self) -> Result<EmpyreanExpansionIndex, String> {
        let bad = |why: &str| {
            format!(
                "the orbit row's expansion index is inconsistent (cov_expansion_verdict {:?}): {why}",
                self.verdict
            )
        };
        let Some(code) = self.verdict else {
            if self.is_empty() {
                return Ok(EmpyreanExpansionIndex::NOT_APPLICABLE);
            }
            return Err(bad("an index value or bound is present without a verdict"));
        };
        let engine = match code {
            0..=3 => {
                let (
                    Some(STATE_EXPANSION_WHITENED_KIND),
                    Some(position),
                    Some(velocity),
                    Some(bound),
                ) = (self.kind, self.a, self.b, self.bound)
                else {
                    return Err(bad(
                        "an assessed verdict needs the whitened state kind, both block values and the bound",
                    ));
                };
                if bound.to_bits() != EXPANSION_VALIDITY_BOUND.to_bits() {
                    return Err(format!(
                        "the orbit row's expansion index was judged against the bound {bound}, \
                         not this build's {EXPANSION_VALIDITY_BOUND}"
                    ));
                }
                if position.is_nan() || velocity.is_nan() || position < 0.0 || velocity < 0.0 {
                    return Err(bad("a block value is not a non-negative number"));
                }
                let index = Nonlinearity::StateExpansionWhitened { position, velocity };
                let recomputed = ExpansionValidity::Assessed {
                    index,
                    bound: EXPANSION_VALIDITY_BOUND,
                }
                .wire_discriminant();
                if recomputed != code {
                    return Err(bad(&format!(
                        "the stored values ({position}, {velocity}) against the bound read as \
                         verdict {recomputed}"
                    )));
                }
                ExpansionIndex::Formed(index)
            }
            4..=6 => {
                if self.kind.is_some()
                    || self.a.is_some()
                    || self.b.is_some()
                    || self.bound.is_some()
                {
                    return Err(bad("an unassessed verdict carries no value and no bound"));
                }
                match code {
                    4 => ExpansionIndex::NoCurvaturePropagated,
                    5 => ExpansionIndex::CurvatureNotRetained,
                    _ => ExpansionIndex::AssessmentFailed,
                }
            }
            7 => {
                if self.bound.is_some() {
                    return Err(bad("a verdict-7 row carries no bound"));
                }
                let flag = |x: Option<f64>| match x {
                    Some(1.0) => Some(true),
                    Some(0.0) => Some(false),
                    _ => None,
                };
                match (self.kind, flag(self.a), flag(self.b)) {
                    (Some(STATE_EXPANSION_WHITENED_KIND), Some(position), Some(velocity))
                        if position || velocity =>
                    {
                        ExpansionIndex::LinearBlockNotPositiveDefinite { position, velocity }
                    }
                    _ => {
                        return Err(bad(
                            "a verdict-7 row names its failed blocks with 1 and the others with 0, \
                             at least one failed",
                        ));
                    }
                }
            }
            other => {
                return Err(format!(
                    "the orbit row's cov_expansion_verdict {other} is not a verdict this build knows"
                ));
            }
        };
        Ok(expansion_index_to_c(&engine))
    }
}

/// A row's expansion index by name, the way the Python `ExpansionIndex` states
/// it: the verdict (`"formed"` or the reason), the kind when formed, and the
/// one or two values. Every field is absent where the row carries no index.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct IndexNames {
    pub verdict: Option<String>,
    pub kind: Option<String>,
    pub first: Option<f64>,
    pub second: Option<f64>,
}

impl IndexNames {
    pub(crate) fn of(i: &EmpyreanExpansionIndex) -> Self {
        use crate::joint::*;
        let reason = |name: &str| Self {
            verdict: Some(name.to_string()),
            ..Self::default()
        };
        match i.verdict {
            EMPYREAN_EXPANSION_INDEX_NOT_APPLICABLE => Self::default(),
            EMPYREAN_EXPANSION_INDEX_FORMED => Self {
                verdict: Some("formed".to_string()),
                kind: Some(
                    match i.kind {
                        EMPYREAN_NONLINEARITY_KIND_STATE_EXPANSION_WHITENED => {
                            "state_expansion_whitened"
                        }
                        EMPYREAN_NONLINEARITY_KIND_TARGET_PLANE_CURVATURE => {
                            "target_plane_curvature"
                        }
                        EMPYREAN_NONLINEARITY_KIND_SKY_CURVATURE => "sky_curvature",
                        EMPYREAN_NONLINEARITY_KIND_DELAY_DOPPLER_CURVATURE => {
                            "delay_doppler_curvature"
                        }
                        EMPYREAN_NONLINEARITY_KIND_PERIAPSIS_DISTANCE_CURVATURE => {
                            "periapsis_distance_curvature"
                        }
                        EMPYREAN_NONLINEARITY_KIND_TARGET_PLANE_ENTROPY_GAIN => {
                            "target_plane_entropy_gain"
                        }
                        EMPYREAN_NONLINEARITY_KIND_TARGET_PLANE_CURVATURE_SUMMED => {
                            "target_plane_curvature_summed"
                        }
                        EMPYREAN_NONLINEARITY_KIND_POSITION_TRACE_GROWTH => "position_trace_growth",
                        EMPYREAN_NONLINEARITY_KIND_EVENT_TIME_EXPANSION => "event_time_expansion",
                        _ => "unknown",
                    }
                    .to_string(),
                ),
                first: Some(i.first),
                second: (!i.second.is_nan()).then_some(i.second),
            },
            EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED => reason("no_curvature_propagated"),
            EMPYREAN_EXPANSION_INDEX_CURVATURE_NOT_RETAINED => reason("curvature_not_retained"),
            EMPYREAN_EXPANSION_INDEX_ASSESSMENT_FAILED => reason("assessment_failed"),
            EMPYREAN_EXPANSION_INDEX_POSITION_BLOCK_NOT_POSITIVE_DEFINITE => {
                reason("position_block_not_positive_definite")
            }
            EMPYREAN_EXPANSION_INDEX_VELOCITY_BLOCK_NOT_POSITIVE_DEFINITE => {
                reason("velocity_block_not_positive_definite")
            }
            EMPYREAN_EXPANSION_INDEX_BOTH_BLOCKS_NOT_POSITIVE_DEFINITE => {
                reason("both_blocks_not_positive_definite")
            }
            _ => reason("unknown"),
        }
    }
}

/// The whitened state kind as the C value, for tests.
#[cfg(test)]
pub(crate) const C_WHITENED: i32 = EMPYREAN_NONLINEARITY_KIND_STATE_EXPANSION_WHITENED;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::{
        EMPYREAN_EXPANSION_INDEX_ASSESSMENT_FAILED,
        EMPYREAN_EXPANSION_INDEX_BOTH_BLOCKS_NOT_POSITIVE_DEFINITE,
        EMPYREAN_EXPANSION_INDEX_CURVATURE_NOT_RETAINED, EMPYREAN_EXPANSION_INDEX_FORMED,
        EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED,
        EMPYREAN_EXPANSION_INDEX_POSITION_BLOCK_NOT_POSITIVE_DEFINITE,
        EMPYREAN_EXPANSION_INDEX_VELOCITY_BLOCK_NOT_POSITIVE_DEFINITE,
    };

    fn same(a: &EmpyreanExpansionIndex, b: &EmpyreanExpansionIndex) -> bool {
        a.verdict == b.verdict
            && a.kind == b.kind
            && a.first.to_bits() == b.first.to_bits()
            && a.second.to_bits() == b.second.to_bits()
    }

    fn formed(first: f64, second: f64) -> EmpyreanExpansionIndex {
        EmpyreanExpansionIndex {
            verdict: EMPYREAN_EXPANSION_INDEX_FORMED,
            kind: C_WHITENED,
            first,
            second,
        }
    }

    fn reason(verdict: i32) -> EmpyreanExpansionIndex {
        EmpyreanExpansionIndex {
            verdict,
            kind: 0,
            first: f64::NAN,
            second: f64::NAN,
        }
    }

    /// Every index a state row can carry round-trips through its columns,
    /// and the engine's own verdict codes are the ones written.
    #[test]
    fn every_state_index_round_trips_with_the_engines_codes() {
        let cases = [
            (EmpyreanExpansionIndex::NOT_APPLICABLE, None),
            (formed(0.0, 0.0), Some(0)),
            (formed(5.33, 0.3), Some(1)),
            (formed(0.3, 5.33), Some(2)),
            (formed(5.33, 2.0), Some(3)),
            (formed(f64::INFINITY, 0.0), Some(1)),
            (
                reason(EMPYREAN_EXPANSION_INDEX_NO_CURVATURE_PROPAGATED),
                Some(4),
            ),
            (
                reason(EMPYREAN_EXPANSION_INDEX_CURVATURE_NOT_RETAINED),
                Some(5),
            ),
            (reason(EMPYREAN_EXPANSION_INDEX_ASSESSMENT_FAILED), Some(6)),
            (
                reason(EMPYREAN_EXPANSION_INDEX_POSITION_BLOCK_NOT_POSITIVE_DEFINITE),
                Some(7),
            ),
            (
                reason(EMPYREAN_EXPANSION_INDEX_VELOCITY_BLOCK_NOT_POSITIVE_DEFINITE),
                Some(7),
            ),
            (
                reason(EMPYREAN_EXPANSION_INDEX_BOTH_BLOCKS_NOT_POSITIVE_DEFINITE),
                Some(7),
            ),
        ];
        for (index, code) in cases {
            let cols = IndexColumns::encode(&index).expect("encodes");
            assert_eq!(cols.verdict, code, "{index:?}");
            let back = cols.decode().expect("decodes");
            assert!(same(&back, &index), "{index:?} came back {back:?}");
        }
    }

    /// A row without an index is empty in all five columns, never a zero index.
    #[test]
    fn no_index_is_five_empty_columns() {
        let cols = IndexColumns::encode(&EmpyreanExpansionIndex::NOT_APPLICABLE).unwrap();
        assert!(cols.is_empty());
    }

    /// A stored verdict that contradicts its values, a foreign bound and a
    /// value without a verdict are refused by name.
    #[test]
    fn contradictory_columns_are_refused() {
        let mut c = IndexColumns::encode(&formed(5.33, 0.3)).unwrap();
        c.verdict = Some(0);
        assert!(c.decode().unwrap_err().contains("read as verdict 1"));
        let mut c = IndexColumns::encode(&formed(0.1, 0.1)).unwrap();
        c.bound = Some(2.0);
        assert!(c.decode().unwrap_err().contains("bound"));
        let c = IndexColumns {
            a: Some(1.0),
            ..IndexColumns::default()
        };
        assert!(c.decode().unwrap_err().contains("without a verdict"));
        let c = IndexColumns {
            verdict: Some(99),
            ..IndexColumns::default()
        };
        assert!(c.decode().unwrap_err().contains("99"));
    }
}
