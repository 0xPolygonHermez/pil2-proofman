//! The rows a constraint holds on, as the starkinfo lists them (`boundaries`, by `boundaryId`): everyRow, then
//! the constraint domains.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use serde::{Deserialize, Serialize};

/// The most offsets (vanishing factors of `V_O`) a domain may have.
pub const MAX_DOMAIN_FACTORS: usize = 32;

/// Rows `o + k*2^cycle_bits` for `o` in `offsets`, or all other rows if `complement`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Domain {
    pub cycle_bits: u32,
    pub offsets: Vec<u32>,
    pub complement: bool,
}

/// Boundary 0 is everyRow; a constraint on another holds on its domain only.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "name")]
pub enum Boundary {
    #[serde(rename = "everyRow")]
    EveryRow,
    #[serde(rename = "domain")]
    Domain(Domain),
}

impl Boundary {
    /// The boundary's `name` in the JSON outputs.
    pub fn name(&self) -> &'static str {
        match self {
            Boundary::EveryRow => "everyRow",
            Boundary::Domain(_) => "domain",
        }
    }

    /// The degree the boundary's `Zi` adds to a root of degree `d` (`Domain::zi_extra_degree`).
    pub fn extra_degree(&self, n_bits: u32, d: u32) -> u32 {
        match self {
            Boundary::EveryRow => 0,
            Boundary::Domain(dom) => u32::from(dom.rows(n_bits) + u64::from(d) <= 1u64 << n_bits),
        }
    }

    /// log2 of the period of the boundary's zerofier over the extended domain.
    pub fn period_bits(&self, n_bits: u32, n_bits_ext: u32) -> u32 {
        match self {
            Boundary::EveryRow => n_bits_ext - n_bits,
            Boundary::Domain(d) => n_bits_ext - n_bits + d.cycle_bits,
        }
    }
}

impl Domain {
    /// Trace rows the domain selects.
    pub fn rows(&self, n_bits: u32) -> u64 {
        let direct = self.offsets.len() as u64 * (1u64 << (n_bits - self.cycle_bits));
        if self.complement {
            (1u64 << n_bits) - direct
        } else {
            direct
        }
    }
}

/// The starkinfo's list: everyRow first, then domains within N with sorted, distinct offsets inside their cycle
/// (a repeated offset squares a factor of `V_O`, and `Zh/V_O` is no longer a polynomial). C++ `validateBoundaries`.
pub fn validate_boundaries(boundaries: &[Boundary], n_bits: u32) -> Result<(), String> {
    if boundaries.first() != Some(&Boundary::EveryRow) {
        return Err(String::from("boundary 0 must be everyRow"));
    }
    for (i, b) in boundaries.iter().enumerate().skip(1) {
        let err = |m: String| Err(format!("boundary {i}: {m}"));
        let Boundary::Domain(d) = b else { return err(String::from("everyRow twice")) };
        if d.cycle_bits > n_bits || n_bits >= 64 {
            return err(format!("cycle 2^{} exceeds N=2^{n_bits}", d.cycle_bits));
        }
        if d.offsets.is_empty() || d.offsets.len() > MAX_DOMAIN_FACTORS {
            return err(format!("{} offsets, not 1 to {MAX_DOMAIN_FACTORS}", d.offsets.len()));
        }
        if d.offsets.iter().any(|&o| u64::from(o) >= 1u64 << d.cycle_bits) {
            return err(String::from("an offset is outside the cycle"));
        }
        if d.offsets.windows(2).any(|w| w[0] >= w[1]) {
            return err(String::from("offsets must be strictly increasing"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn dom(c: u32, o: &[u32], complement: bool) -> Boundary {
        Boundary::Domain(Domain { cycle_bits: c, offsets: o.to_vec(), complement })
    }

    #[test]
    fn serializes_as_the_starkinfo_lists_it_and_refuses_missing_fields() {
        let json = r#"[{"name":"everyRow"},{"name":"domain","cycleBits":4,"offsets":[0,15],"complement":true}]"#;
        let bs: Vec<Boundary> = serde_json::from_str(json).unwrap();
        assert_eq!(bs, vec![Boundary::EveryRow, dom(4, &[0, 15], true)]);
        assert_eq!(serde_json::to_string(&bs).unwrap(), json);
        for bad in [
            r#"{"name":"domain","offsets":[0],"complement":false}"#,
            r#"{"name":"domain","cycleBits":1,"offsets":[0]}"#,
            r#"{"name":"domain","cycleBits":1,"offsets":[0.5],"complement":false}"#,
            r#"{"name":"firstRow"}"#,
        ] {
            assert!(serde_json::from_str::<Boundary>(bad).is_err(), "{bad}");
        }
    }

    /// The messages the C++ gtest `DomainZerofier.ValidateBoundaries` checks.
    #[test]
    fn validation() {
        let e = Boundary::EveryRow;
        let msg = |b: &[Boundary]| validate_boundaries(b, 6).unwrap_err();
        assert_eq!(msg(&[]), "boundary 0 must be everyRow");
        assert_eq!(msg(&[dom(1, &[1], false)]), "boundary 0 must be everyRow");
        assert_eq!(msg(&[e.clone(), e.clone()]), "boundary 1: everyRow twice");
        assert_eq!(msg(&[e.clone(), dom(4, &[3, 3], false)]), "boundary 1: offsets must be strictly increasing");
        assert_eq!(msg(&[e.clone(), dom(4, &[15, 0], false)]), "boundary 1: offsets must be strictly increasing");
        assert_eq!(msg(&[e.clone(), dom(4, &[16], false)]), "boundary 1: an offset is outside the cycle");
        assert_eq!(msg(&[e.clone(), dom(7, &[0], false)]), "boundary 1: cycle 2^7 exceeds N=2^6");
        assert_eq!(msg(&[e.clone(), dom(4, &[], false)]), "boundary 1: 0 offsets, not 1 to 32");
        let many: Vec<u32> = (0..33).collect();
        assert_eq!(msg(&[e.clone(), dom(6, &many, false)]), "boundary 1: 33 offsets, not 1 to 32");
        assert_eq!(validate_boundaries(&[e, dom(4, &[0, 15], false), dom(1, &[1], true)], 6), Ok(()));
    }

    #[test]
    fn degree_rule() {
        let first = dom(8, &[0], false);
        assert_eq!(first.extra_degree(8, 2), 1);
        let not_first = dom(8, &[0], true);
        assert_eq!(not_first.extra_degree(8, 2), 0, "255 rows + 2 > 256");
        assert_eq!(not_first.extra_degree(8, 1), 1);
        assert_eq!(Boundary::EveryRow.extra_degree(8, 5), 0);
        assert_eq!(dom(4, &[0, 15], false).period_bits(8, 9), 5);
        assert_eq!(Boundary::EveryRow.period_bits(8, 9), 1);
    }
}
