//! Constraint domains as the setup normalizes them (the types and facts are `constraint_dag`'s).

use std::collections::BTreeSet;

pub use constraint_dag::{Boundary, Domain, MAX_DOMAIN_FACTORS};

/// Shrinks the cycle while it repeats, then keeps the smaller side (selected rows on a tie); a domain of every
/// row is `EveryRow`. At most `MAX_DOMAIN_FACTORS` offsets remain, or the domain is refused.
pub fn normalize(raw: &Domain, n_bits: u32, name: &str) -> Result<Boundary, String> {
    let err = |m: String| format!("{name}: {m}");
    if raw.cycle_bits > n_bits || n_bits >= 64 {
        return Err(err(format!("a cycle of 2^{} rows exceeds N=2^{n_bits}", raw.cycle_bits)));
    }
    let mut cycle = raw.cycle_bits;
    let mut set: BTreeSet<u64> = BTreeSet::new();
    for &o in &raw.offsets {
        if u64::from(o) >= 1u64 << cycle {
            return Err(err(format!("offset {o} is outside the cycle of {} rows", 1u64 << cycle)));
        }
        set.insert(u64::from(o));
    }
    // a set and its complement repeat alike, so the flag waits until the end
    while cycle > 0 {
        let half = 1u64 << (cycle - 1);
        if !set.iter().all(|&o| set.contains(&(o ^ half))) {
            break;
        }
        set.retain(|&o| o < half);
        cycle -= 1;
    }
    let len = 1u64 << cycle;
    let n = set.len() as u64;
    let selected = if raw.complement { len - n } else { n };
    if selected == 0 {
        return Err(err("the domain selects no row".to_string()));
    }
    if selected == len {
        return Ok(Boundary::EveryRow);
    }
    let complement = selected > len / 2;
    // the stored side is the smaller one, so materialising it is bounded by the input
    let offsets: Vec<u64> = if raw.complement == complement {
        set.into_iter().collect()
    } else {
        (0..len).filter(|o| !set.contains(o)).collect()
    };
    if offsets.len() > MAX_DOMAIN_FACTORS {
        return Err(err(format!(
            "the domain needs {} vanishing factors, above the limit of {MAX_DOMAIN_FACTORS}; use a fixed selector column",
            offsets.len()
        )));
    }
    // below the cycle, a u32
    let offsets = offsets.into_iter().map(|o| o as u32).collect();
    Ok(Boundary::Domain(Domain { cycle_bits: cycle, offsets, complement }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dom(c: u32, o: &[u32], comp: bool) -> Domain {
        Domain { cycle_bits: c, offsets: o.to_vec(), complement: comp }
    }
    fn norm(r: Domain, n: u32) -> Boundary {
        normalize(&r, n, "T").unwrap()
    }

    #[test]
    fn limits_16() {
        let Boundary::Domain(d) = norm(dom(4, &[0, 15], false), 8) else { panic!() };
        assert_eq!(d, dom(4, &[0, 15], false));
        assert_eq!(d.rows(8), 32);
        assert_eq!(Boundary::Domain(d).period_bits(8, 9), 5);
        assert_eq!(Boundary::EveryRow.period_bits(8, 9), 1);
    }

    #[test]
    fn alternating_reduces() {
        assert_eq!(norm(dom(2, &[0, 2], false), 8), Boundary::Domain(dom(1, &[0], false)));
    }

    #[test]
    fn dense_flips() {
        assert_eq!(norm(dom(2, &[0, 1, 2], false), 8), Boundary::Domain(dom(2, &[3], true)));
    }

    #[test]
    fn whole_is_every_row() {
        assert_eq!(norm(dom(0, &[0], false), 8), Boundary::EveryRow);
    }

    #[test]
    fn complement_of_whole_errors() {
        let e = normalize(&dom(0, &[0], true), 8, "T").unwrap_err().to_string();
        assert!(e.contains("selects no row"), "{e}");
    }

    #[test]
    fn cycle_bigger_than_n_errors() {
        let e = normalize(&dom(4, &[0], false), 3, "A.BIG").unwrap_err().to_string();
        assert!(e.contains("A.BIG") && e.contains("cycle of 2^4 rows exceeds N=2^3"), "{e}");
    }

    #[test]
    fn offset_outside_the_cycle_errors() {
        let e = normalize(&dom(2, &[1, 4], false), 8, "A.OUT").unwrap_err().to_string();
        assert!(e.contains("A.OUT") && e.contains("offset 4 is outside the cycle of 4 rows"), "{e}");
    }

    #[test]
    fn equivalent_domains_compare_equal() {
        assert_eq!(norm(dom(2, &[0, 2], false), 8), norm(dom(1, &[0], false), 8));
        assert_eq!(norm(dom(1, &[1], true), 8), norm(dom(1, &[0], false), 8));
    }

    #[test]
    fn the_stark_caps_the_vanishing_factors() {
        let many: Vec<u32> = (0..33).map(|o| 2 * o).collect();
        let e = normalize(&dom(7, &many, false), 8, "A.D").unwrap_err();
        assert!(e.contains("A.D") && e.contains("33 vanishing factors"), "{e}");
        assert!(normalize(&dom(7, &many[..32], false), 8, "A.D").is_ok());
    }

    /// The trace rows of `n_bits` that `d` selects, brute force.
    fn row_set(d: &Domain, n_bits: u32) -> Vec<bool> {
        (0..1u64 << n_bits).map(|r| d.offsets.contains(&((r % (1 << d.cycle_bits)) as u32)) != d.complement).collect()
    }

    /// Normalizing keeps the row set and is idempotent, over every small domain shape.
    #[test]
    fn normalize_keeps_the_rows() {
        let n_bits = 4;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let c = (seed % 5) as u32;
            let offsets: Vec<u32> = (0..1u32 << c).filter(|o| seed >> (8 + o) & 1 == 1).collect();
            let raw = dom(c, &offsets, seed >> 40 & 1 == 1);
            let want = row_set(&raw, n_bits);
            match normalize(&raw, n_bits, "T") {
                Ok(Boundary::EveryRow) => assert!(want.iter().all(|b| *b), "{raw:?}"),
                Ok(Boundary::Domain(d)) => {
                    assert_eq!(row_set(&d, n_bits), want, "{raw:?} -> {d:?}");
                    assert!(d.offsets.len() <= 1 << d.cycle_bits.saturating_sub(1), "the smaller side: {d:?}");
                    assert_eq!(normalize(&d, n_bits, "T").unwrap(), Boundary::Domain(d.clone()), "idempotent");
                }
                Err(e) => assert!(want.iter().all(|b| !*b) && e.contains("selects no row"), "{raw:?}: {e}"),
            }
        }
    }
}
