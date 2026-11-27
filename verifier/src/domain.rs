//! The boundary zerofiers `Zi_b(ξ)` the verifier passes to `q_verify`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use constraint_dag::{validate_boundaries, Boundary};
use proofman_fields::{CubicExtensionField, Field, Goldilocks};

type Ext = CubicExtensionField<Goldilocks>;

/// `(ξ^N, Zi_b(ξ))`: `Zh⁻¹` (everyRow), `Zh/V_O` (domain), `V_O` (complement); `V_O(X) = ∏ (X^(N/2^c) − w(c)^o)`.
/// Refuses `Zh(ξ) = 0`, which covers every `V_O(ξ) = 0` since each `V_O` divides `Zh`.
pub fn zi_vector(xi: Ext, n_bits: u32, boundaries: &[Boundary]) -> Result<(Ext, Vec<Ext>), String> {
    validate_boundaries(boundaries, n_bits)?;
    // pows[j] = ξ^(2^j)
    let mut pows = Vec::with_capacity(n_bits as usize + 1);
    pows.push(xi);
    for j in 0..n_bits as usize {
        pows.push(pows[j].square());
    }
    let x_n = pows[n_bits as usize];
    let zh = x_n - Goldilocks::ONE;
    if zh.is_zero() {
        return Err("Zh(xi) is zero".to_string());
    }
    let zi = boundaries.iter().map(|b| {
        let Boundary::Domain(d) = b else { return zh.inverse() };
        let c = d.cycle_bits as usize;
        let w = Goldilocks::new(Goldilocks::W[c]);
        let v = d.offsets.iter().fold(Ext::one(), |v, &o| v * (pows[n_bits as usize - c] - w.exp_u64(u64::from(o))));
        if d.complement {
            v
        } else {
            zh * v.inverse()
        }
    });
    Ok((x_n, zi.collect()))
}

/// [`zi_vector`], or `None`, logged.
pub(crate) fn zerofiers(xi: Ext, n_bits: u64, boundaries: &[Boundary]) -> Option<(Ext, Vec<Ext>)> {
    zi_vector(xi, n_bits as u32, boundaries).map_err(|_e| v_error!("Zerofiers: {}", _e)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use proofman_fields::PrimeField64;

    #[test]
    fn domain_rejects_a_point_on_a_domain() {
        let odd = Boundary::Domain(constraint_dag::Domain { cycle_bits: 1, offsets: vec![1], complement: false });
        // g^3 is a root of ODD's V_O
        let g3 = Goldilocks::new(Goldilocks::W[6]).exp_u64(3).as_canonical_u64();
        let xi = CubicExtensionField { value: [g3, 0, 0].map(Goldilocks::new) };
        assert_eq!(zi_vector(xi, 6, &[Boundary::EveryRow, odd]).err().as_deref(), Some("Zh(xi) is zero"));
    }
}
