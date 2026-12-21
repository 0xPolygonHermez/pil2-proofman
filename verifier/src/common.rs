//! What the univariate and multilinear verifiers share: a basic proof's transcript seed, the query draw, the digest
//! of a batch and the stage-1 value encoding.

use alloc::vec::Vec;

use proofman_fields::{query_positions, CubicExtensionField, Field, Goldilocks, TranscriptLike};

pub(crate) type E3 = CubicExtensionField<Goldilocks>;

/// A Fiat-Shamir transcript with cubic challenges.
pub(crate) trait Sponge {
    fn absorb(&mut self, vals: &[Goldilocks]);
    fn squeeze(&mut self) -> E3;
    /// `n` indices of `n_bits` bits from a fresh transcript over `(c, nonce)`.
    fn positions(&self, c: &E3, nonce: Goldilocks, n: u64, n_bits: u64) -> Vec<u64>;
}

impl<T: TranscriptLike<Goldilocks>> Sponge for T {
    /// An empty put is skipped: BLAKE3's rewinds its XOF even then.
    fn absorb(&mut self, vals: &[Goldilocks]) {
        if !vals.is_empty() {
            self.put(vals);
        }
    }

    fn squeeze(&mut self) -> E3 {
        let mut c = E3 { value: [Goldilocks::ZERO; 3] };
        self.get_field(&mut c.value);
        c
    }

    fn positions(&self, c: &E3, nonce: Goldilocks, n: u64, n_bits: u64) -> Vec<u64> {
        query_positions::<Goldilocks, T>(&c.value, nonce, n, n_bits)
    }
}

/// A basic proof's seed, as `genProof`: the global challenge, the `n_stage2` challenges every air shares, then the
/// air's identity. Returns those challenges.
pub(crate) fn global_seed(t: &mut impl Sponge, challenge: &E3, n_stage2: usize, circuit_type: u64) -> Vec<E3> {
    t.absorb(&challenge.value);
    let challenges = (0..n_stage2).map(|_| t.squeeze()).collect();
    t.absorb(&[Goldilocks::new(circuit_type)]);
    challenges
}

/// The query challenge, and the indices it and `nonce` draw.
pub(crate) fn draw_queries(t: &mut impl Sponge, nonce: Goldilocks, n: u64, n_bits: u64) -> (E3, Vec<u64>) {
    let c = t.squeeze();
    let positions = t.positions(&c, nonce, n, n_bits);
    (c, positions)
}

/// The first four words of `vals`' own transcript state.
pub(crate) fn digest<T: TranscriptLike<Goldilocks>>(vals: &[Goldilocks]) -> [Goldilocks; 4] {
    let mut t = T::new_transcript();
    t.put(vals);
    t.get_state()[..4].try_into().expect("a transcript state has at least 4 cells")
}

/// Whether a stage-1 value has a non-zero padding limb: it is one field element, one encoding per proof.
pub(crate) fn stage1_padded<S: Copy + Into<u32>>(vals: &[E3], stages: &[S]) -> bool {
    vals.iter()
        .zip(stages)
        .any(|(v, &st)| st.into() == 1 && (v.value[1] != Goldilocks::ZERO || v.value[2] != Goldilocks::ZERO))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_stage_one_values_must_be_base_field() {
        let wide = E3 { value: [Goldilocks::ONE, Goldilocks::ONE, Goldilocks::ZERO] };
        let base = E3 { value: [Goldilocks::ONE, Goldilocks::ZERO, Goldilocks::ZERO] };
        assert!(stage1_padded(&[base, wide], &[1u8, 1]));
        assert!(!stage1_padded(&[base, wide], &[1u8, 2]));
    }
}
