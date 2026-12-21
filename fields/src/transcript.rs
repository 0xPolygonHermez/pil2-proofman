use alloc::vec::Vec;

use crate::PrimeField64;

/// What a verifier needs of a transcript, so `stark_verify` can be generic over the construction.
pub trait TranscriptLike<F: PrimeField64> {
    fn new_transcript() -> Self;
    fn put(&mut self, inputs: &[F]);
    fn get_field(&mut self, value: &mut [F]);
    fn get_state(&mut self) -> Vec<F>;
    fn get_permutations(&mut self, n: u64, n_bits: u64) -> Vec<u64>;
}

/// The proof-of-work check: permute `[c₀, c₁, c₂, nonce, 0, …]` with `H` and require cell 0 below
/// `2^(64−bits)`. At 0 bits only nonce 0: the nonce feeds the query positions.
pub fn grinding_ok<F: PrimeField64, H: crate::Hash<F>>(c: &[F; 3], nonce: F, bits: u64) -> bool {
    if bits == 0 {
        return nonce == F::ZERO;
    }
    let mut st = H::State::default();
    st.as_mut()[..3].copy_from_slice(c);
    st.as_mut()[3] = nonce;
    H::hash(&mut st);
    st.as_ref()[0].as_canonical_u64() < 1u64 << (64 - bits)
}

/// `n` query indices of `n_bits` bits from a fresh transcript over `(c, nonce)`.
pub fn query_positions<F: PrimeField64, T: TranscriptLike<F>>(c: &[F; 3], nonce: F, n: u64, n_bits: u64) -> Vec<u64> {
    let mut tq = T::new_transcript();
    tq.put(c);
    tq.put(&[nonce]);
    tq.get_permutations(n, n_bits)
}

#[cfg(test)]
mod tests {
    use super::grinding_ok;
    use crate::{Blake3_8, Field, Goldilocks};

    #[test]
    fn zero_bits_admit_only_nonce_zero() {
        let c = [Goldilocks::new(1), Goldilocks::new(2), Goldilocks::new(3)];
        assert!(grinding_ok::<Goldilocks, Blake3_8>(&c, Goldilocks::ZERO, 0));
        // the nonce feeds the query positions: a free one would let the prover pick them
        assert!(!grinding_ok::<Goldilocks, Blake3_8>(&c, Goldilocks::ONE, 0));
    }
}
