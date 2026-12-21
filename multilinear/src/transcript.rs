//! The prover's side of the multilinear transcript: grinding searches. The transcript itself is
//! the verifier's.

use crate::hypercube::Ext;
use crate::pcs::MlHashFamily;
use proofman_fields::{Goldilocks, PrimeField64};
pub use proofman_verifier::multilinear::{digest, pow_ok, MlTranscript};

/// Proof-of-work searches on an [`MlTranscript`].
pub trait Grind {
    /// Squeeze `c`, find `nonce` with `H8([c, nonce, 0…])[0] < 2^(64−bits)`, absorb it;
    /// `bits == 0` touches nothing and returns 0 (`replay_grind` on the verifier side).
    fn grind(&mut self, bits: u32) -> u64;
    /// Squeeze `c`, grind, draw `n` indices of `n_bits` from `(c, nonce)`, absorb the nonce;
    /// runs at 0 bits too, with nonce 0 (`replay_grind_queries` on the verifier side).
    fn grind_queries(&mut self, bits: u32, n: u64, n_bits: u64) -> (u64, Vec<u64>);
}

impl Grind for MlTranscript {
    fn grind(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        let c = self.challenge();
        let nonce = find_pow_nonce(&c, bits, self.hash());
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        nonce
    }

    fn grind_queries(&mut self, bits: u32, n: u64, n_bits: u64) -> (u64, Vec<u64>) {
        let c = self.challenge();
        let nonce = if bits == 0 { 0 } else { find_pow_nonce(&c, bits, self.hash()) };
        let positions = self.positions_from(&c, nonce, n, n_bits);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        (nonce, positions)
    }
}

/// Search for the smallest `nonce` satisfying [`pow_ok`].
#[cfg(feature = "parallel")]
fn find_pow_nonce(c: &Ext, bits: u32, hash: MlHashFamily) -> u64 {
    use rayon::prelude::*;
    const BLOCK: u64 = 1 << 16;
    let mut start = 0u64;
    loop {
        let hit = (start..start + BLOCK).into_par_iter().find_map_first(|n| pow_ok(c, n, bits, hash).then_some(n));
        if let Some(n) = hit {
            return n;
        }
        start += BLOCK;
    }
}

#[cfg(not(feature = "parallel"))]
fn find_pow_nonce(c: &Ext, bits: u32, hash: MlHashFamily) -> u64 {
    (0u64..).find(|&n| pow_ok(c, n, bits, hash)).expect("grinding nonce exists")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The winning nonce verifies and keeps both transcripts in lock step; a wrong one is rejected.
    #[test]
    fn grind_roundtrip_and_rejection() {
        let bits = 20; // a wrong nonce passes with 2^-20
        let seeded = || {
            let mut t = MlTranscript::new(crate::MlHashFamily::Blake3);
            t.absorb(&[Goldilocks::from_u64(42), Goldilocks::from_u64(7)]);
            t
        };
        let mut tp = seeded();
        let nonce = tp.grind(bits);
        let mut tv = seeded();
        let hash = crate::MlHashFamily::Blake3;
        assert!(
            tv.replay_grind(nonce, bits, proofman_verifier::multilinear::PowSite::Batching).ok(hash),
            "the winning nonce must verify"
        );
        assert_eq!(tp.challenge(), tv.challenge(), "post-grind transcripts diverged");
        let wrong =
            seeded().replay_grind(nonce.wrapping_add(1), bits, proofman_verifier::multilinear::PowSite::Batching);
        assert!(!wrong.ok(hash), "a wrong nonce must be rejected");
    }

    /// `bits == 0` is a pure no-op: no nonce absorbed, transcript unchanged.
    #[test]
    fn grind_zero_bits_is_noop() {
        let mut t0 = MlTranscript::new(crate::MlHashFamily::Blake3);
        t0.absorb(&[Goldilocks::from_u64(1)]);
        assert_eq!(t0.grind(0), 0);
        let c0 = t0.challenge();

        let mut t1 = MlTranscript::new(crate::MlHashFamily::Blake3);
        t1.absorb(&[Goldilocks::from_u64(1)]);
        assert_eq!(c0, t1.challenge(), "grind(0) must not touch the transcript");
    }
}
