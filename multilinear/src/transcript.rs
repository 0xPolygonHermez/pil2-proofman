//! Fiat–Shamir transcript for the multilinear protocol: a thin wrapper over
//! `proofman_fields::Transcript` with extension-field challenges.

use crate::hypercube::Ext;
use crate::pcs::MlHashFamily;
use proofman_fields::{
    new_transcript, Blake3_8, Field, Goldilocks, Hash, Poseidon1_8, Poseidon2_8, PrimeField64, TranscriptDyn,
};

pub struct MlTranscript {
    inner: TranscriptDyn<Goldilocks>,
    hash: MlHashFamily,
}

impl MlTranscript {
    /// A transcript over the given hash family (Poseidon1/Poseidon2), matching
    /// the AIR's `MlParams::hash` so prover and verifier agree.
    pub fn new(hash: MlHashFamily) -> Self {
        Self { inner: new_transcript::<Goldilocks>(hash.id()), hash }
    }

    pub fn absorb(&mut self, vals: &[Goldilocks]) {
        self.inner.put(vals);
    }

    pub fn absorb_ext(&mut self, v: &Ext) {
        self.inner.put(&v.value);
    }

    pub fn absorb_exts(&mut self, vals: &[Ext]) {
        for v in vals {
            self.absorb_ext(v);
        }
    }

    pub fn absorb_root(&mut self, root: &[Goldilocks; 4]) {
        self.inner.put(root);
    }

    pub fn challenge(&mut self) -> Ext {
        let mut buf = [Goldilocks::ZERO; 3];
        self.inner.get_field(&mut buf);
        Ext::from_array(&buf)
    }

    pub fn challenges(&mut self, n: usize) -> Vec<Ext> {
        (0..n).map(|_| self.challenge()).collect()
    }

    /// Derive `n` query indices of `n_bits` bits each.
    pub fn query_indices(&mut self, n: u64, n_bits: u64) -> Vec<u64> {
        self.inner.get_permutations(n, n_bits)
    }

    /// Proof-of-work before a challenge (univariate convention): squeeze `c`,
    /// find `nonce` with `H8([c, nonce, 0…])[0] < 2^(64−bits)`, absorb the nonce.
    /// `bits == 0` touches nothing and returns 0.
    pub fn grind(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        let c = self.challenge();
        let nonce = find_pow_nonce(&c, bits, self.hash);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        nonce
    }

    /// Verifier side of [`grind`](Self::grind). At 0 bits the nonce must be 0.
    #[must_use]
    pub fn verify_grind(&mut self, nonce: u64, bits: u32) -> bool {
        if bits == 0 {
            return nonce == 0;
        }
        let c = self.challenge();
        let ok = nonce_ok(&c, nonce, bits, self.hash);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        ok
    }

    /// Ground query draw (the univariate `draw_queries`): squeeze `c`, grind, take
    /// `n` indices of `n_bits` from a fresh transcript over `(c, nonce)`, then
    /// absorb the nonce here. Runs at 0 bits too, with nonce 0.
    pub fn grind_queries(&mut self, bits: u32, n: u64, n_bits: u64) -> (u64, Vec<u64>) {
        let c = self.challenge();
        let nonce = if bits == 0 { 0 } else { find_pow_nonce(&c, bits, self.hash) };
        let positions = self.positions_from(&c, nonce, n, n_bits);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        (nonce, positions)
    }

    /// Verifier side of [`grind_queries`](Self::grind_queries); `None` on a bad nonce.
    pub fn verify_grind_queries(&mut self, nonce: u64, bits: u32, n: u64, n_bits: u64) -> Option<Vec<u64>> {
        let c = self.challenge();
        let ok = nonce_ok(&c, nonce, bits, self.hash);
        let positions = self.positions_from(&c, nonce, n, n_bits);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        ok.then_some(positions)
    }

    fn positions_from(&self, c: &Ext, nonce: u64, n: u64, n_bits: u64) -> Vec<u64> {
        let mut tq = MlTranscript::new(self.hash);
        tq.absorb_ext(c);
        tq.absorb(&[Goldilocks::from_u64(nonce)]);
        tq.query_indices(n, n_bits)
    }
}

/// A 4-cell digest of `vals`: a fresh transcript's state after absorbing them (`calculateHash`).
pub(crate) fn digest(hash: MlHashFamily, vals: &[Goldilocks]) -> [Goldilocks; 4] {
    let mut t = new_transcript::<Goldilocks>(hash.id());
    t.put(vals);
    t.get_state()[..4].try_into().expect("a transcript state has at least 4 cells")
}

/// A canonical nonce passing [`pow_ok`]; at 0 bits only nonce 0.
fn nonce_ok(c: &Ext, nonce: u64, bits: u32, hash: MlHashFamily) -> bool {
    if bits == 0 {
        nonce == 0
    } else {
        nonce < Goldilocks::ORDER_U64 && pow_ok(c, nonce, bits, hash)
    }
}

/// `H8([c₀, c₁, c₂, nonce, 0, …])[0] < 2^(64−bits)` with the family's width-8 hash
/// (`Poseidon1_8` / `Poseidon2_8` / `Blake3_8`), as the univariate verifier checks it.
fn pow_ok(c: &Ext, nonce: u64, bits: u32, hash: MlHashFamily) -> bool {
    fn check<H: Hash<Goldilocks>>(c: &Ext, nonce: u64, bits: u32) -> bool {
        let mut st = H::State::default();
        {
            let s = st.as_mut();
            s[..3].copy_from_slice(&c.value);
            s[3] = Goldilocks::new(nonce);
        }
        H::hash(&mut st);
        st.as_ref()[0].as_canonical_u64() < 1u64 << (64 - bits)
    }
    match hash {
        MlHashFamily::Poseidon1 => check::<Poseidon1_8>(c, nonce, bits),
        MlHashFamily::Poseidon2 => check::<Poseidon2_8>(c, nonce, bits),
        MlHashFamily::Blake3 => check::<Blake3_8>(c, nonce, bits),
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
            let mut t = MlTranscript::new(crate::MlHashFamily::Poseidon2);
            t.absorb(&[Goldilocks::from_u64(42), Goldilocks::from_u64(7)]);
            t
        };
        let mut tp = seeded();
        let nonce = tp.grind(bits);
        let mut tv = seeded();
        assert!(tv.verify_grind(nonce, bits), "the winning nonce must verify");
        assert_eq!(tp.challenge(), tv.challenge(), "post-grind transcripts diverged");
        assert!(!seeded().verify_grind(nonce.wrapping_add(1), bits), "a wrong nonce must be rejected");
    }

    /// `bits == 0` is a pure no-op: no nonce absorbed, transcript unchanged.
    #[test]
    fn grind_zero_bits_is_noop() {
        let mut t0 = MlTranscript::new(crate::MlHashFamily::Poseidon2);
        t0.absorb(&[Goldilocks::from_u64(1)]);
        assert_eq!(t0.grind(0), 0);
        let c0 = t0.challenge();

        let mut t1 = MlTranscript::new(crate::MlHashFamily::Poseidon2);
        t1.absorb(&[Goldilocks::from_u64(1)]);
        assert_eq!(c0, t1.challenge(), "grind(0) must not touch the transcript");
    }
}
