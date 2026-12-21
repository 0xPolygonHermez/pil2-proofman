//! Fiat–Shamir transcript for the multilinear protocol: a thin wrapper over
//! `proofman_fields::Transcript` with extension-field challenges.

use alloc::vec::Vec;

use proofman_fields::{
    grinding_ok, new_transcript, query_positions, Blake3Transcript, Blake3_8, Field, Goldilocks, PrimeField64,
    TranscriptDyn,
};

use super::{Ext, MlHashFamily};

pub struct MlTranscript {
    inner: TranscriptDyn<Goldilocks>,
    hash: MlHashFamily,
}

impl MlTranscript {
    /// A transcript over the given hash family (blake3), matching
    /// the AIR's `MlParams::hash` so prover and verifier agree.
    pub fn new(hash: MlHashFamily) -> Self {
        Self { inner: new_transcript::<Goldilocks>(hash.id()), hash }
    }

    pub fn hash(&self) -> MlHashFamily {
        self.hash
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

    /// Verifier side of `grind`. At 0 bits the nonce must be 0.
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

    /// Verifier side of `grind_queries`; `None` on a bad nonce.
    pub fn verify_grind_queries(&mut self, nonce: u64, bits: u32, n: u64, n_bits: u64) -> Option<Vec<u64>> {
        let c = self.challenge();
        let ok = nonce_ok(&c, nonce, bits, self.hash);
        let positions = self.positions_from(&c, nonce, n, n_bits);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        ok.then_some(positions)
    }

    /// The query positions a ground `(c, nonce)` draws (`grind_queries` on the prover side).
    pub fn positions_from(&self, c: &Ext, nonce: u64, n: u64, n_bits: u64) -> Vec<u64> {
        let nonce = Goldilocks::from_u64(nonce);
        match self.hash {
            MlHashFamily::Blake3 => {
                query_positions::<Goldilocks, Blake3Transcript<Goldilocks>>(&c.value, nonce, n, n_bits)
            }
        }
    }
}

/// A 4-cell digest of `vals`: a fresh transcript's state after absorbing them (`calculateHash`).
pub fn digest(hash: MlHashFamily, vals: &[Goldilocks]) -> [Goldilocks; 4] {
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

/// The univariate grinding check ([`grinding_ok`]) with the family's width-8 hash.
pub fn pow_ok(c: &Ext, nonce: u64, bits: u32, hash: MlHashFamily) -> bool {
    match hash {
        MlHashFamily::Blake3 => grinding_ok::<Goldilocks, Blake3_8>(&c.value, Goldilocks::new(nonce), bits as u64),
    }
}
