//! Fiat–Shamir transcript for the multilinear protocol: a thin wrapper over
//! `proofman_fields::Transcript` with extension-field challenges.

use alloc::format;
use alloc::vec::Vec;

use proofman_fields::{
    grinding_ok, new_transcript, query_positions, Blake3Transcript, Blake3_8, Field, Goldilocks, PrimeField64,
    TranscriptDyn,
};

use super::{Ext, MlError, MlHashFamily};
use crate::common::{self, draw_queries, Sponge};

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

    /// Replay a `grind`: its challenge (none at 0 bits), then the nonce; [`Grind::ok`] checks it.
    pub fn replay_grind(&mut self, nonce: u64, bits: u32, site: PowSite) -> Grind {
        if bits == 0 {
            return Grind { challenge: Ext::ZERO, nonce, bits, site };
        }
        let challenge = self.challenge();
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        Grind { challenge, nonce, bits, site }
    }

    /// Replay a `grind_queries`: the grind and the `n` positions of `2^n_bits` it draws.
    pub fn replay_grind_queries(
        &mut self,
        nonce: u64,
        bits: u32,
        n: u64,
        n_bits: u64,
        site: PowSite,
    ) -> (Grind, Vec<u64>) {
        let (challenge, positions) = draw_queries(self, Goldilocks::from_u64(nonce), n, n_bits);
        self.absorb(&[Goldilocks::from_u64(nonce)]);
        (Grind { challenge, nonce, bits, site }, positions)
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
    match hash {
        MlHashFamily::Blake3 => common::digest::<Blake3Transcript<Goldilocks>>(vals),
    }
}

impl Sponge for MlTranscript {
    fn absorb(&mut self, vals: &[Goldilocks]) {
        MlTranscript::absorb(self, vals);
    }

    fn squeeze(&mut self) -> Ext {
        self.challenge()
    }

    fn positions(&self, c: &Ext, nonce: Goldilocks, n: u64, n_bits: u64) -> Vec<u64> {
        self.positions_from(c, nonce.as_canonical_u64(), n, n_bits)
    }
}

/// Where a proof-of-work sits in the protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowSite {
    Batching,
    Folding { block: usize, round: usize },
    Ood { block: usize },
    Queries { block: usize },
}

/// A replayed proof-of-work: the challenge it grinds against and the proof's nonce.
#[derive(Debug, Clone, Copy)]
pub struct Grind {
    pub challenge: Ext,
    pub nonce: u64,
    pub bits: u32,
    pub site: PowSite,
}

impl Grind {
    /// A canonical nonce with `bits` leading zeros (only nonce 0 at 0 bits).
    pub fn ok(&self, hash: MlHashFamily) -> bool {
        nonce_ok(&self.challenge, self.nonce, self.bits, hash)
    }
}

/// The first failing grind, as an error.
pub fn check_grinds(grinds: &[Grind], hash: MlHashFamily) -> Result<(), MlError> {
    match grinds.iter().find(|g| !g.ok(hash)) {
        Some(g) => Err(MlError::FinalCheck(format!("{:?}: proof-of-work check failed", g.site))),
        None => Ok(()),
    }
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
