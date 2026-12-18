//! Runtime hash-family adapter: enum wrapper + factory.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::{Blake3Transcript, PrimeField64, BLAKE3_TRANSCRIPT_STATE_WORDS, BLAKE3_TRANSCRIPT_XOF_WORDS};

pub enum TranscriptDyn<F: PrimeField64> {
    Blake3(Box<Blake3Transcript<F>>),
}

impl<F: PrimeField64> TranscriptDyn<F> {
    pub fn put(&mut self, inputs: &[F]) {
        match self {
            TranscriptDyn::Blake3(t) => t.put(inputs),
        }
    }
    pub fn get_state(&mut self) -> Vec<F> {
        match self {
            TranscriptDyn::Blake3(t) => t.get_state(),
        }
    }
    /// The state the lattice chain is seeded and stepped with, which is not the digest: BLAKE3's
    /// digest is four words but one compression squeezes a whole 64-byte XOF block, so the chain
    /// runs eight words wide for the same cost -- half the rounds.
    ///
    /// `hash_state` must be called at exactly this width, and the emitted circom chain
    /// (`gen_calculate_hashes`) must use it too, or prover and verifier compute different
    /// contributions.
    pub fn get_chain_state(&mut self) -> Vec<F> {
        match self {
            TranscriptDyn::Blake3(t) => t.get_xof_block(),
        }
    }

    pub fn get_field(&mut self, value: &mut [F]) {
        match self {
            TranscriptDyn::Blake3(t) => t.get_field(value),
        }
    }
    pub fn get_permutations(&mut self, n: u64, n_bits: u64) -> Vec<u64> {
        match self {
            TranscriptDyn::Blake3(t) => t.get_permutations(n, n_bits),
        }
    }
}

pub fn new_transcript<F: PrimeField64>(hash_id: &str) -> TranscriptDyn<F> {
    match hash_id {
        "blake3" => TranscriptDyn::Blake3(Box::default()),
        other => panic!("Unknown hash family: {other:?}"),
    }
}

pub fn hash_state<F: PrimeField64>(hash_id: &str, state: &mut [F]) {
    match (hash_id, state.len()) {
        ("blake3", BLAKE3_TRANSCRIPT_STATE_WORDS) => {
            let mut transcript = Blake3Transcript::<F>::new();
            transcript.put(state);
            state.copy_from_slice(&transcript.get_state());
        }
        // Width 8 is `blake3core::permute8`: absorb the eight words, squeeze the whole
        // XOF block back. Same one compression as the width-4 form, twice the output,
        // which is what lets the lattice chain run at half the rounds.
        ("blake3", BLAKE3_TRANSCRIPT_XOF_WORDS) => {
            let mut transcript = Blake3Transcript::<F>::new();
            transcript.put(state);
            state.copy_from_slice(&transcript.get_xof_block());
        }
        (other, n) => panic!("Unknown hash family/width: {other:?}/{n}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Goldilocks;

    /// The width `get_chain_state` returns is the contributions lattice chain's round
    /// width, and both sides of that chain must use it: the prover steps with
    /// `hash_state` at this width, and `gen_calculate_hashes` emits rounds this wide.
    /// Narrowing blake3's to the digest's four words leaves both sides self-consistent
    /// and silently disagreeing with each other, so pin it here.
    #[test]
    fn chain_state_width_is_the_families_round_width() {
        let mut t = new_transcript::<Goldilocks>("blake3");
        t.put(&[Goldilocks::from_u64(7)]);
        assert_eq!(t.get_chain_state().len(), BLAKE3_TRANSCRIPT_XOF_WORDS);
    }

    /// A chain round is `hash_state` at exactly that width, so every family's
    /// `get_chain_state` width must be one `hash_state` accepts -- it panics otherwise.
    #[test]
    fn hash_state_accepts_every_chain_width() {
        let mut t = new_transcript::<Goldilocks>("blake3");
        t.put(&[Goldilocks::from_u64(1)]);
        let mut state = t.get_chain_state();
        hash_state("blake3", &mut state);
    }

    /// blake3's chain round is one compression: the eight words `get_xof_block` returns
    /// are the same XOF block the transcript squeezes from sequentially. `get_field`
    /// draws three at a time, so its first draw is words 0..3 of that block.
    #[test]
    fn blake3_chain_state_is_the_squeezed_xof_block() {
        let input: Vec<Goldilocks> = (1..=5).map(Goldilocks::from_u64).collect();

        let mut block = Blake3Transcript::<Goldilocks>::new();
        block.put(&input);
        let whole = block.get_xof_block();
        assert_eq!(whole.len(), BLAKE3_TRANSCRIPT_XOF_WORDS);

        let mut squeezed = Blake3Transcript::<Goldilocks>::new();
        squeezed.put(&input);
        let mut first_three = [Goldilocks::from_u64(0); 3];
        squeezed.get_field(&mut first_three);

        assert_eq!(&whole[..3], &first_three[..], "same XOF block, read two ways");
    }
}
