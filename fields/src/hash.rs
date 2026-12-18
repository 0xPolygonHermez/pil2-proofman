use crate::PrimeField64;

/// The Merkle hash. The state width is encoded in the associated `State` type (= `[F; WIDTH]`), so
/// callers don't have to repeat the width as a separate const generic.
pub trait Hash<F: PrimeField64> {
    const WIDTH: usize;
    const CAPACITY: usize;
    type State: Default + Copy + AsRef<[F]> + AsMut<[F]>;

    /// Hash the state in-place. `state.as_ref().len()` is `WIDTH` by construction.
    fn hash(state: &mut Self::State);

    /// Digest a variable-length run of field elements: the LEAF hash of a Merkle tree.
    fn linear_hash(input: &[F]) -> [F; 4];
}

// ── BLAKE3 ───────────────────────────────────────────────────────────────────

/// BLAKE3 as this tree's hash, at the one width the Merkle geometry needs.
///
/// Eight field elements is a 64-byte BLAKE3 block, and at arity 2 a Merkle node is exactly two
/// four-element digests -- so `WIDTH = 8` is the block itself.
///
/// The C++ prover hands both jobs to ONE primitive: `Blake3Goldilocks::linearHash` is
/// `blake3core::hash_le64(input, size)` and `permuteTrunc` is the same call with `size = 8`. So the
/// node hash here is the leaf hash of eight elements, and `blake3_node_and_leaf_agree_at_width_8`
/// pins that identity rather than trusting it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Blake3_8;

/// BLAKE3-256 of `input` as canonical little-endian u64 words, first four words of the digest.
/// Mirrors `blake3core::hash_le64` + `pack4`, canonicalisation included.
fn blake3_hash_le64<F: PrimeField64>(input: &[F]) -> [F; 4] {
    #[cfg(feature = "hash-count")]
    crate::hash_count::bump(
        &crate::hash_count::BLAKE3_COMPRESSIONS,
        crate::hash_count::blake3_compressions(8 * input.len()),
    );
    #[cfg(all(target_os = "zkvm", target_vendor = "zisk"))]
    let digest = crate::blake3_core::hash_le64_words(input.len(), |i| input[i].as_canonical_u64());
    #[cfg(not(all(target_os = "zkvm", target_vendor = "zisk")))]
    let digest = {
        // Whole chunks per `update`: the crate's per-call overhead dominates 8-byte updates.
        let mut h = ::blake3::Hasher::new();
        let mut buf = [0u8; 1024];
        for part in input.chunks(128) {
            for (i, x) in part.iter().enumerate() {
                buf[8 * i..8 * i + 8].copy_from_slice(&x.as_canonical_u64().to_le_bytes());
            }
            h.update(&buf[..8 * part.len()]);
        }
        let out = h.finalize();
        let b = out.as_bytes();
        core::array::from_fn::<u64, 4, _>(|i| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap()))
    };
    digest.map(|w| F::from_u64(crate::blake3_transcript::canon(w)))
}

impl<F: PrimeField64> Hash<F> for Blake3_8 {
    const WIDTH: usize = 8;
    const CAPACITY: usize = 4;
    type State = [F; 8];

    /// The node compression: eight elements in, the digest in cells 0..4. Cells 4..8 are cleared
    /// rather than left stale, because `calculate_root_from_proof` reuses the state across levels
    /// and a caller reading past the digest should see zeros, not the previous level's children.
    fn hash(state: &mut [F; 8]) {
        let dig = blake3_hash_le64::<F>(&state[..]);
        state[..4].copy_from_slice(&dig);
        state[4..].fill(F::ZERO);
    }

    fn linear_hash(input: &[F]) -> [F; 4] {
        blake3_hash_le64::<F>(input)
    }
}

#[cfg(test)]
mod blake3_tests {
    use super::*;
    use crate::{Field, Goldilocks};
    use alloc::vec::Vec;

    /// `Blake3_8` forced through [`crate::blake3_core`]. The backend is a target `cfg`, so this is
    /// the only way a native run reaches the guest's -- and at the level callers use, not bytes.
    #[derive(Clone, Copy, Debug, Default)]
    struct Blake3Core8;

    /// The transcript's `put` + `get_state` over the core, duplicated rather than shared so the
    /// two are compared; the test below ties it back to the real `Blake3_8::linear_hash`.
    fn core_hash_le64<F: PrimeField64>(input: &[F]) -> [F; 4] {
        let mut h = crate::blake3_core::Hasher::new();
        for x in input {
            h.update(&x.as_canonical_u64().to_le_bytes());
        }
        let mut buf = [0u8; 32];
        h.finalize_xof().fill(&mut buf);
        core::array::from_fn(|i| {
            F::from_u64(crate::blake3_transcript::canon(u64::from_le_bytes(buf[8 * i..8 * i + 8].try_into().unwrap())))
        })
    }

    impl<F: PrimeField64> Hash<F> for Blake3Core8 {
        const WIDTH: usize = 8;
        const CAPACITY: usize = 4;
        type State = [F; 8];

        fn hash(state: &mut [F; 8]) {
            let dig = core_hash_le64::<F>(&state[..]);
            state[..4].copy_from_slice(&dig);
            state[4..].fill(F::ZERO);
        }

        fn linear_hash(input: &[F]) -> [F; 4] {
            core_hash_le64::<F>(input)
        }
    }

    fn elems(n: usize) -> Vec<Goldilocks> {
        // Above p on purpose: BLAKE3 is not invariant under +p.
        (0..n as u64).map(|i| Goldilocks::from_u64(0x9E3779B97F4A7C15u64.wrapping_mul(i + 1))).collect()
    }

    /// Both Merkle jobs -- a trace row's leaf digest and a node's compression -- must match across
    /// backends at every width that changes branch, including past the 128-word chunk.
    #[test]
    fn the_two_backends_agree_on_leaf_and_node_hashes() {
        for n in [1usize, 4, 8, 9, 16, 127, 128, 129, 256, 300, 1000] {
            let input = elems(n);
            let core = <Blake3Core8 as Hash<Goldilocks>>::linear_hash(&input);
            let krate = <Blake3_8 as Hash<Goldilocks>>::linear_hash(&input);
            assert_eq!(core, krate, "leaf hash of {n} elements differs between the backends");
        }

        let input: [Goldilocks; 8] = core::array::from_fn(|i| elems(8)[i]);
        let mut a = input;
        let mut b = input;
        <Blake3_8 as Hash<Goldilocks>>::hash(&mut a);
        <Blake3Core8 as Hash<Goldilocks>>::hash(&mut b);
        assert_eq!(a, b, "node compression differs between the backends");
    }

    /// `calculate_root_from_proof` feeds each level's output in as the next level's input, so a
    /// divergence compounds rather than showing up once.
    #[test]
    fn the_two_backends_agree_on_a_merkle_root_and_path() {
        use crate::merkle::{calculate_root_from_proof, partial_merkle_tree};

        // 16 leaves of 4 cells: depth 4, so the path runs four compressions.
        let leaves = elems(16 * 4);
        let root_krate = partial_merkle_tree::<Goldilocks, Blake3_8>(&leaves, 16, 2);
        let root_core = partial_merkle_tree::<Goldilocks, Blake3Core8>(&leaves, 16, 2);
        assert_eq!(root_krate, root_core, "merkle roots differ between the backends");

        // Same starting digest and siblings through each backend.
        let mp: Vec<Goldilocks> =
            (0..4).flat_map(|lvl| elems(4).into_iter().map(move |x| x + Goldilocks::from_u64(lvl))).collect();
        let start: [Goldilocks; 8] = core::array::from_fn(|i| if i < 4 { leaves[i] } else { Goldilocks::ZERO });

        let mut v_krate = start;
        let mut i_krate = 5u64;
        calculate_root_from_proof::<Goldilocks, Blake3_8>(&mut v_krate, &mp, &mut i_krate, 0, 2);

        let mut v_core = start;
        let mut i_core = 5u64;
        calculate_root_from_proof::<Goldilocks, Blake3Core8>(&mut v_core, &mp, &mut i_core, 0, 2);

        assert_eq!(v_krate, v_core, "recomputed root from a merkle path differs between the backends");
    }

    /// The C++ identity this whole impl rests on: `permuteTrunc(in[8])` and `linearHash(in, 8)` are
    /// the same `hash_le64` call. If the node hash ever stops being the leaf hash of eight
    /// elements, every Merkle path in a blake3 proof silently stops verifying.
    #[test]
    fn blake3_node_and_leaf_agree_at_width_8() {
        let input: [Goldilocks; 8] =
            core::array::from_fn(|i| Goldilocks::from_u64(0x9E3779B97F4A7C15u64.wrapping_mul(i as u64 + 1)));
        let leaf = <Blake3_8 as Hash<Goldilocks>>::linear_hash(&input);
        let mut state = input;
        <Blake3_8 as Hash<Goldilocks>>::hash(&mut state);
        assert_eq!(&state[..4], &leaf[..], "node hash must be the leaf hash of its eight children");
        assert_eq!(&state[4..], &[Goldilocks::ZERO; 4], "the tail must be cleared, not stale");
    }

    /// A leaf longer than one block has to keep hashing rather than truncate, and one shorter has to
    /// differ from the padded version -- the two failure modes a block-based digest invites.
    #[test]
    fn blake3_leaf_hash_depends_on_the_whole_input() {
        let long: Vec<Goldilocks> = (0..300u64).map(Goldilocks::from_u64).collect();
        let mut clipped = long.clone();
        clipped[299] = Goldilocks::from_u64(999);
        assert_ne!(
            <Blake3_8 as Hash<Goldilocks>>::linear_hash(&long),
            <Blake3_8 as Hash<Goldilocks>>::linear_hash(&clipped),
            "the last element of a 300-word leaf must reach the digest"
        );
        let short = [Goldilocks::from_u64(1), Goldilocks::from_u64(2)];
        let padded = [Goldilocks::from_u64(1), Goldilocks::from_u64(2), Goldilocks::ZERO, Goldilocks::ZERO];
        assert_ne!(
            <Blake3_8 as Hash<Goldilocks>>::linear_hash(&short),
            <Blake3_8 as Hash<Goldilocks>>::linear_hash(&padded),
            "length is part of the digest; zero-padding must not collide"
        );
    }
}
