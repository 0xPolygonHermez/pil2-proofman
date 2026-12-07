//! Hash invocation counters for verifier cost studies (`hash-count` feature): Poseidon
//! permutations exactly, BLAKE3 compressions from the bytes hashed.

use core::sync::atomic::{AtomicU64, Ordering};

pub static POSEIDON1_PERMUTATIONS: AtomicU64 = AtomicU64::new(0);
pub static POSEIDON2_PERMUTATIONS: AtomicU64 = AtomicU64::new(0);
pub static BLAKE3_COMPRESSIONS: AtomicU64 = AtomicU64::new(0);

/// `[poseidon1, poseidon2, blake3]` since the last reset.
pub fn hash_counts() -> [u64; 3] {
    [&POSEIDON1_PERMUTATIONS, &POSEIDON2_PERMUTATIONS, &BLAKE3_COMPRESSIONS].map(|c| c.load(Ordering::Relaxed))
}

pub fn reset_hash_counts() {
    for c in [&POSEIDON1_PERMUTATIONS, &POSEIDON2_PERMUTATIONS, &BLAKE3_COMPRESSIONS] {
        c.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn bump(counter: &AtomicU64, n: u64) {
    counter.fetch_add(n, Ordering::Relaxed);
}

/// Compressions of a one-shot BLAKE3 hash of `bytes`: one per 64-byte block of each 1 KiB chunk,
/// plus one per parent node of the chunk tree.
pub(crate) fn blake3_compressions(bytes: usize) -> u64 {
    let chunks = bytes.div_ceil(1024).max(1);
    let blocks: usize = (0..chunks).map(|c| (bytes - (c * 1024).min(bytes)).min(1024).div_ceil(64).max(1)).sum();
    (blocks + chunks - 1) as u64
}
