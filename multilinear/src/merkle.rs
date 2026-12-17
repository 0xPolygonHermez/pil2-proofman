//! Prover-side Merkle tree that keeps all levels so sibling paths can be
//! produced.

use proofman_fields::{Field, Goldilocks, Hash};

use crate::par::{map_range, map_slice};

pub const DIGEST_CELLS: usize = 4;

/// Flatten a vector of 4-cell digests into the level's flat digest buffer.
fn flatten_digests(digs: Vec<[Goldilocks; DIGEST_CELLS]>) -> Vec<Goldilocks> {
    let mut out = Vec::with_capacity(digs.len() * DIGEST_CELLS);
    for d in &digs {
        out.extend_from_slice(d);
    }
    out
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct MerkleTree {
    pub arity: u64,
    /// `levels[0]` = leaf digests, each level a flat vec of 4-cell digests;
    /// the last level contains the single root digest.
    levels: Vec<Vec<Goldilocks>>,
}

impl MerkleTree {
    /// Build a tree over `leaves` (raw leaf data, hashed here with `H`).
    pub fn new<H: Hash<Goldilocks>>(leaves: &[Vec<Goldilocks>], arity: u64) -> Self {
        assert!(!leaves.is_empty());
        assert_eq!(arity as usize * DIGEST_CELLS, H::WIDTH, "arity * 4 must equal H::WIDTH");

        // Leaf digests.
        // Through the trait: blake3's leaf digest is not a sponge absorb.
        let hash_leaf = |leaf: &Vec<Goldilocks>| -> [Goldilocks; DIGEST_CELLS] { H::linear_hash(leaf) };
        let level = flatten_digests(map_slice(leaves, hash_leaf));

        let mut levels = vec![level];
        while levels.last().unwrap().len() > DIGEST_CELLS {
            let cur = levels.last().unwrap();
            let n_dig = cur.len() / DIGEST_CELLS;
            let n_groups = n_dig.div_ceil(arity as usize);
            let w = arity as usize * DIGEST_CELLS;

            let hash_group = |group: usize| -> [Goldilocks; DIGEST_CELLS] {
                let mut st = H::State::default();
                let base = group * w;
                let avail = cur.len().saturating_sub(base).min(w);
                st.as_mut()[..avail].copy_from_slice(&cur[base..base + avail]);
                H::hash(&mut st);
                let mut d = [Goldilocks::ZERO; DIGEST_CELLS];
                d.copy_from_slice(&st.as_ref()[..DIGEST_CELLS]);
                d
            };
            let next = flatten_digests(map_range(n_groups, hash_group));
            levels.push(next);
        }

        Self { arity, levels }
    }

    /// Build the tree by offloading the hashing to the C++ AVX/AVX512/threaded
    /// kernel for the selected hash family, then slicing its flat node buffer
    /// into the same per-level digest layout `new` produces.
    pub fn from_ffi(leaves: &[Vec<Goldilocks>], arity: u64, hash: crate::pcs::MlHashFamily) -> Self {
        use proofman_fields::PrimeField64;
        assert!(!leaves.is_empty());
        let width = leaves[0].len();
        assert!(leaves.iter().all(|l| l.len() == width), "leaves must have uniform width");

        // Row-major, canonical-u64 input for the C++ kernel.
        let mut input = Vec::with_capacity(leaves.len() * width);
        for leaf in leaves {
            input.extend(leaf.iter().map(|v| v.as_canonical_u64()));
        }
        Self::from_flat_u64(&input, width, arity, hash)
    }

    /// [`from_ffi`](Self::from_ffi) over a flat row-major leaf buffer that is
    /// already canonical `u64` (e.g. straight from the C++ NTT) — the C++
    /// kernel hashes it with zero intermediate copies.
    pub fn from_flat_u64(input: &[u64], width: usize, arity: u64, hash: crate::pcs::MlHashFamily) -> Self {
        assert!(width > 0 && !input.is_empty() && input.len().is_multiple_of(width));
        debug_assert_eq!(arity, hash.arity(), "the tree arity is the hash family's");
        let num_rows = (input.len() / width) as u64;

        // Full node buffer (all levels including per-level padding).
        let num_nodes = tree_num_nodes(num_rows, arity);
        let mut nodes = vec![0u64; (num_nodes * DIGEST_CELLS as u64) as usize];
        let merkletree_c = match hash {
            crate::pcs::MlHashFamily::Blake3 => proofman_starks_lib_c::blake3_merkletree_c,
        };
        merkletree_c(nodes.as_mut_ptr(), input.as_ptr(), width as u64, num_rows, arity, 1);

        // Slice the flat buffer into per-level (unpadded) digests — the layout
        // `path`/`root` expect. Mirrors `proofman_fields::partial_merkle_tree`'s walk.
        let cells = |n: u64| (n * DIGEST_CELLS as u64) as usize;
        let digests = |range: core::ops::Range<usize>| nodes[range].iter().map(|&v| Goldilocks::new(v)).collect();
        let mut levels: Vec<Vec<Goldilocks>> = Vec::new();
        let mut pending = num_rows;
        let mut start = 0usize;
        levels.push(digests(start..start + cells(pending)));
        while pending > 1 {
            let extra = (arity - (pending % arity)) % arity;
            let next_n = pending.div_ceil(arity);
            start += cells(pending + extra);
            levels.push(digests(start..start + cells(next_n)));
            pending = next_n;
        }

        Self { arity, levels }
    }

    /// Header for [`read_raw`](Self::read_raw): `[arity, n_levels, len_0, …]`.
    pub(crate) fn raw_header(&self) -> Vec<u64> {
        let mut h = vec![self.arity, self.levels.len() as u64];
        h.extend(self.levels.iter().map(|l| l.len() as u64));
        h
    }

    /// Each level's canonical words, in order (after [`raw_header`](Self::raw_header)).
    pub(crate) fn raw_levels(&self) -> impl Iterator<Item = Vec<u64>> + '_ {
        use proofman_fields::PrimeField64;
        self.levels.iter().map(|l| crate::par::map_slice(l, |v| v.as_canonical_u64()))
    }

    /// Inverse of `raw_header` + `raw_levels`.
    pub(crate) fn read_raw(r: &mut impl std::io::Read) -> std::io::Result<Self> {
        let [arity, n_levels] = <[u64; 2]>::try_from(read_u64s(r, 2)?).unwrap();
        let lens = read_u64s(r, n_levels as usize)?;
        let levels = lens
            .iter()
            .map(|&n| Ok(crate::par::map_slice(&read_u64s(r, n as usize)?, |&v| Goldilocks::new(v))))
            .collect::<std::io::Result<_>>()?;
        Ok(Self { arity, levels })
    }

    pub fn root(&self) -> [Goldilocks; 4] {
        let top = self.levels.last().unwrap();
        [top[0], top[1], top[2], top[3]]
    }

    /// Sibling path for leaf `idx`: per level, the `arity − 1` sibling digests in position order.
    pub fn path(&self, idx: u64) -> Vec<Vec<Goldilocks>> {
        self.path_llv(idx, 0)
    }

    /// [`path`](Self::path) stopping `llv` levels below the root, where the proof's
    /// [`last_level`](Self::last_level) takes over.
    pub fn path_llv(&self, mut idx: u64, llv: usize) -> Vec<Vec<Goldilocks>> {
        let arity = self.arity;
        let n_levels = (self.levels.len() - 1).saturating_sub(llv);
        let mut mp = Vec::with_capacity(n_levels);
        for level in &self.levels[..n_levels] {
            let n_dig = (level.len() / DIGEST_CELLS) as u64;
            let group = idx / arity;
            let pos = idx % arity;
            let mut sibs = Vec::with_capacity((arity as usize - 1) * DIGEST_CELLS);
            for i in 0..arity {
                if i == pos {
                    continue;
                }
                let child = group * arity + i;
                if child < n_dig {
                    let off = (child * DIGEST_CELLS as u64) as usize;
                    sibs.extend_from_slice(&level[off..off + DIGEST_CELLS]);
                } else {
                    sibs.extend_from_slice(&[Goldilocks::ZERO; DIGEST_CELLS]);
                }
            }
            mp.push(sibs);
            idx = group;
        }
        mp
    }

    /// The digests a proof stores `llv` levels below the root (`llv` clamped to the
    /// height); empty when that is 0, as paths then run up to the root.
    pub fn last_level(&self, llv: usize) -> Vec<Goldilocks> {
        let height = self.levels.len() - 1;
        if llv.min(height) == 0 {
            return Vec::new();
        }
        self.levels[height.saturating_sub(llv)].clone()
    }

    pub fn num_leaves(&self) -> usize {
        self.levels[0].len() / DIGEST_CELLS
    }
}

/// Total node count (all levels incl. per-level arity padding) for a tree of
/// `num_leaves` leaves — matches the C++ `getTreeNumElements/HASH_SIZE` and
/// `proofman_fields::partial_merkle_tree` formulas.
fn tree_num_nodes(num_leaves: u64, arity: u64) -> u64 {
    let mut num_nodes = num_leaves;
    let mut level = num_leaves;
    while level > 1 {
        num_nodes += (arity - (level % arity)) % arity;
        let next = level.div_ceil(arity);
        num_nodes += next;
        level = next;
    }
    num_nodes
}

/// Read `n` little-endian `u64`s straight into their buffer.
pub(crate) fn read_u64s(r: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<u64>> {
    let mut v = vec![0u64; n];
    // SAFETY: u64 has no invalid bit patterns and the byte view covers exactly `v`.
    r.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 8) })?;
    v.iter_mut().for_each(|w| *w = u64::from_le(*w));
    Ok(v)
}

/// Write `u64`s little-endian.
pub(crate) fn write_u64s(w: &mut impl std::io::Write, v: &[u64]) -> std::io::Result<()> {
    if cfg!(target_endian = "little") {
        // SAFETY: plain byte view of `v`.
        w.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) })
    } else {
        v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proofman_fields::{partial_merkle_tree, verify_mt, Blake3_8, PrimeField64};
    use rand::{rng, RngExt};

    fn random_leaves(n: usize, len: usize) -> Vec<Vec<Goldilocks>> {
        let mut r = rng();
        (0..n).map(|_| (0..len).map(|_| Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64)).collect()).collect()
    }

    #[test]
    fn root_matches_partial_merkle_tree() {
        for n in [1usize, 3, 4, 16, 21] {
            let leaves = random_leaves(n, 7);
            let tree = MerkleTree::new::<Blake3_8>(&leaves, 2);

            // partial_merkle_tree consumes leaf *digests*
            let mut digests = Vec::with_capacity(n * 4);
            for leaf in &leaves {
                digests.extend_from_slice(&<Blake3_8 as Hash<Goldilocks>>::linear_hash(leaf));
            }
            let expected = partial_merkle_tree::<Goldilocks, Blake3_8>(&digests, n as u64, 2);
            assert_eq!(tree.root(), expected, "n = {n}");
        }
    }

    #[test]
    fn paths_verify_with_verify_mt() {
        let n = 21;
        let leaves = random_leaves(n, 6);
        let tree = MerkleTree::new::<Blake3_8>(&leaves, 2);
        let root = tree.root();
        for idx in [0usize, 1, 5, 15, 20] {
            let mp = tree.path(idx as u64);
            assert!(
                verify_mt::<Goldilocks, Blake3_8, Blake3_8>(&root, &[], &mp.concat(), idx as u64, &leaves[idx], 2, 0),
                "path for leaf {idx} must verify"
            );
            // Wrong leaf data must fail
            let mut bad = leaves[idx].clone();
            bad[0] += Goldilocks::ONE;
            assert!(!verify_mt::<Goldilocks, Blake3_8, Blake3_8>(&root, &[], &mp.concat(), idx as u64, &bad, 2, 0));
        }
    }
}
