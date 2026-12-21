//! WHIR multilinear PCS — Arnon, Chiesa, Fenzi, Yogev (2024),
//! "WHIR: Reed–Solomon Proximity Testing with Super-Fast Verification".
//!
//! Proves the single batched evaluation `Φ̃(u) = σ` (`Σ_b Φ(b)·eq(b,u) = σ`)
//! where `Φ = Σ_j δ^j f_j` is the random combination of the
//! committed base-field columns. The opening is a chain of `R` **blocks**; each
//! block runs `k` degree-2 sumcheck rounds (folding `k` variables), then applies
//! the STIR domain-shift and accumulates constraints:
//!
//! - **STIR re-encode.** The folded polynomial `g_i` (the bound MLE) is
//!   re-encoded and committed over a domain **halved only once** (not `2^k`),
//!   so the RS rate drops by `2^{1-k}` each block — the mechanism that lets a
//!   sound protocol use fewer queries at large n. The blowup therefore *grows*
//!   `blowup_i = log_blowup_0 + i·(k-1)`.
//! - **Out-of-domain (OOD) sampling.** One random multilinear point `z_0` per
//!   block; the prover reveals `y_0 = ĝ_i(z_0)`. Kernel: `eq(z_0)`.
//! - **In-domain queries.** `t` field points `z_j` of the previous oracle's
//!   folded domain; `y_j = Fold(f_{i-1}, α⃗)(z_j) = g_i^uni(z_j)`, the
//!   value-to-coefficient univariate eval. Kernel: the **power** kernel
//!   `pow(z_j)[b] = z_j^{index(b)}` (NOT `eq`).
//! - **Step-6 accumulation.** OOD + queries are batched with `γ` powers into the
//!   running weight `W` and claim, so the *next* block's sumcheck enforces them.
//!
//! The weight `W(X⃗) = Σ_terms coeff·kernel(X⃗)` is carried in the degree-2
//! [`ProductOracle`]'s `b` table; the interleaved sumcheck runs continuously
//! over all `n` variables (blocks of `k` + a `n − R·k` tail), ending in the
//! single check `claim == Φ̃(rs)·W(rs)`.
//!
//! Block 1 folds the committed `Φ` (fibre-packed with `k₁`) and checks it, at
//! every queried point, against the stage rows there; queries are drawn over the
//! full domain for that reason. Fold schedule, per-block queries, grinding per
//! phase and `lastLevelVerification` are pinned by the setup in `MlParams`
//! (see `SPEC.md`).

use proofman_fields::Goldilocks;

use crate::encoding::{domain_point, encode_column_ext, encode_columns_rows, encoded_rows_at};
use crate::eq::eq_evals;
use crate::error::MlError;
use crate::hypercube::Ext;
use crate::merkle::MerkleTree;
use crate::sumcheck::{ProductOracle, SumcheckOracle};
use crate::transcript::{Grind, MlTranscript};

use super::common::MlParams;
pub use proofman_verifier::multilinear::{
    fold_leaf_query, whir_check, whir_transcript, block_query_counts, fold_schedule, num_fold_rounds, WhirBlock,
    WhirOpeningProof, WhirOracleOpening, DEFAULT_FOLDING_FACTOR,
};

/// Leading word of a `.mlconst.bin` ("MLCONST2").
const MLCONST_MAGIC: u64 = u64::from_le_bytes(*b"MLCONST2");

/// A WHIR commitment to a matrix: the Merkle tree whose leaf `j` is row `j` of the RS-encoded
/// matrix (all columns at domain point `j`), as the univariate stage trees. The codeword is not
/// kept: the openings re-encode the queried rows from the columns.
pub struct WhirCommitment {
    pub tree: MerkleTree,
}

impl WhirCommitment {
    pub fn root(&self) -> [Goldilocks; 4] {
        self.tree.root()
    }
}

/// The committed batched column `Φ = Σ_j δ^j f_j`: its RS codeword (extension
/// field) packed into `2^{k₁}` fold fibers, the oracle block 1 folds. Its value
/// at a queried point is checked against the stage rows there.
pub struct WhirPhiCommitment {
    pub leaves: Vec<u64>,
    pub leaf_width: usize,
    pub tree: MerkleTree,
    pub k: usize,
}

/// Pack an extension codeword into flat `2^k`-ary Merkle leaves (3 canonical
/// `u64` per value): leaf `j` = `[vals[j + t·half].limbs for t in 0..2^k]`.
fn pack_ext_kary_flat(vals: &[Ext], k: usize) -> (Vec<u64>, usize) {
    use proofman_fields::PrimeField64;
    let group = 1usize << k;
    let half = vals.len() / group;
    let width = group * 3;
    let mut out = vec![0u64; vals.len() * 3];
    crate::par::for_each_chunk_aligned_mut(&mut out, width, |start, chunk| {
        let first = start / width;
        for (local, leaf) in chunk.chunks_exact_mut(width).enumerate() {
            let j = first + local;
            for t in 0..group {
                let v = &vals[j + t * half];
                for (d, limb) in v.value.iter().enumerate() {
                    leaf[3 * t + d] = limb.as_canonical_u64();
                }
            }
        }
    });
    (out, width)
}

/// Pack an extension codeword into per-leaf vectors (test reference for
/// [`pack_ext_kary_flat`]).
#[cfg(test)]
fn pack_ext_kary(vals: &[Ext], k: usize) -> Vec<Vec<Goldilocks>> {
    let group = 1usize << k;
    let half = vals.len() / group;
    crate::par::map_range(half, |j| {
        let mut leaf = Vec::with_capacity(group * 3);
        for t in 0..group {
            leaf.extend_from_slice(&vals[j + t * half].value);
        }
        leaf
    })
}

#[cfg(test)]
fn unpack_ext_kary(leaf: &[Goldilocks], k: usize) -> Vec<Ext> {
    (0..(1usize << k)).map(|t| Ext::from_array(&leaf[3 * t..3 * t + 3])).collect()
}

/// Extension fold fiber from a flat leaf slice (canonical `u64` limbs).
fn unpack_ext_flat(leaf: &[u64], k: usize) -> Vec<Ext> {
    (0..(1usize << k))
        .map(|t| {
            Ext::from_array(&[
                Goldilocks::new(leaf[3 * t]),
                Goldilocks::new(leaf[3 * t + 1]),
                Goldilocks::new(leaf[3 * t + 2]),
            ])
        })
        .collect()
}

/// Fold an extension codeword by `2^k` in one block (used by tests).
#[cfg(test)]
pub(crate) fn fold_codeword_kary(vals: &[Ext], n0_bits: usize, start_level: usize, r: &[Ext]) -> Vec<Ext> {
    let mut cur = vals.to_vec();
    for (i, &ri) in r.iter().enumerate() {
        cur = super::common::fold_codeword(&cur, n0_bits, start_level + i, ri);
    }
    cur
}

/// The WHIR scheme.
pub struct Whir;

impl Whir {
    pub fn commit(columns: &[&[Goldilocks]], params: &MlParams) -> WhirCommitment {
        assert!(!columns.is_empty());
        let n = columns[0].len();
        assert!(columns.iter().all(|c| c.len() == n));
        // Row-major extended matrix straight from the batched C++ NTT: leaf j = row j.
        let rows = encode_columns_rows(columns, params.log_blowup);
        WhirCommitment { tree: MerkleTree::from_flat_u64(&rows, columns.len(), params.hash.arity(), params.hash) }
    }

    pub fn commitment_root(commitment: &WhirCommitment) -> [Goldilocks; 4] {
        commitment.root()
    }

    /// Raw LE `u64`s: `MLCONST_MAGIC`, then the tree.
    pub fn save_commitment(commitment: &WhirCommitment, path: &std::path::Path) -> Result<(), MlError> {
        use crate::merkle::write_u64s;
        let io = |e: std::io::Error| MlError::Io(format!("writing {}: {e}", path.display()));
        let mut w = std::io::BufWriter::new(std::fs::File::create(path).map_err(io)?);
        write_u64s(&mut w, &[MLCONST_MAGIC]).map_err(io)?;
        write_u64s(&mut w, &commitment.tree.raw_header()).map_err(io)?;
        commitment.tree.raw_levels().try_for_each(|l| write_u64s(&mut w, &l)).map_err(io)?;
        std::io::Write::flush(&mut w).map_err(io)
    }

    pub fn load_commitment(path: &std::path::Path) -> Result<WhirCommitment, MlError> {
        let io = |e: std::io::Error| MlError::Io(format!("reading {}: {e}", path.display()));
        let mut r = std::fs::File::open(path).map_err(io)?;
        if crate::merkle::read_u64s(&mut r, 1).map_err(io)? != [MLCONST_MAGIC] {
            return Err(MlError::Io(format!("{}: unknown commitment format (regenerate the setup)", path.display())));
        }
        Ok(WhirCommitment { tree: MerkleTree::read_raw(&mut r).map_err(io)? })
    }

    pub fn commit_batched(phi_table: &[Ext], params: &MlParams) -> WhirPhiCommitment {
        let n = phi_table.len().trailing_zeros() as usize;
        let k = fold_schedule(params, n).expect("invalid fold schedule")[0];
        // Encoding is linear, so this is Σ_j δ^j · (stage codeword j), entry by entry.
        let cw = encode_column_ext(phi_table, params.log_blowup);
        let (leaves, leaf_width) = pack_ext_kary_flat(&cw, k);
        let tree = MerkleTree::from_flat_u64(&leaves, leaf_width, params.hash.arity(), params.hash);
        WhirPhiCommitment { leaves, leaf_width, tree, k }
    }

    pub fn batched_root(commitment: &WhirPhiCommitment) -> [Goldilocks; 4] {
        commitment.tree.root()
    }

    pub fn open(
        params: &MlParams,
        transcript: &mut MlTranscript,
        phi_table: Vec<Ext>,
        point: &[Ext],
        phi: &WhirPhiCommitment,
        matrices: &[&WhirCommitment],
        columns: &[&[&[Goldilocks]]],
    ) -> WhirOpeningProof {
        assert_eq!(columns.len(), matrices.len());
        let n = phi_table.len().trailing_zeros() as usize;
        assert_eq!(point.len(), n);
        let n0_bits = params.n0_bits(n);
        assert!(n0_bits <= 32, "domain 2^{n0_bits} exceeds the 2-adic root table");
        let ks = fold_schedule(params, n).expect("invalid fold schedule");
        assert_eq!(ks[0], phi.k, "Φ was packed for a different first fold");
        let n_rounds = ks.len();
        let fold_vars: usize = ks.iter().sum();
        let schedule = block_query_counts(params, n_rounds).expect("invalid query schedule");
        let (hash, llv) = (params.hash, params.last_level_verification);

        let mut oracle = ProductOracle::new(phi_table, eq_evals(point));
        let mut blocks: Vec<WhirBlock> = Vec::with_capacity(n_rounds);
        let mut final_poly: Vec<Ext> = Vec::new();

        // The oracle `f_{i-1}` that block `i ≥ 2` queries: (flat leaves, leaf width, tree, dom_bits).
        let mut prev_fold: Option<(Vec<u64>, usize, MerkleTree, usize)> = None;

        // Variables folded so far: Σ_{j<i} k_j entering block i.
        let mut folded = 0usize;
        for i in 1..=n_rounds {
            let k = ks[i - 1];
            let prev_dom_bits = if i == 1 { n0_bits } else { prev_fold.as_ref().unwrap().3 };

            // (1) k degree-2 sumcheck rounds, each challenge optionally ground.
            let mut round_polys = Vec::with_capacity(k);
            let mut folding_nonces = Vec::with_capacity(k);
            for r in 0..k {
                let evals = oracle.round_evals();
                transcript.absorb_ext(&evals[1]);
                transcript.absorb_ext(&evals[2]);
                round_polys.push([evals[1], evals[2]]);
                folding_nonces.push(transcript.grind(params.grinding.folding(i - 1, r)));
                let a = transcript.challenge();
                oracle.bind(a);
            }
            folded += k;
            let m_i = n - folded;

            // (2) STIR re-encode + commit f_i (blocks < R), or send final_poly (last).
            let mut ood_answer = None;
            let mut ood_nonce = 0;
            let mut fold_root = None;
            let mut fold_last_level = Vec::new();
            let mut committed: Option<(Vec<u64>, usize, MerkleTree, usize)> = None;
            let mut ood_eq: Option<Vec<Ext>> = None;
            if i < n_rounds {
                let blowup_i = params.log_blowup + (folded - i);
                let cw_i = encode_column_ext(&oracle.a, blowup_i);
                let dom_bits_i = n0_bits - i;
                debug_assert_eq!(cw_i.len(), 1usize << dom_bits_i);
                // The new tree's leaf packing serves block i+1's queries: k_{i+1}.
                let (leaves_i, width_i) = pack_ext_kary_flat(&cw_i, ks[i]);
                let tree_i = MerkleTree::from_flat_u64(&leaves_i, width_i, hash.arity(), hash);
                transcript.absorb_root(&tree_i.root());
                fold_root = Some(tree_i.root());
                fold_last_level = tree_i.last_level(llv);
                // OOD on g_i: evaluate as `Σ_b a(b)·eq(b, z)` so the eq table is
                // shared with the batching step below.
                ood_nonce = transcript.grind(params.grinding.ood(i - 1));
                let z = transcript.challenges(m_i);
                let eqz = eq_evals(&z);
                let y0 = crate::par::map_chunks(oracle.a.len(), |s, e| {
                    let mut acc = Ext::ZERO;
                    for (av, ev) in oracle.a[s..e].iter().zip(eqz[s..e].iter()) {
                        acc += *av * *ev;
                    }
                    acc
                })
                .into_iter()
                .sum::<Ext>();
                transcript.absorb_ext(&y0);
                ood_answer = Some(y0);
                ood_eq = Some(eqz);
                committed = Some((leaves_i, width_i, tree_i, dom_bits_i));
            } else {
                final_poly = oracle.a.clone();
                transcript.absorb_exts(&final_poly);
            }

            // (3) Ground query positions, then the batching randomness γ. Block 1
            // draws over the full domain so the Φ consistency check covers every point.
            let t = schedule[i - 1];
            let fiber_bits = prev_dom_bits - k;
            let q_bits = if i == 1 { prev_dom_bits } else { fiber_bits };
            let (pow_nonce, indices) =
                transcript.grind_queries(params.grinding.queries(i - 1), t as u64, q_bits as u64);
            let gamma = transcript.challenge();
            let fiber_mask = (1u64 << fiber_bits) - 1;
            let positions: Vec<u64> = indices.iter().map(|&x| x & fiber_mask).collect();

            // (4) Openings on f_{i-1}; accumulate the γ-power kernels into `oracle.b`.
            // The matrices' rows are re-encoded here, only at the queried points.
            let mut first_rows: Vec<std::vec::IntoIter<Vec<Goldilocks>>> = if i == 1 {
                columns.iter().map(|cols| encoded_rows_at(cols, params.log_blowup, &indices).into_iter()).collect()
            } else {
                Vec::new()
            };
            let query_openings: Vec<WhirOracleOpening> = indices
                .iter()
                .zip(positions.iter())
                .map(|(&x, &p)| match &prev_fold {
                    None => {
                        let s = p as usize * phi.leaf_width;
                        WhirOracleOpening::First {
                            rows: first_rows.iter_mut().map(|r| r.next().expect("one row per query")).collect(),
                            row_paths: matrices.iter().map(|m| m.tree.path_llv(x, llv)).collect(),
                            phi_leaf: unpack_ext_flat(&phi.leaves[s..s + phi.leaf_width], k),
                            phi_path: phi.tree.path_llv(p, llv),
                        }
                    }
                    Some((leaves, width, tree, _)) => {
                        let s = p as usize * width;
                        WhirOracleOpening::Fold {
                            leaf: unpack_ext_flat(&leaves[s..s + width], k),
                            path: tree.path_llv(p, llv),
                        }
                    }
                })
                .collect();

            // OOD term (γ^1), then query terms (γ^2, γ^3, …) — same power schedule
            // whether or not this block has an OOD (last block skips the γ^1 slot).
            let mut gpow = gamma;
            if let Some(eqz) = &ood_eq {
                crate::par::zip_for_each_mut(&mut oracle.b, eqz, |bv, ev| *bv += gpow * *ev);
            }
            // Query kernels are power tables `pow(z_j)[i] = z_j^i`, so instead of
            // materializing one 2^{m_i} table per query, accumulate all queries
            // into each chunk of `b` directly, advancing `z_j^i` incrementally.
            let query_weights: Vec<(Ext, Ext)> = positions
                .iter()
                .map(|&p| {
                    gpow *= gamma;
                    (gpow, Ext::from_base(domain_point(prev_dom_bits, k, p)))
                })
                .collect();
            if !query_weights.is_empty() {
                crate::par::for_each_chunk_mut(&mut oracle.b, |start, chunk| {
                    for &(w, zj) in &query_weights {
                        let mut zpow = zj.pow(start as u64) * w;
                        for bv in chunk.iter_mut() {
                            *bv += zpow;
                            zpow *= zj;
                        }
                    }
                });
            }

            blocks.push(WhirBlock {
                round_polys,
                folding_nonces,
                fold_root,
                fold_last_level,
                ood_nonce,
                ood_answer,
                pow_nonce,
                query_openings,
            });
            prev_fold = committed;
        }

        // Tail sumcheck rounds on the (already accumulated) oracle.
        let mut tail_round_polys = Vec::with_capacity(n - fold_vars);
        for _ in fold_vars..n {
            let evals = oracle.round_evals();
            transcript.absorb_ext(&evals[1]);
            transcript.absorb_ext(&evals[2]);
            tail_round_polys.push([evals[1], evals[2]]);
            let a = transcript.challenge();
            oracle.bind(a);
        }

        WhirOpeningProof {
            stage_last_levels: matrices.iter().map(|m| m.tree.last_level(llv)).collect(),
            phi_last_level: phi.tree.last_level(llv),
            blocks,
            tail_round_polys,
            final_poly,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypercube::dot_base_ext;
    use crate::pcs::MlHashFamily;
    use proofman_fields::{Field, PrimeField64};
    use rand::{rng, RngExt};

    fn random_col(len: usize) -> Vec<Goldilocks> {
        let mut r = rng();
        (0..len).map(|_| Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64)).collect()
    }

    fn ext(v: u64) -> Ext {
        Ext::from_base(Goldilocks::from_u64(v))
    }

    fn params(log_final: usize, n_queries: usize) -> MlParams {
        MlParams {
            log_blowup: 2,
            n_queries,
            whir_query_schedule: vec![],
            whir_fold_schedule: vec![],
            log_final_poly_len: log_final,
            grinding: Default::default(),
            last_level_verification: 0,
            univariate_skip_bits: 0,
            target_security_bits: 128,
            n_ood_samples: 1,
            hash: MlHashFamily::Blake3,
        }
    }

    /// Everything needed to open and (re-)verify a `Φ̃(u)=σ` statement.
    struct Setup {
        cols: Vec<Vec<Vec<Goldilocks>>>,
        mats: Vec<WhirCommitment>,
        roots: Vec<[Goldilocks; 4]>,
        n_cols: Vec<usize>,
        coeffs: Vec<Ext>,
        claims: Vec<Ext>,
        lambda: Vec<Ext>,
        sigma: Ext,
        phi_table: Vec<Ext>,
        phi: WhirPhiCommitment,
        phi_root: [Goldilocks; 4],
    }

    fn setup(n: usize, stage_cols: &[Vec<Vec<Goldilocks>>], p: &MlParams) -> Setup {
        let mats: Vec<WhirCommitment> = stage_cols
            .iter()
            .map(|cols| Whir::commit(&cols.iter().map(|c| c.as_slice()).collect::<Vec<_>>(), p))
            .collect();
        let all_cols: Vec<&[Goldilocks]> = stage_cols.iter().flatten().map(|c| c.as_slice()).collect();
        let n_cols: Vec<usize> = stage_cols.iter().map(|c| c.len()).collect();
        let roots: Vec<[Goldilocks; 4]> = mats.iter().map(|m| m.root()).collect();

        // Derive λ, claims, δ, σ deterministically from the transcript (as the caller would).
        let mut tp = MlTranscript::new(p.hash);
        for r in &roots {
            tp.absorb_root(r);
        }
        let lambda = tp.challenges(n);
        let kernel = eq_evals(&lambda);
        let claims: Vec<Ext> = all_cols.iter().map(|c| dot_base_ext(c, &kernel)).collect();
        for v in &claims {
            tp.absorb_ext(v);
        }
        let delta = tp.challenge();
        let mut coeffs = Vec::with_capacity(all_cols.len());
        let mut d = Ext::ONE;
        for _ in 0..all_cols.len() {
            coeffs.push(d);
            d *= delta;
        }
        let sigma: Ext = claims.iter().zip(coeffs.iter()).map(|(&v, &c)| v * c).sum();
        let mut phi_table = vec![Ext::ZERO; 1 << n];
        for (col, &c) in all_cols.iter().zip(coeffs.iter()) {
            for (o, &v) in phi_table.iter_mut().zip(col.iter()) {
                *o += c * v;
            }
        }
        let phi = Whir::commit_batched(&phi_table, p);
        let phi_root = Whir::batched_root(&phi);
        Setup {
            cols: stage_cols.to_vec(),
            mats,
            roots,
            n_cols,
            coeffs,
            claims,
            lambda,
            sigma,
            phi_table,
            phi,
            phi_root,
        }
    }

    /// Run `open` with a transcript aligned to `setup`.
    fn open(n: usize, s: &Setup, p: &MlParams) -> WhirOpeningProof {
        let refs: Vec<&WhirCommitment> = s.mats.iter().collect();
        let mut tp = MlTranscript::new(p.hash);
        for r in &s.roots {
            tp.absorb_root(r);
        }
        let _ = tp.challenges(n);
        for v in &s.claims {
            tp.absorb_ext(v);
        }
        let _ = tp.challenge();
        tp.absorb_root(&s.phi_root);
        let cols: Vec<Vec<&[Goldilocks]>> = s.cols.iter().map(|m| m.iter().map(Vec::as_slice).collect()).collect();
        let cols: Vec<&[&[Goldilocks]]> = cols.iter().map(Vec::as_slice).collect();
        Whir::open(p, &mut tp, s.phi_table.clone(), &s.lambda, &s.phi, &refs, &cols)
    }

    /// Verify with a transcript aligned to `setup`, using `sigma` (overridable for tamper tests).
    fn verify(n: usize, s: &Setup, p: &MlParams, proof: &WhirOpeningProof, sigma: Ext) -> Result<Vec<Ext>, MlError> {
        let mut tv = MlTranscript::new(p.hash);
        for r in &s.roots {
            tv.absorb_root(r);
        }
        let _ = tv.challenges(n);
        for v in &s.claims {
            tv.absorb_ext(v);
        }
        let _ = tv.challenge();
        tv.absorb_root(&s.phi_root);
        let ch = whir_transcript(&mut tv, p, n, proof)?;
        whir_check(p, n, sigma, proof, &s.phi_root, &s.roots, &s.n_cols, &s.coeffs, &s.lambda, &ch)
    }

    /// Full roundtrip, two stage matrices, multi-block (n=12, k=4 ⇒ R=2, no tail).
    #[test]
    fn opening_roundtrip_multiround() {
        let n = 12;
        let p = params(4, 8);
        let stage_cols = vec![
            (0..3).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
            (0..2).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
        ];
        let s = setup(n, &stage_cols, &p);
        let proof = open(n, &s, &p);
        let rs = verify(n, &s, &p, &proof, s.sigma).expect("must verify");
        assert_eq!(rs.len(), n);
    }

    /// Roundtrip with a non-empty tail (n=13, k=4 ⇒ R=2, tail = 13−8 = 5 rounds).
    #[test]
    fn opening_roundtrip_with_tail() {
        let n = 13;
        let p = params(1, 8);
        let stage_cols = vec![(0..2).map(|_| random_col(1 << n)).collect::<Vec<_>>()];
        let s = setup(n, &stage_cols, &p);
        let proof = open(n, &s, &p);
        // R = ceil((13-1)/4)=3 clamped to 3*4=12<=13 ⇒ R=3, tail=1.
        let rs = verify(n, &s, &p, &proof, s.sigma).expect("must verify");
        assert_eq!(rs.len(), n);
    }

    /// Roundtrip with a pinned non-uniform fold schedule (and a tail round).
    #[test]
    fn opening_roundtrip_non_uniform_folds() {
        let n = 12;
        let p = MlParams { whir_fold_schedule: vec![4, 3, 2, 2], ..params(4, 8) };
        let stage_cols = vec![
            (0..3).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
            (0..2).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
        ];
        let s = setup(n, &stage_cols, &p);
        let proof = open(n, &s, &p);
        // Σ folds = 11 ⇒ final poly of 2 values, tail = 1 round.
        assert_eq!(proof.blocks.len(), 4);
        assert_eq!(proof.blocks[0].round_polys.len(), 4);
        assert_eq!(proof.blocks[1].round_polys.len(), 3);
        assert_eq!(proof.final_poly.len(), 2);
        let rs = verify(n, &s, &p, &proof, s.sigma).expect("must verify");
        assert_eq!(rs.len(), n);
    }

    /// Roundtrip with a pinned decreasing per-block query schedule.
    #[test]
    fn opening_roundtrip_query_schedule() {
        let n = 12;
        let p =
            MlParams { whir_query_schedule: vec![8, 4, 2, 2], whir_fold_schedule: vec![4, 3, 2, 2], ..params(4, 8) };
        let stage_cols = vec![
            (0..3).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
            (0..2).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
        ];
        let s = setup(n, &stage_cols, &p);
        let proof = open(n, &s, &p);
        assert_eq!(proof.blocks.iter().map(|b| b.query_openings.len()).collect::<Vec<_>>(), vec![8, 4, 2, 2]);
        let rs = verify(n, &s, &p, &proof, s.sigma).expect("must verify");
        assert_eq!(rs.len(), n);
    }

    /// Bad schedules are rejected: wrong length, or a zero-query block.
    #[test]
    fn invalid_query_schedules_rejected() {
        assert!(block_query_counts(&MlParams { whir_query_schedule: vec![8, 4], ..params(4, 8) }, 3).is_err());
        assert!(block_query_counts(&MlParams { whir_query_schedule: vec![8, 4, 0], ..params(4, 8) }, 3).is_err());
        assert_eq!(block_query_counts(&params(4, 8), 3).unwrap(), vec![8, 8, 8]);
    }

    #[test]
    fn wrong_claim_rejected() {
        let n = 12;
        let p = params(4, 8);
        let stage_cols = vec![vec![random_col(1 << n)]];
        let s = setup(n, &stage_cols, &p);
        let proof = open(n, &s, &p);
        assert!(verify(n, &s, &p, &proof, s.sigma + Ext::ONE).is_err(), "inflated claim must fail");
    }

    #[test]
    fn tampered_ood_answer_rejected() {
        let n = 12;
        let p = params(4, 8);
        let stage_cols = vec![vec![random_col(1 << n)]];
        let s = setup(n, &stage_cols, &p);
        let mut proof = open(n, &s, &p);
        assert!(proof.blocks[0].ood_answer.is_some(), "block 0 must have an OOD answer");
        proof.blocks[0].ood_answer = Some(proof.blocks[0].ood_answer.unwrap() + Ext::ONE);
        assert!(verify(n, &s, &p, &proof, s.sigma).is_err(), "tampered OOD must fail");
    }

    #[test]
    fn tampered_round_poly_rejected() {
        let n = 13;
        let p = params(1, 8);
        let stage_cols = vec![vec![random_col(1 << n)]];
        let s = setup(n, &stage_cols, &p);
        // Tamper a block round poly.
        let mut proof = open(n, &s, &p);
        proof.blocks[0].round_polys[0][0] += Ext::ONE;
        assert!(verify(n, &s, &p, &proof, s.sigma).is_err(), "tampered block round poly must fail");
        // Tamper a tail round poly.
        let mut proof2 = open(n, &s, &p);
        assert!(!proof2.tail_round_polys.is_empty(), "config must have a tail");
        proof2.tail_round_polys[0][1] += Ext::ONE;
        assert!(verify(n, &s, &p, &proof2, s.sigma).is_err(), "tampered tail round poly must fail");
    }

    #[test]
    fn tampered_query_opening_rejected() {
        let n = 12;
        let p = params(4, 16);
        let stage_cols = vec![vec![random_col(1 << n)]];
        let s = setup(n, &stage_cols, &p);
        let mut proof = open(n, &s, &p);
        // Mutate a fold-oracle fiber value in block 2's openings (i≥2 ⇒ Fold).
        let b = proof.blocks.len() - 1; // last block queries f_{R-1} (Fold)
        if let WhirOracleOpening::Fold { leaf, .. } = &mut proof.blocks[b].query_openings[0] {
            leaf[0] += Ext::ONE;
        } else {
            panic!("expected a Fold opening in the last block");
        }
        assert!(verify(n, &s, &p, &proof, s.sigma).is_err(), "tampered query opening must fail");
    }

    /// Corrupt a committed stage codeword after honest claims; queries must catch it.
    #[test]
    fn corrupted_codeword_rejected() {
        let n = 10;
        let p = params(4, 32);
        let col = random_col(1 << n);
        let stage_cols = vec![vec![col.clone()]];
        let mut s = setup(n, &stage_cols, &p);
        // Commit (and open) a corrupted column instead: paths verify but the rows disagree with
        // the honest claim and Φ.
        s.cols[0][0].iter_mut().step_by(3).for_each(|v| *v += Goldilocks::ONE);
        s.mats[0] = Whir::commit(&[s.cols[0][0].as_slice()], &p);
        s.roots[0] = s.mats[0].root();
        // Note: `s.phi_table`/claims are the *honest* ones (from the clean columns),
        // so the corrupted commitment must be rejected by the query fold check.
        let proof = open(n, &s, &p);
        assert!(verify(n, &s, &p, &proof, s.sigma).is_err(), "corrupted codeword must fail");
    }

    /// blake3 trees, stored last levels and grinding at every phase.
    #[test]
    fn opening_roundtrip_blake3_llv_grinding() {
        let n = 12;
        let hash = MlHashFamily::Blake3;
        let p = MlParams {
            hash,
            last_level_verification: 3,
            whir_fold_schedule: vec![4, 4, 2],
            whir_query_schedule: vec![9, 5, 3],
            grinding: crate::pcs::MlGrinding {
                batching: 0,
                // The tampered phases grind 20 bits, so a wrong nonce passes with ≤ 2^-20.
                folding: vec![vec![2, 0, 0, 1], vec![0, 3, 0, 0], vec![20, 1]],
                ood: vec![20, 2],
                queries: vec![20, 4, 2],
            },
            ..params(2, 8)
        };
        let stage_cols = vec![
            (0..3).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
            (0..2).map(|_| random_col(1 << n)).collect::<Vec<_>>(),
        ];
        let s = setup(n, &stage_cols, &p);
        let proof = open(n, &s, &p);
        assert!(!proof.stage_last_levels[0].is_empty() && !proof.blocks[0].fold_last_level.is_empty());
        verify(n, &s, &p, &proof, s.sigma).expect("must verify");

        let mut bad = proof.clone();
        bad.stage_last_levels[1][0] += Goldilocks::ONE;
        assert!(verify(n, &s, &p, &bad, s.sigma).is_err(), "{hash:?}: tampered last level must fail");
        let mut bad = proof.clone();
        bad.blocks[0].ood_nonce += 1;
        assert!(verify(n, &s, &p, &bad, s.sigma).is_err(), "{hash:?}: wrong OOD nonce must fail");
        let mut bad = proof.clone();
        bad.blocks[2].folding_nonces[0] += 1;
        assert!(verify(n, &s, &p, &bad, s.sigma).is_err(), "{hash:?}: wrong folding nonce must fail");
        let mut bad = proof.clone();
        bad.blocks[0].pow_nonce += 1;
        assert!(verify(n, &s, &p, &bad, s.sigma).is_err(), "{hash:?}: wrong query nonce must fail");
    }

    /// A Φ committed from the wrong combination is caught by the row consistency check.
    #[test]
    fn inconsistent_phi_rejected() {
        let n = 10;
        let p = params(2, 16);
        let stage_cols = vec![(0..3).map(|_| random_col(1 << n)).collect::<Vec<_>>()];
        let mut s = setup(n, &stage_cols, &p);
        let mut wrong = s.phi_table.clone();
        wrong[5] += Ext::ONE;
        s.phi = Whir::commit_batched(&wrong, &p);
        s.phi_root = Whir::batched_root(&s.phi);
        let proof = open(n, &s, &p);
        let err = verify(n, &s, &p, &proof, s.sigma).expect_err("an inconsistent Φ must fail");
        assert!(format!("{err:?}").contains("disagrees"), "rejected for the wrong reason: {err:?}");
    }

    #[test]
    fn fold_leaf_query_matches_global_kary_fold() {
        for k in 1..=3usize {
            let n = 5;
            let log_blowup = 2;
            let n0_bits = n + log_blowup;
            let col = random_col(1 << n);
            let codeword: Vec<Ext> =
                crate::encoding::encode_column(&col, log_blowup).into_iter().map(Ext::from_base).collect();
            let rs: Vec<Ext> = (0..k).map(|i| ext(3 * i as u64 + 1)).collect();
            let folded = fold_codeword_kary(&codeword, n0_bits, 0, &rs);
            let leaves = pack_ext_kary(&codeword, k);
            assert_eq!(leaves.len(), folded.len());
            for (pos, leaf) in leaves.iter().enumerate() {
                let fiber = unpack_ext_kary(leaf, k);
                let v = fold_leaf_query(&fiber, n0_bits, pos as u64, &rs);
                assert_eq!(v, folded[pos], "k={k} pos={pos}");
            }
        }
    }
}
