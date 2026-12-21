//! FRI over the DEEP polynomial f₀.

use alloc::vec::Vec;

use super::info::FriInfo;
use super::layout::{last_level_ok, last_level_words, merkle_proof_levels, sibling_words, Reader};
use super::replay::FriTranscript;
use proofman_fields::{intt_tiny, verify_fold, verify_mt, CubicExtensionField, Field, Goldilocks, Hash};

type E3 = CubicExtensionField<Goldilocks>;

/// FRI's part of a flat proof: the layers after f₀, then the final polynomial and the nonce.
pub(crate) struct FriSection {
    /// Roots of layers 1 … n−1.
    pub roots: Vec<[Goldilocks; 4]>,
    /// `vals[s][q]`: the coset layer `s + 1` opens at query `q`.
    pub vals: Vec<Vec<Vec<Goldilocks>>>,
    /// `siblings[s][q]`: its Merkle path (empty when a multiproof check already proved the leaves).
    pub siblings: Vec<Vec<Vec<Goldilocks>>>,
    pub last_levels: Vec<Vec<Goldilocks>>,
    pub final_pol: Vec<E3>,
    pub nonce: Goldilocks,
}

pub(crate) fn parse_fri_section(r: &mut Reader, fri: &FriInfo, with_siblings: bool) -> FriSection {
    let (steps, n_queries) = (&fri.steps, fri.n_queries as usize);
    let roots = r.roots(steps.len() - 1);
    let (mut vals, mut siblings, mut last_levels) = (Vec::new(), Vec::new(), Vec::new());
    for i in 1..steps.len() {
        vals.push(r.blocks(n_queries, (1 << (steps[i - 1] - steps[i])) * 3, true));
        let n_levels = merkle_proof_levels(steps[i], fri.arity, fri.last_level_verification);
        siblings.push(r.blocks(n_queries, n_levels * sibling_words(fri.arity), with_siblings));
        last_levels.push(r.gl(last_level_words(fri.arity, fri.last_level_verification)));
    }
    let final_pol = r.e3s(1 << steps[steps.len() - 1]);
    let nonce = Goldilocks::new(r.word());
    FriSection { roots, vals, siblings, last_levels, final_pol, nonce }
}

/// FRI after the prefix: the grinding, every fold, each layer's root and the final polynomial's degree. Returns
/// f₀ at each query, for the DEEP check. `proven[s]`: layer `s + 1`'s leaves a multiproof check already proved.
pub(crate) fn fri_verify<LeafHash, CompressionHash, GrindingHash>(
    section: &FriSection,
    fri: &FriInfo,
    n_bits: u64,
    n_bits_ext: u64,
    tr: &FriTranscript,
    proven: Option<&[Vec<u64>]>,
) -> Option<Vec<E3>>
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    let (steps, arity, llv) = (&fri.steps, fri.arity, fri.last_level_verification);
    let n = steps.len();
    // The grinding hash has its own fixed width (e.g. Blake3_8), independent of the transcript/Merkle ones.
    if !proofman_fields::grinding_ok::<Goldilocks, GrindingHash>(&tr.query.value, section.nonce, fri.pow_bits) {
        v_error!("Proof of work verification failed");
        return None;
    }
    if proven.is_some_and(|p| p.len() != n - 1) {
        return None;
    }

    // f_{s+1}'s value at `idx` of domain `s + 1`: from layer s+1's opened coset, or the final polynomial.
    let next_layer = |s: usize, q: usize, idx: u64| -> E3 {
        if s + 1 < n {
            let g = (idx / (1 << steps[s + 1])) as usize * 3;
            let v = &section.vals[s][q];
            CubicExtensionField { value: [v[g], v[g + 1], v[g + 2]] }
        } else {
            section.final_pol[idx as usize]
        }
    };

    let mut f0 = Vec::with_capacity(tr.queries.len());
    for (q, &query) in tr.queries.iter().enumerate() {
        f0.push(next_layer(0, q, query % (1 << steps[0])));
        for s in 0..n - 1 {
            let idx = query % (1 << steps[s + 1]);
            let leaf = &section.vals[s][q];
            let proved = match proven {
                Some(p) => p[s][q] == idx,
                None => verify_mt::<Goldilocks, LeafHash, CompressionHash>(
                    &section.roots[s],
                    &section.last_levels[s],
                    &section.siblings[s][q],
                    idx,
                    leaf,
                    arity,
                    llv,
                ),
            };
            if !proved {
                v_error!("FRI step MT verification failed for query {}", q);
                return None;
            }
            let value = verify_fold(n_bits_ext, steps[s + 1], steps[s], tr.folds[s], idx, leaf);
            if value != next_layer(s + 1, q, idx).value {
                v_error!("FRI folding verification failed at step {} for query {}", s + 1, q);
                return None;
            }
        }
    }

    for s in 0..n - 1 {
        if !last_level_ok::<CompressionHash>(&section.roots[s], &section.last_levels[s], 1 << steps[s + 1], arity, llv)
        {
            v_error!("Stage {} FRI Merkle tree root recomputation failed", s + 1);
            return None;
        }
    }

    // The terminal layer carries 2^terminal_bits evaluations at the committed rate, so the degree bound is
    // 2^(terminal_bits - blowup): refuse a layer smaller than the blowup rather than skip the bound.
    let terminal_bits = steps[n - 1];
    let Some(shift) = terminal_bits.checked_sub(n_bits_ext - n_bits) else {
        v_error!("FRI terminal layer 2^{} is smaller than the blowup 2^{}", terminal_bits, n_bits_ext - n_bits);
        return None;
    };
    let mut coefs: Vec<Goldilocks> = section.final_pol.iter().flat_map(|e| e.value).collect();
    intt_tiny(&mut coefs, terminal_bits as usize, 3);
    if let Some(i) = coefs[3 << shift..].iter().position(|c| *c != Goldilocks::ZERO) {
        v_error!("Final polynomial has non-zero value at index {}", (3 << shift) + i);
        return None;
    }
    Some(f0)
}
