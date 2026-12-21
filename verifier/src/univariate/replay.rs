// The Fiat-Shamir transcript as pure functions of the proof: every challenge and query index,
// nothing checked. The verifiers check what these return; the multiproof codec takes the indices.

use alloc::vec::Vec;

use proofman_fields::{Goldilocks, TranscriptLike};

use super::stir::StirParams;
use crate::common::{digest, draw_queries, global_seed, Sponge, E3};

/// Absorb the first four words of `vals`' own transcript state.
fn put_committed<T: TranscriptLike<Goldilocks>>(t: &mut T, vals: &[Goldilocks]) {
    t.put(&digest::<T>(vals));
}

fn flatten(e3s: &[E3]) -> Vec<Goldilocks> {
    e3s.iter().flat_map(|e| e.value).collect()
}

/// What the transcript starts from: a key's constant root, publics and root1, or a basic proof's global challenge
/// (its root1 and stage-1 values are the challenge's to bind).
pub(crate) enum Seed<'a> {
    Key { root_c: &'a [Goldilocks; 4], publics: &'a [Goldilocks] },
    Global { challenge: E3, circuit_type: u64 },
}

/// The shared prefix, as C++ `starkVerify`: per stage s = 2 … n_stages + 1 its challenges, root and `stage_values`
/// (stage, words); then the evals' challenge, the evals and the DEEP challenges. `roots`: root1 … root{n_stages+1}.
pub(crate) fn prefix_transcript<T: TranscriptLike<Goldilocks>>(
    seed: Seed,
    challenge_stages: &[u32],
    roots: &[[Goldilocks; 4]],
    stage_values: &[(u32, &[Goldilocks])],
    evals: &[E3],
) -> (T, Vec<E3>) {
    let mut t = T::new_transcript();
    let mut challenges = Vec::with_capacity(challenge_stages.len());
    let in_stage = |stage: u32| challenge_stages.iter().filter(move |&&s| s == stage).count();
    // the global seed draws stage 2's challenges itself
    let first_drawn = match seed {
        Seed::Key { root_c, publics } => {
            t.put(root_c);
            if !publics.is_empty() {
                put_committed(&mut t, publics);
            }
            t.put(&roots[0]);
            2
        }
        Seed::Global { challenge, circuit_type } => {
            challenges = global_seed(&mut t, &challenge, in_stage(2), circuit_type);
            3
        }
    };
    let mut draw = |t: &mut T, stage: u32| {
        for _ in 0..in_stage(stage) {
            challenges.push(t.squeeze());
        }
    };
    let n_stages = roots.len() as u32 - 1;
    for s in 2..=n_stages + 1 {
        if s >= first_drawn {
            draw(&mut t, s);
        }
        t.put(&roots[s as usize - 1]);
        for (_, words) in stage_values.iter().filter(|(st, _)| *st == s) {
            t.put(words);
        }
    }
    draw(&mut t, n_stages + 2);
    put_committed(&mut t, &flatten(evals));
    draw(&mut t, n_stages + 3);
    (t, challenges)
}

/// The low-degree test's part of the transcript.
pub(crate) enum LdtTranscript {
    Fri(FriTranscript),
    Stir(StirTranscript),
}

pub(crate) struct FriTranscript {
    /// r^fold_i, drawn after f_i's root.
    pub folds: Vec<E3>,
    pub query: E3,
    /// Indices of f₀'s domain.
    pub queries: Vec<u64>,
}

/// FRI after the prefix: the step roots, the final polynomial, then the queries.
pub(crate) fn fri_transcript<T: TranscriptLike<Goldilocks>>(
    t: &mut T,
    roots: &[[Goldilocks; 4]],
    final_pol: &[E3],
    nonce: Goldilocks,
    steps: &[u64],
    n_queries: u64,
) -> FriTranscript {
    let mut folds = Vec::with_capacity(roots.len());
    for root in roots {
        t.put(root);
        folds.push(t.squeeze());
    }
    put_committed(t, &flatten(final_pol));
    let (query, queries) = draw_queries(t, nonce, n_queries, steps[0]);
    FriTranscript { folds, query, queries }
}

pub(crate) struct StirRound {
    pub r_out: E3,
    pub r_fold: E3,
    pub r_comb: E3,
    /// Grinds round i and draws its indices of L_{i−1}.
    pub query: E3,
    pub queries: Vec<u64>,
    pub rho: E3,
}

pub(crate) struct StirTranscript {
    pub r_fold0: E3,
    /// Iterations 1 … M−1.
    pub rounds: Vec<StirRound>,
    pub final_query: E3,
    pub final_queries: Vec<u64>,
}

/// STIR after the prefix, in `stir.hpp`'s order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stir_transcript<T: TranscriptLike<Goldilocks>>(
    t: &mut T,
    params: &StirParams,
    roots: &[[Goldilocks; 4]],
    betas: &[E3],
    ans: &[Vec<E3>],
    shake: &[Vec<E3>],
    final_pol: &[E3],
    nonces: &[u64],
) -> StirTranscript {
    let m = params.m();
    t.put(&roots[0]);
    let r_fold0 = t.squeeze();
    let mut rounds = Vec::with_capacity(m - 1);
    for i in 1..m {
        t.put(&roots[i]);
        let r_out = t.squeeze();
        t.put(&betas[i - 1].value);
        let r_fold = t.squeeze();
        let r_comb = t.squeeze();
        let (query, queries) =
            draw_queries(t, Goldilocks::new(nonces[i - 1]), params.num_queries[i - 1], params.log_domain_sizes[i - 1]);
        t.absorb(&flatten(&ans[i - 1]));
        t.absorb(&flatten(&shake[i - 1]));
        let rho = t.squeeze();
        rounds.push(StirRound { r_out, r_fold, r_comb, query, queries, rho });
    }
    put_committed(t, &flatten(final_pol));
    let (final_query, final_queries) =
        draw_queries(t, Goldilocks::new(nonces[m - 1]), params.num_queries[m - 1], params.log_domain_sizes[m - 1]);
    StirTranscript { r_fold0, rounds, final_query, final_queries }
}
