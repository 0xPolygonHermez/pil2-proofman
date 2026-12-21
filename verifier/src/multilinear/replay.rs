//! The transcript both sides replay: its seed, the stage-2 challenges and the late values.

use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{Field, Goldilocks, PrimeField64};

use super::{digest, Ext, MlSeed, MlShape, MlTranscript};

/// The transcript up to the stage-2 challenges and the instance's own roots (`SPEC.md` §5),
/// and those challenges in `challenge_stages` order (zero for the other stages).
#[allow(clippy::too_many_arguments)]
pub fn start_transcript(
    ir: &MlShape,
    seed: MlSeed,
    const_root: Option<&[Goldilocks; 4]>,
    custom_roots: &[[Goldilocks; 4]],
    root1: Option<&[Goldilocks; 4]>,
    publics: &[Goldilocks],
    air_values: &[Ext],
    proof_values: &[Ext],
) -> (MlTranscript, Vec<Ext>) {
    let mut t = MlTranscript::new(ir.params.hash);
    match seed {
        MlSeed::Global(global_challenge) => t.absorb_ext(&global_challenge),
        MlSeed::SelfContained => {
            t.absorb_root(const_root.unwrap_or(&[Goldilocks::ZERO; 4]));
            if !publics.is_empty() {
                t.absorb_root(&digest(ir.params.hash, publics));
            }
            if let Some(root) = root1 {
                t.absorb_root(root);
            }
            absorb_by_stage(&mut t, &ir.airvalue_stages, air_values, |st| st == 1);
            absorb_by_stage(&mut t, &ir.proofvalue_stages, proof_values, |st| st == 1);
        }
    }
    let mut challenges = vec![Ext::ZERO; ir.challenge_stages.len()];
    for id in challenge_ids_for_stage(ir, 2) {
        challenges[id] = t.challenge();
    }
    if let MlSeed::Global(_) = seed {
        // Names the air after the challenges every air shares, as `genProof`.
        t.absorb(&[Goldilocks::from_u64(ir.circuit_type)]);
    }
    for root in custom_roots {
        t.absorb_root(root);
    }
    (t, challenges)
}

/// The values no seed binds: air values past stage 1 and every airgroup value (the bus result).
pub fn absorb_late_values(t: &mut MlTranscript, ir: &MlShape, air_values: &[Ext], airgroup_values: &[Ext]) {
    absorb_by_stage(t, &ir.airvalue_stages, air_values, |st| st > 1);
    absorb_by_stage(t, &ir.airgroupvalue_stages, airgroup_values, |_| true);
}

fn absorb_by_stage(t: &mut MlTranscript, stages: &[u8], values: &[Ext], keep: impl Fn(u8) -> bool) {
    for (v, &st) in values.iter().zip(stages) {
        if keep(st) {
            t.absorb_ext(v);
        }
    }
}

/// The stage-2 challenges an instance derives from `global_challenge` (proofman's `set_global_challenge`).
pub fn stage2_challenges(ir: &MlShape, global_challenge: Ext) -> Vec<Ext> {
    start_transcript(ir, MlSeed::Global(global_challenge), None, &[], None, &[], &[], &[]).1
}

/// Indices of the challenges the multilinear protocol actually derives:
/// those of stages `2..=n_stages`. Later stages (quotient/evals/FRI batching)
/// belong to the univariate protocol and stay zero.
pub fn challenge_ids_for_stage(ir: &MlShape, stage: u8) -> impl Iterator<Item = usize> + '_ {
    ir.challenge_stages.iter().enumerate().filter(move |&(_, &st)| st == stage).map(|(i, _)| i)
}

pub fn powers(base: Ext, n: usize) -> Vec<Ext> {
    let mut out = Vec::with_capacity(n);
    let mut cur = Ext::ONE;
    for _ in 0..n {
        out.push(cur);
        cur *= base;
    }
    out
}
