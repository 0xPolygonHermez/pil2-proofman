//! The LogUp-GKR bus: the fraction tree's shape and the walk's messages.

use alloc::vec::Vec;

use serde::{Deserialize, Serialize};

use super::Ext;

/// Row/term layout of the fraction-tree input: `index = row + t·2^n_bits` over
/// `M = terms.len().next_power_of_two()` terms — term bits in the high
/// variables, so the padded terms (`0/1`) are a virtual tail the prover never stores.
pub fn bus_layout(n_terms: usize) -> (usize, usize) {
    let cap = n_terms.next_power_of_two();
    (cap, cap.trailing_zeros() as usize)
}

/// The walk's steps `(j, a)`: step `(j, a)` reduces a depth-`j` claim to depth `j + a`,
/// merging `2^a` children per node. 4-ary throughout; an odd `n_vars` starts with one
/// binary step.
pub fn gkr_steps(n_vars: usize) -> Vec<(usize, usize)> {
    let mut steps = Vec::with_capacity(n_vars.div_ceil(2));
    let mut j = n_vars % 2;
    if j == 1 {
        steps.push((0, 1));
    }
    while j < n_vars {
        steps.push((j, 2));
        j += 2;
    }
    steps
}

/// Prover messages of the GKR walk over a [`FractionTree`], one entry per [`gkr_steps`] step.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FractionalSumcheckProof {
    /// The output fraction.
    pub p_out: Ext,
    pub q_out: Ext,
    /// `layer_round_polys[i][round] = [h(1), …, h(2^a)]` — Gruen round messages of
    /// step `i = (j, a)` (`j` rounds).
    pub layer_round_polys: Vec<Vec<Vec<Ext>>>,
    /// `layer_claims[i] = [p(0,ρ), …, p(2^a−1,ρ), q(0,ρ), …, q(2^a−1,ρ)]` of the
    /// depth-`j+a` tables at the bound point `ρ` (child `s` of node `x` at `x·2^a + s`).
    pub layer_claims: Vec<Vec<Ext>>,
}

/// The claims the walk terminates in: MLE evaluations of the input
/// numerator/denominator tables at `point`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputClaims {
    pub point: Vec<Ext>,
    pub p: Ext,
    pub q: Ext,
}

/// Prover messages of the bus phase, carried in the proof. The input-layer
/// reduction runs inside the zerocheck sumcheck (`SPEC.md`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BusProof {
    /// The GKR walk over the fraction tree.
    pub fractional: FractionalSumcheckProof,
}
