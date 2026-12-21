//! Column order, the opening kernels and the constraint batching weights.

use alloc::vec;
use alloc::vec::Vec;

use super::{Boundary, Ext, MlShape};

/// Global column order used everywhere (commitments, claims matrix, batching):
/// stage-1 witness columns, stage-2 witness columns, …, then const columns.
pub fn global_col(ir: &MlShape, stage: u8, col: u32) -> usize {
    let mut base = 0usize;
    for s in 0..(stage as usize - 1) {
        base += ir.cols_per_stage[s] as usize;
    }
    base + col as usize
}

pub fn global_const_col(ir: &MlShape, col: u32) -> usize {
    ir.total_witness_cols() + col as usize
}

pub fn global_custom_col(ir: &MlShape, commit: u8, col: u32) -> usize {
    let mut base = ir.total_witness_cols() + ir.n_const_cols as usize;
    for c in 0..commit as usize {
        base += ir.custom_commits[c].n_cols as usize;
    }
    base + col as usize
}

/// The kernels of the batched opening, in canonical order: one rotation kernel
/// per opening offset (offset 0 degenerates to `eq(·, λ)`), then one
/// Boolean-point kernel per hypercube corner referenced by boundary constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelSpec {
    /// `K(y) = eq((y − s) mod 2^n, λ)` — discharges `w̃^{(s)}(λ)` claims.
    Rot(i32),
    /// `K(y) = eq(y, bits(row))` — discharges `w(row)` corner claims.
    Point(u64),
}

/// One rotation kernel per opening offset, then the corners the boundary constraints use.
pub fn kernels(shape: &MlShape, first_row: bool, last_row: bool) -> Vec<KernelSpec> {
    let mut kernels: Vec<KernelSpec> = shape.opening_offsets.iter().map(|&s| KernelSpec::Rot(s)).collect();
    if first_row {
        kernels.push(KernelSpec::Point(0));
    }
    if last_row {
        kernels.push(KernelSpec::Point((1u64 << shape.n_bits) - 1));
    }
    kernels
}

/// Position of each `(column, kernel)` claim in the key's claim order.
pub struct ClaimIndex {
    n_kernels: usize,
    slot: Vec<u32>,
}

impl ClaimIndex {
    pub fn new(n_cols: usize, n_kernels: usize, pairs: &[(usize, usize)]) -> Self {
        let mut slot = vec![u32::MAX; n_cols * n_kernels];
        for (i, &(col, k)) in pairs.iter().enumerate() {
            slot[col * n_kernels + k] = i as u32;
        }
        Self { n_kernels, slot }
    }

    /// The claim's position, `None` for an unclaimed pair.
    pub fn find(&self, col: usize, kernel: usize) -> Option<usize> {
        if kernel >= self.n_kernels {
            return None;
        }
        self.slot.get(col * self.n_kernels + kernel).filter(|&&s| s != u32::MAX).map(|&s| s as usize)
    }
}

/// Index of the corner kernel for a boundary.
pub fn kernel_index_of_boundary(ir: &MlShape, kernels: &[KernelSpec], boundary: Boundary) -> usize {
    let n_rows = 1u64 << ir.n_bits;
    let row = match boundary {
        Boundary::FirstRow => 0,
        Boundary::LastRow => n_rows - 1,
        Boundary::EveryRow => unreachable!("EveryRow has no corner kernel"),
    };
    kernels.iter().position(|k| *k == KernelSpec::Point(row)).expect("corner kernel missing")
}

/// Batching weights: `alphas[t] = α^k` for the k-th `EveryRow` constraint,
/// zero for boundary constraints (they are checked at corners instead).
pub fn constraint_weights(boundaries: impl IntoIterator<Item = Boundary>, alpha: Ext) -> Vec<Ext> {
    let mut w = Vec::new();
    let mut cur = Ext::ONE;
    for b in boundaries {
        if b == Boundary::EveryRow {
            w.push(cur);
            cur *= alpha;
        } else {
            w.push(Ext::ZERO);
        }
    }
    w
}
