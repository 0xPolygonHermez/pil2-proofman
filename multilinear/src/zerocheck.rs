//! The zerocheck PIOP: Given prismalinear polynomials w_1,...,w_k ∈ F[Z,X₁,...,Xₘ],
//! and constraints C_1,...,C_t, prove that
//!
//! `C_t((w_j^{(s)}(y))_{j,s}) = 0` for all `t` and `y` in the hyperprism `D_m`,
//!
//! This is proven using a sumcheck over `D^m` of the polynomial
//!
//! `G(X) = ∑_{y ∈ D_m} eq(X,y)·Σ_t α^{t-1} C_t((w_j^{(s)}(y))_{j,s})`,
//!
//! where `α` and `r` are random challenges.

use std::collections::{BTreeSet, HashSet};

use crate::eq::{d_subgroup, eq_evals, lagrange_d, rotate_table};
use crate::evaluator::{cone_instrs, eval_instr_list, eval_instrs, operand_eval, LeafSource, Val};
use crate::hypercube::{fold_mle, Ext};
use crate::ir::{AirIr, Boundary, Op, Operand, SrcKind};
use crate::sumcheck::{lagrange_eval, SumcheckOracle};
use proofman_fields::{Field, Goldilocks, PrimeField64};

/// The `(column, offset)` leaf pairs the evaluator actually dereferences:
/// every column operand in the instruction list plus the constraint and
/// bus-term roots (leaf roots bypass the instruction list). Extension-valued
/// operands mark their `dim` consecutive base slots. The oracle materializes
/// (and folds, every round) one table per pair — columns never read at an
/// offset get no table there.
pub fn referenced_leaves(ir: &AirIr) -> HashSet<(SrcKind, u32, i32)> {
    let mut set = HashSet::new();
    let mut mark = |op: &Operand| {
        if matches!(op.kind, SrcKind::Witness { .. } | SrcKind::Const | SrcKind::Custom { .. }) {
            for k in 0..op.dim as u32 {
                set.insert((op.kind, op.idx + k, op.row_offset));
            }
        }
    };
    for instr in &ir.instrs {
        mark(&instr.a);
        mark(&instr.b);
    }
    for c in &ir.constraints {
        mark(&c.root);
    }
    if let Some(bus) = &ir.bus {
        for t in bus.terms.iter().chain(bus.scalar_terms.iter()) {
            mark(&t.num);
            mark(&t.den);
        }
    }
    set
}

/// Global column order used everywhere (commitments, claims matrix, batching):
/// stage-1 witness columns, stage-2 witness columns, …, then const columns.
pub fn global_col(ir: &AirIr, stage: u8, col: u32) -> usize {
    let mut base = 0usize;
    for s in 0..(stage as usize - 1) {
        base += ir.cols_per_stage[s] as usize;
    }
    base + col as usize
}

pub fn global_const_col(ir: &AirIr, col: u32) -> usize {
    ir.total_witness_cols() + col as usize
}

pub fn global_custom_col(ir: &AirIr, commit: u8, col: u32) -> usize {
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

pub fn build_kernels(ir: &AirIr) -> Vec<KernelSpec> {
    let n_rows = 1u64 << ir.n_bits;
    let mut kernels: Vec<KernelSpec> = ir.opening_offsets.iter().map(|&s| KernelSpec::Rot(s)).collect();
    if ir.constraints.iter().any(|c| c.boundary == Boundary::FirstRow) {
        kernels.push(KernelSpec::Point(0));
    }
    if ir.constraints.iter().any(|c| c.boundary == Boundary::LastRow) {
        kernels.push(KernelSpec::Point(n_rows - 1));
    }
    kernels
}

/// Global column of a column operand; `None` for every other operand kind.
fn leaf_col(ir: &AirIr, kind: SrcKind, idx: u32) -> Option<usize> {
    match kind {
        SrcKind::Witness { stage } => Some(global_col(ir, stage, idx)),
        SrcKind::Const => Some(global_const_col(ir, idx)),
        SrcKind::Custom { commit } => Some(global_custom_col(ir, commit, idx)),
        _ => None,
    }
}

/// Column slots of every column leaf in `root`'s dependency cone.
fn cone_cols(ir: &AirIr, root: &Operand, out: &mut BTreeSet<usize>) {
    let mut add = |op: &Operand| {
        if let Some(c) = leaf_col(ir, op.kind, op.idx) {
            out.extend(c..c + op.dim as usize);
        }
    };
    add(root);
    for i in cone_instrs(ir, [root]) {
        let instr = &ir.instrs[i];
        add(&instr.a);
        if instr.op != Op::Neg {
            add(&instr.b);
        }
    }
}

/// The `(column, kernel)` claims a proof sends, kernel-major then by column: every leaf the
/// zerocheck and bus read at its offset, and each boundary constraint's cone at its corner.
pub fn claim_pairs(ir: &AirIr) -> Vec<(usize, usize)> {
    let kernels = build_kernels(ir);
    let mut set = BTreeSet::new();
    for (kind, idx, off) in referenced_leaves(ir) {
        let col = leaf_col(ir, kind, idx).expect("referenced leaves are columns");
        set.insert((kernel_index_of_offset(ir, off), col));
    }
    for c in ir.constraints.iter().filter(|c| c.boundary != Boundary::EveryRow) {
        let k = kernel_index_of_boundary(ir, &kernels, c.boundary);
        let mut cols = BTreeSet::new();
        cone_cols(ir, &c.root, &mut cols);
        set.extend(cols.into_iter().map(|col| (k, col)));
    }
    set.into_iter().map(|(k, col)| (col, k)).collect()
}

/// Position of each `(column, kernel)` claim in [`claim_pairs`] order.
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

    /// The claim's position; the pair must be one [`claim_pairs`] lists.
    pub fn get(&self, col: usize, kernel: usize) -> usize {
        let s = self.slot[col * self.n_kernels + kernel];
        assert!(s != u32::MAX, "claim (column {col}, kernel {kernel}) is not sent");
        s as usize
    }
}

/// Round degree of the fused zerocheck + bus-input sumcheck.
pub fn piop_degree(ir: &AirIr) -> usize {
    let d = ir.max_constraint_degree as usize;
    ir.bus.as_ref().map_or(d, |b| d.max((b.max_term_degree as usize).max(1)))
}

/// Index of the kernel discharging offset-`s` claims.
pub fn kernel_index_of_offset(ir: &AirIr, offset: i32) -> usize {
    ir.offset_index(offset).expect("offset not in opening_offsets")
}

/// Index of the corner kernel for a boundary.
pub fn kernel_index_of_boundary(ir: &AirIr, kernels: &[KernelSpec], boundary: Boundary) -> usize {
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
pub fn constraint_weights(ir: &AirIr, alpha: Ext) -> Vec<Ext> {
    let mut w = Vec::with_capacity(ir.constraints.len());
    let mut cur = Ext::ONE;
    for c in &ir.constraints {
        if c.boundary == Boundary::EveryRow {
            w.push(cur);
            cur *= alpha;
        } else {
            w.push(Ext::ZERO);
        }
    }
    w
}

/// Prover-side oracle for eq-weighted sumchecks of batched IR expressions:
/// `G(X) = eq(r,X) · Σ_t w_t · E_t(X)` for weighted root operands `(E_t, w_t)`.
/// The zerocheck instantiates it with `(C_t, α^t)` over the constraints, plus the
/// LogUp-GKR input layer's numerators/denominators weighted by `β` and the term eq table.
///
/// Keeps one extension-field table per `(column, offset)` leaf.
/// All tables fold together each round.
pub struct ZerocheckOracle<'a> {
    ir: &'a AirIr,
    /// One table per *referenced* `(column, offset)` leaf (see
    /// [`referenced_leaves`]). Base-field until the first `bind`, then
    /// extension-field — so the dominant first round runs over `Goldilocks`.
    tables: Tables,
    /// `[stage-1][col][offset_idx]` → index into `tables` (`None` = leaf never
    /// dereferenced, no table built).
    wtn_index: Vec<Vec<Vec<Option<usize>>>>,
    /// `[col][offset_idx]` → index into `tables`.
    const_index: Vec<Vec<Option<usize>>>,
    /// `[commit][col][offset_idx]` → index into `tables`.
    custom_index: Vec<Vec<Vec<Option<usize>>>>,
    eq_suffix: Vec<Ext>,
    publics: Vec<Goldilocks>,
    challenges: Vec<Ext>,
    air_values: Vec<Ext>,
    airgroup_values: Vec<Ext>,
    proof_values: Vec<Ext>,
    /// Weighted root operands `(E_t, w_t)`; zero weights are dropped.
    roots: Vec<(Operand, Ext)>,
    /// `roots[..vanishing]` vanish on every row; the rest (bus terms) need `D` evaluated.
    vanishing: usize,
    /// Degree bound of the batched expression (= round-polynomial degree of
    /// the non-eq factor).
    degree: usize,
    rounds_left: usize,
    skip_bits: usize,
}

/// The `(column, offset)` leaf tables, base-field before the first `bind` and
/// extension-field after (folding by an extension challenge promotes them).
enum Tables {
    Base(Vec<Vec<Goldilocks>>),
    Ext(Vec<Vec<Ext>>),
}

impl Tables {
    #[inline]
    fn n_tables(&self) -> usize {
        match self {
            Tables::Base(t) => t.len(),
            Tables::Ext(t) => t.len(),
        }
    }
    /// Leaf value of table `k` at hypercube index `i`.
    #[inline]
    fn val(&self, k: usize, i: usize) -> Val {
        match self {
            Tables::Base(t) => Val::B(t[k][i]),
            Tables::Ext(t) => Val::E(t[k][i]),
        }
    }
}

struct TablePoint<'o> {
    ir: &'o AirIr,
    wtn_index: &'o [Vec<Vec<Option<usize>>>],
    const_index: &'o [Vec<Option<usize>>],
    custom_index: &'o [Vec<Vec<Option<usize>>>],
    vals: &'o [Val],
    publics: &'o [Goldilocks],
    challenges: &'o [Ext],
    air_values: &'o [Ext],
    airgroup_values: &'o [Ext],
    proof_values: &'o [Ext],
}

impl LeafSource for TablePoint<'_> {
    fn witness(&self, stage: u8, col: u32, row_offset: i32) -> Val {
        let o = self.ir.offset_index(row_offset).expect("unknown offset");
        self.vals[self.wtn_index[stage as usize - 1][col as usize][o].expect("unreferenced witness leaf")]
    }
    fn constant(&self, col: u32, row_offset: i32) -> Val {
        let o = self.ir.offset_index(row_offset).expect("unknown offset");
        self.vals[self.const_index[col as usize][o].expect("unreferenced const leaf")]
    }
    fn public(&self, idx: u32) -> Val {
        Val::B(self.publics[idx as usize])
    }
    fn challenge(&self, idx: u32) -> Val {
        Val::E(self.challenges[idx as usize])
    }
    fn air_value(&self, idx: u32) -> Val {
        Val::E(self.air_values[idx as usize])
    }
    fn airgroup_value(&self, idx: u32) -> Val {
        Val::E(self.airgroup_values[idx as usize])
    }
    fn proof_value(&self, idx: u32) -> Val {
        Val::E(self.proof_values[idx as usize])
    }
    fn custom(&self, commit: u8, col: u32, row_offset: i32) -> Val {
        let o = self.ir.offset_index(row_offset).expect("unknown offset");
        self.vals[self.custom_index[commit as usize][col as usize][o].expect("unreferenced custom leaf")]
    }
}

impl<'a> ZerocheckOracle<'a> {
    /// The zerocheck instance: roots are the `EveryRow` constraints weighted
    /// by powers of `alpha`.
    /// The batched every-row constraint roots, weighted by powers of `alpha`.
    pub fn constraint_roots(ir: &AirIr, alpha: Ext) -> Vec<(Operand, Ext)> {
        ir.constraints
            .iter()
            .zip(constraint_weights(ir, alpha))
            .filter(|(_, w)| !w.is_zero())
            .map(|(c, w)| (c.root, w))
            .collect()
    }

    /// Append roots that need not vanish row by row (the bus input terms).
    pub fn push_live_roots(&mut self, roots: impl IntoIterator<Item = (Operand, Ext)>) {
        self.roots.extend(roots);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ir: &'a AirIr,
        witness: &[Vec<Vec<Goldilocks>>],
        consts: &[Vec<Goldilocks>],
        customs: &[Vec<Vec<Goldilocks>>],
        publics: &[Goldilocks],
        challenges: &[Ext],
        air_values: &[Ext],
        airgroup_values: &[Ext],
        proof_values: &[Ext],
        r: &[Ext],
        alpha: Ext,
        skip_bits: usize,
    ) -> Self {
        let roots = Self::constraint_roots(ir, alpha);
        Self::with_roots(
            ir,
            witness,
            consts,
            customs,
            publics,
            challenges,
            air_values,
            airgroup_values,
            proof_values,
            r,
            roots,
            ir.max_constraint_degree as usize,
            skip_bits,
        )
    }

    /// Generic instance over arbitrary weighted root operands of degree bound
    /// `degree`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_roots(
        ir: &'a AirIr,
        witness: &[Vec<Vec<Goldilocks>>],
        consts: &[Vec<Goldilocks>],
        customs: &[Vec<Vec<Goldilocks>>],
        publics: &[Goldilocks],
        challenges: &[Ext],
        air_values: &[Ext],
        airgroup_values: &[Ext],
        proof_values: &[Ext],
        r: &[Ext],
        roots: Vec<(Operand, Ext)>,
        degree: usize,
        skip_bits: usize,
    ) -> Self {
        // Tables over which constraints are defined — only the (column, offset)
        // pairs the evaluator actually dereferences get a table (and a fold
        // per round).
        let refs = referenced_leaves(ir);
        let mut tables: Vec<Vec<Goldilocks>> = Vec::new();

        let mut make_tables = |kind: SrcKind, col_idx: u32, col: &[Goldilocks]| -> Vec<Option<usize>> {
            ir.opening_offsets
                .iter()
                .map(|&s| {
                    if !refs.contains(&(kind, col_idx, s)) {
                        return None;
                    }
                    let table = if s == 0 { col.to_vec() } else { rotate_shifted(col, s) };
                    tables.push(table);
                    Some(tables.len() - 1)
                })
                .collect()
        };

        let mut wtn_index = Vec::with_capacity(witness.len());
        for (stage_idx, stage_cols) in witness.iter().enumerate() {
            let stage = stage_idx as u8 + 1;
            wtn_index.push(
                stage_cols
                    .iter()
                    .enumerate()
                    .map(|(c, col)| make_tables(SrcKind::Witness { stage }, c as u32, col))
                    .collect::<Vec<_>>(),
            );
        }
        let const_index: Vec<Vec<Option<usize>>> =
            consts.iter().enumerate().map(|(c, col)| make_tables(SrcKind::Const, c as u32, col)).collect();
        let custom_index: Vec<Vec<Vec<Option<usize>>>> = customs
            .iter()
            .enumerate()
            .map(|(commit, cols)| {
                cols.iter()
                    .enumerate()
                    .map(|(c, col)| make_tables(SrcKind::Custom { commit: commit as u8 }, c as u32, col))
                    .collect()
            })
            .collect();

        // Compute eq(x, r_{l+1..m}):
        //      - skip_bits = 0: the first round binds one variable, so drop r₁ → eq over r_{2..m}
        //      - skip_bits = l: round 0 sums over the whole suffix weighted by eq(x, r_{l+1..m}), so keep the full suffix eq.
        let eq_suffix = if skip_bits == 0 { eq_evals(&r[1..]) } else { eq_evals(&r[skip_bits..]) };

        Self {
            ir,
            tables: Tables::Base(tables),
            wtn_index,
            const_index,
            custom_index,
            eq_suffix,
            publics: publics.to_vec(),
            challenges: challenges.to_vec(),
            air_values: air_values.to_vec(),
            airgroup_values: airgroup_values.to_vec(),
            proof_values: proof_values.to_vec(),
            vanishing: roots.len(),
            roots,
            degree,
            rounds_left: ir.n_bits as usize,
            skip_bits,
        }
    }

    /// Univariate-skip round 0: the polynomial `g(X) = Σ_y C̃(X,y)·eq(y, r_{l+1..m})` of
    /// degree `d·(2^l − 1)`, as its evaluations at `Z = 0, 1, …, deg`.
    ///
    /// On the `2^l` points of `D` the constraints vanish for a satisfying witness, so only the
    /// live (bus) roots are evaluated there; the remaining nodes are base-field coset points,
    /// so each column's `D`-lift stays in the base field and the IR runs in base arithmetic.
    pub fn skip_round_evals(&self) -> Vec<Ext> {
        let l = self.skip_bits;
        debug_assert!(l > 0);
        let np = 1usize << l; // |D|
        let d = self.degree;
        let n_pts = d * (np - 1) + 1; // deg(v) + 1
        let nx = self.eq_suffix.len(); // 2^{m-l}
        let base = match &self.tables {
            Tables::Base(t) => t,
            Tables::Ext(_) => panic!("skip_round_evals must run before any bind"),
        };
        let n_tables = base.len();

        let d_pts = d_subgroup(l);
        let extra_nodes = skip_nodes(l, n_pts - np);
        // Lagrange weights over D at the coset nodes: base-field points, so base-field weights.
        let lags_base: Vec<Vec<Goldilocks>> =
            extra_nodes.iter().map(|&z| lagrange_d(l, z).iter().map(|e| e.value[0]).collect()).collect();

        let partials = crate::par::map_chunks(nx, |start, end| {
            let mut acc = vec![Ext::ZERO; lags_base.len()];
            let mut vals = vec![Val::zero(); n_tables];
            let mut temps: Vec<Val> = Vec::new();
            for x in start..end {
                for (k, acc_k) in acc.iter_mut().enumerate() {
                    for (t, table) in base.iter().enumerate() {
                        let row = &table[x * np..(x + 1) * np];
                        let mut a = Goldilocks::ZERO;
                        for (p, &lp) in lags_base[k].iter().enumerate() {
                            a += lp * row[p];
                        }
                        vals[t] = Val::B(a);
                    }
                    let src = self.table_point(&vals);
                    eval_instrs(self.ir, &src, &mut temps);
                    let mut c = Val::zero();
                    for (root, w) in &self.roots {
                        c = c + Val::E(*w) * operand_eval(self.ir, &src, &temps, root);
                    }
                    *acc_k += self.eq_suffix[x] * c.to_ext();
                }
            }
            acc
        });
        let mut evaluated = vec![Ext::ZERO; lags_base.len()];
        for partial in partials {
            for (e, p) in evaluated.iter_mut().zip(partial.iter()) {
                *e += *p;
            }
        }
        // The constraints vanish on D for a satisfying witness; the live roots do not.
        let mut node_vals = self.live_d_values();
        node_vals.extend_from_slice(&evaluated);

        // Resample onto Z = 0..deg (the format the verifier interpolates).
        let mut nodes: Vec<Ext> = d_pts.iter().map(|&dp| Ext::from_base(dp)).collect();
        nodes.extend_from_slice(&extra_nodes);
        (0..n_pts).map(|k| lagrange_eval(&nodes, &node_vals, Ext::from_base(Goldilocks::from_u64(k as u64)))).collect()
    }

    /// `Σ_x eq(x, r_{l+1..m})·Σ_live w·root(p, x)` at each `p ∈ D`, where the lift is the row itself.
    fn live_d_values(&self) -> Vec<Ext> {
        let np = 1usize << self.skip_bits;
        let live = &self.roots[self.vanishing..];
        if live.is_empty() {
            return vec![Ext::ZERO; np];
        }
        let base = match &self.tables {
            Tables::Base(t) => t,
            Tables::Ext(_) => panic!("skip_round_evals must run before any bind"),
        };
        let cone = cone_instrs(self.ir, live.iter().map(|(op, _)| op));
        let partials = crate::par::map_chunks(self.eq_suffix.len(), |start, end| {
            let mut acc = vec![Ext::ZERO; np];
            let mut vals = vec![Val::zero(); base.len()];
            let mut temps: Vec<Val> = Vec::new();
            for x in start..end {
                for (p, acc_p) in acc.iter_mut().enumerate() {
                    for (t, table) in base.iter().enumerate() {
                        vals[t] = Val::B(table[x * np + p]);
                    }
                    let src = self.table_point(&vals);
                    eval_instr_list(self.ir, &src, &mut temps, &cone);
                    let mut c = Val::zero();
                    for (root, w) in live {
                        c = c + Val::E(*w) * operand_eval(self.ir, &src, &temps, root);
                    }
                    *acc_p += self.eq_suffix[x] * c.to_ext();
                }
            }
            acc
        });
        let mut out = vec![Ext::ZERO; np];
        for partial in partials {
            for (o, p) in out.iter_mut().zip(partial.iter()) {
                *o += *p;
            }
        }
        out
    }

    /// Bind the univariate-skip block to `γ`: collapse the first `l` variables of
    /// every leaf table via its Lagrange lift over `D` at `γ`, leaving extension
    /// tables over the `m−l` suffix variables; the remaining rounds are ordinary
    /// rounds over `r_{l+1..m}`.
    pub fn skip_bind(&mut self, gamma: Ext) {
        let l = self.skip_bits;
        let np = 1usize << l;
        let lag = lagrange_d(l, gamma);
        let base = match &self.tables {
            Tables::Base(t) => t,
            Tables::Ext(_) => panic!("skip_bind must run before any other bind"),
        };
        let ext: Vec<Vec<Ext>> = base
            .iter()
            .map(|table| {
                let nx = table.len() / np;
                (0..nx)
                    .map(|x| {
                        let mut acc = Ext::ZERO;
                        for (p, &lp) in lag.iter().enumerate() {
                            acc += lp * table[p + x * np];
                        }
                        acc
                    })
                    .collect()
            })
            .collect();
        self.tables = Tables::Ext(ext);
        // eq_suffix = eq(·, r_{l..m}); fold once → eq(·, r_{l+1..m}) for the first
        // suffix Gruen round (valid since (1−r)+r = 1, independent of γ).
        let half = self.eq_suffix.len() / 2;
        for j in 0..half {
            self.eq_suffix[j] = self.eq_suffix[2 * j] + self.eq_suffix[2 * j + 1];
        }
        self.eq_suffix.truncate(half);
        self.rounds_left = self.ir.n_bits as usize - l;
    }

    fn table_point<'s>(&'s self, vals: &'s [Val]) -> TablePoint<'s> {
        TablePoint {
            ir: self.ir,
            wtn_index: &self.wtn_index,
            const_index: &self.const_index,
            custom_index: &self.custom_index,
            vals,
            publics: &self.publics,
            challenges: &self.challenges,
            air_values: &self.air_values,
            airgroup_values: &self.airgroup_values,
            proof_values: &self.proof_values,
        }
    }
}

/// The shifted column as a table: `out[i] = col[(i + s) mod n]`.
fn rotate_shifted(col: &[Goldilocks], s: i32) -> Vec<Goldilocks> {
    // rotate_table computes out[y] = table[(y − s) mod n], so negate.
    rotate_table(col, -(s as i64))
}

/// `n` distinct extra interpolation nodes for the univariate-skip round polynomial over
/// `D = <ω>`, `|D| = 2^l`, `ω = 2^(192/2^l)`: node `k` is `2^(c+1)·ω^i` (`c = k / 2^l`,
/// `i = k mod 2^l`), whole cosets of `D` whose points are all powers of two, so a GPU can
/// extend each leaf with an iNTT plus shifted NTTs that only shift. The nodes are
/// prover-internal (the round is sent at `Z = 0..deg`); past the cosets that exist
/// (`2^c ∉ D` needs `c mod 192/2^l ≠ 0`) a `SHIFT` coset is used instead.
fn skip_nodes(l: usize, n: usize) -> Vec<Ext> {
    let np = 1usize << l;
    let period = 192 / np; // 2^e ∈ D ⟺ period | e
    if n.div_ceil(np) < period {
        let two = Goldilocks::new(2);
        return (0..n).map(|k| Ext::from_base(pow_u64(two, (k / np + 1 + (k % np) * period) as u64))).collect();
    }
    let bits = (n as u64).next_power_of_two().trailing_zeros() as usize;
    let omega = Goldilocks::new(Goldilocks::W[bits]);
    let mut cur = Goldilocks::new(Goldilocks::SHIFT);
    (0..n)
        .map(|_| {
            let z = Ext::from_base(cur);
            cur *= omega;
            z
        })
        .collect()
}

fn pow_u64(mut b: Goldilocks, mut e: u64) -> Goldilocks {
    let mut r = Goldilocks::ONE;
    while e > 0 {
        if e & 1 == 1 {
            r *= b;
        }
        b *= b;
        e >>= 1;
    }
    r
}

impl SumcheckOracle for ZerocheckOracle<'_> {
    fn num_rounds(&self) -> usize {
        self.rounds_left
    }

    fn round_degree(&self) -> usize {
        self.degree
    }

    fn round_evals(&self) -> Vec<Ext> {
        let n_evals = self.round_degree() + 1;
        let half = self.eq_suffix.len();
        let n_tables = self.tables.n_tables();

        // Parallel reduction over hypercube pairs: each chunk accumulates its
        // own `g` with private scratch buffers, partials are summed at the end.
        let partials = crate::par::map_chunks(half, |start, end| {
            let mut g = vec![Ext::ZERO; n_evals];
            let mut vals = vec![Val::zero(); n_tables];
            let mut diffs = vec![Val::zero(); n_tables];
            let mut temps: Vec<Val> = Vec::new();

            for j in start..end {
                for k in 0..n_tables {
                    let v0 = self.tables.val(k, 2 * j);
                    vals[k] = v0;
                    diffs[k] = self.tables.val(k, 2 * j + 1) - v0;
                }

                let w = self.eq_suffix[j];
                for (x, gx) in g.iter_mut().enumerate() {
                    if x > 0 {
                        for (v, d) in vals.iter_mut().zip(diffs.iter()) {
                            *v = *v + *d;
                        }
                    }
                    let src = TablePoint {
                        ir: self.ir,
                        wtn_index: &self.wtn_index,
                        const_index: &self.const_index,
                        custom_index: &self.custom_index,
                        vals: &vals,
                        publics: &self.publics,
                        challenges: &self.challenges,
                        air_values: &self.air_values,
                        airgroup_values: &self.airgroup_values,
                        proof_values: &self.proof_values,
                    };
                    eval_instrs(self.ir, &src, &mut temps);
                    let mut c = Val::zero();
                    for (root, wt) in &self.roots {
                        c = c + Val::E(*wt) * operand_eval(self.ir, &src, &temps, root);
                    }
                    *gx += (Val::E(w) * c).to_ext();
                }
            }
            g
        });

        let mut g = vec![Ext::ZERO; n_evals];
        for partial in partials {
            for (gx, p) in g.iter_mut().zip(partial.iter()) {
                *gx += *p;
            }
        }
        g
    }

    fn bind(&mut self, r: Ext) {
        match &mut self.tables {
            // First bind: folding base tables by an extension challenge yields
            // extension tables (`e0 + r·(e1−e0)`), so subsequent rounds run in `Ext`.
            // Each table folds sequentially (streaming, memory-bound); tables
            // fold in parallel.
            Tables::Base(base) => {
                let ext: Vec<Vec<Ext>> = crate::par::map_slice(base, |t| {
                    let half = t.len() / 2;
                    (0..half).map(|i| Ext::from_base(t[2 * i]) + r * (t[2 * i + 1] - t[2 * i])).collect()
                });
                self.tables = Tables::Ext(ext);
            }
            Tables::Ext(ext) => {
                let work = ext.iter().map(|t| t.len()).sum();
                crate::par::for_each_mut(ext, work, |t| fold_mle(t, r));
            }
        }
        // The suffix eq shrinks by one variable per round
        let half = self.eq_suffix.len() / 2;
        for j in 0..half {
            self.eq_suffix[j] = self.eq_suffix[2 * j] + self.eq_suffix[2 * j + 1];
        }
        self.eq_suffix.truncate(half);
        self.rounds_left -= 1;
    }
}

/// Verifier-side leaf source: reads the claimed openings matrix
/// (`claims[global_col][kernel]`), mapping a column's row offset to its
/// rotation kernel. Used for the final `G(λ)` consistency check.
pub struct ClaimsAtPoint<'a> {
    pub ir: &'a AirIr,
    pub claims: &'a [Ext],
    pub index: &'a ClaimIndex,
    pub publics: &'a [Ext],
    pub challenges: &'a [Ext],
    pub air_values: &'a [Ext],
    pub airgroup_values: &'a [Ext],
    pub proof_values: &'a [Ext],
}

impl LeafSource for ClaimsAtPoint<'_> {
    fn witness(&self, stage: u8, col: u32, row_offset: i32) -> Val {
        Val::E(
            self.claims[self.index.get(global_col(self.ir, stage, col), kernel_index_of_offset(self.ir, row_offset))],
        )
    }
    fn constant(&self, col: u32, row_offset: i32) -> Val {
        Val::E(self.claims[self.index.get(global_const_col(self.ir, col), kernel_index_of_offset(self.ir, row_offset))])
    }
    fn public(&self, idx: u32) -> Val {
        Val::E(self.publics[idx as usize])
    }
    fn challenge(&self, idx: u32) -> Val {
        Val::E(self.challenges[idx as usize])
    }
    fn air_value(&self, idx: u32) -> Val {
        Val::E(self.air_values[idx as usize])
    }
    fn airgroup_value(&self, idx: u32) -> Val {
        Val::E(self.airgroup_values[idx as usize])
    }
    fn proof_value(&self, idx: u32) -> Val {
        Val::E(self.proof_values[idx as usize])
    }
    fn custom(&self, commit: u8, col: u32, row_offset: i32) -> Val {
        Val::E(
            self.claims
                [self.index.get(global_custom_col(self.ir, commit, col), kernel_index_of_offset(self.ir, row_offset))],
        )
    }
}

/// Verifier-side leaf source for boundary (corner) checks: every column
/// operand reads the corner kernel's claim. Boundary constraints must not
/// reference shifted columns (enforced at IR-compilation time).
pub struct ClaimsAtCorner<'a> {
    pub ir: &'a AirIr,
    pub claims: &'a [Ext],
    pub index: &'a ClaimIndex,
    pub publics: &'a [Ext],
    pub challenges: &'a [Ext],
    pub air_values: &'a [Ext],
    pub airgroup_values: &'a [Ext],
    pub proof_values: &'a [Ext],
    pub kernel: usize,
}

impl LeafSource for ClaimsAtCorner<'_> {
    fn witness(&self, stage: u8, col: u32, row_offset: i32) -> Val {
        assert_eq!(row_offset, 0, "boundary constraints must not reference shifted columns");
        Val::E(self.claims[self.index.get(global_col(self.ir, stage, col), self.kernel)])
    }
    fn constant(&self, col: u32, row_offset: i32) -> Val {
        assert_eq!(row_offset, 0, "boundary constraints must not reference shifted columns");
        Val::E(self.claims[self.index.get(global_const_col(self.ir, col), self.kernel)])
    }
    fn public(&self, idx: u32) -> Val {
        Val::E(self.publics[idx as usize])
    }
    fn challenge(&self, idx: u32) -> Val {
        Val::E(self.challenges[idx as usize])
    }
    fn air_value(&self, idx: u32) -> Val {
        Val::E(self.air_values[idx as usize])
    }
    fn airgroup_value(&self, idx: u32) -> Val {
        Val::E(self.airgroup_values[idx as usize])
    }
    fn proof_value(&self, idx: u32) -> Val {
        Val::E(self.proof_values[idx as usize])
    }
    fn custom(&self, commit: u8, col: u32, row_offset: i32) -> Val {
        assert_eq!(row_offset, 0, "boundary constraints must not reference shifted columns");
        Val::E(self.claims[self.index.get(global_custom_col(self.ir, commit, col), self.kernel)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skip nodes are distinct, off D, and (while they exist) whole power-of-two cosets of D.
    #[test]
    fn skip_nodes_are_pow2_cosets() {
        for l in 1..=6 {
            let np = 1usize << l;
            let d: std::collections::HashSet<u64> = d_subgroup(l).iter().map(|x| x.as_canonical_u64()).collect();
            for deg in 2..=12 {
                let n = deg * (np - 1) + 1 - np;
                let nodes: Vec<u64> = skip_nodes(l, n).iter().map(|z| z.value[0].as_canonical_u64()).collect();
                let set: std::collections::HashSet<u64> = nodes.iter().copied().collect();
                assert_eq!(set.len(), n, "l={l} deg={deg}: distinct");
                assert!(nodes.iter().all(|z| !d.contains(z)), "l={l} deg={deg}: off D");
                if n.div_ceil(np) < 192 / np {
                    let omega = pow_u64(Goldilocks::new(2), (192 / np) as u64);
                    assert!(d.contains(&omega.as_canonical_u64()));
                    for (k, &z) in nodes.iter().enumerate() {
                        let want = pow_u64(Goldilocks::new(2), (k / np + 1) as u64) * pow_u64(omega, (k % np) as u64);
                        assert_eq!(z, want.as_canonical_u64(), "l={l} deg={deg} k={k}");
                    }
                }
            }
        }
    }
    use crate::evaluator::test_air::{fib_ir, fib_trace};
    use crate::hypercube::mle_eval;
    use crate::sumcheck::interpolate_at;
    use crate::pcs::MlParams;
    use proofman_fields::{Field, PrimeField64};
    use rand::{rng, RngExt};

    fn random_ext() -> Ext {
        let mut r = rng();
        Ext::from_array(&[
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
        ])
    }

    /// Zerocheck sumcheck on a valid Fibonacci trace: total sum must be 0,
    /// every round must verify, and the final claim must equal
    /// eq(r,λ)·Σ α^t C_t evaluated from the true column MLEs at λ.
    #[test]
    fn zerocheck_roundtrip_on_fib() {
        let n_bits = 4;
        let ir = fib_ir(n_bits, MlParams::default());
        let (witness, consts, publics) = fib_trace(n_bits);

        let r: Vec<Ext> = (0..n_bits).map(|_| random_ext()).collect();
        let alpha = random_ext();
        let mut oracle = ZerocheckOracle::new(&ir, &witness, &consts, &[], &publics, &[], &[], &[], &[], &r, alpha, 0);

        // Gruen inter-round check: (1−r_k)·g'(0) + r_k·g'(1) = prev.
        let mut claim = Ext::ZERO;
        let mut lambda = Vec::new();
        for (round, &rk) in r.iter().enumerate().take(n_bits as usize) {
            let evals = oracle.round_evals();
            let ch = random_ext();
            assert_eq!((Ext::ONE - rk) * evals[0] + rk * evals[1], claim, "round {round}");
            claim = interpolate_at(&evals, ch);
            oracle.bind(ch);
            lambda.push(ch);
        }

        // Reconstruct the batched constraint value at λ from the true MLEs. With
        // Gruen the eq(r,λ) factor is absorbed into the per-round checks, so the
        // final claim equals the batched value directly (no eq factor).
        let n_rows = 1usize << n_bits;
        let col_a = &witness[0][0];
        let col_b = &witness[0][1];
        let shift = |c: &Vec<Goldilocks>| -> Vec<Goldilocks> { (0..n_rows).map(|i| c[(i + 1) % n_rows]).collect() };
        let ev = |c: &[Goldilocks]| mle_eval(&Ext::from_base_batch(c), &lambda);
        let a_l = ev(col_a);
        let b_l = ev(col_b);
        let a_n = ev(&shift(col_a));
        let b_n = ev(&shift(col_b));
        let nl = ev(&consts[0]);
        let c1 = nl * (b_n - (a_l + b_l));
        let c2 = nl * (a_n - b_l);
        let expected = c1 + alpha * c2;
        assert_eq!(claim, expected);
    }

    /// A corrupted trace must make the zerocheck total nonzero.
    #[test]
    fn zerocheck_detects_invalid_trace() {
        let n_bits = 4;
        let ir = fib_ir(n_bits, MlParams::default());
        let (mut witness, consts, publics) = fib_trace(n_bits);
        witness[0][1][3] += Goldilocks::ONE;

        let r: Vec<Ext> = (0..n_bits).map(|_| random_ext()).collect();
        let alpha = random_ext();
        let oracle = ZerocheckOracle::new(&ir, &witness, &consts, &[], &publics, &[], &[], &[], &[], &r, alpha, 0);
        let evals = oracle.round_evals();
        // The round-0 weighted combination equals Σ_X eq(r,X)·C(X) = C̃(r), which
        // is nonzero w.h.p. when the trace violates a constraint.
        assert_ne!((Ext::ONE - r[0]) * evals[0] + r[0] * evals[1], Ext::ZERO);
    }

    /// Univariate-skip zerocheck at the oracle level: the skip round-0 poly `v`
    /// (degree `d·(2^l−1)`) must pass the skip check `Σ_p eq(p,r_P)·v(φ(p)) = 0`
    /// on a valid trace, and after binding `γ` the `m−l` Gruen suffix rounds must
    /// terminate at the batched constraint value at the skip point `(γ, λ_X)` —
    /// reconstructed independently via the (validated) `skip_kernel_table`.
    #[test]
    fn zerocheck_skip_roundtrip_on_fib() {
        use crate::eq::{d_subgroup, eq_eval, skip_kernel_table};
        use crate::hypercube::boolean_point;

        let m = 5usize;
        for l in 1..=3usize {
            let ir = fib_ir(m as u32, MlParams::default());
            let (witness, consts, publics) = fib_trace(m as u32);
            let d = ir.max_constraint_degree as usize;

            let r: Vec<Ext> = (0..m).map(|_| random_ext()).collect();
            let alpha = random_ext();
            let mut oracle =
                ZerocheckOracle::new(&ir, &witness, &consts, &[], &publics, &[], &[], &[], &[], &r, alpha, l);

            // Skip round + check.
            let v = oracle.skip_round_evals();
            assert_eq!(v.len(), d * ((1 << l) - 1) + 1, "l={l}");
            let dsub = d_subgroup(l);
            let mut skip_sum = Ext::ZERO;
            for (p, &dp) in dsub.iter().enumerate() {
                skip_sum += eq_eval(&boolean_point(p as u64, l), &r[..l]) * interpolate_at(&v, Ext::from_base(dp));
            }
            assert_eq!(skip_sum, Ext::ZERO, "skip check l={l}");

            let gamma = random_ext();
            let mut claim = interpolate_at(&v, gamma);
            oracle.skip_bind(gamma);

            // Gruen suffix rounds over r_X = r[l..].
            let mut lambda_x = Vec::new();
            for round in 0..(m - l) {
                let evals = oracle.round_evals();
                let ch = random_ext();
                let rk = r[l + round];
                assert_eq!((Ext::ONE - rk) * evals[0] + rk * evals[1], claim, "suffix round {round} l={l}");
                claim = interpolate_at(&evals, ch);
                oracle.bind(ch);
                lambda_x.push(ch);
            }

            // Final: batched constraint at (γ, λ_X) via the skip kernels (offset 0
            // and offset 1 = rotate by 1), matching the fib constraints.
            let k0 = skip_kernel_table(l, gamma, &lambda_x);
            let k1 = crate::eq::rotate_table(&k0, 1);
            let ev = |col: &Vec<Goldilocks>, kern: &[Ext]| -> Ext {
                col.iter().zip(kern.iter()).map(|(&w, &k)| k * w).sum()
            };
            let (a_l, b_l) = (ev(&witness[0][0], &k0), ev(&witness[0][1], &k0));
            let (a_n, b_n) = (ev(&witness[0][0], &k1), ev(&witness[0][1], &k1));
            let nl = ev(&consts[0], &k0);
            let expected = nl * (b_n - (a_l + b_l)) + alpha * (nl * (a_n - b_l));
            assert_eq!(claim, expected, "final claim l={l}");
        }
    }
}
