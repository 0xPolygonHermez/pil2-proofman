//! Interpreter for the [`AirIr`](crate::ir::AirIr) instruction list, generic
//! over where the leaf values come from:
//!
//! - the **prover** evaluates over (folded) column tables at a point of the
//!   partially-bound hypercube (see the zerocheck round oracle);
//! - the **verifier** evaluates once, on the claimed column openings at the
//!   final sumcheck point.

use crate::error::MlError;
use crate::hypercube::Ext;
use crate::ir::{AirIr, Op, Operand, SrcKind};
use core::ops::{Add, Mul, Neg, Sub};
use std::collections::HashMap;
use proofman_fields::{Field, Goldilocks};

/// A leaf/temporary value kept **lazily in the base field** until it must be
/// promoted to the extension. A `base × base` multiply is one Goldilocks mult
/// vs. twelve for `Ext × Ext`, and a mixed `Ext × base` is three — so evaluating
/// constraints over the raw (base-field) trace, as the zerocheck's first round
/// does, is far cheaper. Promotion to `Ext` happens transparently the moment a
/// challenge or an already-bound value enters the expression.
#[derive(Clone, Copy, Debug)]
pub enum Val {
    B(Goldilocks),
    E(Ext),
}

impl Val {
    #[inline]
    pub fn from_base(x: Goldilocks) -> Self {
        Val::B(x)
    }
    #[inline]
    pub fn from_ext(x: Ext) -> Self {
        Val::E(x)
    }
    #[inline]
    pub fn to_ext(self) -> Ext {
        match self {
            Val::B(x) => Ext::from_base(x),
            Val::E(x) => x,
        }
    }
    #[inline]
    pub fn is_zero(&self) -> bool {
        match self {
            Val::B(x) => x.is_zero(),
            Val::E(x) => x.is_zero(),
        }
    }
    #[inline]
    pub fn zero() -> Self {
        Val::B(Goldilocks::ZERO)
    }
}

impl Add for Val {
    type Output = Val;
    #[inline]
    fn add(self, o: Val) -> Val {
        match (self, o) {
            (Val::B(a), Val::B(b)) => Val::B(a + b),
            (Val::E(e), Val::B(b)) | (Val::B(b), Val::E(e)) => Val::E(e + b),
            (Val::E(a), Val::E(b)) => Val::E(a + b),
        }
    }
}

impl Sub for Val {
    type Output = Val;
    #[inline]
    fn sub(self, o: Val) -> Val {
        match (self, o) {
            (Val::B(a), Val::B(b)) => Val::B(a - b),
            (Val::E(a), Val::B(b)) => Val::E(a - b),
            (Val::B(a), Val::E(b)) => Val::E(Ext::from_base(a) - b),
            (Val::E(a), Val::E(b)) => Val::E(a - b),
        }
    }
}

impl Mul for Val {
    type Output = Val;
    #[inline]
    fn mul(self, o: Val) -> Val {
        match (self, o) {
            (Val::B(a), Val::B(b)) => Val::B(a * b),
            (Val::E(e), Val::B(b)) | (Val::B(b), Val::E(e)) => Val::E(e * b),
            (Val::E(a), Val::E(b)) => Val::E(a * b),
        }
    }
}

impl Neg for Val {
    type Output = Val;
    #[inline]
    fn neg(self) -> Val {
        match self {
            Val::B(x) => Val::B(-x),
            Val::E(x) => Val::E(-x),
        }
    }
}

/// Supplies leaf values for one evaluation point. Witness/const leaves are
/// addressed by *base* column slot; extension-valued columns are reassembled
/// by the evaluator from their `dim` consecutive base slots. Base-field leaves
/// return [`Val::B`] so base-only subexpressions stay in the base field.
pub trait LeafSource {
    /// Value of witness base column `col` of `stage` (1-based), shifted by `row_offset`.
    fn witness(&self, stage: u8, col: u32, row_offset: i32) -> Val;
    /// Value of fixed column `col`, shifted by `row_offset`.
    fn constant(&self, col: u32, row_offset: i32) -> Val;
    fn public(&self, idx: u32) -> Val;
    fn challenge(&self, idx: u32) -> Val;
    fn air_value(&self, _idx: u32) -> Val {
        unimplemented!("air values not available in this context")
    }
    /// Value of column `col` of custom commit `commit`, shifted by `row_offset`.
    fn custom(&self, _commit: u8, _col: u32, _row_offset: i32) -> Val {
        unimplemented!("custom commits not available in this context")
    }
    fn airgroup_value(&self, _idx: u32) -> Val {
        unimplemented!("airgroup values not available in this context")
    }
    fn proof_value(&self, _idx: u32) -> Val {
        unimplemented!("proof values not available in this context")
    }
}

/// The extension-basis element `u` (coordinates `[0, 1, 0]`): an ext-valued
/// column with coordinate base columns `(c0, c1, c2)` has value
/// `c0 + c1·u + c2·u²`. MLE is linear over the extension, so reassembling
/// coordinate MLEs commutes with folding/evaluation.
#[inline]
pub(crate) fn ext_u() -> Ext {
    Ext::from_array(&[Goldilocks::ZERO, Goldilocks::ONE, Goldilocks::ZERO])
}

fn assemble_dim<S: LeafSource>(src: &S, stage: u8, base: u32, row_offset: i32, dim: u8) -> Val {
    if dim == 1 {
        return src.witness(stage, base, row_offset);
    }
    let u = ext_u();
    let mut acc = Val::zero();
    let mut basis = Ext::ONE;
    for k in 0..dim as u32 {
        acc = acc + src.witness(stage, base + k, row_offset) * Val::E(basis);
        basis *= u;
    }
    acc
}

/// Value of an arbitrary operand after [`eval_instrs`] has run (leaves are
/// read from `src`, temps from the scratch buffer).
pub fn operand_eval<S: LeafSource>(ir: &AirIr, src: &S, temps: &[Val], op: &Operand) -> Val {
    operand_value(ir, src, temps, op)
}

fn operand_value<S: LeafSource>(ir: &AirIr, src: &S, temps: &[Val], op: &Operand) -> Val {
    match op.kind {
        SrcKind::Witness { stage } => assemble_dim(src, stage, op.idx, op.row_offset, op.dim),
        SrcKind::Const => src.constant(op.idx, op.row_offset),
        SrcKind::Custom { commit } => src.custom(commit, op.idx, op.row_offset),
        SrcKind::Public => src.public(op.idx),
        SrcKind::Challenge => src.challenge(op.idx),
        SrcKind::AirValue => src.air_value(op.idx),
        SrcKind::AirGroupValue => src.airgroup_value(op.idx),
        SrcKind::ProofValue => src.proof_value(op.idx),
        SrcKind::Number => Val::B(Goldilocks::new(ir.numbers[op.idx as usize])),
        SrcKind::Temp => temps[op.idx as usize],
    }
}

/// Run the instruction list once. `temps` is a scratch buffer of length
/// `ir.n_temps` (reused across calls to avoid allocation).
pub fn eval_instrs<S: LeafSource>(ir: &AirIr, src: &S, temps: &mut Vec<Val>) {
    temps.resize(ir.n_temps as usize, Val::zero());
    for instr in &ir.instrs {
        let a = operand_value(ir, src, temps, &instr.a);
        let v = match instr.op {
            Op::Add => a + operand_value(ir, src, temps, &instr.b),
            Op::Sub => a - operand_value(ir, src, temps, &instr.b),
            Op::Mul => a * operand_value(ir, src, temps, &instr.b),
            Op::Neg => -a,
        };
        temps[instr.dst as usize] = v;
    }
}

/// Indices of the instructions in the dependency cone of `roots`, in program order.
pub fn cone_instrs<'o>(ir: &AirIr, roots: impl IntoIterator<Item = &'o Operand>) -> Vec<usize> {
    let mut needed = vec![false; ir.instrs.len()];
    let mut stack: Vec<usize> = roots.into_iter().filter(|r| r.kind == SrcKind::Temp).map(|r| r.idx as usize).collect();
    while let Some(i) = stack.pop() {
        if needed[i] {
            continue;
        }
        needed[i] = true;
        let instr = &ir.instrs[i];
        for op in [&instr.a, &instr.b] {
            if op.kind == SrcKind::Temp {
                stack.push(op.idx as usize);
            }
        }
    }
    (0..ir.instrs.len()).filter(|&i| needed[i]).collect()
}

/// [`eval_instrs`] restricted to `list` (from [`cone_instrs`]).
pub fn eval_instr_list<S: LeafSource>(ir: &AirIr, src: &S, temps: &mut Vec<Val>, list: &[usize]) {
    temps.resize(ir.n_temps as usize, Val::zero());
    for &i in list {
        let instr = &ir.instrs[i];
        let a = operand_value(ir, src, temps, &instr.a);
        let v = match instr.op {
            Op::Add => a + operand_value(ir, src, temps, &instr.b),
            Op::Sub => a - operand_value(ir, src, temps, &instr.b),
            Op::Mul => a * operand_value(ir, src, temps, &instr.b),
            Op::Neg => -a,
        };
        temps[instr.dst as usize] = v;
    }
}

/// Value of constraint `c_idx` after [`eval_instrs`] has run.
pub fn constraint_value<S: LeafSource>(ir: &AirIr, src: &S, temps: &[Val], c_idx: usize) -> Val {
    operand_value(ir, src, temps, &ir.constraints[c_idx].root)
}

/// Evaluate only the instructions in the dependency cone of constraint
/// `c_idx` (instructions have `dst == index`, so the cone is found by a
/// reverse DFS over temp references). Used for boundary constraints, whose
/// leaf source is only defined for the leaves the constraint actually reads.
pub fn eval_constraint_cone<S: LeafSource>(ir: &AirIr, src: &S, temps: &mut Vec<Val>, c_idx: usize) -> Val {
    eval_operand_cone(ir, src, temps, &ir.constraints[c_idx].root)
}

/// Evaluate only the dependency cone of an arbitrary root operand. Used for
/// scalar bus terms, whose leaf source is only defined for scalar leaves.
pub fn eval_operand_cone<S: LeafSource>(ir: &AirIr, src: &S, temps: &mut Vec<Val>, root: &Operand) -> Val {
    debug_assert!(ir.instrs.iter().enumerate().all(|(i, ins)| ins.dst as usize == i));
    temps.resize(ir.n_temps as usize, Val::zero());

    let mut needed = vec![false; ir.instrs.len()];
    let mut stack: Vec<usize> = Vec::new();
    if root.kind == SrcKind::Temp {
        stack.push(root.idx as usize);
    }
    while let Some(i) = stack.pop() {
        if needed[i] {
            continue;
        }
        needed[i] = true;
        let instr = &ir.instrs[i];
        for op in [&instr.a, &instr.b] {
            if op.kind == SrcKind::Temp {
                stack.push(op.idx as usize);
            }
        }
    }

    for (i, instr) in ir.instrs.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        let a = operand_value(ir, src, temps, &instr.a);
        let v = match instr.op {
            Op::Add => a + operand_value(ir, src, temps, &instr.b),
            Op::Sub => a - operand_value(ir, src, temps, &instr.b),
            Op::Mul => a * operand_value(ir, src, temps, &instr.b),
            Op::Neg => -a,
        };
        temps[instr.dst as usize] = v;
    }
    operand_value(ir, src, temps, root)
}

/// Leaf source reading a base-field trace at one row (columns wrap cyclically
/// for shifted reads). Used by [`check_constraints_on_trace`] and by the bus
/// input-layer builder in `logup_gkr.rs`.
pub struct RowSource<'a> {
    pub witness: &'a [Vec<Vec<Goldilocks>>],
    pub consts: &'a [Vec<Goldilocks>],
    pub customs: &'a [Vec<Vec<Goldilocks>>],
    pub publics: &'a [Goldilocks],
    pub challenges: &'a [Ext],
    pub air_values: &'a [Ext],
    pub airgroup_values: &'a [Ext],
    pub proof_values: &'a [Ext],
    pub row: usize,
    pub n_rows: usize,
}

impl RowSource<'_> {
    /// Cyclic row shift; `n_rows` is a power of two, so the wrap is a mask
    /// (two's-complement AND handles negative offsets).
    #[inline(always)]
    fn wrapped_row(&self, row_offset: i32) -> usize {
        debug_assert!(self.n_rows.is_power_of_two());
        ((self.row as i64 + row_offset as i64) & (self.n_rows as i64 - 1)) as usize
    }
}

impl LeafSource for RowSource<'_> {
    fn witness(&self, stage: u8, col: u32, row_offset: i32) -> Val {
        let r = self.wrapped_row(row_offset);
        Val::B(self.witness[(stage - 1) as usize][col as usize][r])
    }
    fn constant(&self, col: u32, row_offset: i32) -> Val {
        let r = self.wrapped_row(row_offset);
        Val::B(self.consts[col as usize][r])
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
        let r = self.wrapped_row(row_offset);
        Val::B(self.customs[commit as usize][col as usize][r])
    }
}

/// Debug helper mirroring the C++ `verify_constraints` mode: evaluate every
/// constraint at every row of a base-field trace and report offending rows.
/// `witness[stage−1]` are the stage's columns, `consts` the fixed columns; all
/// column-major (`col[row]`).
#[allow(clippy::too_many_arguments)]
pub fn check_constraints_on_trace(
    ir: &AirIr,
    witness: &[Vec<Vec<Goldilocks>>],
    consts: &[Vec<Goldilocks>],
    customs: &[Vec<Vec<Goldilocks>>],
    publics: &[Goldilocks],
    challenges: &[Ext],
    air_values: &[Ext],
    airgroup_values: &[Ext],
    proof_values: &[Ext],
) -> Result<(), MlError> {
    let n_rows = 1usize << ir.n_bits;

    // One pass of the full instruction list per row covers every constraint
    // (boundary constraints are only read at their row), instead of one pass
    // per (constraint, row). Rows are checked in parallel chunks; the failure
    // at the lowest (row, constraint) is reported.
    const CHUNK: usize = 1 << 12;
    let n_chunks = n_rows.div_ceil(CHUNK);
    let failures = crate::par::map_range(n_chunks, |chunk| {
        let mut temps = Vec::new();
        for row in chunk * CHUNK..((chunk + 1) * CHUNK).min(n_rows) {
            let src = RowSource {
                witness,
                consts,
                customs,
                publics,
                challenges,
                air_values,
                airgroup_values,
                proof_values,
                row,
                n_rows,
            };
            eval_instrs(ir, &src, &mut temps);
            for (c_idx, c) in ir.constraints.iter().enumerate() {
                let applies = match c.boundary {
                    crate::ir::Boundary::EveryRow => true,
                    crate::ir::Boundary::FirstRow => row == 0,
                    crate::ir::Boundary::LastRow => row == n_rows - 1,
                };
                if !applies {
                    continue;
                }
                let v = constraint_value(ir, &src, &temps, c_idx).to_ext();
                if !v.is_zero() {
                    return Some((row, c_idx, v));
                }
            }
        }
        None
    });
    if let Some((row, c_idx, v)) = failures.into_iter().flatten().next() {
        return Err(MlError::Constraint(format!("row {row}, value {v}"), c_idx));
    }
    Ok(())
}

#[cfg(any(test, feature = "testutil"))]
pub mod test_air {
    //! A hand-built Fibonacci AIR used across the crate's tests:
    //! columns `a`, `b` (stage 1); constraints
    //!   EveryRow: b' − (a + b) = 0, a' − b = 0   (cyclic wrap on the last row
    //!   is avoided by gating with the fixed column `not_last`),
    //!   FirstRow: a − pub0 = 0, b − pub1 = 0.
    use super::*;
    use crate::pcs::MlParams;
    use crate::ir::{Boundary, ConstraintIr, IrBuilder};
    use proofman_fields::Field;

    pub fn fib_ir(n_bits: u32, params: MlParams) -> AirIr {
        let mut b = IrBuilder::default();
        let a_cur = b.witness(1, 0, 0);
        let b_cur = b.witness(1, 1, 0);
        let a_next = b.witness(1, 0, 1);
        let b_next = b.witness(1, 1, 1);
        let not_last = b.constant(0, 0);

        // not_last · (b' − (a + b))
        let sum = b.add(a_cur, b_cur);
        let d1 = b.sub(b_next, sum);
        let c1 = b.mul(not_last, d1);
        // not_last · (a' − b)
        let d2 = b.sub(a_next, b_cur);
        let c2 = b.mul(not_last, d2);
        // a − pub0, b − pub1 (first row)
        let p0 = b.public(0);
        let p1 = b.public(1);
        let c3 = b.sub(a_cur, p0);
        let c4 = b.sub(b_cur, p1);

        AirIr {
            name: "FibTest".into(),
            airgroup_id: 0,
            air_id: 0,
            circuit_type: 2,
            n_bits,
            cols_per_stage: vec![2],
            n_const_cols: 1,
            custom_commits: vec![],
            n_publics: 2,
            challenge_stages: vec![],
            airvalue_stages: vec![],
            airgroupvalue_stages: vec![],
            proofvalue_stages: vec![],
            numbers: b.numbers.clone(),
            n_temps: b.n_temps(),
            instrs: b.instrs,
            constraints: vec![
                ConstraintIr { boundary: Boundary::EveryRow, root: c1, degree: 2 },
                ConstraintIr { boundary: Boundary::EveryRow, root: c2, degree: 2 },
                ConstraintIr { boundary: Boundary::FirstRow, root: c3, degree: 1 },
                ConstraintIr { boundary: Boundary::FirstRow, root: c4, degree: 1 },
            ],
            max_constraint_degree: 2,
            opening_offsets: vec![0, 1],
            bus: None,
            params,
        }
    }

    /// Build a valid Fibonacci trace: returns (witness stage-1 columns, const columns, publics).
    #[allow(clippy::type_complexity)]
    pub fn fib_trace(n_bits: u32) -> (Vec<Vec<Vec<Goldilocks>>>, Vec<Vec<Goldilocks>>, Vec<Goldilocks>) {
        let n = 1usize << n_bits;
        let mut a = vec![Goldilocks::ONE; n];
        let mut bcol = vec![Goldilocks::TWO; n];
        for i in 1..n {
            a[i] = bcol[i - 1];
            bcol[i] = a[i - 1] + bcol[i - 1];
        }
        let mut not_last = vec![Goldilocks::ONE; n];
        not_last[n - 1] = Goldilocks::ZERO;
        let publics = vec![Goldilocks::ONE, Goldilocks::TWO];
        (vec![vec![a, bcol]], vec![not_last], publics)
    }

    /// A hand-built lookup AIR proven with the LogUp-GKR bus (no committed
    /// running-sum columns): stage-1 columns `a` (looked-up values), `t`
    /// (table) and `mul` (multiplicities); bus terms
    ///   assume: `−1 / (a + γ)`,   prove: `mul / (t + γ)`,
    /// with `γ` the stage-2 challenge and the instance's net contribution
    /// carried in airgroup value 0. `with_scalar_term` adds the direct
    /// fraction `pub0 / (γ + pub1 + pv0)` at the instance level, with `pv0` a
    /// stage-1 proof value that also enters an every-row constraint
    /// `mul·(pv0 − pv0) === 0`.
    pub fn lookup_ir(n_bits: u32, params: MlParams, with_scalar_term: bool) -> AirIr {
        use crate::ir::{BusIr, BusTerm};

        let mut b = IrBuilder::default();
        let a = b.witness(1, 0, 0);
        let t = b.witness(1, 1, 0);
        let mul = b.witness(1, 2, 0);
        let gamma = b.challenge(0);

        let one = b.number(1);
        let neg_one = b.neg(one);
        let den_a = b.add(a, gamma);
        let den_t = b.add(t, gamma);

        let mut constraints = vec![];
        let scalar_terms = if with_scalar_term {
            let p0 = b.public(0);
            let p1 = b.public(1);
            let pv = b.proof_value(0, 1);
            let den0 = b.add(gamma, p1);
            let den = b.add(den0, pv);
            // Exercise proof values in the constraint path too.
            let z = b.sub(pv, pv);
            let c = b.mul(mul, z);
            constraints.push(ConstraintIr { boundary: Boundary::EveryRow, root: c, degree: 1 });
            vec![BusTerm { num: p0, den, degree: 0 }]
        } else {
            vec![]
        };

        AirIr {
            name: "LookupTest".into(),
            airgroup_id: 0,
            air_id: 1,
            circuit_type: 3,
            n_bits,
            cols_per_stage: vec![3],
            n_const_cols: 1,
            custom_commits: vec![],
            n_publics: if with_scalar_term { 2 } else { 0 },
            challenge_stages: vec![2],
            airvalue_stages: vec![],
            airgroupvalue_stages: vec![2],
            proofvalue_stages: if with_scalar_term { vec![1] } else { vec![] },
            numbers: b.numbers.clone(),
            n_temps: b.n_temps(),
            instrs: b.instrs,
            constraints,
            max_constraint_degree: 1,
            opening_offsets: vec![0],
            bus: Some(BusIr {
                terms: vec![
                    BusTerm { num: neg_one, den: den_a, degree: 1 },
                    BusTerm { num: mul, den: den_t, degree: 1 },
                ],
                scalar_terms,
                result_airgroupvalue: Some(0),
                max_term_degree: 1,
            }),
            params,
        }
    }

    /// A balanced lookup trace for [`lookup_ir`]: `t = 0..n`, `a` drawn from
    /// `t`, `mul[v] = #{i : a[i] = v}` — so the bus fraction sum is zero.
    #[allow(clippy::type_complexity)]
    pub fn lookup_trace(n_bits: u32) -> (Vec<Vec<Vec<Goldilocks>>>, Vec<Vec<Goldilocks>>) {
        use proofman_fields::PrimeField64;
        let n = 1usize << n_bits;
        let t: Vec<Goldilocks> = (0..n as u64).map(Goldilocks::from_u64).collect();
        let looked: Vec<usize> = (0..n).map(|i| (i * i + 3 * i) % n).collect();
        let a: Vec<Goldilocks> = looked.iter().map(|&v| Goldilocks::from_u64(v as u64)).collect();
        let mut counts = vec![0u64; n];
        for &v in &looked {
            counts[v] += 1;
        }
        let mul: Vec<Goldilocks> = counts.into_iter().map(Goldilocks::from_u64).collect();
        (vec![vec![a, t, mul]], vec![vec![Goldilocks::ZERO; n]])
    }
}

/// Base-field operand of a [`Program`] step.
#[derive(Clone, Copy)]
enum BRef {
    Leaf(u32),
    Temp(u32),
    Lit(Goldilocks),
}

/// Extension-field operand of a [`Program`] step.
#[derive(Clone, Copy)]
enum ERef {
    Leaf(u32),
    Temp(u32),
    Lit(Ext),
}

#[derive(Clone, Copy)]
enum Ref {
    B(BRef),
    E(ERef),
}

/// One typed instruction: destination slot in the base (`BB`) or extension temps.
#[derive(Clone, Copy)]
enum Step {
    BB(Op, u32, BRef, BRef),
    EE(Op, u32, ERef, ERef),
    EB(Op, u32, ERef, BRef),
    BE(Op, u32, BRef, ERef),
}

/// Leaf tables hold base values before the first bind and extension values after.
pub trait LeafVal: Copy + Send + Sync + Add<Output = Self> + Sub<Output = Self> {
    fn split(v: &[Self]) -> (&[Goldilocks], &[Ext]);
}

impl LeafVal for Goldilocks {
    #[inline]
    fn split(v: &[Self]) -> (&[Goldilocks], &[Ext]) {
        (v, &[])
    }
}

impl LeafVal for Ext {
    #[inline]
    fn split(v: &[Self]) -> (&[Goldilocks], &[Ext]) {
        (&[], v)
    }
}

/// The dependency cone of weighted roots `Σ w·root`, compiled once for a fixed leaf field:
/// column leaves resolved to table indices, scalars folded to literals and every temp
/// statically typed, so the per-row loop has no lookups and no `Val` dispatch.
pub struct Program {
    steps: Vec<Step>,
    roots: Vec<(Ref, Ext)>,
    n_b: usize,
    n_e: usize,
}

/// Per-thread temps of a [`Program`].
pub struct Scratch {
    b: Vec<Goldilocks>,
    e: Vec<Ext>,
}

impl Program {
    /// `leaf(kind, base_col, offset)` is the table index of a column leaf; `scalars` supplies
    /// publics, challenges and air/airgroup/proof values.
    pub fn compile<S: LeafSource>(
        ir: &AirIr,
        roots: &[(Operand, Ext)],
        base_leaves: bool,
        mut leaf: impl FnMut(SrcKind, u32, i32) -> usize,
        scalars: &S,
    ) -> Self {
        let mut p = Program { steps: Vec::new(), roots: Vec::new(), n_b: 0, n_e: 0 };
        let mut temp: Vec<Option<Ref>> = vec![None; ir.n_temps as usize];
        let mut assembled: HashMap<(u8, u32, i32), Ref> = HashMap::new();
        let mut resolve = |p: &mut Program, temp: &[Option<Ref>], op: &Operand| -> Ref {
            let mut col = |kind, idx| {
                let i = leaf(kind, idx, op.row_offset) as u32;
                if base_leaves {
                    Ref::B(BRef::Leaf(i))
                } else {
                    Ref::E(ERef::Leaf(i))
                }
            };
            match op.kind {
                SrcKind::Witness { stage } if op.dim > 1 => {
                    *assembled.entry((stage, op.idx, op.row_offset)).or_insert_with(|| {
                        // c0 + c1·u + c2·u², as the interpreter's `assemble_dim`.
                        let u = ext_u();
                        let mut acc = col(op.kind, op.idx);
                        let mut basis = Ext::ONE;
                        for k in 1..op.dim as u32 {
                            basis *= u;
                            let term = p.emit(Op::Mul, col(op.kind, op.idx + k), Ref::E(ERef::Lit(basis)));
                            acc = p.emit(Op::Add, acc, term);
                        }
                        acc
                    })
                }
                SrcKind::Witness { .. } | SrcKind::Const | SrcKind::Custom { .. } => col(op.kind, op.idx),
                SrcKind::Temp => temp[op.idx as usize].expect("temp used before definition"),
                _ => match operand_value(ir, scalars, &[], op) {
                    Val::B(x) => Ref::B(BRef::Lit(x)),
                    Val::E(x) => Ref::E(ERef::Lit(x)),
                },
            }
        };
        for i in cone_instrs(ir, roots.iter().map(|(op, _)| op)) {
            let instr = &ir.instrs[i];
            let a = resolve(&mut p, &temp, &instr.a);
            let b = if instr.op == Op::Neg { a } else { resolve(&mut p, &temp, &instr.b) };
            temp[instr.dst as usize] = Some(p.emit(instr.op, a, b));
        }
        for (op, w) in roots {
            let r = resolve(&mut p, &temp, op);
            p.roots.push((r, *w));
        }
        p
    }

    fn emit(&mut self, op: Op, a: Ref, b: Ref) -> Ref {
        if let (Some(x), Some(y)) = (lit(a), lit(b)) {
            let v = match op {
                Op::Add => x + y,
                Op::Sub => x - y,
                Op::Mul => x * y,
                Op::Neg => -x,
            };
            return match v {
                Val::B(x) => Ref::B(BRef::Lit(x)),
                Val::E(x) => Ref::E(ERef::Lit(x)),
            };
        }
        let step = match (a, b) {
            (Ref::B(a), Ref::B(b)) => {
                self.steps.push(Step::BB(op, self.n_b as u32, a, b));
                self.n_b += 1;
                return Ref::B(BRef::Temp(self.n_b as u32 - 1));
            }
            (Ref::E(a), Ref::E(b)) => Step::EE(op, self.n_e as u32, a, b),
            (Ref::E(a), Ref::B(b)) => Step::EB(op, self.n_e as u32, a, b),
            (Ref::B(a), Ref::E(b)) => Step::BE(op, self.n_e as u32, a, b),
        };
        self.steps.push(step);
        self.n_e += 1;
        Ref::E(ERef::Temp(self.n_e as u32 - 1))
    }

    pub fn scratch(&self) -> Scratch {
        Scratch { b: vec![Goldilocks::ZERO; self.n_b], e: vec![Ext::ZERO; self.n_e] }
    }

    /// `Σ w·root` at one point whose leaf values are `leaves` (indexed by table).
    #[inline]
    pub fn eval<T: LeafVal>(&self, leaves: &[T], s: &mut Scratch) -> Ext {
        self.run(leaves, s);
        let (bl, el) = T::split(leaves);
        let mut c = Ext::ZERO;
        for &(r, w) in &self.roots {
            c += match r {
                Ref::B(r) => w * rb(r, bl, &s.b),
                Ref::E(r) => w * re(r, el, &s.e),
            };
        }
        c
    }

    /// Each root's value (weights ignored) into `out`.
    #[inline]
    pub fn eval_roots<T: LeafVal>(&self, leaves: &[T], s: &mut Scratch, out: &mut [Ext]) {
        self.run(leaves, s);
        let (bl, el) = T::split(leaves);
        for (o, &(r, _)) in out.iter_mut().zip(&self.roots) {
            *o = match r {
                Ref::B(r) => Ext::from_base(rb(r, bl, &s.b)),
                Ref::E(r) => re(r, el, &s.e),
            };
        }
    }

    #[inline]
    fn run<T: LeafVal>(&self, leaves: &[T], s: &mut Scratch) {
        let (bl, el) = T::split(leaves);
        let Scratch { b: bt, e: et } = s;
        for step in &self.steps {
            match *step {
                Step::BB(op, d, a, b) => {
                    let (a, b) = (rb(a, bl, bt), rb(b, bl, bt));
                    bt[d as usize] = match op {
                        Op::Add => a + b,
                        Op::Sub => a - b,
                        Op::Mul => a * b,
                        Op::Neg => -a,
                    };
                }
                Step::EE(op, d, a, b) => {
                    let (a, b) = (re(a, el, et), re(b, el, et));
                    et[d as usize] = match op {
                        Op::Add => a + b,
                        Op::Sub => a - b,
                        Op::Mul => a * b,
                        Op::Neg => -a,
                    };
                }
                Step::EB(op, d, a, b) => {
                    let (a, b) = (re(a, el, et), rb(b, bl, bt));
                    et[d as usize] = match op {
                        Op::Add => a + b,
                        Op::Sub => a - b,
                        Op::Mul => a * b,
                        Op::Neg => unreachable!(),
                    };
                }
                Step::BE(op, d, a, b) => {
                    let (a, b) = (rb(a, bl, bt), re(b, el, et));
                    et[d as usize] = match op {
                        Op::Add => b + a,
                        Op::Sub => Ext::from_base(a) - b,
                        Op::Mul => b * a,
                        Op::Neg => unreachable!(),
                    };
                }
            }
        }
    }
}

#[inline(always)]
fn rb(r: BRef, bl: &[Goldilocks], bt: &[Goldilocks]) -> Goldilocks {
    match r {
        BRef::Leaf(i) => bl[i as usize],
        BRef::Temp(i) => bt[i as usize],
        BRef::Lit(x) => x,
    }
}

#[inline(always)]
fn re(r: ERef, el: &[Ext], et: &[Ext]) -> Ext {
    match r {
        ERef::Leaf(i) => el[i as usize],
        ERef::Temp(i) => et[i as usize],
        ERef::Lit(x) => x,
    }
}

/// Per-thread temps of a [`Program`] evaluated `W` points at a time.
pub struct PackScratch<const W: usize> {
    b: Vec<[Goldilocks; W]>,
    e: Vec<[Ext; W]>,
}

impl Program {
    pub fn pack_scratch<const W: usize>(&self) -> PackScratch<W> {
        PackScratch { b: vec![[Goldilocks::ZERO; W]; self.n_b], e: vec![[Ext::ZERO; W]; self.n_e] }
    }

    /// [`Self::eval`] at `W` points at once: leaf `i` of lane `l` is `leaves[i·stride + off + l]`.
    /// One dispatch per step for all lanes, as the C++ `ExpressionsPack`.
    pub fn eval_pack<T: LeafVal, const W: usize>(
        &self,
        leaves: &[T],
        stride: usize,
        off: usize,
        s: &mut PackScratch<W>,
    ) -> [Ext; W] {
        let (bl, el) = T::split(leaves);
        let PackScratch { b: bt, e: et } = s;
        #[inline(always)]
        fn rb<const W: usize>(
            r: BRef,
            bl: &[Goldilocks],
            st: usize,
            off: usize,
            bt: &[[Goldilocks; W]],
        ) -> [Goldilocks; W] {
            match r {
                BRef::Leaf(i) => {
                    let o = i as usize * st + off;
                    bl[o..o + W].try_into().unwrap()
                }
                BRef::Temp(i) => bt[i as usize],
                BRef::Lit(x) => [x; W],
            }
        }
        #[inline(always)]
        fn re<const W: usize>(r: ERef, el: &[Ext], st: usize, off: usize, et: &[[Ext; W]]) -> [Ext; W] {
            match r {
                ERef::Leaf(i) => {
                    let o = i as usize * st + off;
                    el[o..o + W].try_into().unwrap()
                }
                ERef::Temp(i) => et[i as usize],
                ERef::Lit(x) => [x; W],
            }
        }
        for step in &self.steps {
            match *step {
                Step::BB(op, d, a, b) => {
                    let (a, b) = (rb(a, bl, stride, off, bt), rb(b, bl, stride, off, bt));
                    bt[d as usize] = match op {
                        Op::Add => std::array::from_fn(|l| a[l] + b[l]),
                        Op::Sub => std::array::from_fn(|l| a[l] - b[l]),
                        Op::Mul => std::array::from_fn(|l| a[l] * b[l]),
                        Op::Neg => std::array::from_fn(|l| -a[l]),
                    };
                }
                Step::EE(op, d, a, b) => {
                    let (a, b) = (re(a, el, stride, off, et), re(b, el, stride, off, et));
                    et[d as usize] = match op {
                        Op::Add => std::array::from_fn(|l| a[l] + b[l]),
                        Op::Sub => std::array::from_fn(|l| a[l] - b[l]),
                        Op::Mul => std::array::from_fn(|l| a[l] * b[l]),
                        Op::Neg => std::array::from_fn(|l| -a[l]),
                    };
                }
                Step::EB(op, d, a, b) => {
                    let (a, b) = (re(a, el, stride, off, et), rb(b, bl, stride, off, bt));
                    et[d as usize] = match op {
                        Op::Add => std::array::from_fn(|l| a[l] + b[l]),
                        Op::Sub => std::array::from_fn(|l| a[l] - b[l]),
                        Op::Mul => std::array::from_fn(|l| a[l] * b[l]),
                        Op::Neg => unreachable!(),
                    };
                }
                Step::BE(op, d, a, b) => {
                    let (a, b) = (rb(a, bl, stride, off, bt), re(b, el, stride, off, et));
                    et[d as usize] = match op {
                        Op::Add => std::array::from_fn(|l| b[l] + a[l]),
                        Op::Sub => std::array::from_fn(|l| Ext::from_base(a[l]) - b[l]),
                        Op::Mul => std::array::from_fn(|l| b[l] * a[l]),
                        Op::Neg => unreachable!(),
                    };
                }
            }
        }
        let mut c = [Ext::ZERO; W];
        for &(r, w) in &self.roots {
            match r {
                Ref::B(r) => {
                    let v = rb(r, bl, stride, off, bt);
                    for l in 0..W {
                        c[l] += w * v[l];
                    }
                }
                Ref::E(r) => {
                    let v = re(r, el, stride, off, et);
                    for l in 0..W {
                        c[l] += w * v[l];
                    }
                }
            }
        }
        c
    }
}

fn lit(r: Ref) -> Option<Val> {
    match r {
        Ref::B(BRef::Lit(x)) => Some(Val::B(x)),
        Ref::E(ERef::Lit(x)) => Some(Val::E(x)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::test_air::{fib_ir, fib_trace};
    use super::*;
    use crate::pcs::MlParams;
    use proofman_fields::Field;

    #[test]
    fn fib_trace_satisfies_ir() {
        let ir = fib_ir(4, MlParams::default());
        let (witness, consts, publics) = fib_trace(4);
        check_constraints_on_trace(&ir, &witness, &consts, &[], &publics, &[], &[], &[], &[]).expect("valid trace");
    }

    #[test]
    fn corrupted_trace_fails_check() {
        let ir = fib_ir(4, MlParams::default());
        let (mut witness, consts, publics) = fib_trace(4);
        witness[0][0][5] += Goldilocks::ONE;
        assert!(check_constraints_on_trace(&ir, &witness, &consts, &[], &publics, &[], &[], &[], &[]).is_err());
    }

    #[test]
    fn ir_bincode_roundtrip() {
        let ir = fib_ir(4, MlParams::default());
        let bytes = bincode::serde::encode_to_vec(&ir, bincode::config::standard()).unwrap();
        let (back, _): (AirIr, _) = bincode::serde::decode_from_slice(&bytes, bincode::config::standard()).unwrap();
        assert_eq!(back.name, ir.name);
        assert_eq!(back.instrs.len(), ir.instrs.len());
        assert_eq!(back.constraints.len(), ir.constraints.len());
    }
}
