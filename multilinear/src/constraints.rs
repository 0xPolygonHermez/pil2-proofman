//! The verifier's constraints: the setup's constraint DAG (`<AIR>.mlverifier.json`), checked and resolved once by
//! the `constraint-dag` crate, then evaluated on the claimed openings. The prover keeps its compiled [`AirIr`].
//!
//! Roots, in order: the air's constraints and im roots (as [`AirIr::constraints`]), then each bus term's numerator
//! and denominator, then each scalar bus term's.

use constraint_dag::{ColRef, ConstraintDag, DagBoundary, DagError, DagField, LowerCtx, LowerTables, Operand, ResolvedDag};
use proofman_fields::Goldilocks;
use serde::{Deserialize, Serialize};

use crate::error::MlError;
use crate::evaluator::ext_u;
use crate::hypercube::Ext;
use crate::ir::{AirIr, Boundary};

/// How many roots of each kind the DAG has, in root order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MlRootLayout {
    pub n_constraints: usize,
    pub n_bus_terms: usize,
    pub n_scalar_terms: usize,
}

impl MlRootLayout {
    pub fn n_roots(&self) -> usize {
        self.n_constraints + 2 * (self.n_bus_terms + self.n_scalar_terms)
    }

    /// The roots of bus term `t`'s numerator and denominator.
    pub fn bus_term(&self, t: usize) -> (usize, usize) {
        let r = self.n_constraints + 2 * t;
        (r, r + 1)
    }

    /// The roots of scalar bus term `t`'s numerator and denominator.
    pub fn scalar_term(&self, t: usize) -> (usize, usize) {
        let r = self.n_constraints + 2 * (self.n_bus_terms + t);
        (r, r + 1)
    }
}

/// A leaf as the verifier reads it: a constant in the field, a column (first global slot, row offset, slots) or a
/// scalar input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Leaf {
    Number(Goldilocks),
    Col { col: usize, offset: i32, dim: u8 },
    Challenge(u32),
    Public(u32),
    ProofValue(u32),
    AirValue(u32),
    AirgroupValue(u32),
}

/// The scalar inputs a leaf may read, all lifted to the extension.
pub struct MlScalars<'a> {
    pub publics: &'a [Ext],
    pub challenges: &'a [Ext],
    pub air_values: &'a [Ext],
    pub airgroup_values: &'a [Ext],
    pub proof_values: &'a [Ext],
}

/// An air's constraint DAG, resolved; only [`MlConstraints::new`] builds one.
#[derive(Debug, Clone)]
pub struct MlConstraints {
    dag: ResolvedDag<Leaf>,
    boundaries: Vec<Boundary>,
    layout: MlRootLayout,
}

impl MlConstraints {
    /// `dag` validated over Goldilocks and resolved against `tables`; `col` maps an evMap column to its first global
    /// slot (`zerocheck::global_col` order) and its slot count (an extension column opens as 1 or 3 base slots),
    /// `None` for a column the multilinear proof does not open.
    pub fn new(
        dag: &ConstraintDag,
        layout: MlRootLayout,
        tables: LowerTables,
        col: impl Fn(&ColRef) -> Option<(usize, u8)>,
    ) -> Result<Self, MlError> {
        let bad = |e: DagError| MlError::Malformed(format!("constraint DAG: {e:?}"));
        dag.validate(DagField::Goldilocks).map_err(bad)?;
        if dag.roots.len() != layout.n_roots() {
            return Err(MlError::Malformed(format!(
                "constraint DAG has {} roots, its layout {}",
                dag.roots.len(),
                layout.n_roots()
            )));
        }
        let mut boundaries = Vec::with_capacity(layout.n_constraints);
        for (i, r) in dag.roots.iter().enumerate() {
            let b = match r.boundary {
                DagBoundary::EveryRow => Boundary::EveryRow,
                DagBoundary::FirstRow if i < layout.n_constraints => Boundary::FirstRow,
                DagBoundary::LastRow if i < layout.n_constraints => Boundary::LastRow,
                ref b => return Err(MlError::Malformed(format!("constraint DAG root {i}: boundary {b:?}"))),
            };
            if i < layout.n_constraints {
                boundaries.push(b);
            }
        }
        let ctx = LowerCtx::new(tables).map_err(bad)?;
        let ev_map = ctx.tables().ev_map.clone();
        let leaf = |node: u32, op: Operand| -> Result<Leaf, DagError> {
            let unresolved = |what: String| DagError::Unresolved { node, what };
            Ok(match op {
                // a validated constant is a canonical decimal below the Goldilocks prime
                Operand::Number(c) => Leaf::Number(Goldilocks::new(
                    c.parse().map_err(|_| unresolved(format!("constant {c} is not a Goldilocks element")))?,
                )),
                Operand::Eval(k) => {
                    let r = &ev_map[k as usize];
                    let offset = i32::try_from(r.offset).map_err(|_| unresolved(format!("offset {}", r.offset)))?;
                    let (col, dim) =
                        col(r).filter(|&(_, d)| d == 1 || d == 3).ok_or_else(|| unresolved(format!("column {r:?}")))?;
                    Leaf::Col { col, offset, dim }
                }
                Operand::Challenge { id, .. } => Leaf::Challenge(id),
                Operand::Public(k) => Leaf::Public(k),
                Operand::ProofValue { id, .. } => Leaf::ProofValue(id),
                Operand::AirValue { id, .. } => Leaf::AirValue(id),
                Operand::AirgroupValue { id, .. } => Leaf::AirgroupValue(id),
                Operand::Tmp(_) | Operand::Zi { .. } => return Err(unresolved(format!("{op:?}"))),
            })
        };
        let dag = ctx.resolve_dag_any_boundary(dag, leaf).map_err(bad)?;
        Ok(Self { dag, boundaries, layout })
    }

    /// The DAG of `json` (`<AIR>.mlverifier.json`: `constraintDag` and `rootLayout`) resolved as [`Self::new`].
    pub fn from_json(
        json: &str,
        tables: LowerTables,
        col: impl Fn(&ColRef) -> Option<(usize, u8)>,
    ) -> Result<Self, MlError> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| MlError::Malformed(format!("mlverifier: {e}")))?;
        let dag = ConstraintDag::from_verifierinfo(&v, DagField::Goldilocks)
            .map_err(|e| MlError::Malformed(format!("constraint DAG: {e:?}")))?;
        let layout = serde_json::from_value(v["rootLayout"].clone())
            .map_err(|e| MlError::Malformed(format!("mlverifier rootLayout: {e}")))?;
        Self::new(&dag, layout, tables, col)
    }

    pub fn layout(&self) -> &MlRootLayout {
        &self.layout
    }

    /// Constraint `t`'s boundary.
    pub fn boundary(&self, t: usize) -> Boundary {
        self.boundaries[t]
    }

    /// The DAG describes `ir`'s system: the same constraints, boundaries and bus terms.
    pub fn check_matches(&self, ir: &AirIr) -> Result<(), MlError> {
        let l = &self.layout;
        let (n_bus, n_scalar) = ir.bus.as_ref().map_or((0, 0), |b| (b.terms.len(), b.scalar_terms.len()));
        let same = l.n_constraints == ir.constraints.len()
            && l.n_bus_terms == n_bus
            && l.n_scalar_terms == n_scalar
            && self.boundaries.iter().zip(&ir.constraints).all(|(b, c)| *b == c.boundary);
        if !same {
            return Err(MlError::Malformed("the constraint DAG does not describe the AIR".into()));
        }
        Ok(())
    }

    /// The values of roots `which`, `col(slot, offset)` reading a base slot's claimed opening (an extension column is
    /// `c0 + c1·u + c2·u²` over its slots, as the prover's evaluator); `None` when a leaf of their cones has no value.
    pub fn eval(
        &self,
        which: &[usize],
        s: &MlScalars,
        mut col: impl FnMut(usize, i32) -> Option<Ext>,
    ) -> Option<Vec<Ext>> {
        self.dag.eval_roots_at(which, |l| match *l {
            Leaf::Number(c) => Some(Ext::from_base(c)),
            Leaf::Col { col: c, offset, dim: 1 } => col(c, offset),
            Leaf::Col { col: c, offset, .. } => {
                let u = ext_u();
                Some(col(c, offset)? + (col(c + 1, offset)? + col(c + 2, offset)? * u) * u)
            }
            Leaf::Challenge(k) => s.challenges.get(k as usize).copied(),
            Leaf::Public(k) => s.publics.get(k as usize).copied(),
            Leaf::ProofValue(k) => s.proof_values.get(k as usize).copied(),
            Leaf::AirValue(k) => s.air_values.get(k as usize).copied(),
            Leaf::AirgroupValue(k) => s.airgroup_values.get(k as usize).copied(),
        })
    }
}

/// The DAG of a hand-built [`AirIr`] (the crate's synthetic test AIRs, which have no setup).
#[cfg(any(test, feature = "testutil"))]
pub mod from_ir {
    use std::collections::BTreeMap;

    use constraint_dag::{ColRef, ColType, ConstraintDag, DagBoundary, DagNode, DagRoot, LowerTables};

    use super::{MlConstraints, MlRootLayout};
    use crate::ir::{AirIr, Boundary, Op, Operand, SrcKind};
    use crate::zerocheck::{global_const_col, global_custom_col, global_col};

    struct B<'a> {
        ir: &'a AirIr,
        nodes: Vec<DagNode>,
        index: BTreeMap<DagNode, u32>,
        temps: BTreeMap<u32, u32>,
        dims: BTreeMap<u32, u8>,
    }

    impl B<'_> {
        fn node(&mut self, n: DagNode) -> u32 {
            let n = match n {
                DagNode::Add { a, b } => DagNode::Add { a: a.min(b), b: a.max(b) },
                DagNode::Mul { a, b } => DagNode::Mul { a: a.min(b), b: a.max(b) },
                n => n,
            };
            if let Some(&i) = self.index.get(&n) {
                return i;
            }
            let i = self.nodes.len() as u32;
            self.nodes.push(n.clone());
            self.index.insert(n, i);
            i
        }

        fn operand(&mut self, o: &Operand) -> u32 {
            let ir = self.ir;
            let off = o.row_offset as i64;
            let col = |col, commit_id, id| DagNode::Col { col, commit_id, id, offset: off };
            let n = match o.kind {
                SrcKind::Temp => return self.temp(o.idx),
                SrcKind::Witness { stage } => {
                    let id = global_col(ir, stage, o.idx) as u32;
                    self.dims.insert(id, o.dim);
                    col(ColType::Witness, None, id)
                }
                SrcKind::Const => col(ColType::Fixed, None, o.idx),
                SrcKind::Custom { commit } => col(ColType::Custom, Some(commit as u32), o.idx),
                SrcKind::Public => DagNode::Public { id: o.idx },
                SrcKind::Challenge => {
                    let stage = ir.challenge_stages[o.idx as usize];
                    let stage_id = ir.challenge_stages[..o.idx as usize].iter().filter(|&&s| s == stage).count();
                    DagNode::Challenge { stage: stage as u32, stage_id: stage_id as u32 }
                }
                SrcKind::AirValue => DagNode::AirValue { id: o.idx },
                SrcKind::AirGroupValue => DagNode::AirgroupValue { airgroup_id: None, id: o.idx },
                SrcKind::ProofValue => DagNode::ProofValue { id: o.idx },
                SrcKind::Number => DagNode::Const { value: ir.numbers[o.idx as usize].to_string() },
            };
            self.node(n)
        }

        fn temp(&mut self, t: u32) -> u32 {
            if let Some(&n) = self.temps.get(&t) {
                return n;
            }
            let ins = self.ir.instrs[t as usize];
            let a = self.operand(&ins.a);
            let n = match ins.op {
                Op::Neg => DagNode::Neg { a },
                op => {
                    let b = self.operand(&ins.b);
                    match op {
                        Op::Add => DagNode::Add { a, b },
                        Op::Sub => DagNode::Sub { a, b },
                        _ => DagNode::Mul { a, b },
                    }
                }
            };
            let n = self.node(n);
            self.temps.insert(t, n);
            n
        }
    }

    impl MlConstraints {
        /// `ir`'s constraints and bus terms as a DAG, resolved against tables built from `ir` itself.
        pub fn from_ir(ir: &AirIr) -> Self {
            let mut b = B { ir, nodes: vec![], index: BTreeMap::new(), temps: BTreeMap::new(), dims: BTreeMap::new() };
            let mut roots = vec![];
            for c in &ir.constraints {
                let boundary = match c.boundary {
                    Boundary::EveryRow => DagBoundary::EveryRow,
                    Boundary::FirstRow => DagBoundary::FirstRow,
                    Boundary::LastRow => DagBoundary::LastRow,
                };
                roots.push(DagRoot { node: b.operand(&c.root), boundary, label: String::new() });
            }
            let (terms, scalars) = ir.bus.as_ref().map_or((&[][..], &[][..]), |x| (&x.terms[..], &x.scalar_terms[..]));
            for t in terms.iter().chain(scalars) {
                for o in [&t.num, &t.den] {
                    roots.push(DagRoot { node: b.operand(o), boundary: DagBoundary::EveryRow, label: String::new() });
                }
            }
            let ev_map: Vec<ColRef> = (b.nodes.iter())
                .filter_map(|n| match *n {
                    DagNode::Col { col, commit_id, id, offset } => Some(ColRef { col, commit_id, id, offset }),
                    _ => None,
                })
                .collect();
            let mut per_stage: BTreeMap<u8, u32> = BTreeMap::new();
            let challenges = (ir.challenge_stages.iter())
                .map(|&s| {
                    let k = per_stage.entry(s).or_insert(0);
                    *k += 1;
                    (s as u32, *k - 1)
                })
                .collect();
            let stages = |v: &[u8]| v.iter().map(|&s| s as u32).collect();
            let tables = LowerTables {
                ev_map,
                challenges,
                vc: 0,
                n_publics: ir.n_publics,
                air_values_stage: stages(&ir.airvalue_stages),
                proof_values_stage: stages(&ir.proofvalue_stages),
                airgroup_values_stage: stages(&ir.airgroupvalue_stages),
                ext_dim: 3,
            };
            let dag = ConstraintDag {
                version: ConstraintDag::VERSION,
                field: "gl".into(),
                ext_dim: 3,
                nodes: b.nodes,
                roots,
            };
            let layout = MlRootLayout {
                n_constraints: ir.constraints.len(),
                n_bus_terms: terms.len(),
                n_scalar_terms: scalars.len(),
            };
            let dims = b.dims;
            MlConstraints::new(&dag, layout, tables, |r| {
                Some(match r.col {
                    ColType::Witness => (r.id as usize, dims[&r.id]),
                    ColType::Fixed => (global_const_col(ir, r.id), 1),
                    ColType::Custom => (global_custom_col(ir, r.commit_id? as u8, r.id), 1),
                })
            })
            .expect("a synthetic AIR's DAG")
        }
    }
}
