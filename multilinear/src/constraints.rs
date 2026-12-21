//! The verifier's constraints live in `proofman_verifier::multilinear`; this builds them for the hand-built test AIRs.

pub use proofman_verifier::multilinear::{bus_layout, MlBusKey, MlConstraints, MlRootLayout, MlScalars, MlVerifierKey};

/// The DAG of a hand-built [`AirIr`] (the crate's synthetic test AIRs, which have no setup).
#[cfg(any(test, feature = "testutil"))]
pub mod from_ir {
    use std::collections::BTreeMap;

    use constraint_dag::{ColRef, ColType, ConstraintDag, DagBoundary, DagNode, DagRoot, LowerTables};

    use super::{MlBusKey, MlConstraints, MlRootLayout};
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

    /// `ir`'s constraints and bus terms as a DAG, resolved against tables built from `ir` itself.
    pub fn test_constraints(ir: &AirIr) -> MlConstraints {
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
        let dag =
            ConstraintDag { version: ConstraintDag::VERSION, field: "gl".into(), ext_dim: 3, nodes: b.nodes, roots };
        let layout = MlRootLayout {
            n_constraints: ir.constraints.len(),
            bus: ir.bus.as_ref().map(|x| MlBusKey {
                n_terms: x.terms.len(),
                n_scalar_terms: x.scalar_terms.len(),
                result_airgroupvalue: x.result_airgroupvalue,
            }),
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
