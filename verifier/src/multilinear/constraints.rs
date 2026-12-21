//! The verifier's constraints: the setup's constraint DAG (`<AIR>.mlverifier.json`), checked and resolved once by
//! the `constraint-dag` crate, then evaluated on the claimed openings. The prover keeps its compiled `AirIr`.
//!
//! Roots, in order: the air's constraints and im roots (as `AirIr::constraints`), then each bus term's numerator
//! and denominator, then each scalar bus term's.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use constraint_dag::{ColRef, ConstraintDag, DagBoundary, DagError, DagField, LowerCtx, LowerTables, Operand, ResolvedDag};
use proofman_fields::Goldilocks;
use serde::{Deserialize, Serialize};

use super::{ext_u, kernel_index_of_boundary, Boundary, Ext, KernelSpec, MlError, MlShape};

/// The LogUp-GKR bus as the verifier sees it: how many terms, and where its result goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MlBusKey {
    pub n_terms: usize,
    pub n_scalar_terms: usize,
    /// Global index of the airgroup value carrying the bus result; `None` when it must be zero.
    pub result_airgroupvalue: Option<u32>,
}

impl MlBusKey {
    /// Variables of the fraction tree's term index.
    pub fn term_bits(&self) -> usize {
        bus_layout(self.n_terms).1
    }
}

/// How many roots of each kind the DAG has, in root order, and the bus they belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MlRootLayout {
    pub n_constraints: usize,
    pub bus: Option<MlBusKey>,
}

impl MlRootLayout {
    pub fn n_bus_terms(&self) -> usize {
        self.bus.map_or(0, |b| b.n_terms)
    }

    pub fn n_scalar_terms(&self) -> usize {
        self.bus.map_or(0, |b| b.n_scalar_terms)
    }

    pub fn n_roots(&self) -> usize {
        self.n_constraints + 2 * (self.n_bus_terms() + self.n_scalar_terms())
    }

    /// The roots of bus term `t`'s numerator and denominator.
    pub fn bus_term(&self, t: usize) -> (usize, usize) {
        let r = self.n_constraints + 2 * t;
        (r, r + 1)
    }

    /// The roots of scalar bus term `t`'s numerator and denominator.
    pub fn scalar_term(&self, t: usize) -> (usize, usize) {
        let r = self.n_constraints + 2 * (self.n_bus_terms() + t);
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
#[derive(Debug, Clone, PartialEq)]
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

    /// The DAG of an `<AIR>.mlverifier.json` value (`constraintDag` and `rootLayout`) resolved as [`Self::new`].
    pub fn from_value(
        v: &serde_json::Value,
        tables: LowerTables,
        col: impl Fn(&ColRef) -> Option<(usize, u8)>,
    ) -> Result<Self, MlError> {
        let dag = ConstraintDag::from_verifierinfo(v, DagField::Goldilocks)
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

    /// Whether some constraint holds at that boundary.
    pub fn has_boundary(&self, b: Boundary) -> bool {
        self.boundaries.contains(&b)
    }

    /// Round degree of the fused zerocheck + bus-input sumcheck: every-row constraints and bus terms, at least 1.
    #[allow(clippy::suspicious_arithmetic_impl)] // degrees add as max and multiply as sum
    pub fn degree(&self) -> usize {
        #[derive(Clone, Copy)]
        struct Deg(usize);
        impl core::ops::Add for Deg {
            type Output = Deg;
            fn add(self, o: Deg) -> Deg {
                Deg(self.0.max(o.0))
            }
        }
        impl core::ops::Sub for Deg {
            type Output = Deg;
            fn sub(self, o: Deg) -> Deg {
                self + o
            }
        }
        impl core::ops::Mul for Deg {
            type Output = Deg;
            fn mul(self, o: Deg) -> Deg {
                Deg(self.0 + o.0)
            }
        }
        impl core::ops::Neg for Deg {
            type Output = Deg;
            fn neg(self) -> Deg {
                self
            }
        }
        let l = &self.layout;
        let every_row = (0..l.n_constraints).filter(|&t| self.boundaries[t] == Boundary::EveryRow);
        let bus = (0..l.n_bus_terms()).flat_map(|t| <[usize; 2]>::from(l.bus_term(t)));
        let roots: Vec<usize> = every_row.chain(bus).collect();
        let degs = self.dag.eval_roots_at(&roots, |l| Some(Deg(matches!(l, Leaf::Col { .. }) as usize)));
        degs.expect("every leaf has a degree").into_iter().map(|d| d.0).max().unwrap_or(0).max(1)
    }

    /// The `(column, kernel)` claims a proof sends, kernel-major then by column (the multilinear evMap): every column
    /// slot each root reads at its offset's kernel, and each boundary constraint's at its corner.
    pub fn claims(&self, kernels: &[KernelSpec], shape: &MlShape) -> Result<Vec<(usize, usize)>, MlError> {
        let rotation = |offset: i32| kernels.iter().position(|k| *k == KernelSpec::Rot(offset));
        let mut set = BTreeSet::new();
        let mut add = |roots: &[usize], kernel: &dyn Fn(i32) -> Option<usize>| -> Result<(), MlError> {
            for l in self.dag.cone_leaves(roots).expect("roots in range") {
                if let Leaf::Col { col, offset, dim } = *l {
                    let k =
                        kernel(offset).ok_or_else(|| MlError::Malformed(format!("no kernel opens offset {offset}")))?;
                    set.extend((col..col + dim as usize).map(|c| (k, c)));
                }
            }
            Ok(())
        };
        add(&(0..self.dag.n_roots()).collect::<Vec<_>>(), &rotation)?;
        for b in [Boundary::FirstRow, Boundary::LastRow] {
            let roots: Vec<usize> = (0..self.layout.n_constraints).filter(|&t| self.boundaries[t] == b).collect();
            if !roots.is_empty() {
                let k = kernel_index_of_boundary(shape, kernels, b);
                add(&roots, &|_| Some(k))?;
            }
        }
        Ok(set.into_iter().map(|(k, c)| (c, k)).collect())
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

/// Row/term layout of the fraction-tree input: `index = row + t·2^n_bits` over
/// `M = terms.len().next_power_of_two()` terms — term bits in the high
/// variables, so the padded terms (`0/1`) are a virtual tail the prover never stores.
pub fn bus_layout(n_terms: usize) -> (usize, usize) {
    let cap = n_terms.next_power_of_two();
    (cap, cap.trailing_zeros() as usize)
}
