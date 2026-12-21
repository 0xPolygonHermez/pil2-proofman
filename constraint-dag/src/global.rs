//! What a global DAG's leaves read: the one resolver of the global verifiers (circom `GlobalConstraints`, C++
//! `verifyGlobalConstraints`).
//!
//! Every value is an extension element; a stage-1 proof or airgroup value is a base element (its first limb, the
//! others read as zero), as in an air. Challenges are numbered across stages: `(stage, stage_id)` is
//! `sum(num_challenges[..stage - 1]) + stage_id`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::format::{ConstraintDag, DagError, DagNode};
use crate::lower_code::ResolvedDag;
use crate::value_dim;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalTables {
    pub n_publics: u32,
    /// Challenges per stage, stage 1 first.
    pub num_challenges: Vec<u32>,
    /// Stage of each proof value, by id.
    pub proof_values_stage: Vec<u32>,
    /// Stage of each airgroup's values, by airgroup and id.
    pub airgroup_values_stage: Vec<Vec<u32>>,
    pub ext_dim: usize,
}

/// A resolved global leaf.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalLeaf {
    Number(String),
    Public(u32),
    /// The flat challenge index.
    Challenge(u32),
    ProofValue {
        id: u32,
        stage: u32,
    },
    AirgroupValue {
        airgroup: u32,
        id: u32,
        stage: u32,
    },
}

impl GlobalTables {
    /// The tables of a globalInfo JSON (`nPublics`, `numChallenges`, `proofValuesMap`, `aggTypes`).
    pub fn from_global_info(gi: &serde_json::Value) -> Result<Self, DagError> {
        let bad = |what: &str| DagError::Decode { what: format!("globalInfo: {what}") };
        let u32s = |v: &serde_json::Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
        let stages = |list: &serde_json::Value| -> Option<Vec<u32>> {
            list.as_array()?.iter().map(|v| u32s(&v["stage"])).collect()
        };
        Ok(GlobalTables {
            n_publics: u32s(&gi["nPublics"]).ok_or_else(|| bad("no nPublics"))?,
            num_challenges: (gi["numChallenges"].as_array().into_iter().flatten())
                .map(|n| u32s(n).ok_or_else(|| bad("numChallenges")))
                .collect::<Result<_, _>>()?,
            proof_values_stage: match gi.get("proofValuesMap") {
                Some(m) => stages(m).ok_or_else(|| bad("proofValuesMap without stages"))?,
                None => Vec::new(),
            },
            airgroup_values_stage: (gi["aggTypes"].as_array().ok_or_else(|| bad("no aggTypes"))?)
                .iter()
                .map(|g| stages(g).ok_or_else(|| bad("aggTypes without stages")))
                .collect::<Result<_, _>>()?,
            ext_dim: 3,
        })
    }

    /// Leaf `n` (at index `i`) with its references checked; `None` for an operation node.
    pub fn resolve(&self, i: u32, n: &DagNode) -> Result<Option<GlobalLeaf>, DagError> {
        let miss = |what: String| DagError::Unresolved { node: i, what };
        Ok(Some(match *n {
            DagNode::Add { .. } | DagNode::Sub { .. } | DagNode::Mul { .. } | DagNode::Neg { .. } => return Ok(None),
            DagNode::Const { ref value } => GlobalLeaf::Number(value.clone()),
            DagNode::Public { id } if id < self.n_publics => GlobalLeaf::Public(id),
            DagNode::Challenge { stage, stage_id } => {
                let k = stage.checked_sub(1).map(|k| k as usize);
                match k.and_then(|k| self.num_challenges.get(k).map(|&n| (k, n))) {
                    Some((k, n)) if stage_id < n => {
                        GlobalLeaf::Challenge(self.num_challenges[..k].iter().sum::<u32>() + stage_id)
                    }
                    _ => return Err(miss(format!("challenge {stage}.{stage_id}"))),
                }
            }
            DagNode::ProofValue { id } => match self.proof_values_stage.get(id as usize) {
                Some(&stage) => GlobalLeaf::ProofValue { id, stage },
                None => return Err(miss(format!("proof value {id}"))),
            },
            DagNode::AirgroupValue { airgroup_id: Some(g), id } => {
                match self.airgroup_values_stage.get(g as usize).and_then(|v| v.get(id as usize)) {
                    Some(&stage) => GlobalLeaf::AirgroupValue { airgroup: g, id, stage },
                    None => return Err(miss(format!("airgroup value {id} of airgroup {g}"))),
                }
            }
            ref n => return Err(miss(format!("{n:?} in a global DAG"))),
        }))
    }

    /// Dimension of a resolved leaf: 1 for a number, a public or a stage-1 value, the extension's otherwise.
    pub fn dim(&self, leaf: &GlobalLeaf) -> usize {
        match *leaf {
            GlobalLeaf::Number(_) | GlobalLeaf::Public(_) => 1,
            GlobalLeaf::Challenge(_) => self.ext_dim,
            GlobalLeaf::ProofValue { stage, .. } | GlobalLeaf::AirgroupValue { stage, .. } => {
                value_dim(stage, self.ext_dim)
            }
        }
    }

    /// A global `dag` with every leaf resolved and mapped by `leaf`, each root kept: what a verifier evaluates.
    pub fn resolve_dag<L>(
        &self,
        dag: &ConstraintDag,
        mut leaf: impl FnMut(u32, GlobalLeaf) -> Result<L, DagError>,
    ) -> Result<ResolvedDag<L>, DagError> {
        let leaves = (self.resolve_all(dag)?.into_iter().enumerate())
            .map(|(i, l)| l.map(|l| leaf(i as u32, l)).transpose())
            .collect::<Result<_, _>>()?;
        ResolvedDag::from_leaves(dag, dag.roots.iter().map(|r| r.node).collect(), leaves)
    }

    /// Every leaf of a global `dag` resolved (index = node; `None` for an operation node), the DAG checked first.
    pub fn resolve_all(&self, dag: &ConstraintDag) -> Result<Vec<Option<GlobalLeaf>>, DagError> {
        if !dag.is_global() {
            return Err(DagError::NonCanonical { node: 0, why: "not a global DAG" });
        }
        if dag.ext_dim as usize != self.ext_dim {
            return Err(DagError::NonCanonical { node: 0, why: "the DAG's extDim is not the tables'" });
        }
        dag.nodes.iter().enumerate().map(|(i, n)| self.resolve(i as u32, n)).collect()
    }
}
