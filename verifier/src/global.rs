//! The global part of a set of basic proofs, univariate or multilinear: the global challenge from the instances'
//! contributions, their airgroup values aggregated, and the global constraints (where the buses between airs close).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use constraint_dag::{ConstraintDag, DagError, DagField, GlobalLeaf, GlobalTables, ResolvedDag};
use proofman_fields::{hash_state, new_transcript, Field, Goldilocks};

use crate::multilinear::{verify_air, Ext, MlHashFamily, MlSeed, MlVerifierKey};
use crate::univariate::{AirConstraints, VerifierInfo};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlobalError {
    Malformed(String),
    Unsupported(String),
    /// Instance `index` of the set was rejected by its own verifier.
    Instance {
        index: usize,
        reason: String,
    },
    /// Global constraint `id` does not hold.
    Constraint(usize),
}

impl core::fmt::Display for GlobalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GlobalError::Malformed(m) => write!(f, "malformed: {m}"),
            GlobalError::Unsupported(m) => write!(f, "unsupported: {m}"),
            GlobalError::Instance { index, reason } => write!(f, "instance {index}: {reason}"),
            GlobalError::Constraint(id) => write!(f, "global constraint {id} does not hold"),
        }
    }
}

impl From<crate::multilinear::MlError> for GlobalError {
    fn from(e: crate::multilinear::MlError) -> Self {
        GlobalError::Malformed(format!("{e}"))
    }
}

fn malformed(e: DagError) -> GlobalError {
    GlobalError::Malformed(format!("{e:?}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggType {
    Sum,
    Prod,
}

/// What the global verifier reads of one air.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalAir {
    /// The fixed columns' commitment (the verkey).
    pub const_root: [Goldilocks; 4],
    pub circuit_type: u64,
    pub n_airgroup_values: usize,
    /// The stage of each air value.
    pub airvalue_stages: Vec<u32>,
}

impl GlobalAir {
    /// What an instance contributes from its flat proof, `[rootC | root1 | circuitType | stage-1 airvalues]`
    /// (both systems open with the airgroup values, the air values, 3 words each, then root1).
    pub fn contributed(&self, words: &[u64]) -> Result<Vec<Goldilocks>, GlobalError> {
        let at = 3 * (self.n_airgroup_values + self.airvalue_stages.len());
        let root1 = words.get(at..at + 4).ok_or_else(|| GlobalError::Malformed("proof too short".into()))?;
        let airvalues = (self.airvalue_stages.iter().enumerate().filter(|&(_, &st)| st == 1))
            .map(|(i, _)| words[3 * (self.n_airgroup_values + i)]);
        let words = root1.iter().copied().chain([self.circuit_type]).chain(airvalues);
        Ok(self.const_root.iter().copied().chain(words.map(Goldilocks::new)).collect())
    }
}

/// The global constraints, resolved once: each root must be zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalConstraints(ResolvedDag<Leaf>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Leaf {
    Number(Goldilocks),
    Public(u32),
    Challenge(u32),
    /// A stage-1 value reads its limb 0, as in an air.
    ProofValue {
        id: u32,
        base: bool,
    },
    AirgroupValue {
        airgroup: u32,
        id: u32,
        base: bool,
    },
}

impl GlobalConstraints {
    pub fn new(dag: &ConstraintDag, t: &GlobalTables) -> Result<Self, DagError> {
        let leaf = |_, l: GlobalLeaf| {
            let base = t.dim(&l) == 1;
            Ok(match l {
                // a validated constant is a canonical decimal below the Goldilocks prime
                GlobalLeaf::Number(c) => Leaf::Number(Goldilocks::new(c.parse().map_err(|_| DagError::Decode {
                    what: "a constant that is not a Goldilocks element".to_string(),
                })?)),
                GlobalLeaf::Public(k) => Leaf::Public(k),
                GlobalLeaf::Challenge(k) => Leaf::Challenge(k),
                GlobalLeaf::ProofValue { id, .. } => Leaf::ProofValue { id, base },
                GlobalLeaf::AirgroupValue { airgroup, id, .. } => Leaf::AirgroupValue { airgroup, id, base },
            })
        };
        t.resolve_dag(dag, leaf).map(GlobalConstraints)
    }

    /// Each constraint's value (zero when it holds); `None` when an input is shorter than a leaf reads.
    pub fn eval(
        &self,
        publics: &[Goldilocks],
        challenges: &[Ext],
        proof_values: &[Ext],
        airgroup_values: &[Vec<Ext>],
    ) -> Option<Vec<Ext>> {
        let limb0 = |v: Ext, base: bool| if base { Ext::from_base(v.value[0]) } else { v };
        self.0.eval_roots(|l| match *l {
            Leaf::Number(c) => Some(Ext::from_base(c)),
            Leaf::Public(k) => publics.get(k as usize).map(|&p| Ext::from_base(p)),
            Leaf::Challenge(k) => challenges.get(k as usize).copied(),
            Leaf::ProofValue { id, base } => proof_values.get(id as usize).map(|&v| limb0(v, base)),
            Leaf::AirgroupValue { airgroup, id, base } => {
                airgroup_values.get(airgroup as usize)?.get(id as usize).map(|&v| limb0(v, base))
            }
        })
    }
}

/// Everything the global verification of a set of basic proofs reads of the setup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalVerifierKey {
    pub hash: MlHashFamily,
    /// Elements per contribution.
    pub lattice_size: usize,
    pub tables: GlobalTables,
    /// Per airgroup, each airgroup value's aggregation.
    pub agg_types: Vec<Vec<AggType>>,
    /// By airgroup and air.
    pub airs: Vec<Vec<GlobalAir>>,
    /// `None` without global constraints.
    pub constraints: Option<GlobalConstraints>,
}

impl GlobalVerifierKey {
    /// The key of a globalInfo JSON and its airs; curve contributions are refused (deprecated).
    pub fn from_global_info(gi: &serde_json::Value, airs: Vec<Vec<GlobalAir>>) -> Result<Self, GlobalError> {
        let bad = |what: &str| GlobalError::Malformed(format!("globalInfo: {what}"));
        let hash = MlHashFamily::from_id(gi["hash"].as_str().ok_or_else(|| bad("no hash"))?)
            .map_err(|e| GlobalError::Unsupported(format!("{e:?}")))?;
        if gi.get("curve").is_some_and(|c| c != "None") {
            return Err(GlobalError::Unsupported("curve contributions".into()));
        }
        let lattice_size = gi["latticeSize"].as_u64().ok_or_else(|| bad("no latticeSize"))? as usize;
        let tables = GlobalTables::from_global_info(gi).map_err(malformed)?;
        let agg_types = (gi["aggTypes"].as_array().into_iter().flatten())
            .map(|g| {
                (g.as_array().into_iter().flatten())
                    .map(|a| match a["aggType"].as_u64() {
                        Some(0) => Ok(AggType::Sum),
                        Some(1) => Ok(AggType::Prod),
                        _ => Err(bad("aggType")),
                    })
                    .collect()
            })
            .collect::<Result<Vec<Vec<_>>, _>>()?;
        let n_airs: Vec<usize> =
            (gi["airs"].as_array().into_iter().flatten()).map(|g| g.as_array().map_or(0, |a| a.len())).collect();
        if airs.iter().map(Vec::len).ne(n_airs.iter().copied()) || agg_types.len() != n_airs.len() {
            return Err(bad("the airs given are not the globalInfo's"));
        }
        let constraints = match ConstraintDag::from_global_info(gi, DagField::Goldilocks).map_err(malformed)? {
            Some(dag) => Some(GlobalConstraints::new(&dag, &tables).map_err(malformed)?),
            None => None,
        };
        Ok(Self { hash, lattice_size, tables, agg_types, airs, constraints })
    }

    /// [`Self::from_global_info`] of the globalInfo JSON a generated verifier embeds.
    pub fn from_embedded(global_info: &str, airs: Vec<Vec<GlobalAir>>) -> Result<Self, GlobalError> {
        let gi = serde_json::from_str(global_info).map_err(|e| GlobalError::Malformed(format!("globalInfo: {e}")))?;
        Self::from_global_info(&gi, airs)
    }

    /// The global challenge of a set of basic proofs, from their contributions summed per airgroup.
    pub fn basic_challenge(
        &self,
        publics: &[Goldilocks],
        proof_values: &[Ext],
        instances: &[BasicInstance],
    ) -> Result<[Goldilocks; 3], GlobalError> {
        let mut sums = vec![vec![Goldilocks::ZERO; self.lattice_size]; self.airs.len()];
        for inst in instances {
            let air = (self.airs.get(inst.airgroup_id).and_then(|g| g.get(inst.air_id))).ok_or_else(|| {
                GlobalError::Malformed(format!("no air [{}:{}] in the key", inst.airgroup_id, inst.air_id))
            })?;
            let c = lattice_contribution(self.hash, self.lattice_size, &air.contributed(inst.words)?)?;
            sums[inst.airgroup_id].iter_mut().zip(c).for_each(|(s, v)| *s += v);
        }
        let stage1: Vec<Goldilocks> = (proof_values.iter().zip(&self.tables.proof_values_stage))
            .filter(|&(_, &st)| st == 1)
            .map(|(v, _)| v.value[0])
            .collect();
        Ok(global_challenge(self.hash, publics, &stage1, &sums))
    }

    /// Every challenge by flat id: stage 2's drawn from the global challenge, the others zero.
    pub fn challenges(&self, global_challenge: &[Goldilocks; 3]) -> Vec<Ext> {
        let n = &self.tables.num_challenges;
        let mut out = vec![Ext::ZERO; n.iter().sum::<u32>() as usize];
        let mut t = new_transcript::<Goldilocks>(self.hash.id());
        t.put(global_challenge);
        let first = n.first().copied().unwrap_or(0) as usize;
        for c in out.iter_mut().skip(first).take(n.get(1).copied().unwrap_or(0) as usize) {
            t.get_field(&mut c.value);
        }
        out
    }

    /// Each airgroup's values aggregated over `(airgroup_id, airgroup values)` instances.
    pub fn aggregate(&self, instances: &[(usize, &[Ext])]) -> Result<Vec<Vec<Ext>>, GlobalError> {
        let identity = |a: &AggType| if *a == AggType::Prod { Ext::ONE } else { Ext::ZERO };
        let mut acc: Vec<Vec<Ext>> = self.agg_types.iter().map(|g| g.iter().map(identity).collect()).collect();
        for &(airgroup_id, values) in instances {
            let (Some(types), Some(acc)) = (self.agg_types.get(airgroup_id), acc.get_mut(airgroup_id)) else {
                return Err(GlobalError::Malformed(format!("airgroup {airgroup_id} does not exist")));
            };
            if values.len() != types.len() {
                return Err(GlobalError::Malformed(format!(
                    "airgroup {airgroup_id}: {} airgroup values",
                    values.len()
                )));
            }
            for ((a, &v), ty) in acc.iter_mut().zip(values).zip(types) {
                match ty {
                    AggType::Sum => *a += v,
                    AggType::Prod => *a *= v,
                }
            }
        }
        Ok(acc)
    }

    /// The index of each global constraint that does not hold.
    pub fn failing_constraints(
        &self,
        publics: &[Goldilocks],
        global_challenge: &[Goldilocks; 3],
        proof_values: &[Ext],
        airgroup_values: &[Vec<Ext>],
    ) -> Result<Vec<usize>, GlobalError> {
        let Some(c) = &self.constraints else { return Ok(Vec::new()) };
        let values = c
            .eval(publics, &self.challenges(global_challenge), proof_values, airgroup_values)
            .ok_or_else(|| GlobalError::Malformed("a global constraint reads a value the proofs lack".into()))?;
        Ok(values.iter().enumerate().filter(|(_, v)| !v.is_zero()).map(|(i, _)| i).collect())
    }
}

/// The hash of `values`, expanded to `lattice_size` elements by chaining the hash over the transcript's chain width.
pub fn lattice_contribution(
    hash: MlHashFamily,
    lattice_size: usize,
    values: &[Goldilocks],
) -> Result<Vec<Goldilocks>, GlobalError> {
    let mut t = new_transcript::<Goldilocks>(hash.id());
    t.put(values);
    let chain = t.get_chain_state();
    let w = chain.len();
    if w == 0 || lattice_size < w || !lattice_size.is_multiple_of(w) {
        return Err(GlobalError::Malformed(format!("lattice size {lattice_size} over chain width {w}")));
    }
    let mut row = vec![Goldilocks::ZERO; lattice_size];
    row[..w].copy_from_slice(&chain);
    for j in 1..lattice_size / w {
        let (prev, next) = row.split_at_mut(j * w);
        next[..w].copy_from_slice(&prev[(j - 1) * w..]);
        hash_state(hash.id(), &mut next[..w]);
    }
    Ok(row)
}

/// The global challenge: the publics, the stage-1 proof values (if any), then each airgroup's aggregated
/// contribution, in airgroup order.
pub fn global_challenge(
    hash: MlHashFamily,
    publics: &[Goldilocks],
    stage1_proof_values: &[Goldilocks],
    airgroup_sums: &[Vec<Goldilocks>],
) -> [Goldilocks; 3] {
    let mut t = new_transcript::<Goldilocks>(hash.id());
    t.put(publics);
    if !stage1_proof_values.is_empty() {
        t.put(stage1_proof_values);
    }
    for sum in airgroup_sums {
        t.put(sum);
    }
    let mut gc = [Goldilocks::ZERO; 3];
    t.get_field(&mut gc);
    gc
}

/// One instance of a set of basic proofs: its air and its flat proof.
#[derive(Debug, Clone, Copy)]
pub struct BasicInstance<'a> {
    pub airgroup_id: usize,
    pub air_id: usize,
    pub words: &'a [u64],
}

/// Verify a set of basic proofs: the global challenge from the instances' contributions, each instance under it by
/// `verify` (returning its airgroup values), then the global constraints on the aggregated values. The global
/// challenge on success.
pub fn verify_basic(
    gvk: &GlobalVerifierKey,
    publics: &[Goldilocks],
    proof_values: &[Ext],
    instances: &[BasicInstance],
    mut verify: impl FnMut(&BasicInstance, &[Goldilocks; 3]) -> Result<Vec<Ext>, String>,
) -> Result<[Goldilocks; 3], GlobalError> {
    if publics.len() != gvk.tables.n_publics as usize || proof_values.len() != gvk.tables.proof_values_stage.len() {
        return Err(GlobalError::Malformed("publics or proof values of another shape".into()));
    }
    let global_challenge = &gvk.basic_challenge(publics, proof_values, instances)?;
    let mut values = Vec::with_capacity(instances.len());
    for (index, inst) in instances.iter().enumerate() {
        let v = verify(inst, global_challenge).map_err(|reason| GlobalError::Instance { index, reason })?;
        values.push((inst.airgroup_id, v));
    }
    let by_instance: Vec<(usize, &[Ext])> = values.iter().map(|(g, v)| (*g, v.as_slice())).collect();
    let aggregated = gvk.aggregate(&by_instance)?;
    match gvk.failing_constraints(publics, global_challenge, proof_values, &aggregated)?.first() {
        Some(&id) => Err(GlobalError::Constraint(id)),
        None => Ok(*global_challenge),
    }
}

/// A multilinear air of a set of basic proofs: its key and its fixed columns' commitment.
#[derive(Debug, Clone, PartialEq)]
pub struct MlAir {
    pub key: MlVerifierKey,
    pub const_root: [Goldilocks; 4],
}

/// [`crate::univariate::stark_verify_basic`] for one hash family, as a generated verifier instantiates it.
pub type UniVerifyFn = fn(
    &[u64],
    &[Goldilocks],
    &[Goldilocks; 4],
    &[Ext],
    &[Goldilocks; 3],
    &VerifierInfo,
    &AirConstraints,
) -> Option<Vec<Ext>>;

/// A univariate air of a set of basic proofs: its STARK geometry, constraints and constant root, and its verifier.
#[derive(Debug, Clone)]
pub struct UniAir {
    pub info: VerifierInfo,
    pub constraints: AirConstraints,
    pub const_root: [Goldilocks; 4],
    pub verify: UniVerifyFn,
}

/// An air's verifier in a set of basic proofs.
#[derive(Debug, Clone)]
pub enum BasicAir {
    Ml(MlAir),
    Uni(UniAir),
}

/// [`verify_basic`] with each instance verified by its air's verifier, `airs[airgroup][air]`.
pub fn verify_basic_airs(
    gvk: &GlobalVerifierKey,
    airs: &[Vec<BasicAir>],
    publics: &[Goldilocks],
    proof_values: &[Ext],
    instances: &[BasicInstance],
) -> Result<[Goldilocks; 3], GlobalError> {
    verify_basic(gvk, publics, proof_values, instances, |inst, gc| {
        let Some(air) = airs.get(inst.airgroup_id).and_then(|g| g.get(inst.air_id)) else {
            return Err(format!("air [{}:{}] has no verifier", inst.airgroup_id, inst.air_id));
        };
        match air {
            BasicAir::Ml(air) => {
                let seed = MlSeed::Global(Ext::from_array(gc));
                let proof = verify_air(&air.key, inst.words, publics, &air.const_root, seed, proof_values);
                proof.map(|p| p.airgroup_values).map_err(|e| e.to_string())
            }
            BasicAir::Uni(air) => {
                (air.verify)(inst.words, publics, &air.const_root, proof_values, gc, &air.info, &air.constraints)
                    .ok_or_else(|| "the univariate proof does not verify".to_string())
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use constraint_dag::{DagBoundary, DagNode, DagRoot};

    /// One airgroup (an extension sum), one air, two publics; the constraint `airgroupvalue - public0`.
    fn global_info(curve: &str) -> serde_json::Value {
        let dag = ConstraintDag {
            version: ConstraintDag::VERSION,
            field: "gl".into(),
            ext_dim: 3,
            nodes: vec![
                DagNode::AirgroupValue { airgroup_id: Some(0), id: 0 },
                DagNode::Public { id: 0 },
                DagNode::Sub { a: 0, b: 1 },
            ],
            roots: vec![DagRoot { node: 2, boundary: DagBoundary::Global, label: "bus".into() }],
        };
        serde_json::json!({
            "hash": "blake3", "curve": curve, "latticeSize": 16, "nPublics": 2, "numChallenges": [1, 2],
            "aggTypes": [[{"aggType": 0, "stage": 2}]], "airs": [[{"name": "A"}]],
            "globalConstraintDag": serde_json::to_value(&dag).unwrap(),
        })
    }

    fn key() -> GlobalVerifierKey {
        let air = GlobalAir {
            const_root: [Goldilocks::new(7); 4],
            circuit_type: 2,
            n_airgroup_values: 1,
            airvalue_stages: vec![],
        };
        GlobalVerifierKey::from_global_info(&global_info("None"), vec![vec![air]]).unwrap()
    }

    fn ext(a: u64) -> Ext {
        Ext::from_array(&[Goldilocks::new(a), Goldilocks::new(a + 1), Goldilocks::new(a + 2)])
    }

    #[test]
    fn a_curve_key_is_refused() {
        let r = GlobalVerifierKey::from_global_info(&global_info("EcMasFp5"), vec![vec![]]);
        assert!(matches!(r, Err(GlobalError::Unsupported(_))), "{r:?}");
    }

    #[test]
    fn stage_two_challenges_come_from_the_global_challenge() {
        let gc = [Goldilocks::new(1), Goldilocks::new(2), Goldilocks::new(3)];
        let ch = key().challenges(&gc);
        let mut t = new_transcript::<Goldilocks>("blake3");
        t.put(&gc);
        let mut want = [Ext::ZERO; 2];
        want.iter_mut().for_each(|c| t.get_field(&mut c.value));
        assert_eq!(ch, vec![Ext::ZERO, want[0], want[1]]);
    }

    #[test]
    fn the_global_constraint_closes_over_the_aggregated_values() {
        let k = key();
        let (w0, w1) = ([0u64; 7], [1u64; 7]);
        let insts = [
            BasicInstance { airgroup_id: 0, air_id: 0, words: &w0 },
            BasicInstance { airgroup_id: 0, air_id: 0, words: &w1 },
        ];
        let pv: [Ext; 0] = [];
        let values = |i: &BasicInstance| if i.words[0] == 0 { ext(10) } else { ext(20) };
        let sum = ext(10) + ext(20);
        let run = |public0: Goldilocks| {
            verify_basic(&k, &[public0, Goldilocks::ZERO], &pv, &insts, |i, _| Ok(vec![values(i)]))
        };
        // a base public cannot match a sum with extension limbs: the constraint fails
        assert_eq!(run(sum.value[0]), Err(GlobalError::Constraint(0)));

        let flat = |a: u64| Ext::from_base(Goldilocks::new(a));
        let gc = verify_basic(&k, &[Goldilocks::new(30), Goldilocks::ZERO], &pv, &insts, |i, _| {
            Ok(vec![if i.words[0] == 0 { flat(10) } else { flat(20) }])
        })
        .unwrap();
        assert_eq!(gc, k.basic_challenge(&[Goldilocks::new(30), Goldilocks::ZERO], &pv, &insts).unwrap());

        let rejected = verify_basic(&k, &[Goldilocks::new(30), Goldilocks::ZERO], &pv, &insts, |i, _| {
            if i.words[0] == 1 {
                Err("bad".into())
            } else {
                Ok(vec![flat(10)])
            }
        });
        assert_eq!(rejected, Err(GlobalError::Instance { index: 1, reason: "bad".into() }));
    }

    #[test]
    fn the_global_challenge_binds_every_root1() {
        let k = key();
        let (w0, mut w1) = ([0u64; 7], [0u64; 7]);
        let gc = |w1: &[u64]| {
            let insts = [
                BasicInstance { airgroup_id: 0, air_id: 0, words: &w0 },
                BasicInstance { airgroup_id: 0, air_id: 0, words: w1 },
            ];
            k.basic_challenge(&[Goldilocks::ZERO; 2], &[], &insts).unwrap()
        };
        let before = gc(&w1);
        w1[3] = 1;
        assert_ne!(before, gc(&w1), "root1 is words[3..7]");
        let short = [BasicInstance { airgroup_id: 0, air_id: 0, words: &w0[..6] }];
        assert!(matches!(k.basic_challenge(&[Goldilocks::ZERO; 2], &[], &short), Err(GlobalError::Malformed(_))));
    }

    #[test]
    fn aggregation_sums_and_multiplies() {
        let mut k = key();
        k.agg_types = vec![vec![AggType::Sum, AggType::Prod]];
        let (a, b) = ([ext(1), ext(2)], [ext(3), ext(4)]);
        let got = k.aggregate(&[(0, &a), (0, &b)]).unwrap();
        assert_eq!(got, vec![vec![ext(1) + ext(3), ext(2) * ext(4)]]);
        assert!(k.aggregate(&[(1, &a)]).is_err(), "no airgroup 1");
        assert!(k.aggregate(&[(0, &a[..1])]).is_err(), "a value short");
    }
}
