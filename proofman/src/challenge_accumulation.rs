use proofman_curves::{EcGFp5, EcMasFp5, curve::EllipticCurve};
use proofman_common::{CurveType, ProofCtx, ProofmanError, ProofmanResult};
use proofman_fields::{new_transcript, ExtensionField, Goldilocks, GoldilocksQuinticExtension, PrimeField64};
use proofman_verifier::global::{global_challenge, lattice_contribution};
use proofman_verifier::multilinear::MlHashFamily;
use std::ops::Add;
use proofman_util::{timer_start_debug, timer_stop_and_log_debug};
use std::sync::Mutex;

use crate::{to_goldilocks, ContributionsInfo, InstanceRoots};
use rayon::prelude::*;

/// Debug dump of per-instance root contributions plus the shared publics and proof
/// values. The caller gates this on the `print` flag of `calculate_internal_contributions`
/// (driven by the `DEBUG_CHALLENGES` switch in proofman.rs), so this function itself is an
/// unconditional dump. Runs on CPU and GPU (roots/values are host-side by this point).
fn print_challenges<F: PrimeField64>(pctx: &ProofCtx<F>, roots_contributions: &InstanceRoots<F>) {
    let fmt = |v: &[F]| v.iter().map(|x| x.as_canonical_u64().to_string()).collect::<Vec<_>>().join(", ");

    tracing::info!("··· Publics: [{}]", fmt(&pctx.get_publics()));
    tracing::info!("··· Proof values: [{}]", fmt(&pctx.get_proof_values()));

    let my_instances = pctx.dctx_get_process_instances();
    for instance_id in my_instances.iter() {
        // SAFETY: every commit of this proof has completed.
        let root_contribution = unsafe { roots_contributions.get(*instance_id) };
        let (airgroup_id, air_id) = pctx.dctx_get_instance_info(*instance_id).unwrap();
        tracing::info!(
            "··· Instance {} [{}:{}]: Root contribution: [{}, {}, {}, {}]",
            instance_id,
            airgroup_id,
            air_id,
            root_contribution[0],
            root_contribution[1],
            root_contribution[2],
            root_contribution[3]
        );
    }
}

pub fn calculate_internal_contributions<F>(
    pctx: &ProofCtx<F>,
    roots_contributions: &InstanceRoots<F>,
    values_contributions: &[Mutex<Vec<F>>],
    print: bool,
) -> Vec<Vec<u64>>
where
    F: PrimeField64,
    GoldilocksQuinticExtension: ExtensionField<F>,
{
    timer_start_debug!(CALCULATE_INTERNAL_CONTRIBUTION);
    if print {
        print_challenges(pctx, roots_contributions);
    }
    let my_instances = pctx.dctx_get_process_instances();

    let contributions_size = match pctx.global_info.curve {
        CurveType::None => pctx.global_info.lattice_size.unwrap(),
        _ => 10,
    };

    let mut values = vec![vec![F::ZERO; contributions_size]; my_instances.len()];

    values.par_iter_mut().zip(my_instances.par_iter()).for_each(|(values_row, instance_id)| {
        // SAFETY: every commit of this proof has completed.
        let root_contribution = unsafe { roots_contributions.get(*instance_id) };
        let mut values_to_hash =
            values_contributions[*instance_id].lock().expect("Missing values_contribution").clone();
        values_to_hash[4..8].copy_from_slice(&root_contribution[..4]);
        *values_row = instance_contribution(pctx, &values_to_hash);
    });

    // Sum contributions per airgroup (the circuit absorbs one stage1Hash per airgroup).
    let n_airgroups = pctx.global_info.air_groups.len();
    let mut grouped: Vec<Vec<Vec<F>>> = vec![Vec::new(); n_airgroups];
    for (row, instance_id) in values.into_iter().zip(my_instances.iter()) {
        let (airgroup_id, _) = pctx.dctx_get_instance_info(*instance_id).unwrap();
        grouped[airgroup_id].push(row);
    }
    let per_airgroup: Vec<Vec<u64>> =
        grouped.iter().map(|g| add_contributions(pctx, g).iter().map(|&x| x.as_canonical_u64()).collect()).collect();

    timer_stop_and_log_debug!(CALCULATE_INTERNAL_CONTRIBUTION);

    per_airgroup
}

/// One instance's contribution from `[rootC | root1 | circuitType | stage-1 airvalues]`: its hash,
/// as many elements as a curve point or the lattice takes.
pub fn instance_contribution<F>(pctx: &ProofCtx<F>, values_to_hash: &[F]) -> Vec<F>
where
    F: PrimeField64,
    GoldilocksQuinticExtension: ExtensionField<F>,
{
    if pctx.global_info.curve == CurveType::None {
        return lattice_contribution(ml_hash(pctx), contribution_width(pctx), &to_goldilocks(values_to_hash))
            .expect("the lattice size is a multiple of the transcript's chain width")
            .iter()
            .map(|v| F::from_u64(v.as_canonical_u64()))
            .collect();
    }
    // A curve takes the first 10 elements of the chain state.
    let mut hash = new_transcript::<F>(pctx.global_info.hash.as_str());
    hash.put(values_to_hash);
    let mut values_row = hash.get_chain_state();
    values_row.resize(10, F::ZERO);
    values_row
}

fn ml_hash<F: PrimeField64>(pctx: &ProofCtx<F>) -> MlHashFamily {
    MlHashFamily::from_id(pctx.global_info.hash.as_str()).expect("a hash family the verifier knows")
}

pub fn calculate_global_challenge<F>(
    pctx: &ProofCtx<F>,
    all_partial_contributions_u64: &[ContributionsInfo],
) -> ProofmanResult<[F; 3]>
where
    F: PrimeField64,
    GoldilocksQuinticExtension: ExtensionField<F>,
{
    // Contributions come from other workers: a wrong shape would index out of bounds below.
    let n_airgroups = pctx.global_info.air_groups.len();
    let width = contribution_width(pctx);
    for c in all_partial_contributions_u64 {
        if c.airgroup_id >= n_airgroups || c.challenge.len() != width {
            return Err(ProofmanError::InvalidProof(format!(
                "Invalid contribution from worker {}: airgroup {} of {}, {} values of {}",
                c.worker_index,
                c.airgroup_id,
                n_airgroups,
                c.challenge.len(),
                width
            )));
        }
    }

    // One aggregated contribution per airgroup, in airgroup order, as in the circuit.
    let sums: Vec<Vec<Goldilocks>> = (0..n_airgroups)
        .map(|airgroup_id| {
            let group: Vec<Vec<F>> = all_partial_contributions_u64
                .iter()
                .filter(|c| c.airgroup_id == airgroup_id)
                .map(|c| c.challenge.iter().map(|&x| F::from_u64(x)).collect())
                .collect();
            to_goldilocks(&aggregate_contributions(pctx, &group))
        })
        .collect();
    let stage1 = to_goldilocks(&pctx.get_proof_values_by_stage(1));
    let gc = global_challenge(ml_hash(pctx), &to_goldilocks(&pctx.get_publics()), &stage1, &sums);
    let global_challenge = gc.map(|v| F::from_u64(v.as_canonical_u64()));

    Ok(global_challenge)
}

/// Elements per contribution: two quintic coordinates of a curve point, or the lattice size.
fn contribution_width<F: PrimeField64>(pctx: &ProofCtx<F>) -> usize {
    match pctx.global_info.curve {
        CurveType::EcGFp5 | CurveType::EcMasFp5 => 10,
        CurveType::None => pctx.global_info.lattice_size.unwrap_or(0),
    }
}

fn identity_contribution<F: PrimeField64>(pctx: &ProofCtx<F>) -> Vec<F> {
    vec![F::ZERO; contribution_width(pctx)]
}

pub fn add_contributions<F>(pctx: &ProofCtx<F>, values: &[Vec<F>]) -> Vec<F>
where
    F: PrimeField64,
    GoldilocksQuinticExtension: ExtensionField<F>,
{
    if values.is_empty() {
        return identity_contribution(pctx);
    }
    match pctx.global_info.curve {
        CurveType::EcGFp5 => {
            let mut result = EcGFp5::hash_to_curve(
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][0..5]),
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][5..10]),
            );

            for value in values.iter().skip(1) {
                let curve_point = EcGFp5::hash_to_curve(
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[0..5]),
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[5..10]),
                );
                result = result.add(&curve_point);
            }

            let mut curve_point_values = vec![F::ZERO; 10];
            curve_point_values[0..5].copy_from_slice(result.x().as_basis_coefficients_slice());
            curve_point_values[5..10].copy_from_slice(result.y().as_basis_coefficients_slice());
            curve_point_values
        }

        CurveType::EcMasFp5 => {
            let mut result = EcMasFp5::hash_to_curve(
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][0..5]),
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][5..10]),
            );

            for value in values.iter().skip(1) {
                let curve_point = EcMasFp5::hash_to_curve(
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[0..5]),
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[5..10]),
                );
                result = result.add(&curve_point);
            }

            let mut curve_point_values = vec![F::ZERO; 10];
            curve_point_values[0..5].copy_from_slice(result.x().as_basis_coefficients_slice());
            curve_point_values[5..10].copy_from_slice(result.y().as_basis_coefficients_slice());
            curve_point_values
        }

        CurveType::None => {
            let mut result = vec![F::ZERO; pctx.global_info.lattice_size.unwrap()];
            for value in values.iter() {
                for (i, v) in value.iter().enumerate() {
                    result[i] = result[i].add(*v);
                }
            }
            result
        }
    }
}

pub fn aggregate_contributions<F>(pctx: &ProofCtx<F>, values: &[Vec<F>]) -> Vec<F>
where
    F: PrimeField64,
    GoldilocksQuinticExtension: ExtensionField<F>,
{
    // The identity is the zero vector, but `Ec*::new(0, 0)` is not infinity: skip it.
    let non_identity: Vec<Vec<F>> =
        values.iter().filter(|v| v.iter().any(|x| x.as_canonical_u64() != 0)).cloned().collect();
    if non_identity.is_empty() {
        return identity_contribution(pctx);
    }
    let values = non_identity.as_slice();
    match pctx.global_info.curve {
        CurveType::EcGFp5 => {
            let mut result = EcGFp5::new(
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][0..5]),
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][5..10]),
            );

            for value in values.iter().skip(1) {
                let curve_point = EcGFp5::new(
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[0..5]),
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[5..10]),
                );
                result = result.add(&curve_point);
            }

            let mut curve_point_values = vec![F::ZERO; 10];
            curve_point_values[0..5].copy_from_slice(result.x().as_basis_coefficients_slice());
            curve_point_values[5..10].copy_from_slice(result.y().as_basis_coefficients_slice());
            curve_point_values
        }

        CurveType::EcMasFp5 => {
            let mut result = EcMasFp5::new(
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][0..5]),
                GoldilocksQuinticExtension::from_basis_coefficients_slice(&values[0][5..10]),
            );

            for value in values.iter().skip(1) {
                let curve_point = EcMasFp5::new(
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[0..5]),
                    GoldilocksQuinticExtension::from_basis_coefficients_slice(&value[5..10]),
                );
                result = result.add(&curve_point);
            }

            let mut curve_point_values = vec![F::ZERO; 10];
            curve_point_values[0..5].copy_from_slice(result.x().as_basis_coefficients_slice());
            curve_point_values[5..10].copy_from_slice(result.y().as_basis_coefficients_slice());
            curve_point_values
        }

        CurveType::None => {
            let mut result = vec![F::ZERO; pctx.global_info.lattice_size.unwrap()];
            for value in values.iter() {
                for (i, v) in value.iter().enumerate() {
                    result[i] = result[i].add(*v);
                }
            }
            result
        }
    }
}
