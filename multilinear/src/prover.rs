//! The multilinear STARK prover.

use proofman_fields::{Field, Goldilocks};
use proofman_util::{timer_start_debug, timer_stop_and_log_debug};

use crate::pcs::{combine_columns, Whir, WhirCommitment};
use crate::eq::{eq_evals, skip_kernel_table};
use crate::error::MlError;
use crate::hypercube::{dot_base_ext, dot_base_ext_rotated, Ext};
use crate::ir::AirIr;
use crate::logup_gkr::BusProver;
use crate::reduction::{SparseReduction, REDUCTION_STREAM_ROUNDS};
use crate::sumcheck::SumcheckOracle;
use crate::transcript::Grind;
use crate::constraints::MlVerifierKey;
use crate::zerocheck::{KernelSpec, ZerocheckOracle};
pub use proofman_verifier::multilinear::{
    absorb_late_values, challenge_ids_for_stage, powers, stage2_challenges, start_transcript, MlProof, MlSeed,
};

/// Generate a proof that `witness` satisfies `ir`'s constraints.
#[allow(clippy::too_many_arguments)]
pub fn prove_air(
    ir: &AirIr,
    vk: &MlVerifierKey,
    witness: &[Vec<Vec<Goldilocks>>],
    consts: &[Vec<Goldilocks>],
    const_matrix: Option<&WhirCommitment>,
    customs: &[Vec<Vec<Goldilocks>>],
    custom_matrices: Option<&[WhirCommitment]>,
    publics: &[Goldilocks],
    seed: MlSeed,
    air_values: &[Ext],
    airgroup_values: &[Ext],
    proof_values: &[Ext],
) -> Result<MlProof, MlError> {
    if ir.shape != vk.shape {
        return Err(MlError::Malformed(format!("{}: the prover's IR is not the verifying key's AIR", ir.name)));
    }
    // The challenges come from the transcript, so no stage can follow them.
    if ir.n_stages() != 1 || witness.len() != 1 {
        return Err(MlError::Unsupported(format!("{} witness stages; only stage 1 is proven", ir.n_stages())));
    }
    if air_values.len() != ir.airvalue_stages.len() || airgroup_values.len() != ir.airgroupvalue_stages.len() {
        return Err(MlError::Malformed("air/airgroup value count mismatch".into()));
    }
    if proof_values.len() != ir.proofvalue_stages.len() {
        return Err(MlError::Malformed(format!("expected {} proof values", ir.proofvalue_stages.len())));
    }
    if customs.len() != ir.custom_commits.len()
        || customs.iter().zip(ir.custom_commits.iter()).any(|(cols, cc)| cols.len() != cc.n_cols as usize)
    {
        return Err(MlError::Malformed("custom commit shape mismatch".into()));
    }
    if ir.params.n_ood_samples != 1 {
        // The setup's security accounting must match what the protocol draws.
        return Err(MlError::Unsupported(format!(
            "params pin {} OOD samples per block; the protocol implements exactly 1",
            ir.params.n_ood_samples
        )));
    }

    let airgroup_id = ir.airgroup_id;
    let air_id = ir.air_id;
    let n_bits = ir.n_bits;

    let m = n_bits as usize;
    let params = &ir.params;

    {
        let every_row = ir.constraints.iter().filter(|c| c.boundary == crate::ir::Boundary::EveryRow).count();
        let bus_terms = ir.bus.as_ref().map(|b| b.terms.len() + b.scalar_terms.len()).unwrap_or(0);
        let ks = crate::pcs::fold_schedule(params, m.max(1)).unwrap_or_default();
        let n_rounds = ks.len();
        let queries = crate::pcs::block_query_counts(params, n_rounds).unwrap_or_default();
        let folding_factors = format!("[{}]", ks.iter().map(|k| format!("2^{k}")).collect::<Vec<_>>().join(", "));
        tracing::debug!(
            "Parameters [{}]:\n\
             \x20   Proof System:            Multilinear\n\
             \x20   PCS:                     WHIR\n\
             \x20   Hash Function:           {}\n\
             \x20   Field:                   Goldilocks\n\
             \x20   Field Extension:         Cubic\n\
             \x20   Target Security Bits:    {}\n\
             \x20   Trace Length:            2^{m}\n\
             \x20   Rate:                    1/2^{}\n\
             \x20   Domain Size:             2^{}\n\
             \x20   Batch Size:              {}\n\
             \x20   Rounds:                  {n_rounds}\n\
             \x20   Folding Factors:         {folding_factors}\n\
             \x20   Early Stop Degree:       2^{}\n\
             \x20   N Queries:               {queries:?}\n\
             \x20   N OOD Samples:           {:?}\n\
             \x20   Grinding Bits:           {:?}\n\
             \x20   Last Level Verification: {}\n\
             \x20   Number of Constraints:   {every_row}\n\
             \x20   Number of Bus Arguments: {bus_terms}\n\
             \x20   Univariate Skip Bits:  {}",
            ir.name,
            params.hash.id(),
            params.target_security_bits,
            params.log_blowup,
            m + params.log_blowup,
            ir.total_cols(),
            params.log_final_poly_len,
            vec![params.n_ood_samples; n_rounds.saturating_sub(1)],
            params.grinding,
            params.last_level_verification,
            params.univariate_skip_bits,
        );
    }

    // --- Step 1: Trace Commitments ---
    timer_start_debug!(ML_PROVE_COMMIT);

    fn refs(cols: &[Vec<Goldilocks>]) -> Vec<&[Goldilocks]> {
        cols.iter().map(Vec::as_slice).collect()
    }
    let const_cols = refs(consts);
    let custom_cols: Vec<Vec<&[Goldilocks]>> = customs.iter().map(|c| refs(c)).collect();

    // Fixed columns are known at setup time; reuse the prebuilt commitment
    // (loaded from the proving key) when supplied, otherwise build it here.
    let owned_const_matrix;
    let const_matrix: Option<&WhirCommitment> = if ir.n_const_cols == 0 {
        None
    } else {
        Some(match const_matrix {
            Some(m) => m,
            None => {
                owned_const_matrix = Whir::commit(&const_cols, params);
                &owned_const_matrix
            }
        })
    };

    // Custom (fixed) columns are setup-time constants; reuse precomputed
    // commitments when supplied (once per AIR), otherwise build them here.
    // Either way the roots are absorbed in `ir.custom_commits` order, so the
    // transcript is identical.
    let owned_custom_matrices: Vec<WhirCommitment>;
    let custom_matrices: &[WhirCommitment] = match custom_matrices {
        Some(ms) => {
            if ms.len() != ir.custom_commits.len() {
                return Err(MlError::Malformed("custom commitment count mismatch".into()));
            }
            ms
        }
        None => {
            owned_custom_matrices = custom_cols.iter().map(|cols| Whir::commit(cols, params)).collect();
            &owned_custom_matrices
        }
    };

    // Stage 1 (the only stage).
    let stage_cols: Vec<Vec<&[Goldilocks]>> = witness.iter().filter(|cols| !cols.is_empty()).map(|c| refs(c)).collect();
    let stage_matrices: Vec<WhirCommitment> = stage_cols.iter().map(|cols| Whir::commit(cols, params)).collect();
    // Each committed matrix's columns, in global column order; the openings re-encode from them.
    let mut columns: Vec<&[&[Goldilocks]]> = stage_cols.iter().map(Vec::as_slice).collect();
    columns.extend(const_matrix.map(|_| const_cols.as_slice()));
    columns.extend(custom_cols.iter().map(Vec::as_slice));
    timer_stop_and_log_debug!(ML_PROVE_COMMIT);

    let custom_roots: Vec<[Goldilocks; 4]> = custom_matrices.iter().map(Whir::commitment_root).collect();
    let (mut transcript, challenges) = start_transcript(
        ir,
        seed,
        const_matrix.map(Whir::commitment_root).as_ref(),
        &custom_roots,
        stage_matrices.first().map(Whir::commitment_root).as_ref(),
        publics,
        air_values,
        proof_values,
    );
    let challenges = &challenges[..];

    // --- LogUp-GKR bus: build the fraction tree (transcript-free) and fix the
    // result airgroup value before anything absorbs or evaluates it.
    timer_start_debug!(ML_PROVE_BUS_BUILD);
    let mut airgroup_values = airgroup_values.to_vec();
    let bus_prover = match &ir.bus {
        Some(bus) => {
            let bp = BusProver::build(
                ir,
                bus,
                witness,
                consts,
                customs,
                publics,
                challenges,
                air_values,
                &airgroup_values,
                proof_values,
            )?;
            if let Some(idx) = bus.result_airgroupvalue {
                airgroup_values[idx as usize] = bp.result;
            }
            Some(bp)
        }
        None => None,
    };
    let airgroup_values = &airgroup_values[..];
    timer_stop_and_log_debug!(ML_PROVE_BUS_BUILD);

    absorb_late_values(&mut transcript, ir, air_values, airgroup_values);

    // --- Step 2: LogUp-GKR walk first; its row point is the zerocheck's `r`.
    timer_start_debug!(ML_PROVE_BUS_WALK);
    // The walk consumes the tree, freeing each layer once read.
    let (bus_proof, bus_input) = match (&ir.bus, bus_prover) {
        (Some(bus), Some(bp)) => {
            let (proof, input) = bp.prove(ir, bus, &mut transcript);
            (Some(proof), Some(input))
        }
        _ => (None, None),
    };
    timer_stop_and_log_debug!(ML_PROVE_BUS_WALK);

    // --- Step 3: one sumcheck for the constraints and the bus input layer ---
    let l = ir.params.univariate_skip_bits.min(m);
    let r = match &bus_input {
        Some(b) => b.u_row.clone(),
        None => transcript.challenges(m),
    };
    let alpha = transcript.challenge();
    let beta = if bus_input.is_some() { transcript.challenge() } else { Ext::ZERO };

    timer_start_debug!(ML_PROVE_ZEROCHECK_SETUP);
    let mut oracle = ZerocheckOracle::with_roots(
        ir,
        witness,
        consts,
        customs,
        publics,
        challenges,
        air_values,
        airgroup_values,
        proof_values,
        &r,
        ZerocheckOracle::constraint_roots(ir, alpha),
        vk.degree,
        l,
    );
    if let (Some(bus), Some(b)) = (&ir.bus, &bus_input) {
        oracle.push_live_roots(crate::logup_gkr::bus_roots(b, bus, beta));
    }
    timer_stop_and_log_debug!(ML_PROVE_ZEROCHECK_SETUP);

    timer_start_debug!(ML_PROVE_ZEROCHECK_ROUNDS);
    let mut zerocheck_round_polys = Vec::with_capacity(m - l + 1);
    let mut skip_gamma = Ext::ZERO;
    if l > 0 {
        let v = oracle.skip_round_evals();
        transcript.absorb_exts(&v);
        skip_gamma = transcript.challenge();
        oracle.skip_bind(skip_gamma);
        zerocheck_round_polys.push(v);
    }

    let mut lambda_x = Vec::with_capacity(m - l);
    for _ in 0..(m - l) {
        let evals = oracle.round_evals();
        let sent = evals[1..].to_vec();
        transcript.absorb_exts(&sent);
        let ch = transcript.challenge();
        oracle.bind(ch);
        zerocheck_round_polys.push(sent);
        lambda_x.push(ch);
    }
    drop(oracle);
    timer_stop_and_log_debug!(ML_PROVE_ZEROCHECK_ROUNDS);

    // --- Step 3: Opening Reductions ---
    timer_start_debug!(ML_PROVE_CLAIMS);

    // Every rotation kernel is the base skip kernel shifted, K_s[b] = K_0[(b − s) mod 2^m], so only
    // K_0 is built; corner kernels are unit vectors.
    let kernels = vk.kernels();
    let k0 = skip_kernel_table(l, skip_gamma, &lambda_x);
    let all_cols: Vec<&[Goldilocks]> = columns.concat();

    // Only the (column, kernel) pairs the constraints and the bus read are claimed.
    let pairs = &vk.claims;
    let claims: Vec<Ext> = crate::par::map_slice(pairs, |&(col, k)| match kernels[k] {
        KernelSpec::Point(row) => Ext::from_base(all_cols[col][row as usize]),
        KernelSpec::Rot(s) => dot_base_ext_rotated(all_cols[col], &k0, s as i64),
    });
    transcript.absorb_exts(&claims);

    // One sumcheck reduces every claim to the columns' values at a shared point `u`.
    let gamma = transcript.challenge();
    let reduction = SparseReduction::new(&all_cols, &k0, &kernels, pairs, &powers(gamma, pairs.len()));
    let (reduction_round_polys, u) = reduction.prove(&mut transcript, REDUCTION_STREAM_ROUNDS);
    let eq_u = eq_evals(&u);
    let column_evals: Vec<Ext> = crate::par::map_slice(&all_cols, |col| dot_base_ext(col, &eq_u));
    drop(eq_u);
    transcript.absorb_exts(&column_evals);

    // Φ = Σ_j δ^j w_j, committed after its value at `u` is fixed; block 1 of the opening folds it.
    let batching_nonce = transcript.grind(params.grinding.batching);
    let delta = transcript.challenge();
    let phi_table = combine_columns(&all_cols, &powers(delta, all_cols.len()));
    let phi_commit = Whir::commit_batched(&phi_table, params);
    let phi_root = Whir::batched_root(&phi_commit);
    transcript.absorb_root(&phi_root);
    timer_stop_and_log_debug!(ML_PROVE_CLAIMS);

    // --- The Opening Proof of `Φ̃(u)`.
    timer_start_debug!(ML_PROVE_OPENING);
    let mut matrices: Vec<&WhirCommitment> = stage_matrices.iter().collect();
    matrices.extend(const_matrix);
    matrices.extend(custom_matrices.iter());
    let opening = Whir::open(params, &mut transcript, phi_table, &u, &phi_commit, &matrices, &columns);
    timer_stop_and_log_debug!(ML_PROVE_OPENING);

    Ok(MlProof {
        airgroup_id,
        air_id,
        n_bits,
        stage_roots: stage_matrices.iter().map(Whir::commitment_root).collect(),
        const_root: const_matrix.map(Whir::commitment_root).unwrap_or([Goldilocks::ZERO; 4]),
        custom_roots,
        zerocheck_round_polys,
        bus: bus_proof,
        claims,
        reduction_round_polys,
        column_evals,
        batching_nonce,
        phi_root,
        opening,
        publics: publics.to_vec(),
        air_values: air_values.to_vec(),
        airgroup_values: airgroup_values.to_vec(),
        proof_values: proof_values.to_vec(),
    })
}
