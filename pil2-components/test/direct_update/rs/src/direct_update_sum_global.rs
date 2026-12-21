use std::sync::Arc;

use proofman_witness::{WitnessComponent, define_wc};
use proofman_common::{BufferPool, FromTrace, AirInstance, ProofCtx, SetupCtx, ProofmanResult};

use proofman_fields::PrimeField64;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{DirectUpdateSumGlobalTrace, DirectUpdatePublicValues, DirectUpdateProofValues};

define_wc!(DirectUpdateSumGlobal, "DUSG    ");

impl<F: PrimeField64> WitnessComponent<F> for DirectUpdateSumGlobal {
    // Publics and proof values go in on every rank, from the shared seed.
    fn execute(
        &self,
        pctx: Arc<ProofCtx<F>>,
        _sctx: Arc<SetupCtx<F>>,
        global_ids: &std::sync::RwLock<Vec<usize>>,
    ) -> ProofmanResult<()> {
        let global_id =
            pctx.add_instance(DirectUpdateSumGlobalTrace::<F>::AIRGROUP_ID, DirectUpdateSumGlobalTrace::<F>::AIR_ID)?;
        global_ids.write().unwrap().push(global_id);
        *self.instance_ids.write().unwrap() = vec![global_id];

        let shared = shared_values::<F>(self.seed.load(Ordering::Relaxed));
        let mut public_values = DirectUpdatePublicValues::from_vec_guard(pctx.get_publics());
        public_values.c_public_s[0] = shared.0[0];
        public_values.c_public_s[1] = shared.0[1];
        let mut proof_values = DirectUpdateProofValues::from_vec_guard(pctx.get_proof_values());
        proof_values.d_proofval_0_s = shared.0[2];
        proof_values.d_proofval_1_s = shared.0[3];
        // Choose one direct update
        proof_values.perform_global_update_0_s = F::from_bool(shared.1);
        proof_values.perform_global_update_1_s = F::from_bool(!shared.1);
        Ok(())
    }

    fn calculate_witness(
        &self,
        stage: u32,
        pctx: Arc<ProofCtx<F>>,
        _sctx: Arc<SetupCtx<F>>,
        instance_ids: &[usize],
        _n_cores: usize,
        buffer_pool: &dyn BufferPool<F>,
    ) -> ProofmanResult<()> {
        if stage == 1 {
            let mut rng = StdRng::seed_from_u64(self.seed.load(Ordering::Relaxed));

            let mut trace = DirectUpdateSumGlobalTrace::new_from_vec(buffer_pool.take_buffer())?;
            let num_rows = trace.num_rows();

            tracing::debug!("··· Starting witness computation stage {}", 1);

            let chosen_index = rng.random_range(0..=num_rows - 1);
            for i in 0..num_rows {
                for j in 0..2 {
                    trace[i].c[j] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                    trace[i].d[j] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                }

                trace[i].perform_operation = F::from_bool(i == chosen_index);
                if i == chosen_index {
                    let (shared, _) = shared_values::<F>(self.seed.load(Ordering::Relaxed));
                    trace[i].c = [shared[0], shared[1]];
                    trace[i].d = [shared[2], shared[3]];
                }
            }

            let air_instance = AirInstance::new_from_trace(FromTrace::new(&mut trace));
            pctx.add_air_instance(air_instance, instance_ids[0]);
        }
        Ok(())
    }
}

/// The values this air shares with the publics and proof values, the same on every rank.
fn shared_values<F: PrimeField64>(seed: u64) -> ([F; 4], bool) {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x44);
    let values = std::array::from_fn(|_| F::from_u64(rng.random_range(0..=(1 << 63) - 1)));
    (values, rng.random::<bool>())
}
