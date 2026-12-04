use std::sync::Arc;

use proofman_witness::{WitnessComponent, define_wc};
use proofman_common::{BufferPool, FromTrace, AirInstance, ProofCtx, SetupCtx, ProofmanResult};

use proofman_fields::PrimeField64;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{DirectUpdateSumLocalTrace, DirectUpdatePublicValues, DirectUpdateProofValues, DirectUpdateSumLocalAirValues};

define_wc!(DirectUpdateSumLocal, "DUPL    ");

impl<F: PrimeField64> WitnessComponent<F> for DirectUpdateSumLocal {
    // Publics and proof values go in on every rank, from the shared seed.
    fn execute(
        &self,
        pctx: Arc<ProofCtx<F>>,
        _sctx: Arc<SetupCtx<F>>,
        global_ids: &std::sync::RwLock<Vec<usize>>,
    ) -> ProofmanResult<()> {
        let global_id =
            pctx.add_instance(DirectUpdateSumLocalTrace::<F>::AIRGROUP_ID, DirectUpdateSumLocalTrace::<F>::AIR_ID)?;
        global_ids.write().unwrap().push(global_id);
        *self.instance_ids.write().unwrap() = vec![global_id];

        let shared = shared_values::<F>(self.seed.load(Ordering::Relaxed));
        let mut public_values = DirectUpdatePublicValues::from_vec_guard(pctx.get_publics());
        public_values.a_public_s[0] = shared.0[0];
        public_values.a_public_s[1] = shared.0[1];
        let mut proof_values = DirectUpdateProofValues::from_vec_guard(pctx.get_proof_values());
        proof_values.b_proofval_0_s = shared.0[2];
        proof_values.b_proofval_1_s = shared.0[3];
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

            let mut trace = DirectUpdateSumLocalTrace::new_from_vec(buffer_pool.take_buffer())?;
            let num_rows = trace.num_rows();

            tracing::debug!("··· Starting witness computation stage {}", 1);

            let chosen_index = rng.random_range(0..=num_rows - 1);
            let mut values: [F; 6] = [F::ZERO; 6];
            for i in 0..num_rows {
                for j in 0..2 {
                    trace[i].a[j] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                    trace[i].b[j] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                    trace[i].c[j] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                }

                trace[i].perform_operation = F::from_bool(i == chosen_index);
                if i == chosen_index {
                    let (shared, _) = shared_values::<F>(self.seed.load(Ordering::Relaxed));
                    trace[i].a = [shared[0], shared[1]];
                    trace[i].b = [shared[2], shared[3]];
                    values[4] = trace[i].c[0];
                    values[5] = trace[i].c[1];
                }
            }

            // Choose one direct update
            let mut air_values = DirectUpdateSumLocalAirValues::<F>::new();
            air_values.c_airval[0] = values[4];
            air_values.c_airval[1] = values[5];

            // Choose one direct update
            let h = rng.random::<bool>();
            air_values.perform_direct_update[0] = F::from_bool(h);
            air_values.perform_direct_update[1] = F::from_bool(!h);

            let air_instance = AirInstance::new_from_trace(FromTrace::new(&mut trace).with_air_values(&mut air_values));
            pctx.add_air_instance(air_instance, instance_ids[0]);
        }
        Ok(())
    }
}

/// The values this air shares with the publics and proof values, the same on every rank.
fn shared_values<F: PrimeField64>(seed: u64) -> ([F; 4], bool) {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x22);
    let values = std::array::from_fn(|_| F::from_u64(rng.random_range(0..=(1 << 63) - 1)));
    (values, rng.random::<bool>())
}
