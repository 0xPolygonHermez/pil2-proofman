use std::sync::Arc;

use proofman_witness::{WitnessComponent, execute, define_wc};
use proofman_common::{BufferPool, FromTrace, AirInstance, ProofCtx, SetupCtx, ProofmanResult};

use proofman_fields::PrimeField64;

use crate::Permutation3_6Trace;

define_wc!(Permutation3, "Perm3   ");

impl<F: PrimeField64> WitnessComponent<F> for Permutation3 {
    execute!(Permutation3_6Trace, 1);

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
            let mut trace = Permutation3_6Trace::new_from_vec(buffer_pool.take_buffer())?;
            let num_rows = trace.num_rows();

            // The proves are the assumes rotated across columns; sel is 1 so every term counts.
            for i in 0..num_rows {
                for j in 0..3 {
                    let v = F::from_u64((3 * i + j + 1) as u64);
                    trace[i].a[j] = v;
                    trace[i].c[(j + 1) % 3] = v;
                    trace[i].sel[j] = F::from_bool(true);
                }
            }

            let air_instance = AirInstance::new_from_trace(FromTrace::new(&mut trace));
            pctx.add_air_instance(air_instance, instance_ids[0]);
        }
        Ok(())
    }
}
