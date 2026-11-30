use std::sync::Arc;

use proofman_witness::{WitnessComponent, execute, define_wc};
use proofman_common::{BufferPool, FromTrace, AirInstance, ProofCtx, SetupCtx, ProofmanResult};

use proofman_fields::PrimeField64;
use rand::{RngExt, SeedableRng, rngs::StdRng, rng};

use crate::Lookup0Trace;

define_wc!(Lookup0, "Lookup_0");

impl<F: PrimeField64> WitnessComponent<F> for Lookup0 {
    execute!(Lookup0Trace, 1);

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
            // Test hook for the bus debug: `BUS_FAULT=n` corrupts n lookups (fixed seed, so reruns match).
            let fault: usize = std::env::var("BUS_FAULT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let seed = if cfg!(feature = "debug") || fault > 0 { 0 } else { rng().random::<u64>() };
            let mut rng = StdRng::seed_from_u64(seed);

            let mut trace = Lookup0Trace::new_from_vec(buffer_pool.take_buffer())?;
            let num_rows = trace.num_rows();

            tracing::debug!("··· Starting witness computation stage {}", 1);

            let num_lookups = trace[0].sel.len();

            for j in 0..num_lookups {
                for i in 0..num_rows {
                    // Assumes
                    trace[i].f[2 * j] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                    trace[i].f[2 * j + 1] = F::from_u64(rng.random_range(0..=(1 << 63) - 1));
                    let selected = rng.random::<bool>();
                    trace[i].sel[j] = F::from_bool(selected);

                    // Proves
                    trace[i].t[2 * j] = trace[i].f[2 * j];
                    trace[i].t[2 * j + 1] = trace[i].f[2 * j + 1];
                    if selected {
                        trace[i].mul[j] = F::ONE;
                    } else {
                        trace[i].mul[j] = F::ZERO;
                    }
                }
            }

            // Row 7k+3 assumes [1_000_000 + k, f1], which nobody proves, and leaves its prove unassumed.
            for k in 0..fault {
                let i = (k * 7 + 3) % num_rows;
                trace[i].sel[0] = F::ONE;
                trace[i].mul[0] = F::ONE;
                trace[i].f[0] = F::from_u64(1_000_000 + k as u64);
            }

            let air_instance = AirInstance::new_from_trace(FromTrace::new(&mut trace));
            pctx.add_air_instance(air_instance, instance_ids[0]);
        }
        Ok(())
    }
}
