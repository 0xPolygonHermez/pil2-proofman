use pil2_std_lib::Std;
use proofman_common::ProofmanResult;
use proofman_witness::{witness_library, WitnessLibrary, WitnessManager};

use proofman_fields::PrimeField64;
use proofman_fields::Goldilocks;
use rand::{rng, RngExt};
use proofman::register_std;

use crate::{DirectUpdateProdLocal, DirectUpdateProdGlobal, DirectUpdateSumLocal, DirectUpdateSumGlobal};

witness_library!(WitnessLib, Goldilocks);

impl<F: PrimeField64> WitnessLibrary<F> for WitnessLib {
    fn register_witness(&mut self, wcm: &WitnessManager<F>) -> ProofmanResult<()> {
        // Publics and proof values derive from it on every rank, so it must be the same on all.
        let mut seed = if cfg!(feature = "debug") { 0 } else { rng().random::<u64>() }.to_le_bytes().to_vec();
        wcm.get_pctx().mpi_ctx.broadcast(&mut seed);
        let seed = u64::from_le_bytes(seed[..8].try_into().unwrap());

        let std = Std::new(wcm.get_pctx(), wcm.get_sctx(), false)?;
        let direct_update_prod_local = DirectUpdateProdLocal::new();
        let direct_update_prod_global = DirectUpdateProdGlobal::new();
        let direct_update_sum_local = DirectUpdateSumLocal::new();
        let direct_update_sum_global = DirectUpdateSumGlobal::new();

        register_std(wcm, &std);
        direct_update_prod_local.set_seed(seed);
        direct_update_prod_global.set_seed(seed);
        direct_update_sum_local.set_seed(seed);
        direct_update_sum_global.set_seed(seed);

        wcm.register_component(direct_update_prod_local.clone());
        wcm.register_component(direct_update_prod_global.clone());
        wcm.register_component(direct_update_sum_local.clone());
        wcm.register_component(direct_update_sum_global.clone());
        Ok(())
    }
}
