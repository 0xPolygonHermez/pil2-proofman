use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use colored::Colorize;
use proofman::{verify_basic_proofs, AirIrCache, BasicProofs};
use proofman_common::{initialize_logger, MpiCtx, ProofCtx, ProofType, SetupCtx, VerboseMode};
use proofman_fields::Goldilocks;
use proofman_util::{timer_start_info, timer_stop_and_log_info};

/// Verify the basic proofs a non-aggregated `prove` wrote (`basic_proofs.bin`), univariate and
/// multilinear alike, with the global challenge rederived from the instances.
#[derive(Parser)]
#[command(version, about, long_about = None)]
#[command(propagate_version = true)]
pub struct VerifyProofs {
    #[clap(short = 'p', long)]
    pub proofs: PathBuf,

    /// Proving key the proofs were generated with
    #[clap(short = 'k', long)]
    pub proving_key: PathBuf,

    /// Verbosity (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count, help = "Increase verbosity level")]
    pub verbose: u8,
}

impl VerifyProofs {
    pub fn run(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        println!("{} VerifyProofs", format!("{: >12}", "Command").bright_green().bold());
        println!();

        initialize_logger(self.verbose.into(), None);

        let proofs = BasicProofs::load(&self.proofs)?;
        let verbose: VerboseMode = self.verbose.into();
        let pctx = ProofCtx::<Goldilocks>::create_ctx(
            self.proving_key.clone(),
            false,
            verbose,
            Arc::new(MpiCtx::new()),
            false,
        )?;
        let sctx = SetupCtx::<Goldilocks>::new(&pctx.global_info, &ProofType::Basic, false, false)?;

        timer_start_info!(VERIFY_PROOFS);
        let result = verify_basic_proofs(&pctx, &sctx, &AirIrCache::default(), &proofs);
        timer_stop_and_log_info!(VERIFY_PROOFS);
        result?;
        Ok(())
    }
}
