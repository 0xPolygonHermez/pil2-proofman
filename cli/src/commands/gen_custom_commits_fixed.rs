// extern crate env_logger;
use clap::Parser;
use libloading::{Library, Symbol};
use std::sync::Arc;
use proofman_common::{init_gpu_setup, CustomCommitValidation, MpiCtx, ProofCtx, ProofType, SetupCtx, SetupsVadcop};
use std::{collections::HashMap, path::PathBuf};
use colored::Colorize;
use crate::commands::field::Field;
use proofman_witness::{WitnessLibInitFn, WitnessManager};

use proofman_fields::Goldilocks;

#[derive(Parser)]
#[command(version, about, long_about = None)]
#[command(propagate_version = true)]
pub struct GenCustomCommitsFixedCmd {
    /// Witness computation dynamic library path
    #[clap(short, long)]
    pub witness_lib: PathBuf,

    /// ROM file path
    /// This is the path to the ROM file that the witness computation dynamic library will use
    /// to generate the witness.
    #[clap(short, long)]
    pub rom: Option<PathBuf>,

    /// Setup folder path
    #[clap(long)]
    pub proving_key: PathBuf,

    #[clap(long, default_value_t = Field::Goldilocks)]
    pub field: Field,

    /// Verbosity (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count, help = "Increase verbosity level")]
    pub verbose: u8, // Using u8 to hold the number of `-v`

    #[clap(short = 'c', long, value_name="KEY=VALUE", num_args(1..))]
    pub custom_commits: Vec<String>,

    #[clap(short = 'g', long, default_value_t = false)]
    pub gpu: bool,
}

impl GenCustomCommitsFixedCmd {
    pub fn run(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let mut custom_commits_map: HashMap<String, PathBuf> = HashMap::new();
        for commit in &self.custom_commits {
            if let Some((key, value)) = commit.split_once('=') {
                custom_commits_map.insert(key.to_string(), PathBuf::from(value));
            } else {
                eprintln!("Invalid commit format: {commit:?}");
            }
        }

        let mpi_ctx = Arc::new(MpiCtx::new());
        let mut pctx = ProofCtx::create_ctx(self.proving_key.clone(), false, self.verbose.into(), mpi_ctx, self.gpu)?;

        tracing::info!("{}", format!("{} GenCustomCommitsFixed", format!("{: >12}", "Command").bright_green().bold()));
        tracing::info!("");

        // This command generates the commit files, so it cannot size from them: worst case.
        let sctx = Arc::new(SetupCtx::<Goldilocks>::new(&pctx.global_info, &ProofType::Basic, false, self.gpu)?);

        init_gpu_setup(pctx.global_info.commitment_hash(), self.gpu)?;

        let setups_vadcop = Arc::new(SetupsVadcop::new(&pctx.global_info, false, false, self.gpu, None)?);
        pctx.set_device_buffers(&sctx, &setups_vadcop, false, self.gpu, 1, 1, 0, 0, 0, 0)?;
        pctx.initialize_custom_commits(custom_commits_map, &sctx, CustomCommitValidation::Skip)?;

        // Before wcm, so that it is dropped after it: wcm holds what the library made.
        let library = unsafe { Library::new(&self.witness_lib)? };

        let pctx = Arc::new(pctx);
        let wcm = Arc::new(WitnessManager::new(pctx.clone(), sctx.clone()));

        let witness_lib: Symbol<WitnessLibInitFn<Goldilocks>> = unsafe { library.get(b"init_library")? };
        let mut witness_lib = witness_lib(self.verbose.into(), None)?;
        witness_lib.register_witness(&wcm)?;

        wcm.gen_custom_commits_fixed().map_err(|e| e.into())
    }
}
