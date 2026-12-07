// extern crate env_logger;
use clap::Parser;
use proofman_common::{json_to_debug_instances_map, DebugInfo};
use std::collections::HashMap;
use std::path::PathBuf;
use colored::Colorize;
use crate::commands::field::Field;
use proofman_fields::Goldilocks;

use proofman::SnarkWrapper;
use proofman::ProofMan;
use proofman::{ProvePhase, ProvePhaseInputs, ProvePhaseResult};
use proofman_common::{ModeName, ProofOptions, ProofmanOptions};

#[derive(Parser)]
#[command(version, about, long_about = None)]
#[command(propagate_version = true)]
pub struct ProveCmd {
    /// Witness computation dynamic library path
    #[clap(short = 'w', long)]
    pub witness_lib: PathBuf,

    /// ROM file path
    /// This is the path to the ROM file that the witness computation dynamic library will use
    /// to generate the witness.
    #[clap(short = 'e', long)]
    pub elf: Option<PathBuf>,

    /// Public inputs path
    #[clap(short = 'i', long)]
    pub public_inputs: Option<PathBuf>,

    /// Setup folder path
    #[clap(short = 'k', long)]
    pub proving_key: PathBuf,

    /// Setup folder path
    #[clap(short = 's', long)]
    pub proving_key_snark: Option<PathBuf>,

    /// Output dir path
    #[clap(short = 'o', long, default_value = "tmp")]
    pub output_dir: PathBuf,

    #[clap(long, default_value_t = Field::Goldilocks)]
    pub field: Field,

    #[clap(short = 'a', long, default_value_t = false)]
    pub aggregation: bool,

    #[clap(short = 'f', long, default_value_t = false)]
    pub compressed: bool,

    #[clap(short = 'y', long, default_value_t = false)]
    pub verify_proofs: bool,

    /// Verbosity (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count, help = "Increase verbosity level")]
    pub verbose: u8, // Using u8 to hold the number of `-v`

    #[clap(short = 'd', long)]
    pub debug: Option<Option<String>>,

    #[clap(short = 'c', long, value_name="KEY=VALUE", num_args(1..))]
    pub custom_commits: Vec<String>,

    #[clap(short = 'r', long, default_value_t = false)]
    pub no_rma: bool,

    #[clap(short = 'm', long, default_value_t = false)]
    pub minimal_memory: bool,

    #[clap(short = 't', long)]
    pub max_streams: Option<usize>,

    /// Cap on per-GPU recursive (aggregation) streams. Also memory-bounded.
    #[clap(long)]
    pub max_recursive_streams: Option<usize>,

    #[clap(short = 'n', long)]
    pub number_threads_witness: Option<usize>,

    #[clap(short = 'x', long)]
    pub max_witness_stored: Option<usize>,

    #[clap(short = 'g', long, default_value_t = false)]
    pub gpu: bool,

    /// Prove N times in one process and report per-run timings (run 1 is the cold one).
    #[clap(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub repeat: u32,
}

impl ProveCmd {
    /// Whether the run wraps a proof in the final SNARK of `-s`: only one that aggregates (`-a`) and
    /// does not verify constraints (`-d`) makes a vadcop_final proof.
    fn wraps_a_proof(&self, verify_constraints: bool) -> bool {
        self.proving_key_snark.is_some() && self.aggregation && !verify_constraints
    }

    pub fn run(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        println!("{} Prove", format!("{: >12}", "Command").bright_green().bold());
        println!();

        let debug_info = match &self.debug {
            None => DebugInfo::default(),
            Some(None) => DebugInfo::new_debug(),
            Some(Some(debug_value)) => json_to_debug_instances_map(self.proving_key.clone(), debug_value.clone())?,
        };

        let verify_constraints = debug_info.std_mode.name == ModeName::Debug;
        let wraps_a_proof = self.wraps_a_proof(verify_constraints);

        let mut options = ProofmanOptions::new();

        if let Some(max_streams) = self.max_streams {
            options.with_max_number_streams(max_streams);
        }
        if let Some(max_recursive_streams) = self.max_recursive_streams {
            options.with_max_number_recursive_streams(max_recursive_streams);
        }
        if let Some(number_threads_witness) = self.number_threads_witness {
            options.with_number_threads_pools_witness(number_threads_witness);
        }
        if let Some(max_witness_stored) = self.max_witness_stored {
            options.with_max_witness_stored(max_witness_stored);
        }
        if verify_constraints {
            options.verify_constraints();
        } else if !self.aggregation {
            options.no_aggregation();
        }
        if self.gpu {
            options.gpu();
        }
        if let Some(key) = self.proving_key_snark.as_ref().filter(|_| wraps_a_proof) {
            options.final_snark(key.clone());
        }
        options.verbose_mode(self.verbose.into());

        let mut custom_commits_map: HashMap<String, PathBuf> = HashMap::new();
        for commit in &self.custom_commits {
            if let Some((key, value)) = commit.split_once('=') {
                custom_commits_map.insert(key.to_string(), PathBuf::from(value));
            } else {
                eprintln!("Invalid commit format: {commit:?}");
            }
        }
        // Before the constructor: the const buffer reserves each custom commit's real
        // packed width only when sizing knows the file.
        options.custom_commits_fixed(custom_commits_map.clone());

        let proofman = ProofMan::<Goldilocks>::new(self.proving_key.clone(), options)?;
        proofman.register_custom_commits(custom_commits_map)?;
        // The final SNARK's wrapper of a run that wraps a proof, on proofman's buffers, as ZisK builds
        // it: loaded now, while they are idle, and proving after the vadcop_final.
        let snark_wrapper = match &self.proving_key_snark {
            Some(key) if wraps_a_proof => {
                let (aux_trace, d_buffers, reload_fixed_pols_gpu) = proofman.get_preallocated_buffers();
                Some(SnarkWrapper::<Goldilocks>::new_with_preallocated_buffers(
                    key,
                    self.verbose.into(),
                    Some(aux_trace),
                    self.gpu.then_some(d_buffers),
                    Some(reload_fixed_pols_gpu),
                    true,
                    self.gpu,
                )?)
            }
            _ => None,
        };

        let proof_options = ProofOptions::new(
            false,
            self.aggregation,
            !self.no_rma,
            self.compressed,
            self.verify_proofs,
            self.minimal_memory,
        );
        if debug_info.std_mode.name == ModeName::Debug {
            match self.field {
                Field::Goldilocks => proofman.verify_proof_constraints(
                    self.witness_lib.clone(),
                    self.public_inputs.clone(),
                    None,
                    &debug_info.clone(),
                    self.verbose.into(),
                )?,
            };
        } else {
            proofman.set_barrier();
            // Without aggregation the proof is its basic proofs: keep them for basic_proofs.bin.
            let save_basic = !self.aggregation && proofman.get_n_processes() == 1;
            proofman.keep_basic_proofs(save_basic);
            let mut times = Vec::with_capacity(self.repeat as usize);
            for run in 0..self.repeat {
                let started = std::time::Instant::now();
                let result = match self.field {
                    // Later runs reuse the registered library: registering it again duplicates its components.
                    Field::Goldilocks if run > 0 => {
                        proofman.set_partition(1, vec![0], 0)?;
                        proofman.generate_proof_from_lib(
                            ProvePhaseInputs::Full(),
                            proof_options.clone(),
                            ProvePhase::Full,
                        )?
                    }
                    Field::Goldilocks => proofman.generate_proof(
                        self.witness_lib.clone(),
                        self.public_inputs.clone(),
                        None,
                        self.verbose.into(),
                        proof_options.clone(),
                    )?,
                };

                if let ProvePhaseResult::Full(_, Some(vadcop_final_proof)) = result {
                    // Save the vadcop final proof using the struct's save method
                    vadcop_final_proof.save(self.output_dir.join("vadcop_final_proof.bin"))?;

                    if let Some(wrapper) = &snark_wrapper {
                        let snark_proof = proofman.generate_final_snark_proof(wrapper, &vadcop_final_proof, None)?;
                        snark_proof.save(self.output_dir.join("snark_proof.bin"))?;
                    }
                }
                if let Some(basic_proofs) = proofman.take_basic_proofs() {
                    std::fs::create_dir_all(&self.output_dir)?;
                    basic_proofs.save(self.output_dir.join("basic_proofs.bin"))?;
                }
                times.push(started.elapsed());
            }
            if self.repeat > 1 {
                super::prove_air::report_repeat("prove", &times);
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::ProveCmd;

    fn prove(args: &[&str]) -> ProveCmd {
        ProveCmd::try_parse_from(["prove", "-w", "libwitness.so", "-k", "provingKey"].iter().chain(args)).unwrap()
    }

    /// The final SNARK's wrapper is built only for a run that makes a vadcop_final proof to wrap.
    #[test]
    fn only_an_aggregated_proof_is_wrapped() {
        assert!(prove(&["-s", "provingKeySnark", "-a"]).wraps_a_proof(false));
        assert!(!prove(&["-s", "provingKeySnark", "-a"]).wraps_a_proof(true), "verify constraints");
        assert!(!prove(&["-s", "provingKeySnark"]).wraps_a_proof(false), "no aggregation");
        assert!(!prove(&["-a"]).wraps_a_proof(false), "no -s");
    }
}
