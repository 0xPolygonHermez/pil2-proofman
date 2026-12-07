// extern crate env_logger;
use clap::Parser;
use proofman_verifier::VadcopFinalProof;
use proofman_common::{hash_family, initialize_logger, PublicsInfo, StarkInfo};
use proofman_fields::{Goldilocks, PrimeField64};
use proofman::{expand_compressed_proof, verify_proof};
use colored::Colorize;
use proofman_util::{timer_start_info, timer_stop_and_log_info};

#[derive(Parser)]
#[command(version, about, long_about = None)]
#[command(propagate_version = true)]
pub struct VerifyStark {
    #[clap(short = 'p', long)]
    pub proof: String,

    #[clap(short = 'k', long)]
    pub verkey: String,

    /// `publics_info.json` of the proving key: to print the program VK, and check it with `--program-vk`
    #[clap(long)]
    pub publics_info: Option<std::path::PathBuf>,

    /// The program VK the proof must be of, a JSON array of u64 (e.g. `[1,2,3,4]`). Without it, a
    /// valid proof of any program verifies
    #[clap(long, requires = "publics_info")]
    pub program_vk: Option<String>,

    /// Verbosity (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count, help = "Increase verbosity level")]
    pub verbose: u8, // Using u8 to hold the number of `-v`
}

impl VerifyStark {
    pub fn run(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        println!("{} VerifyStark", format!("{: >12}", "Command").bright_green().bold());
        println!();

        initialize_logger(self.verbose.into(), None);

        let proof = VadcopFinalProof::load(&self.proof)?;

        // The verifier is read from the proving key rather than compiled in: the
        // aggregator binds the application's publics into q_verify, so a verifier
        // generated for one application rejects proofs another's correct prover
        // produced. The setup artifacts sit next to the verkey, as
        // <base>.starkinfo.json / <base>.verifier.bin / <base>.verkey.json.
        let base = self
            .verkey
            .strip_suffix(".verkey.bin")
            .or_else(|| self.verkey.strip_suffix(".verkey.json"))
            .ok_or_else(|| {
                format!(
                    "--verkey must be a <name>.verkey.bin or <name>.verkey.json from a provingKey, got {}",
                    self.verkey
                )
            })?
            .to_string();

        // The C++ Merkle/transcript code reads the hash family from a process-global that only
        // `GlobalInfo::load` sets, and this command never loads a proving key -- leaving it unset
        // makes `get_hash_family` throw out of the FFI before a single proof is verified. The
        // family the prover used travels with the proof; a wrong one here only costs a failed
        // verification, never a false accept, because it changes the transcript and the roots.
        if let Some(refusal) = hash_family::family_refusal(&proof.hash) {
            return Err(format!("proof: {refusal}").into());
        }
        proofman_starks_lib_c::set_hash_family_c(&proof.hash);

        // The C++ verifier reads the flat proof.
        let stark_info: Option<StarkInfo> = match proof.compressed {
            true => Some(serde_json::from_str(&std::fs::read_to_string(base.clone() + ".starkinfo.json")?)?),
            false => None,
        };
        let expanded;
        let body: &[u64] = match &stark_info {
            Some(stark_info) if stark_info.multiproof => {
                let verkey: Vec<u64> = serde_json::from_str(&std::fs::read_to_string(base.clone() + ".verkey.json")?)?;
                expanded = expand_compressed_proof(&proof.proof_with_publics(), stark_info, &verkey, &proof.hash)?;
                &expanded[1 + proof.public_values.len()..]
            }
            _ => &proof.proof,
        };

        let program_vk = self.program_vk(&proof.public_values)?;

        timer_start_info!(VERIFY_STARK);
        let publics: Vec<Goldilocks> = proof.public_values.iter().map(|&x| Goldilocks::from_u64(x)).collect();
        let valid = verify_proof::<Goldilocks>(
            body,
            base.clone() + ".starkinfo.json",
            base.clone() + ".verifier.bin",
            base + ".verkey.json",
            Some(publics),
            None,
            None,
        );
        timer_stop_and_log_info!(VERIFY_STARK);

        if !valid {
            tracing::info!("··· {}", "\u{2717} Stark proof was not verified".bright_red().bold());
            Err("Stark proof was not verified".into())
        } else {
            tracing::info!("    {}", "\u{2713} Stark proof was verified".bright_green().bold());
            println!("{} {:?}", format!("{: >12}", "Publics").bright_green().bold(), proof.public_values);
            if let Some(vk) = program_vk {
                let pinned = if self.program_vk.is_some() { "pinned" } else { "NOT pinned" };
                println!("{} {vk:?} ({pinned})", format!("{: >12}", "Program VK").bright_green().bold());
            }
            Ok(())
        }
    }

    /// The proof's program VK, with `--publics-info`; one other than `--program-vk` is refused.
    fn program_vk(&self, publics: &[u64]) -> Result<Option<Vec<u64>>, Box<dyn std::error::Error + Send + Sync>> {
        let Some(info) = &self.publics_info else { return Ok(None) };
        let vk = PublicsInfo::from_file(info)?.program_vk(publics)?;
        if let Some(pinned) = &self.program_vk {
            if serde_json::from_str::<Vec<u64>>(pinned)? != vk {
                return Err(format!("the proof is of program VK {vk:?}, not of --program-vk's").into());
            }
        }
        Ok(Some(vk))
    }
}
