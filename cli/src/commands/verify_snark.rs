// extern crate env_logger;
use clap::{ArgGroup, Parser};
use proofman_common::{initialize_logger, PublicsInfo};
use proofman::{SnarkProof, verify_snark_proof_with_expected};
use colored::Colorize;
use std::path::PathBuf;

/// Verify a final SNARK proof, snark_proof.bin: PLONK and FFLONK with snarkjs, pilfflonk with its JS
/// verifier (Node.js), against a pinned statement, as the Solidity verifier does. Exits with 0 only if
/// it verifies
#[derive(Parser)]
#[command(version, long_about = None)]
#[command(propagate_version = true)]
#[command(group(ArgGroup::new("statement").required(true).args(["publics_info", "snark_publics"])))]
pub struct VerifySnark {
    /// The proof prove-snark wrote, snark_proof.bin
    #[clap(short = 'p', long)]
    pub proof: String,

    /// The final SNARK's verification key: final/final.verkey.json, snarkjs's, for PLONK and FFLONK;
    /// final/provingKey/<name>/pilfflonk/pilfflonk.vkey.json for pilfflonk
    #[clap(short = 'k', long)]
    pub verkey: PathBuf,

    /// `publics_info.json` of the proving key: how the publics the proof carries are hashed
    #[clap(long, requires = "rootc")]
    pub publics_info: Option<PathBuf>,

    /// The trusted rootC: the key's vadcop_final.verkey.json, a JSON array of 4 u64 limbs
    #[clap(long, requires = "publics_info")]
    pub rootc: Option<PathBuf>,

    /// The program VK, a JSON array of u64 (e.g. `[1,2,3,4]`): required when the key commits to one
    #[clap(long, requires = "publics_info")]
    pub program_vk: Option<String>,

    /// The expected SNARK publics in hex, 32 bytes each: for a SNARK that is not a vadcop_final wrap
    #[clap(long)]
    pub snark_publics: Option<String>,

    /// Verbosity (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count, help = "Increase verbosity level")]
    pub verbose: u8, // Using u8 to hold the number of `-v`
}

impl VerifySnark {
    pub fn run(&self) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        println!("{} VerifySnark", format!("{: >12}", "Command").bright_green().bold());
        println!();

        initialize_logger(self.verbose.into(), None);

        let proof = SnarkProof::load(&self.proof)?;
        let (expected, publics) = self.statement(&proof)?;
        verify_snark_proof_with_expected(&proof, &self.verkey, Some(&expected))?;
        if let Some(publics) = publics {
            println!("{} {publics:?}", format!("{: >12}", "Publics").bright_green().bold());
        }
        Ok(())
    }

    /// The public the proof must carry, and the vadcop_final publics it stands for, if it is a wrap.
    fn statement(&self, proof: &SnarkProof) -> Result<(Vec<u8>, Option<Vec<u64>>), BoxError> {
        if let Some(hex) = &self.snark_publics {
            return Ok((parse_publics(hex)?, None));
        }
        let (Some(info), Some(rootc)) = (&self.publics_info, &self.rootc) else {
            unreachable!("clap requires --publics-info and --rootc together");
        };
        let info = PublicsInfo::from_file(info)?;
        let rootc: [u64; 4] = serde_json::from_str(&std::fs::read_to_string(rootc)?)?;
        let program_vk: Vec<u64> =
            self.program_vk.as_deref().map(serde_json::from_str).transpose()?.unwrap_or_default();
        let publics = info.publics_from_solidity_bytes(proof.get_public_bytes(), &program_vk)?;
        Ok((info.snark_public_digest(&publics, &rootc)?.to_vec(), Some(publics)))
    }
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Publics of 32 bytes each from their hex digits, with or without `0x`.
fn parse_publics(hex: &str) -> Result<Vec<u8>, BoxError> {
    let digits = hex.strip_prefix("0x").unwrap_or(hex);
    if digits.is_empty() || !digits.len().is_multiple_of(64) || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("--snark-publics must be 32 bytes a public in hex, got {hex:?}").into());
    }
    Ok((0..digits.len() / 2).map(|i| u8::from_str_radix(&digits[2 * i..2 * i + 2], 16).unwrap()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &str) -> Result<VerifySnark, clap::Error> {
        VerifySnark::try_parse_from(
            ["verify-snark", "-p", "p.bin", "-k", "v.json"].into_iter().chain(args.split_whitespace()),
        )
    }

    #[test]
    fn a_statement_is_required() {
        assert!(parse("").is_err());
        assert!(parse("--publics-info i.json").is_err());
        assert!(parse("--rootc r.json").is_err());
        assert!(parse("--program-vk [1,2,3,4]").is_err());
        assert!(parse("--publics-info i.json --rootc r.json --snark-publics 00").is_err());
        assert!(parse("--publics-info i.json --rootc r.json").is_ok());
        assert!(parse("--publics-info i.json --rootc r.json --program-vk [1,2,3,4]").is_ok());
        assert!(parse("--snark-publics 00").is_ok());
    }

    #[test]
    fn publics_are_32_bytes_each_in_hex() {
        assert_eq!(parse_publics(&format!("0x{}", "ab".repeat(64))).unwrap(), vec![0xab; 64]);
        assert!(parse_publics(&"ab".repeat(33)).is_err() && parse_publics(&"zz".repeat(32)).is_err());
    }
}
