use proofman_common::{
    GlobalInfoAir, ProofmanError, ProofmanResult, ProofType, PublicsInfo, Setup, calculate_fixed_tree, VerboseMode,
    initialize_logger,
};
use proofman_util::{timer_start_info, timer_stop_and_log_info};
use proofman_verifier::VadcopFinalProof;
use proofman_fields::PrimeField64;
use std::path::{Path, PathBuf};
use std::fs::File;
use std::sync::Mutex;
use colored::Colorize;
use std::ffi::c_void;
use proofman_starks_lib_c::{set_gpu_mode_c, get_num_gpus_c};
use crate::PROVING;
use crate::pilfflonk_wrap::{self, PilfflonkWrapProver};
use proofman_pilfflonk::global_info::PROVING_KEY_DIR;
use proofman_pilfflonk::PilfflonkGlobalInfo;
use serde::{Deserialize, Serialize};

/// Sets GPU mode and verifies that a usable GPU is available when `gpu` is requested.
/// Returns an error if the library was built without CUDA support, or if GPU mode was
/// requested but no GPUs were found.
pub fn ensure_gpu_available(gpu: bool) -> ProofmanResult<()> {
    if !set_gpu_mode_c(gpu) {
        return Err(ProofmanError::InvalidConfiguration(
            "GPU mode requested but library was built without CUDA support".into(),
        ));
    }
    if gpu && get_num_gpus_c() == 0 {
        return Err(ProofmanError::InvalidConfiguration("No GPUs found".into()));
    }
    Ok(())
}

/// The protocol of the final SNARK: pilfflonk (pilfflonk/docs/README.md), whose key is a
/// `provingKey/` ([`FinalSnarkKey`]). rapidsnark's PLONK (id 2) and FFLONK (id 10) are gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnarkProtocol {
    Pilfflonk,
}

/// The protocol id of a pilfflonk proof in a [`SnarkProof`]: proofman's own, far from snarkjs's
/// PLONK (2) and FFLONK (10): `0x7066`, the "pf" of pilfflonk's tags (the high half of its
/// bytecode's version, pilfflonk/docs/formats.md#bytecode).
pub const PILFFLONK_PROTOCOL_ID: u64 = 0x7066;

impl SnarkProtocol {
    pub fn protocol_id(&self) -> u64 {
        match self {
            SnarkProtocol::Pilfflonk => PILFFLONK_PROTOCOL_ID,
        }
    }

    pub fn protocol_name(&self) -> &'static str {
        match self {
            SnarkProtocol::Pilfflonk => "pilfflonk",
        }
    }

    pub fn from_protocol_id(protocol_id: u64) -> ProofmanResult<Self> {
        match protocol_id {
            PILFFLONK_PROTOCOL_ID => Ok(SnarkProtocol::Pilfflonk),
            2 | 10 => Err(ProofmanError::InvalidConfiguration(format!(
                "Snark protocol id {protocol_id} is rapidsnark's PLONK or FFLONK, which are no longer supported"
            ))),
            _ => Err(ProofmanError::InvalidConfiguration(format!("Unsupported snark protocol id: {}", protocol_id))),
        }
    }
}

/// The key of the final SNARK in a setup's `provingKeySnark/final/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinalSnarkKey {
    /// `provingKey/`: a pilfflonk key, whose globalInfo says `"backend": "pilfflonk"`.
    Pilfflonk(PathBuf),
}

impl FinalSnarkKey {
    /// The key of the setup whose final SNARK files have the stem `setup_snark_path`
    /// (`provingKeySnark/final/final`): the `provingKey/` beside them, a pilfflonk one by its
    /// globalInfo. A `final.zkey` there is a PLONK or FFLONK setup's, which is refused.
    pub fn find(setup_snark_path: &Path) -> ProofmanResult<Self> {
        let mut zkey = setup_snark_path.as_os_str().to_os_string();
        zkey.push(".zkey");
        let zkey = PathBuf::from(zkey);
        if zkey.exists() {
            return Err(ProofmanError::InvalidSetup(format!(
                "{} is a PLONK or FFLONK key, which are no longer supported: run setup-snark again",
                zkey.display()
            )));
        }
        // setup-snark sets the final circuit up with `setup-pilfflonk -b provingKeySnark/final`.
        let proving_key = setup_snark_path.with_file_name(PROVING_KEY_DIR);
        if !proving_key.exists() {
            return Err(ProofmanError::InvalidSetup(format!(
                "There is no final SNARK key: no {} (pilfflonk)",
                proving_key.display()
            )));
        }
        match PilfflonkGlobalInfo::from_proving_key(&proving_key) {
            Ok(_) => Ok(Self::Pilfflonk(proving_key)),
            Err(e) => Err(ProofmanError::InvalidSetup(format!(
                "{} is not a pilfflonk key, the only final SNARK key: {e}",
                proving_key.display()
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnarkProof {
    pub proof_bytes: Vec<u8>,
    pub public_bytes: Vec<u8>,
    pub public_snark_bytes: Vec<u8>,
    pub protocol_id: u64,
}

impl SnarkProof {
    pub fn new(proof_bytes: Vec<u8>, public_bytes: Vec<u8>, public_snark_bytes: Vec<u8>, protocol_id: u64) -> Self {
        Self { proof_bytes, public_bytes, public_snark_bytes, protocol_id }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let path = path.as_ref();

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let mut file = File::create(path).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("Failed to create file for saving SNARK proof: {}: {}", path.display(), e),
            )
        })?;

        bincode::serde::encode_into_std_write(self, &mut file, bincode::config::standard())?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let mut file = File::open(path.as_ref()).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("Failed to open file for loading SNARK proof: {}: {}", path.as_ref().display(), e),
            )
        })?;
        let proof: SnarkProof = bincode::serde::decode_from_std_read(&mut file, bincode::config::standard())?;
        Ok(proof)
    }

    /// The JSON views of the proof and of its publics, as its verifier reads them: `proof.json` and
    /// `publics.json` (pilfflonk/docs/formats.md#proof), the proof's bytes named by the vkey at
    /// `vkey`, `pilfflonk.vkey.json`.
    pub fn convert_to_json_with_vkey(
        &self,
        vkey: &Path,
    ) -> Result<(serde_json::Value, serde_json::Value), Box<dyn std::error::Error + Send + Sync>> {
        SnarkProtocol::from_protocol_id(self.protocol_id)?;
        let vkey = pilfflonk_wrap::read_vkey(vkey)?;
        let (proof, publics) = pilfflonk_wrap::json_views(&self.proof_bytes, &self.public_snark_bytes, &vkey)?;
        Ok((serde_json::to_value(proof)?, serde_json::to_value(publics)?))
    }

    pub fn get_public_bytes(&self) -> &[u8] {
        &self.public_bytes
    }
}

/// Checks that `snark_publics_bytes`, the public of a final SNARK, is the digest of the vadcop_final
/// publics `publics` and the root `verkey` ([`PublicsInfo::snark_public_digest`]): the digest
/// verifiers recompute must be the one the circuit committed to.
fn check_snark_public_digest(
    publics_info: &PublicsInfo,
    publics: &[u64],
    verkey: &[u64],
    snark_publics_bytes: &[u8],
) -> ProofmanResult<()> {
    let rootc: &[u64; 4] = verkey
        .try_into()
        .map_err(|_| ProofmanError::InvalidConfiguration(format!("verkey has {} limbs, expected 4", verkey.len())))?;
    if publics_info.snark_public_digest(publics, rootc, proofman_pilfflonk::curve::R_DECIMAL)?.as_slice()
        != snark_publics_bytes
    {
        return Err(ProofmanError::InvalidProof(
            "the SNARK's public digest differs from PublicsInfo::snark_public_digest".to_string(),
        ));
    }
    Ok(())
}

/// The recursivef's files in a provingKeySnark/: its starkinfo, from which the zkin of its proof is
/// laid out, and its verkey, the root the final circuit verifies it with.
const RECURSIVEF_STARKINFO: &str = "recursivef/recursivef.starkinfo.json";
const RECURSIVEF_VERKEY: &str = "recursivef/recursivef.verkey.json";

/// [`SnarkWrapper`]'s key: its recursivef, a Goldilocks STARK of the blake3 proving key, is proved
/// before it (`ProofMan::generate_final_snark_proof`), and this proves the final SNARK of the
/// recursivef's proofs, pilfflonk's.
///
/// **GPU memory.** With proofman's buffers (`d_buffers`), all of the key's device memory is in the aux
/// area of its unified buffer (`pilfflonk_wrap::unified_buffer`): nothing proofman keeps across proofs
/// is there but the streams' cached const pols, which each proof drops, so nothing is reloaded.
/// Preloaded, the key lives across proofs while proofman uses that buffer in between: it keeps a
/// pinned host copy of what it holds there (~4 GB, its SRS and fixed coefficients), which each
/// proof writes back while the host computes the circuit's witness. Not preloaded, each proof loads
/// it. Without buffers, the key's memory is its own.
pub(crate) struct Blake3Wrap {
    setup_snark_path: PathBuf,
    pilfflonk_key: PathBuf,
    starkinfo: serde_json::Value,
    /// The recursivef's publics, which every proof it wraps has.
    n_publics: usize,
    verkey: serde_json::Value,
    publics_info: PublicsInfo,
    /// The vadcop_final's verkey, the root the recursivef verifies its proofs against unless another
    /// is given, which the SNARK's public digest hashes.
    vadcop_final_verkey: Vec<u64>,
    d_buffers: Option<*mut c_void>,
    gpu: bool,
    /// The prover, preloaded; else loaded by each proof.
    prover: Option<PilfflonkWrapProver>,
    proving: Mutex<()>,
}

impl Blake3Wrap {
    fn new(proving_key_snark: &Path, d_buffers: Option<*mut c_void>, preload: bool, gpu: bool) -> ProofmanResult<Self> {
        ensure_gpu_available(gpu)?;
        let final_dir = proving_key_snark.join("final");
        let setup_snark_path = final_dir.join("final");
        let FinalSnarkKey::Pilfflonk(pilfflonk_key) = FinalSnarkKey::find(&setup_snark_path)?;
        fn read<T: serde::de::DeserializeOwned>(path: &Path) -> ProofmanResult<T> {
            std::fs::read_to_string(path)
                .map_err(|e| e.to_string())
                .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
                .map_err(|e| ProofmanError::InvalidSetup(format!("Failed to read {}: {e}", path.display())))
        }
        let starkinfo_path = proving_key_snark.join(RECURSIVEF_STARKINFO);
        let bad = |why: String| ProofmanError::InvalidSetup(format!("{}: {why}", starkinfo_path.display()));
        let starkinfo =
            proofman_common::stark_info::check_key_version_file(&starkinfo_path).map_err(|e| bad(e.to_string()))?;
        let n_publics = starkinfo["nPublics"].as_u64().ok_or_else(|| bad("no nPublics".into()))? as usize;
        let verkey = read(&proving_key_snark.join(RECURSIVEF_VERKEY))?;
        let mut wrap = Self {
            setup_snark_path,
            pilfflonk_key,
            starkinfo,
            n_publics,
            verkey,
            publics_info: PublicsInfo::from_folder(proving_key_snark)?,
            vadcop_final_verkey: read(&proving_key_snark.join("vadcop_final.verkey.json"))?,
            d_buffers: d_buffers.filter(|_| gpu),
            gpu,
            prover: None,
            proving: Mutex::new(()),
        };
        if preload {
            // The key loads into proofman's aux area while no ProofMan job runs.
            let _shared = wrap.d_buffers.map(|_| PROVING.lock().unwrap_or_else(|e| e.into_inner()));
            let _aux = pilfflonk_wrap::AuxAreaUse::new(wrap.d_buffers);
            wrap.prover = Some(wrap.load(true)?);
        }
        Ok(wrap)
    }

    /// The key's prover; `restorable` if it lives across proofs in proofman's buffer.
    fn load(&self, restorable: bool) -> ProofmanResult<PilfflonkWrapProver> {
        let device = if self.gpu { proofman_pilfflonk::Device::Gpu } else { proofman_pilfflonk::Device::Cpu };
        let buffer = self.d_buffers.map(pilfflonk_wrap::unified_buffer).transpose()?;
        timer_start_info!(INITIALIZING_FINAL_SNARK_PROVER);
        // SAFETY: SnarkWrapper::new_with_preallocated_buffers's contract: proofman's buffer is idle
        // while the key loads and while each proof runs.
        let prover = unsafe {
            PilfflonkWrapProver::load_on(&self.setup_snark_path, &self.pilfflonk_key, device, buffer, restorable)
        }?;
        timer_stop_and_log_info!(INITIALIZING_FINAL_SNARK_PROVER);
        Ok(prover)
    }

    /// The SNARK proof of `recursivef_proof`, whose publics are `[rootC(4) | the vadcop_final's]`,
    /// once its public is checked to be the digest of the vadcop_final's
    /// publics and the root the recursivef verified the vadcop_final proof against
    /// ([`PublicsInfo::snark_public_digest`]): `verkey_override`, or the vadcop_final's verkey.
    fn generate_snark_proof(
        &self,
        recursivef_proof: &VadcopFinalProof,
        verkey_override: Option<&[u64]>,
    ) -> ProofmanResult<SnarkProof> {
        timer_start_info!(GENERATING_WRAPPER_SNARK_PROOF);
        let _proving = self.proving.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let n_publics = self.n_publics;
        if recursivef_proof.public_values.len() != n_publics {
            return Err(ProofmanError::InvalidProof(format!(
                "a blake3 key's SNARK wraps its recursivef proof, of {n_publics} publics, and this proof has {}: \
                 a vadcop_final proof goes through ProofMan::generate_final_snark_proof, which proves its recursivef",
                recursivef_proof.public_values.len()
            )));
        }
        let zkin = pilfflonk_wrap_witness::gl_proof_zkin(
            &self.starkinfo,
            &recursivef_proof.proof,
            &recursivef_proof.public_values,
        )
        .map_err(|e| ProofmanError::InvalidProof(e.to_string()))?;
        // The caller, ProofMan::generate_final_snark_proof, holds the process-wide PROVING throughout.
        let _aux = pilfflonk_wrap::AuxAreaUse::new(self.d_buffers);
        let (snark_proof_bytes, snark_publics_bytes) = match &self.prover {
            Some(prover) => prover.prove_zkin(&zkin)?,
            // On the GPU the key loads while the host computes the witness.
            None if self.gpu => {
                let buffer = self.d_buffers.map(pilfflonk_wrap::unified_buffer).transpose()?;
                // SAFETY: as `load`'s: proofman's buffer is idle while this proof runs.
                unsafe {
                    pilfflonk_wrap::load_and_prove_zkin(&self.setup_snark_path, &self.pilfflonk_key, buffer, &zkin)
                }?
            }
            None => self.load(false)?.prove_zkin(&zkin)?,
        };
        let vadcop_publics = recursivef_proof.public_values.get(4..).unwrap_or_default();
        let verkey = verkey_override.unwrap_or(&self.vadcop_final_verkey);
        check_snark_public_digest(&self.publics_info, vadcop_publics, verkey, &snark_publics_bytes)?;
        let public_bytes = get_public_bytes_solidity(&self.publics_info, vadcop_publics)?;
        timer_stop_and_log_info!(GENERATING_WRAPPER_SNARK_PROOF);
        Ok(SnarkProof::new(
            snark_proof_bytes,
            public_bytes,
            snark_publics_bytes,
            SnarkProtocol::Pilfflonk.protocol_id(),
        ))
    }
}

// SAFETY: the key's C++ handles (pilfflonk's `PilFflonkProverCtx`, usable from any thread) and
// proofman's device buffers are not tied to the thread that made them, and `proving` keeps the
// proofs one at a time.
unsafe impl Send for Blake3Wrap {}
unsafe impl Sync for Blake3Wrap {}

/// The final SNARK's wrapper of a blake3 key's `provingKeySnark/`, whose proofs are
/// `ProofMan::generate_final_snark_proof`'s: the final SNARK of the recursivef proof proofman proves
/// before it. Only blake3 keys have one. One proof at a time.
pub struct SnarkWrapper<F: PrimeField64> {
    inner: Blake3Wrap,
    _field: std::marker::PhantomData<F>,
}

impl<F: PrimeField64> SnarkWrapper<F> {
    pub fn new(proving_key_path: &Path, verbose_mode: VerboseMode, preload: bool, gpu: bool) -> ProofmanResult<Self> {
        Self::new_with_preallocated_buffers(proving_key_path, verbose_mode, None, preload, gpu)
    }

    /// With proofman's device buffer (`d_buffers`, of `ProofMan::get_device_buffers_ptr`), which
    /// must outlive the wrapper, idle while it loads and while each of its proofs runs; and with
    /// `preload`, the final SNARK's prover loaded now.
    pub fn new_with_preallocated_buffers(
        proving_key_path: &Path,
        verbose_mode: VerboseMode,
        d_buffers: Option<*mut c_void>,
        preload: bool,
        gpu: bool,
    ) -> ProofmanResult<Self> {
        initialize_logger(verbose_mode, None);
        if !Self::is_blake3_key(proving_key_path) {
            return Err(ProofmanError::InvalidSetup(format!(
                "{} is not a blake3 key's provingKeySnark/ (no Goldilocks {RECURSIVEF_STARKINFO}): the final SNARK \
                 wraps blake3 keys only",
                proving_key_path.display()
            )));
        }
        let inner = Blake3Wrap::new(proving_key_path, d_buffers, preload, gpu)?;
        Ok(Self { inner, _field: std::marker::PhantomData })
    }

    /// Whether `proving_key_snark` is a blake3 key's: its recursivef is a Goldilocks STARK.
    pub fn is_blake3_key(proving_key_snark: &Path) -> bool {
        let path = proving_key_snark.join(RECURSIVEF_STARKINFO);
        std::fs::read_to_string(path)
            .ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .is_some_and(|si| si["starkStruct"]["verificationHashType"].as_str() == Some("GL"))
    }

    /// Not preloaded, its pilfflonk key's files into the page cache, on a thread of their own, while
    /// the caller proves the recursivef the SNARK wraps.
    pub(crate) fn prefetch_key(&self) {
        if self.inner.prover.is_none() {
            pilfflonk_wrap::prefetch_key_files(&self.inner.pilfflonk_key, &self.inner.setup_snark_path);
        }
    }

    /// The starkinfo and the verkey of the recursivef its SNARK's circuit verifies.
    pub(crate) fn recursivef(&self) -> (&serde_json::Value, &serde_json::Value) {
        (&self.inner.starkinfo, &self.inner.verkey)
    }

    /// The final SNARK proof of `proof`, the recursivef proof (`ProofMan::generate_recursivef_proof`)
    /// of a vadcop_final proof checked against `verkey_override` if given, the vadcop_final's verkey
    /// otherwise. Its public is checked to be the digest of the vadcop_final's publics and that verkey.
    pub fn generate_final_snark_proof(
        &self,
        proof: &VadcopFinalProof,
        verkey_override: Option<&[u64]>,
    ) -> ProofmanResult<SnarkProof> {
        self.inner.generate_snark_proof(proof, verkey_override)
    }
}

/// The `publicValues` bytes a Solidity verifier takes. See
/// [`PublicsInfo::solidity_public_bytes`].
pub fn get_public_bytes_solidity(publics_info: &PublicsInfo, vadcop_public_inputs: &[u64]) -> ProofmanResult<Vec<u8>> {
    publics_info.solidity_public_bytes(vadcop_public_inputs)
}

pub fn check_setup_snark<F: PrimeField64>(
    proving_key_snark_path: &Path,
    verbose_mode: VerboseMode,
    gpu: bool,
) -> ProofmanResult<()> {
    initialize_logger(verbose_mode, None);

    ensure_gpu_available(gpu)?;

    let setup_recursivef_path =
        PathBuf::from(format!("{}/{}/{}", proving_key_snark_path.display(), "recursivef", "recursivef"));

    // Before Setup::new: the C++ starkinfo loader exits the process on a non-GL one.
    if !SnarkWrapper::<F>::is_blake3_key(proving_key_snark_path) {
        return Err(ProofmanError::InvalidSetup(format!(
            "{} is not a blake3 key's recursivef: the final SNARK wraps blake3 keys only",
            setup_recursivef_path.display()
        )));
    }

    let setup_recursivef: Setup<F> = Setup::<F>::new(
        &setup_recursivef_path,
        0,
        0,
        &GlobalInfoAir::new("RecursiveF".to_string()),
        &ProofType::RecursiveF,
        false,
        gpu,
        None,
        &std::collections::HashMap::new(),
        false,
    )?;

    calculate_fixed_tree(&setup_recursivef);

    Ok(())
}

/// Verify a SNARK proof against a trusted `vkey`, checking snark validity only — the
/// public input the verifier is given is the digest the proof carries. That digest is the
/// committed statement only if the caller already trusts it (e.g. recomputed it from the
/// publics and a pinned rootC). On its own this does NOT bind the proof to any statement,
/// so prefer [`verify_snark_proof_with_expected`] with a pinned digest.
///
/// The verifier is pilfflonk's JS verifier with `pilfflonk.vkey.json`
/// (`provingKeySnark/final/provingKey/<name>/pilfflonk/`).
pub fn verify_snark_proof(snark_proof: &SnarkProof, vkey_path: &Path) -> ProofmanResult<()> {
    verify_snark_proof_with_expected(snark_proof, vkey_path, None)
}

/// As [`verify_snark_proof`], but when `expected_public_snark_bytes` is `Some`, require the
/// proof's committed public digest to equal it before verifying. That pins the statement:
/// the caller supplies the digest it recomputed from the publics and the trusted rootC, so
/// a proof carrying an attacker-chosen public input is rejected. With `None`, a warning is
/// emitted that the result attests snark self-consistency only.
pub fn verify_snark_proof_with_expected(
    snark_proof: &SnarkProof,
    vkey_path: &Path,
    expected_public_snark_bytes: Option<&[u8]>,
) -> ProofmanResult<()> {
    run_verify(snark_proof, vkey_path, expected_public_snark_bytes, &TempJsonFiles::new()?)
}

/// As [`verify_snark_proof_with_expected`], with the verification key given as its JSON
/// rather than a file.
pub fn verify_snark_proof_with_vkey(
    snark_proof: &SnarkProof,
    vkey_json: &str,
    expected_public_snark_bytes: Option<&[u8]>,
) -> ProofmanResult<()> {
    let temp = TempJsonFiles::new()?;
    let vkey_path = temp.write("snark_vkey", vkey_json)?;
    run_verify(snark_proof, &vkey_path, expected_public_snark_bytes, &temp)
}

/// JSON files the verifier reads, in a private directory (random name, owner-only) that is
/// removed with them when dropped, on every return path.
struct TempJsonFiles(tempfile::TempDir);

impl TempJsonFiles {
    fn new() -> ProofmanResult<Self> {
        Ok(Self(tempfile::Builder::new().prefix("snark_verify_").tempdir()?))
    }

    fn write(&self, name: &str, contents: &str) -> ProofmanResult<PathBuf> {
        let path = self.path(name);
        std::fs::write(&path, contents)?;
        Ok(path)
    }

    /// The path of the file `name`, which a verifier's caller writes itself.
    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(format!("{name}.json"))
    }
}

/// The verification of [`verify_snark_proof_with_expected`]: pilfflonk's JS verifier
/// ([`verify_pilfflonk_snark_proof`]), with its JSON files in `temp`.
fn run_verify(
    snark_proof: &SnarkProof,
    vkey_path: &Path,
    expected_public_snark_bytes: Option<&[u8]>,
    temp: &TempJsonFiles,
) -> ProofmanResult<()> {
    match expected_public_snark_bytes {
        Some(expected) if expected != snark_proof.public_snark_bytes.as_slice() => {
            return Err(ProofmanError::InvalidProof(
                "SNARK public digest does not match the expected (pinned) statement".to_string(),
            ));
        }
        Some(_) => {}
        None => {
            tracing::warn!(
                "verify_snark_proof: no expected public digest pinned — this attests snark \
                 validity against the proof's own public input, not a statement. A relying \
                 party must pin the digest recomputed from the publics and the trusted rootC."
            );
        }
    }

    SnarkProtocol::from_protocol_id(snark_proof.protocol_id)?;
    verify_pilfflonk_snark_proof(snark_proof, vkey_path, temp)
}

/// [`verify_snark_proof`] of a pilfflonk proof: its JSON views, named by the vkey at `vkey_path`
/// (`pilfflonk_wrap::json_views`), go to pilfflonk's JS verifier, in `temp`. A proof the verifier rejects, and bytes that are not those of a proof of the vkey
/// or not as many publics as it has, are an `InvalidProof`; a vkey that cannot be read and a verifier
/// that cannot run, an `InvalidConfiguration`.
fn verify_pilfflonk_snark_proof(
    snark_proof: &SnarkProof,
    vkey_path: &Path,
    temp: &TempJsonFiles,
) -> ProofmanResult<()> {
    let vkey = pilfflonk_wrap::read_vkey(vkey_path)?;
    let rejected = match pilfflonk_wrap::json_views(&snark_proof.proof_bytes, &snark_proof.public_snark_bytes, &vkey) {
        Ok((proof_json, publics)) => {
            let (proof_path, publics_path) = (temp.path("snark_proof"), temp.path("snark_publics"));
            if pilfflonk_wrap::verify_json(vkey_path, &proof_json, &publics, &proof_path, &publics_path)? {
                tracing::info!("    {}", "\u{2713} SNARK proof was verified".bright_green().bold());
                return Ok(());
            }
            "the pilfflonk verifier rejects it".to_string()
        }
        Err(ProofmanError::InvalidProof(malformed)) => malformed,
        Err(failure) => return Err(failure),
    };
    tracing::info!("··· {}", "\u{2717} SNARK proof was not verified".bright_red().bold());
    Err(ProofmanError::InvalidProof(format!("SNARK proof was not verified: {rejected}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_pilfflonks_protocol_id_is_a_protocol() {
        assert_eq!(SnarkProtocol::from_protocol_id(0x7066).ok(), Some(SnarkProtocol::Pilfflonk));
        assert_eq!(SnarkProtocol::Pilfflonk.protocol_id(), PILFFLONK_PROTOCOL_ID);
        assert_eq!(SnarkProtocol::Pilfflonk.protocol_name(), "pilfflonk");
        for id in [2, 10] {
            match SnarkProtocol::from_protocol_id(id) {
                Err(ProofmanError::InvalidConfiguration(message)) => {
                    assert!(message.contains("no longer supported"), "{message}")
                }
                other => panic!("protocol id {id}: {other:?}"),
            }
        }
        for id in [0, 1, 3, 9, 11, 0x7065, 0x7067, u64::MAX] {
            assert!(SnarkProtocol::from_protocol_id(id).is_err(), "protocol id {id}");
        }
    }

    /// The globalInfo of a pilfflonk key of one AIR, as setup-pilfflonk writes the wrap's.
    /// Written over BN254; [`pilfflonk_global_info`] puts the build's curve in.
    const PILFFLONK_GLOBAL_INFO_BN254: &str = r#"{
 "name": "final",
 "airs": [[{"name": "Wrap", "num_rows": 16}]],
 "air_groups": ["Wrap"],
 "aggTypes": [[]],
 "backend": "pilfflonk",
 "formatVersion": 1,
 "field": "bn128",
 "modulus": "21888242871839275222246405745257275088548364400416034343698204186575808495617",
 "transcript": "keccak256",
 "setupParams": {"maxConstraintDegree": 9, "extraMuls": 2, "maxQDegree": 0, "packing": true},
 "nPublics": 1,
 "numChallenges": [0, 2],
 "numProofValues": [],
 "proofValuesMap": [],
 "publicsMap": [{"name": "publics", "stage": 1, "lengths": [0]}]
}"#;

    fn pilfflonk_global_info() -> String {
        PILFFLONK_GLOBAL_INFO_BN254
            .replace("\"bn128\"", &format!("\"{}\"", proofman_pilfflonk::curve::FIELD_NAME))
            .replace(
                "21888242871839275222246405745257275088548364400416034343698204186575808495617",
                proofman_pilfflonk::curve::R_DECIMAL,
            )
    }

    /// A `provingKeySnark/final/` in `dir` with a `final.zkey` (an old PLONK or FFLONK setup's) if
    /// `zkey`, and a `provingKey/` whose globalInfo is `global_info` if there is one; and the stem of
    /// its files, `final/final`.
    fn final_dir(dir: &Path, zkey: bool, global_info: Option<&str>) -> PathBuf {
        let final_dir = dir.join("final");
        std::fs::create_dir_all(&final_dir).unwrap();
        if zkey {
            std::fs::write(final_dir.join("final.zkey"), b"zkey").unwrap();
        }
        if let Some(global_info) = global_info {
            std::fs::create_dir_all(final_dir.join("provingKey")).unwrap();
            std::fs::write(final_dir.join("provingKey/pilout.globalInfo.json"), global_info).unwrap();
        }
        final_dir.join("final")
    }

    fn setup_error(result: Result<FinalSnarkKey, ProofmanError>) -> String {
        match result {
            Err(ProofmanError::InvalidSetup(message)) => message,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_final_snark_key_is_a_pilfflonk_proving_key() {
        let dir = tempfile::tempdir().unwrap();
        let stem = final_dir(dir.path(), false, Some(pilfflonk_global_info().as_str()));
        assert_eq!(FinalSnarkKey::find(&stem).unwrap(), FinalSnarkKey::Pilfflonk(dir.path().join("final/provingKey")));
    }

    /// A PLONK or FFLONK setup's `final.zkey`, with a pilfflonk key or alone, and no key at all.
    #[test]
    fn a_zkey_or_no_key_is_refused() {
        let global = pilfflonk_global_info();
        for global_info in [Some(global.as_str()), None] {
            let dir = tempfile::tempdir().unwrap();
            let message = setup_error(FinalSnarkKey::find(&final_dir(dir.path(), true, global_info)));
            assert!(message.contains("final.zkey") && message.contains("no longer supported"), "{message}");
            assert!(message.contains("run setup-snark again"), "{message}");
        }
        let dir = tempfile::tempdir().unwrap();
        let message = setup_error(FinalSnarkKey::find(&final_dir(dir.path(), false, None)));
        assert!(message.contains("no final SNARK key") && message.contains("provingKey"), "{message}");
    }

    /// A STARK's globalInfo, another backend's, one that is not JSON and none at all.
    #[test]
    fn a_proving_key_that_is_not_pilfflonks_is_refused() {
        let stark = r#"{"name": "t", "airs": [[{"name": "A", "num_rows": 16}]], "air_groups": ["G"],
            "aggTypes": [[]], "curve": "None", "latticeSize": 368, "transcriptArity": 2, "aggregationArity": 2,
            "hasCompressedFinal": true, "nPublics": 0, "numChallenges": [0], "numProofValues": [0],
            "proofValuesMap": [], "publicsMap": [], "hash": "blake3"}"#;
        let other_backend = pilfflonk_global_info().replace("\"backend\": \"pilfflonk\"", "\"backend\": \"stark\"");
        for (name, global_info) in [("stark", stark), ("backend", &other_backend), ("text", "not JSON")] {
            let dir = tempfile::tempdir().unwrap();
            let message = setup_error(FinalSnarkKey::find(&final_dir(dir.path(), false, Some(global_info))));
            assert!(message.contains("is not a pilfflonk key"), "{name}: {message}");
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("final/provingKey")).unwrap();
        let message = setup_error(FinalSnarkKey::find(&dir.path().join("final/final")));
        assert!(message.contains("is not a pilfflonk key"), "{message}");
    }

    /// 24 words 1, 2, ..., 24, and the digest 25.
    fn proof_of_words() -> SnarkProof {
        let word = |value: u8| {
            let mut word = [0u8; 32];
            word[31] = value;
            word
        };
        SnarkProof::new(
            (1..=24).flat_map(word).collect(),
            vec![],
            word(25).to_vec(),
            SnarkProtocol::Pilfflonk.protocol_id(),
        )
    }

    /// A proof of another protocol id does not convert.
    #[test]
    fn a_proof_of_another_protocol_does_not_convert() {
        for protocol_id in [2, 7, 10] {
            let proof = SnarkProof { protocol_id, ..proof_of_words() };
            assert!(proof.convert_to_json_with_vkey(Path::new("vkey.json")).is_err(), "{protocol_id}");
        }
    }

    /// A pilfflonk proof's bytes need the vkey's names, and a vkey that cannot be read refuses them.
    #[test]
    fn a_pilfflonk_proof_converts_only_with_its_vkey() {
        let proof = proof_of_words();
        let dir = tempfile::tempdir().unwrap();
        let not_a_vkey = dir.path().join("pilfflonk.vkey.json");
        std::fs::write(&not_a_vkey, "{}").unwrap();
        for vkey in [dir.path().join("none.json"), not_a_vkey] {
            assert!(proof.convert_to_json_with_vkey(&vkey).is_err(), "{}", vkey.display());
        }
    }

    /// A pilfflonk proof against a file that is not its vkey is not verified, before the JS verifier
    /// runs: the verification fails, and does not reject the proof.
    #[test]
    fn a_pilfflonk_proof_without_its_vkey_does_not_verify() {
        let dir = tempfile::tempdir().unwrap();
        let other_vkey = dir.path().join("final.verkey.json");
        std::fs::write(&other_vkey, r#"{"protocol": "plonk", "curve": "bn128", "nPublic": 1}"#).unwrap();
        for vkey in [dir.path().join("none.json"), other_vkey] {
            match verify_snark_proof(&proof_of_words(), &vkey) {
                Err(ProofmanError::InvalidConfiguration(message)) => {
                    assert!(message.starts_with("Failed to read the pilfflonk vkey"), "{message}")
                }
                other => panic!("{}: {other:?}", vkey.display()),
            }
        }
    }

    /// Each value's varint in bincode's standard configuration: one byte below 251, and 251 and
    /// the two bytes of a `u16` up to its maximum.
    fn varint(value: u64) -> Vec<u8> {
        match u16::try_from(value) {
            Ok(value) if value < 251 => vec![value as u8],
            Ok(value) => [vec![251], value.to_le_bytes().to_vec()].concat(),
            Err(_) => unreachable!("the test's values are below 2^16"),
        }
    }

    /// `snark_proof.bin` holds the fields of a [`SnarkProof`] in order, each byte vector its length
    /// and its bytes, and the protocol id last. A proof is read back as it was saved.
    #[test]
    fn a_snark_proof_is_saved_as_its_fields_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        for (protocol, proof_len) in [(SnarkProtocol::Pilfflonk, 768), (SnarkProtocol::Pilfflonk, 2048)] {
            let proof_bytes: Vec<u8> = (0..proof_len).map(|i| (i % 256) as u8).collect();
            let proof = SnarkProof::new(proof_bytes.clone(), vec![7; 32], vec![9; 32], protocol.protocol_id());
            let path = dir.path().join(format!("{}_{proof_len}_snark_proof.bin", protocol.protocol_name()));
            proof.save(&path).unwrap();

            let expected = [
                varint(proof_len as u64),
                proof_bytes,
                varint(32),
                vec![7; 32],
                varint(32),
                vec![9; 32],
                varint(protocol.protocol_id()),
            ]
            .concat();
            assert_eq!(std::fs::read(&path).unwrap(), expected, "{}", protocol.protocol_name());

            let back = SnarkProof::load(&path).unwrap();
            assert_eq!(
                (back.proof_bytes, back.public_bytes, back.public_snark_bytes, back.protocol_id),
                (proof.proof_bytes, proof.public_bytes, proof.public_snark_bytes, proof.protocol_id)
            );
        }
    }

    /// A final SNARK's public is checked to be the digest of the vadcop_final's publics and the root:
    /// another digest, other publics or another root are refused as a proof whose public is not the
    /// statement's, and a root that is not 4 limbs as a misconfiguration.
    #[test]
    fn the_snark_public_must_be_the_digest_of_the_publics_and_the_root() {
        let out = proofman_common::PublicDefinition {
            name: "out".to_string(),
            initial_pos: 0,
            n_values: 3,
            chunks: [1, 64],
            verification_key: false,
            avoid_alias: false,
        };
        let info = PublicsInfo { n_publics: 3, definitions: vec![out] };
        let (publics, rootc) = ([1, 2, 3], [11, 12, 13, 14]);
        let digest = info.snark_public_digest(&publics, &rootc, proofman_pilfflonk::curve::R_DECIMAL).unwrap();
        assert!(check_snark_public_digest(&info, &publics, &rootc, &digest).is_ok());

        let check =
            |publics: &[u64], rootc: &[u64], digest: &[u8]| check_snark_public_digest(&info, publics, rootc, digest);
        let mut other_digest = digest;
        other_digest[31] ^= 1;
        for refused in [
            check(&publics, &rootc, &other_digest),
            check(&[1, 2, 4], &rootc, &digest),
            check(&publics, &[11, 12, 13, 15], &digest),
        ] {
            match refused {
                Err(ProofmanError::InvalidProof(message)) => {
                    assert!(message.contains("public digest differs"), "{message}")
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(matches!(check(&publics, &rootc[..3], &digest), Err(ProofmanError::InvalidConfiguration(_))));
    }
}
