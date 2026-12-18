//! Helpers for the multilinear (Basefold + sumcheck) proving path.
//!
//! The multilinear prover is pure Rust: it consumes the witness trace computed
//! by the normal witness pipeline, the raw `.const` file and the `.mlinfo.bin`
//! artifact (the compiled [`AirIr`]) produced by `proofman-setup`, and never
//! crosses the C++ FFI. Entered via `ProofMan::generate_proof` with
//! `ProofOptions::proof_system == ProofSystem::Multilinear`.
//!
//! When present, the prover also loads a `.mlconst.bin` artifact — the prebuilt
//! Merkle tree of the fixed columns' codeword, produced by `proofman-setup`
//! alongside `.mlinfo.bin`. Reusing it skips re-encoding and re-hashing the
//! const tree on every proof (and every instance of the same AIR). See
//! [`MlSetupCache`]. Absent, the commitment is built once per AIR from the
//! loaded columns, so older proving keys still work.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use proofman_fields::{Field, Goldilocks, PrimeField64};
use proofman_common::{load_const_pols, PolMap, ProofmanError, ProofmanResult, Setup};
use proofman_multilinear::{AirIr, MlConstraints, MlPcs, Pcs, PcsCommitment};

/// Cache of loaded `.mlinfo.bin` artifacts and their verifiers' constraints, keyed by (airgroup_id, air_id).
#[derive(Default)]
pub struct AirIrCache {
    cache: Mutex<HashMap<(usize, usize), Arc<AirIr>>>,
    constraints: Mutex<HashMap<(usize, usize), Arc<MlConstraints>>>,
}

impl AirIrCache {
    /// The constraints the verifier evaluates (`.mlverifier.json`, resolved against the starkinfo), loaded once.
    pub fn constraints<F: PrimeField64>(&self, setup: &Setup<F>) -> ProofmanResult<Arc<MlConstraints>> {
        let key = (setup.airgroup_id, setup.air_id);
        if let Some(c) = self.constraints.lock().unwrap().get(&key) {
            return Ok(c.clone());
        }
        let ir = self.get(setup)?;
        let c = Arc::new(load_ml_constraints(setup, &ir)?);
        self.constraints.lock().unwrap().insert(key, c.clone());
        Ok(c)
    }

    pub fn get<F: PrimeField64>(&self, setup: &Setup<F>) -> ProofmanResult<Arc<AirIr>> {
        let key = (setup.airgroup_id, setup.air_id);
        if let Some(ir) = self.cache.lock().unwrap().get(&key) {
            return Ok(ir.clone());
        }
        let path = setup.setup_path.with_extension("mlinfo.bin");
        if !path.exists() {
            return Err(ProofmanError::InvalidParameters(format!(
                "{} not found — the proving key was generated without multilinear support \
                 (re-run proofman-setup) or this AIR is not supported by the multilinear prover yet",
                path.display()
            )));
        }
        let bad = |e: String| ProofmanError::InvalidParameters(format!("{}: {e}", path.display()));
        let ir = Arc::new(AirIr::load(&path).map_err(|e| bad(format!("loading: {e}")))?);
        check_ir_matches_starkinfo(&setup.stark_info, &ir).map_err(|e| bad(format!("{e} (regenerate the setup)")))?;
        self.cache.lock().unwrap().insert(key, ir.clone());
        Ok(ir)
    }
}

/// What proofman reads by the starkinfo and the ML proof by the IR: value stages and custom commits.
fn check_ir_matches_starkinfo(si: &proofman_common::StarkInfo, ir: &AirIr) -> Result<(), String> {
    let stages = |m: Option<&[PolMap]>| m.unwrap_or(&[]).iter().map(|v| v.stage as u8).collect::<Vec<_>>();
    if stages(si.airvalues_map.as_deref()) != ir.airvalue_stages
        || stages(si.airgroupvalues_map.as_deref()) != ir.airgroupvalue_stages
    {
        return Err("air/airgroup values differ from the starkinfo".into());
    }
    let same_commits = si.custom_commits.len() == ir.custom_commits.len()
        && si.custom_commits.iter().zip(&ir.custom_commits).all(|(s, c)| {
            s.name == c.name && s.public_values.iter().map(|p| p.idx).eq(c.publics.iter().map(|&i| i as u64))
        });
    if !same_commits {
        return Err("custom commits differ from the starkinfo".into());
    }
    Ok(())
}

/// `<AIR>.mlverifier.json` resolved against the air's starkinfo, its columns in the proof's global column order.
fn load_ml_constraints<F: PrimeField64>(setup: &Setup<F>, ir: &AirIr) -> ProofmanResult<MlConstraints> {
    use proofman_multilinear::{global_col, global_const_col, global_custom_col};
    use constraint_dag::{ColRef, ColType};
    let path = setup.setup_path.with_extension("mlverifier.json");
    let bad = |e: String| ProofmanError::InvalidParameters(format!("{}: {e}", path.display()));
    let json = std::fs::read_to_string(&path).map_err(|e| bad(format!("{e} (regenerate the setup)")))?;
    let si = &setup.stark_info;
    let tables = si.dag_lower_tables().map_err(bad)?;
    let cm = si.cm_pols_map.as_deref().unwrap_or(&[]);
    let col = |r: &ColRef| -> Option<(usize, u8)> {
        match r.col {
            ColType::Witness => {
                let p = cm.get(r.id as usize)?;
                let (stage, dim) = (p.stage as usize, p.dim.max(1));
                // an extension column's slots stay inside its stage's section
                let fits = |n: &u32| p.stage_pos + dim <= *n as u64;
                (stage >= 1 && ir.cols_per_stage.get(stage - 1).is_some_and(fits))
                    .then(|| (global_col(ir, stage as u8, p.stage_pos as u32), dim as u8))
            }
            ColType::Fixed => (r.id < ir.n_const_cols).then(|| (global_const_col(ir, r.id), 1)),
            ColType::Custom => {
                let c = r.commit_id? as usize;
                let p = si.custom_commits_map.get(c)?.as_ref()?.get(r.id as usize)?;
                (c < ir.custom_commits.len() && p.dim <= 1)
                    .then(|| (global_custom_col(ir, c as u8, p.stage_pos as u32), 1))
            }
        }
    };
    let cons = MlConstraints::from_json(&json, tables, col).map_err(|e| bad(e.to_string()))?;
    cons.check_matches(ir).map_err(|e| bad(e.to_string()))?;
    Ok(cons)
}

/// Per-AIR custom-commit (e.g. ROM) fixed data: raw columns plus their PCS
/// commitments, computed once per AIR and reused by every instance.
pub struct CustomData {
    pub columns: Vec<Vec<Vec<Goldilocks>>>,
    pub commitments: Vec<PcsCommitment>,
}

/// All per-AIR artifacts reusable across instances and passes of one
/// multilinear proving run: compiled IRs (`.mlinfo.bin`), fixed columns, the fixed-column commitment (`.mlconst.bin` or built once),
/// and custom-commit columns + commitments. All getters are thread-safe;
/// entries are immutable once inserted.
type AirCache<T> = Mutex<HashMap<(usize, usize), Arc<T>>>;

pub struct MlSetupCache<F> {
    irs: AirIrCache,
    const_columns: AirCache<Vec<Vec<Goldilocks>>>,
    const_matrices: AirCache<PcsCommitment>,
    customs: AirCache<CustomData>,
    _field: std::marker::PhantomData<fn() -> F>,
}

impl<F> Default for MlSetupCache<F> {
    fn default() -> Self {
        Self {
            irs: AirIrCache::default(),
            const_columns: Mutex::new(HashMap::new()),
            const_matrices: Mutex::new(HashMap::new()),
            customs: Mutex::new(HashMap::new()),
            _field: std::marker::PhantomData,
        }
    }
}

impl<F: PrimeField64> MlSetupCache<F> {
    /// The compiled [`AirIr`] of an AIR (`.mlinfo.bin`), loaded once per run.
    pub fn ir(&self, setup: &Setup<F>) -> ProofmanResult<Arc<AirIr>> {
        self.irs.get(setup)
    }

    /// The verifier's constraints of an AIR (`.mlverifier.json`), loaded once per run.
    pub fn constraints(&self, setup: &Setup<F>) -> ProofmanResult<Arc<MlConstraints>> {
        self.irs.constraints(setup)
    }

    /// Fixed columns of an AIR, read from the `.const` file once per run.
    pub fn const_columns(&self, setup: &Setup<F>, ir: &AirIr) -> ProofmanResult<Arc<Vec<Vec<Goldilocks>>>> {
        let key = (setup.airgroup_id, setup.air_id);
        if let Some(d) = self.const_columns.lock().unwrap().get(&key) {
            return Ok(d.clone());
        }
        let n_rows = 1usize << ir.n_bits;
        let n_cols = ir.n_const_cols as usize;
        let mut row_major = vec![F::ZERO; setup.const_pols_size];
        if setup.const_pols_size > 0 {
            load_const_pols(setup, &mut row_major);
        }
        if row_major.len() < n_cols * n_rows {
            return Err(ProofmanError::InvalidParameters(format!(
                "const buffer for {}: {} elements < {n_cols} cols × {n_rows} rows",
                ir.name,
                row_major.len()
            )));
        }
        let columns = Arc::new(trace_to_columns(&row_major, n_rows, n_cols));
        self.const_columns.lock().unwrap().insert(key, columns.clone());
        Ok(columns)
    }

    /// The fixed-column commitment of an AIR: the prebuilt `.mlconst.bin`
    /// artifact when present, otherwise built once per run from the loaded
    /// columns (older proving keys).
    pub fn const_matrix(&self, setup: &Setup<F>, ir: &AirIr) -> ProofmanResult<Arc<PcsCommitment>> {
        let key = (setup.airgroup_id, setup.air_id);
        if let Some(m) = self.const_matrices.lock().unwrap().get(&key) {
            return Ok(m.clone());
        }
        let path = setup.setup_path.with_extension("mlconst.bin");
        let matrix = if path.exists() {
            Pcs::load_commitment(&path).map_err(|e| {
                ProofmanError::InvalidParameters(format!("loading fixed-column commitment {}: {e}", path.display()))
            })?
        } else {
            let columns = self.const_columns(setup, ir)?;
            let refs: Vec<&[Goldilocks]> = columns.iter().map(|c| c.as_slice()).collect();
            Pcs::commit(&refs, &ir.params)
        };
        let matrix = Arc::new(matrix);
        self.const_matrices.lock().unwrap().insert(key, matrix.clone());
        Ok(matrix)
    }

    /// Custom-commit columns and their commitments, loaded/committed once per
    /// AIR. `paths` are the registered fixed-buffer files, in
    /// `ir.custom_commits` order.
    pub fn custom_data(&self, key: (usize, usize), ir: &AirIr, paths: &[PathBuf]) -> ProofmanResult<Arc<CustomData>> {
        if let Some(d) = self.customs.lock().unwrap().get(&key) {
            return Ok(d.clone());
        }
        let n_rows = 1usize << ir.n_bits;
        let mut columns = Vec::with_capacity(ir.custom_commits.len());
        for (cc, path) in ir.custom_commits.iter().zip(paths.iter()) {
            columns.push(load_custom_columns(path, cc.n_cols as usize, n_rows)?);
        }
        let commitments = columns
            .iter()
            .map(|cols| {
                let refs: Vec<&[Goldilocks]> = cols.iter().map(|c| c.as_slice()).collect();
                Pcs::commit(&refs, &ir.params)
            })
            .collect();
        let data = Arc::new(CustomData { columns, commitments });
        self.customs.lock().unwrap().insert(key, data.clone());
        Ok(data)
    }
}

/// Split a row-major trace buffer into base-field columns (columns transpose
/// in parallel).
pub fn trace_to_columns<F: PrimeField64 + Sync>(trace: &[F], num_rows: usize, n_cols: usize) -> Vec<Vec<Goldilocks>> {
    use rayon::prelude::*;
    assert!(
        trace.len() >= num_rows * n_cols,
        "trace buffer too small: {} < {num_rows} rows x {n_cols} cols",
        trace.len()
    );
    // Groups of columns per task: each read uses more of its cache line than one column would.
    const GROUP: usize = 4;
    (0..n_cols.div_ceil(GROUP))
        .into_par_iter()
        .flat_map_iter(|g| {
            let cs = g * GROUP..((g + 1) * GROUP).min(n_cols);
            let mut cols: Vec<Vec<Goldilocks>> = cs.clone().map(|_| Vec::with_capacity(num_rows)).collect();
            for row in trace[..num_rows * n_cols].chunks_exact(n_cols) {
                for (col, v) in cols.iter_mut().zip(&row[cs.clone()]) {
                    col.push(Goldilocks::new(v.as_canonical_u64()));
                }
            }
            cols
        })
        .collect()
}

/// Load the stage-0 columns of a custom commit from its registered buffer
/// file. The file layout (written by `gen-custom-commits-fixed` /
/// `write_custom_commit_trace`) is `[univariate merkle root: 4 words]
/// [N rows][extended rows][merkle tree]`; only the `n_rows × n_cols`
/// little-endian words after the root are the raw columns (row-major).
pub fn load_custom_columns(path: &Path, n_cols: usize, n_rows: usize) -> ProofmanResult<Vec<Vec<Goldilocks>>> {
    // 1.5 packed layout: root (4 words), words_per_row, one bit width per column, then each row's
    // columns concatenated LSB-first (a column may straddle two words) -- pack_columns.hpp.
    const ROOT_WORDS: usize = 4;
    if n_cols == 0 {
        return Ok(Vec::new());
    }
    let bytes = std::fs::read(path)
        .map_err(|e| ProofmanError::InvalidParameters(format!("reading {}: {e}", path.display())))?;
    let word = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
    let words_per_row = word(ROOT_WORDS) as usize;
    let needed = (ROOT_WORDS + 1 + n_cols + n_rows * words_per_row) * 8;
    if words_per_row == 0 || words_per_row > n_cols || bytes.len() != needed {
        return Err(ProofmanError::InvalidParameters(format!(
            "{}: {} bytes is not a packed custom commit of {n_cols} cols x {n_rows} rows",
            path.display(),
            bytes.len()
        )));
    }
    let widths: Vec<u64> = (0..n_cols).map(|c| word(ROOT_WORDS + 1 + c)).collect();
    let base = ROOT_WORDS + 1 + n_cols;
    let mut cols = vec![vec![Goldilocks::ZERO; n_rows]; n_cols];
    for row in 0..n_rows {
        let row0 = base + row * words_per_row;
        let (mut idx, mut w, mut off) = (0usize, word(row0), 0u64);
        for (c, col) in cols.iter_mut().enumerate() {
            let nbits = widths[c];
            let left = 64 - off;
            let val = if nbits <= left {
                let mask = if nbits == 64 { !0u64 } else { (1u64 << nbits) - 1 };
                let v = (w >> off) & mask;
                off += nbits;
                if off == 64 && idx + 1 < words_per_row {
                    idx += 1;
                    w = word(row0 + idx);
                    off = 0;
                }
                v
            } else {
                let low = w >> off;
                idx += 1;
                w = word(row0 + idx);
                let high = w & ((1u64 << (nbits - left)) - 1);
                off = nbits - left;
                (high << left) | low
            };
            col[row] = Goldilocks::new(val);
        }
    }
    Ok(cols)
}

/// Convert a slice of generic field elements to Goldilocks.
pub fn to_goldilocks<F: PrimeField64>(vals: &[F]) -> Vec<Goldilocks> {
    vals.iter().map(|v| Goldilocks::new(v.as_canonical_u64())).collect()
}

/// Expand pctx's flat challenge buffer into the `Ext` vector `prove_air` and
/// `verify_air` consume: stage ≥ 2 challenges become Ext values, the rest
/// (univariate-only stages) stay zero. Shared by the prover and the proof-set
/// verifier so the two expansions cannot drift.
pub fn ml_challenges<F: PrimeField64>(
    pctx_challenges: &[F],
    challenge_stages: &[u8],
) -> Vec<proofman_multilinear::Ext> {
    let zero = proofman_multilinear::Ext::from_array(&[Goldilocks::ZERO; 3]);
    challenge_stages
        .iter()
        .enumerate()
        .map(|(id, &st)| {
            let base = 3 * id;
            if st >= 2 && base + 3 <= pctx_challenges.len() {
                proofman_multilinear::Ext::from_array(&[
                    Goldilocks::new(pctx_challenges[base].as_canonical_u64()),
                    Goldilocks::new(pctx_challenges[base + 1].as_canonical_u64()),
                    Goldilocks::new(pctx_challenges[base + 2].as_canonical_u64()),
                ])
            } else {
                zero
            }
        })
        .collect()
}

/// Reassemble air values, whose buffer layout depends on the value's stage:
/// stage-1 values occupy one slot, stage ≥ 2 values three.
pub fn ext_values_by_stage<F: PrimeField64>(
    vals: &[F],
    stages: &[u8],
) -> ProofmanResult<Vec<proofman_multilinear::Ext>> {
    let mut out = Vec::with_capacity(stages.len());
    let mut off = 0usize;
    for &st in stages {
        let dim = if st <= 1 { 1 } else { 3 };
        if vals.len() < off + dim {
            return Err(ProofmanError::InvalidParameters(format!(
                "air value buffer too small: {} < {}",
                vals.len(),
                off + dim
            )));
        }
        let mut coords = [Goldilocks::ZERO; 3];
        for (k, c) in coords.iter_mut().enumerate().take(dim) {
            *c = Goldilocks::new(vals[off + k].as_canonical_u64());
        }
        out.push(proofman_multilinear::Ext::from_array(&coords));
        off += dim;
    }
    Ok(out)
}

/// The multilinear side of `prove` (CPU): the per-AIR setup cache, a rayon pool of its own (the
/// global one runs witness tasks that block on trace buffers) and the proofs, by instance id.
#[derive(Default)]
pub struct MlProver<F> {
    pub cache: MlSetupCache<F>,
    pool: std::sync::OnceLock<rayon::ThreadPool>,
    pub proofs: Mutex<HashMap<usize, proofman_multilinear::MlProof>>,
}

impl<F> MlProver<F> {
    pub fn pool(&self) -> &rayon::ThreadPool {
        self.pool
            .get_or_init(|| rayon::ThreadPoolBuilder::new().thread_name(|i| format!("ml-prover-{i}")).build().unwrap())
    }
}

/// An instance's stage-1 columns, checked against its `mlinfo`.
fn ml_witness<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    ir: &AirIr,
    instance_id: usize,
) -> ProofmanResult<Vec<Vec<Goldilocks>>> {
    let n_rows = 1usize << ir.n_bits;
    if ir.n_stages() > 1 {
        return Err(ProofmanError::InvalidParameters(format!(
            "{}: {} witness stages; the multilinear prover proves stage-1-only (LogUp-GKR) airs",
            ir.name,
            ir.n_stages()
        )));
    }
    let air_instance = pctx.air_instances[instance_id].read().unwrap();
    if air_instance.num_rows != n_rows || ir.cols_per_stage[0] as usize != air_instance.n_cols_trace {
        return Err(ProofmanError::InvalidParameters(format!(
            "{}: trace is {} rows x {} cols, mlinfo expects {n_rows} x {:?}",
            ir.name, air_instance.num_rows, air_instance.n_cols_trace, ir.cols_per_stage
        )));
    }
    Ok(trace_to_columns(&air_instance.trace, n_rows, air_instance.n_cols_trace))
}

/// An instance's air values and airgroup values (1.5 packs both alike: one slot at stage 1, three after).
fn ml_instance_values<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    ir: &AirIr,
    instance_id: usize,
) -> ProofmanResult<(Vec<proofman_multilinear::Ext>, Vec<proofman_multilinear::Ext>)> {
    let air_values =
        ext_values_by_stage(&pctx.air_instances[instance_id].read().unwrap().airvalues, &ir.airvalue_stages)?;
    let air_instance_id = pctx.dctx_find_air_instance_id(instance_id)?;
    let airgroup_values = ext_values_by_stage(
        &pctx.get_air_instance_airgroup_values(setup.airgroup_id, setup.air_id, air_instance_id)?,
        &ir.airgroupvalue_stages,
    )?;
    Ok((air_values, airgroup_values))
}

/// The stage-1 root an instance contributes to the global challenge (its `root1`).
pub fn ml_stage1_root<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    instance_id: usize,
    ml: &MlProver<F>,
) -> ProofmanResult<[u64; 4]> {
    let ir = ml.cache.ir(setup)?;
    let witness = ml_witness(pctx, &ir, instance_id)?;
    let refs: Vec<&[Goldilocks]> = witness.iter().map(|c| c.as_slice()).collect();
    Ok(Pcs::commitment_root(&Pcs::commit(&refs, &ir.params)).map(|v| v.as_canonical_u64()))
}

fn ml_custom_data<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    ir: &AirIr,
    cache: &MlSetupCache<F>,
) -> ProofmanResult<Arc<CustomData>> {
    let paths: Vec<PathBuf> = (ir.custom_commits.iter())
        .map(|cc| pctx.get_custom_commits_fixed_buffer(&cc.name, true))
        .collect::<ProofmanResult<_>>()?;
    cache.custom_data((setup.airgroup_id, setup.air_id), ir, &paths)
}

/// A multilinear air's custom-commit roots (its own PCS's, not the file header's univariate ones).
pub fn ml_custom_roots<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    cache: &MlSetupCache<F>,
) -> ProofmanResult<Vec<[u64; 4]>> {
    let ir = cache.ir(setup)?;
    let custom = ml_custom_data(pctx, setup, &ir, cache)?;
    Ok(custom.commitments.iter().map(|m| Pcs::commitment_root(m).map(|v| v.as_canonical_u64())).collect())
}

/// What every instance of an AIR proves against: fixed and custom columns with their commitments,
/// the publics, the proof values and the seed.
struct MlAirInputs {
    consts: Arc<Vec<Vec<Goldilocks>>>,
    const_matrix: Option<Arc<PcsCommitment>>,
    custom: Arc<CustomData>,
    publics: Vec<Goldilocks>,
    proof_values: Vec<proofman_multilinear::Ext>,
    seed: proofman_multilinear::MlSeed,
}

fn ml_air_inputs<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    ir: &AirIr,
    cache: &MlSetupCache<F>,
) -> ProofmanResult<MlAirInputs> {
    let gc = pctx.get_global_challenge();
    let global_challenge = proofman_multilinear::Ext::from_array(&std::array::from_fn::<_, 3, _>(|i| {
        Goldilocks::new(gc[i].as_canonical_u64())
    }));
    drop(gc);
    // The prover derives the stage-2 challenges itself; they must be the ones the other airs use.
    let shared = ml_challenges(&pctx.get_challenges(), &ir.challenge_stages);
    let derived = proofman_multilinear::stage2_challenges(ir, global_challenge);
    if ir.challenge_stages.iter().zip(shared.iter().zip(&derived)).any(|(&st, (a, b))| st == 2 && a != b) {
        return Err(ProofmanError::InvalidProof(format!(
            "{}: stage-2 challenges differ from the shared ones",
            ir.name
        )));
    }
    let consts = cache.const_columns(setup, ir)?;
    let const_matrix = if ir.n_const_cols == 0 { None } else { Some(cache.const_matrix(setup, ir)?) };
    let custom = ml_custom_data(pctx, setup, ir, cache)?;
    Ok(MlAirInputs {
        consts,
        const_matrix,
        custom,
        publics: to_goldilocks(&pctx.get_publics()),
        proof_values: ext_values_by_stage(&pctx.get_proof_values(), &ir.proofvalue_stages)?,
        seed: proofman_multilinear::MlSeed::Global(global_challenge),
    })
}

/// Prove one instance under the global challenge and keep the proof. Its stage-1 root must be the
/// one it contributed: the witness is computed again for the proof.
pub fn ml_prove_instance<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    instance_id: usize,
    ml: &MlProver<F>,
    contributed_root: [u64; 4],
) -> ProofmanResult<()> {
    let ir = ml.cache.ir(setup)?;
    let inputs = ml_air_inputs(pctx, setup, &ir, &ml.cache)?;
    let witness = ml_witness(pctx, &ir, instance_id)?;
    let (air_values, airgroup_values) = ml_instance_values(pctx, setup, &ir, instance_id)?;
    let proof = proofman_multilinear::prove_air(
        &ir,
        &[witness],
        &inputs.consts,
        inputs.const_matrix.as_deref(),
        &inputs.custom.columns,
        Some(&inputs.custom.commitments),
        &inputs.publics,
        inputs.seed,
        &air_values,
        &airgroup_values,
        &inputs.proof_values,
    )
    .map_err(|e| ProofmanError::InvalidProof(format!("{}: multilinear prover failed: {e}", ir.name)))?;
    let root1 = proof.stage_roots.first().map(|r| r.map(|v| v.as_canonical_u64()));
    if root1 != Some(contributed_root) {
        return Err(ProofmanError::InvalidProof(format!(
            "{} (instance {instance_id}): the proof's stage-1 root differs from the contributed one",
            ir.name
        )));
    }
    ml.proofs.lock().unwrap().insert(instance_id, proof);
    Ok(())
}

/// Verify one instance's proof under the global challenge; returns its airgroup values, three
/// slots each, as a univariate proof lays them out.
pub fn ml_verify_instance<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    proof: &proofman_multilinear::MlProof,
    ml: &MlProver<F>,
    contributed_root: [u64; 4],
) -> ProofmanResult<Vec<F>> {
    let ir = ml.cache.ir(setup)?;
    // The global challenge binds the contributed root, so the proof must open that one.
    if proof.stage_roots.first().map(|r| r.map(|v| v.as_canonical_u64())) != Some(contributed_root) {
        return Err(ProofmanError::InvalidProof(format!(
            "{}: multilinear proof rejected: its stage-1 root is not the contributed one",
            ir.name
        )));
    }
    ml_verify_proof(pctx, setup, &ir, &*ml.cache.constraints(setup)?, proof)
}

/// Verify `proof` under the publics, proof values and global challenge of `pctx`; returns its
/// airgroup values, expanded. The caller binds its stage-1 root to the global challenge.
pub fn ml_verify_proof<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    setup: &Setup<F>,
    ir: &AirIr,
    cons: &MlConstraints,
    proof: &proofman_multilinear::MlProof,
) -> ProofmanResult<Vec<F>> {
    let gc = to_goldilocks(&pctx.get_global_challenge());
    let vk = setup.get_vk();
    proofman_multilinear::verify_air(
        ir,
        cons,
        proof,
        &to_goldilocks(&pctx.get_publics()),
        Some(&std::array::from_fn(|i| Goldilocks::new(vk[i]))),
        proofman_multilinear::MlSeed::Global(proofman_multilinear::Ext::from_array(&[gc[0], gc[1], gc[2]])),
        Some(&ext_values_by_stage(&pctx.get_proof_values(), &ir.proofvalue_stages)?),
    )
    .map_err(|e| ProofmanError::InvalidProof(format!("{}: multilinear proof rejected: {e}", ir.name)))?;
    Ok(proof.airgroup_values.iter().flat_map(|v| v.value).map(|g| F::from_u64(g.as_canonical_u64())).collect())
}

/// The flat proof `words` of an instance of `ir`, under the publics and proof values of `pctx`.
pub fn ml_proof_from_flat<F: PrimeField64>(
    pctx: &proofman_common::ProofCtx<F>,
    ir: &AirIr,
    words: &[u64],
) -> ProofmanResult<proofman_multilinear::MlProof> {
    let proof_values = ext_values_by_stage(&pctx.get_proof_values(), &ir.proofvalue_stages)?;
    proofman_multilinear::MlProof::from_flat(ir, words, &to_goldilocks(&pctx.get_publics()), &proof_values)
        .map_err(|e| ProofmanError::InvalidProof(format!("{}: malformed multilinear proof: {e}", ir.name)))
}

/// Test-only tampering of the first multilinear instance verified, picked by `PROOFMAN_ML_NEGTEST`:
/// `root` (contributed root), `proof` (an opening), `airgroup` (a value in the proof), `drop` (its
/// airgroup values, after verification, as if the instance were missing).
#[cfg(feature = "ml-negtest")]
pub mod negtest {
    use std::sync::atomic::{AtomicBool, Ordering};
    static FIRED: AtomicBool = AtomicBool::new(false);

    fn fire(modes: &[&str]) -> Option<String> {
        let mode = std::env::var("PROOFMAN_ML_NEGTEST").ok().filter(|m| modes.contains(&m.as_str()))?;
        (!FIRED.swap(true, Ordering::SeqCst)).then(|| {
            tracing::warn!("ml-negtest: tampering ({mode})");
            mode
        })
    }

    pub fn tamper_input(proof: &mut proofman_multilinear::MlProof, root: &mut [u64; 4]) {
        match fire(&["root", "proof", "airgroup"]).as_deref() {
            Some("root") => root[0] ^= 1,
            Some("proof") => proof.claims[0] += proofman_multilinear::Ext::ONE,
            Some("airgroup") => proof.airgroup_values[0] += proofman_multilinear::Ext::ONE,
            _ => {}
        }
    }

    pub fn tamper_output<F: proofman_fields::PrimeField64>(airgroup_values: &mut [F]) {
        if fire(&["drop"]).is_some() {
            airgroup_values.fill(F::ZERO);
        }
    }
}
