//! The wrap's witness: the final circuit's circom witness, computed by its witness calculator from a
//! zkin, and the stage-1 columns of the wrap's AIR its exec gathers out of it, with the multiplicity
//! with the blake3 wrap's bands filled in.

use std::ffi::c_void;
use std::path::Path;

use proofman_common::exec_format::ExecFile;
use proofman_common::final_witness::{FinalWitnessLibrary, FINAL_WITNESS_VALUE_BYTES};
use proofman_pilfflonk::curve::Fr;
use proofman_pilfflonk::{
    AirInstanceRef, AirShape, ExecStatic, ExecWitness, FrBytes, InstanceWitness, Stage1Witness, Witness, WitnessShape,
};
use proofman_util::{timer_start_debug, timer_stop_and_log_debug};
use rayon::prelude::*;

use crate::artifacts::WrapArtifacts;
use crate::blake3::Blake3Bands;
use crate::device::{blocks_of, ExecParts, ProofParts};
use crate::trace::trace_of;
use crate::error::{WrapWitnessError, WrapWitnessResult};
use crate::zkin::Zkin;

/// The final circuit's witness calculator and exec, loaded: what computes the witness of the wrap's
/// AIR from a zkin, as many times as asked.
#[derive(Debug)]
pub struct WrapWitness {
    artifacts: WrapArtifacts,
    calculator: FinalWitnessLibrary,
    exec: ExecFile<Fr>,
    bands: Option<Blake3Bands>,
    /// The exec's parts for the device, of a blake3 wrap.
    device: Option<ExecParts>,
}

/// The stage-1 witness of a proof of the blake3 wrap as its parts, for the GPU to build
/// ([`WrapWitness::device_witness`], [`proofman_pilfflonk::prove_exec`]).
#[derive(Debug)]
pub struct DeviceWitness {
    pub air: AirInstanceRef,
    pub publics: Vec<FrBytes>,
    proof: ProofParts,
}

impl DeviceWitness {
    /// The parts, as `prove_exec` takes them.
    pub fn exec(&self) -> ExecWitness<'_> {
        ExecParts::exec_witness(&self.proof)
    }
}

impl WrapWitness {
    /// Loads the files of `artifacts`. Refuses a file that is not there, an exec that cannot be read
    /// over the curve's `Fr` or whose gate bands are not the blake3 wrap's, and a witness calculator
    /// that cannot be loaded. The exec does not record its curve: one of another curve whose values
    /// are all below this `r` is read.
    pub fn load(artifacts: &WrapArtifacts) -> WrapWitnessResult<Self> {
        for (what, path) in [
            ("witness calculator", &artifacts.witness_calculator),
            ("witness calculator's dat", &artifacts.dat),
            ("exec", &artifacts.exec),
        ] {
            if !path.is_file() {
                return Err(WrapWitnessError::Missing { what, path: path.clone() });
            }
        }
        let exec = ExecFile::<Fr>::read(&artifacts.exec).map_err(WrapWitnessError::Exec)?;
        let bands = wrap_bands(&exec)
            .map_err(|e| WrapWitnessError::Mismatch(format!("the exec {} {e}", artifacts.exec.display())))?;
        let calculator =
            FinalWitnessLibrary::load(&artifacts.witness_calculator, &artifacts.dat).map_err(|source| {
                WrapWitnessError::Calculator { path: artifacts.witness_calculator.clone(), zkin: None, source }
            })?;
        // Kept for the prover's witnesses: their buffers faulted in with the key's load.
        calculator.prefault();
        // With the key's load, rather than in the first proof.
        let device = match bands {
            Some(_) => Some(ExecParts::of(&exec)?),
            _ => None,
        };
        Ok(Self { artifacts: artifacts.clone(), calculator, exec, bands, device })
    }

    pub fn artifacts(&self) -> &WrapArtifacts {
        &self.artifacts
    }

    pub fn exec(&self) -> &ExecFile<Fr> {
        &self.exec
    }

    /// The parts of every proof's witness on the device, of a blake3 wrap: what the key takes once
    /// (`ProvingKey::set_exec`).
    pub fn exec_static(&self) -> Option<ExecStatic<'_>> {
        self.device.as_ref().map(ExecParts::exec_static)
    }

    /// The witness of the wrap's AIR, of shape `shape`, from the zkin in the file `zkin`: what the
    /// dynamic library returns for `pilfflonk prove -w`.
    pub fn witness(&self, shape: &WitnessShape, zkin: &Path) -> WrapWitnessResult<Witness> {
        wrap_air(shape)?;
        let json = Zkin::read(zkin)?;
        // SAFETY: `json` is a nlohmann::json of the calculator's nlohmann/json (src/zkin.cpp), alive
        // and only the calculator's until it returns.
        let wires = unsafe { self.compute_bytes(json.as_ptr(), Some(zkin))? };
        witness_from_bytes(&self.exec, self.bands.as_ref(), wires, shape)
    }

    /// [`witness`](Self::witness), from the zkin `zkin`, a JSON object
    /// ([`gl_proof_zkin`](crate::gl_proof_zkin)'s).
    pub fn witness_from_zkin(&self, shape: &WitnessShape, zkin: &serde_json::Value) -> WrapWitnessResult<Witness> {
        wrap_air(shape)?;
        let json = Zkin::of_value(zkin)?;
        // SAFETY: `json` is a nlohmann::json of the calculator's nlohmann/json, alive and only the
        // calculator's until it returns.
        let wires = unsafe { self.compute_bytes(json.as_ptr(), None)? };
        witness_from_bytes(&self.exec, self.bands.as_ref(), wires, shape)
    }

    /// [`witness_from_zkin`](Self::witness_from_zkin) as its parts, for the GPU to build: of the
    /// blake3 wrap only, whose exec has blake3 blocks.
    pub fn device_witness(&self, shape: &WitnessShape, zkin: &serde_json::Value) -> WrapWitnessResult<DeviceWitness> {
        let air = wrap_air(shape)?;
        let (Some(bands), Some(parts)) = (&self.bands, &self.device) else {
            return Err(WrapWitnessError::Mismatch("the exec has no blake3 blocks for the device to build".into()));
        };
        let json = Zkin::of_value(zkin)?;
        // SAFETY: `json` is a nlohmann::json of the calculator's nlohmann/json, alive and only the
        // calculator's until it returns.
        let wires = unsafe { self.compute_bytes(json.as_ptr(), None)? };
        timer_start_debug!(PILFFLONK_WRAP_DEVICE_PARTS);
        let (publics, proof) = parts.witness(&self.exec, bands, wires, shape.n_publics())?;
        timer_stop_and_log_debug!(PILFFLONK_WRAP_DEVICE_PARTS);
        Ok(DeviceWitness { air: AirInstanceRef { airgroup_id: air.airgroup_id, air_id: air.air_id }, publics, proof })
    }

    /// The final circuit's witness for the zkin in the file `zkin`: a value per witness index, wire
    /// 0 the constant one (see [`Zkin::read`] for what is refused of the file).
    pub fn circom_witness(&self, zkin: &Path) -> WrapWitnessResult<Vec<Fr>> {
        let json = Zkin::read(zkin)?;
        // SAFETY: `json` is a nlohmann::json of the calculator's nlohmann/json (src/zkin.cpp), alive
        // and only the calculator's until it returns.
        unsafe { self.compute(json.as_ptr(), Some(zkin)) }
    }

    /// The circuit's witness for the zkin `json`, read from the file `zkin` if it was.
    ///
    /// # Safety
    ///
    /// `json` must point to a live `nlohmann::json` of the nlohmann/json the witness calculator was
    /// compiled against, which nothing else uses during the call.
    unsafe fn compute(&self, json: *mut c_void, zkin: Option<&Path>) -> WrapWitnessResult<Vec<Fr>> {
        let path = &self.artifacts.witness_calculator;
        let bytes = self.compute_bytes(json, zkin)?;
        bytes
            .par_chunks_exact(FINAL_WITNESS_VALUE_BYTES)
            .enumerate()
            .map(|(wire, value)| {
                let mut canonical = [0u8; FINAL_WITNESS_VALUE_BYTES];
                canonical.copy_from_slice(value);
                Fr::from_le_bytes(canonical).ok_or(wire)
            })
            .collect::<Result<Vec<_>, usize>>()
            .map_err(|wire| not_below_r(path, wire))
    }

    /// The circuit's witness for the zkin `json`, as the calculator writes it: each value 32 bytes,
    /// canonical, little endian, each checked below `r`.
    ///
    /// # Safety
    ///
    /// `json` must point to a live `nlohmann::json` of the nlohmann/json the witness calculator was
    /// compiled against, which nothing else uses during the call.
    unsafe fn compute_bytes(&self, json: *mut c_void, zkin: Option<&Path>) -> WrapWitnessResult<Vec<u8>> {
        let path = &self.artifacts.witness_calculator;
        timer_start_debug!(PILFFLONK_WRAP_CIRCOM_WITNESS);
        let bytes = self.calculator.witness(json).map_err(|source| WrapWitnessError::Calculator {
            path: path.clone(),
            zkin: zkin.map(Path::to_path_buf),
            source,
        })?;
        if let Some(wire) = bytes.par_chunks_exact(FINAL_WITNESS_VALUE_BYTES).position_any(|value| {
            let mut canonical = [0u8; FINAL_WITNESS_VALUE_BYTES];
            canonical.copy_from_slice(value);
            FrBytes::from_le_bytes(canonical).is_err()
        }) {
            return Err(not_below_r(path, wire));
        }
        timer_stop_and_log_debug!(PILFFLONK_WRAP_CIRCOM_WITNESS);
        Ok(bytes)
    }
}

/// The witness of the wrap's AIR, of shape `shape`, from `circom`, the final circuit's witness: the
/// stage-1 columns and the publics `exec` gathers out of it ([`ExecFile::committed_pols`]), the
/// multiplicity of its range checks if it has any, and no air values and no proof values.
///
/// The shape is the key's ([`ProvingKey::witness_shape`](proofman_pilfflonk::ProvingKey::witness_shape)):
/// it must have one AIR, with no stage-1 air values and no stage-1 proof values, as the wrap's
/// has; its publics are wires `1 ..= nPublics` of `circom`; and its trace must hold the exec's map
/// and the multiplicity's column.
pub fn witness_from_circom(exec: &ExecFile<Fr>, circom: Vec<Fr>, shape: &WitnessShape) -> WrapWitnessResult<Witness> {
    let wires = circom.par_iter().flat_map_iter(|v| v.to_le_bytes()).collect();
    let bands = wrap_bands(exec).map_err(|e| WrapWitnessError::Mismatch(format!("the exec {e}")))?;
    witness_from_bytes(exec, bands.as_ref(), wires, shape)
}

/// [`witness_from_circom`], of the circom witness's bytes, each value below `r`, and `exec`'s bands.
fn witness_from_bytes(
    exec: &ExecFile<Fr>,
    bands: Option<&Blake3Bands>,
    wires: Vec<u8>,
    shape: &WitnessShape,
) -> WrapWitnessResult<Witness> {
    let air = wrap_air(shape)?;
    timer_start_debug!(PILFFLONK_WRAP_EXEC);
    let n_rows = 1usize << air.n_bits;
    let blocks = bands.map(|blake3| blocks_of(exec, blake3, &wires)).transpose()?;
    let (publics, mut trace) = trace_of(exec, wires, shape.n_publics(), n_rows, air.n_cols)?;
    if let (Some(blake3), Some((blocks, range))) = (bands, blocks) {
        blake3.fill(&mut trace, n_rows, air.n_cols, &blocks, &range)?;
    }
    let stage1 = Stage1Witness::new(n_rows, air.n_cols, trace, vec![])?;
    timer_stop_and_log_debug!(PILFFLONK_WRAP_EXEC);
    Ok(Witness {
        instances: vec![InstanceWitness {
            air: AirInstanceRef { airgroup_id: air.airgroup_id, air_id: air.air_id },
            stage1,
        }],
        publics,
        proof_values: vec![],
    })
}

/// A wire of the circuit's witness that its calculator wrote not below `r`.
fn not_below_r(path: &Path, wire: usize) -> WrapWitnessError {
    WrapWitnessError::Mismatch(format!(
        "the witness calculator {} wrote wire {wire} of the circuit's witness not below r",
        path.display()
    ))
}

/// The AIR of the wrap's key: its only one, with no stage-1 air values, in a key with no stage-1
/// proof values. `WitnessShape::new` keeps its rows within `2^28`.
fn wrap_air(shape: &WitnessShape) -> WrapWitnessResult<&AirShape> {
    let mismatch = |e: String| Err(WrapWitnessError::Mismatch(e));
    let [air] = shape.airs() else {
        return mismatch(format!("the key has {} AIRs, and the wrap's witness is of one", shape.airs().len()));
    };
    if air.n_air_values != 0 {
        return mismatch(format!(
            "air {}/{} has {} stage-1 air values, and the wrap's witness has none",
            air.airgroup_id, air.air_id, air.n_air_values
        ));
    }
    if shape.n_proof_values() != 0 {
        return mismatch(format!(
            "the key has {} stage-1 proof values, and the wrap's witness has none",
            shape.n_proof_values()
        ));
    }
    Ok(air)
}

/// The blake3 wrap's bands of `exec`, `None` if it has none, or why they are not the wrap's. The
/// error completes "the exec ...".
fn wrap_bands(exec: &ExecFile<Fr>) -> Result<Option<Blake3Bands>, String> {
    if let Some(blake3) = Blake3Bands::of(exec)? {
        return Ok(Some(blake3));
    }
    match exec.bands.first() {
        Some(band) => Err(format!(
            "has a gate band of kind {} at row {}, which only the STARK's trace expander rebuilds",
            band.kind, band.row
        )),
        None => Ok(None),
    }
}
