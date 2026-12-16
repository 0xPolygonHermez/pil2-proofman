//! Per-family setup dispatch. The STARK recursion's families are over Goldilocks, and so are their
//! signatures; the final SNARK wrap's, [`BLAKE3_WRAP_FAMILY`], is over BN128.

use anyhow::{bail, Result};
use proofman_common::hash_family::{is_known_family, lookup_gate, GateRole, BLAKE3_WRAP_FAMILY};
use proofman_fields::Goldilocks;
use proofman_pilfflonk::curve::Fr;

use super::r1cs::types::{PlonkOptions, R1csFile, SetupResult};
use super::setups;

pub fn pack_aggregation(r1cs: &R1csFile<Goldilocks>, opts: &PlonkOptions) -> SetupResult<Goldilocks> {
    match opts.hash_id.as_str() {
        "blake3" => setups::blake3::aggregation::aggregation_blake3(r1cs, opts),
        other => panic!("Unknown hash family: {other}"),
    }
}

pub fn pack_compressor(r1cs: &R1csFile<Goldilocks>, opts: &PlonkOptions) -> SetupResult<Goldilocks> {
    match opts.hash_id.as_str() {
        // blake3's compressor is the aggregator air at its own (N, LANES).
        "blake3" => setups::blake3::aggregation::compressor_blake3(r1cs, opts),
        other => panic!("Unknown hash family: {other}"),
    }
}

/// The final SNARK wrap's AIR, over BN128: the one family over that field.
pub fn pack_wrap(r1cs: &R1csFile<Fr>, opts: &PlonkOptions) -> Result<SetupResult<Fr>> {
    match opts.hash_id.as_str() {
        BLAKE3_WRAP_FAMILY => setups::blake3_wrap::wrap::wrap(r1cs, opts),
        family if is_known_family(family) => bail!(
            "plonk2pil: the {family} family is over Goldilocks, and the r1cs is over {}: the \
             {BLAKE3_WRAP_FAMILY} family sets it up",
            proofman_pilfflonk::curve::NAME
        ),
        family => {
            bail!(
                "plonk2pil: unknown hash family {family:?}; an r1cs over {} is the {BLAKE3_WRAP_FAMILY} family's",
                proofman_pilfflonk::curve::NAME
            )
        }
    }
}

/// Refuses a Goldilocks r1cs with the gate of the BN128 wrap, `Num2Bytes`. The STARK
/// families place the gates they know and nothing else, so one would be left unconstrained; before
/// it had a role, it was an unknown gate, which they refuse.
pub fn refuse_bn128_gates(r1cs: &R1csFile<Goldilocks>) -> Result<()> {
    let of_the_wrap = |name: &str| lookup_gate(name).is_some_and(|(role, _)| role == GateRole::RangeCheck);
    if let Some(gate) = r1cs.custom_gates.iter().find(|g| of_the_wrap(&g.template_name)) {
        bail!(
            "plonk2pil: the r1cs is over Goldilocks and uses {}, a gate of the {BLAKE3_WRAP_FAMILY} family, which is \
             over {}",
            gate.template_name,
            proofman_pilfflonk::curve::NAME
        );
    }
    Ok(())
}
