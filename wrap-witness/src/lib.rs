//! The witness of the pilfflonk wrap: the stage-1 columns of the AIR plonk2pil makes of the final
//! SNARK circuit, from a zkin of the recursivef, as the original pil-fflonk computed them in its
//! `exec` mode (`pfProver true … .exec circuit.dat zkin`):
//! 1. the circuit's circom witness calculator, the `final.so` and `final.dat` setup-snark builds
//!    (`proofman_common::final_witness`), computes the circuit's witness over the curve's `Fr` from the
//!    zkin;
//! 2. the circuit's `.exec` over `Fr`, which plonk2pil writes, gathers the stage-1 columns and the
//!    publics out of it, with the STARK exec map's semantics
//!    ([`ExecFile::committed_pols`](proofman_common::exec_format::ExecFile::committed_pols));
//! 3. the blake3 wrap's bands (its blocks and range checks) are filled in, with the multiplicity
//!    of their 16-bit table (`src/blake3.rs`).
//!
//! pilfflonk proves the AIR as any other, and knows nothing of circom or of the exec: this crate is
//! the wrap's, between the three. It is used in two ways:
//! - **in the wrap's process**, through [`WrapWitness`]: [`WrapWitness::load`] with the
//!   [`WrapArtifacts`] of the key, then [`WrapWitness::witness`] for a zkin file, or
//!   [`WrapWitness::witness_from_zkin`] for one in memory; [`witness_from_circom`] if the circuit's
//!   witness is at hand;
//! - **as a pilfflonk witness library** (pilfflonk/docs/README.md#witness): the crate
//!   `pilfflonk-wrap-witness-lib` (`wrap-witness/lib/`), whose cdylib `pilfflonk prove -w` loads with
//!   a [`WrapInputs`] as `-i`.
//!
//! What it cannot compute is an error, not a panic: a file missing, an exec that is not over the curve's `Fr`,
//! has gate bands that are not the wrap's range checks or does not fit the circuit's witness (one of
//! another compile of the circuit, whose wire count is not the one the exec records) or the AIR, a
//! chunk of a range check that is not below 2^16, a key whose shape is not one AIR with no
//! air values or proof values, a zkin that is not a JSON object, and a zkin the calculator fails
//! on. A key of the zkin that is not an input of the circuit is the exception: circom's
//! calculator stops the process on it.

mod artifacts;
mod blake3;
mod device;
mod error;
mod gl_zkin;
mod trace;
mod witness;
mod zkin;

pub use artifacts::{WrapArtifacts, WrapInputs};
pub use error::{WrapWitnessError, WrapWitnessResult};
pub use gl_zkin::gl_proof_zkin;
pub use witness::{witness_from_circom, DeviceWitness, WrapWitness};
