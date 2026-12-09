//! `Bls12381`, the scalar field `Fr` of BLS12-381: the integers modulo
//! `r = 52435875175126190479447740508185965837690552500527637822603658699938581184513`, the order
//! of the curve's groups. Not its base field `Fq` (381 bits). The same representation and
//! encodings as `Bn128` (see that module): only the modulus changes.

use crate::mont4::mont4_field;

mont4_field!(
    /// An element of `Fr`, in Montgomery form (see `Bn128`).
    Bls12381,
    "52435875175126190479447740508185965837690552500527637822603658699938581184513",
    7
);

#[cfg(test)]
mod tests {
    crate::mont4::mont4_tests!(
        Bls12381,
        "52435875175126190479447740508185965837690552500527637822603658699938581184513",
        7
    );
}
