//! BN254 (alt_bn128, "BN128" in this code base): everything of the curve this crate reads, through
//! [`crate::curve`]. A new curve provides the same items in a file of its own.

/// The type a witness is computed in (pilfflonk/docs/README.md#witness): an element of `Fr`.
pub type Fr = proofman_fields::Bn128;

/// The curve's file stem, as in pil2-stark/src/pilfflonk/curves and setup/final_snark_circom.
pub const ID: &str = "bn254";

/// The curve's name in messages.
pub const NAME: &str = "BN128";

/// The globalInfo's `"field"` and the tags' `field` and `curve` of a key over this curve
/// (pilfflonk/docs/formats.md#globalinfo).
pub const FIELD_NAME: &str = "bn128";

/// `r`: the order of G1, the modulus of `Fr`, in decimal. It is `"modulus"` in the globalInfo
/// (pilfflonk/docs/formats.md#globalinfo).
pub const R_DECIMAL: &str = "21888242871839275222246405745257275088548364400416034343698204186575808495617";

/// `q`: the modulus of the base field `Fq`, where the coordinates of the points live.
pub const Q_DECIMAL: &str = "21888242871839275222246405745257275088696311157297823662689037894645226208583";

/// The roots of unity of every order `n | r − 1`, `ω_n = ROOT_GENERATOR^((r − 1)/n)`, in decimal: a
/// generator of `Fr*`, so `ω_{kN}^k = ω_N`, whose 2-adic roots are those of ffiasm's FFT and
/// ffjavascript's `Fr.w`. 5, the smallest quadratic non-residue.
pub const ROOT_GENERATOR: &str = "5";

/// `r` and `q` in hexadecimal, written out independently of the decimals to test them.
#[cfg(test)]
pub const R_HEX: &str = "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001";
#[cfg(test)]
pub const Q_HEX: &str = "30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47";

/// `r − 1 = 2^TWO_ADICITY · odd`: no domain of roots of unity has more than 2^TWO_ADICITY points.
pub const TWO_ADICITY: u64 = 28;

/// G1 is `y² = x³ + G1_B` over `Fq`, and is the whole curve: its cofactor is 1.
pub const G1_B: u32 = 3;
pub const G1_COFACTOR_ONE: bool = true;

/// `[1]₁`, the generator of G1, as `x, y` in decimal.
pub const G1_GENERATOR: [&str; 2] = ["1", "2"];

/// `[1]₂`, the generator of G2, as `x.c0, x.c1, y.c0, y.c1` in decimal: the `[1]₂` of every
/// library and every ptau of the curve.
pub const G2_GENERATOR: [&str; 4] = [
    "10857046999023057135944570762232829481370756359578518086990519993285655852781",
    "11559732032986387107991004021392285783925812861821192530917403151452391805634",
    "8495653923123431417604973247489272438418190587263600148770280649306958101930",
    "4082367875863433681332203403145435568316851327593401208105741076214120093531",
];
