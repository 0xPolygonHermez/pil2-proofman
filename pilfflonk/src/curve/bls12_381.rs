//! BLS12-381: everything of the curve this crate reads, through [`crate::curve`], as `bn254.rs`.

/// The type a witness is computed in (pilfflonk/docs/README.md#witness): an element of `Fr`.
pub type Fr = proofman_fields::Bls12381;

/// The curve's file stem, as in pil2-stark/src/pilfflonk/curves and setup/final_snark_circom.
pub const ID: &str = "bls12_381";

/// The curve's name in messages.
pub const NAME: &str = "BLS12-381";

/// The globalInfo's `"field"` and the tags' `field` and `curve` of a key over this curve
/// (pilfflonk/docs/formats.md#globalinfo).
pub const FIELD_NAME: &str = "bls12381";

/// `r`: the order of G1, the modulus of `Fr`, in decimal.
pub const R_DECIMAL: &str = "52435875175126190479447740508185965837690552500527637822603658699938581184513";

/// `q`: the modulus of the base field `Fq` (381 bits), where the coordinates of the points live.
pub const Q_DECIMAL: &str = "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559787";

/// The roots of unity of every order `n | r − 1`, `ω_n = ROOT_GENERATOR^((r − 1)/n)`, in decimal: a
/// generator of `Fr*`, so `ω_{kN}^k = ω_N`. 7, sppark's (and arkworks', blst's): 5 is a cube mod `r`.
pub const ROOT_GENERATOR: &str = "7";

/// `r` and `q` in hexadecimal, written out independently of the decimals to test them.
#[cfg(test)]
pub const R_HEX: &str = "73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001";
#[cfg(test)]
pub const Q_HEX: &str =
    "1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab";

/// `r − 1 = 2^TWO_ADICITY · odd`.
pub const TWO_ADICITY: u64 = 32;

/// The curve is `y² = x³ + G1_B` over `Fq`; G1 is its subgroup of order `r`, of cofactor > 1.
pub const G1_B: u32 = 4;
pub const G1_COFACTOR_ONE: bool = false;

/// `[1]₁`, the generator of G1, as `x, y` in decimal.
pub const G1_GENERATOR: [&str; 2] = [
    "3685416753713387016781088315183077757961620795782546409894578378688607592378376318836054947676345821548104185464507",
    "1339506544944476473020471379941921221584933875938349620426543736416511423956333506472724655353366534992391756441569",
];

/// `[1]₂`, the generator of G2, as `x.c0, x.c1, y.c0, y.c1` in decimal.
pub const G2_GENERATOR: [&str; 4] = [
    "352701069587466618187139116011060144890029952792775240219908644239793785735715026873347600343865175952761926303160",
    "3059144344244213709971259814753781636986470325476647558659373206291635324768958432433509563104347017837885763365758",
    "1985150602287291935568054521177171638300868978215655730859378665066344726373823718423869104263333984641494340347905",
    "927553665492332455747201965776037880757740193453592970025027978793976877002675564980949289727957565575433344219582",
];
