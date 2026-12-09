//! Values of the curve ([`crate::curve`]) as pilfflonk's files carry them: scalars of `Fr`, affine
//! points of G1 and G2 and the vkey digest.
//!
//! In memory a scalar or a coordinate is its canonical bytes, little-endian, as the C API
//! passes it (pilfflonk/docs/README.md#c-api). In JSON it is a decimal string
//! (pilfflonk/docs/formats.md#json-encoding), written without sign, spaces or leading zeros, and
//! read only in that form: a file this crate accepts is one it could have written, so a value has a
//! single spelling and the digest of the vkey (pilfflonk/docs/formats.md#digest) is the same
//! whether it is computed over the file or over the value read from it.
//!
//! Only the ranges are checked (`< r`, `< q`): whether a point is on its curve is for the
//! verifier to check on its input (pilfflonk/docs/verifier.md#steps, steps 1–3), for
//! `Vkey::validate` on the vkey's points, and for the C++ that computes the points.

use std::fmt;
use std::sync::OnceLock;

use num_bigint::BigUint;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::curve::Fr;
use crate::error::{invalid, PilfflonkResult};

pub use crate::curve::{FQ_BYTES, FR_BYTES, G2_GENERATOR, Q_DECIMAL, R_DECIMAL};

/// Bytes of an affine G1 point `x‖y`.
pub const G1_BYTES: usize = 2 * FQ_BYTES;

/// Bytes of an affine G2 point `x.c0‖x.c1‖y.c0‖y.c1` at the C API.
pub const G2_BYTES: usize = 4 * FQ_BYTES;

fn modulus(cell: &'static OnceLock<BigUint>, decimal: &str) -> &'static BigUint {
    cell.get_or_init(|| BigUint::parse_bytes(decimal.as_bytes(), 10).unwrap_or_default())
}

/// `r` ([`R_DECIMAL`]).
pub fn r() -> &'static BigUint {
    static R: OnceLock<BigUint> = OnceLock::new();
    modulus(&R, R_DECIMAL)
}

/// `q` ([`Q_DECIMAL`]).
pub fn q() -> &'static BigUint {
    static Q: OnceLock<BigUint> = OnceLock::new();
    modulus(&Q, Q_DECIMAL)
}

/// Whether the big-endian integer `bytes` is `r`: whether a pilout's `baseField` is the curve's `Fr`.
pub fn is_r_be(bytes: &[u8]) -> bool {
    BigUint::from_bytes_be(bytes) == *r()
}

fn modulus_le<const N: usize>(cell: &'static OnceLock<[u8; N]>, modulus: &BigUint) -> &'static [u8; N] {
    cell.get_or_init(|| to_le_array(modulus).unwrap_or([0; N]))
}

/// `r` as little-endian bytes, to compare scalars with ([`is_below`]).
fn r_le() -> &'static [u8; FR_BYTES] {
    static R_LE: OnceLock<[u8; FR_BYTES]> = OnceLock::new();
    modulus_le(&R_LE, r())
}

fn q_le() -> &'static [u8; FQ_BYTES] {
    static Q_LE: OnceLock<[u8; FQ_BYTES]> = OnceLock::new();
    modulus_le(&Q_LE, q())
}

/// Whether the little-endian integer `bytes` is below `modulus`, from the most significant byte: a
/// witness has millions of values to check, which a `BigUint` each would allocate.
fn is_below<const N: usize>(bytes: &[u8; N], modulus: &[u8; N]) -> bool {
    bytes.iter().rev().lt(modulus.iter().rev())
}

/// The integer a decimal string spells, if it is in canonical form: digits only, and no leading
/// zero unless the number is 0.
pub(crate) fn parse_canonical_decimal(s: &str) -> Option<BigUint> {
    let well_formed = !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'));
    if well_formed {
        BigUint::parse_bytes(s.as_bytes(), 10)
    } else {
        None
    }
}

fn to_le_array<const N: usize>(value: &BigUint) -> Option<[u8; N]> {
    let digits = value.to_bytes_le();
    if digits.len() > N {
        return None;
    }
    let mut bytes = [0u8; N];
    bytes[..digits.len()].copy_from_slice(&digits);
    Some(bytes)
}

fn reversed<const N: usize>(mut bytes: [u8; N]) -> [u8; N] {
    bytes.reverse();
    bytes
}

macro_rules! field_element {
    ($(#[$doc:meta])* $name:ident, $bytes:ident, $modulus:ident, $modulus_le:ident, $modulus_name:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name([u8; $bytes]);

        // Arrays only derive `Default` up to 32 elements.
        impl Default for $name {
            fn default() -> Self {
                Self::ZERO
            }
        }

        impl $name {
            pub const ZERO: Self = Self([0; $bytes]);

            /// From its canonical little-endian bytes, the C API's form
            /// (pilfflonk/docs/README.md#c-api).
            pub fn from_le_bytes(bytes: [u8; $bytes]) -> PilfflonkResult<Self> {
                if is_below(&bytes, $modulus_le()) {
                    Ok(Self(bytes))
                } else {
                    invalid!(concat!("a ", stringify!($name), " must be below ", $modulus_name, ", and these bytes are not"))
                }
            }

            /// From its canonical big-endian bytes, the form of the proof bytes
            /// (pilfflonk/docs/formats.md#proof).
            pub fn from_be_bytes(bytes: [u8; $bytes]) -> PilfflonkResult<Self> {
                Self::from_le_bytes(reversed(bytes))
            }

            /// From a canonical decimal string (see the module).
            pub fn from_decimal(s: &str) -> PilfflonkResult<Self> {
                match parse_canonical_decimal(s).filter(|v| v < $modulus()).and_then(|v| to_le_array(&v)) {
                    Some(bytes) => Ok(Self(bytes)),
                    None => invalid!(
                        concat!("{:?} is not a ", stringify!($name), ": a decimal number below ", $modulus_name,
                            ", without sign or leading zeros"),
                        s
                    ),
                }
            }

            pub fn from_u64(value: u64) -> Self {
                let mut bytes = [0u8; $bytes];
                bytes[..8].copy_from_slice(&value.to_le_bytes());
                Self(bytes)
            }

            pub fn to_le_bytes(&self) -> [u8; $bytes] {
                self.0
            }

            pub fn to_be_bytes(&self) -> [u8; $bytes] {
                reversed(self.0)
            }

            pub fn to_decimal(&self) -> String {
                BigUint::from_bytes_le(&self.0).to_str_radix(10)
            }

            pub fn is_zero(&self) -> bool {
                self.0 == [0; $bytes]
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.to_decimal())
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({})"), self.to_decimal())
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.to_decimal())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let s = String::deserialize(deserializer)?;
                Self::from_decimal(&s).map_err(D::Error::custom)
            }
        }
    };
}

field_element!(
    /// A canonical element of `Fr` (`< r`): a column value, an evaluation, a public, a challenge.
    /// The C API's `FrBytes` (pilfflonk/docs/README.md#c-api).
    FrBytes,
    FR_BYTES,
    r,
    r_le,
    "r"
);

/// An [`Fr`] is an element of `Fr` in the type a witness is computed in
/// (pilfflonk/docs/README.md#witness). It is always below `r`, as an `FrBytes` is, so the
/// conversions cannot fail: they only change the representation.
impl From<Fr> for FrBytes {
    fn from(value: Fr) -> Self {
        Self(value.to_le_bytes())
    }
}

impl From<FrBytes> for Fr {
    fn from(value: FrBytes) -> Self {
        // Below r, so it is an Fr.
        Fr::from_le_bytes(value.0).unwrap_or_default()
    }
}

field_element!(
    /// A canonical element of `Fq` (`< q`): a coordinate of a point.
    FqBytes,
    FQ_BYTES,
    q,
    q_le,
    "q"
);

/// An affine point of G1, `(x, y)`. The point at infinity is `(0, 0)`, ffiasm's affine form of it
/// and what the C API writes for it (`pilfflonk_commit_fixed`). JSON: `["x", "y"]`, in the verkey
/// and the vkey (pilfflonk/docs/formats.md#verkey).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct G1Affine {
    pub x: FqBytes,
    pub y: FqBytes,
}

impl G1Affine {
    pub const INFINITY: Self = Self { x: FqBytes::ZERO, y: FqBytes::ZERO };

    pub fn is_infinity(&self) -> bool {
        self.x.is_zero() && self.y.is_zero()
    }

    /// Whether the point is in G1: the point at infinity, or a point of the curve
    /// `y² = x³ + G1_B` and, unless the cofactor is 1, of order `r`.
    pub fn is_in_g1(&self) -> bool {
        if self.is_infinity() {
            return true;
        }
        let x = BigUint::from_bytes_le(&self.x.to_le_bytes());
        let y = BigUint::from_bytes_le(&self.y.to_le_bytes());
        let on_curve = (&y * &y) % q() == (&x * &x * &x + crate::curve::G1_B) % q();
        on_curve && (crate::curve::G1_COFACTOR_ONE || jacobian_mul(&x, &y, r()).is_none())
    }

    /// `[k]·self`, for a point of the curve (tests make points of G1 with it).
    pub fn mul(&self, k: &BigUint) -> Self {
        if self.is_infinity() {
            return Self::INFINITY;
        }
        let int = |c: &FqBytes| BigUint::from_bytes_be(&c.to_be_bytes());
        let fq = |c: &BigUint| FqBytes::from_decimal(&c.to_str_radix(10)).expect("below q");
        jacobian_mul(&int(&self.x), &int(&self.y), k).map_or(Self::INFINITY, |(x, y)| Self { x: fq(&x), y: fq(&y) })
    }

    /// `x‖y`, each coordinate big-endian: the transcript's and the proof's encoding
    /// (pilfflonk/docs/protocol.md#transcript, pilfflonk/docs/formats.md#proof).
    pub fn to_be_bytes(&self) -> [u8; G1_BYTES] {
        let mut bytes = [0u8; G1_BYTES];
        bytes[..FQ_BYTES].copy_from_slice(&self.x.to_be_bytes());
        bytes[FQ_BYTES..].copy_from_slice(&self.y.to_be_bytes());
        bytes
    }

    pub fn from_be_bytes(bytes: &[u8; G1_BYTES]) -> PilfflonkResult<Self> {
        let (x, y) = split_coordinates(bytes);
        Ok(Self { x: FqBytes::from_be_bytes(x)?, y: FqBytes::from_be_bytes(y)? })
    }

    /// `x‖y`, each coordinate little-endian: the C API's encoding (pilfflonk/docs/README.md#c-api).
    pub fn to_le_bytes(&self) -> [u8; G1_BYTES] {
        let mut bytes = [0u8; G1_BYTES];
        bytes[..FQ_BYTES].copy_from_slice(&self.x.to_le_bytes());
        bytes[FQ_BYTES..].copy_from_slice(&self.y.to_le_bytes());
        bytes
    }

    pub fn from_le_bytes(bytes: &[u8; G1_BYTES]) -> PilfflonkResult<Self> {
        let (x, y) = split_coordinates(bytes);
        Ok(Self { x: FqBytes::from_le_bytes(x)?, y: FqBytes::from_le_bytes(y)? })
    }
}

/// `[k](x, y)` for a point of `y² = x³ + b`, affine, `None` if it is the point at infinity:
/// double-and-add in Jacobian coordinates over `Fq`, infinity being `Z = 0`.
fn jacobian_mul(x: &BigUint, y: &BigUint, k: &BigUint) -> Option<(BigUint, BigUint)> {
    let q = q();
    let sub = |a: &BigUint, b: &BigUint| (a + q - b) % q;
    let mul = |a: &BigUint, b: &BigUint| a * b % q;
    let zero = BigUint::ZERO;
    let double = |(px, py, pz): (BigUint, BigUint, BigUint)| {
        if pz == zero || py == zero {
            return (zero.clone(), BigUint::from(1u32), zero.clone());
        }
        let (a, b) = (mul(&px, &px), mul(&py, &py));
        let c = mul(&b, &b);
        let d = mul(&BigUint::from(2u32), &sub(&sub(&mul(&(&px + &b), &(&px + &b)), &a), &c));
        let e = mul(&BigUint::from(3u32), &a);
        let x3 = sub(&mul(&e, &e), &mul(&BigUint::from(2u32), &d));
        let y3 = sub(&mul(&e, &sub(&d, &x3)), &mul(&BigUint::from(8u32), &c));
        let z3 = mul(&BigUint::from(2u32), &mul(&py, &pz));
        (x3, y3, z3)
    };
    let mut acc = (zero.clone(), BigUint::from(1u32), zero.clone());
    for i in (0..k.bits()).rev() {
        acc = double(acc);
        if !k.bit(i) {
            continue;
        }
        // acc + (x, y), mixed addition.
        let (px, py, pz) = acc.clone();
        if pz == zero {
            acc = (x.clone(), y.clone(), BigUint::from(1u32));
            continue;
        }
        let zz = mul(&pz, &pz);
        let h = sub(&mul(x, &zz), &px);
        let rr = sub(&mul(y, &mul(&pz, &zz)), &py);
        if h == zero {
            acc = if rr == zero {
                double((x.clone(), y.clone(), BigUint::from(1u32)))
            } else {
                (zero.clone(), BigUint::from(1u32), zero.clone())
            };
            continue;
        }
        let hh = mul(&h, &h);
        let hhh = mul(&h, &hh);
        let v = mul(&px, &hh);
        let x3 = sub(&sub(&mul(&rr, &rr), &hhh), &mul(&BigUint::from(2u32), &v));
        let y3 = sub(&mul(&rr, &sub(&v, &x3)), &mul(&py, &hhh));
        acc = (x3, y3, mul(&pz, &h));
    }
    let (ax, ay, az) = acc;
    if az == zero {
        return None;
    }
    let z_inv = az.modpow(&(q - 2u32), q);
    let z_inv2 = mul(&z_inv, &z_inv);
    Some((mul(&ax, &z_inv2), mul(&ay, &mul(&z_inv2, &z_inv))))
}

fn split_coordinates(bytes: &[u8; G1_BYTES]) -> ([u8; FQ_BYTES], [u8; FQ_BYTES]) {
    let mut x = [0u8; FQ_BYTES];
    let mut y = [0u8; FQ_BYTES];
    x.copy_from_slice(&bytes[..FQ_BYTES]);
    y.copy_from_slice(&bytes[FQ_BYTES..]);
    (x, y)
}

impl Serialize for G1Affine {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.x, &self.y).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for G1Affine {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (x, y) = <(FqBytes, FqBytes)>::deserialize(deserializer)?;
        Ok(Self { x, y })
    }
}

/// An affine point of G2, `(x, y)` with each coordinate in `Fq2 = Fq[u]/(u² + 1)` as `[c0, c1]`
/// for `c0 + c1·u`: ffiasm's and snarkjs's order. JSON: `[["x.c0", "x.c1"], ["y.c0", "y.c1"]]`
/// (the vkey's `X_2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct G2Affine {
    pub x: [FqBytes; 2],
    pub y: [FqBytes; 2],
}

impl G2Affine {
    /// `[1]₂` ([`G2_GENERATOR`]).
    pub fn generator() -> PilfflonkResult<Self> {
        let [x_c0, x_c1, y_c0, y_c1] = G2_GENERATOR;
        Ok(Self {
            x: [FqBytes::from_decimal(x_c0)?, FqBytes::from_decimal(x_c1)?],
            y: [FqBytes::from_decimal(y_c0)?, FqBytes::from_decimal(y_c1)?],
        })
    }

    /// `x.c0‖x.c1‖y.c0‖y.c1`, each coordinate little-endian: the C API's encoding, which
    /// `pilfflonk_g2_check` reads.
    pub fn to_le_bytes(&self) -> [u8; G2_BYTES] {
        let mut bytes = [0u8; G2_BYTES];
        let coordinates = [self.x[0], self.x[1], self.y[0], self.y[1]];
        for (chunk, coordinate) in bytes.as_chunks_mut::<FQ_BYTES>().0.iter_mut().zip(coordinates) {
            *chunk = coordinate.to_le_bytes();
        }
        bytes
    }

    /// `x.c0‖x.c1‖y.c0‖y.c1`, each coordinate little-endian: the C API's encoding
    /// (`pilfflonk_srs_g2`). Refuses a coordinate that is not below `q`.
    pub fn from_le_bytes(bytes: &[u8; G2_BYTES]) -> PilfflonkResult<Self> {
        let mut coordinates = [FqBytes::ZERO; 4];
        for (coordinate, le) in coordinates.iter_mut().zip(bytes.as_chunks::<FQ_BYTES>().0) {
            *coordinate = FqBytes::from_le_bytes(*le)?;
        }
        let [x_c0, x_c1, y_c0, y_c1] = coordinates;
        Ok(Self { x: [x_c0, x_c1], y: [y_c0, y_c1] })
    }
}

impl Serialize for G2Affine {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.x, &self.y).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for G2Affine {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (x, y) = <([FqBytes; 2], [FqBytes; 2])>::deserialize(deserializer)?;
        Ok(Self { x, y })
    }
}

/// The Keccak-256 digest of the vkey (pilfflonk/docs/formats.md#digest). JSON: `"0x"` and 64
/// lowercase hexadecimal digits, the 32 bytes in the order Keccak outputs them.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Digest(pub [u8; 32]);

impl Digest {
    /// `digest mod r`, what the transcript absorbs (pilfflonk/docs/protocol.md#transcript, step 1):
    /// the 32 bytes read as a big-endian integer, as the hexadecimal string spells it.
    pub fn to_fr(&self) -> FrBytes {
        let reduced = BigUint::from_bytes_be(&self.0) % r();
        // Below r, so it fits in FR_BYTES bytes.
        FrBytes(to_le_array(&reduced).unwrap_or_default())
    }

    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(66);
        s.push_str("0x");
        for byte in self.0 {
            s.push_str(&format!("{byte:02x}"));
        }
        s
    }

    pub fn from_hex(s: &str) -> PilfflonkResult<Self> {
        let digits = s.strip_prefix("0x").map(str::as_bytes).unwrap_or_default();
        let well_formed = digits.len() == 64 && digits.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        if !well_formed {
            return invalid!("{s:?} is not a digest: \"0x\" and 64 lowercase hexadecimal digits");
        }
        let mut bytes = [0u8; 32];
        for (byte, pair) in bytes.iter_mut().zip(digits.chunks(2)) {
            *byte = (hex_value(pair[0]) << 4) | hex_value(pair[1]);
        }
        Ok(Self(bytes))
    }
}

fn hex_value(digit: u8) -> u8 {
    match digit {
        b'0'..=b'9' => digit - b'0',
        _ => digit - b'a' + 10,
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest({})", self.to_hex())
    }
}

impl Serialize for Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(D::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::Fr;

    #[test]
    fn the_moduli_are_the_curves() {
        // Written out independently in hexadecimal, as pil2-stark/test/pilfflonk has them.
        assert_eq!(*r(), BigUint::parse_bytes(crate::curve::R_HEX.as_bytes(), 16).unwrap());
        assert_eq!(*q(), BigUint::parse_bytes(crate::curve::Q_HEX.as_bytes(), 16).unwrap());
    }

    #[test]
    fn a_scalar_is_below_r() {
        let r_minus_1 = (r() - 1u32).to_str_radix(10);
        assert_eq!(FrBytes::from_decimal(&r_minus_1).unwrap().to_decimal(), r_minus_1);
        assert!(FrBytes::from_decimal(R_DECIMAL).is_err());
        // Between r and q: a coordinate, not a scalar.
        let r_plus_1 = (r() + 1u32).to_str_radix(10);
        assert!(FrBytes::from_decimal(&r_plus_1).is_err());
        assert!(FqBytes::from_decimal(&r_plus_1).is_ok());
        assert!(FqBytes::from_decimal(Q_DECIMAL).is_err());

        let mut r_le = [0u8; 32];
        let digits = r().to_bytes_le();
        r_le[..digits.len()].copy_from_slice(&digits);
        assert!(FrBytes::from_le_bytes(r_le).is_err());
        assert!(FrBytes::from_be_bytes(reversed(r_le)).is_err());
        assert!(FrBytes::from_le_bytes([0xff; 32]).is_err());
    }

    /// The comparison agrees with `BigUint`'s around a modulus: in each byte, one below and one
    /// above it, and with the low half or the high half alone at its extremes.
    fn check_range<const N: usize>(modulus: &BigUint, bytes: &[u8; N]) {
        assert_eq!(BigUint::from_bytes_le(bytes), *modulus);
        let mut values = vec![*bytes, [0; N], [0xff; N]];
        for i in 0..N {
            for delta in [-1i16, 1] {
                let mut v = *bytes;
                v[i] = (i16::from(v[i]) + delta).rem_euclid(256) as u8;
                values.push(v);
            }
        }
        let mut low_only = [0u8; N];
        low_only[..N / 2].fill(0xff);
        let mut high_only = [0u8; N];
        high_only[N / 2..].copy_from_slice(&bytes[N / 2..]);
        values.extend([low_only, high_only]);
        for v in values {
            assert_eq!(is_below(&v, bytes), BigUint::from_bytes_le(&v) < *modulus, "{v:?}");
        }
    }

    #[test]
    fn the_range_check_is_the_integer_comparison() {
        check_range(r(), r_le());
        check_range(q(), q_le());
    }

    #[test]
    fn g1_is_the_curve_and_the_point_at_infinity() {
        let point =
            |x: &str, y: &str| G1Affine { x: FqBytes::from_decimal(x).unwrap(), y: FqBytes::from_decimal(y).unwrap() };
        let [gx, gy] = crate::curve::G1_GENERATOR;
        assert!(point(gx, gy).is_in_g1());
        assert!(G1Affine::INFINITY.is_in_g1());
        assert!(!point(gx, "3").is_in_g1());
        assert!(!point("0", "1").is_in_g1());
        // (0, √b) is on the curve and of order 3: in G1 only if the cofactor is 1, which it then is not.
        let b = BigUint::from(crate::curve::G1_B);
        let root = b.sqrt();
        if &root * &root == b {
            assert_eq!(point("0", &root.to_str_radix(10)).is_in_g1(), crate::curve::G1_COFACTOR_ONE);
        }
        // The generator has order r.
        let (x, y) =
            (BigUint::parse_bytes(gx.as_bytes(), 10).unwrap(), BigUint::parse_bytes(gy.as_bytes(), 10).unwrap());
        assert!(jacobian_mul(&x, &y, r()).is_none());
        assert_eq!(jacobian_mul(&x, &y, &(r() - 1u32)), Some((x.clone(), (q() - &y) % q())));
        assert_eq!(jacobian_mul(&x, &y, &BigUint::from(1u32)), Some((x.clone(), y.clone())));
        let g = point(gx, gy);
        assert!(g.mul(&BigUint::from(12345u32)).is_in_g1());
        assert_eq!(g.mul(&BigUint::from(2u32)), g.mul(&(r() + 2u32)));
    }

    #[test]
    fn an_fr_is_an_fr_bytes() {
        use proofman_fields::{Field, QuotientMap};

        let r_minus_1 = (r() - 1u32).to_str_radix(10);
        let values = [
            Fr::ZERO,
            Fr::ONE,
            Fr::NEG_ONE,
            Fr::GENERATOR,
            Fr::from_int(-2),
            Fr::W[Fr::TWO_ADICITY],
            Fr::W[Fr::TWO_ADICITY].inverse(),
        ];
        for x in values {
            let bytes = FrBytes::from(x);
            assert_eq!(bytes.to_le_bytes(), x.to_le_bytes());
            assert_eq!(Fr::from(bytes), x);
            assert_eq!(bytes.to_decimal(), x.to_string());
            // The two JSON forms are the same.
            assert_eq!(serde_json::to_string(&bytes).unwrap(), serde_json::to_string(&x).unwrap());
        }
        assert_eq!(FrBytes::from(Fr::NEG_ONE).to_decimal(), r_minus_1);
        assert_eq!(Fr::from(FrBytes::from_decimal(&r_minus_1).unwrap()), Fr::NEG_ONE);
        assert_eq!(Fr::from(FrBytes::from_u64(u64::MAX)), Fr::from_int(u64::MAX));
        assert_eq!(Fr::from(Digest([0xff; 32]).to_fr()).to_string(), Digest([0xff; 32]).to_fr().to_decimal());
    }

    #[test]
    fn only_the_canonical_decimal_spelling_is_read() {
        for s in ["", "01", "00", "+1", "-1", " 1", "1 ", "1e3", "0x1", "1.0", "١"] {
            assert!(FrBytes::from_decimal(s).is_err(), "{s:?} must be refused");
        }
        assert_eq!(FrBytes::from_decimal("0").unwrap(), FrBytes::ZERO);
        assert_eq!(FrBytes::from_decimal("258").unwrap(), FrBytes::from_u64(258));
        assert!(serde_json::from_str::<FrBytes>("258").is_err(), "a JSON number is not a scalar");
    }

    #[test]
    fn bytes_are_little_endian_in_memory_and_big_endian_in_the_proof() {
        let v = FrBytes::from_u64(0x0102);
        let mut le = [0u8; FR_BYTES];
        le[0] = 0x02;
        le[1] = 0x01;
        assert_eq!(v.to_le_bytes(), le);
        assert_eq!(v.to_be_bytes(), reversed(le));
        assert_eq!(FrBytes::from_be_bytes(v.to_be_bytes()).unwrap(), v);

        let p = G1Affine { x: FqBytes::from_u64(1), y: FqBytes::from_u64(2) };
        let be = p.to_be_bytes();
        assert_eq!((be[FQ_BYTES - 1], be[2 * FQ_BYTES - 1]), (1, 2));
        assert_eq!(G1Affine::from_be_bytes(&be).unwrap(), p);
        let le = p.to_le_bytes();
        assert_eq!((le[0], le[FQ_BYTES]), (1, 2));
        assert_eq!(G1Affine::from_le_bytes(&le).unwrap(), p);
    }

    #[test]
    fn points_are_arrays_of_decimal_strings() {
        let p = G1Affine { x: FqBytes::from_u64(1), y: FqBytes::from_u64(2) };
        assert_eq!(serde_json::to_string(&p).unwrap(), r#"["1","2"]"#);
        assert_eq!(serde_json::from_str::<G1Affine>(r#"["1","2"]"#).unwrap(), p);
        assert!(serde_json::from_str::<G1Affine>(r#"["1","2","1"]"#).is_err());
        assert!(G1Affine::INFINITY.is_infinity() && !p.is_infinity());

        let g2 = G2Affine { x: [FqBytes::from_u64(1), FqBytes::from_u64(2)], y: [FqBytes::from_u64(3), FqBytes::ZERO] };
        let json = serde_json::to_string(&g2).unwrap();
        assert_eq!(json, r#"[["1","2"],["3","0"]]"#);
        assert_eq!(serde_json::from_str::<G2Affine>(&json).unwrap(), g2);
        assert_eq!(G2Affine::from_le_bytes(&g2.to_le_bytes()).unwrap(), g2);
        let generator = G2Affine::generator().unwrap();
        assert_eq!(G2Affine::from_le_bytes(&generator.to_le_bytes()).unwrap(), generator);
        assert_eq!(generator.x[0].to_decimal(), G2_GENERATOR[0]);
    }

    #[test]
    fn the_digest_is_0x_and_64_lowercase_hex_digits() {
        let mut bytes = [0u8; 32];
        bytes[0] = 0x2b;
        bytes[31] = 0x01;
        let d = Digest(bytes);
        let hex = d.to_hex();
        assert_eq!(hex, format!("0x2b{}01", "0".repeat(60)));
        assert!(Digest::from_hex(&hex.replace("0x2b", "0x2B")).is_err());
        assert_eq!(Digest::from_hex(&hex).unwrap(), d);
        assert!(Digest::from_hex(&hex[2..]).is_err());
        assert!(Digest::from_hex(&hex[..65]).is_err());

        // digest mod r: the all-ones digest is above r.
        let big = Digest([0xff; 32]);
        let expected = (BigUint::from_bytes_be(&[0xff; 32]) % r()).to_str_radix(10);
        assert_eq!(big.to_fr().to_decimal(), expected);
        assert_eq!(d.to_fr().to_be_bytes(), bytes, "a digest below r is itself");
    }
}
