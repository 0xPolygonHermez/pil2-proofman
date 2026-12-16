//! The prime fields below `2^255` kept as ffiasm keeps them: in Montgomery form, `a·2^256 mod r`,
//! in four 64-bit limbs, little-endian, always below `r` (`RawFr::Element`). `mont4_field!` writes
//! one from its modulus and generator; its constants are computed at compile time. See `Bn128` for
//! the representation and the encodings.

/// `a + b·c + carry` as (low, high) words.
#[inline(always)]
pub(crate) const fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 + (b as u128) * (c as u128) + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// `a + b + carry` as (sum, carry).
#[inline(always)]
pub(crate) const fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 + b as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// `a − b − borrow` as (difference, borrow), with `borrow` 0 or 1.
#[inline(always)]
pub(crate) const fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let (d, b1) = a.overflowing_sub(b);
    let (d, b2) = d.overflowing_sub(borrow);
    (d, (b1 | b2) as u64)
}

/// `a < b`.
#[inline(always)]
pub(crate) const fn is_below(a: &[u64; 4], b: &[u64; 4]) -> bool {
    let (_, borrow) = sbb(a[0], b[0], 0);
    let (_, borrow) = sbb(a[1], b[1], borrow);
    let (_, borrow) = sbb(a[2], b[2], borrow);
    let (_, borrow) = sbb(a[3], b[3], borrow);
    borrow == 1
}

/// `a mod m`, for `a < 2m`.
#[inline(always)]
pub(crate) const fn reduce_once(a: [u64; 4], m: &[u64; 4]) -> [u64; 4] {
    let (d0, borrow) = sbb(a[0], m[0], 0);
    let (d1, borrow) = sbb(a[1], m[1], borrow);
    let (d2, borrow) = sbb(a[2], m[2], borrow);
    let (d3, borrow) = sbb(a[3], m[3], borrow);
    if borrow == 1 {
        a
    } else {
        [d0, d1, d2, d3]
    }
}

/// `a + b mod m`. The sum is below `2m < 2^256`, so it fits in four limbs.
#[inline(always)]
pub(crate) const fn add_mod(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> [u64; 4] {
    let (s0, carry) = adc(a[0], b[0], 0);
    let (s1, carry) = adc(a[1], b[1], carry);
    let (s2, carry) = adc(a[2], b[2], carry);
    let (s3, _) = adc(a[3], b[3], carry);
    reduce_once([s0, s1, s2, s3], m)
}

/// `a − b mod m`.
#[inline(always)]
pub(crate) const fn sub_mod(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> [u64; 4] {
    let (d0, borrow) = sbb(a[0], b[0], 0);
    let (d1, borrow) = sbb(a[1], b[1], borrow);
    let (d2, borrow) = sbb(a[2], b[2], borrow);
    let (d3, borrow) = sbb(a[3], b[3], borrow);
    // On a borrow, add m back.
    let mask = 0u64.wrapping_sub(borrow);
    let (d0, carry) = adc(d0, m[0] & mask, 0);
    let (d1, carry) = adc(d1, m[1] & mask, carry);
    let (d2, carry) = adc(d2, m[2] & mask, carry);
    let (d3, _) = adc(d3, m[3] & mask, carry);
    [d0, d1, d2, d3]
}

/// `a·b·2^−256 mod m`, Montgomery multiplication (CIOS), for `a < 2^256`, `b < m` and
/// `inv = −m⁻¹ mod 2^64`.
///
/// The rounds leave `(a·b + k·m)/2^256` for some `k < 2^256`, which is below `2m < 2^256`: it fits
/// in four limbs, and one subtraction reduces it. Within the rounds, `t` may need a fifth limb.
#[inline(always)]
pub(crate) const fn mont_mul(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4], inv: u64) -> [u64; 4] {
    let mut t = [0u64; 6];
    let mut i = 0;
    while i < 4 {
        // t += a·b[i]
        let mut carry = 0;
        let mut j = 0;
        while j < 4 {
            (t[j], carry) = mac(t[j], a[j], b[i], carry);
            j += 1;
        }
        (t[4], t[5]) = adc(t[4], carry, 0);

        // t = (t + k·r) / 2^64, with k such that the division is exact.
        let k = t[0].wrapping_mul(inv);
        let (_, mut carry) = mac(t[0], k, m[0], 0);
        j = 1;
        while j < 4 {
            (t[j - 1], carry) = mac(t[j], k, m[j], carry);
            j += 1;
        }
        (t[3], carry) = adc(t[4], carry, 0);
        t[4] = t[5] + carry;
        i += 1;
    }
    reduce_once([t[0], t[1], t[2], t[3]], m)
}

/// The limbs of a decimal string of digits only, below `2^256`. A constant's: panics otherwise.
pub(crate) const fn decimal_limbs(s: &str) -> [u64; 4] {
    let digits = s.as_bytes();
    assert!(!digits.is_empty() && digits.len() <= 77, "not a 256-bit decimal");
    let mut limbs = [0u64; 4];
    let mut i = 0;
    while i < digits.len() {
        assert!(digits[i].is_ascii_digit(), "not a decimal");
        let mut carry = (digits[i] - b'0') as u64;
        let mut j = 0;
        while j < 4 {
            (limbs[j], carry) = mac(carry, limbs[j], 10, 0);
            j += 1;
        }
        assert!(carry == 0, "not below 2^256");
        i += 1;
    }
    limbs
}

/// `−m⁻¹ mod 2^64`, for an odd `m`, by Newton's iteration: each step doubles the correct bits.
pub(crate) const fn neg_inv(m0: u64) -> u64 {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg()
}

/// `2^512 mod m`, by doubling 1 512 times.
pub(crate) const fn r2(m: &[u64; 4]) -> [u64; 4] {
    let mut x = [1, 0, 0, 0];
    let mut i = 0;
    while i < 512 {
        x = add_mod(&x, &x, m);
        i += 1;
    }
    x
}

/// `a − b`, for `a ≥ b`: modulo 0, nothing is added back.
pub(crate) const fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    sub_mod(a, b, &[0; 4])
}

/// The exponent of 2 in `m − 1`, for `m > 1`.
pub(crate) const fn two_adicity(m: &[u64; 4]) -> usize {
    let m1 = sub(m, &[1, 0, 0, 0]);
    let mut i = 0;
    while m1[i] == 0 {
        i += 1;
    }
    64 * i + m1[i].trailing_zeros() as usize
}

/// `x^e` in Montgomery form, for `x` in Montgomery form and `one` that of 1.
pub(crate) const fn mont_pow(x: &[u64; 4], e: &[u64; 4], one: &[u64; 4], m: &[u64; 4], inv: u64) -> [u64; 4] {
    let mut result = *one;
    let mut i = 256;
    while i > 0 {
        i -= 1;
        result = mont_mul(&result, &result, m, inv);
        if (e[i / 64] >> (i % 64)) & 1 == 1 {
            result = mont_mul(&result, x, m, inv);
        }
    }
    result
}

/// `m >> shift`, for `shift < 256`.
pub(crate) const fn shr(m: &[u64; 4], shift: usize) -> [u64; 4] {
    let (words, bits) = (shift / 64, shift % 64);
    let mut out = [0u64; 4];
    let mut i = 0;
    while i + words < 4 {
        out[i] = m[i + words] >> bits;
        if bits > 0 && i + words + 1 < 4 {
            out[i] |= m[i + words + 1] << (64 - bits);
        }
        i += 1;
    }
    out
}

/// A prime field `$name` of modulus `r < 2^255`, the decimal `$modulus`, and generator `$generator`
/// of `F*`, whose powers `(r − 1)/2^i` are the roots `W`.
macro_rules! mont4_field {
    ($(#[$attr:meta])* $name:ident, $modulus:literal, $generator:literal) => {
        use core::cmp::Ordering;
        use core::fmt;
        use core::fmt::{Debug, Display, Formatter};
        use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

        use num_bigint::BigUint;
        use serde::de::{Error, Unexpected, Visitor};
        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        use $crate::{Field, PrimeField, QuotientMap};

        $(#[$attr])*
        #[derive(Copy, Clone, Default, PartialEq, Eq, Hash)]
        pub struct $name([u64; 4]);

        impl $name {
            /// `r`.
            const MODULUS: [u64; 4] = $crate::mont4::decimal_limbs($modulus);

            /// `r − 2`, the exponent of Fermat's inverse.
            const MODULUS_MINUS_2: [u64; 4] = $crate::mont4::sub(&Self::MODULUS, &[2, 0, 0, 0]);

            /// `−r⁻¹ mod 2^64`.
            const INV: u64 = $crate::mont4::neg_inv(Self::MODULUS[0]);

            /// `2^512 mod r`, which takes a value into Montgomery form.
            const R2: [u64; 4] = $crate::mont4::r2(&Self::MODULUS);

            /// The digits of `r`: no element has more.
            const MAX_DECIMAL_DIGITS: usize = $modulus.len();

            /// `r − 1 = 2^TWO_ADICITY · odd`.
            pub const TWO_ADICITY: usize = $crate::mont4::two_adicity(&Self::MODULUS);

            /// `W[i] = GENERATOR^((r − 1)/2^i)`, a primitive `2^i`-th root of unity. On `Bn128` the
            /// root of ffjavascript's `Fr.w[i]` and of ffiasm's FFT, which raise the smallest
            /// quadratic non-residue, 5; `Bls12381`'s `GENERATOR` is 7, as 5 is a cube there.
            pub const W: [Self; Self::TWO_ADICITY + 1] = {
                let mut w = [Self::ZERO; Self::TWO_ADICITY + 1];
                let r_minus_1 = $crate::mont4::sub(&Self::MODULUS, &[1, 0, 0, 0]);
                let exponent = $crate::mont4::shr(&r_minus_1, Self::TWO_ADICITY);
                let (m, inv) = (&Self::MODULUS, Self::INV);
                let mut i = Self::TWO_ADICITY;
                w[i] = Self($crate::mont4::mont_pow(&Self::GENERATOR.0, &exponent, &Self::ONE.0, m, inv));
                while i > 0 {
                    w[i - 1] = Self($crate::mont4::mont_mul(&w[i].0, &w[i].0, m, inv));
                    i -= 1;
                }
                w
            };

            /// The element with canonical value `limbs`, which must be below `r`.
            const fn from_canonical_limbs_unchecked(limbs: [u64; 4]) -> Self {
                Self($crate::mont4::mont_mul(&limbs, &Self::R2, &Self::MODULUS, Self::INV))
            }

            /// The element with canonical value `limbs`, if it is below `r`.
            const fn from_canonical_limbs(limbs: [u64; 4]) -> Option<Self> {
                if $crate::mont4::is_below(&limbs, &Self::MODULUS) {
                    Some(Self::from_canonical_limbs_unchecked(limbs))
                } else {
                    None
                }
            }

            /// The canonical value, in limbs.
            #[inline]
            const fn canonical_limbs(&self) -> [u64; 4] {
                $crate::mont4::mont_mul(&self.0, &[1, 0, 0, 0], &Self::MODULUS, Self::INV)
            }

            /// From its canonical 32 bytes, little-endian. `None` if the value is not below `r`.
            pub fn from_le_bytes(bytes: [u8; 32]) -> Option<Self> {
                let mut limbs = [0u64; 4];
                for (limb, word) in limbs.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    *limb = u64::from_le_bytes(*word);
                }
                Self::from_canonical_limbs(limbs)
            }

            /// The canonical value, 32 bytes little-endian.
            pub fn to_le_bytes(&self) -> [u8; 32] {
                let mut bytes = [0u8; 32];
                for (word, limb) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(self.canonical_limbs()) {
                    *word = limb.to_le_bytes();
                }
                bytes
            }

            /// From a decimal string in canonical form: digits only, no leading zero unless the number is
            /// 0, and below `r`. `None` otherwise.
            pub const fn from_decimal(s: &str) -> Option<Self> {
                let digits = s.as_bytes();
                if digits.is_empty() || digits.len() > Self::MAX_DECIMAL_DIGITS || (digits[0] == b'0' && digits.len() > 1) {
                    return None;
                }
                let mut limbs = [0u64; 4];
                let mut i = 0;
                while i < digits.len() {
                    if !digits[i].is_ascii_digit() {
                        return None;
                    }
                    // limbs = 10·limbs + digit. It cannot overflow: 77 digits are below 2^256.
                    let mut carry = (digits[i] - b'0') as u64;
                    let mut j = 0;
                    while j < 4 {
                        (limbs[j], carry) = $crate::mont4::mac(carry, limbs[j], 10, 0);
                        j += 1;
                    }
                    i += 1;
                }
                Self::from_canonical_limbs(limbs)
            }

            /// Writes the canonical value in decimal at the end of `buf`, and returns those digits.
            fn write_decimal<'a>(&self, buf: &'a mut [u8; Self::MAX_DECIMAL_DIGITS]) -> &'a str {
                const TEN_19: u64 = 10_000_000_000_000_000_000;
                let mut value = self.canonical_limbs();
                let mut start = buf.len();
                loop {
                    // (value, chunk) = (value / 10^19, value mod 10^19).
                    let mut rem = 0u64;
                    for limb in value.iter_mut().rev() {
                        let cur = (u128::from(rem) << 64) | u128::from(*limb);
                        *limb = (cur / u128::from(TEN_19)) as u64;
                        rem = (cur % u128::from(TEN_19)) as u64;
                    }
                    let last = value == [0; 4];
                    // A chunk has 19 digits, except the most significant one, which has no leading zeros.
                    for _ in 0..19 {
                        start -= 1;
                        buf[start] = b'0' + (rem % 10) as u8;
                        rem /= 10;
                        if last && rem == 0 {
                            break;
                        }
                    }
                    if last {
                        break;
                    }
                }
                // ASCII digits only.
                core::str::from_utf8(&buf[start..]).unwrap_or_default()
            }

            /// `self^exponent`, with `exponent` in 64-bit limbs, little-endian.
            pub fn exp_u256(&self, exponent: [u64; 4]) -> Self {
                // Fixed windows of 4 bits, from the most significant.
                let mut table = [Self::ONE; 16];
                let mut power = Self::ONE;
                for entry in table.iter_mut() {
                    *entry = power;
                    power *= *self;
                }
                let mut result = Self::ONE;
                for limb in exponent.iter().rev() {
                    for window in (0..16).rev() {
                        result = result.exp_power_of_2(4);
                        result *= table[((limb >> (4 * window)) & 0xf) as usize];
                    }
                }
                result
            }
        }

        impl Ord for $name {
            fn cmp(&self, other: &Self) -> Ordering {
                self.canonical_limbs().iter().rev().cmp(other.canonical_limbs().iter().rev())
            }
        }

        impl PartialOrd for $name {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        impl Display for $name {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                let mut buf = [0u8; Self::MAX_DECIMAL_DIGITS];
                f.pad_integral(true, "", self.write_decimal(&mut buf))
            }
        }

        impl Debug for $name {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                Display::fmt(self, f)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut buf = [0u8; Self::MAX_DECIMAL_DIGITS];
                serializer.serialize_str(self.write_decimal(&mut buf))
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct DecimalVisitor;

                impl Visitor<'_> for DecimalVisitor {
                    type Value = $name;

                    fn expecting(&self, f: &mut Formatter<'_>) -> fmt::Result {
                        f.write_str("a decimal string below r, without sign or leading zeros")
                    }

                    fn visit_str<E: Error>(self, s: &str) -> Result<$name, E> {
                        $name::from_decimal(s).ok_or_else(|| E::invalid_value(Unexpected::Str(s), &self))
                    }
                }

                deserializer.deserialize_str(DecimalVisitor)
            }
        }

        $crate::quotient_map_small_int!($name, u128, [u8, u16, u32, u64]);
        $crate::quotient_map_small_int!($name, i128, [i8, i16, i32, i64]);

        impl QuotientMap<u128> for $name {
            /// Every `u128` is below `r`, and so canonical.
            #[inline]
            fn from_int(int: u128) -> Self {
                Self::from_canonical_limbs_unchecked([int as u64, (int >> 64) as u64, 0, 0])
            }

            #[inline]
            fn from_canonical_checked(int: u128) -> Option<Self> {
                Some(Self::from_int(int))
            }

            #[inline(always)]
            unsafe fn from_canonical_unchecked(int: u128) -> Self {
                Self::from_int(int)
            }
        }

        impl QuotientMap<i128> for $name {
            /// A negative `x` is `r − |x|`. Every `i128` is within `(r − 1)/2` of 0, and so canonical.
            #[inline]
            fn from_int(int: i128) -> Self {
                let magnitude = Self::from_int(int.unsigned_abs());
                if int < 0 {
                    -magnitude
                } else {
                    magnitude
                }
            }

            #[inline]
            fn from_canonical_checked(int: i128) -> Option<Self> {
                Some(Self::from_int(int))
            }

            #[inline(always)]
            unsafe fn from_canonical_unchecked(int: i128) -> Self {
                Self::from_int(int)
            }
        }

        impl Field for $name {
            const ZERO: Self = Self([0; 4]);
            const ONE: Self = Self::from_canonical_limbs_unchecked([1, 0, 0, 0]);
            const TWO: Self = Self::from_canonical_limbs_unchecked([2, 0, 0, 0]);
            const NEG_ONE: Self = Self::from_canonical_limbs_unchecked([
                Self::MODULUS[0] - 1,
                Self::MODULUS[1],
                Self::MODULUS[2],
                Self::MODULUS[3],
            ]);
            /// The generator of `F*` the roots `W` are powers of: pilfflonk's `ROOT_GENERATOR`.
            const GENERATOR: Self = Self::from_canonical_limbs_unchecked([$generator, 0, 0, 0]);

            /// By Fermat: `self^(r − 2)`.
            fn try_inverse(&self) -> Option<Self> {
                if self.is_zero() {
                    return None;
                }
                Some(self.exp_u256(Self::MODULUS_MINUS_2))
            }
        }

        impl PrimeField for $name {
            fn as_canonical_biguint(&self) -> BigUint {
                BigUint::from_bytes_le(&self.to_le_bytes())
            }
        }

        impl Add for $name {
            type Output = Self;

            #[inline]
            fn add(self, rhs: Self) -> Self {
                Self($crate::mont4::add_mod(&self.0, &rhs.0, &Self::MODULUS))
            }
        }

        impl AddAssign for $name {
            #[inline]
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl Sub for $name {
            type Output = Self;

            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Self($crate::mont4::sub_mod(&self.0, &rhs.0, &Self::MODULUS))
            }
        }

        impl SubAssign for $name {
            #[inline]
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }

        impl Neg for $name {
            type Output = Self;

            #[inline]
            fn neg(self) -> Self::Output {
                Self($crate::mont4::sub_mod(&[0; 4], &self.0, &Self::MODULUS))
            }
        }

        impl Mul for $name {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: Self) -> Self {
                Self($crate::mont4::mont_mul(&self.0, &rhs.0, &Self::MODULUS, Self::INV))
            }
        }

        impl MulAssign for $name {
            #[inline]
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }

        impl Div for $name {
            type Output = Self;

            /// Panics if `rhs` is 0, as `Field::inverse`.
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn div(self, rhs: Self) -> Self {
                self * rhs.inverse()
            }
        }

        impl DivAssign for $name {
            /// Panics if `rhs` is 0, as `Field::inverse`.
            fn div_assign(&mut self, rhs: Self) {
                *self = *self / rhs;
            }
        }
    };
}

pub(crate) use mont4_field;

/// The tests of a `mont4_field!` field against `num-bigint`, in its test module: `$r_decimal` is
/// its modulus.
#[cfg(test)]
macro_rules! mont4_tests {
    ($name:ident, $r_decimal:expr, $generator:expr) => {
        extern crate std;

        use alloc::format;
        use alloc::string::ToString;
        use alloc::vec::Vec;
        use core::hint::black_box;
        use std::time::Instant;

        use rand::Rng;

        use super::*;

        fn big(decimal: &str) -> BigUint {
            BigUint::parse_bytes(decimal.as_bytes(), 10).unwrap()
        }

        fn r() -> BigUint {
            big($r_decimal)
        }

        fn from_limbs(limbs: [u64; 4]) -> BigUint {
            let mut bytes = [0u8; 32];
            for (chunk, limb) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(limbs) {
                *chunk = limb.to_le_bytes();
            }
            BigUint::from_bytes_le(&bytes)
        }

        fn to_limbs(value: &BigUint) -> [u64; 4] {
            assert!(value.bits() <= 256);
            let mut limbs = [0u64; 4];
            for (limb, digit) in limbs.iter_mut().zip(value.to_u64_digits()) {
                *limb = digit;
            }
            limbs
        }

        /// The value of an element. `bytes_are_canonical_little_endian` checks the bytes against
        /// `num-bigint`.
        fn value(x: $name) -> BigUint {
            BigUint::from_bytes_le(&x.to_le_bytes())
        }

        /// The element of a value below `r`.
        fn element(v: &BigUint) -> $name {
            let mut bytes = [0u8; 32];
            let digits = v.to_bytes_le();
            bytes[..digits.len()].copy_from_slice(&digits);
            $name::from_le_bytes(bytes).unwrap()
        }

        /// The edge values (0, 1, r − 1, (r ± 1)/2, around the limb boundaries) and then `n` random
        /// values below `r`.
        fn samples<R: Rng>(rng: &mut R, n: usize) -> Vec<BigUint> {
            let r = r();
            let mut values: Vec<BigUint> = [0u32, 1, 2, 3, 5].into_iter().map(BigUint::from).collect();
            values.extend([&r - 1u32, &r - 2u32, (&r - 1u32) >> 1, (&r + 1u32) >> 1]);
            for bits in [64, 128, 192, r.bits() - 1] {
                let power = BigUint::from(1u32) << bits;
                values.extend([&power - 1u32, power]);
            }
            let edges = values.len();
            while values.len() < edges + n {
                let mut bytes = [0u8; 32];
                for chunk in bytes.as_chunks_mut::<8>().0 {
                    *chunk = rng.next_u64().to_le_bytes();
                }
                bytes[31] &= 0x7f;
                let v = BigUint::from_bytes_le(&bytes);
                if v < r {
                    values.push(v);
                }
            }
            values
        }

        const N_EDGES: usize = 17;

        #[test]
        fn the_constants_are_the_fields() {
            let r = r();
            assert_eq!(from_limbs($name::MODULUS), r);
            assert_eq!(from_limbs($name::MODULUS_MINUS_2), &r - 2u32);
            assert_eq!((BigUint::from($name::INV) * &r + 1u32) % (BigUint::from(1u32) << 64), BigUint::from(0u32));
            assert_eq!(from_limbs($name::R2), (BigUint::from(1u32) << 512) % &r);
            assert_eq!($name::MAX_DECIMAL_DIGITS, $r_decimal.len());
            // The Montgomery form is ffiasm's: 1 is 2^256 mod r.
            assert_eq!(from_limbs($name::ONE.0), (BigUint::from(1u32) << 256) % &r);

            assert_eq!(value($name::ZERO), BigUint::from(0u32));
            assert_eq!(value($name::ONE), BigUint::from(1u32));
            assert_eq!(value($name::TWO), BigUint::from(2u32));
            assert_eq!(value($name::NEG_ONE), &r - 1u32);
            assert_eq!(value($name::GENERATOR), BigUint::from($generator as u32));
            assert_eq!($name::default(), $name::ZERO);
            assert_eq!($name::ONE + $name::NEG_ONE, $name::ZERO);
            assert_eq!($name::ONE + $name::ONE, $name::TWO);
            assert!($name::ZERO.is_zero() && $name::ONE.is_one() && !$name::NEG_ONE.is_one());
            assert_eq!($name::ONE.as_canonical_biguint(), BigUint::from(1u32));
        }

        #[test]
        fn arithmetic_matches_num_bigint() {
            let r = r();
            let zero = BigUint::from(0u32);
            let mut rng = rand::rng();
            let values = samples(&mut rng, 1000);
            let elements: Vec<$name> = values.iter().map(element).collect();

            let check_pair = |(a, x): (&BigUint, $name), (b, y): (&BigUint, $name)| {
                assert_eq!(value(x + y), (a + b) % &r, "{a} + {b}");
                assert_eq!(value(x - y), (a + &r - b) % &r, "{a} - {b}");
                assert_eq!(value(x * y), a * b % &r, "{a} · {b}");
                assert_eq!(x.cmp(&y), a.cmp(b), "{a} <=> {b}");
                let (mut sum, mut difference, mut product) = (x, x, x);
                sum += y;
                difference -= y;
                product *= y;
                assert_eq!((sum, difference, product), (x + y, x - y, x * y));
                if *b != zero {
                    let quotient = x / y;
                    assert_eq!(value(quotient), a * b.modpow(&(&r - 2u32), &r) % &r, "{a} / {b}");
                    assert_eq!(quotient * y, x);
                    let mut q = x;
                    q /= y;
                    assert_eq!(q, quotient);
                }
            };

            // Every pair of edge values, and then consecutive random values.
            for i in 0..N_EDGES {
                for j in 0..N_EDGES {
                    check_pair((&values[i], elements[i]), (&values[j], elements[j]));
                }
            }
            for i in N_EDGES..values.len() - 1 {
                check_pair((&values[i], elements[i]), (&values[i + 1], elements[i + 1]));
            }

            for (a, &x) in values.iter().zip(&elements) {
                assert_eq!(value(-x), (&r - a) % &r, "−{a}");
                assert_eq!(value(x.square()), a * a % &r, "{a}^2");
                assert_eq!(value(x.double()), (a << 1u32) % &r, "2·{a}");
                match x.try_inverse() {
                    None => assert_eq!(*a, zero),
                    Some(inverse) => {
                        assert_eq!(value(inverse), a.modpow(&(&r - 2u32), &r), "1/{a}");
                        assert_eq!(x * inverse, $name::ONE);
                        assert_eq!(x.inverse(), inverse);
                    }
                }
                let e = rng.next_u64();
                assert_eq!(value(x.exp_u64(e)), a.modpow(&BigUint::from(e), &r), "{a}^{e}");
                let e = [rng.next_u64(), rng.next_u64(), rng.next_u64(), rng.next_u64()];
                assert_eq!(value(x.exp_u256(e)), a.modpow(&from_limbs(e), &r), "{a}^{}", from_limbs(e));
            }
            assert_eq!($name::GENERATOR.exp_u256([0; 4]), $name::ONE);
            assert_eq!($name::ZERO.exp_u256([0; 4]), $name::ONE, "0^0 = 1, as exp_u64");
            assert_eq!($name::ZERO.exp_u64(0), $name::ONE);
        }

        #[test]
        #[should_panic(expected = "Tried to invert zero")]
        fn dividing_by_zero_panics() {
            let _ = $name::ONE / $name::ZERO;
        }

        #[test]
        fn integers_map_to_their_residues() {
            let r = r();
            let signed = |v: i128| {
                if v < 0 {
                    &r - BigUint::from(v.unsigned_abs())
                } else {
                    BigUint::from(v.unsigned_abs())
                }
            };
            let mut rng = rand::rng();
            let mut unsigned: Vec<u128> = [0, 1, 2, u128::from(u64::MAX), u128::from(u64::MAX) + 1, u128::MAX].into();
            unsigned.extend((0..1000).map(|_| (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64())));
            for u in unsigned {
                assert_eq!(value($name::from_int(u)), BigUint::from(u), "{u}");
                assert_eq!(value($name::from_int(u as u64)), BigUint::from(u as u64));
                assert_eq!(value($name::from_int(u as usize)), BigUint::from(u as usize));
                assert_eq!(value($name::from_int(u as u32)), BigUint::from(u as u32));
                assert_eq!(value($name::from_int(u as u16)), BigUint::from(u as u16));
                assert_eq!(value($name::from_int(u as u8)), BigUint::from(u as u8));
                assert_eq!($name::from_canonical_checked(u), Some($name::from_int(u)));
                assert_eq!(unsafe { $name::from_canonical_unchecked(u) }, $name::from_int(u));

                // The same bits as signed integers: a negative x is r − |x|.
                let i = u as i128;
                assert_eq!(value($name::from_int(i)), signed(i), "{i}");
                assert_eq!(value($name::from_int(i as i64)), signed(i128::from(i as i64)));
                assert_eq!(value($name::from_int(i as isize)), signed(i as isize as i128));
                assert_eq!(value($name::from_int(i as i32)), signed(i128::from(i as i32)));
                assert_eq!(value($name::from_int(i as i16)), signed(i128::from(i as i16)));
                assert_eq!(value($name::from_int(i as i8)), signed(i128::from(i as i8)));
                assert_eq!($name::from_canonical_checked(i), Some($name::from_int(i)));
                assert_eq!($name::from_canonical_checked(i as i64), Some($name::from_int(i as i64)));
                assert_eq!(unsafe { $name::from_canonical_unchecked(i) }, $name::from_int(i));
                assert_eq!($name::from_int(i) + $name::from_int(i.wrapping_neg()), $name::ZERO);
            }
            assert_eq!($name::from_int(-1), $name::NEG_ONE);
            assert_eq!($name::from_int(-($generator as i8)), -$name::GENERATOR);
            assert_eq!(value($name::from_int(i128::MIN)), &r - (BigUint::from(1u32) << 127));
            assert_eq!(value($name::from_int(i64::MIN)), &r - (BigUint::from(1u32) << 63));
            assert_eq!($name::from_int(true as u8), $name::from_bool(true));
        }

        #[test]
        fn bytes_are_canonical_little_endian() {
            let r = r();
            let bytes_of = |v: &BigUint| {
                let mut bytes = [0u8; 32];
                let digits = v.to_bytes_le();
                bytes[..digits.len()].copy_from_slice(&digits);
                bytes
            };
            let mut rng = rand::rng();
            for v in samples(&mut rng, 1000) {
                let bytes = bytes_of(&v);
                let x = $name::from_le_bytes(bytes).unwrap();
                assert_eq!(x.to_le_bytes(), bytes);
                assert_eq!(x.as_canonical_biguint(), v);
                assert_eq!(
                    x,
                    $name::from_decimal(&v.to_str_radix(10)).unwrap(),
                    "the bytes and the digits of {v} agree"
                );
            }

            let mut le = [0u8; 32];
            (le[0], le[1]) = (0x02, 0x01);
            assert_eq!($name::from_int(0x0102u32).to_le_bytes(), le);
            assert_eq!($name::from_le_bytes([0; 32]), Some($name::ZERO));
            assert_eq!($name::from_le_bytes(bytes_of(&(&r - 1u32))), Some($name::NEG_ONE));
            for refused in [r.clone(), &r + 1u32, BigUint::from(1u32) << r.bits(), (BigUint::from(1u32) << 256) - 1u32]
            {
                assert_eq!($name::from_le_bytes(bytes_of(&refused)), None, "{refused} is not below r");
            }
            assert_eq!($name::from_le_bytes([0xff; 32]), None, "2^256 − 1 is refused");
        }

        #[test]
        fn decimals_are_canonical() {
            let r = r();
            for s in ["", "01", "00", "+1", "-1", " 1", "1 ", "1e3", "0x1", "1.0", "١", $r_decimal] {
                assert_eq!($name::from_decimal(s), None, "{s:?} must be refused");
            }
            let above_r = [&r + 1u32, (BigUint::from(1u32) << 256) - 1u32, BigUint::from(10u32).pow(77)];
            for v in above_r {
                assert_eq!($name::from_decimal(&v.to_str_radix(10)), None, "{v} is not below r");
            }
            assert_eq!($name::from_decimal("0"), Some($name::ZERO));
            assert_eq!($name::from_decimal("258"), Some($name::from_int(258u32)));
            assert_eq!($name::from_decimal(&(&r - 1u32).to_str_radix(10)), Some($name::NEG_ONE));

            let mut rng = rand::rng();
            for v in samples(&mut rng, 1000) {
                let x = element(&v);
                let decimal = v.to_str_radix(10);
                assert_eq!(x.to_string(), decimal);
                assert_eq!(format!("{x:?}"), decimal);
                assert_eq!($name::from_decimal(&decimal), Some(x));
            }
            // Formatted as an integer.
            assert_eq!(
                format!("{:>5}|{:<5}|{:05}", $name::from_int(42), $name::from_int(42), $name::from_int(42)),
                "   42|42   |00042"
            );
            assert_eq!($name::ZERO.to_string(), "0");
            assert_eq!($name::from_int(10_000_000_000_000_000_000u128).to_string(), "10000000000000000000");
        }

        #[test]
        fn serde_is_a_canonical_decimal_string() {
            let mut rng = rand::rng();
            let values = samples(&mut rng, 1000);
            let elements: Vec<$name> = values.iter().map(element).collect();
            for (v, x) in values.iter().zip(&elements) {
                let json = serde_json::to_string(x).unwrap();
                assert_eq!(json, format!("\"{v}\""));
                assert_eq!(serde_json::from_str::<$name>(&json).unwrap(), *x);
            }
            let json = serde_json::to_string(&elements).unwrap();
            assert_eq!(serde_json::from_str::<Vec<$name>>(&json).unwrap(), elements);

            assert!(serde_json::from_str::<$name>("5").is_err(), "a JSON number is not a $name");
            assert!(serde_json::from_str::<$name>("\"05\"").is_err());
            assert!(serde_json::from_str::<$name>(&format!("\"{}\"", $r_decimal)).is_err());
            assert!(serde_json::from_str::<$name>("\"-1\"").is_err());
        }

        #[test]
        fn order_is_the_canonical_values() {
            let mut rng = rand::rng();
            let values = samples(&mut rng, 200);
            let mut elements: Vec<$name> = values.iter().map(element).collect();
            elements.sort();
            let mut sorted = values;
            sorted.sort();
            assert_eq!(elements.iter().map(|&x| value(x)).collect::<Vec<_>>(), sorted);
            assert!($name::ZERO < $name::ONE && $name::ONE < $name::TWO && $name::TWO < $name::NEG_ONE);
        }

        #[test]
        fn the_roots_of_unity_are_g_to_the_r_minus_1_over_2_to_the_i() {
            let r = r();
            let r_minus_1 = &r - 1u32;
            assert_eq!(r_minus_1.trailing_zeros(), Some($name::TWO_ADICITY as u64));
            let g = BigUint::from($generator as u32);
            for (i, &w) in $name::W.iter().enumerate() {
                let exponent = &r_minus_1 >> i;
                assert_eq!(value(w), g.modpow(&exponent, &r), "W[{i}] = g^((r − 1)/2^{i})");
                assert_eq!(w, $name::GENERATOR.exp_u256(to_limbs(&exponent)));
                // Of order exactly 2^i.
                assert_eq!(w.exp_power_of_2(i), $name::ONE, "W[{i}]^(2^{i}) = 1");
                if i > 0 {
                    assert_eq!(w.exp_power_of_2(i - 1), $name::NEG_ONE, "W[{i}]^(2^{}) = −1", i - 1);
                    assert_eq!(w.square(), $name::W[i - 1]);
                }
            }
            // The generator is not a square (Euler's criterion): g^((r − 1)/2) = r − 1.
            assert_eq!($name::GENERATOR.exp_u256(to_limbs(&(&r_minus_1 >> 1u32))), $name::NEG_ONE);
        }

        /// A rough measure of throughput, in a dependent chain. In release:
        /// `cargo test --release -p proofman-fields -- --ignored --nocapture timing`.
        #[test]
        #[ignore = "timing"]
        fn timing() {
            let mut rng = rand::rng();
            let values = samples(&mut rng, 2);
            let (x0, y) = (element(&values[N_EDGES]), element(&values[N_EDGES + 1]));

            const MULS: u32 = 1 << 22;
            let start = Instant::now();
            let mut x = x0;
            for _ in 0..MULS {
                x = black_box(x) * y;
            }
            let mul_ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(MULS);
            black_box(x);

            const INVERSES: u32 = 1 << 12;
            let start = Instant::now();
            let mut x = x0;
            for _ in 0..INVERSES {
                // Never 0: x and y are random, and so not 0.
                x = black_box(x).inverse() * y;
            }
            let inverse_ns = start.elapsed().as_secs_f64() * 1e9 / f64::from(INVERSES);
            black_box(x);

            std::println!(
                "{}: mul {mul_ns:.1} ns ({:.1} M/s), inverse {:.2} µs ({:.0} k/s)",
                stringify!($name),
                1e3 / mul_ns,
                inverse_ns / 1e3,
                1e6 / inverse_ns
            );
        }
    };
}

#[cfg(test)]
pub(crate) use mont4_tests;
