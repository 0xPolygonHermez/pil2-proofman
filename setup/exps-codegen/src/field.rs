//! Exact Goldilocks (p = 2^64 - 2^32 + 1) and cubic-extension arithmetic
//! (Fp[x]/(x^3 - x - 1)), bit-identical to the device helpers in
//! `gen_common.cuh`. Used for constant folding and for the host-side
//! equivalence check of the optimized IR. [`Field`] selects it or the scalar
//! field of a pairing curve (the pilfflonk target, `pilfflonk.rs`).

use num_bigint::BigUint;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub const P: u64 = 0xFFFF_FFFF_0000_0001;

/// The field an IR computes in. For Goldilocks `Operand::Num(v)` is the value; for a curve's scalar
/// field it is a handle into the IR's [`FrNumbers`], whose 0 and 1 are the values 0 and 1.
#[derive(Clone, Debug, Default)]
pub enum Field {
    #[default]
    Goldilocks,
    Fr(Arc<FrNumbers>),
}

impl Field {
    /// Dimension of a challenge (and so of its powers).
    pub fn ext_dim(&self) -> u64 {
        match self {
            Field::Goldilocks => 3,
            Field::Fr(_) => 1,
        }
    }

    /// `x op y` of two numbers, as a number of this field.
    pub fn fold(&self, op: &str, x: u64, y: u64) -> u64 {
        match self {
            Field::Goldilocks => match op {
                "add" => add(x, y),
                "sub" => sub(x, y),
                _ => mul(x, y),
            },
            Field::Fr(t) => {
                let (a, b) = (t.value(x), t.value(y));
                t.intern(t.curve.apply(op, &a, &b))
            }
        }
    }
}

/// A pairing curve pilfflonk can be built for, known by its scalar modulus r: the prime of a
/// pilfflonk `.bin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    Bn254,
    Bls12_381,
}

impl Curve {
    pub const ALL: [Curve; 2] = [Curve::Bn254, Curve::Bls12_381];

    /// The scalar modulus r.
    pub fn r(self) -> &'static BigUint {
        static BN254: OnceLock<BigUint> = OnceLock::new();
        static BLS12_381: OnceLock<BigUint> = OnceLock::new();
        let (cell, hex): (_, &[u8]) = match self {
            Curve::Bn254 => (&BN254, b"30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001"),
            Curve::Bls12_381 => (&BLS12_381, b"73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001"),
        };
        cell.get_or_init(|| BigUint::parse_bytes(hex, 16).unwrap())
    }

    /// The curve whose scalar modulus is `r`.
    pub fn from_r(r: &BigUint) -> Option<Curve> {
        Curve::ALL.into_iter().find(|c| c.r() == r)
    }

    /// The nvcc defines that build pilfflonk's device headers for this curve (pil2-stark/Makefile).
    pub fn nvcc_defines(self) -> &'static [&'static str] {
        match self {
            Curve::Bn254 => &["-DFEATURE_BN254", "-DPILFFLONK_CURVE_BN254"],
            Curve::Bls12_381 => &["-DPILFFLONK_CURVE_BLS12_381"],
        }
    }

    /// `a op b` mod r, for a, b < r.
    pub fn apply(self, op: &str, a: &BigUint, b: &BigUint) -> BigUint {
        let r = self.r();
        match op {
            "add" => (a + b) % r,
            "sub" => (a + r - b) % r,
            "mul" => (a * b) % r,
            other => panic!("unexpected op {other}"),
        }
    }
}

/// The interned numbers of an IR over `curve`'s scalar field (canonical, < r).
#[derive(Debug)]
pub struct FrNumbers {
    pub curve: Curve,
    inner: Mutex<(Vec<BigUint>, HashMap<BigUint, u64>)>,
}

impl FrNumbers {
    pub fn new(curve: Curve) -> Arc<Self> {
        let t = Arc::new(FrNumbers { curve, inner: Mutex::new((Vec::new(), HashMap::new())) });
        t.intern(BigUint::from(0u32));
        t.intern(BigUint::from(1u32));
        t
    }
    pub fn intern(&self, v: BigUint) -> u64 {
        let v = v % self.curve.r();
        let mut g = self.inner.lock().unwrap();
        if let Some(&h) = g.1.get(&v) {
            return h;
        }
        let h = g.0.len() as u64;
        g.0.push(v.clone());
        g.1.insert(v, h);
        h
    }
    pub fn value(&self, h: u64) -> BigUint {
        self.inner.lock().unwrap().0[h as usize].clone()
    }
}

#[inline]
pub fn add(a: u64, b: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    let s = if c { s.wrapping_sub(P) } else { s };
    if s >= P {
        s - P
    } else {
        s
    }
}

#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        a.wrapping_sub(b).wrapping_add(P)
    }
}

#[inline]
pub fn mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

/// One Fp3 element `a + b x + c x^2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct F3 {
    pub a: u64,
    pub b: u64,
    pub c: u64,
}

impl F3 {
    pub const fn base(a: u64) -> F3 {
        F3 { a, b: 0, c: 0 }
    }
}

/// Same Karatsuba arrangement as `cg_mul33` (the result is the exact field
/// product, so the arrangement only matters for reading the two side by side).
pub fn mul33(x: F3, y: F3) -> F3 {
    let aa = mul(add(x.a, x.b), add(y.a, y.b));
    let bb = mul(add(x.a, x.c), add(y.a, y.c));
    let cc = mul(add(x.b, x.c), add(y.b, y.c));
    let d = mul(x.a, y.a);
    let e = mul(x.b, y.b);
    let f = mul(x.c, y.c);
    let g = sub(d, e);
    F3 { a: sub(add(cc, g), f), b: sub(sub(sub(add(aa, cc), e), e), d), c: sub(bb, g) }
}

pub fn mul31(x: F3, s: u64) -> F3 {
    F3 { a: mul(x.a, s), b: mul(x.b, s), c: mul(x.c, s) }
}

pub fn add33(x: F3, y: F3) -> F3 {
    F3 { a: add(x.a, y.a), b: add(x.b, y.b), c: add(x.c, y.c) }
}

pub fn sub33(x: F3, y: F3) -> F3 {
    F3 { a: sub(x.a, y.a), b: sub(x.b, y.b), c: sub(x.c, y.c) }
}

/// Generic op on values of any dim pair (1 or 3), mirroring the `cg_*` helpers.
pub fn apply(op: &str, x: F3, xd: u64, y: F3, yd: u64) -> F3 {
    match (op, xd, yd) {
        ("add", _, _) => add33(x, y),
        ("sub", _, _) => sub33(x, y),
        ("mul", 1, 1) => F3::base(mul(x.a, y.a)),
        ("mul", 3, 1) => mul31(x, y.a),
        ("mul", 1, 3) => mul31(y, x.a),
        ("mul", _, _) => mul33(x, y),
        _ => panic!("unexpected op {op}"),
    }
}

/// x^n by square-and-multiply.
pub fn pow3(x: F3, n: u64) -> F3 {
    let mut r = F3::base(1);
    let mut b = x;
    let mut n = n;
    while n > 0 {
        if n & 1 == 1 {
            r = mul33(r, b);
        }
        b = mul33(b, b);
        n >>= 1;
    }
    r
}

/// Tiny deterministic PRNG (splitmix64) for the equivalence check.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn field(&mut self) -> u64 {
        self.next() % P
    }
    pub fn f3(&mut self, dim: u64) -> F3 {
        if dim == 1 {
            F3::base(self.field())
        } else {
            F3 { a: self.field(), b: self.field(), c: self.field() }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul33_matches_schoolbook_reduction() {
        let mut r = Rng(7);
        for _ in 0..1000 {
            let x = r.f3(3);
            let y = r.f3(3);
            // schoolbook with x^3 = x + 1, x^4 = x^2 + x
            let c0 = mul(x.a, y.a);
            let c1 = add(mul(x.a, y.b), mul(x.b, y.a));
            let c2 = add(add(mul(x.a, y.c), mul(x.b, y.b)), mul(x.c, y.a));
            let c3 = add(mul(x.b, y.c), mul(x.c, y.b));
            let c4 = mul(x.c, y.c);
            let want = F3 { a: add(c0, c3), b: add(add(c1, c3), c4), c: add(c2, c4) };
            assert_eq!(mul33(x, y), want);
        }
    }

    #[test]
    fn add_sub_roundtrip() {
        let mut r = Rng(3);
        for _ in 0..1000 {
            let a = r.field();
            let b = r.field();
            assert_eq!(sub(add(a, b), b), a);
            assert_eq!(add(sub(a, b), b), a);
        }
        assert_eq!(add(P - 1, 1), 0);
        assert_eq!(sub(0, 1), P - 1);
    }
}
