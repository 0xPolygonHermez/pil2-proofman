//! The LogUp-GKR fraction tree and walk on the GPU (pil2-stark `ml_gkr_walk.cu`).
//!
//! Same tree, transcript order and proof as [`crate::prove_fractional_sum`]: the tables live on
//! the device, the transcript stays on the host and each Gruen round is one call. Opt in with
//! `ML_GKR_GPU=1`; a library built without CUDA, or a host without a GPU, keeps the CPU walk.

use crate::error::MlError;
use crate::hypercube::Ext;
use crate::logup_gkr::{FractionalSumcheckProof, InputClaims};
use crate::par::map_range;
use crate::transcript::MlTranscript;
use proofman_fields::{Goldilocks, PrimeField64};
use std::os::raw::c_void;
use std::sync::OnceLock;

extern "C" {
    fn ml_gkr_gpu_new(in_p: *const u64, in_q: *const u64, n_in: u64, n_vars: u32) -> *mut c_void;
    fn ml_gkr_gpu_output(h: *mut c_void, out: *mut u64);
    fn ml_gkr_gpu_layer(h: *mut c_void, j: u32, point: *const u64, lambda: *const u64);
    fn ml_gkr_gpu_round(h: *mut c_void, k: u32, chal: *const u64, out: *mut u64);
    fn ml_gkr_gpu_final(h: *mut c_void, chal: *const u64, out: *mut u64);
    fn ml_gkr_gpu_free(h: *mut c_void);
}

/// Whether `ML_GKR_GPU=1` asks for the device walk.
pub fn gkr_gpu_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ML_GKR_GPU").is_ok_and(|v| v == "1"))
}

const P: u64 = 0xFFFF_FFFF_0000_0001;

fn gl(v: u64) -> Goldilocks {
    Goldilocks::new(if v >= P { v - P } else { v })
}

fn ext_from(v: &[u64]) -> Ext {
    Ext { value: [gl(v[0]), gl(v[1]), gl(v[2])] }
}

fn ext_limbs(e: &Ext) -> [u64; 3] {
    e.value.map(|x| x.as_canonical_u64())
}

/// A fraction tree held on the device; freed on drop.
pub struct GpuFractionTree {
    h: *mut c_void,
    n_vars: usize,
}

// SAFETY: the handle is only used through `&self` calls that serialize on its own stream.
unsafe impl Send for GpuFractionTree {}
unsafe impl Sync for GpuFractionTree {}

impl Drop for GpuFractionTree {
    fn drop(&mut self) {
        // SAFETY: `h` came from `ml_gkr_gpu_new` and is freed once.
        unsafe { ml_gkr_gpu_free(self.h) }
    }
}

impl GpuFractionTree {
    /// Upload the stored input prefix and build every layer on the device. `None` when no GPU
    /// path exists (CPU-only library, no device) or the tree is trivial (`n_vars = 0`).
    pub fn new(input_p: &[Goldilocks], input_q: &[Ext], n_vars: usize) -> Result<Option<Self>, MlError> {
        if input_p.len() != input_q.len() || input_p.len() > 1usize << n_vars {
            return Err(MlError::Malformed("fraction tree input exceeds 2^n_vars".into()));
        }
        if input_q.iter().any(|q| q.is_zero()) {
            return Err(MlError::Malformed("fraction tree: zero denominator in the input layer".into()));
        }
        if n_vars == 0 || input_p.is_empty() {
            return Ok(None);
        }
        let p = map_range(input_p.len(), |i| input_p[i].as_canonical_u64());
        let q = map_range(3 * input_q.len(), |i| input_q[i / 3].value[i % 3].as_canonical_u64());
        // SAFETY: `p` holds `n` limbs and `q` holds `3n`; the call copies them before returning.
        let h = unsafe { ml_gkr_gpu_new(p.as_ptr(), q.as_ptr(), input_p.len() as u64, n_vars as u32) };
        Ok((!h.is_null()).then_some(Self { h, n_vars }))
    }

    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// The output fraction `(p_out, q_out)`.
    pub fn output(&self) -> (Ext, Ext) {
        let mut out = [0u64; 6];
        // SAFETY: `out` holds the two extension elements written.
        unsafe { ml_gkr_gpu_output(self.h, out.as_mut_ptr()) };
        (ext_from(&out[0..3]), ext_from(&out[3..6]))
    }

    /// The GKR walk, message for message [`crate::prove_fractional_sum`]'s.
    pub fn prove(&self, transcript: &mut MlTranscript) -> (FractionalSumcheckProof, InputClaims) {
        let k = self.n_vars;
        let (p_out, q_out) = self.output();
        transcript.absorb_ext(&p_out);
        transcript.absorb_ext(&q_out);

        let steps = crate::logup_gkr::gkr_steps(k);
        let mut layer_round_polys = Vec::with_capacity(steps.len());
        let mut layer_claims = Vec::with_capacity(steps.len());
        let mut point: Vec<Ext> = Vec::new();
        let (mut claim_p, mut claim_q) = (p_out, q_out);

        for (j, a) in steps {
            let lambda = transcript.challenge();
            let pt: Vec<u64> = point.iter().flat_map(ext_limbs).collect();
            let lam = ext_limbs(&lambda);
            // SAFETY: `pt` holds `j` extension elements, `lam` one.
            unsafe { ml_gkr_gpu_layer(self.h, j as u32, pt.as_ptr(), lam.as_ptr()) };

            let mut rounds = Vec::with_capacity(j);
            let mut rho = Vec::with_capacity(j);
            let mut prev = [0u64; 3];
            for r in 0..j {
                let mut out = [0u64; 15];
                // SAFETY: `prev` is one extension element, `out` receives five.
                unsafe { ml_gkr_gpu_round(self.h, r as u32, prev.as_ptr(), out.as_mut_ptr()) };
                // Virtual 0/1 pairs give λ·w at every X; their eq mass is 1 − stored mass.
                let tail = lambda * (Ext::ONE - ext_from(&out[12..15]));
                let sent: Vec<Ext> = (0..4).map(|x| ext_from(&out[3 * x..3 * x + 3]) + tail).collect();
                transcript.absorb_exts(&sent);
                let ch = transcript.challenge();
                prev = ext_limbs(&ch);
                rounds.push(sent);
                rho.push(ch);
            }

            let mut out = [0u64; 24];
            // SAFETY: `prev` is one extension element, `out` receives up to eight.
            unsafe { ml_gkr_gpu_final(self.h, prev.as_ptr(), out.as_mut_ptr()) };
            let vals: Vec<Ext> = (0..2 << a).map(|t| ext_from(&out[3 * t..3 * t + 3])).collect();
            transcript.absorb_exts(&vals);
            let mus: Vec<Ext> = (0..a).map(|_| transcript.challenge()).collect();
            (claim_p, claim_q) = crate::logup_gkr::split_claims(&vals, &mus);

            point = mus.into_iter().chain(rho).collect();
            layer_round_polys.push(rounds);
            layer_claims.push(vals);
        }

        (
            FractionalSumcheckProof { p_out, q_out, layer_round_polys, layer_claims },
            InputClaims { point, p: claim_p, q: claim_q },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logup_gkr::{prove_fractional_sum, FractionTree};

    fn rnd(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state % P
    }

    // Bit-identical to the CPU walk, with and without virtual padding.
    #[test]
    fn gpu_walk_matches_cpu() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for &(n, k) in
            &[(1usize, 1usize), (2, 1), (3, 2), (5, 3), (64, 6), (100, 7), (1000, 12), (65 << 10, 17), (1 << 16, 16)]
        {
            let p: Vec<Goldilocks> = (0..n).map(|_| gl(rnd(&mut s))).collect();
            let q: Vec<Ext> = (0..n).map(|_| ext_from(&[rnd(&mut s) | 1, rnd(&mut s), rnd(&mut s)])).collect();
            let Some(gpu) = GpuFractionTree::new(&p, &q, k).unwrap() else {
                eprintln!("no GPU walk in this build; skipping");
                return;
            };
            let cpu = FractionTree::new_padded(p, q, k).unwrap();
            assert_eq!(gpu.output(), cpu.output(), "output n={n} k={k}");
            let fam = crate::MlHashFamily::Blake3;
            let (pc, cc) = prove_fractional_sum(cpu, &mut MlTranscript::new(fam));
            let (pg, cg) = gpu.prove(&mut MlTranscript::new(fam));
            assert_eq!(pc.layer_round_polys, pg.layer_round_polys, "rounds n={n} k={k}");
            assert_eq!(pc.layer_claims, pg.layer_claims, "claims n={n} k={k}");
            assert_eq!(cc, cg, "input claims n={n} k={k}");
        }
    }

    // Device build + walk timing: GKR_BENCH="k,num,den" (stored fraction num/den of 2^k).
    #[test]
    #[ignore]
    fn gpu_walk_timing() {
        let spec = std::env::var("GKR_BENCH").unwrap_or("26,106,128".into());
        let v: Vec<usize> = spec.split(',').map(|x| x.parse().unwrap()).collect();
        let (k, n) = (v[0], (v[1] << v[0]) / v[2]);
        let p: Vec<Goldilocks> = map_range(n, |i| gl((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) % P));
        let q: Vec<Ext> = map_range(n, |i| {
            let x = (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            ext_from(&[(x % P) | 1, x.rotate_left(21) % P, x.rotate_left(42) % P])
        });
        for rep in 0..3 {
            let t0 = std::time::Instant::now();
            let Some(gpu) = GpuFractionTree::new(&p, &q, k).unwrap() else { return };
            let t1 = std::time::Instant::now();
            let _ = gpu.prove(&mut MlTranscript::new(crate::MlHashFamily::Blake3));
            let t2 = std::time::Instant::now();
            eprintln!(
                "rep {rep}: k={k} n={n} new+build {:.1} ms walk {:.1} ms",
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3
            );
        }
    }
}
