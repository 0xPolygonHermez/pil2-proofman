//! Safe wrappers over the pilfflonk C API: every fallible call returns a `Result`.

use std::ffi::{CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::{c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

include!("../bindings_pilfflonk.rs");

// The C struct's layout (pilfflonk_wrap_exec.hpp).
const _: () = assert!(std::mem::size_of::<pilfflonk_wrap_block>() == 512);

/// The pairing curve the C++ library is built for (`PILFFLONK_CURVE` of pil2-stark/Makefile).
#[cfg(feature = "bn254")]
pub const PILFFLONK_CURVE: &str = "bn254";
#[cfg(not(feature = "bn254"))]
pub const PILFFLONK_CURVE: &str = "bls12_381";

/// Size of a scalar of the curve's `Fr` at the C API: a canonical (< r) little-endian integer
/// (`FR_BYTES` of pilfflonk_curve.hpp).
pub const PILFFLONK_FR_BYTES: usize = 32;

/// Size of a coordinate, an element of the curve's base field `Fq`, at the C API: a canonical
/// (< q) little-endian integer (`FQ_BYTES` of pilfflonk_curve.hpp).
#[cfg(feature = "bn254")]
pub const PILFFLONK_FQ_BYTES: usize = 32;
#[cfg(not(feature = "bn254"))]
pub const PILFFLONK_FQ_BYTES: usize = 48;

/// Size of a G1 point at the C API: affine `x‖y`, each coordinate [`PILFFLONK_FQ_BYTES`].
pub const PILFFLONK_G1_BYTES: usize = 2 * PILFFLONK_FQ_BYTES;

/// Size of a G2 point at the C API: affine `x‖y`, each coordinate an `Fq2` element `c0 + c1·u`
/// written `c0‖c1`, and each of the four `Fq` values [`PILFFLONK_FQ_BYTES`]: `x.c0‖x.c1‖y.c0‖y.c1`.
pub const PILFFLONK_G2_BYTES: usize = 4 * PILFFLONK_FQ_BYTES;

/// The status code of a failed pilfflonk call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilFflonkErrorKind {
    InvalidArgument,
    NonCanonical,
    Internal,
    InvalidPoint,
    /// A file cannot be opened, read or written.
    Io,
    /// A file is not in the format expected.
    Format,
    /// The witness does not satisfy the AIR's constraints: its constraint polynomial `Q` is not of
    /// its degree (pilfflonk/docs/protocol.md#proof-sequence).
    Unsatisfied,
    /// A status these bindings do not know: they are out of sync with `pilfflonk_api.hpp`.
    Unknown(i32),
}

/// A failed pilfflonk call: its status and the library's description of the failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PilFflonkError {
    pub kind: PilFflonkErrorKind,
    pub message: String,
}

impl fmt::Display for PilFflonkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({:?})", self.message, self.kind)
    }
}

impl std::error::Error for PilFflonkError {}

/// The failure of the pilfflonk call just made on this thread, with the library's description.
fn last_error(kind: PilFflonkErrorKind) -> PilFflonkError {
    // SAFETY: the C side returns a NUL-terminated string, never NULL, that the next pilfflonk call
    // on this thread overwrites; it is copied before that can happen.
    let message = unsafe { CStr::from_ptr(pilfflonk_last_error()) }.to_string_lossy().into_owned();
    PilFflonkError { kind, message }
}

/// The kind of a failure status; `None` for `PILFFLONK_OK`.
fn error_kind(status: c_int) -> Option<PilFflonkErrorKind> {
    Some(match status {
        PILFFLONK_OK => return None,
        PILFFLONK_ERR_INVALID_ARGUMENT => PilFflonkErrorKind::InvalidArgument,
        PILFFLONK_ERR_NON_CANONICAL => PilFflonkErrorKind::NonCanonical,
        PILFFLONK_ERR_INTERNAL => PilFflonkErrorKind::Internal,
        PILFFLONK_ERR_INVALID_POINT => PilFflonkErrorKind::InvalidPoint,
        PILFFLONK_ERR_IO => PilFflonkErrorKind::Io,
        PILFFLONK_ERR_FORMAT => PilFflonkErrorKind::Format,
        PILFFLONK_ERR_UNSATISFIED => PilFflonkErrorKind::Unsatisfied,
        other => PilFflonkErrorKind::Unknown(other),
    })
}

/// Maps the status of the pilfflonk call just made on this thread to a `Result`.
fn check_status(status: c_int) -> Result<(), PilFflonkError> {
    error_kind(status).map_or(Ok(()), |kind| Err(last_error(kind)))
}

/// The failure of the pilfflonk call just made on this thread, which returned NULL: its status
/// comes from `pilfflonk_last_status`.
fn last_failure() -> PilFflonkError {
    // SAFETY: no arguments; it reads this thread's status of the latest call.
    let status = unsafe { pilfflonk_last_status() };
    // A NULL with PILFFLONK_OK would mean the C side and these bindings disagree.
    last_error(error_kind(status).unwrap_or(PilFflonkErrorKind::Unknown(status)))
}

/// A refusal decided on this side, before any call: it reads like the C side's.
fn invalid_argument(function: &str, message: String) -> PilFflonkError {
    PilFflonkError { kind: PilFflonkErrorKind::InvalidArgument, message: format!("{function}: {message}") }
}

/// `path` as the C side takes it: its bytes, NUL-terminated.
fn c_path(function: &str, path: &Path) -> Result<CString, PilFflonkError> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| invalid_argument(function, format!("{} contains a NUL byte", path.display())))
}

/// Checks that `g2`, a point `x.c0‖x.c1‖y.c0‖y.c1` with canonical little-endian coordinates (the
/// encoding of [`PilFflonkSrs::g2`]), is a point of G2 other than the point at infinity: on the twist
/// and in its r-torsion group, as the JS verifier requires of the vkey's `X_2`.
pub fn pilfflonk_g2_check_c(g2: &[u8; PILFFLONK_G2_BYTES]) -> Result<(), PilFflonkError> {
    // SAFETY: `g2` points to the 128 bytes the function reads.
    check_status(unsafe { pilfflonk_g2_check(g2.as_ptr()) })
}

/// The Keccak-256 hash of `data` (Keccak's original padding, as Ethereum and snarkjs use it, not
/// SHA3-256): rapidsnark's `keccak_wrapper`, the hash of the transcript
/// (pilfflonk/docs/protocol.md#transcript) and of the vkey's digest
/// (pilfflonk/docs/formats.md#digest).
pub fn pilfflonk_keccak256_c(data: &[u8]) -> Result<[u8; 32], PilFflonkError> {
    let mut hash = [0u8; 32];
    // SAFETY: `data` holds the `data.len()` bytes the call reads, and `hash` has the 32 bytes it
    // writes.
    check_status(unsafe { pilfflonk_keccak256(data.as_ptr(), data.len() as u64, hash.as_mut_ptr()) })?;
    Ok(hash)
}

/// The Fiat-Shamir transcript of a proof (pilfflonk/docs/protocol.md#transcript), owned by the C++
/// side: rapidsnark's `Keccak256Transcript`, driven as the existing FFLONK prover drives it.
///
/// Absorbing only appends elements; [`squeeze`](Self::squeeze) hashes everything absorbed since
/// the previous squeeze and seeds the next round with the challenge. A refused absorb leaves the
/// transcript as it was.
#[derive(Debug)]
pub struct PilFflonkTranscript {
    handle: NonNull<c_void>,
}

impl PilFflonkTranscript {
    /// A new, empty transcript.
    pub fn new() -> Result<Self, PilFflonkError> {
        // SAFETY: no arguments; the result is either NULL or a handle this value then owns.
        let handle = unsafe { pilfflonk_transcript_new() };
        // Creating a transcript can only fail inside the library (out of memory).
        NonNull::new(handle).map(|handle| Self { handle }).ok_or_else(|| last_error(PilFflonkErrorKind::Internal))
    }

    /// Absorbs scalars: canonical (< r) little-endian integers.
    pub fn absorb_fr(&mut self, scalars: &[[u8; PILFFLONK_FR_BYTES]]) -> Result<(), PilFflonkError> {
        self.absorb(scalars.as_flattened(), scalars.len(), PILFFLONK_TRANSCRIPT_FR)
    }

    /// Absorbs affine G1 points on the curve. The C API refuses the point at infinity and points
    /// with a coordinate whose top 64-bit word is 0, which `Keccak256Transcript` does not encode as `x‖y`.
    pub fn absorb_g1(&mut self, points: &[[u8; PILFFLONK_G1_BYTES]]) -> Result<(), PilFflonkError> {
        self.absorb(points.as_flattened(), points.len(), PILFFLONK_TRANSCRIPT_G1)
    }

    fn absorb(&mut self, bytes: &[u8], n: usize, kind: u32) -> Result<(), PilFflonkError> {
        // SAFETY: `bytes` holds the `n` elements of `kind` that the call reads, and the handle is live.
        check_status(unsafe { pilfflonk_transcript_absorb(self.handle.as_ptr(), bytes.as_ptr(), n as u64, kind) })
    }

    /// The challenge over everything absorbed since the previous squeeze, as a canonical
    /// little-endian scalar. Fails on a transcript to which nothing has been absorbed yet.
    pub fn squeeze(&mut self) -> Result<[u8; PILFFLONK_FR_BYTES], PilFflonkError> {
        let mut challenge = [0u8; PILFFLONK_FR_BYTES];
        // SAFETY: `challenge` has the 32 bytes the call writes, and the handle is live.
        check_status(unsafe { pilfflonk_transcript_squeeze(self.handle.as_ptr(), challenge.as_mut_ptr()) })?;
        Ok(challenge)
    }
}

impl Drop for PilFflonkTranscript {
    fn drop(&mut self) {
        // SAFETY: the handle came from `pilfflonk_transcript_new` and is released only here.
        unsafe { pilfflonk_transcript_free(self.handle.as_ptr()) }
    }
}

/// Reads the first `n_g1` powers `[τ^i]₁`, and `[1]₂` and `[τ]₂`, of the snarkjs powers-of-tau file
/// at `ptau_path` (only those points, from sections 1 to 3), and writes them to `srs_path` as
/// `pilfflonk.srs.bin` (pilfflonk/docs/formats.md#srs), replacing any file there.
///
/// Fails with [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if `n_g1` is 0 or above
/// 2^32 - 1, or the ptau holds fewer powers; [`Io`](PilFflonkErrorKind::Io) if a file cannot be
/// opened, read or written; [`Format`](PilFflonkErrorKind::Format) if the ptau is not one of the curve,
/// is cut short or holds a point that is not valid.
pub fn pilfflonk_srs_from_ptau_c(ptau_path: &Path, n_g1: u64, srs_path: &Path) -> Result<(), PilFflonkError> {
    const FUNCTION: &str = "pilfflonk_srs_from_ptau";
    let ptau = c_path(FUNCTION, ptau_path)?;
    let srs = c_path(FUNCTION, srs_path)?;
    // SAFETY: both paths are NUL-terminated strings that outlive the call.
    check_status(unsafe { pilfflonk_srs_from_ptau(ptau.as_ptr(), n_g1, srs.as_ptr()) })
}

/// The structured reference string of a proof, owned by the C++ side: the powers `[τ^i]₁` and
/// `[1]₂`, `[τ]₂` loaded from `pilfflonk.srs.bin`, whose points are checked as they are read.
#[derive(Debug)]
pub struct PilFflonkSrs {
    handle: NonNull<c_void>,
}

impl PilFflonkSrs {
    /// Loads `pilfflonk.srs.bin`. Fails with [`Io`](PilFflonkErrorKind::Io) if the file cannot be
    /// opened or read, [`Format`](PilFflonkErrorKind::Format) if it is not such a file.
    pub fn load(srs_path: &Path) -> Result<Self, PilFflonkError> {
        let path = c_path("pilfflonk_srs_load", srs_path)?;
        // SAFETY: `path` is a NUL-terminated string that outlives the call; the result is either
        // NULL or a handle this value then owns.
        let handle = unsafe { pilfflonk_srs_load(path.as_ptr()) };
        NonNull::new(handle).map(|handle| Self { handle }).ok_or_else(last_failure)
    }

    /// `[τ^i]₂` for `i` = 0 (`[1]₂`) or 1 (`[τ]₂`), as [`PILFFLONK_G2_BYTES`] describes: the points of
    /// the verifier's pairing (pilfflonk/docs/protocol.md#pairing-check), and `[τ]₂` the vkey's
    /// `X_2` (pilfflonk/docs/formats.md#vkey). Fails with
    /// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) for any other `i`.
    pub fn g2(&self, i: u64) -> Result<[u8; PILFFLONK_G2_BYTES], PilFflonkError> {
        let mut point = [0u8; PILFFLONK_G2_BYTES];
        // SAFETY: `point` has the 128 bytes the call writes, and the handle is live.
        check_status(unsafe { pilfflonk_srs_g2(self.handle.as_ptr(), i, point.as_mut_ptr()) })?;
        Ok(point)
    }

    /// The KZG commitment `[f(τ)]₁` of a fixed `f(X) = Σ_{j<k} p_j(X^k)·X^j`
    /// (pilfflonk/docs/protocol.md#commitments), where `p_j` interpolates column `j` on the domain of
    /// `N = 2^n_bits` points: `evals` holds the `k` columns one after another, `N` canonical scalars
    /// each, in the domain's natural order. The commitment is affine `x‖y`, canonical little-endian
    /// coordinates; the point at infinity is all zeros.
    ///
    /// Fails with [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if `evals` does not
    /// hold `k·2^n_bits` scalars (checked here, before the call), if `k` is 0, `n_bits` exceeds
    /// 28 or `k·N` exceeds the SRS's powers; [`NonCanonical`](PilFflonkErrorKind::NonCanonical) if
    /// a scalar is not below r.
    pub fn commit_fixed(
        &self,
        n_bits: u64,
        k: u64,
        evals: &[[u8; PILFFLONK_FR_BYTES]],
    ) -> Result<[u8; PILFFLONK_G1_BYTES], PilFflonkError> {
        let expected =
            u32::try_from(n_bits).ok().and_then(|bits| 1u64.checked_shl(bits)).and_then(|n| k.checked_mul(n));
        if expected != Some(evals.len() as u64) {
            return Err(invalid_argument(
                "pilfflonk_commit_fixed",
                format!("evals holds {} scalars, not the k·2^n_bits = {k}·2^{n_bits} the call reads", evals.len()),
            ));
        }
        let mut commitment = [0u8; PILFFLONK_G1_BYTES];
        // SAFETY: `evals` holds the k·2^n_bits scalars the call reads, `commitment` has the 64 bytes
        // it writes, and the handle is live.
        check_status(unsafe {
            pilfflonk_commit_fixed(
                self.handle.as_ptr(),
                n_bits,
                k,
                evals.as_flattened().as_ptr(),
                commitment.as_mut_ptr(),
            )
        })?;
        Ok(commitment)
    }
}

impl Drop for PilFflonkSrs {
    fn drop(&mut self) {
        // SAFETY: the handle came from `pilfflonk_srs_load` and is released only here.
        unsafe { pilfflonk_srs_free(self.handle.as_ptr()) }
    }
}

/// `n` points of [`PILFFLONK_G1_BYTES`] from a buffer the C side wrote.
fn points(bytes: &[u8]) -> Vec<[u8; PILFFLONK_G1_BYTES]> {
    bytes.as_chunks::<PILFFLONK_G1_BYTES>().0.to_vec()
}

/// A slice's pointer for the C side, NULL for an empty one: the C API reads nothing then, and a
/// dangling pointer of an empty slice is not one to hand it.
fn ptr_or_null<T>(slice: &[T]) -> *const u8 {
    if slice.is_empty() {
        std::ptr::null()
    } else {
        slice.as_ptr().cast()
    }
}

/// Where a [`PilFflonkProverCtx`] runs the MSMs and the NTTs of its proofs
/// (pilfflonk/docs/performance.md#gpu): the proofs are the same, bit for bit, on either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PilFflonkDevice {
    /// ffiasm's MSM and FFT.
    #[default]
    Cpu,
    /// The GPU's MSM and NTT of `pil2-stark/src/bn128/src/{msm,ntt}`, on [`pilfflonk_gpu_set_device_c`]'s: a library
    /// built with CUDA ([`pilfflonk_gpu_available_c`]).
    Gpu,
}

/// Whether this library has the GPU path (it was built with `nvcc`: `libstarksgpu.a`, see
/// `provers/starks-lib-c/build.rs`) and sees a GPU it can use. False, without failing, in a library
/// built without it (`cpu-only`, or no `nvcc`) and where CUDA finds no device or no driver.
pub fn pilfflonk_gpu_available_c() -> bool {
    // SAFETY: no arguments; it never fails.
    unsafe { pilfflonk_gpu_available() == 1 }
}

/// The device memory a [`PilFflonkProverCtx`] of a `provingKey/` needs on the GPU, in bytes
/// ([`pilfflonk_gpu_device_bytes_c`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PilFflonkDeviceBytes {
    /// The arena of its proofs: what the buffer of [`PilFflonkProverCtx::load_on_device_buffer`]
    /// must hold.
    pub arena: u64,
    /// The most it holds and allocates beside that buffer: the SRS's powers, each AIR's fixed
    /// columns' coefficients, bytecode and tables, the scratch of an AIR's loading, and what a proof
    /// allocates besides (sppark's MSM). A context on a buffer loads if the device has `beside` bytes
    /// free, and is refused with one byte less; one of its own arena (`load_on`) needs at most
    /// `arena + beside`, as its loading's scratch is in its arena.
    pub beside: u64,
}

/// The device memory a context of the `provingKey/` at `dir` needs on the GPU, from its files (the
/// globalInfo, the SRS's header, each AIR's pilfflonkinfo and `.bin`), without loading it. Fails with
/// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) without a GPU
/// ([`pilfflonk_gpu_available_c`]), and as [`PilFflonkProverCtx::load_on`] for those files.
pub fn pilfflonk_gpu_device_bytes_c(dir: &Path) -> Result<PilFflonkDeviceBytes, PilFflonkError> {
    let path = c_path("pilfflonk_gpu_device_bytes", dir)?;
    let mut bytes = PilFflonkDeviceBytes::default();
    // SAFETY: `path` is a NUL-terminated string that outlives the call, and the out pointers are
    // two u64 the call writes.
    check_status(unsafe { pilfflonk_gpu_device_bytes(path.as_ptr(), &mut bytes.arena, &mut bytes.beside) })?;
    Ok(bytes)
}

/// The setup's last step for the provingKey/ at `dir`: each AIR's `<air>.coefs` from its `.const`,
/// and `pilfflonk.shift.bin` next to the SRS, which a key loads instead of computing them, stamped
/// with `vkey_digest`, the vkey's ([`PilFflonkProverCtx::precomputed_digest`]).
pub fn pilfflonk_precompute_c(dir: &Path, vkey_digest: &[u8; 32]) -> Result<(), PilFflonkError> {
    let path = c_path("pilfflonk_precompute", dir)?;
    // SAFETY: `path` is a NUL-terminated string and `vkey_digest` 32 bytes, both outliving the call.
    check_status(unsafe { pilfflonk_precompute(path.as_ptr(), vkey_digest.as_ptr()) })
}

/// The free memory of the GPU's CUDA device ([`pilfflonk_gpu_set_device_c`]), in bytes: what a [`PilFflonkProverCtx`]'s load on the GPU checks
/// [`pilfflonk_gpu_device_bytes_c`]'s needs against, for a caller that reserves device memory before
/// it loads a context (the wrap's). Fails with [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument)
/// without a GPU ([`pilfflonk_gpu_available_c`]).
pub fn pilfflonk_gpu_free_bytes_c() -> Result<u64, PilFflonkError> {
    let mut free = 0u64;
    // SAFETY: the out pointer is a u64 the call writes.
    check_status(unsafe { pilfflonk_gpu_free_bytes(&mut free) })?;
    Ok(free)
}

/// Makes `device` the CUDA device of every later GPU call, device 0 until set: before any context
/// loads on the GPU, as a context's device memory stays where it loaded. Fails with
/// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) without a GPU, for a device CUDA does not have, or for another device while a context is loaded on
/// the GPU.
pub fn pilfflonk_gpu_set_device_c(device: u32) -> Result<(), PilFflonkError> {
    // SAFETY: no pointers.
    check_status(unsafe { pilfflonk_gpu_set_device(device as ::std::os::raw::c_int) })
}

/// The proving key of the prover (pilfflonk/docs/protocol.md#proof-sequence, step 1), owned by the
/// C++ side: the `provingKey/` that `setup-pilfflonk` writes, loaded, with the fixed columns
/// interpolated. Immutable.
///
/// On the CPU, its instances prove at the same time, each with memory of its own. On the GPU
/// ([`load_on`](Self::load_on) with [`PilFflonkDevice::Gpu`], or
/// [`load_on_device_buffer`](Self::load_on_device_buffer)), it holds the device memory of one proof,
/// which a [`PilFflonkInstance`] holds from its creation to its drop: one proof at a time.
/// [`PilFflonkInstance::new`] then waits while an instance of another thread holds it, and fails with
/// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) while one holds it whose latest call was
/// on this thread, which it would wait for (pilfflonk_api.hpp, the concurrent instances). Its calls
/// run on the GPU's device ([`pilfflonk_gpu_set_device_c`]) and leave the thread's current device as it was.
#[derive(Debug)]
pub struct PilFflonkProverCtx {
    handle: NonNull<c_void>,
}

impl PilFflonkProverCtx {
    /// Loads the `provingKey/` at `dir`: `pilout.globalInfo.json`, the SRS and every AIR's
    /// pilfflonkinfo, `.bin` and `.const` (not the vkey, whose digest the caller absorbs), with the
    /// MSMs and the NTTs of the key and of its proofs on `device`: on the GPU, the SRS's powers
    /// `[τ^i]₁` are copied to it once they are read. Fails with
    /// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument), before any file is read, on the GPU
    /// without one ([`pilfflonk_gpu_available_c`]), saying why; with [`Io`](PilFflonkErrorKind::Io) if
    /// a file cannot be read, and with [`Format`](PilFflonkErrorKind::Format) if one is not what it
    /// should be or they do not agree. On the GPU, a CUDA failure (out of device memory, a lost
    /// device) aborts the process, as in the PLONK GPU prover whose helpers it reuses.
    pub fn load_on(dir: &Path, device: PilFflonkDevice) -> Result<Self, PilFflonkError> {
        let path = c_path("pilfflonk_ctx_new_on", dir)?;
        let device = match device {
            PilFflonkDevice::Cpu => PILFFLONK_DEVICE_CPU,
            PilFflonkDevice::Gpu => PILFFLONK_DEVICE_GPU,
        };
        // SAFETY: `path` is a NUL-terminated string that outlives the call, and `device` one of the
        // C enum's; the result is either NULL or a handle this value then owns.
        let handle = unsafe { pilfflonk_ctx_new_on(path.as_ptr(), device) };
        NonNull::new(handle).map(|handle| Self { handle }).ok_or_else(last_failure)
    }

    /// [`load_on`](Self::load_on) on [`PilFflonkDevice::Gpu`], with the device memory of its proofs
    /// (their arena) in the caller's `bytes` bytes at `buffer`: a wrap's pre-reserved buffer, such as
    /// proofman's unified buffer, which others use between the proofs. The context writes it only
    /// while one of its instances lives, never while it loads, and never frees it; its other device
    /// memory it allocates beside it ([`pilfflonk_gpu_device_bytes_c`]). Fails as `load_on`, and with
    /// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if `buffer` is null or `bytes` is
    /// less than a proof's arena (saying how many bytes it needs and the buffer has).
    ///
    /// # Safety
    ///
    /// `buffer` must be `bytes` bytes of device memory on the GPU's device ([`pilfflonk_gpu_set_device_c`]), which outlive the context,
    /// and which nothing else uses while an instance of the context lives.
    pub unsafe fn load_on_device_buffer(dir: &Path, buffer: *mut c_void, bytes: u64) -> Result<Self, PilFflonkError> {
        let path = c_path("pilfflonk_ctx_new_on_device_buffer", dir)?;
        // SAFETY: `path` is a NUL-terminated string that outlives the call; `buffer` is the caller's,
        // as this function's contract says; the result is either NULL or a handle this value then owns.
        let handle = unsafe { pilfflonk_ctx_new_on_device_buffer(path.as_ptr(), buffer, bytes) };
        NonNull::new(handle).map(|handle| Self { handle }).ok_or_else(last_failure)
    }

    /// [`load_on_device_buffer`](Self::load_on_device_buffer) with all its device memory in the buffer,
    /// written as its own. With `restorable`, others use the buffer between the proofs: the context
    /// keeps a pinned host copy of what it holds there, which [`restore`](Self::restore) writes back.
    ///
    /// # Safety
    ///
    /// `buffer` must be `bytes` bytes of device memory on the GPU's device ([`pilfflonk_gpu_set_device_c`]), which outlive the context,
    /// and which nothing else uses while it loads, while an instance of it lives, and (without
    /// `restorable`) at all while it lives.
    pub unsafe fn load_in_device_buffer(
        dir: &Path,
        buffer: *mut c_void,
        bytes: u64,
        restorable: bool,
    ) -> Result<Self, PilFflonkError> {
        let path = c_path("pilfflonk_ctx_new_in_device_buffer", dir)?;
        // SAFETY: as load_on_device_buffer's.
        let handle = unsafe { pilfflonk_ctx_new_in_device_buffer(path.as_ptr(), buffer, bytes, u32::from(restorable)) };
        NonNull::new(handle).map(|handle| Self { handle }).ok_or_else(last_failure)
    }

    /// The blake3 wrap's parts of every proof's witness, on the device with the context, once.
    pub fn set_exec(
        &self,
        airgroup_id: u64,
        air_id: u64,
        exec: &PilFflonkExecStatic<'_>,
    ) -> Result<(), PilFflonkError> {
        let n_adds = exec.add_wire1.len();
        if exec.add_wire2.len() != n_adds
            || exec.add_coef1.len() != n_adds * PILFFLONK_FR_BYTES
            || exec.add_coef2.len() != n_adds * PILFFLONK_FR_BYTES
            || exec.add_level.len() != n_adds
            || (exec.map_cols == 0 && !exec.map.is_empty())
            || (exec.map_cols != 0 && !(exec.map.len() as u64).is_multiple_of(exec.map_cols))
        {
            return Err(PilFflonkError {
                kind: PilFflonkErrorKind::InvalidArgument,
                message: "the exec's arrays are not of the sizes of its additions and map".to_string(),
            });
        }
        let raw = pilfflonk_exec_static {
            n_wires: exec.n_wires,
            add_wire1: exec.add_wire1.as_ptr(),
            add_wire2: exec.add_wire2.as_ptr(),
            add_coef1: exec.add_coef1.as_ptr(),
            add_coef2: exec.add_coef2.as_ptr(),
            add_level: exec.add_level.as_ptr(),
            n_adds: n_adds as u64,
            n_levels: exec.n_levels,
            map: exec.map.as_ptr(),
            map_rows: (exec.map.len() as u64).checked_div(exec.map_cols).unwrap_or(0),
            map_cols: exec.map_cols,
        };
        // SAFETY: `raw` points into `exec`'s slices, of the lengths it says, alive during the call;
        // the handle is live.
        check_status(unsafe { pilfflonk_ctx_set_exec(self.handle.as_ptr(), airgroup_id, air_id, &raw) })
    }

    /// A restorable context's pinned copy of what it holds in its buffer, once all of it is there.
    pub fn snapshot(&self) -> Result<(), PilFflonkError> {
        // SAFETY: the handle is live.
        check_status(unsafe { pilfflonk_ctx_snapshot(self.handle.as_ptr()) })
    }

    /// Writes back what a restorable context holds in its buffer, from its pinned copy.
    pub fn restore(&self) -> Result<(), PilFflonkError> {
        // SAFETY: the handle is live.
        check_status(unsafe { pilfflonk_ctx_restore(self.handle.as_ptr()) })
    }

    /// The `nBitsExt` of an AIR (pilfflonk/docs/protocol.md#degrees), as the C++ side derives it.
    pub fn n_bits_ext(&self, airgroup_id: u64, air_id: u64) -> Result<u64, PilFflonkError> {
        let mut out = 0u64;
        // SAFETY: the handle is live and `out` is a u64 the call writes.
        check_status(unsafe { pilfflonk_ctx_n_bits_ext(self.handle.as_ptr(), airgroup_id, air_id, &mut out) })?;
        Ok(out)
    }

    /// `[τ]₂` of the context's SRS, as [`PilFflonkSrs::g2`] gives it: the vkey's `X_2` must be it.
    pub fn srs_tau_g2(&self) -> Result<[u8; PILFFLONK_G2_BYTES], PilFflonkError> {
        let mut out = [0u8; PILFFLONK_G2_BYTES];
        // SAFETY: the handle is live and `out` has the 128 bytes the call writes.
        check_status(unsafe { pilfflonk_ctx_srs_g2(self.handle.as_ptr(), 1, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// The vkey digest the context's precomputed files (`.coefs`, the shift sums) were made for.
    pub fn precomputed_digest(&self) -> Result<[u8; 32], PilFflonkError> {
        let mut out = [0u8; 32];
        // SAFETY: the handle is live and `out` has the 32 bytes the call writes.
        check_status(unsafe { pilfflonk_ctx_precomputed_digest(self.handle.as_ptr(), out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Checks the context's SRS as a fresh load does: it loads it unchecked.
    pub fn check_srs(&self) -> Result<(), PilFflonkError> {
        // SAFETY: the handle is live.
        check_status(unsafe { pilfflonk_ctx_check_srs(self.handle.as_ptr()) })
    }

    /// The commitments of the `n` fixed f of an AIR, the first `n` of its layout, computed from its
    /// fixed coefficients as the context holds them, as the setup commits them for the vkey: one MSM
    /// per f. Fails with [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if there is no
    /// such AIR or `n` is not its number of fixed f.
    pub fn fixed_commitments(
        &self,
        airgroup_id: u64,
        air_id: u64,
        n: usize,
    ) -> Result<Vec<[u8; PILFFLONK_G1_BYTES]>, PilFflonkError> {
        let mut out = vec![0u8; n * PILFFLONK_G1_BYTES];
        // SAFETY: `out` has room for the `n` points the call writes (NULL if none), and the handle is
        // live.
        check_status(unsafe {
            pilfflonk_ctx_fixed_commitments(
                self.handle.as_ptr(),
                airgroup_id,
                air_id,
                mut_ptr_or_null(&mut out),
                n as u64,
            )
        })?;
        Ok(points(&out))
    }
}

impl Drop for PilFflonkProverCtx {
    fn drop(&mut self) {
        // SAFETY: the handle came from a `pilfflonk_ctx_new_on*` and is released only here; the instances
        // that borrow it are gone.
        unsafe { pilfflonk_ctx_free(self.handle.as_ptr()) }
    }
}

/// What an instance is made of (`pilfflonk_instance_new`): scalars are canonical little-endian.
#[derive(Clone, Copy, Debug)]
pub struct PilFflonkInstanceInputs<'a> {
    pub airgroup_id: u64,
    pub air_id: u64,
    /// The stage-1 witness, as the witness directory's `.bin` holds it
    /// (pilfflonk/docs/formats.md#witness-directory): row after row, the stage-1 columns of each row.
    pub stage1: &'a [u8],
    /// The stage-1 air values, publics and stage-1 proof values.
    pub air_values: &'a [[u8; PILFFLONK_FR_BYTES]],
    pub publics: &'a [[u8; PILFFLONK_FR_BYTES]],
    pub proof_values: &'a [[u8; PILFFLONK_FR_BYTES]],
    /// `None` for a real proof, blinded with the OS's randomness. `Some(seed)` fixes the blinding
    /// (pilfflonk/docs/protocol.md#blinding): for tests and CI only, as whoever knows the seed can
    /// remove the blinding.
    pub insecure_blinding_seed: Option<&'a [u8; 32]>,
}

/// The blake3 wrap's parts of every proof's witness, on the device with the key once
/// ([`PilFflonkProverCtx::set_exec`], pilfflonk/pilfflonk_wrap_exec.hpp): scalars canonical
/// little-endian.
#[derive(Clone, Copy, Debug)]
pub struct PilFflonkExecStatic<'a> {
    /// The circom witness's wires.
    pub n_wires: u64,
    /// Addition i, wire `n_wires + i` = `add_coef1[i]·add_wire1[i] + add_coef2[i]·add_wire2[i]`, of
    /// level `add_level[i]`, below `n_levels` (at most 255).
    pub add_wire1: &'a [u32],
    pub add_wire2: &'a [u32],
    pub add_coef1: &'a [u8],
    pub add_coef2: &'a [u8],
    pub add_level: &'a [u8],
    pub n_levels: u64,
    /// `map_cols` columns of wires, column after column; `n_wires + n_adds`, a zero, for none.
    pub map: &'a [u32],
    pub map_cols: u64,
}

/// What a proof adds to [`PilFflonkExecStatic`], for the device to build the stage-1 witness of the
/// blake3 wrap's AIR (`pilfflonk_instance_new_exec`).
#[derive(Clone, Copy, Debug)]
pub struct PilFflonkExecWitness<'a> {
    /// The circom witness, wire 0 the constant one.
    pub wires: &'a [u8],
    pub blocks: &'a [pilfflonk_wrap_block],
    /// 2^16 counts of the 16-bit table's rows the range-check rows look up.
    pub range_counts: &'a [u32],
}

/// An instance of an AIR being proved (pilfflonk/docs/protocol.md#proof-sequence, steps 2 and 3),
/// owned by the C++ side. It borrows the context it was made from.
#[derive(Debug)]
pub struct PilFflonkInstance<'ctx> {
    handle: NonNull<c_void>,
    _ctx: PhantomData<&'ctx PilFflonkProverCtx>,
}

impl<'ctx> PilFflonkInstance<'ctx> {
    /// Fails with [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if there is no such AIR
    /// or a count or the size of the witness is not the AIR's, or, on a context on the GPU, if this
    /// thread holds its device memory with another instance (see [`PilFflonkProverCtx`]: another
    /// thread's it waits for), and [`NonCanonical`](PilFflonkErrorKind::NonCanonical) if a scalar is
    /// not below r.
    pub fn new(ctx: &'ctx PilFflonkProverCtx, inputs: &PilFflonkInstanceInputs<'_>) -> Result<Self, PilFflonkError> {
        let seed = inputs.insecure_blinding_seed.map_or(std::ptr::null(), |seed| seed.as_ptr());
        // SAFETY: every pointer is NULL with a count of 0 or holds the count of 32-byte scalars (or
        // the bytes of stage1) the call reads, the seed is NULL or 32 bytes, and the context is live;
        // the result is either NULL or a handle this value then owns.
        let handle = unsafe {
            pilfflonk_instance_new(
                ctx.handle.as_ptr(),
                inputs.airgroup_id,
                inputs.air_id,
                ptr_or_null(inputs.stage1),
                inputs.stage1.len() as u64,
                ptr_or_null(inputs.air_values),
                inputs.air_values.len() as u64,
                ptr_or_null(inputs.publics),
                inputs.publics.len() as u64,
                ptr_or_null(inputs.proof_values),
                inputs.proof_values.len() as u64,
                seed,
            )
        };
        NonNull::new(handle).map(|handle| Self { handle, _ctx: PhantomData }).ok_or_else(last_failure)
    }

    /// [`new`](Self::new), the stage-1 witness as its parts, which the device builds: on a context
    /// on the GPU only. `inputs.stage1` is not read.
    pub fn new_exec(
        ctx: &'ctx PilFflonkProverCtx,
        inputs: &PilFflonkInstanceInputs<'_>,
        exec: &PilFflonkExecWitness<'_>,
    ) -> Result<Self, PilFflonkError> {
        let raw = pilfflonk_exec_witness {
            wires: exec.wires.as_ptr(),
            n_wires: exec.wires.len() as u64 / PILFFLONK_FR_BYTES as u64,
            blocks: exec.blocks.as_ptr(),
            n_blocks: exec.blocks.len() as u64,
            range_counts: exec.range_counts.as_ptr(),
        };
        if exec.range_counts.len() != 1 << 16 || !exec.wires.len().is_multiple_of(PILFFLONK_FR_BYTES) {
            return Err(PilFflonkError {
                kind: PilFflonkErrorKind::InvalidArgument,
                message: "the exec witness's wires or range counts are not of their sizes".to_string(),
            });
        }
        let seed = inputs.insecure_blinding_seed.map_or(std::ptr::null(), |seed| seed.as_ptr());
        // SAFETY: `raw` points into `exec`'s vectors, of the lengths it says, alive during the call;
        // every other pointer is NULL with a count of 0 or holds the scalars the call reads, and the
        // context is live; the result is either NULL or a handle this value then owns.
        let handle = unsafe {
            pilfflonk_instance_new_exec(
                ctx.handle.as_ptr(),
                inputs.airgroup_id,
                inputs.air_id,
                &raw,
                ptr_or_null(inputs.air_values),
                inputs.air_values.len() as u64,
                ptr_or_null(inputs.publics),
                inputs.publics.len() as u64,
                ptr_or_null(inputs.proof_values),
                inputs.proof_values.len() as u64,
                seed,
            )
        };
        NonNull::new(handle).map(|handle| Self { handle, _ctx: PhantomData }).ok_or_else(last_failure)
    }

    /// Commits stage `stage` with its challenges (none for stage 1): the commitments of its `n_out`
    /// f, in the order of the layout. Fails with [`Unsatisfied`](PilFflonkErrorKind::Unsatisfied) if
    /// the denominator of a prover hint of the stage is 0 on a row.
    pub fn commit_stage(
        &mut self,
        stage: u32,
        challenges: &[[u8; PILFFLONK_FR_BYTES]],
        n_out: usize,
    ) -> Result<Vec<[u8; PILFFLONK_G1_BYTES]>, PilFflonkError> {
        let mut out = vec![0u8; n_out * PILFFLONK_G1_BYTES];
        // SAFETY: `challenges` holds the scalars and `out` the room for the points the call reads
        // and writes, and the handle is live.
        check_status(unsafe {
            pilfflonk_commit_stage(
                self.handle.as_ptr(),
                stage,
                ptr_or_null(challenges),
                challenges.len() as u64,
                out.as_mut_ptr(),
                n_out as u64,
            )
        })?;
        Ok(points(&out))
    }

    /// The `n_rows` values on H of the column of stage `stage` at `stage_pos`, as the prover
    /// computed them once the stage is committed: for tests and diagnostics, not part of the proof.
    /// On a key on the GPU, a column of a stage after the first is read from the device, the first
    /// time before [`commit_q`](Self::commit_q), which reuses its memory there.
    pub fn column(
        &self,
        stage: u32,
        stage_pos: u64,
        n_rows: usize,
    ) -> Result<Vec<[u8; PILFFLONK_FR_BYTES]>, PilFflonkError> {
        let mut out = vec![[0u8; PILFFLONK_FR_BYTES]; n_rows];
        // SAFETY: `out` has room for the `n_rows` scalars the call writes, and the handle is live.
        check_status(unsafe {
            pilfflonk_instance_column(
                self.handle.as_ptr(),
                stage,
                stage_pos,
                out.as_flattened_mut().as_mut_ptr(),
                n_rows as u64,
            )
        })?;
        Ok(out)
    }

    /// How [`commit_q`](Self::commit_q) evaluates `Q` on the extended coset of `2^nBitsExt` points
    /// (pilfflonk/docs/protocol.md#q-in-parts): in parts of `2^part_bits` points, one after another.
    /// By default `part_bits` is `nBits`, the least memory; `nBitsExt` evaluates `Q` on the whole
    /// coset at once. `Q` and the proof are the same bit for bit either way. Fails with
    /// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) unless
    /// `nBits <= part_bits <= nBitsExt`, and, on a key on the GPU, if its device memory cannot hold
    /// `Q` in such parts (the default ones it always holds).
    pub fn set_q_part_bits(&mut self, part_bits: u64) -> Result<(), PilFflonkError> {
        // SAFETY: the handle is live.
        check_status(unsafe { pilfflonk_instance_set_q_part_bits(self.handle.as_ptr(), part_bits) })
    }

    /// Commits `Q` with the challenges of its stage (`std_vc`): the commitments of its `n_out` f.
    /// Fails with [`Unsatisfied`](PilFflonkErrorKind::Unsatisfied) if the witness does not satisfy
    /// the AIR's constraints.
    pub fn commit_q(
        &mut self,
        challenges: &[[u8; PILFFLONK_FR_BYTES]],
        n_out: usize,
    ) -> Result<Vec<[u8; PILFFLONK_G1_BYTES]>, PilFflonkError> {
        let mut out = vec![0u8; n_out * PILFFLONK_G1_BYTES];
        // SAFETY: as in commit_stage.
        check_status(unsafe {
            pilfflonk_commit_q(
                self.handle.as_ptr(),
                ptr_or_null(challenges),
                challenges.len() as u64,
                out.as_mut_ptr(),
                n_out as u64,
            )
        })?;
        Ok(points(&out))
    }
}

impl Drop for PilFflonkInstance<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle came from `pilfflonk_instance_new` and is released only here; the
        // openings that borrow it are gone.
        unsafe { pilfflonk_instance_free(self.handle.as_ptr()) }
    }
}

/// What the SHPLONK opening adds to the proof (pilfflonk/docs/protocol.md#transcript, step 5;
/// pilfflonk/docs/formats.md#proof).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PilFflonkOpeningProof {
    pub w: [u8; PILFFLONK_G1_BYTES],
    pub wp: [u8; PILFFLONK_G1_BYTES],
    /// The inverse of the product of the denominators the verifier inverts in its SHPLONK check
    /// (`verifierInverse`, `pil2-stark/src/pilfflonk/pilfflonk_shplonk_prover.hpp`).
    pub inv: [u8; PILFFLONK_FR_BYTES],
    /// `1/Z_H(ξ)`.
    pub inv_zh: [u8; PILFFLONK_FR_BYTES],
}

/// The opening of a proof (pilfflonk/docs/protocol.md#proof-sequence, steps 4 and 5), owned by the
/// C++ side: every f of its instances evaluated at `ξ = xiSeed^powerW`. It borrows the instances.
#[derive(Debug)]
pub struct PilFflonkOpening<'a> {
    handle: NonNull<c_void>,
    _instances: PhantomData<&'a ()>,
}

impl<'a> PilFflonkOpening<'a> {
    /// The opening of `instances`, in canonical order and with `Q` committed, at `xi_seed`.
    pub fn new(
        instances: &[&'a PilFflonkInstance<'_>],
        xi_seed: &[u8; PILFFLONK_FR_BYTES],
    ) -> Result<Self, PilFflonkError> {
        let handles: Vec<*const c_void> = instances.iter().map(|i| i.handle.as_ptr().cast_const()).collect();
        // SAFETY: `handles` holds live instance handles, which the borrow keeps alive and unchanged
        // while the opening is; the result is either NULL or a handle this value then owns.
        let handle = unsafe { pilfflonk_opening_new(handles.as_ptr(), handles.len() as u64, xi_seed.as_ptr()) };
        NonNull::new(handle).map(|handle| Self { handle, _instances: PhantomData }).ok_or_else(last_failure)
    }

    /// The evaluations of the proof, in the order of the proof and of the transcript
    /// (pilfflonk/docs/protocol.md#transcript, step 4).
    pub fn evaluations(&self) -> Result<Vec<[u8; PILFFLONK_FR_BYTES]>, PilFflonkError> {
        // SAFETY: the handle is live.
        let n = unsafe { pilfflonk_opening_n_evaluations(self.handle.as_ptr()) } as usize;
        let mut out = vec![[0u8; PILFFLONK_FR_BYTES]; n];
        // SAFETY: `out` has room for the `n` scalars the call writes, and the handle is live.
        check_status(unsafe {
            pilfflonk_opening_evaluations(self.handle.as_ptr(), n as u64, out.as_flattened_mut().as_mut_ptr())
        })?;
        Ok(out)
    }

    /// `Q(ξ)` of instance `instance`: for tests and diagnostics, not part of the proof.
    pub fn q(&self, instance: u64) -> Result<[u8; PILFFLONK_FR_BYTES], PilFflonkError> {
        let mut out = [0u8; PILFFLONK_FR_BYTES];
        // SAFETY: `out` has the 32 bytes the call writes, and the handle is live.
        check_status(unsafe { pilfflonk_opening_q(self.handle.as_ptr(), instance, out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// SHPLONK on `transcript`, which must hold everything absorbed before it (the evaluations
    /// last): squeezes `α_S`, absorbs `[W]₁`, squeezes `y`. On a failure after the transcript has
    /// moved on, the proof must be abandoned.
    pub fn open(&self, transcript: &mut PilFflonkTranscript) -> Result<PilFflonkOpeningProof, PilFflonkError> {
        let mut proof = PilFflonkOpeningProof {
            w: [0; PILFFLONK_G1_BYTES],
            wp: [0; PILFFLONK_G1_BYTES],
            inv: [0; PILFFLONK_FR_BYTES],
            inv_zh: [0; PILFFLONK_FR_BYTES],
        };
        // SAFETY: both handles are live, and each output has the bytes the call writes.
        check_status(unsafe {
            pilfflonk_opening_open(
                self.handle.as_ptr(),
                transcript.handle.as_ptr(),
                proof.w.as_mut_ptr(),
                proof.wp.as_mut_ptr(),
                proof.inv.as_mut_ptr(),
                proof.inv_zh.as_mut_ptr(),
            )
        })?;
        Ok(proof)
    }
}

impl Drop for PilFflonkOpening<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle came from `pilfflonk_opening_new` and is released only here.
        unsafe { pilfflonk_opening_free(self.handle.as_ptr()) }
    }
}

/// A mutable slice's pointer for the C side, NULL for an empty one (see [`ptr_or_null`]).
fn mut_ptr_or_null<T, U>(slice: &mut [T]) -> *mut U {
    if slice.is_empty() {
        std::ptr::null_mut()
    } else {
        slice.as_mut_ptr().cast()
    }
}

/// A constraint of an AIR, what `pilfflonk check` checks (pilfflonk/docs/README.md#pilfflonk-check):
/// section 2 of its `<air>.bin`, which holds the pilout's constraints in its order and then one per
/// intermediate polynomial, `im − e`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PilFflonkConstraint {
    pub stage: u64,
    /// It holds on the rows `first_row ≤ i < last_row`.
    pub first_row: u64,
    pub last_row: u64,
    /// The constraint of an intermediate polynomial, which the prover computes.
    pub im_pol: bool,
    /// The PIL it comes from.
    pub line: String,
}

impl PilFflonkProverCtx {
    /// The constraints of an AIR, in their order. Fails with
    /// [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if there is no such AIR, and
    /// [`Format`](PilFflonkErrorKind::Format) if a line is not UTF-8.
    pub fn constraints(&self, airgroup_id: u64, air_id: u64) -> Result<Vec<PilFflonkConstraint>, PilFflonkError> {
        let mut n = 0u64;
        // SAFETY: the handle is live and `n` is a u64 the call writes.
        check_status(unsafe { pilfflonk_ctx_n_constraints(self.handle.as_ptr(), airgroup_id, air_id, &mut n) })?;
        (0..n).map(|index| self.constraint(airgroup_id, air_id, index)).collect()
    }

    fn constraint(&self, airgroup_id: u64, air_id: u64, index: u64) -> Result<PilFflonkConstraint, PilFflonkError> {
        let (mut stage, mut first_row, mut last_row, mut im_pol, mut line_len) = (0u64, 0u64, 0u64, 0u32, 0u64);
        // SAFETY: the handle is live and each output is a value of the type the call writes.
        check_status(unsafe {
            pilfflonk_ctx_constraint(
                self.handle.as_ptr(),
                airgroup_id,
                air_id,
                index,
                &mut stage,
                &mut first_row,
                &mut last_row,
                &mut im_pol,
                &mut line_len,
            )
        })?;
        let mut line = vec![0u8; line_len as usize];
        // SAFETY: `line` has the `line_len` bytes the call writes (NULL if none), and the handle is live.
        check_status(unsafe {
            pilfflonk_ctx_constraint_line(
                self.handle.as_ptr(),
                airgroup_id,
                air_id,
                index,
                mut_ptr_or_null(&mut line),
                line_len,
            )
        })?;
        let line = String::from_utf8(line).map_err(|_| PilFflonkError {
            kind: PilFflonkErrorKind::Format,
            message: format!("pilfflonk_ctx_constraint_line: the line of constraint {index} is not UTF-8"),
        })?;
        Ok(PilFflonkConstraint { stage, first_row, last_row, im_pol: im_pol == 1, line })
    }
}

/// What `pilfflonk check` found of one constraint of an instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PilFflonkConstraintCheck {
    /// The rows of the constraint's domain where its numerator is not 0.
    pub n_failed: u64,
    /// The first of them, at most the `max_rows` of the call, in increasing order: each row, and the
    /// numerator there as a canonical little-endian scalar.
    pub rows: Vec<(u64, [u8; PILFFLONK_FR_BYTES])>,
}

impl PilFflonkInstance<'_> {
    /// Checks the witness of the instance against the `n_constraints` constraints of its AIR
    /// ([`PilFflonkProverCtx::constraints`]), row by row, proving nothing: the im pols of stage 1 as
    /// [`commit_stage`](Self::commit_stage) computes them, the columns of each later stage as it
    /// computes them with `challenges` (those of stages 2 … nStages, by stage and then by stageId;
    /// none for an AIR of one stage), committing nothing, then each constraint's numerator on the
    /// trace. Keeps the first `max_rows` rows where each fails. The instance may still be committed.
    ///
    /// Fails with [`InvalidArgument`](PilFflonkErrorKind::InvalidArgument) if `n_constraints` is not
    /// the AIR's, nor the challenges its stages', or if the results do not fit in memory, and with
    /// [`Unsatisfied`](PilFflonkErrorKind::Unsatisfied) if a prover hint's denominator is 0 on a row.
    pub fn check(
        &mut self,
        challenges: &[[u8; PILFFLONK_FR_BYTES]],
        n_constraints: usize,
        max_rows: usize,
    ) -> Result<Vec<PilFflonkConstraintCheck>, PilFflonkError> {
        let entries = n_constraints
            .checked_mul(max_rows)
            .filter(|entries| entries.checked_mul(PILFFLONK_FR_BYTES).is_some())
            .ok_or_else(|| {
                invalid_argument(
                    "pilfflonk_check",
                    format!("{max_rows} rows of each of {n_constraints} constraints do not fit in memory"),
                )
            })?;
        let mut n_failed = vec![0u64; n_constraints];
        let mut rows = vec![0u64; entries];
        let mut values = vec![[0u8; PILFFLONK_FR_BYTES]; entries];
        // SAFETY: `challenges` holds the scalars the call reads; `n_failed`, `rows` and `values` have the
        // room for the `n_constraints` counts, and the `n_constraints·max_rows` rows and scalars, the
        // call writes (each NULL if it writes none), and the handle is live.
        check_status(unsafe {
            pilfflonk_check(
                self.handle.as_ptr(),
                ptr_or_null(challenges),
                challenges.len() as u64,
                max_rows as u64,
                n_constraints as u64,
                mut_ptr_or_null(&mut n_failed),
                mut_ptr_or_null(&mut rows),
                mut_ptr_or_null(values.as_flattened_mut()),
            )
        })?;
        Ok(n_failed
            .iter()
            .enumerate()
            .map(|(c, &n)| {
                let entries = c * max_rows..c * max_rows + n.min(max_rows as u64) as usize;
                PilFflonkConstraintCheck { n_failed: n, rows: entries.map(|e| (rows[e], values[e])).collect() }
            })
            .collect())
    }

    /// The `n_rows` values on H of the column of stage `stage` at `stage_pos` as [`check`](Self::check)
    /// computes it with `challenges`: for tests and diagnostics, not part of a proof.
    pub fn check_column(
        &mut self,
        challenges: &[[u8; PILFFLONK_FR_BYTES]],
        stage: u32,
        stage_pos: u64,
        n_rows: usize,
    ) -> Result<Vec<[u8; PILFFLONK_FR_BYTES]>, PilFflonkError> {
        let mut out = vec![[0u8; PILFFLONK_FR_BYTES]; n_rows];
        // SAFETY: `challenges` holds the scalars the call reads, `out` has room for the `n_rows` it
        // writes, and the handle is live.
        check_status(unsafe {
            pilfflonk_check_column(
                self.handle.as_ptr(),
                ptr_or_null(challenges),
                challenges.len() as u64,
                stage,
                stage_pos,
                out.as_flattened_mut().as_mut_ptr(),
                n_rows as u64,
            )
        })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 32 little-endian bytes from a 64-digit big-endian hex string.
    fn from_hex(hex: &str) -> [u8; PILFFLONK_FR_BYTES] {
        assert_eq!(hex.len(), 2 * PILFFLONK_FR_BYTES, "{hex}");
        let mut bytes = [0u8; PILFFLONK_FR_BYTES];
        for (i, byte) in bytes.iter_mut().rev().enumerate() {
            *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
        }
        bytes
    }

    /// pil-fflonk's transcript vectors, BN254's: points of its G1 and challenges in its Fr.
    #[cfg(feature = "bn254")]
    mod bn254_vectors {
        use super::*;

        /// An affine point `x‖y` from big-endian hex coordinates.
        fn point(x: &str, y: &str) -> [u8; PILFFLONK_G1_BYTES] {
            let mut bytes = [0u8; PILFFLONK_G1_BYTES];
            bytes[..PILFFLONK_FR_BYTES].copy_from_slice(&from_hex(x));
            bytes[PILFFLONK_FR_BYTES..].copy_from_slice(&from_hex(y));
            bytes
        }

        const ONE: &str = "0000000000000000000000000000000000000000000000000000000000000001";
        const R_MINUS_ONE: &str = "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000000";

        /// k·G for the generator G = (1, 2).
        const P2: [&str; 2] = [
            "030644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd3",
            "15ed738c0e0a7c92e7845f96b2ae9c0a68a6a449e3538fc7ff3ebf7a5a18a2c4",
        ];
        const P3: [&str; 2] = [
            "0769bf9ac56bea3ff40232bcb1b6bd159315d84715b8e679f2d355961915abf0",
            "2ab799bee0489429554fdb7c8d086475319e63b40b9c5b57cdf1ff3dd9fe2261",
        ];
        const P5: [&str; 2] = [
            "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa9",
            "01e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7c",
        ];

        /// The challenges of the sequence in `reproduces_the_pinned_challenges`, as the C++ test
        /// computes them by hand from the transcript's encoding (pilfflonk/docs/protocol.md#transcript):
        /// `PINNED_HEX` in pil2-stark/test/pilfflonk/pilfflonk_transcript_test.cpp. Keep both in sync.
        const PINNED: [&str; 3] = [
            "26ecd6b31f13f24a81bb71f60ef433df1185225122b3b101c736948874b1a41f",
            "11dba4dd6851bff01335d5e5b90efe759da23fce9a86a1c050daefdcd6948c14",
            "1a94293663ade82c5745a10779392a00a28435f34adb91d46084d9e50bee7a69",
        ];

        /// Runs the pinned sequence, calling `between` on the transcript before each of its steps.
        fn pinned_sequence(mut between: impl FnMut(&mut PilFflonkTranscript)) -> [[u8; PILFFLONK_FR_BYTES]; 3] {
            let mut transcript = PilFflonkTranscript::new().unwrap();
            between(&mut transcript);
            transcript.absorb_fr(&[from_hex(ONE), from_hex(R_MINUS_ONE)]).unwrap();
            between(&mut transcript);
            transcript.absorb_g1(&[point(P2[0], P2[1]), point(P3[0], P3[1])]).unwrap();
            between(&mut transcript);
            let first = transcript.squeeze().unwrap();
            between(&mut transcript);
            transcript.absorb_g1(&[point(P5[0], P5[1])]).unwrap();
            between(&mut transcript);
            let second = transcript.squeeze().unwrap();
            between(&mut transcript);
            let third = transcript.squeeze().unwrap();
            [first, second, third]
        }

        #[test]
        fn transcript_reproduces_the_pinned_challenges() {
            assert_eq!(pinned_sequence(|_| {}), PINNED.map(from_hex));
        }

        #[test]
        fn transcript_empty_absorbs_change_nothing() {
            let challenges = pinned_sequence(|transcript| {
                transcript.absorb_fr(&[]).unwrap();
                transcript.absorb_g1(&[]).unwrap();
            });
            assert_eq!(challenges, PINNED.map(from_hex));
        }

        #[test]
        fn transcript_refuses_bad_input_and_stays_as_it_was() {
            let r = from_hex("30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001");
            let off_curve = point(ONE, "0000000000000000000000000000000000000000000000000000000000000003");
            let infinity = [0u8; PILFFLONK_G1_BYTES];
            let generator = point(ONE, "0000000000000000000000000000000000000000000000000000000000000002");

            let challenges = pinned_sequence(|transcript| {
                let refusals = [
                    (transcript.absorb_fr(&[from_hex(ONE), r]), PilFflonkErrorKind::NonCanonical, "element 1"),
                    (transcript.absorb_g1(&[off_curve]), PilFflonkErrorKind::InvalidPoint, "not on the curve"),
                    (transcript.absorb_g1(&[infinity]), PilFflonkErrorKind::InvalidPoint, "point at infinity"),
                    (transcript.absorb_g1(&[generator]), PilFflonkErrorKind::InvalidPoint, "top 64-bit word is 0"),
                ];
                for (result, kind, text) in refusals {
                    let err = result.unwrap_err();
                    assert_eq!(err.kind, kind, "{err}");
                    assert!(err.message.contains("pilfflonk_transcript_absorb") && err.message.contains(text), "{err}");
                }
            });
            assert_eq!(challenges, PINNED.map(from_hex));
        }
    }

    /// 32 bytes from 64 hex digits in the order they are written: a hash as Keccak outputs it.
    fn hash(hex: &str) -> [u8; 32] {
        let mut bytes = from_hex(hex);
        bytes.reverse();
        bytes
    }

    /// Keccak-256, not SHA3-256: "" and "abc" are the published vectors; the others, bytes `i mod
    /// 256` of the lengths around the rate (136 bytes), are those of @noble/hashes' `keccak_256`, an
    /// implementation independent of this one. The C++ test pins the same ones.
    #[test]
    fn keccak256_gives_the_pinned_hashes() {
        let counting: Vec<u8> = (0..272u32).map(|i| i as u8).collect();
        let vectors: [(&[u8], &str); 6] = [
            (b"", "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"),
            (b"abc", "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"),
            (&counting[..135], "cbdfd9dee5faad3818d6b06f95a219fd290b0e1706f6a82e5a595b9ce9faca62"),
            (&counting[..136], "7ce759f1ab7f9ce437719970c26b0a66ff11fe3e38e17df89cf5d29c7d7f807e"),
            (&counting[..137], "ac73d4fae68b8453f764007c1a20ce95994187861f0c3227a3a8e99a73a3b1db"),
            (&counting, "fdf2ec49e749960d3c8521a0219af8d03e30e2b3bf19bd16150ee0eaf133d66e"),
        ];
        for (data, expected) in vectors {
            assert_eq!(pilfflonk_keccak256_c(data).unwrap(), hash(expected), "{} bytes", data.len());
        }
    }

    #[test]
    fn transcript_refuses_to_squeeze_before_absorbing() {
        let mut transcript = PilFflonkTranscript::new().unwrap();
        let err = transcript.squeeze().unwrap_err();
        assert_eq!(err.kind, PilFflonkErrorKind::InvalidArgument, "{err}");
        assert!(err.message.contains("pilfflonk_transcript_squeeze"), "{err}");
    }
}
