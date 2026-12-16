#ifndef PILFFLONK_KEY_GPU_HPP
#define PILFFLONK_KEY_GPU_HPP

// The device side of a ProvingKey on the GPU (pilfflonk/docs/performance.md#gpu): what stays on the
// device while the key lives, its fixed commitments, and the memory its proofs use there. Only a
// library built with the GPU (__USE_CUDA__) has it, in pilfflonk_key_gpu.cpp; the classes that
// use it hold it under __USE_CUDA__.
//
// The device is the GPU's (setGpuDevice), as for Gpu: every function here that a caller reaches makes it the calling
// thread's current device while it runs (DeviceScope; ProofCall for a proof's), and so does the
// release of what holds device memory, a stream or an event (DeviceBuffer, Staging, Gpu), wherever
// it is released. Kernels run on the legacy default stream, copies to and from
// pageable memory on one non-blocking copy stream (Staging) ordered with it by events, and the
// device is synchronised before every call of sppark's MSM and NTT, which run on streams of their
// own (msmOnDevice, transformOnDevice). A CUDA failure aborts the process, as in Gpu.

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "pilfflonk_commit.hpp"
#include "pilfflonk_gpu.hpp"
#include "pilfflonk_srs.hpp"
#include "pilfflonk_wrap_exec.hpp"

namespace PilFflonk {

class AirKey;         // pilfflonk_proving_key.hpp
class ExpressionsGpu; // pilfflonk_expressions_gpu.hpp
class ProofCall;      // below

// A region of device memory a key places all its buffers in (GpuKeyOptions::exclusive): its own from
// the start, its proofs' arena from the end.
struct DevicePool {
    uint8_t *base = nullptr;
    uint64_t size = 0;
    uint64_t bottom = 0; // the arena's end: it is taken from the start
    uint64_t top = 0;    // the key's start: its buffers are taken from the end
};

// While it lives, the DeviceBuffers this thread makes are views of `pool` (none if null).
class PoolScope {
public:
    explicit PoolScope(DevicePool *pool);
    ~PoolScope();
    PoolScope(const PoolScope &) = delete;
    PoolScope &operator=(const PoolScope &) = delete;

private:
    DevicePool *previous;
};

// Device memory on the GPU's device, freed with it; or a view of a PoolScope's pool.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(uint64_t bytes);
    // A view of the last `bytes` of `pool`, an arena that grows over a smaller one before it.
    static DeviceBuffer arenaOf(DevicePool &pool, uint64_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer &&other) noexcept;
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    uint8_t *data() const { return memory; }
    uint64_t size() const { return bytes; }

private:
    // Frees the memory, if any.
    void release();

    uint8_t *memory = nullptr;
    uint64_t bytes = 0;
    bool view = false;
};

// Copies between pageable host memory and the device through two pinned halves, on a non-blocking
// copy stream of its own, double-buffered: the host copies one half (on every OpenMP thread, or on one
// below a MiB) while the other half's copy to or from the device runs. Each copy waits for the work
// the default stream has before it, and the default stream's work after an upload waits for the
// upload. Every copy is counted in `volume`. Not safe from several threads at once: the holder of a
// GpuKey's Lease, the key's loading, or its snapshot or restore (which wait for no Lease) uses it.
class Staging {
public:
    Staging(uint64_t halfBytes, CopyVolume &volume);
    ~Staging();
    Staging(const Staging &) = delete;
    Staging &operator=(const Staging &) = delete;

    // `bytes` bytes from host `src` to device `dst`, copied on `threads` host threads (0: every
    // OpenMP thread). Returns once src may change.
    void toDevice(void *dst, const void *src, uint64_t bytes, uint64_t threads = 0);
    // Writes `n` bytes of the source, from byte `at` of it, into the pinned half `half`.
    using Fill = std::function<void(uint8_t *half, uint64_t at, uint64_t n)>;
    // toDevice of `bytes` bytes that `fill` writes a half at a time, while the other half's copy to
    // the device runs: a source read straight into the pinned halves (SrsPowersFile).
    void toDeviceFrom(void *dst, uint64_t bytes, const Fill &fill);
    // `bytes` bytes from device `src` to host `dst`. Returns once they are there.
    void toHost(void *dst, const void *src, uint64_t bytes);
    // The checksum of the `bytes` bytes at device `src`, a multiple of 8 (pilfflonk_gpu_image_sum),
    // with `word` a 64-bit word of device scratch, after the default stream's work.
    uint64_t sum(const void *src, uint64_t bytes, uint64_t *word);

private:
    // Makes the copy stream wait for the work the default stream has so far.
    void afterDefaultStream();

    uint64_t half;
    CopyVolume &copies;
    void *pinned = nullptr;
    void *stream = nullptr;
    void *ready = nullptr;     // the default stream's work so far
    void *done[2] = {};        // each half's last copy
};

// Where a proof of an AIR keeps its data in a GpuKey's arena: byte offsets from its start, each a
// multiple of 256, and counts of 32-byte elements. The phases of a proof (Instance) reuse the bytes
// of the ones before them, but for the committed polynomials, which last the whole proof, and Q's
// pieces, which last from Q's commitment to its end:
// - the committed polynomials, at `polys`: those of the f of stages 1 … nStages, in the order of the
//   layout and, within an f, of its columns, p_j of f at element slot[f] + j·(N + b_f), each with
//   room for its blinding (b_f = AirKey::blindLength(f));
// - the stages': the columns of each stage s on H, column p at evaluations[s] + p·N elements; the
//   work buffer, which holds the stage-1 witness as the Instance is given it, and then each f packed
//   and shifted for its MSM (GpuKey::commit); and a stage's blinding factors and coefficient counts;
//   and from the work buffer on, at `work`, the scratch of the hints and im pols of a stage
//   (StageScratch, pilfflonk_hints_gpu.hpp), which are computed before the stage's commit uses that
//   memory (and, in stage 1, after the Instance has transposed the witness);
// - Q's (InstanceGpu::computeQ), after the committed polynomials: at `qCounts`, the 64-bit counts of
//   the coefficients of Q and of its pieces (1 + nQPieces); at `qFactors`, the two blinding factors
//   of each boundary between pieces; at `q`, Q's N' values on the coset, by point, and then its
//   coefficients; at `qTables`, the tables of the powers of a shift (ldeTableElements); and at
//   `qPart`, Zi of a part of the coset and every column Q reads on it (qPartLayout), the default
//   parts of N points: Q's phase ends at qPhaseBytes(air, layout, nBits), and larger parts need
//   qPhaseBytes(air, layout, partBits) bytes of the arena;
// - Q's pieces (InstanceGpu::commitQ), at `qPieces`, piece i at i·qPieceElements elements, the most
//   of AirDegrees::qPieceCoefficients, and zero above its own: Q itself, over its coefficients at
//   `q`, if it is not split, and after them if it is; then, at `shplonk`, the work of their
//   commitments (the largest degree of an f of Q's), and later the opening's SHPLONK workspace
//   (OpeningGpu, pilfflonk_opening_gpu.hpp).
struct ArenaLayout {
    static constexpr uint64_t NONE = UINT64_MAX;

    uint64_t polys = 0;
    uint64_t polyElements = 0;
    std::vector<uint64_t> slot; // by f; NONE for the fixed f and Q's
    std::vector<uint64_t> evaluations; // by stage, 1 … nStages
    uint64_t work = 0;
    uint64_t workElements = 0; // max(N·C, the largest f's degree)
    uint64_t factors = 0;
    uint64_t factorElements = 0; // the most of a stage, Σ k_f·b_f
    uint64_t counts = 0;
    uint64_t nCounts = 0; // 64-bit counts: the most polynomials of a stage, or the fixed columns
    uint64_t hintBytes = 0; // the most of a stage's scratch at `work` (stageScratchBytes)
    uint64_t stageBytes = 0; // the end of the stages' phase
    uint64_t qCounts = 0;
    uint64_t qFactors = 0;
    uint64_t q = 0;
    uint64_t qTables = 0;
    uint64_t qPart = 0;
    uint64_t qPieces = 0;
    uint64_t qPieceElements = 0;
    uint64_t shplonk = 0;
    uint64_t bytes = 0; // a proof's arena: its largest phase
};

ArenaLayout arenaLayout(const AirKey &air);

// Where a part of 2^partBits points of the coset keeps its data at ArenaLayout::qPart: Zi of the
// part (ExpressionsDomainGpu::cosetPart's workspace) at `zerofiers`, and column r of AirKey::qReads
// at `columns` + r·2^partBits elements; byte offsets from qPart, and `bytes` in all.
struct QPartLayout {
    uint64_t zerofiers = 0;
    uint64_t columns = 0;
    uint64_t bytes = 0;
};

QPartLayout qPartLayout(const AirKey &air, uint64_t partBits);

// The bytes of the arena a proof of `air` (whose arena `layout` describes) needs for Q's phase in
// parts of 2^partBits points (nBits <= partBits <= nBitsExt), from the arena's start: layout.bytes
// covers it for the default parts of N points, and a larger part needs as many bytes of the key's
// arena (InstanceGpu::requireQParts).
uint64_t qPhaseBytes(const AirKey &air, const ArenaLayout &layout, uint64_t partBits);

// Where p_j of f is on the device, in elements: from GpuAirKey::fixedCoefficients() for a fixed f,
// from the arena's committed polynomials (ArenaLayout::polys) for an f of a committed stage, and
// from the arena's pieces of Q (ArenaLayout::qPieces) for an f of Q's, whose p_j is a piece.
uint64_t componentOffset(const AirKey &air, const ArenaLayout &layout, uint64_t f, uint64_t j);

// The device memory a key on the GPU needs for an AIR, in bytes.
struct GpuBudget {
    uint64_t resident = 0;  // held while the key lives: its fixed columns' coefficients, bytecode, interpreter
                            // (ExpressionsGpu::deviceBytesOf) and tables
    uint64_t arena = 0;     // a proof's arena (ArenaLayout::bytes)
    uint64_t transient = 0; // what a proof allocates besides, while it runs
    uint64_t loading = 0;   // the scratch of the AIR's loading (loadScratchBytes): in the arena, or
                            // beside it while the AIR loads if the arena is given
    uint64_t longestMsm = 0; // the points of its longest MSM, of which `transient` is the scratch
    uint64_t leastTransient = 0; // `transient` with the MSMs in the smallest parts (GpuKey::msmPartsFitting)
};

// The budget of `air` on a device of `multiprocessors` SMs. `resident` counts the device memory of its
// interpreter (ExpressionsGpu::deviceBytesOf); `transient` is the most that sppark's MSM allocates
// for the largest f (msm_t of pippenger.cuh, which grows with the SMs), as its memory pool reserves it.
GpuBudget gpuBudget(const AirKey &air, uint32_t multiprocessors);

// The scratch GpuAirKey uses while it loads, in bytes: the counts of the fixed columns' coefficients.
// Within the arena's counts (arenaLayout).
uint64_t loadScratchBytes(const AirKey &air);

// The device memory a key on the GPU of an SRS of nG1 powers and of `airs` (in the order they load)
// needs on a device of `multiprocessors` SMs, as GpuKey and its AIRs (GpuAirKey) reserve it
// (DeviceBytes): the arena of the largest proof, and beside a given arena the most the key holds and
// allocates as each AIR loads, the SRS's powers and tables (GpuKey::powersAndTablesBytes), the
// resident bytes of the AIRs so far, the loading's scratch of the AIR and the least a proof of them
// allocates besides (GpuBudget::leastTransient), what GpuKey::reserve checks against the free memory.
DeviceBytes deviceBytesOf(uint64_t nG1, const std::vector<const AirKey *> &airs, uint32_t multiprocessors);

// The multiprocessors of the device a GpuKey uses, the GPU's (setGpuDevice), and its free memory in bytes
// (cudaMemGetInfo), whatever the calling thread's current device (DeviceScope).
uint32_t gpuMultiprocessors();
uint64_t gpuFreeBytes();

// The bytes sppark's MSM allocates for itself (msm_t and its invoke, pippenger.cuh) for n points and
// scalars already on a device of `multiprocessors` SMs.
uint64_t spparkMsmBytes(uint64_t n, uint32_t multiprocessors);

// Throws std::invalid_argument, saying that `what` needs `needed` bytes of device memory and the
// device has `available` free, if needed > available.
void requireDeviceMemory(const std::string &what, uint64_t needed, uint64_t available);

// Logs at -vv, with the PILFFLONK_* timers, the bytes `volume` counted since `since`:
// "PILFFLONK_COPIES_<phase>: <n> bytes to the device, <m> to the host".
void logCopies(const CopyVolume &volume, const std::string &phase, const CopyVolume::Totals &since);

// The GPU side of a ProvingKey: the SRS's powers [τ^i]₁ on the device (its Gpu), the tables of the
// MSM's shift and its sums, the arena where a proof keeps its data (ArenaLayout), its own or one given
// to it (GpuKeyOptions::arena), and the Staging of its copies.
//
// The MSM (commit) shifts its scalars: it computes Σ (s_i + ρ_i)·[τ^i]₁ − Σ ρ_i·[τ^i]₁, with
// ρ_i = h^(i+1), h = msmShiftRatio(). sppark's Pippenger is fast when the scalars look random and slow
// when many of them repeat, as every coefficient of L1 does (in each window, every point whose scalar
// has the same digit goes to one bucket, which few threads sum: on an RTX 5090, 2^23 points take
// 0.05 s with random scalars and 26 s with equal ones); s + ρ looks random whatever s is, and the
// difference is the same point. A kernel adds ρ while it packs the scalars, from the tables
// h^(256·b) and h^t (t < 256) that pilfflonk_gpu_power_tables_async computes with base h.
// Every MSM of the device path is of a static length, the degree bound of its f in the layout (zero
// scalars add nothing, so the commitment is the same), and the sum Σ_{i<n} ρ_i·[τ^i]₁ of each length
// is the setup's (shiftSums, ProvingKey::precompute), which the key reads (addShiftSums).
//
// Its AIRs (GpuAirKey) reserve their memory as they load, and each is refused, with how much it needs
// and how much is free, before anything of it goes to the device, if the device cannot hold it and a
// whole proof of it with the key's other data: a key on the GPU never runs out of device memory in the
// middle of a proof (reserve). With an arena given (GpuKeyOptions::arena) that is smaller than a
// proof's, it is refused too.
//
// One proof at a time uses the arena and the Staging: the one whose Instance holds a Lease, which
// another thread's waits for. Its other const functions are safe from several threads.
class GpuKey {
public:
    // Copies the powers [τ^i]₁ of `srs` to the device, through the pinned Staging, and builds the
    // shift's tables. Throws std::invalid_argument if there is no GPU (Gpu::available) or they do not
    // fit in its memory.
    // With `powers`, of an SRS without its powers [τ^i]₁ on the host (Srs::loadWithoutG1): they go
    // from its file through the pinned Staging, a half at a time.
    explicit GpuKey(const Srs &srs, GpuKeyOptions options = GpuKeyOptions(), const SrsPowersFile *powers = nullptr);
    ~GpuKey();
    GpuKey(const GpuKey &) = delete;
    GpuKey &operator=(const GpuKey &) = delete;

    // The device memory of the powers [τ^i]₁ of an SRS of nG1 powers and of the shift's tables, in
    // bytes: what the constructor holds.
    static uint64_t powersAndTablesBytes(uint64_t nG1);

    uint64_t nPowers() const { return powers->nPoints(); }
    // Whether these are the powers [τ^i]₁ of `srs`: the key was made from it (or from the Srs it was
    // moved from), whose powers it copied.
    bool holds(const Srs &srs) const { return srs.serial() == srsSerial; }
    uint32_t multiprocessors() const { return smCount; }
    CopyVolume &copies() const { return volume; }
    // The bytes the key holds on the device, its arena included if it is its own.
    uint64_t deviceBytes() const { return held; }
    // The most a proof of its AIRs allocates besides, while it runs (GpuBudget::transient).
    uint64_t transientBytes() const { return transient; }

    // While the key loads, before it is shared (GpuAirKey's constructor), before anything of the AIR
    // goes to the device: room for an AIR whose budget is `budget`, and, with an arena given, its
    // loading's scratch (GpuBudget::loading, which GpuAirKey allocates for the time it loads). Its own
    // arena grows to the largest proof's. Throws std::invalid_argument, naming `air`, if the device has
    // not the memory (requireDeviceMemory), or the arena given in the options is smaller than a
    // proof's.
    void reserve(const std::string &air, const GpuBudget &budget);
    // The points of the parts `air`'s MSMs split into, so that their scratch fits `free` bytes, 0 if
    // the longest's whole does (or none of at least 2^MSM_PART_BITS_MIN does: reserve then refuses).
    uint64_t msmPartsFitting(const std::string &air, const GpuBudget &budget, uint64_t free) const;
    // The points of commit's parts for an MSM of n, from the memory free now: at most reserve's
    // (msmMostPoints), halved down to 2^MSM_PART_BITS_MIN while their scratch does not fit.
    uint64_t msmPart(uint64_t n) const;
    // While the key loads: the shift's sums Σ_{i<n} ρ_i·[τ^i]₁ of commit's MSMs, the setup's.
    void addShiftSums(const std::map<uint64_t, G1Point> &sums) { shiftSums.insert(sums.begin(), sums.end()); }
    bool hasShiftSum(uint64_t n) const { return shiftSums.count(n) != 0; }

    // For the holder of a Lease (a given arena is written only then).
    uint8_t *arena() const { return arenaGiven() ? static_cast<uint8_t *>(options.arena) : owned.data(); }
    // Its bytes: the given arena's, or the largest proof's of the AIRs that reserved it.
    uint64_t arenaSize() const { return arenaGiven() ? options.arenaBytes : arenaBytes; }
    // Whether the arena is given (GpuKeyOptions::arena), not its own.
    bool arenaGiven() const { return options.arena != nullptr && !options.exclusive; }
    // With GpuKeyOptions::restorable: once its AIRs are loaded, snapshot keeps a host copy of the
    // key's image in the buffer and its checksum on the device; restore, before a proof, writes the
    // copy back if the checksum changed (others wrote over it).
    void snapshot() const;
    void restore() const;
    // The pool of an exclusive buffer (GpuKeyOptions::exclusive), null otherwise.
    DevicePool *devicePool() { return options.exclusive ? &pool : nullptr; }
    Staging &staging() const { return *transfers; }

    // `bytes` bytes from device `src` to host `dst`, counted, from any thread: a plain copy, which
    // waits for the work on the legacy default stream before it, for the copies on demand of data
    // that stays on the device while the key lives (AirKey::fixedPolynomial).
    void copyToHost(void *dst, const void *src, uint64_t bytes) const;

    // [f(τ)]₁ of f(X) = Σ_{j<k} p_j(X^k)·X^j, for k polynomials of `length` coefficients on the device,
    // p_j at base + offsets[j] elements (offsets on the device), committed with an MSM of n scalars,
    // n >= k·length and a length of a shift sum (addShiftSums): packed and shifted into `work` (n elements), MSM,
    // and the shift's sum subtracted. Throws std::logic_error if n has no shift sum, and
    // std::runtime_error if the MSM fails (sppark's point at infinity for scalars not all zero).
    G1Point commit(const void *base, const uint64_t *offsets, uint64_t k, uint64_t length, uint64_t n,
                   void *work) const;

    // The arena of one proof (an Instance's), held from its construction to its end; another thread's
    // waits for it. Throws std::invalid_argument, naming `function`, if this thread holds it already:
    // it would wait for itself. The thread that holds it is the one of the latest call of the proof
    // that holds it on the device (its Instance's construction, or a ProofCall of it or of its
    // opening), which may not be the one that made it: an instance may move to another thread, which
    // then holds it from its first call there. A given arena is the caller's other work's between the
    // proofs: the device is synchronised once the lease is taken, before the proof writes it, and
    // before the lease is let go, after the proof's last work on it.
    class Lease {
    public:
        Lease(const GpuKey &key, const char *function);
        ~Lease();
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;

    private:
        const GpuKey &owner;
    };

private:
    friend class ProofCall;

    // What the device has free for the key: cudaMemGetInfo's, within options.memoryLimit.
    uint64_t available() const;
    // While the lease is held: the calling thread is the one that holds it (ProofCall).
    void provingHere() const;
    // Whether the n scalars at `scalars` on the device are all zero.
    bool allZero(const void *scalars, uint64_t n) const;

    // The key's whole life, from before it allocates to after it frees: setGpuDevice keeps the device.
    struct DeviceHold {
        DeviceHold() { holdGpuDevice(); }
        ~DeviceHold() { releaseGpuDevice(); }
        DeviceHold(const DeviceHold &) = delete;
        DeviceHold &operator=(const DeviceHold &) = delete;
    } deviceHold;
    GpuKeyOptions options;
    DevicePool pool;
    mutable CopyVolume volume;
    uint32_t smCount = 0;
    uint64_t held = 0;
    uint64_t transient = 0; // the most of the AIRs' GpuBudget::transient, or of their MSMs' parts
    // The most points of an MSM, 0 for no bound: MSMs in parts of that many where the device does not
    // hold the scratch of the longest (reserve).
    uint64_t msmMostPoints = 0;
    DeviceBuffer powersMemory; // of an exclusive buffer
    // The snapshot's copy of the pool's own bytes, in pageable memory: its copies go through the
    // pinned Staging, and a restore runs while the host computes the witness, which hides it.
    struct ImageFree {
        void operator()(uint8_t *bytes) const;
    };
    mutable std::unique_ptr<uint8_t, ImageFree> image;
    mutable uint64_t imageStart = 0; // the image is [imageStart, imageStart + imageBytes) of the buffer
    mutable uint64_t imageBytes = 0;
    mutable uint64_t imageSum = 0;
    uint64_t imageEnd = 0; // of an exclusive buffer: at the snapshot, the image is [pool.top, imageEnd), below the scratch
    std::unique_ptr<Gpu> powers;
    uint64_t srsSerial = 0; // of the Srs it copied
    DeviceBuffer tables;    // h^(256·b), h^t, then a 64-bit 0 (an offset)
    DeviceBuffer scratch;   // a 64-bit count and the image's checksum's word, which device work writes
    const void *hBlocks = nullptr;
    const void *hPowers = nullptr;
    uint64_t *zeroOffset = nullptr;
    uint64_t *count = nullptr;
    uint64_t *sumWord = nullptr;
    std::map<uint64_t, G1Point> shiftSums;
    DeviceBuffer owned;
    uint64_t arenaBytes = 0;
    std::unique_ptr<Staging> transfers;

    mutable std::mutex leaseLock;
    mutable std::condition_variable leaseFree;
    mutable bool leased = false;
    mutable std::thread::id holder;
};

// What every call of a proof on the device holds while it runs (InstanceGpu's, OpeningGpu's,
// computeStageColumns and stageColumnToHost, for the instance that holds `key`'s Lease): the GPU's
// device made current (DeviceScope), and the calling thread recorded as the one that holds the lease
// (GpuKey::Lease), on which a second instance of the key is refused.
class ProofCall {
public:
    explicit ProofCall(const GpuKey &key);
    ProofCall(const ProofCall &) = delete;
    ProofCall &operator=(const ProofCall &) = delete;

private:
    DeviceScope device;
};

// The device side of an AirKey on the GPU: its fixed columns' coefficients, its bytecode (the args
// and numbers of its expressions' code, which the interpreter on the device runs) and that
// interpreter, and the
// tables its kernels read, all on the device while the key lives; its fixed commitments; and where
// its proofs keep their data in the GpuKey's arena (ArenaLayout). Nothing of it is copied back to the
// host but the counts of its fixed columns' coefficients, and their coefficients when they are asked
// for (fixedToHost).
//
// It loads in two steps, so that the host reads the AIR's .coefs while the device works on what does
// not need it (ProvingKey::load): the constructor, and then loadFixed with the fixed coefficients.
class GpuAirKey {
public:
    // The first step of `air`'s, whose host side is derived (but for its fixed columns): reserves its
    // memory in `key` (GpuKey::reserve) before anything of it goes to the device; copies its bytecode
    // and makes its interpreter on the device. Throws FormatError if an f has more coefficients than
    // the SRS has powers (checkSrsFits) or the key has no shift sum of one of its MSMs (a setup before
    // ProvingKey::precompute), std::invalid_argument if the extended domain is above the GPU's NTT
    // (curve_ntt_gpu_max_lg_n), and as reserve.
    GpuAirKey(GpuKey &key, const AirKey &air);
    ~GpuAirKey();
    GpuAirKey(const GpuAirKey &) = delete;
    GpuAirKey &operator=(const GpuAirKey &) = delete;

    // The second step, once: the fixed coefficients (the .coefs's canonical bytes, column c at c·N) to
    // the device, where they stay, in Montgomery form, and the counts of their coefficients back.
    // Throws std::logic_error if called twice.
    void loadFixed(const uint8_t *coefficients);
    // loadFixed of coefficients that `fill` writes into the pinned staging, a half at a time.
    void loadFixedFrom(const Staging::Fill &fill);

    const GpuKey &gpuKey() const { return key; }
    const AirKey &airKey() const { return air; }
    const ArenaLayout &arena() const { return layout; }

    // The blake3 wrap's parts of every proof's witness (pilfflonk_exec_static), once: on the device
    // with the key, its coefficients in Montgomery form. Throws std::invalid_argument for parts that
    // are not of this AIR's (pilfflonk_wrap_exec.hpp).
    void setExec(const pilfflonk_exec_static &exec);
    // Those parts on the device, if set: map | add_wire1 | add_wire2 | add_coef1 | add_coef2 | add_level.
    struct Exec {
        const uint8_t *map = nullptr, *id1 = nullptr, *id2 = nullptr, *f1 = nullptr, *f2 = nullptr,
                      *levels = nullptr;
        uint64_t nWires = 0, nAdds = 0, nLevels = 0, mapRows = 0, mapCols = 0;
    };
    const Exec *exec() const { return execParts.size() == 0 ? nullptr : &execOn; }

    // The commitments of the fixed f, in the order of the layout, as AirKey::fixedCommitments: on the
    // first call, holding the arena (GpuKey::Lease) for its work, once.
    const std::vector<G1Point> &fixedCommitments() const;

    // The degree of fixed column c's polynomial (0 if it is zero), as the device found it.
    uint64_t fixedDegree(uint64_t c) const;
    // 1 + that degree, 0 if it is zero: pilfflonk_gpu_count_coefficients's count.
    uint64_t fixedCount(uint64_t c) const { return fixedCounts.at(c); }
    // The fixed columns' coefficients, N per column, copied to `out` (host memory) with
    // GpuKey::copyToHost: for the copies on demand of AirKey::fixedPolynomial. Safe from any thread.
    void fixedToHost(FrElement *out) const;

    // On the device: the fixed columns' coefficients (column c at c·N); the args and the numbers of
    // the expressions' code (ExpressionsBin::expressionsBinArgsExpressions), which the interpreter
    // reads (its ops it does not: an op's args say what it is); the stagePos in stage 1 of each
    // witness column (AirKey::witnessColumns); the offsets of the polynomials f packs
    // (componentOffset); and those of Q's pieces, piece i at qPieceOffsets()[i], from
    // ArenaLayout::qPieces (the first is 0).
    const FrElement *fixedCoefficients() const;
    const uint32_t *args() const;
    const FrElement *numbers() const;
    const uint64_t *witnessPositions() const;
    const uint64_t *offsets(uint64_t f) const;
    const uint64_t *qPieceOffsets() const;

    // The interpreter on the device of the expressions' code above (pilfflonk_expressions_gpu.hpp):
    // the stages' hints and im pols, and Q; for the holder of the arena, one proof at a time.
    const ExpressionsGpu &expressions() const { return *interpreter; }

    // Runs of consecutive stagePos, (first, count), in increasing order, of the witness columns in
    // stage 1.
    using ColumnRuns = std::vector<std::pair<uint64_t, uint64_t>>;
    const ColumnRuns &witnessColumns() const { return witnessRuns; }

private:
    const uint64_t *offsetTable() const;
    // The scratch of the loading (loadScratchBytes): the arena's counts, or, with an arena given,
    // which the key never writes while it loads, a buffer of its own.
    uint64_t *loadCounts() const;

    GpuKey &key;
    const AirKey &air;
    ArenaLayout layout;
    DeviceBuffer resident;
    uint64_t fixedOffset = 0, argsOffset = 0, numbersOffset = 0, positionsOffset = 0, offsetsOffset = 0;
    std::vector<uint64_t> tableStart; // by f, its first entry in the offsets' table
    uint64_t fixedColumnsStart = 0;   // the entries c·N of the fixed columns, for their counts
    uint64_t piecesStart = 0;         // the entries of Q's pieces
    ColumnRuns witnessRuns;
    std::vector<uint64_t> fixedCounts; // by fixed column, once loadFixed has run
    mutable std::vector<G1Point> fixedPoints;
    DeviceBuffer execParts;
    Exec execOn;
    mutable std::once_flag fixedCommitted;
    std::unique_ptr<ExpressionsGpu> interpreter;
    DeviceBuffer loadScratch; // with an arena given, until loadFixed ends
    bool fixedLoaded = false;
};

// The host copy of a polynomial of `length` coefficients just copied from the device to `coefs`,
// as Poly::fromReservedBuffer makes it (over coefs, which it does not own, its degree fixed), whose
// count of coefficients the device found (pilfflonk_gpu_count_coefficients). Throws
// std::logic_error, naming `what`, if its degree is not the device's: the copy is not what the
// device holds.
std::unique_ptr<Poly> mirrorPolynomial(FrElement *coefs, uint64_t length, uint64_t deviceCount,
                                       const std::string &what);

// Logs, when it goes, the bytes copied by `key` since it was made (logCopies), as phase `phase`;
// nothing with no key.
class CopyLog {
public:
    CopyLog(const GpuKey *key, std::string phase);
    ~CopyLog();
    CopyLog(const CopyLog &) = delete;
    CopyLog &operator=(const CopyLog &) = delete;

private:
    const GpuKey *key;
    std::string name;
    CopyVolume::Totals start;
};

} // namespace PilFflonk

#endif
