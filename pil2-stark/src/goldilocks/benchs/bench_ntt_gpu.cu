// ---------------------------------------------------------------------------
// bench_ntt_gpu.cu -- GPU NTT/INTT/LDE benchmarks
//
// PROVER_BLOCK_GPU_BENCH replays the NTT work of one block's proof (the metric to optimize);
// the others time one transform of a fixed shape. All go through the ColMajor engine the
// prover uses, except LDE_COMPARE_BENCH, which also times the legacy tiled backend.
//
// Unified parameters for apples-to-apples comparison with CPU benchmarks:
//   BENCH_NTT_NBITS      = 22 (fixed production size for NTT/INTT)
//   BENCH_LDE_NBITS      = 20
//   BENCH_LDE_BLOWUP_BITS = 2  (nBitsExt = 22, 4x blowup)
//   BENCH_NCOLS           = {24, 36, 56}  (via ->Arg())
//
// Naming: OPERATION_GPU_BENCH
// All benches use ->UseRealTime().
// This file contains BENCHMARK_MAIN() -- the sole entry point for benchsgpu.
// ---------------------------------------------------------------------------

#include <benchmark/benchmark.h>
#include <algorithm>
#include <cstdint>

#include "../src/goldilocks_base_field.hpp"
#include "../src/ntt_goldilocks.hpp"
#include "../src/ntt_goldilocks.cuh"
#include "../src/ntt_lde_helper.cuh"
#include "../src/goldilocks_tooling.cuh"
#include "../utils/cuda_utils.hpp"

// ---------------------------------------------------------------------------
// Unified parameters
// ---------------------------------------------------------------------------
static constexpr uint64_t BENCH_NTT_NBITS        = 22;
static constexpr uint64_t BENCH_NTT_SIZE          = 1ULL << BENCH_NTT_NBITS;

static constexpr uint64_t BENCH_LDE_NBITS         = 20;
static constexpr uint64_t BENCH_LDE_SIZE           = 1ULL << BENCH_LDE_NBITS;
static constexpr uint64_t BENCH_LDE_BLOWUP_BITS   = 2;
static constexpr uint64_t BENCH_LDE_NBITS_EXT     = BENCH_LDE_NBITS + BENCH_LDE_BLOWUP_BITS;
static constexpr uint64_t BENCH_LDE_SIZE_EXT       = 1ULL << BENCH_LDE_NBITS_EXT;

// Max domain size for NTTGoldilocksGPU init (must cover both NTT=22 and LDE_EXT=22)
static constexpr uint64_t MAX_LOG_DOMAIN           = 24;

// ---------------------------------------------------------------------------
// GPU trace initialization kernel
// ---------------------------------------------------------------------------
static __global__ void initTraceKernel(gl64_t *d_data, uint64_t nElems, uint64_t nCols)
{
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nElems)
        for (uint64_t j = 0; j < nCols; j++)
            d_data[idx * nCols + j] = uint64_t(idx + j);
}

// ===================================================================
// NTT -- nBits=22, parameterized by nCols. nttColMajor is the forward transform the prover runs;
// NTT() is the legacy tiled path, which the prover no longer calls.
// ===================================================================

static void NTT_GPU_BENCH(benchmark::State &state)
{
    uint32_t gpu_id = 0;
    CHECKCUDAERR(cudaGetDevice((int *)&gpu_id));
    NTTGoldilocksGPU gpu_ntt(MAX_LOG_DOMAIN, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    uint64_t nCols = state.range(0);

    gl64_t *d_data;
    CHECKCUDAERR(cudaMalloc((void **)&d_data, BENCH_NTT_SIZE * nCols * sizeof(gl64_t)));

    dim3 thr(128), blk((BENCH_NTT_SIZE + 127) / 128);
    initTraceKernel<<<blk, thr, 0, stream>>>(d_data, BENCH_NTT_SIZE, nCols);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // Warm up
    gpu_ntt.nttColMajor(d_data, BENCH_NTT_NBITS, nCols, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    for (auto _ : state) {
        gpu_ntt.nttColMajor(d_data, BENCH_NTT_NBITS, nCols, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
    }

    CHECKCUDAERR(cudaFree(d_data));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// ===================================================================
// INTT -- nBits=22, parameterized by nCols
// ===================================================================

static void INTT_GPU_BENCH(benchmark::State &state)
{
    uint32_t gpu_id = 0;
    CHECKCUDAERR(cudaGetDevice((int *)&gpu_id));
    NTTGoldilocksGPU gpu_ntt(MAX_LOG_DOMAIN, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    uint64_t nCols = state.range(0);

    gl64_t *d_data;
    CHECKCUDAERR(cudaMalloc((void **)&d_data, BENCH_NTT_SIZE * nCols * sizeof(gl64_t)));

    dim3 thr(128), blk((BENCH_NTT_SIZE + 127) / 128);
    initTraceKernel<<<blk, thr, 0, stream>>>(d_data, BENCH_NTT_SIZE, nCols);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // Warm up
    gpu_ntt.INTT(d_data, BENCH_NTT_NBITS, nCols, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    for (auto _ : state) {
        gpu_ntt.INTT(d_data, BENCH_NTT_NBITS, nCols, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
    }

    CHECKCUDAERR(cudaFree(d_data));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// ===================================================================
// LDE -- nBits=20, nBitsExt=22, parameterized by nCols
// Input is in flat column-major layout (fromRowMajorToColMajor with Layout::ColMajor).
// ===================================================================

static void LDE_GPU_BENCH(benchmark::State &state)
{
    uint32_t gpu_id = 0;
    CHECKCUDAERR(cudaGetDevice((int *)&gpu_id));
    NTTGoldilocksGPU gpu_ntt(MAX_LOG_DOMAIN, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    uint64_t nCols = state.range(0);

    gl64_t *d_flat, *d_src, *d_dst;
    CHECKCUDAERR(cudaMalloc((void **)&d_flat, BENCH_LDE_SIZE * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void **)&d_src,  BENCH_LDE_SIZE * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void **)&d_dst,  BENCH_LDE_SIZE_EXT * nCols * sizeof(gl64_t)));

    dim3 thr(128), blk((BENCH_LDE_SIZE + 127) / 128);
    initTraceKernel<<<blk, thr, 0, stream>>>(d_flat, BENCH_LDE_SIZE, nCols);
    fromRowMajorToColMajor(BENCH_LDE_SIZE, nCols, d_flat, d_src, Layout::ColMajor, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // Warm up
    gpu_ntt.LDE(d_dst, 0, d_src, 0, BENCH_LDE_NBITS, BENCH_LDE_NBITS_EXT, nCols, timer, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    for (auto _ : state) {
        gpu_ntt.LDE(d_dst, 0, d_src, 0, BENCH_LDE_NBITS, BENCH_LDE_NBITS_EXT, nCols, timer, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
    }

    CHECKCUDAERR(cudaFree(d_flat));
    CHECKCUDAERR(cudaFree(d_src));
    CHECKCUDAERR(cudaFree(d_dst));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// ===================================================================
// LDE backend comparison -- a SINGLE benchmark that runs the same (nBits, nCols) through BOTH backends
// directly (bypassing the resolveLayout dispatch) and reports them head-to-head, so each row shows the
// in-house ColMajor engine vs the legacy tiled backend + the speedup. Args: {nBits, nCols}.
// Per-row counters: tiled_ms, colMajor_ms, colMajor_speedup (tiled/colMajor; >1 means colMajor faster).
// ===================================================================

// Time one backend over `iters` launches with CUDA events; returns total ms. Lays `d_src` out in the
// backend's own storage layout first. Caller owns the buffers.
static double timeLdeBackend(int native, NTTGoldilocksGPU &gpu_ntt,
                             gl64_t *d_flat, gl64_t *d_src, gl64_t *d_dst,
                             uint64_t nBits, uint64_t nBitsExt, uint64_t nCols,
                             cudaStream_t stream, int iters)
{
    const uint64_t N = 1ULL << nBits;
    const Layout layout = native ? Layout::ColMajorTiled : Layout::ColMajor;
    dim3 thr(128), blk((N + 127) / 128);
    initTraceKernel<<<blk, thr, 0, stream>>>(d_flat, N, nCols);
    fromRowMajorToColMajor(N, nCols, d_flat, d_src, layout, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    auto run = [&]() {
        if (native == 1) gpu_ntt.ldeTiled(d_dst, d_src, nBits, nBitsExt, nCols, stream);
        else             gpu_ntt.ldeColMajor(d_dst, d_src, nBits, nBitsExt, nCols, stream);
    };
    run();  // warm up
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    cudaEvent_t beg, end;
    CHECKCUDAERR(cudaEventCreate(&beg));
    CHECKCUDAERR(cudaEventCreate(&end));
    CHECKCUDAERR(cudaEventRecord(beg, stream));
    for (int i = 0; i < iters; i++) run();
    CHECKCUDAERR(cudaEventRecord(end, stream));
    CHECKCUDAERR(cudaEventSynchronize(end));
    float ms = 0.0f;
    CHECKCUDAERR(cudaEventElapsedTime(&ms, beg, end));
    CHECKCUDAERR(cudaEventDestroy(beg));
    CHECKCUDAERR(cudaEventDestroy(end));
    return (double)ms / iters;
}

static void LDE_COMPARE_BENCH(benchmark::State &state)
{
    const uint64_t nBits    = (uint64_t)state.range(0);
    const uint64_t nBitsExt = nBits + BENCH_LDE_BLOWUP_BITS;
    const uint64_t nCols    = (uint64_t)state.range(1);
    const uint64_t N        = 1ULL << nBits;
    const uint64_t NExt     = 1ULL << nBitsExt;

    // Footprint = d_flat(N) + d_src(N) + d_dst(NExt) columns. Skip points that won't fit (extended
    // buffer dominates). Leave headroom for the twiddle tables.
    size_t freeB = 0, totalB = 0;
    CHECKCUDAERR(cudaMemGetInfo(&freeB, &totalB));
    size_t needB = (2 * N + NExt) * nCols * sizeof(gl64_t);
    if (needB > (size_t)(0.85 * (double)freeB)) {
        state.SkipWithError("skip: does not fit in GPU memory");
        return;
    }

    uint32_t gpu_id = 0;
    CHECKCUDAERR(cudaGetDevice((int *)&gpu_id));
    NTTGoldilocksGPU gpu_ntt(MAX_LOG_DOMAIN, 1, &gpu_id);
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    gl64_t *d_flat, *d_src, *d_dst;
    CHECKCUDAERR(cudaMalloc((void **)&d_flat, N    * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void **)&d_src,  N    * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void **)&d_dst,  NExt * nCols * sizeof(gl64_t)));

    double colmajor_ms = 0.0, tiled_ms = 0.0;
    for (auto _ : state) {
        colmajor_ms = timeLdeBackend(/*native=*/0, gpu_ntt, d_flat, d_src, d_dst, nBits, nBitsExt, nCols, stream, 3);
        tiled_ms    = timeLdeBackend(/*native=*/1, gpu_ntt, d_flat, d_src, d_dst, nBits, nBitsExt, nCols, stream, 3);
        state.SetIterationTime((colmajor_ms + tiled_ms) / 1e3);
    }
    // How many times faster the ColMajor engine is than tiled (e.g. 1.5 => colMajor 1.5x faster;
    // 0.85 => colMajor slower). Google Benchmark renders counter columns alphabetically,
    // so the leading "1_/2_/3_" prefixes force the order tiled, colMajor, ratio.
    const double colmajor_speedup_x = (colmajor_ms > 0.0) ? tiled_ms / colmajor_ms : 0.0;
    state.counters["1_tiled_ms"]         = tiled_ms;
    state.counters["2_colMajor_ms"]      = colmajor_ms;
    state.counters["3_colMajor_speedup"] = colmajor_speedup_x;

    CHECKCUDAERR(cudaFree(d_flat));
    CHECKCUDAERR(cudaFree(d_src));
    CHECKCUDAERR(cudaFree(d_dst));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// Per-nBits column grids (small domains can afford wide nCols; large domains only narrow ones fit/matter).
static void LdeCompareArgs(benchmark::internal::Benchmark *b) {
    for (int64_t nCols : {64, 512, 1024, 2137}) b->Args({17, nCols});
    for (int64_t nCols : {64, 128, 256})        b->Args({19, nCols});
    for (int64_t nCols : {64, 128})             b->Args({21, nCols});
    for (int64_t nCols : {64, 128})             b->Args({22, nCols});
}

// ===================================================================
// PROVER_BLOCK -- the NTT work of one block's proof, call by call.
//
// Column totals per shape come from an nsys trace of the GPU prover on block 25746386 (the
// median of the reference blocks: 28 basic instances, then their recursion; zisk 1.5.0-alpha,
// RTX 5090). There the ColMajor kernels were 38% of all GPU kernel time, and the 2^21 ones
// (mostly recursion) 48% of that. Every call uses the arguments the prover passes:
//   - basic proofs extend cm1 and cm2 in place (src == dst base) with scratch the size of
//     its source,
//   - recursive proofs (recursive1/2, compressor, vadcop_final) preserve the source and lend
//     their commit-tree region as staging scratch,
//   - every proof stream has an LDE helper stream attached,
//   - computeQ runs at the end of every proof (qStepLg > 0 when blowup > qDeg).
// Call widths are the AIRs' column counts, split where needed so the largest buffer stays
// near 5 GB; the engine works in L2-sized column batches, so the split does not change the
// launches. Reported time: GPU time of the whole sequence (ms), plus one counter per row.
// ===================================================================

enum class ProverNttOp { LdeInPlace, LdePreserve, ComputeQ };

struct ProverNttRow {
    const char *name;
    ProverNttOp op;
    uint32_t nBits, nBitsExt;
    uint32_t nCols;   // LDE: columns per call; ComputeQ: qDeg (qDim is always 3)
    uint32_t calls;
};

static const ProverNttRow kProverBlock[] = {
    // Basic proofs: stage-1 and stage-2 LDEs.
    {"lde_19_20",   ProverNttOp::LdeInPlace,  19, 20,  55,  4},   //   220 columns
    {"lde_20_21",   ProverNttOp::LdeInPlace,  20, 21, 163,  2},   //   326
    {"lde_21_22",   ProverNttOp::LdeInPlace,  21, 22, 139, 30},   //  4170
    {"lde_22_23",   ProverNttOp::LdeInPlace,  22, 23,  49, 38},   //  1862
    {"lde_23_24",   ProverNttOp::LdeInPlace,  23, 24,  23,  8},   //   184
    // Recursive proofs: cm1 (236) and cm2 (102) of recursive1/2, the rest is compressor.
    {"lde_19_21a",  ProverNttOp::LdePreserve, 19, 21, 236, 64},   // 15104
    {"lde_19_21b",  ProverNttOp::LdePreserve, 19, 21, 102, 64},   //  6528
    {"lde_19_21c",  ProverNttOp::LdePreserve, 19, 21,  99,  1},   //    99 (21731 in all)
    {"lde_18_22",   ProverNttOp::LdePreserve, 18, 22, 113,  3},   //   339 (vadcop_final)
    // computeQ: qDeg * 3 columns at the extended size.
    {"q_19_20",     ProverNttOp::ComputeQ,    19, 20,   2,  1},
    {"q_20_21",     ProverNttOp::ComputeQ,    20, 21,   2,  1},
    {"q_19_21",     ProverNttOp::ComputeQ,    19, 21,   4, 59},
    {"q_21_22",     ProverNttOp::ComputeQ,    21, 22,   2, 11},
    {"q_18_22",     ProverNttOp::ComputeQ,    18, 22,   7,  1},
    {"q_22_23",     ProverNttOp::ComputeQ,    22, 23,   2, 11},
    {"q_23_24",     ProverNttOp::ComputeQ,    23, 24,   2,  2},
};

static constexpr uint32_t PROVER_Q_DIM = 3;

// Same rule as qStepLgFor (starkpil/starks_gpu.cu): q is evaluated on every 2^s-th extended row.
static uint32_t proverQStepLg(const ProverNttRow &r)
{
    uint32_t lgQDeg = 0;
    while ((1u << lgQDeg) < r.nCols) lgQDeg++;
    const uint32_t lgBlowup = r.nBitsExt - r.nBits;
    return lgBlowup > lgQDeg ? lgBlowup - lgQDeg : 0;
}

// Elements one call needs, laid out as the call below uses them.
static size_t proverRowElems(const ProverNttRow &r)
{
    const size_t N = (size_t)1 << r.nBits, NExt = (size_t)1 << r.nBitsExt;
    switch (r.op) {
    case ProverNttOp::LdeInPlace:  return NExt * r.nCols + N;                       // dst | scratch
    case ProverNttOp::LdePreserve: return NExt * r.nCols + N * r.nCols + 4 * NExt;  // dst | src | scratch
    case ProverNttOp::ComputeQ:    return NExt * PROVER_Q_DIM + NExt * r.nCols * PROVER_Q_DIM;  // q | cmQ
    }
    return 0;
}

static void proverRowRun(NTTGoldilocksGPU &ntt, const ProverNttRow &r, gl64_t *d_arena, cudaStream_t stream)
{
    const size_t N = (size_t)1 << r.nBits, NExt = (size_t)1 << r.nBitsExt;
    for (uint32_t i = 0; i < r.calls; i++) {
        switch (r.op) {
        case ProverNttOp::LdeInPlace:
            ntt.ldeColMajor(d_arena, d_arena, r.nBits, r.nBitsExt, r.nCols, stream, false,
                            d_arena + NExt * r.nCols, N);
            break;
        case ProverNttOp::LdePreserve:
            // The prover lends its commit-tree region (several NExt); any scratch of at least two
            // staged batches gives the same launches.
            ntt.ldeColMajor(d_arena, d_arena + NExt * r.nCols, r.nBits, r.nBitsExt, r.nCols, stream, true,
                            d_arena + NExt * r.nCols + N * r.nCols, 4 * NExt);
            break;
        case ProverNttOp::ComputeQ: {
            const uint64_t qDeg = r.nCols;
            const Goldilocks::Element shiftIn = Goldilocks::exp(Goldilocks::inv(Goldilocks::shift()), N);
            ntt.computeQColMajor(/*offset_cmQ=*/NExt * PROVER_Q_DIM, /*offset_q=*/0, qDeg, PROVER_Q_DIM, shiftIn,
                                 r.nBits, r.nBitsExt, qDeg * PROVER_Q_DIM, d_arena, stream, proverQStepLg(r));
            break;
        }
        }
    }
}

static void PROVER_BLOCK_GPU_BENCH(benchmark::State &state)
{
    uint32_t gpu_id = 0;
    CHECKCUDAERR(cudaGetDevice((int *)&gpu_id));
    NTTGoldilocksGPU gpu_ntt(MAX_LOG_DOMAIN, 1, &gpu_id);
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    nttAttachLdeHelper(stream);

    constexpr size_t nRows = sizeof(kProverBlock) / sizeof(kProverBlock[0]);
    size_t arenaElems = 0;
    for (const ProverNttRow &r : kProverBlock) arenaElems = std::max(arenaElems, proverRowElems(r));
    size_t freeB = 0, totalB = 0;
    CHECKCUDAERR(cudaMemGetInfo(&freeB, &totalB));
    if (arenaElems * sizeof(gl64_t) > (size_t)(0.9 * (double)freeB)) {
        state.SkipWithError("skip: the largest call does not fit in GPU memory");
        nttDetachLdeHelper(stream);
        CHECKCUDAERR(cudaStreamDestroy(stream));
        NTTGoldilocksGPU::freeConstants();
        return;
    }
    gl64_t *d_arena;
    CHECKCUDAERR(cudaMalloc((void **)&d_arena, arenaElems * sizeof(gl64_t)));
    // Field values do not change the timing; any data will do.
    dim3 thr(128), blk((arenaElems + 127) / 128);
    initTraceKernel<<<blk, thr, 0, stream>>>(d_arena, arenaElems, 1);

    cudaEvent_t ev[nRows + 1];
    for (cudaEvent_t &e : ev) CHECKCUDAERR(cudaEventCreate(&e));

    // Warm up: tables, helper stream, first-touch of the arena.
    for (const ProverNttRow &r : kProverBlock) proverRowRun(gpu_ntt, r, d_arena, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    double rowMs[nRows] = {};
    for (auto _ : state) {
        CHECKCUDAERR(cudaEventRecord(ev[0], stream));
        for (size_t i = 0; i < nRows; i++) {
            proverRowRun(gpu_ntt, kProverBlock[i], d_arena, stream);
            CHECKCUDAERR(cudaEventRecord(ev[i + 1], stream));
        }
        CHECKCUDAERR(cudaEventSynchronize(ev[nRows]));
        float total = 0.0f;
        CHECKCUDAERR(cudaEventElapsedTime(&total, ev[0], ev[nRows]));
        for (size_t i = 0; i < nRows; i++) {
            float ms = 0.0f;
            CHECKCUDAERR(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
            rowMs[i] += ms;
        }
        state.SetIterationTime(total / 1e3);
    }
    for (size_t i = 0; i < nRows; i++)
        state.counters[kProverBlock[i].name] = rowMs[i] / (double)state.iterations();

    for (cudaEvent_t &e : ev) CHECKCUDAERR(cudaEventDestroy(e));
    CHECKCUDAERR(cudaFree(d_arena));
    nttDetachLdeHelper(stream);
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// ===================================================================
// Registration
// ===================================================================

#define NCOLS_ARGS ->Arg(24)->Arg(36)->Arg(56)

BENCHMARK(NTT_GPU_BENCH)
    ->Unit(benchmark::kMillisecond)
    NCOLS_ARGS
    ->UseRealTime();

BENCHMARK(INTT_GPU_BENCH)
    ->Unit(benchmark::kMillisecond)
    NCOLS_ARGS
    ->UseRealTime();

BENCHMARK(LDE_GPU_BENCH)
    ->Unit(benchmark::kMillisecond)
    NCOLS_ARGS
    ->UseRealTime();

#undef NCOLS_ARGS

BENCHMARK(PROVER_BLOCK_GPU_BENCH)
    ->Unit(benchmark::kMillisecond)
    ->UseManualTime();

// LDE backend comparison: each row runs BOTH backends at one (nBits, nCols) and reports
// tiled_ms / colMajor_ms / colMajor_speedup counters side by side.
BENCHMARK(LDE_COMPARE_BENCH)
    ->Unit(benchmark::kMillisecond)
    ->ArgNames({"nBits", "nCols"})
    ->Apply(LdeCompareArgs)
    ->UseManualTime();

// ---------------------------------------------------------------------------
// BENCHMARK_MAIN() -- sole entry point for the benchsgpu binary.
// GPU bench files do NOT link -lbenchmark_main, so exactly one .cu file
// must provide main().
// ---------------------------------------------------------------------------
BENCHMARK_MAIN();
