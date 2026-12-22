// ---------------------------------------------------------------------------
// bench_hash_families_gpu.cu -- the hash families (blake3, SHA-256,
// Keccak-256) through the classes the GPU prover calls, on one trace shape, so
// their commit costs compare directly: leaves (linearHash), the levels above
// them (reduceLevels), the whole tree, and the grinding hash rate. Each tree
// has its family's arity.
//
// Shapes: 2^23 extended rows (a 2^22-row air at blowup 2), ColMajor, 38 columns
// (Main packed) and 245 (Main lane-packed).
//
// No BENCHMARK_MAIN() here -- bench_ntt_gpu.cu defines it for the whole binary.
// ---------------------------------------------------------------------------
#include <benchmark/benchmark.h>
#include <cstdint>
#include <vector>

#include "../src/blake3_goldilocks.cuh"
#include "../src/hash_goldilocks.cuh"

namespace {

constexpr uint64_t HF_NROWS = 1ULL << 23;

__global__ void hfInitKernel(uint64_t *d, uint64_t n)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (i * 0x9E3779B97F4A7C15ull) ^ (i >> 7);
}

uint64_t *hfAlloc(uint64_t words, cudaStream_t s)
{
    uint64_t *d;
    CHECKCUDAERR(cudaMalloc((void **)&d, words * sizeof(uint64_t)));
    hfInitKernel<<<(uint32_t)((words + 255) / 256), 256, 0, s>>>(d, words);
    CHECKCUDAERR(cudaStreamSynchronize(s));
    return d;
}

// What of the commit to time.
enum class Part { Leaves, Nodes, Tree };

template <class H>
void hfTree(benchmark::State &state, Part part)
{
    cudaStream_t s;
    CHECKCUDAERR(cudaStreamCreate(&s));
    const uint64_t nCols = state.range(0);
    uint64_t *d_trace = hfAlloc(HF_NROWS * nCols, s);
    uint64_t *d_tree = hfAlloc(2 * HF_NROWS * 4, s);

    auto run = [&]() {
        if (part == Part::Leaves) H::linearHash(d_tree, d_trace, nCols, HF_NROWS, Layout::ColMajor, s);
        else if (part == Part::Nodes) H::reduceLevels(H::ARITY, d_tree, HF_NROWS, s);
        else H::merkletree(H::ARITY, d_tree, d_trace, nCols, HF_NROWS, Layout::ColMajor, s);
        CHECKCUDAERR(cudaStreamSynchronize(s));
    };
    run();   // warm up
    for (auto _ : state) run();

    CHECKCUDAERR(cudaFree(d_trace));
    CHECKCUDAERR(cudaFree(d_tree));
    CHECKCUDAERR(cudaStreamDestroy(s));
}

// Time to find the minimal nonce at n_bits, over fixed challenges. The nonces differ per family, so
// the comparable figure is the counter: nonces searched per second (every nonce up to the minimal
// one is tried).
template <class H>
void hfGrinding(benchmark::State &state)
{
    cudaStream_t s;
    CHECKCUDAERR(cudaStreamCreate(&s));
    const uint32_t n_bits = (uint32_t)state.range(0);
    uint64_t *d_buf;   // [c0, c1, c2, nonce, counter]
    CHECKCUDAERR(cudaMalloc((void **)&d_buf, 5 * sizeof(uint64_t)));
    auto grind = [&](uint64_t it) {
        const uint64_t in[3] = {it * 123456789ull, it * 1000 + 1, it + 2};
        CHECKCUDAERR(cudaMemcpy(d_buf, in, sizeof(in), cudaMemcpyHostToDevice));
        H::grinding(d_buf + 3, d_buf + 4, d_buf, n_bits, s);
        CHECKCUDAERR(cudaStreamSynchronize(s));
    };
    uint64_t it = 0;
    for (auto _ : state) grind(++it);

    // Untimed: the same searches again, to count the nonces they tried.
    uint64_t tried = 0;
    for (uint64_t i = 1; i <= it; ++i)
    {
        grind(i);
        uint64_t nonce = 0;
        CHECKCUDAERR(cudaMemcpy(&nonce, d_buf + 3, sizeof(nonce), cudaMemcpyDeviceToHost));
        tried += nonce + 1;
    }
    state.counters["nonces/s"] = benchmark::Counter((double)tried, benchmark::Counter::kIsRate);
    CHECKCUDAERR(cudaFree(d_buf));
    CHECKCUDAERR(cudaStreamDestroy(s));
}

}  // namespace

#define HF_BENCH(NAME, H)                                                                              \
    BENCHMARK_TEMPLATE1_CAPTURE(hfTree, H, NAME##_LEAVES, Part::Leaves)->Unit(benchmark::kMillisecond)   \
        ->Arg(38)->Arg(245)->UseRealTime();                                                            \
    BENCHMARK_TEMPLATE1_CAPTURE(hfTree, H, NAME##_NODES, Part::Nodes)->Unit(benchmark::kMillisecond)     \
        ->Arg(38)->UseRealTime();                                                                      \
    BENCHMARK_TEMPLATE1_CAPTURE(hfTree, H, NAME##_TREE, Part::Tree)->Unit(benchmark::kMillisecond)       \
        ->Arg(38)->Arg(245)->UseRealTime();                                                            \
    BENCHMARK_TEMPLATE(hfGrinding, H)->Name("hfGrinding<" #NAME ">")->Unit(benchmark::kMillisecond)     \
        ->Arg(24)->Iterations(64)->UseRealTime();

HF_BENCH(BLAKE3, Blake3GoldilocksGPU)
HF_BENCH(SHA256, Sha256GoldilocksGPU)
HF_BENCH(KECCAK256, Keccak256GoldilocksGPU)
