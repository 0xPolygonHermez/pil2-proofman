// ---------------------------------------------------------------------------
// bench_hash_families_cpu.cpp -- the hash families (blake3, SHA-256,
// Keccak-256) through the classes the CPU prover calls, on one trace shape: the
// whole Merkle tree of a 2^22-row, 38-column extended trace (row-major, every
// thread), with the family's arity, and the grinding search.
//
// No BENCHMARK_MAIN() here -- another bench file defines it for the binary.
// ---------------------------------------------------------------------------
#include <benchmark/benchmark.h>
#include <cstdint>
#include <vector>
#include "../src/blake3_goldilocks.hpp"
#include "../src/hash_goldilocks.hpp"

namespace {

constexpr uint64_t HF_NROWS = 1ULL << 22;

template <class H>
void hfTreeCpu(benchmark::State &state)
{
    const uint64_t nCols = state.range(0);
    std::vector<Goldilocks::Element> trace(HF_NROWS * nCols);
#pragma omp parallel for
    for (uint64_t i = 0; i < trace.size(); ++i) trace[i].fe = (i * 0x9E3779B97F4A7C15ull) ^ (i >> 7);
    std::vector<Goldilocks::Element> tree(2 * HF_NROWS * 4);
    for (auto _ : state) H::merkletree(tree.data(), trace.data(), nCols, HF_NROWS, H::ARITY);
}

// Nonces searched per second: every nonce up to the minimal one is tried.
template <class H>
void hfGrindingCpu(benchmark::State &state)
{
    const uint32_t n_bits = (uint32_t)state.range(0);
    uint64_t it = 0, tried = 0;
    for (auto _ : state)
    {
        ++it;
        const uint64_t in[3] = {it * 123456789ull, it * 1000 + 1, it + 2};
        uint64_t nonce = 0;
        H::grinding(nonce, in, n_bits);
        tried += nonce + 1;
    }
    state.counters["nonces/s"] = benchmark::Counter((double)tried, benchmark::Counter::kIsRate);
}

}  // namespace

#define HF_BENCH_CPU(NAME, H)                                                                           \
    BENCHMARK_TEMPLATE(hfTreeCpu, H)->Name("hfTreeCpu<" #NAME ">")->Unit(benchmark::kMillisecond)       \
        ->Arg(38)->UseRealTime();                                                                       \
    BENCHMARK_TEMPLATE(hfGrindingCpu, H)->Name("hfGrindingCpu<" #NAME ">")->Unit(benchmark::kMillisecond) \
        ->Arg(20)->Iterations(16)->UseRealTime();

HF_BENCH_CPU(BLAKE3, Blake3Goldilocks)
HF_BENCH_CPU(SHA256, Sha256Goldilocks)
HF_BENCH_CPU(KECCAK256, Keccak256Goldilocks)
