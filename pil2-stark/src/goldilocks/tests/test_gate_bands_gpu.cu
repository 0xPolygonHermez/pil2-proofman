// The GPU expander is a second implementation of the band fill, written against gl64_t. GPU proofs
// run it in place of the host expander, so the two must produce byte-identical traces; drift would
// only show up as a proof that fails to verify.

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#include "../src/goldilocks_base_field.hpp"

#include "recursion_trace/gate_bands/gate_bands.hpp"
#include "recursion_trace/gate_bands/gate_bands_cpu.hpp"
#include "recursion_trace/gate_bands/gate_bands_blake3.hpp"

// Pulled in directly so the test needs no extra link rule; the prover library compiles the
// same file separately.
#include "recursion_trace/gate_bands/gate_bands_gpu.cu"

using GL = Goldilocks::Element;

/// The same host-vs-device comparison for the BLAKE3 kinds. Their multiplicities are the one place
/// the two backends genuinely differ -- a host thread reduces a private buffer, a device thread
/// adds atomically into the trace -- so an exact match over the table columns is the real assertion
/// here, not just the permutation cells. BLOCKS cycles the three kinds; with enough of them the
/// device kernel runs several CUDA blocks and a partial last one.
static void expectBlake3Matches(const uint64_t LANES, const uint64_t BLOCKS)
{
    namespace b3 = gate_bands::blake3;
    constexpr uint64_t BAND = 18;
    const uint64_t nCols = b3::stage1_cols(LANES, BAND);
    const uint64_t nRows = b3::TABLE_SIZE;   // exactly the rows the table multiplicities need

    const uint64_t V = gate_bands::GATE_BAND_FORMAT_VERSION;
    // aux: LANES low, band width high -- expand_gate_bands rejects a BLAKE3 air with band 0.
    std::vector<uint64_t> exec{exec_layout::EXEC_MAGIC | exec_layout::EXEC_FORMAT_VERSION, 0, 0, 0,
                               V, BLOCKS, LANES | (BAND << 32)};
    const uint64_t kinds[3] = {GB_BLAKE3_NODE, GB_BLAKE3_COMPRESS_CHUNK, GB_BLAKE3_COMPRESS_PARENT};
    ASSERT_LE(BLOCKS * b3::CLOCKS, nRows);
    std::vector<uint64_t> bands;
    for (uint64_t k = 0; k < BLOCKS; k++) {
        bands.push_back(k * b3::CLOCKS);
        bands.push_back(kinds[k % 3]);
        bands.push_back(11);   // flags
    }
    exec.insert(exec.end(), bands.begin(), bands.end());

    // Boundary cells for every lane of every block, distinct so an indexing slip cannot pass.
    std::vector<GL> seed(nRows * nCols, Goldilocks::zero());
    for (uint64_t k = 0; k < BLOCKS; k++) {
        for (uint64_t l = 0; l < LANES; l++) {
            const uint64_t row = k * b3::CLOCKS + l;
            for (int j = 0; j < 18; j++) {
                seed[row * nCols + j] = Goldilocks::fromU64(
                    0x9E3779B97F4A7C15ull * ((k * LANES + l) * 18 + j + 1) % GOLDILOCKS_PRIME);
            }
        }
    }

    // Garbage in the multiplicity columns, which is what the device actually receives: the host
    // copies the whole stage-1 trace up, and nothing has cleared these. The host expander
    // overwrites them by assignment; the device adds into them, so its zeroing pass is
    // load-bearing and this is what makes the test say so.
    const auto Lseed = b3::layout(LANES, BAND);
    for (uint64_t i = 0; i < nRows; i++) {
        seed[i * nCols + Lseed.mul_table] = Goldilocks::fromU64(0xDEAD0000ull + i);
        seed[i * nCols + Lseed.mul_range] = Goldilocks::fromU64(0xBEEF0000ull + i);
    }

    std::vector<GL> host = seed;
    const gate_bands::ExpandResult hostRes =
        gate_bands::expand_gate_bands(host.data(), exec.data(), nCols, exec.size(), nRows);
    ASSERT_EQ((int)hostRes.status, (int)gate_bands::ExpandStatus::Ok);
    ASSERT_EQ(hostRes.nBands, BLOCKS);

    uint64_t *d_trace = nullptr, *d_bands = nullptr;
    const size_t traceBytes = seed.size() * sizeof(uint64_t);
    ASSERT_EQ(cudaMalloc(&d_trace, traceBytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_bands, bands.size() * sizeof(uint64_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_trace, seed.data(), traceBytes, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_bands, bands.data(), bands.size() * sizeof(uint64_t),
                         cudaMemcpyHostToDevice), cudaSuccess);

    // The dense multiplicity scratch AirInstanceInfo owns in production; the counters accumulate
    // here and one kernel scatters them into the trace's two columns, which is what this test then
    // compares against the host expander's own tally.
    const size_t mulWords = gateBandScratchWordsGPU((uint64_t)gate_bands::Family::Blake3);
    uint64_t *d_mul = nullptr;
    ASSERT_EQ(cudaMalloc(&d_mul, mulWords * sizeof(uint64_t)), cudaSuccess);

    expandGateBandsGPU(d_trace, nCols, nRows, d_bands, BLOCKS, LANES | (BAND << 32),
                       (uint64_t)gate_bands::Family::Blake3, d_mul, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint64_t> device(seed.size());
    ASSERT_EQ(cudaMemcpy(device.data(), d_trace, traceBytes, cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(d_trace);
    cudaFree(d_bands);
    cudaFree(d_mul);

    uint64_t diffs = 0;
    for (uint64_t r = 0; r < nRows; r++) {
        for (uint64_t c = 0; c < nCols; c++) {
            const uint64_t h = Goldilocks::toU64(host[r * nCols + c]);
            const uint64_t g = device[r * nCols + c];
            if (h != g && ++diffs <= 8) {
                ADD_FAILURE() << "row " << r << " col " << c << ": host " << h << " device " << g;
            }
        }
    }
    ASSERT_EQ(diffs, 0u) << diffs << " cells differ between the host and device BLAKE3 expanders";

    // Not vacuous: the counts are the ones these blocks and lanes actually look up.
    uint64_t tableTotal = 0, rangeTotal = 0;
    for (uint64_t i = 0; i < b3::TABLE_SIZE; i++) tableTotal += device[i * nCols + Lseed.mul_table];
    for (uint64_t i = 0; i < b3::RANGE_SIZE; i++) rangeTotal += device[i * nCols + Lseed.mul_range];
    EXPECT_EQ(tableTotal, BLOCKS * LANES * (16 * b3::CLOCKS + 4 * 16));
    EXPECT_EQ(rangeTotal, BLOCKS * LANES * 4 * b3::CLOCKS);
}

TEST(GateBandsGPU, MatchesTheHostExpanderOnBlake3)
{
    expectBlake3Matches(2, 3);
}

// 70 bands: 3 CUDA blocks at 2 lanes (32 bands each), 5 at 4 lanes (16), and at 3 lanes (21 per
// block, one thread idle) a lane count that does not divide the block.
TEST(GateBandsGPU, MatchesTheHostExpanderOnBlake3AcrossBlocks)
{
    for (const uint64_t lanes : {2ull, 3ull, 4ull}) {
        SCOPED_TRACE("lanes " + std::to_string(lanes));
        expectBlake3Matches(lanes, 70);
    }
}
