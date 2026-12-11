#include <gtest/gtest.h>
#include "../src/poseidon2_goldilocks.cuh"
#include "../src/poseidon2_goldilocks.hpp"
#include "../src/goldilocks_tooling.hpp"
#include "../src/ntt_goldilocks.hpp"
#include "../src/ntt_goldilocks.cuh"
#include "../src/ntt_lde_helper.cuh"
#include "../src/goldilocks_tooling.cuh"

TEST(GOLDILOCKS_TEST, ntt_gpu_intt_roundtrip)
{
    constexpr uint64_t n_bits = 20;
    constexpr uint64_t domain_size = 1ULL << n_bits;
    constexpr uint64_t nCols = 1;

    // Build Fibonacci input
    std::vector<Goldilocks::Element> h_original(domain_size);
    h_original[0] = h_original[1] = Goldilocks::one();
    for (uint64_t i = 2; i < domain_size; i++)
        h_original[i] = h_original[i-1] + h_original[i-2];

    // CPU NTT: time domain → frequency domain
    std::vector<Goldilocks::Element> h_ntt(h_original);
    NTT_Goldilocks cpu_ntt(domain_size);
    cpu_ntt.NTT(h_ntt.data(), h_ntt.data(), domain_size);

    // Upload frequency-domain data to GPU
    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(20, 1, &gpu_id);

    gl64_t *d_data;
    CHECKCUDAERR(cudaMalloc((void**)&d_data, domain_size * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMemcpy(d_data, h_ntt.data(), domain_size * sizeof(gl64_t), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    // GPU INTT: frequency domain → time domain
    gpu_ntt.INTT(d_data, n_bits, nCols, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // Download result and compare with original
    std::vector<Goldilocks::Element> h_result(domain_size);
    CHECKCUDAERR(cudaMemcpy(h_result.data(), d_data, domain_size * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));

    for (uint64_t i = 0; i < domain_size; i++)
        ASSERT_EQ(Goldilocks::toU64(h_result[i]), Goldilocks::toU64(h_original[i])) << "Mismatch at i=" << i;

    CHECKCUDAERR(cudaFree(d_data));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// ColMajor engine against the CPU reference, column by column. NTT/INTT at the pass-split boundary
// (lg 17-19); LDE over blowups 2^1..2^14, which sets how many leading stages of the fused first launch
// see a zero-padded input (fewer than, equal to and more than its radix), for one-, two- and three-pass
// extended sizes.
TEST(GOLDILOCKS_TEST, ntt_gpu_colmajor_shapes)
{
    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(24, 1, &gpu_id);
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    auto fill = [](std::vector<Goldilocks::Element> &v, uint64_t seed) {
        uint64_t x = 0x9E3779B97F4A7C15ULL + seed;
        for (auto &e : v) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            e = Goldilocks::fromU64(x);
        }
    };
    std::vector<Goldilocks::Element> h_out;
    auto check = [&](const gl64_t *d, const std::vector<Goldilocks::Element> &ref, const char *what) {
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        h_out.resize(ref.size());
        CHECKCUDAERR(cudaMemcpy(h_out.data(), d, ref.size() * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));
        for (uint64_t i = 0; i < ref.size(); i++)
            ASSERT_EQ(Goldilocks::toU64(h_out[i]), Goldilocks::toU64(ref[i])) << what << " mismatch at i=" << i;
    };

    // Column-major data, col c at [c * N, (c + 1) * N).
    for (uint64_t n_bits : {17, 18, 19}) {
        for (uint64_t nCols : {3, 37}) {
            SCOPED_TRACE("n_bits=" + std::to_string(n_bits) + " nCols=" + std::to_string(nCols));
            const uint64_t N = 1ULL << n_bits;
            std::vector<Goldilocks::Element> h_in(N * nCols), h_ntt(N * nCols), h_intt(N * nCols);
            fill(h_in, n_bits * 131 + nCols);
            NTT_Goldilocks cpu_ntt(N);
            for (uint64_t c = 0; c < nCols; c++) {
                cpu_ntt.NTT(&h_ntt[c * N], &h_in[c * N], N);
                cpu_ntt.INTT(&h_intt[c * N], &h_in[c * N], N);
            }
            gl64_t *d_a;
            CHECKCUDAERR(cudaMalloc((void**)&d_a, N * nCols * sizeof(gl64_t)));
            CHECKCUDAERR(cudaMemcpy(d_a, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
            gpu_ntt.nttColMajor(d_a, n_bits, nCols, stream);
            check(d_a, h_ntt, "NTT");
            CHECKCUDAERR(cudaMemcpy(d_a, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
            gpu_ntt.inttColMajor(d_a, n_bits, nCols, stream);
            check(d_a, h_intt, "INTT");
            CHECKCUDAERR(cudaFree(d_a));
        }
    }

    // LDE checked through the inverse transforms (the DIF kernels, validated above): with c = INTT_N(x),
    // INTT_NExt(LDE(x)) must be c_j * shift^j for j < N and zero above.
    struct Shape { uint64_t n_bits, n_bits_ext, nCols; };
    const Shape shapes[] = {
        {3, 10, 3},   {4, 10, 3},   {9, 10, 3},                 // one pass
        {12, 13, 5},  {6, 12, 5},   {10, 18, 3},  {17, 19, 37}, // two passes
        {19, 20, 3},  {19, 21, 3},  {18, 22, 5},  {6, 20, 3},   // three passes
        {21, 22, 3},  {22, 23, 2},
        {19, 21, 40}, {20, 22, 9},  {21, 22, 5},                // several iNTT batches and forward sub-chunks
        {23, 24, 2},  {18, 22, 3},                              // largest basic shape, vadcop_final
    };
    // Second pass with a helper stream attached: the batches alternate over two streams and the raw
    // words must not change.
    std::vector<uint64_t> soloHash;
    for (int withHelper = 0; withHelper < 2; withHelper++) {
    if (withHelper) nttAttachLdeHelper(stream);
    uint64_t shapeIdx = 0;
    for (const Shape &sh : shapes) {
        SCOPED_TRACE("LDE " + std::to_string(sh.n_bits) + "->" + std::to_string(sh.n_bits_ext) +
                     " nCols=" + std::to_string(sh.nCols) + (withHelper ? " two streams" : ""));
        const uint64_t N = 1ULL << sh.n_bits, NExt = 1ULL << sh.n_bits_ext, nCols = sh.nCols;
        std::vector<Goldilocks::Element> h_in(N * nCols), h_coef(N * nCols), h_q(NExt * nCols);
        fill(h_in, sh.n_bits * 1009 + sh.n_bits_ext * 31 + nCols);
        gl64_t *d_a, *d_ext;
        CHECKCUDAERR(cudaMalloc((void**)&d_a,   N    * nCols * sizeof(gl64_t)));
        CHECKCUDAERR(cudaMalloc((void**)&d_ext, NExt * nCols * sizeof(gl64_t)));
        CHECKCUDAERR(cudaMemcpy(d_a, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
        gpu_ntt.LDE(d_ext, 0, d_a, 0, sh.n_bits, sh.n_bits_ext, nCols, timer, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        {
            // Raw device words (not canonicalized): equal with and without the helper, and printed
            // on request to compare two builds bit for bit.
            CHECKCUDAERR(cudaMemcpy(h_q.data(), d_ext, NExt * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
            uint64_t h = 1469598103934665603ULL;
            const uint64_t *w = (const uint64_t *)h_q.data();
            for (uint64_t i = 0; i < NExt * nCols; i++) h = (h ^ w[i]) * 1099511628211ULL;
            if (getenv("NTT_TEST_RAW_HASH") != nullptr)
                printf("RAWHASH %lu %lu %lu %016lx\n", sh.n_bits, sh.n_bits_ext, nCols, h);
            if (!withHelper) soloHash.push_back(h);
            else ASSERT_EQ(h, soloHash[shapeIdx]) << "two-stream LDE differs";
            shapeIdx++;
        }
        {
            // The preserving and the in-place (equal bases) layouts must give the same raw words.
            std::vector<uint64_t> h_ref(NExt * nCols), h_alt(NExt * nCols), h_src(N * nCols);
            CHECKCUDAERR(cudaMemcpy(h_ref.data(), d_ext, NExt * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
            gl64_t *d_alt, *d_scratch;
            const uint64_t scratchCols = 5;
            CHECKCUDAERR(cudaMalloc((void**)&d_alt, NExt * nCols * sizeof(gl64_t)));
            CHECKCUDAERR(cudaMalloc((void**)&d_scratch, N * scratchCols * sizeof(gl64_t)));
            // The LDE above ran its iNTT in place over the source.
            CHECKCUDAERR(cudaMemcpy(d_a, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
            gpu_ntt.ldeColMajor(d_alt, d_a, sh.n_bits, sh.n_bits_ext, nCols, stream, true, d_scratch, N * scratchCols);
            CHECKCUDAERR(cudaStreamSynchronize(stream));
            CHECKCUDAERR(cudaMemcpy(h_alt.data(), d_alt, NExt * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
            CHECKCUDAERR(cudaMemcpy(h_src.data(), d_a, N * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
            ASSERT_EQ(memcmp(h_alt.data(), h_ref.data(), NExt * nCols * sizeof(uint64_t)), 0) << "preserving LDE differs";
            ASSERT_EQ(memcmp(h_src.data(), h_in.data(), N * nCols * sizeof(uint64_t)), 0) << "preserving LDE changed its source";
            CHECKCUDAERR(cudaMemset(d_alt, 0xCD, NExt * nCols * sizeof(gl64_t)));
            CHECKCUDAERR(cudaMemcpy(d_alt, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
            gpu_ntt.ldeColMajor(d_alt, d_alt, sh.n_bits, sh.n_bits_ext, nCols, stream, false, d_scratch, N);
            CHECKCUDAERR(cudaStreamSynchronize(stream));
            CHECKCUDAERR(cudaMemcpy(h_alt.data(), d_alt, NExt * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
            ASSERT_EQ(memcmp(h_alt.data(), h_ref.data(), NExt * nCols * sizeof(uint64_t)), 0) << "in-place LDE differs";
            CHECKCUDAERR(cudaFree(d_alt));
            CHECKCUDAERR(cudaFree(d_scratch));
        }
        gpu_ntt.inttColMajor(d_ext, sh.n_bits_ext, nCols, stream);
        CHECKCUDAERR(cudaMemcpy(d_a, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
        gpu_ntt.inttColMajor(d_a, sh.n_bits, nCols, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        CHECKCUDAERR(cudaMemcpy(h_q.data(), d_ext, NExt * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
        CHECKCUDAERR(cudaMemcpy(h_coef.data(), d_a, N * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
        for (uint64_t c = 0; c < nCols; c++) {
            Goldilocks::Element pw = Goldilocks::one();
            for (uint64_t j = 0; j < NExt; j++) {
                const uint64_t want = j < N ? Goldilocks::toU64(h_coef[c * N + j] * pw) : 0;
                ASSERT_EQ(Goldilocks::toU64(h_q[c * NExt + j]), want) << "LDE coefficient mismatch at col=" << c << " j=" << j;
                if (j < N) pw = pw * Goldilocks::shift();
            }
        }
        CHECKCUDAERR(cudaFree(d_a));
        CHECKCUDAERR(cudaFree(d_ext));
    }
    if (withHelper) nttDetachLdeHelper(stream);
    }
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// Round-trip test: GPU NTT → GPU INTT must recover the original input.
TEST(GOLDILOCKS_TEST, ntt_gpu_ntt_intt_roundtrip)
{
    constexpr uint64_t n_bits = 20;
    constexpr uint64_t domain_size = 1ULL << n_bits;
    constexpr uint64_t nCols = 1;

    // Build Fibonacci input
    std::vector<Goldilocks::Element> h_original(domain_size);
    h_original[0] = h_original[1] = Goldilocks::one();
    for (uint64_t i = 2; i < domain_size; i++)
        h_original[i] = h_original[i-1] + h_original[i-2];

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(n_bits, 1, &gpu_id);

    gl64_t *d_data;
    CHECKCUDAERR(cudaMalloc((void**)&d_data, domain_size * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMemcpy(d_data, h_original.data(), domain_size * sizeof(gl64_t), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    // GPU NTT then GPU INTT should recover original
    gpu_ntt.NTT(d_data, n_bits, nCols, stream);
    gpu_ntt.INTT(d_data, n_bits, nCols, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    std::vector<Goldilocks::Element> h_result(domain_size);
    CHECKCUDAERR(cudaMemcpy(h_result.data(), d_data, domain_size * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));

    for (uint64_t i = 0; i < domain_size; i++)
        ASSERT_EQ(Goldilocks::toU64(h_result[i]), Goldilocks::toU64(h_original[i])) << "Mismatch at i=" << i;

    CHECKCUDAERR(cudaFree(d_data));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// Round-trip test: CPU NTT → GPU INTT must recover the original input, nCols=TILE_WIDTH.
TEST(GOLDILOCKS_TEST, ntt_gpu_intt_multicol)
{
    constexpr uint64_t n_bits  = 16;
    constexpr uint64_t nRows   = 1ULL << n_bits;
    constexpr uint64_t nCols   = TILE_WIDTH;
    constexpr uint64_t nElems  = nRows * nCols;

    // Build Fibonacci input in row-major order
    std::vector<Goldilocks::Element> h_original(nElems);
    h_original[0] = h_original[1] = Goldilocks::one();
    for (uint64_t i = 2; i < nElems; i++)
        h_original[i] = h_original[i-1] + h_original[i-2];

    // CPU NTT over all columns at once (row-major interleaved layout)
    std::vector<Goldilocks::Element> h_ntt(h_original);
    NTT_Goldilocks cpu_ntt(nRows);
    cpu_ntt.NTT(h_ntt.data(), h_ntt.data(), nRows, nCols);

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(16, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    // INTT(nBits=16, nCols=4) resolves to Layout::ColMajor (flat). Lay the input
    // out the SAME way (fromRowMajorToColMajor with ColMajor) so the in-place transform reads it
    // correctly, then read the result back with the matching flat formula (col*nRows + row).
    gl64_t *d_flat, *d_colmajor;
    CHECKCUDAERR(cudaMalloc((void**)&d_flat,     nElems * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_colmajor, nElems * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMemcpy(d_flat, h_ntt.data(), nElems * sizeof(gl64_t), cudaMemcpyHostToDevice));
    fromRowMajorToColMajor(nRows, nCols, d_flat, d_colmajor, Layout::ColMajor, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // GPU INTT in-place on flat column-major data
    gpu_ntt.INTT(d_colmajor, n_bits, nCols, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // Download flat column-major result and reorder back to row-major (col*nRows + row).
    std::vector<Goldilocks::Element> h_colmajor(nElems);
    CHECKCUDAERR(cudaMemcpy(h_colmajor.data(), d_colmajor, nElems * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));

    std::vector<Goldilocks::Element> h_result(nElems);
    for (uint64_t row = 0; row < nRows; row++)
        for (uint64_t col = 0; col < nCols; col++)
            h_result[row * nCols + col] = h_colmajor[col * nRows + row];

    for (uint64_t i = 0; i < nElems; i++)
        ASSERT_EQ(Goldilocks::toU64(h_result[i]), Goldilocks::toU64(h_original[i]))
            << "Mismatch at i=" << i;

    CHECKCUDAERR(cudaFree(d_flat));
    CHECKCUDAERR(cudaFree(d_colmajor));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// Correctness test: GPU LDE must match CPU LDE element-by-element.
TEST(GOLDILOCKS_TEST, ntt_gpu_lde)
{
    constexpr uint64_t n_bits     = 12;
    constexpr uint64_t n_bits_ext = 14; // 4× blowup
    constexpr uint64_t nRows      = 1ULL << n_bits;
    constexpr uint64_t nRows_ext  = 1ULL << n_bits_ext;
    constexpr uint64_t nCols      = 1;

    std::vector<Goldilocks::Element> h_input(nRows);
    for (uint64_t i = 0; i < nRows; i++)
        h_input[i] = Goldilocks::fromU64(i + 1);

    // CPU reference
    std::vector<Goldilocks::Element> h_cpu(nRows_ext);
    NTT_Goldilocks cpu_ntt(nRows_ext);
    cpu_ntt.LDE(h_cpu.data(), h_input.data(), nRows_ext, nRows, nCols);

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(24, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    gl64_t *d_src, *d_dst;
    CHECKCUDAERR(cudaMalloc((void**)&d_src, nRows     * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_dst, nRows_ext * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMemcpy(d_src, h_input.data(), nRows * sizeof(gl64_t), cudaMemcpyHostToDevice));

    gpu_ntt.LDE(d_dst, 0, d_src, 0, n_bits, n_bits_ext, nCols, timer, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    std::vector<Goldilocks::Element> h_gpu(nRows_ext);
    CHECKCUDAERR(cudaMemcpy(h_gpu.data(), d_dst, nRows_ext * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));

    for (uint64_t i = 0; i < nRows_ext; i++)
        ASSERT_EQ(Goldilocks::toU64(h_gpu[i]), Goldilocks::toU64(h_cpu[i]))
            << "LDE mismatch at i=" << i;

    CHECKCUDAERR(cudaFree(d_src));
    CHECKCUDAERR(cudaFree(d_dst));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// LDE + buildMerkleTreeGPU(Layout::ColMajor) root must match CPU merkletree_seq built from the same extended polynomial.
TEST(GOLDILOCKS_TEST, ntt_gpu_lde_merkletree)
{
    constexpr uint64_t n_bits     = 12;
    constexpr uint64_t n_bits_ext = 14;
    constexpr uint64_t nRows      = 1ULL << n_bits;
    constexpr uint64_t nRows_ext  = 1ULL << n_bits_ext;
    constexpr uint64_t nCols      = 1;
    constexpr uint32_t arity      = 3;

    std::vector<Goldilocks::Element> h_input(nRows);
    for (uint64_t i = 0; i < nRows; i++)
        h_input[i] = Goldilocks::fromU64(i + 1);

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    Poseidon2GoldilocksGPU<12>::initConstants(&gpu_id, 1);
    NTTGoldilocksGPU gpu_ntt(14, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    uint64_t tree_size = getTreeNumElements(nRows_ext, arity);

    gl64_t *d_src, *d_lde_mt;
    Goldilocks::Element *d_tree_gpu;
    CHECKCUDAERR(cudaMalloc((void**)&d_src,      nRows     * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_lde_mt,   nRows_ext * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_tree_gpu, tree_size * sizeof(Goldilocks::Element)));

    // GPU: LDE then merkle tree
    CHECKCUDAERR(cudaMemcpy(d_src, h_input.data(), nRows * sizeof(gl64_t), cudaMemcpyHostToDevice));
    gpu_ntt.LDE(d_lde_mt, 0, d_src, 0, n_bits, n_bits_ext, nCols, timer, stream);
    Poseidon2GoldilocksGPU<12>::merkletree(arity, (uint64_t*)d_tree_gpu, (uint64_t*)d_lde_mt, nCols, nRows_ext, Layout::ColMajor, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // CPU reference: LDE then merkletree_seq
    std::vector<Goldilocks::Element> h_cpu_lde(nRows_ext);
    NTT_Goldilocks cpu_ntt(nRows_ext);
    cpu_ntt.LDE(h_cpu_lde.data(), h_input.data(), nRows_ext, nRows, nCols);

    std::vector<Goldilocks::Element> h_cpu_tree(tree_size);
    Poseidon2Goldilocks<12>::merkletree(h_cpu_tree.data(), h_cpu_lde.data(), nCols, nRows_ext, arity, Poseidon2Mode::Scalar);

    // Download GPU root and compare with CPU root element by element
    std::vector<Goldilocks::Element> h_gpu_root(HASH_SIZE);
    CHECKCUDAERR(cudaMemcpy(h_gpu_root.data(), d_tree_gpu + (tree_size - HASH_SIZE),
                             HASH_SIZE * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));

    Goldilocks::Element *h_cpu_root = h_cpu_tree.data() + (tree_size - HASH_SIZE);
    for (int i = 0; i < HASH_SIZE; i++)
        ASSERT_EQ(Goldilocks::toU64(h_gpu_root[i]), Goldilocks::toU64(h_cpu_root[i]))
            << "Merkle root mismatch at element " << i;

    CHECKCUDAERR(cudaFree(d_src));
    CHECKCUDAERR(cudaFree(d_lde_mt));
    CHECKCUDAERR(cudaFree(d_tree_gpu));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// LDE + buildMerkleTreeGPU with multiple columns. LDE(nBits=12,nCols=12) resolves to Layout::ColMajor
// (flat); input is laid out flat column-major, and the tree is built over the flat LDE output.
// GPU root must match CPU LDE + merkletree_seq (both row-major).
TEST(GOLDILOCKS_TEST, ntt_gpu_lde_merkletree_multicol)
{
    constexpr uint64_t n_bits     = 12;
    constexpr uint64_t n_bits_ext = 14;
    constexpr uint64_t nRows      = 1ULL << n_bits;
    constexpr uint64_t nRows_ext  = 1ULL << n_bits_ext;
    constexpr uint64_t nCols      = 12;
    constexpr uint32_t arity      = 3;

    // Row-major input: h_input[row * nCols + col]
    std::vector<Goldilocks::Element> h_input(nRows * nCols);
    for (uint64_t i = 0; i < nRows * nCols; i++)
        h_input[i] = Goldilocks::fromU64(i + 1);

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    Poseidon2GoldilocksGPU<12>::initConstants(&gpu_id, 1);
    NTTGoldilocksGPU gpu_ntt(14, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    uint64_t tree_size = getTreeNumElements(nRows_ext, arity);

    gl64_t *d_flat, *d_colmajor, *d_lde;
    Goldilocks::Element *d_tree_gpu;
    CHECKCUDAERR(cudaMalloc((void**)&d_flat,     nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_colmajor, nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_lde,      nRows_ext * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_tree_gpu, tree_size * sizeof(Goldilocks::Element)));

    // GPU: row-major → flat column-major → LDE + merkle tree
    CHECKCUDAERR(cudaMemcpy(d_flat, h_input.data(), nRows * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
    fromRowMajorToColMajor(nRows, nCols, d_flat, d_colmajor, Layout::ColMajor, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));
    gpu_ntt.LDE(d_lde, 0, d_colmajor, 0, n_bits, n_bits_ext, nCols, timer, stream);
    Poseidon2GoldilocksGPU<12>::merkletree(arity, (uint64_t*)d_tree_gpu, (uint64_t*)d_lde, nCols, nRows_ext, Layout::ColMajor, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // CPU reference: LDE (row-major) then merkletree_seq (row-major)
    std::vector<Goldilocks::Element> h_cpu_lde(nRows_ext * nCols);
    NTT_Goldilocks cpu_ntt(nRows_ext);
    cpu_ntt.LDE(h_cpu_lde.data(), h_input.data(), nRows_ext, nRows, nCols);

    std::vector<Goldilocks::Element> h_cpu_tree(tree_size);
    Poseidon2Goldilocks<12>::merkletree(h_cpu_tree.data(), h_cpu_lde.data(), nCols, nRows_ext, arity, Poseidon2Mode::Scalar);

    // Download GPU root and compare with CPU root
    std::vector<Goldilocks::Element> h_gpu_root(HASH_SIZE);
    CHECKCUDAERR(cudaMemcpy(h_gpu_root.data(), d_tree_gpu + (tree_size - HASH_SIZE),
                             HASH_SIZE * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));

    Goldilocks::Element *h_cpu_root = h_cpu_tree.data() + (tree_size - HASH_SIZE);
    for (int i = 0; i < HASH_SIZE; i++)
        ASSERT_EQ(Goldilocks::toU64(h_gpu_root[i]), Goldilocks::toU64(h_cpu_root[i]))
            << "Merkle root mismatch at element " << i << " (nCols=" << nCols << ")";

    CHECKCUDAERR(cudaFree(d_flat));
    CHECKCUDAERR(cudaFree(d_colmajor));
    CHECKCUDAERR(cudaFree(d_lde));
    CHECKCUDAERR(cudaFree(d_tree_gpu));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// Keccakf-like ColMajorTiled stage-1 flow through the legacy tiled reference backend (called
// directly: resolveLayout is always ColMajor now, so the dispatch no longer selects it).
// (1) GPU root must match CPU LDE + merkletree_seq (row-major reference). (2) The GPU root must be
// DETERMINISTIC across two independent runs (catches uninitialised in-tile padding reads).
TEST(GOLDILOCKS_TEST, ntt_gpu_lde_merkletree_tiled_keccakf)
{
    constexpr uint64_t n_bits     = 17;
    constexpr uint64_t n_bits_ext = 18;
    constexpr uint64_t nRows      = 1ULL << n_bits;
    constexpr uint64_t nRows_ext  = 1ULL << n_bits_ext;
    constexpr uint64_t nCols      = 600;          // > 500 -> ColMajorTiled
    constexpr uint32_t arity      = 3;

    std::vector<Goldilocks::Element> h_input(nRows * nCols);
    for (uint64_t i = 0; i < nRows * nCols; i++)
        h_input[i] = Goldilocks::fromU64((i * 2654435761ULL + 1) & 0xffffffffULL);

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    Poseidon2GoldilocksGPU<12>::initConstants(&gpu_id, 1);
    NTTGoldilocksGPU gpu_ntt(n_bits_ext, 1, &gpu_id);

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    TimerGPU timer(stream);

    uint64_t tree_size = getTreeNumElements(nRows_ext, arity);

    gl64_t *d_flat, *d_tiled, *d_lde;
    Goldilocks::Element *d_tree_gpu;
    CHECKCUDAERR(cudaMalloc((void**)&d_flat,     nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_tiled,    nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_lde,      nRows_ext * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_tree_gpu, tree_size * sizeof(Goldilocks::Element)));
    CHECKCUDAERR(cudaMemcpy(d_flat, h_input.data(), nRows * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));

    // CPU reference: LDE (row-major) then merkletree_seq (row-major)
    std::vector<Goldilocks::Element> h_cpu_lde(nRows_ext * nCols);
    NTT_Goldilocks cpu_ntt(nRows_ext);
    cpu_ntt.LDE(h_cpu_lde.data(), h_input.data(), nRows_ext, nRows, nCols);
    std::vector<Goldilocks::Element> h_cpu_tree(tree_size);
    Poseidon2Goldilocks<12>::merkletree(h_cpu_tree.data(), h_cpu_lde.data(), nCols, nRows_ext, arity, Poseidon2Mode::Scalar);
    const Goldilocks::Element *h_cpu_root = h_cpu_tree.data() + (tree_size - HASH_SIZE);

    std::vector<Goldilocks::Element> root_run0(HASH_SIZE), root_run1(HASH_SIZE);
    for (int run = 0; run < 2; run++) {
        // Wipe the LDE buffer between runs so a stale value can't masquerade as determinism.
        CHECKCUDAERR(cudaMemsetAsync(d_lde, 0xAB, nRows_ext * nCols * sizeof(gl64_t), stream));
        // row-major -> ColMajorTiled storage
        fromRowMajorToColMajor(nRows, nCols, d_flat, d_tiled, Layout::ColMajorTiled, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        gpu_ntt.ldeTiled(d_lde, d_tiled, n_bits, n_bits_ext, nCols, stream);
        Poseidon2GoldilocksGPU<12>::merkletree(arity, (uint64_t*)d_tree_gpu, (uint64_t*)d_lde, nCols, nRows_ext, Layout::ColMajorTiled, stream);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        std::vector<Goldilocks::Element> &dst = (run == 0) ? root_run0 : root_run1;
        CHECKCUDAERR(cudaMemcpy(dst.data(), d_tree_gpu + (tree_size - HASH_SIZE), HASH_SIZE * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost));
    }

    for (int i = 0; i < HASH_SIZE; i++)
        ASSERT_EQ(Goldilocks::toU64(root_run0[i]), Goldilocks::toU64(root_run1[i]))
            << "NON-DETERMINISTIC tiled root at element " << i << " (uninitialised in-tile padding?)";
    for (int i = 0; i < HASH_SIZE; i++)
        ASSERT_EQ(Goldilocks::toU64(root_run0[i]), Goldilocks::toU64(h_cpu_root[i]))
            << "tiled GPU root != CPU root at element " << i;

    CHECKCUDAERR(cudaFree(d_flat));
    CHECKCUDAERR(cudaFree(d_tiled));
    CHECKCUDAERR(cudaFree(d_lde));
    CHECKCUDAERR(cudaFree(d_tree_gpu));
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// Host mirror of getBufferOffset(..., Layout::ColMajorTiled) (goldilocks_trace_layout.cuh) so the test
// can lay out / read back tiled buffers on the CPU side. Must stay in sync with that formula.
static inline uint64_t hostTiledOffset(uint64_t row, uint64_t col, uint64_t nRows, uint64_t nCols) {
    uint64_t blockY = col / TILE_WIDTH;
    uint64_t blockX = row / TILE_HEIGHT;
    uint64_t nCols_block = (nCols - TILE_WIDTH * blockY < TILE_WIDTH) ? (nCols - TILE_WIDTH * blockY) : TILE_WIDTH;
    uint64_t col_block = col % TILE_WIDTH;
    uint64_t row_block = row % TILE_HEIGHT;
    return blockY * TILE_WIDTH * nRows + blockX * nCols_block * TILE_HEIGHT + col_block * TILE_HEIGHT + row_block;
}

// Equivalence: the two LDE backends (in-house ColMajor engine vs legacy tiled) must produce the SAME
// logical result at the same dims, and both must equal the CPU LDE. Each backend is called directly
// (bypassing the resolveLayout dispatch) on its own storage layout; results are reconstructed to
// row-major and compared.
// One equivalence point: run both LDE backends at (n_bits, nCols) and assert colMajor == tiled == CPU.
static void checkLdeBackendsEquivalent(NTTGoldilocksGPU &gpu_ntt, cudaStream_t stream,
                                       uint64_t n_bits, uint64_t nCols)
{
    const uint64_t n_bits_ext = n_bits + 2;   // 4x blowup
    const uint64_t nRows      = 1ULL << n_bits;
    const uint64_t nRows_ext  = 1ULL << n_bits_ext;

    std::vector<Goldilocks::Element> h_input(nRows * nCols);   // row-major
    for (uint64_t i = 0; i < nRows * nCols; i++)
        h_input[i] = Goldilocks::fromU64((i * 0x9E3779B97F4A7C15ULL + 7) & 0xffffffffffffULL);

    std::vector<Goldilocks::Element> h_cpu(nRows_ext * nCols);
    NTT_Goldilocks cpu_ntt(nRows_ext);
    cpu_ntt.LDE(h_cpu.data(), h_input.data(), nRows_ext, nRows, nCols);

    gl64_t *d_flat, *d_src_cm, *d_src_tiled, *d_dst_tiled;
    CHECKCUDAERR(cudaMalloc((void**)&d_flat,      nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_src_cm,    nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_src_tiled, nRows     * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMalloc((void**)&d_dst_tiled, nRows_ext * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMemcpy(d_flat, h_input.data(), nRows * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));

    // Lay the same input out two ways, then run each backend on its matching layout.
    fromRowMajorToColMajor(nRows, nCols, d_flat, d_src_cm,    Layout::ColMajor,      stream);
    fromRowMajorToColMajor(nRows, nCols, d_flat, d_src_tiled, Layout::ColMajorTiled, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // preserve_src + null scratch exercises the engine's internal staging allocation.
    gl64_t *d_dst_colmajor;
    CHECKCUDAERR(cudaMalloc((void**)&d_dst_colmajor, nRows_ext * nCols * sizeof(gl64_t)));
    gpu_ntt.ldeColMajor(d_dst_colmajor, d_src_cm, n_bits, n_bits_ext, nCols, stream, true, nullptr);
    gpu_ntt.ldeTiled(d_dst_tiled, d_src_tiled, n_bits, n_bits_ext, nCols, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    std::vector<Goldilocks::Element> h_tiled(nRows_ext * nCols), h_colmajor(nRows_ext * nCols);
    CHECKCUDAERR(cudaMemcpy(h_tiled.data(), d_dst_tiled, nRows_ext * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
    CHECKCUDAERR(cudaMemcpy(h_colmajor.data(), d_dst_colmajor, nRows_ext * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
    CHECKCUDAERR(cudaFree(d_dst_colmajor));

    for (uint64_t row = 0; row < nRows_ext; row++) {
        for (uint64_t col = 0; col < nCols; col++) {
            uint64_t vColMajor = Goldilocks::toU64(h_colmajor[col * nRows_ext + row]);   // ColMajor: col*nRows+row
            uint64_t vTiled    = Goldilocks::toU64(h_tiled[hostTiledOffset(row, col, nRows_ext, nCols)]);
            uint64_t vCpu      = Goldilocks::toU64(h_cpu[row * nCols + col]);
            ASSERT_EQ(vColMajor, vCpu)   << "ldeColMajor != CPU at nBits=" << n_bits << " nCols=" << nCols << " (" << row << "," << col << ")";
            ASSERT_EQ(vTiled,    vCpu)   << "tiled LDE != CPU at nBits=" << n_bits << " nCols=" << nCols << " (" << row << "," << col << ")";
            ASSERT_EQ(vColMajor, vTiled) << "ldeColMajor vs tiled LDE differ at nBits=" << n_bits << " nCols=" << nCols << " (" << row << "," << col << ")";
        }
    }

    CHECKCUDAERR(cudaFree(d_flat));
    CHECKCUDAERR(cudaFree(d_src_cm));
    CHECKCUDAERR(cudaFree(d_src_tiled));
    CHECKCUDAERR(cudaFree(d_dst_tiled));
}

// Aliased LDE (equal-base in-place layout): the small-domain source columns are packed at
// the BASE of the destination buffer (src col c at base + c*N, dst col c at base + c*Next,
// equal bases) and extended in place. ldeColMajor's two flows carry independent aliasing
// logic (descending whole-slot ordering in the batched flow, column-0 staging in the serial
// flow), and WHICH flow runs depends on the GPU's L2 size -- so both shapes below must be
// pinned or a regression could surface on some machines only.
static void checkLdeAliased(NTTGoldilocksGPU &gpu_ntt, cudaStream_t stream,
                            uint64_t n_bits, uint64_t n_bits_ext, uint64_t nCols)
{
    const uint64_t nRows     = 1ULL << n_bits;
    const uint64_t nRows_ext = 1ULL << n_bits_ext;

    // Row-major input for the CPU reference; packed ColMajor copy for the GPU.
    std::vector<Goldilocks::Element> h_input_rm(nRows * nCols);
    for (uint64_t i = 0; i < nRows * nCols; i++)
        h_input_rm[i] = Goldilocks::fromU64((i * 0x9E3779B97F4A7C15ULL + 3) & 0xffffffffffffULL);

    std::vector<Goldilocks::Element> h_cpu(nRows_ext * nCols);
    NTT_Goldilocks cpu_ntt(nRows_ext);
    cpu_ntt.LDE(h_cpu.data(), h_input_rm.data(), nRows_ext, nRows, nCols);

    // One buffer only: sources packed at its base, extension in place over them.
    std::vector<uint64_t> h_packed(nRows * nCols);
    for (uint64_t r = 0; r < nRows; r++)
        for (uint64_t c = 0; c < nCols; c++)
            h_packed[c * nRows + r] = Goldilocks::toU64(h_input_rm[r * nCols + c]);

    gl64_t *d_buf;
    CHECKCUDAERR(cudaMalloc((void**)&d_buf, nRows_ext * nCols * sizeof(gl64_t)));
    CHECKCUDAERR(cudaMemsetAsync(d_buf, 0xCD, nRows_ext * nCols * sizeof(gl64_t), stream));
    CHECKCUDAERR(cudaMemcpyAsync(d_buf, h_packed.data(), nRows * nCols * sizeof(gl64_t),
                                 cudaMemcpyHostToDevice, stream));

    // preserve_src must be false: the aliased source is destroyed by design.
    gpu_ntt.ldeColMajor(d_buf, d_buf, n_bits, n_bits_ext, nCols, stream, false, nullptr);
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    std::vector<uint64_t> h_out(nRows_ext * nCols);
    CHECKCUDAERR(cudaMemcpy(h_out.data(), d_buf, nRows_ext * nCols * sizeof(gl64_t),
                            cudaMemcpyDeviceToHost));
    CHECKCUDAERR(cudaFree(d_buf));

    for (uint64_t r = 0; r < nRows_ext; r++)
        for (uint64_t c = 0; c < nCols; c++)
            ASSERT_EQ(h_out[c * nRows_ext + r], Goldilocks::toU64(h_cpu[r * nCols + c]))
                << "aliased LDE != CPU at nBits=" << n_bits << " nCols=" << nCols
                << " (" << r << "," << c << ")";
}

TEST(GOLDILOCKS_TEST, ntt_gpu_lde_aliased_src_dst)
{
    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(23, 1, &gpu_id);
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    // Batched flow: NExt columns of 2^15 fit many times in any L2 >= ~1 MB (chunk >= 2).
    checkLdeAliased(gpu_ntt, stream, 14, 15, 8);
    if (::testing::Test::HasFatalFailure()) { cudaStreamDestroy(stream); NTTGoldilocksGPU::freeConstants(); return; }
    // Serial flow: one 2^23-row column is 64 MB -- no GPU L2 holds two (chunk == 1).
    checkLdeAliased(gpu_ntt, stream, 22, 23, 2);

    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

TEST(GOLDILOCKS_TEST, ntt_gpu_lde_backends_equivalent)
{
    // Same per-nBits grid as the LDE_COMPARE benchmark, so equivalence is checked at every point that
    // gets benchmarked. Skips points that don't fit in GPU memory.
    const std::vector<std::pair<uint64_t, std::vector<uint64_t>>> grid = {
        {17, {64, 512, 1024, 2137}},
        {19, {64, 128, 256}},
        {21, {64, 128}},
        {22, {64, 128}},
    };

    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(24, 1, &gpu_id);   // covers max nBitsExt = 22 + 2
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    for (const auto &g : grid) {
        uint64_t n_bits = g.first;
        for (uint64_t nCols : g.second) {
            uint64_t N = 1ULL << n_bits, NExt = 1ULL << (n_bits + 2);
            size_t freeB = 0, totalB = 0;
            CHECKCUDAERR(cudaMemGetInfo(&freeB, &totalB));
            size_t needB = (3 * N + 2 * NExt) * nCols * sizeof(gl64_t);   // flat + 2 src + 2 dst buffers (tiled, colMajor)
            if (needB > (size_t)(0.85 * (double)freeB)) {
                printf("[equiv] skip nBits=%lu nCols=%lu (does not fit)\n", (unsigned long)n_bits, (unsigned long)nCols);
                continue;
            }
            checkLdeBackendsEquivalent(gpu_ntt, stream, n_bits, nCols);
            if (::testing::Test::HasFatalFailure()) { cudaStreamDestroy(stream); NTTGoldilocksGPU::freeConstants(); return; }
        }
    }

    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// The ColMajor forward and inverse transforms against the CPU reference at the sizes the prover runs
// (2^19 to 2^24, three-pass), one column and an odd batch.
TEST(GOLDILOCKS_TEST, ntt_gpu_colmajor_prover_sizes)
{
    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(24, 1, &gpu_id);
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    for (uint64_t n_bits : {20, 21, 22, 23, 24}) {
        for (uint64_t nCols : {1, 3}) {
            SCOPED_TRACE("n_bits=" + std::to_string(n_bits) + " nCols=" + std::to_string(nCols));
            const uint64_t N = 1ULL << n_bits;
            std::vector<Goldilocks::Element> h_in(N * nCols), h_ref(N * nCols), h_out(N * nCols);
            uint64_t x = 0x9E3779B97F4A7C15ULL + n_bits * 7 + nCols;
            for (auto &e : h_in) {
                x = x * 6364136223846793005ULL + 1442695040888963407ULL;
                e = Goldilocks::fromU64(x);
            }
            NTT_Goldilocks cpu_ntt(N);
            gl64_t *d_a;
            CHECKCUDAERR(cudaMalloc((void**)&d_a, N * nCols * sizeof(gl64_t)));
            for (int inverse = 0; inverse < 2; inverse++) {
                for (uint64_t c = 0; c < nCols; c++) {
                    if (inverse) cpu_ntt.INTT(&h_ref[c * N], &h_in[c * N], N);
                    else         cpu_ntt.NTT(&h_ref[c * N], &h_in[c * N], N);
                }
                CHECKCUDAERR(cudaMemcpy(d_a, h_in.data(), N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice));
                if (inverse) gpu_ntt.inttColMajor(d_a, n_bits, nCols, stream);
                else         gpu_ntt.nttColMajor(d_a, n_bits, nCols, stream);
                CHECKCUDAERR(cudaStreamSynchronize(stream));
                CHECKCUDAERR(cudaMemcpy(h_out.data(), d_a, N * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
                for (uint64_t i = 0; i < N * nCols; i++)
                    ASSERT_EQ(Goldilocks::toU64(h_out[i]), Goldilocks::toU64(h_ref[i]))
                        << (inverse ? "INTT" : "NTT") << " mismatch at col=" << i / N << " row=" << i % N;
            }
            CHECKCUDAERR(cudaFree(d_a));
        }
    }
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}

// computeQColMajor against the CPU flow of Starks::computeQ (starkpil/starks.hpp): q is qDim columns
// evaluated on the coset g * <w_NQ> (NQ = NExt >> qStepLg); its coefficients are split into qDeg pieces
// of N, piece p scaled by shiftIn^p, zero-padded to NExt and evaluated by a forward NTT. cmQ column
// p * qDim + k holds piece p of component k. Shapes: the prover's (basic qDeg 2 blowup 2, recursive
// qDeg 4 blowup 4, vadcop_final qDeg 7 blowup 16 with qStepLg 1) small and at full size.
TEST(GOLDILOCKS_TEST, ntt_gpu_computeq_colmajor)
{
    uint32_t gpu_id = 0;
    cudaGetDevice((int*)&gpu_id);
    NTTGoldilocksGPU gpu_ntt(24, 1, &gpu_id);
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));
    constexpr uint64_t qDim = 3;

    struct Shape { uint64_t n_bits, n_bits_ext, qDeg; };
    const Shape shapes[] = {
        {10, 11, 2}, {10, 12, 4}, {10, 14, 7}, {12, 14, 3},
        {19, 20, 2}, {19, 21, 4}, {18, 22, 7}, {21, 22, 2}, {22, 23, 2},
    };
    for (const Shape &sh : shapes) {
        SCOPED_TRACE("computeQ " + std::to_string(sh.n_bits) + "->" + std::to_string(sh.n_bits_ext) +
                     " qDeg=" + std::to_string(sh.qDeg));
        uint32_t lgQDeg = 0;
        while ((1ull << lgQDeg) < sh.qDeg) lgQDeg++;
        const uint64_t lgBlowup = sh.n_bits_ext - sh.n_bits;
        const uint32_t qStepLg = lgBlowup > lgQDeg ? (uint32_t)(lgBlowup - lgQDeg) : 0;
        const uint64_t N = 1ULL << sh.n_bits, NExt = 1ULL << sh.n_bits_ext, NQ = NExt >> qStepLg;
        const uint64_t nCols = sh.qDeg * qDim;
        ASSERT_LE(sh.qDeg * N, NQ);

        std::vector<Goldilocks::Element> h_q(NQ * qDim);
        uint64_t x = 0x243F6A8885A308D3ULL + sh.n_bits * 131 + sh.qDeg;
        for (auto &e : h_q) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
            e = Goldilocks::fromU64(x);
        }

        // CPU reference, column by column.
        const Goldilocks::Element shiftIn = Goldilocks::exp(Goldilocks::inv(Goldilocks::shift()), N);
        std::vector<Goldilocks::Element> h_pad(NExt * nCols, Goldilocks::zero()), h_ref(NExt * nCols), coef(NQ);
        NTT_Goldilocks cpu_q(NQ), cpu_ext(NExt);
        for (uint64_t k = 0; k < qDim; k++) {
            cpu_q.INTT(coef.data(), &h_q[k * NQ], NQ);
            Goldilocks::Element s = Goldilocks::one();
            for (uint64_t p = 0; p < sh.qDeg; p++) {
                Goldilocks::Element *col = &h_pad[(p * qDim + k) * NExt];
                for (uint64_t i = 0; i < N; i++) col[i] = coef[p * N + i] * s;
                s = s * shiftIn;
            }
        }
        for (uint64_t c = 0; c < nCols; c++) cpu_ext.NTT(&h_ref[c * NExt], &h_pad[c * NExt], NExt);

        // GPU: q at offset 0 (NExt * qDim reserved, as in the prover), cmQ above it.
        const uint64_t offset_q = 0, offset_cmQ = NExt * qDim;
        gl64_t *d_aux;
        CHECKCUDAERR(cudaMalloc((void**)&d_aux, (offset_cmQ + NExt * nCols) * sizeof(gl64_t)));
        CHECKCUDAERR(cudaMemset(d_aux + offset_cmQ, 0xCD, NExt * nCols * sizeof(gl64_t)));   // nothing may rely on zeroed cmQ
        CHECKCUDAERR(cudaMemcpy(d_aux + offset_q, h_q.data(), NQ * qDim * sizeof(gl64_t), cudaMemcpyHostToDevice));
        gpu_ntt.computeQColMajor(offset_cmQ, offset_q, sh.qDeg, qDim, shiftIn, sh.n_bits, sh.n_bits_ext, nCols,
                                 d_aux, stream, qStepLg);
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        std::vector<Goldilocks::Element> h_out(NExt * nCols);
        CHECKCUDAERR(cudaMemcpy(h_out.data(), d_aux + offset_cmQ, NExt * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost));
        CHECKCUDAERR(cudaFree(d_aux));
        for (uint64_t i = 0; i < NExt * nCols; i++)
            ASSERT_EQ(Goldilocks::toU64(h_out[i]), Goldilocks::toU64(h_ref[i]))
                << "cmQ mismatch at col=" << i / NExt << " row=" << i % NExt;
    }
    CHECKCUDAERR(cudaStreamDestroy(stream));
    NTTGoldilocksGPU::freeConstants();
}
