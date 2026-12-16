#ifndef PILFFLONK_TEST_HPP
#define PILFFLONK_TEST_HPP

// Shared by the pilfflonk tests, of the C API and of the C++ modules: plain asserts, one file per
// module, run from main() in pilfflonk_test.cpp, which also has the helpers below. Include this
// header first: it turns asserts on.
#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <gmp.h>

#include "pilfflonk_curve.hpp"
#ifdef __USE_CUDA__
#include "pilfflonk_kernels.hpp"
#include "pilfflonk_key_gpu.hpp"
#endif

namespace PilFflonkTest {

// r and q written out independently of ffiasm, so that the tests also pin the moduli the library uses.
#if defined(PILFFLONK_CURVE_BN254)
constexpr const char *R_HEX = "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001";
constexpr const char *Q_HEX = "30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47";
#elif defined(PILFFLONK_CURVE_BLS12_381)
constexpr const char *R_HEX = "73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001";
constexpr const char *Q_HEX = "1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab";
#endif

// An integer as the C API passes it: N little-endian bytes.
template <size_t N>
struct BytesN {
    uint8_t bytes[N] = {};

    BytesN() = default;

    // From a 2N-digit big-endian hex string.
    explicit BytesN(const char *hex) {
        assert(std::strlen(hex) == 2 * N);
        for (size_t i = 0; i < N; ++i) {
            bytes[N - 1 - i] = static_cast<uint8_t>(std::stoul(std::string(hex + 2 * i, 2), nullptr, 16));
        }
    }

    bool operator==(const BytesN &other) const { return std::memcmp(bytes, other.bytes, sizeof(bytes)) == 0; }
    bool operator!=(const BytesN &other) const { return !(*this == other); }
};

// A scalar, and a base field coordinate.
using Bytes32 = BytesN<32>;
using BytesFq = BytesN<PilFflonk::Curve::FQ_BYTES>;
static_assert(PilFflonk::Curve::FR_BYTES == 32, "the tests write scalars as Bytes32");

// A G1 point as the C API passes it, x‖y, and the generator of G1.
constexpr size_t G1_BYTES = 2 * PilFflonk::Curve::FQ_BYTES;
#if defined(PILFFLONK_CURVE_BN254)
constexpr const char *G1_X_HEX = "0000000000000000000000000000000000000000000000000000000000000001";
constexpr const char *G1_Y_HEX = "0000000000000000000000000000000000000000000000000000000000000002";
#elif defined(PILFFLONK_CURVE_BLS12_381)
constexpr const char *G1_X_HEX =
    "17f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb";
constexpr const char *G1_Y_HEX =
    "08b3f481e3aaa0f1a09e30ed741d8ae4fcf5e095d5d00af600db18cb2c04b3edd03cc744a2888ae40caa232946c5e7e1";
#endif

// The generator of Fr* whose powers (r-1)/n are the roots of unity ω_n, in decimal.
#if defined(PILFFLONK_CURVE_BN254)
constexpr const char *ROOT_GENERATOR = "5";
#elif defined(PILFFLONK_CURVE_BLS12_381)
constexpr const char *ROOT_GENERATOR = "7";
#endif

// " exceeds <2-adicity>", the end of a refused nBits.
inline std::string exceedsTwoAdicity() { return " exceeds " + std::to_string(PilFflonk::Curve::TWO_ADICITY); }
// "n_bits = <2-adicity + 1>", a refused nBits.
inline std::string nBitsAboveTwoAdicity(const char *name = "n_bits") {
    return std::string(name) + " = " + std::to_string(PilFflonk::Curve::TWO_ADICITY + 1);
}

void runTranscriptTests();
void runLdeTests();
void runSrsTests();
void runCommitTests();
void runMsmTests();
void runShplonkTests();
void runInfoTests();
void runExpressionsTests();
void runProverTests();
void runGpuTests();
void runExpressionsGpuTests();
void runHintsGpuTests();

// Whether the GPU path can be compared with the CPU one here: a library built with the GPU, on a
// machine with one. Without one it prints that `what` is skipped and returns false, or, with
// PILFFLONK_GPU=1 in the environment, fails: a GPU run must not pass by skipping.
bool gpuUnderTest(const char *what);

// The helpers of several tests, on ffiasm's arithmetic alone, not on the code under test.

// base^exponent, by ffiasm's square-and-multiply.
PilFflonk::Curve::Engine::FrElement power(const PilFflonk::Curve::Engine::FrElement &base, uint64_t exponent);
PilFflonk::Curve::Engine::FrElement power(const PilFflonk::Curve::Engine::FrElement &base, const mpz_t exponent);

PilFflonk::Curve::Engine::FrElement fromUI(uint64_t value);

// ROOT_GENERATOR as an element.
PilFflonk::Curve::Engine::FrElement rootGenerator();

// ω_{2^k} = ROOT_GENERATOR^((r-1)/2^k), from R_HEX: independent of the prover's roots.
PilFflonk::Curve::Engine::FrElement referenceRoot(uint64_t k);

// The evaluations on H of 2^k coefficients (or, inverse, the coefficients of 2^k evaluations), in
// place and natural order: a radix-2 NTT on referenceRoot, the reference the transforms are tested on.
void referenceTransform(PilFflonk::Curve::Engine::FrElement *values, uint64_t k, bool inverse = false);

PilFflonk::Curve::Engine::FrElement inverse(const PilFflonk::Curve::Engine::FrElement &a);

// x·G for the generator G of G1: ffiasm's scalar multiplication, not its MSM.
PilFflonk::Curve::Engine::G1Point g1Times(const PilFflonk::Curve::Engine::FrElement &x);

bool samePoint(PilFflonk::Curve::Engine::G1Point a, PilFflonk::Curve::Engine::G1Point b);
// Through the projective comparison: ffiasm's mixed one does not compile warning-free.
bool samePoint(PilFflonk::Curve::Engine::G1Point a, PilFflonk::Curve::Engine::G1PointAffine b);

// The bytes of the file at `path`, which must open.
std::vector<uint8_t> readBytes(const std::string &path);

// `relative` in the repository, from $PILFFLONK_REPO_ROOT if it is set, and otherwise from the test
// binary's directory, pil2-stark/build or pil2-stark/build-gpu.
std::string repoPath(const std::string &relative);

// The official powers-of-tau file of the fewest powers [τ^i]₁ that holds at least nG1: one of the
// curve's ceremony (BLS12-381's of 8 contributions, or BN254's Hermez), which
// pilfflonk/tests/download-ptau.sh downloads into $PILFFLONK_PTAU_DIR (by
// default $XDG_CACHE_HOME/pilfflonk/ptau, or ~/.cache/pilfflonk/ptau) and checks against the
// blake2b of snarkjs's README (pilfflonk/docs/README.md#tests). Its τ is nobody's. The file of
// power k holds 2^(k+1) - 1 powers [τ^i]₁ and 2^k powers [τ^i]₂. Fails, naming the file to
// download, if there is none.
std::string officialPtau(uint64_t nG1);

// A fresh directory for the files a test writes, next to the test binary: in the build directory,
// which git ignores, and apart from any other run. Removed, with the files file() named, when it
// goes out of scope; a failed assert leaves it behind to look at.
class TestDir {
public:
    TestDir();
    ~TestDir();
    TestDir(const TestDir &) = delete;
    TestDir &operator=(const TestDir &) = delete;

    const std::string &path() const { return dir; }

    // path()/name, removed with the directory.
    std::string file(const std::string &name);

private:
    std::string dir;
    std::vector<std::string> files;
};

// Writes a binfile (rapidsnark's BinFileWriter) of `type` and `version` with these sections, in
// this order: for the tests of the readers, a file made of another's sections, changed or not.
void writeBinFile(const std::string &path, const std::string &type, uint32_t version,
                  const std::vector<std::pair<uint32_t, std::vector<uint8_t>>> &sections);

#ifdef __USE_CUDA__
// `bytes` bytes at `data` in device memory of their own, one byte at least: an upload always has an
// address, which an operand's null pointer would not (a hint's number).
PilFflonk::DeviceBuffer upload(const void *data, uint64_t bytes);

template <typename T>
PilFflonk::DeviceBuffer upload(const std::vector<T> &host) {
    return upload(host.data(), host.size() * sizeof(T));
}

// The n values of type T at `device`, device memory, in host memory.
template <typename T = PilFflonk::Curve::Engine::FrElement>
std::vector<T> download(const void *device, uint64_t n) {
    std::vector<T> host(n);
    pilfflonk_cuda_memcpy_d2h(host.data(), device, n * sizeof(T));
    return host;
}

template <typename T>
std::vector<T> download(const PilFflonk::DeviceBuffer &device, uint64_t n) {
    return download<T>(device.data(), n);
}
#endif

} // namespace PilFflonkTest

#endif
