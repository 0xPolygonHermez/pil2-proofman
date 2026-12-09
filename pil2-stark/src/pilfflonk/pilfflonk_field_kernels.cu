// pilfflonk's field kernels over the curve's scalars (pilfflonk_cuda.cuh): tables of powers, running
// products, the division by X - β, and the wrap witness's additions and gather.
#include "pilfflonk_cuda.cuh"
#include "pilfflonk_kernels.hpp"
#include "pilfflonk_wrap_exec.hpp"

namespace {

__global__ void powerBases(Element *bases, Element base, uint32_t blockSize, uint32_t numBlocks) {
    const uint64_t i = firstIndex();
    if (i < numBlocks) {
        bases[i] = Fr::pow(base, static_cast<uint32_t>(i * blockSize));
    }
}

__global__ void powerTable(Element *table, Element base) { table[threadIdx.x] = Fr::pow(base, threadIdx.x); }

// Inclusive scans in blocks of 1024 (256 threads, 4 each), the block totals scanned recursively.
__global__ void mulScanBlock(Element *data, Element *blockTotals, uint64_t n) {
    __shared__ __align__(alignof(Element)) unsigned char raw[256 * sizeof(Element)];
    Element *shared = reinterpret_cast<Element *>(raw);
    const uint32_t tid = threadIdx.x;
    const uint64_t start = uint64_t(blockIdx.x) * 1024;
    Element local[4];
    for (int k = 0; k < 4; k++) {
        const uint64_t i = start + tid * 4 + k;
        local[k] = i < n ? data[i] : Fr::one();
    }
    for (int k = 1; k < 4; k++) {
        local[k] = Fr::mul(local[k - 1], local[k]);
    }
    shared[tid] = local[3];
    __syncthreads();
    for (uint32_t s = 1; s < 256; s <<= 1) {
        Element value = tid >= s ? Fr::mul(shared[tid - s], shared[tid]) : shared[tid];
        __syncthreads();
        shared[tid] = value;
        __syncthreads();
    }
    if (tid == 255 && blockTotals != nullptr) {
        blockTotals[blockIdx.x] = shared[255];
    }
    const Element prefix = tid > 0 ? shared[tid - 1] : Fr::one();
    for (int k = 0; k < 4; k++) {
        const uint64_t i = start + tid * 4 + k;
        if (i < n) {
            data[i] = Fr::mul(prefix, local[k]);
        }
    }
}

__global__ void mulScanPropagate(Element *data, const Element *prefixes, uint64_t n) {
    const uint64_t start = uint64_t(blockIdx.x) * 1024;
    const Element prefix = prefixes[blockIdx.x];
    for (int k = 0; k < 4; k++) {
        const uint64_t i = start + threadIdx.x * 4 + k;
        if (i < n) {
            data[i] = Fr::mul(prefix, data[i]);
        }
    }
}

void mulScan(Element *data, uint64_t n, Element *work) {
    if (n <= 1) {
        return;
    }
    const uint32_t blocks = static_cast<uint32_t>((n + 1023) / 1024);
    if (blocks == 1) {
        mulScanBlock<<<1, 256>>>(data, nullptr, n);
        CHECKCUDAERR(cudaGetLastError());
        return;
    }
    mulScanBlock<<<blocks, 256>>>(data, work, n);
    CHECKCUDAERR(cudaGetLastError());
    mulScan(work, blocks, work + blocks);
    mulScanPropagate<<<blocks - 1, 256>>>(data + 1024, work, n - 1024);
    CHECKCUDAERR(cudaGetLastError());
}

// x ↦ a·x + b; compose(f, g) is g∘f.
struct Affine {
    Element a;
    Element b;
};

__device__ __forceinline__ Affine compose(const Affine &f, const Affine &g) {
    return {Fr::mul(g.a, f.a), Fr::add(Fr::mul(g.a, f.b), g.b)};
}

__device__ __forceinline__ Affine identity() { return {Fr::one(), Fr::zero()}; }

__global__ void affineScanBlock(Affine *pairs, Affine *blockTotals, uint64_t n) {
    __shared__ __align__(alignof(Affine)) unsigned char raw[256 * sizeof(Affine)];
    Affine *shared = reinterpret_cast<Affine *>(raw);
    const uint32_t tid = threadIdx.x;
    const uint64_t start = uint64_t(blockIdx.x) * 1024;
    Affine local[4];
    for (int k = 0; k < 4; k++) {
        const uint64_t i = start + tid * 4 + k;
        local[k] = i < n ? pairs[i] : identity();
    }
    for (int k = 1; k < 4; k++) {
        local[k] = compose(local[k - 1], local[k]);
    }
    shared[tid] = local[3];
    __syncthreads();
    for (uint32_t s = 1; s < 256; s <<= 1) {
        Affine value = tid >= s ? compose(shared[tid - s], shared[tid]) : shared[tid];
        __syncthreads();
        shared[tid] = value;
        __syncthreads();
    }
    if (tid == 255 && blockTotals != nullptr) {
        blockTotals[blockIdx.x] = shared[255];
    }
    const Affine prefix = tid > 0 ? shared[tid - 1] : identity();
    for (int k = 0; k < 4; k++) {
        const uint64_t i = start + tid * 4 + k;
        if (i < n) {
            pairs[i] = compose(prefix, local[k]);
        }
    }
}

__global__ void affineScanPropagate(Affine *pairs, const Affine *prefixes, uint64_t n) {
    const uint64_t start = uint64_t(blockIdx.x) * 1024;
    const Affine prefix = prefixes[blockIdx.x];
    for (int k = 0; k < 4; k++) {
        const uint64_t i = start + threadIdx.x * 4 + k;
        if (i < n) {
            pairs[i] = compose(prefix, pairs[i]);
        }
    }
}

void affineScan(Affine *pairs, uint64_t n, Affine *work) {
    if (n <= 1) {
        return;
    }
    const uint32_t blocks = static_cast<uint32_t>((n + 1023) / 1024);
    if (blocks == 1) {
        affineScanBlock<<<1, 256>>>(pairs, nullptr, n);
        CHECKCUDAERR(cudaGetLastError());
        return;
    }
    affineScanBlock<<<blocks, 256>>>(pairs, work, n);
    CHECKCUDAERR(cudaGetLastError());
    affineScan(work, blocks, work + blocks);
    affineScanPropagate<<<blocks - 1, 256>>>(pairs + 1024, work, n - 1024);
    CHECKCUDAERR(cudaGetLastError());
}

__global__ void buildAffine(Affine *pairs, const Element *coefs, Element invBeta, uint64_t n) {
    const uint64_t i = firstIndex();
    if (i < n) {
        pairs[i] = {invBeta, Fr::mul(Fr::sub(Fr::zero(), invBeta), coefs[i + 1])};
    }
}

__global__ void applyAffine(Element *coefs, const Affine *pairs, Element y0, uint64_t n) {
    const uint64_t i = firstIndex();
    if (i < n) {
        coefs[i + 1] = Fr::add(Fr::mul(pairs[i].a, y0), pairs[i].b);
    }
}

__global__ void gatherWitness(Element *out, const uint32_t *map, const Element *witness, const Element *internal,
                              uint32_t nDirect, uint64_t n) {
    const uint64_t i = firstIndex();
    if (i < n) {
        const uint32_t id = map[i];
        Element value = id < nDirect ? witness[id] : internal[id - nDirect];
        Fr::toMontgomery(value);
        out[i] = value;
    }
}

__global__ void additions(Element *internal, const Element *witness, const uint32_t *id1, const uint32_t *id2,
                          const Element *f1, const Element *f2, const uint8_t *levels, uint8_t level, uint32_t n,
                          uint32_t nDirect) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || levels[i] != level) {
        return;
    }
    const Element w1 = id1[i] < nDirect ? witness[id1[i]] : internal[id1[i] - nDirect];
    const Element w2 = id2[i] < nDirect ? witness[id2[i]] : internal[id2[i] - nDirect];
    internal[i] = Fr::add(Fr::mul(f1[i], w1), Fr::mul(f2[i], w2));
}

uint32_t blocksOf(uint64_t n) { return static_cast<uint32_t>((n + THREADS - 1) / THREADS); }

} // namespace

extern "C" void pilfflonk_gpu_power_tables_async(void *dBases, void *dTid, const void *base, uint32_t blockSize,
                                                 uint32_t numBlocks, void *stream) {
    const Element b = *static_cast<const Element *>(base);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    powerBases<<<blocksOf(numBlocks), THREADS, 0, s>>>(static_cast<Element *>(dBases), b, blockSize, numBlocks);
    CHECKCUDAERR(cudaGetLastError());
    powerTable<<<1, 256, 0, s>>>(static_cast<Element *>(dTid), b);
    CHECKCUDAERR(cudaGetLastError());
}

extern "C" void pilfflonk_gpu_prefix_scan_multiply(void *dData, uint64_t n, void *dWork) {
    mulScan(static_cast<Element *>(dData), n, static_cast<Element *>(dWork));
}

extern "C" void pilfflonk_gpu_div_zerofier(void *dCoefs, uint64_t length, const void *invBetaPtr, const void *y0Ptr,
                                           void *dPairWork) {
    const Element invBeta = *static_cast<const Element *>(invBetaPtr), y0 = *static_cast<const Element *>(y0Ptr);
    const uint64_t n = length - 1;
    Affine *pairs = static_cast<Affine *>(dPairWork);
    buildAffine<<<blocksOf(n), THREADS>>>(pairs, static_cast<Element *>(dCoefs), invBeta, n);
    CHECKCUDAERR(cudaGetLastError());
    affineScan(pairs, n, pairs + n);
    applyAffine<<<blocksOf(n), THREADS>>>(static_cast<Element *>(dCoefs), pairs, y0, n);
    CHECKCUDAERR(cudaGetLastError());
    CHECKCUDAERR(cudaMemcpy(dCoefs, &y0, sizeof(Element), cudaMemcpyHostToDevice));
}

extern "C" void pilfflonk_gpu_gather_witness(void *evalOut, const void *mapBuffer, const void *witness,
                                             const void *intWitness, uint32_t nDirect, uint64_t nConstraints,
                                             uint64_t N) {
    gatherWitness<<<blocksOf(nConstraints), THREADS>>>(
        static_cast<Element *>(evalOut), static_cast<const uint32_t *>(mapBuffer),
        static_cast<const Element *>(witness), static_cast<const Element *>(intWitness), nDirect, nConstraints);
    CHECKCUDAERR(cudaGetLastError());
    if (nConstraints < N) {
        CHECKCUDAERR(cudaMemset(static_cast<Element *>(evalOut) + nConstraints, 0, (N - nConstraints) * sizeof(Element)));
    }
}

extern "C" void pilfflonk_gpu_calculate_additions(void *internal, const void *witness, const void *id1,
                                                  const void *id2, const void *f1, const void *f2,
                                                  const void *levels, uint8_t maxLevel, uint32_t nAdditions,
                                                  uint32_t nDirect) {
    for (uint8_t level = 0; level <= maxLevel; level++) {
        additions<<<blocksOf(nAdditions), THREADS>>>(
            static_cast<Element *>(internal), static_cast<const Element *>(witness), static_cast<const uint32_t *>(id1),
            static_cast<const uint32_t *>(id2), static_cast<const Element *>(f1), static_cast<const Element *>(f2),
            static_cast<const uint8_t *>(levels), level, nAdditions, nDirect);
        CHECKCUDAERR(cudaGetLastError());
    }
    CHECKCUDAERR(cudaDeviceSynchronize());
}
