// LogUp-GKR fraction tree and walk on the GPU for the multilinear prover (multilinear/src/logup_gkr.rs).
// The tree is stored at step starts only; a step merges 4 children (2 at depth 0 when K is odd). The host
// drives the transcript: one call per Gruen round. Layers store a prefix; entries past it are the neutral
// fraction 0/1, as on the CPU.
#include "ml_gkr_walk.hpp"
#include "gl64_t.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ---- Cubic extension -------------------------------------------------------------------------------

struct g3 { gl64_t a, b, c; };
__device__ __forceinline__ g3 operator+(g3 x, g3 y) { return {x.a + y.a, x.b + y.b, x.c + y.c}; }
__device__ __forceinline__ g3 operator-(g3 x, g3 y) { return {x.a - y.a, x.b - y.b, x.c - y.c}; }
__device__ __forceinline__ g3 operator*(g3 x, gl64_t s) { return {x.a * s, x.b * s, x.c * s}; }
__device__ __forceinline__ g3 operator*(g3 x, g3 y) {
    gl64_t A = (x.a + x.b) * (y.a + y.b), B = (x.a + x.c) * (y.a + y.c), C = (x.b + x.c) * (y.b + y.c);
    gl64_t D = x.a * y.a, E = x.b * y.b, F = x.c * y.c, G = D - E;
    return {(C + G) - F, (((A + C) - E) - E) - D, B - G};
}
__device__ __forceinline__ g3& operator+=(g3& x, g3 y) { return x = x + y; }
__device__ __forceinline__ g3 fromb(gl64_t s) { return {s, gl64_t(uint64_t(0)), gl64_t(uint64_t(0))}; }
__device__ __forceinline__ g3 zero3() { return fromb(gl64_t(uint64_t(0))); }
__device__ __forceinline__ g3 one3() { return fromb(gl64_t(uint64_t(1))); }
__device__ __forceinline__ g3 neutral(bool isP) { return isP ? zero3() : one3(); }  // 0/1
__device__ __forceinline__ g3 fold(g3 x, g3 y, g3 c) { return x + c * (y - x); }    // x + c·(y − x)
__device__ __forceinline__ g3 shx3(unsigned m, g3 x, int o = 1) {                   // x from lane ^ o
    g3 r;
    r.a[0] = __shfl_xor_sync(m, x.a[0], o); r.b[0] = __shfl_xor_sync(m, x.b[0], o); r.c[0] = __shfl_xor_sync(m, x.c[0], o);
    return r;
}
g3 load3(const uint64_t* v) { g3 r; r.a = gl64_t(v[0]); r.b = gl64_t(v[1]); r.c = gl64_t(v[2]); return r; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "ml_gkr CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); abort(); } } while (0)

constexpr int TPB = 256;
constexpr int EQ_LO_BITS = 12;

// ---- Fractions ---------------------------------------------------------------------------------------

struct Frac { g3 p, q; };
// p·q, with p known to be base (b, c limbs zero) when PB.
__device__ __forceinline__ g3 mulp(g3 p, g3 q, bool PB) { return PB ? q * p.a : p * q; }
// x + y = (x.p·y.q + y.p·x.q) / (x.q·y.q).
__device__ __forceinline__ Frac merge2(Frac x, Frac y, bool PB) { return {mulp(x.p, y.q, PB) + mulp(y.p, x.q, PB), x.q * y.q}; }

// The round summand p + lam·q of the 4-ary merge of children v[0..3] (p) and v[4..7] (q).
__device__ __forceinline__ g3 merge4(const g3* v, g3 lam, bool PB) {
    Frac a = merge2({v[0], v[4]}, {v[1], v[5]}, PB), b = merge2({v[2], v[6]}, {v[3], v[7]}, PB);
    return a.p * b.q + a.q * (b.p + lam * b.q);
}

// Split table t of a step merging NS children (t < NS: p of child t, else q of child t − NS) at m, read
// from a layer's stored prefix of n entries (p base when PBASE).
template <int NS, bool PBASE>
__device__ __forceinline__ g3 split_at(const void* p, const g3* q, size_t n, int t, size_t m) {
    size_t k = NS * m + t % NS;
    if (k >= n) return neutral(t < NS);
    if (t >= NS) return q[k];
    return PBASE ? fromb(((const gl64_t*)p)[k]) : ((const g3*)p)[k];
}

// ---- Tree build --------------------------------------------------------------------------------------

// One NS-ary step (NS = 2, 4) of the tree: nout parents from a layer with a stored prefix of n.
template <int NS, bool PBASE>
__global__ void build(const void* p, const g3* q, g3* P, g3* Q, size_t nout, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nout; i += (size_t)gridDim.x * blockDim.x) {
        Frac c[NS];
#pragma unroll
        for (int s = 0; s < NS; s++) c[s] = {split_at<NS, PBASE>(p, q, n, s, i), split_at<NS, PBASE>(p, q, n, NS + s, i)};
        Frac f = merge2(c[0], c[1], PBASE);
        if (NS == 4) f = merge2(f, merge2(c[2], c[3], PBASE), false);
        P[i] = f.p; Q[i] = f.q;
    }
}

// ---- Reductions --------------------------------------------------------------------------------------

// Sum over the block (full warps); valid in thread 0. s: TPB / 32 entries.
__device__ g3 block_sum(g3 x, g3* s) {
    for (int o = 16; o > 0; o >>= 1) x += shx3(0xffffffffu, x, o);
    __syncthreads();  // s may still be read by a previous call
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = x;
    __syncthreads();
    x = threadIdx.x < blockDim.x / 32 ? s[threadIdx.x] : zero3();
    for (int o = 16; o > 0; o >>= 1) x += shx3(0xffffffffu, x, o);
    return x;
}

// out[q] = sum over blocks of partial[nq·block + q].
__device__ void reduce_block(const g3* partial, int nblk, int nq, g3* out, g3* s) {
    for (int q = 0; q < nq; q++) {
        g3 a = zero3();
        for (int i = threadIdx.x; i < nblk; i += blockDim.x) a += partial[nq * i + q];
        a = block_sum(a, s);
        if (threadIdx.x == 0) out[q] = a;
    }
}

// The last block to finish reduces every block's partials straight into mapped host memory, then raises the
// flag the host spins on (no stream sync per round).
__device__ void publish(const g3* partial, int nq, unsigned* cnt, g3* out, volatile unsigned* flag, unsigned seq, g3* s) {
    __shared__ bool last;
    if (threadIdx.x == 0) { __threadfence(); last = atomicAdd(cnt, 1) == gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    reduce_block(partial, gridDim.x, nq, out, s);
    if (threadIdx.x == 0) { *cnt = 0; __threadfence_system(); *flag = seq; }
}

// ---- Walk --------------------------------------------------------------------------------------------

// eq over pt[0..len), split into lo (first h coordinates, LSB first) × hi (the rest).
__global__ void eq_tables(const g3* pt, int len, int h, g3* lo, g3* hi) {
    int nlo = 1 << h, nhi = 1 << (len - h);
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < nlo + nhi; e += gridDim.x * blockDim.x) {
        bool isLo = e < nlo;
        int i = isLo ? e : e - nlo, b0 = isLo ? 0 : h, nb = isLo ? h : len - h;
        g3 acc = one3();
        for (int b = 0; b < nb; b++) { g3 r = pt[b0 + b]; acc = acc * (((i >> b) & 1) ? r : one3() - r); }
        (isLo ? lo : hi)[i] = acc;
    }
}

enum { READ_SPLIT = 0, FOLD_SPLIT = 1, FOLD_TABLES = 2 };

// A table between entries a (X = 0) and b (X = 1): d = b − a and x = its value at X = 1 + 2·half.
__device__ __forceinline__ void line(g3 a, g3 b, int half, g3& x, g3& d) { d = b - a; x = half ? b + d + d : b; }

// Round k of a 4-ary step: the 8 tables (p, q of each child) and the sum over pairs i of
// eq(i)·merge4(tables at (X, i)) for X = 1..4, two threads per pair (half 0: X = 1, 2; half 1: X = 3, 4).
// READ_SPLIT (k = 0) reads the split tables; FOLD_SPLIT (k = 1) folds them by c; FOLD_TABLES folds the
// previous round's. Folding rounds write their tables interleaved, table u at m in Tout[8·m + u], and
// each lane folds one table of every pair (2q + half), getting its partner's by shuffle.
// Round 1 writes in place into the source layer's q (dead once read: pair i writes only the span it read).
// Later rounds alternate between B and that q (in place past round 2 is 7% slower: strided rounds).
// partial = [h(1..4), stored eq mass] per block, then published to hout.
template <int MODE, bool PBASE>
__global__ void round_kernel(const void* P, const g3* Q, size_t ns, const g3* Tin, size_t sprev, g3* Tout, size_t sk,
                             g3 c, g3 lam, const g3* lo, const g3* hi, int h, size_t npairs, g3* partial,
                             unsigned* cnt, g3* hout, volatile unsigned* flag, unsigned seq) {
    constexpr bool PB = MODE == READ_SPLIT && PBASE;  // p tables still base
    const int half = threadIdx.x & 1;
    const size_t mask = (size_t(1) << h) - 1;
    auto prev = [&](int t, size_t m) -> g3 {  // the previous round's table t at m
        if (MODE == FOLD_SPLIT) return split_at<4, PBASE>(P, Q, ns, t, m);
        if (m >= sprev) return neutral(t < 4);
        return Tin[8 * m + t];
    };
    auto fold_at = [&](int t, size_t m) -> g3 {  // folded entry m / 2 of table t
        g3 x0 = prev(t, m), x1 = prev(t, m + 1);
        if (MODE == FOLD_SPLIT && PBASE && t < 4) return x0 + c * (x1.a - x0.a);  // base p
        return fold(x0, x1, c);
    };
    g3 acc0 = zero3(), acc1 = zero3(), mass = zero3();
    for (size_t g = blockIdx.x * (size_t)blockDim.x + threadIdx.x; g < 2 * npairs; g += (size_t)gridDim.x * blockDim.x) {
        size_t i = g >> 1;
        g3 x[8], d[8];  // table t is linear in X between this round's entries 2i and 2i + 1
        if (MODE == READ_SPLIT) {
#pragma unroll
            for (int t = 0; t < 8; t++) line(split_at<4, PBASE>(P, Q, ns, t, 2 * i), split_at<4, PBASE>(P, Q, ns, t, 2 * i + 1), half, x[t], d[t]);
        } else {
            unsigned am = __activemask();
#pragma unroll
            for (int q = 0; q < 4; q++) {  // fold own table 2q + half; the partner's comes by shuffle
                g3 ma = fold_at(2 * q + half, 4 * i), mb = fold_at(2 * q + half, 4 * i + 2);
                g3 oa = shx3(am, ma), ob = shx3(am, mb);
                g3 a0 = half ? oa : ma, b0 = half ? ob : mb, a1 = half ? ma : oa, b1 = half ? mb : ob;
                line(a0, b0, half, x[2 * q], d[2 * q]);
                line(a1, b1, half, x[2 * q + 1], d[2 * q + 1]);
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {  // write own table u after both lanes' reads (in place); a, b from x, d
                int u = 2 * q + half;
                g3 xu = half ? x[2 * q + 1] : x[2 * q], du = half ? d[2 * q + 1] : d[2 * q];
                g3 bu = half ? xu - du - du : xu;
                if (2 * i < sk) Tout[8 * (2 * i) + u] = bu - du;
                if (2 * i + 1 < sk) Tout[8 * (2 * i + 1) + u] = bu;
            }
        }
        g3 w = lo[i & mask] * hi[i >> h];
        if (!half) mass += w;
        acc0 += w * merge4(x, lam, PB);
#pragma unroll
        for (int t = 0; t < 8; t++) x[t] += d[t];
        acc1 += w * merge4(x, lam, PB);
    }
    __shared__ g3 s[TPB / 32];
    for (int q = 0; q < 5; q++) {
        g3 v = block_sum(q == 4 ? mass : (q >> 1) != half ? zero3() : (q & 1) ? acc1 : acc0, s);
        if (threadIdx.x == 0) partial[5 * blockIdx.x + q] = v;
    }
    publish(partial, 5, cnt, hout, flag, seq, s);
}

// The 2·NS tables' values once every round variable is bound (folded by c, or read when no round ran).
template <int NS, bool FROM_SPLIT, bool PBASE>
__global__ void final_values(const void* P, const g3* Q, size_t ns, const g3* T, size_t sprev, g3 c, bool doFold, g3* out) {
    int t = threadIdx.x;
    if (t >= 2 * NS) return;
    auto at = [&](size_t m) -> g3 {
        if (FROM_SPLIT) return split_at<NS, PBASE>(P, Q, ns, t, m);
        return m < sprev ? T[8 * m + t] : neutral(t < NS);
    };
    out[t] = doFold ? fold(at(0), at(1), c) : at(0);
}

template <class T> T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }

}  // namespace

struct MlGkrGpu {
    // Tree: the input layer (depth K, p base) and the layers at step starts (depth d < K), each a stored
    // prefix of len[d] entries. LQ[d] has 8 spare entries for the in-place round tables' last stride.
    int K = 0;
    gl64_t* in_p = nullptr;
    g3* in_q = nullptr;
    std::vector<g3*> LP, LQ;
    std::vector<size_t> len;
    // Current step: depth j merges 2^a children of depth j + a.
    int j = -1, a = 2;
    g3 lam;
    const g3* tin = nullptr;  // the previous round's tables
    size_t sprev = 0;         // and their stored entries
    // Scratch.
    g3* B = nullptr;                     // round 2's tables, then every other round's
    g3 *lo[2] = {}, *hi[2] = {};         // round k's eq tables in [k & 1]
    g3 *d_point = nullptr, *partial = nullptr, *d_out = nullptr, *h_out = nullptr;
    // Round results: mapped host memory plus a flag (seq) raised by the kernel's last block.
    g3 *h_rnd = nullptr, *d_rnd = nullptr;
    unsigned *h_flag = nullptr, *d_flag = nullptr, *d_cnt = nullptr, seq = 0;
    cudaStream_t st = nullptr;
    int nblkMax = 0;

    int grid(size_t n) const { size_t b = (n + TPB - 1) / TPB; return (int)(b ? (b < (size_t)nblkMax ? b : nblkMax) : 1); }
    // The current step's source layer (depth j + a).
    bool pbase() const { return j + a == K; }
    const void* srcP() const { return pbase() ? (const void*)in_p : (const void*)LP[j + a]; }
    g3* srcQ() const { return pbase() ? in_q : LQ[j + a]; }
    size_t ns() const { return len[j + a]; }
    // Round k's eq tables: they need only the point, so they are queued ahead of the round's challenge.
    void eq(int k) {
        int n = j - 1 - k, h = n < EQ_LO_BITS ? n : EQ_LO_BITS;
        if (n < 0) return;
        eq_tables<<<((1 << h) + (1 << (n - h)) + TPB - 1) / TPB, TPB, 0, st>>>(d_point + k + 1, n, h, lo[k & 1], hi[k & 1]);
    }
};

extern "C" {

void* ml_gkr_gpu_new(const uint64_t* in_p, const uint64_t* in_q, uint64_t n_in, uint32_t n_vars) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0 || n_vars == 0 || n_in == 0) { cudaGetLastError(); return nullptr; }
    auto* g = new MlGkrGpu();
    int K = g->K = (int)n_vars;
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    g->nblkMax = prop.multiProcessorCount * 8;
    CK(cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking));
    g->in_p = dalloc<gl64_t>(n_in);
    g->in_q = dalloc<g3>(n_in + 8);
    CK(cudaMemcpyAsync(g->in_p, in_p, n_in * sizeof(gl64_t), cudaMemcpyHostToDevice, g->st));
    CK(cudaMemcpyAsync(g->in_q, in_q, n_in * sizeof(g3), cudaMemcpyHostToDevice, g->st));
    g->len.assign(K + 1, 0); g->LP.assign(K, nullptr); g->LQ.assign(K, nullptr);
    g->len[K] = n_in;
    for (int c = K, d; c > 0; c = d) {  // step starts, top-down from the input layer
        d = c - (c >= 2 ? 2 : 1);
        int ar = c - d;
        size_t n = g->len[c], out = (n + (size_t(1) << ar) - 1) >> ar;
        g->len[d] = out;
        g->LP[d] = dalloc<g3>(out); g->LQ[d] = dalloc<g3>(out + 8);
        bool in = c == K;
        auto kern = ar == 1 ? (in ? build<2, true> : build<2, false>) : (in ? build<4, true> : build<4, false>);
        kern<<<g->grid(out), TPB, 0, g->st>>>(in ? (const void*)g->in_p : g->LP[c], in ? g->in_q : g->LQ[c], g->LP[d], g->LQ[d], out, n);
    }
    g->B = dalloc<g3>(8 * ((n_in + 15) / 16) + 8);  // the largest: round 2 of the input step, ceil(n/16) per table
    for (int b = 0; b < 2; b++) {
        g->lo[b] = dalloc<g3>(size_t(1) << EQ_LO_BITS);
        g->hi[b] = dalloc<g3>(size_t(1) << (K > EQ_LO_BITS ? K - EQ_LO_BITS : 1));
    }
    g->d_point = dalloc<g3>(K + 1);
    g->partial = dalloc<g3>(5 * g->nblkMax);
    g->d_out = dalloc<g3>(8);
    CK(cudaMallocHost(&g->h_out, 8 * sizeof(g3)));
    CK(cudaHostAlloc(&g->h_rnd, 5 * sizeof(g3), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&g->d_rnd, g->h_rnd, 0));
    CK(cudaHostAlloc(&g->h_flag, sizeof(unsigned), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&g->d_flag, g->h_flag, 0));
    *g->h_flag = 0;
    g->d_cnt = dalloc<unsigned>(1);
    CK(cudaMemsetAsync(g->d_cnt, 0, sizeof(unsigned), g->st));
    CK(cudaStreamSynchronize(g->st));
    CK(cudaGetLastError());
    return g;
}

void ml_gkr_gpu_output(void* h, uint64_t* out) {
    auto* g = (MlGkrGpu*)h;
    CK(cudaMemcpyAsync(g->h_out, g->LP[0], sizeof(g3), cudaMemcpyDeviceToHost, g->st));
    CK(cudaMemcpyAsync(g->h_out + 1, g->LQ[0], sizeof(g3), cudaMemcpyDeviceToHost, g->st));
    CK(cudaStreamSynchronize(g->st));
    memcpy(out, g->h_out, 2 * sizeof(g3));
}

// Starts the step at depth j (multilinear gkr_steps: 4-ary, except a binary step at depth 0 when K is odd).
void ml_gkr_gpu_layer(void* h, uint32_t j, const uint64_t* point, const uint64_t* lambda) {
    auto* g = (MlGkrGpu*)h;
    g->j = (int)j; g->a = (g->K & 1) && j == 0 ? 1 : 2; g->lam = load3(lambda); g->sprev = 0;
    if (j > 0) CK(cudaMemcpyAsync(g->d_point, point, j * sizeof(g3), cudaMemcpyHostToDevice, g->st));
    if (g->a == 2) g->eq(0);
}

// Round k of the current step (always 4-ary: the binary step has no rounds); `chal` is the previous
// round's challenge (ignored for k = 0). out = [h(1..4), stored eq mass] (the caller adds the virtual tail).
void ml_gkr_gpu_round(void* h, uint32_t k, const uint64_t* chal, uint64_t* out) {
    auto* g = (MlGkrGpu*)h;
    if (g->a != 2) { fprintf(stderr, "ml_gkr: rounds on a binary step\n"); abort(); }
    size_t sk = (g->ns() + 3) / 4;  // this round's table entries
    for (uint32_t r = 0; r < k; r++) sk = (sk + 1) / 2;
    size_t npairs = (sk + 1) / 2;
    int len = g->j - 1 - (int)k, hb = len < EQ_LO_BITS ? len : EQ_LO_BITS;
    g3 c = k ? load3(chal) : g->lam;
    g3* dst = (k & 1) ? g->srcQ() : g->B;
    unsigned seq = ++g->seq;
    bool pb = g->pbase();
    auto kern = k == 0 ? (pb ? round_kernel<READ_SPLIT, true> : round_kernel<READ_SPLIT, false>)
              : k == 1 ? (pb ? round_kernel<FOLD_SPLIT, true> : round_kernel<FOLD_SPLIT, false>) : round_kernel<FOLD_TABLES, false>;
    kern<<<g->grid(2 * npairs), TPB, 0, g->st>>>(g->srcP(), g->srcQ(), g->ns(), g->tin, g->sprev, dst, sk, c, g->lam,
                                                 g->lo[k & 1], g->hi[k & 1], hb, npairs, g->partial, g->d_cnt, g->d_rnd,
                                                 g->d_flag, seq);
    CK(cudaGetLastError());
    g->eq((int)k + 1);
    for (unsigned long it = 1; *(volatile unsigned*)g->h_flag != seq; it++)  // spin until the last block publishes
        if (!(it & 0xFFFFF)) { cudaError_t e = cudaStreamQuery(g->st); if (e != cudaSuccess && e != cudaErrorNotReady) CK(e); }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    memcpy(out, (const void*)g->h_rnd, 5 * sizeof(g3));
    g->tin = dst; g->sprev = sk;
}

// [p_s(rho)..., q_s(rho)...] (2·2^a values) after the step's rounds; `chal` = last round's challenge.
void ml_gkr_gpu_final(void* h, const uint64_t* chal, uint64_t* out) {
    auto* g = (MlGkrGpu*)h;
    int j = g->j, nv = 2 << g->a;
    bool pb = g->pbase();
    // The binary step (depth 0) reads the split tables; j = 1 folds them (one round, no tables); deeper
    // steps fold the last round's tables.
    auto kern = g->a == 1 ? (pb ? final_values<2, true, true> : final_values<2, true, false>)
              : j <= 1    ? (pb ? final_values<4, true, true> : final_values<4, true, false>) : final_values<4, false, false>;
    kern<<<1, 32, 0, g->st>>>(g->srcP(), g->srcQ(), g->ns(), g->tin, g->sprev, j ? load3(chal) : g->lam, g->a == 2 && j >= 1, g->d_out);
    CK(cudaMemcpyAsync(g->h_out, g->d_out, nv * sizeof(g3), cudaMemcpyDeviceToHost, g->st));
    CK(cudaStreamSynchronize(g->st));
    memcpy(out, g->h_out, nv * sizeof(g3));
}

void ml_gkr_gpu_free(void* h) {
    auto* g = (MlGkrGpu*)h;
    if (!g) return;
    cudaFree(g->in_p); cudaFree(g->in_q);
    for (size_t d = 0; d < g->LP.size(); d++) { cudaFree(g->LP[d]); cudaFree(g->LQ[d]); }
    cudaFree(g->B);
    for (int b = 0; b < 2; b++) { cudaFree(g->lo[b]); cudaFree(g->hi[b]); }
    cudaFree(g->d_point); cudaFree(g->partial); cudaFree(g->d_out); cudaFree(g->d_cnt);
    cudaFreeHost(g->h_out); cudaFreeHost(g->h_rnd); cudaFreeHost(g->h_flag);
    cudaStream_t st = g->st;
    delete g;
    cudaStreamDestroy(st);
}

}  // extern "C"
