// GPU bus sketch for `-d` on the verify-constraints path: the device twin of the std's
// debug_sketch.rs. Every gsum/gprod debug hint is compiled once per air into the multiplicity
// programs (multiplicity_extract.hpp) and evaluated per row on the instance's verify buffer; each
// value adds c = +-multiplicity times (1, hash, len, tuple) to one cell of each of 3 partitions.
// Each field word is accumulated as three integer limbs and reduced mod p on collect, so a word
// takes 2^42 additions before a limb could wrap (bus_sketch_instance_gpu refuses to get there). The host folds the result into the std sketch. Layout and hash must match
// pil2-components/lib/std/rs/src/debug_sketch.rs and bus_hash in common/src/debug_config.rs.
// The detail pass (bus.trace_hashes) instead records every row whose value is one of those hashes.
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include <algorithm>
#include "multiplicity_extract.hpp"
#include "multiplicity_eval.cuh"
#include "goldilocks_tooling.cuh"
#include "goldilocks_trace_layout.cuh"
#include "cuda_utils.cuh"
#include "zklog.hpp"

gl64_t *aux_trace_for_stream_gpu(DeviceCommitBuffers *d_buffers, uint32_t streamId);   // starks_api.cu

namespace {

constexpr uint32_t BUS_MAX_TUPLE = 128;
constexpr uint32_t BUS_PARTITIONS = 3;
// Words per cell before the tuple: count, hash, len (the host's ext_mask is always 0 here).
constexpr uint32_t BUS_CELL_HEADER = 3;
constexpr uint64_t BUS_HASH_SEED = 0x243f6a8885a308d3ULL;
constexpr uint64_t PIOP_ASSUMES = 0;

struct BusHintDev {
    uint64_t rows;        // 1 for a degree-0 term, as the host evaluates it
    int32_t  slot;        // the fixed bus's slot, -1 when the bus is computed per row
    uint32_t assumes;     // c = -num_reps
    uint32_t selConstOne;
    uint32_t selOff, selLen;
    uint32_t busOff, busLen;
    uint32_t nExpr;
    uint32_t exprRef;     // first (offset, length) pair in exprRefs
    uint32_t hintId;      // index among the air's hints of its kind, as the host numbers them
    uint32_t meta;        // bit 0: gprod; bits 1..: type_piop
};

// One occurrence of a traced value. `meta` as in BusHintDev.
struct BusTraceRec {
    uint32_t hashIdx, instance, hintId, row;
    uint64_t sel;
    uint32_t slot, meta;
};
static_assert(sizeof(BusTraceRec) == 32, "BusTraceRec is read back as 4 words");

// Limbs of a field word: bits [0, 22), [22, 43), [43, 64).
constexpr uint32_t BUS_LIMBS = 3;
// Additions a word takes without a limb wrapping: each adds < 2^22 to a 64-bit limb.
constexpr uint64_t BUS_MAX_ADDS = 1ULL << 42;

struct BusSketchView {
    unsigned long long *acc;       // BUS_LIMBS integer limbs per field word
    const uint64_t *slotBase;      // first word of each slot
    const uint32_t *slotWidth;     // words per cell
    const uint64_t *sortedOpids;   // for computed buses
    const uint32_t *sortedSlot;
    uint32_t nSlots;
    uint64_t m;                    // cells per partition of level 0
    uint64_t ms;                   // of each sampled level
    uint32_t levels;               // sampled levels after level 0
    unsigned long long *unknown;   // [0] computed buses not tracked, [1] tuples wider than their slot
    // Detail pass: nTrace sorted hashes; each occurrence becomes a record, each value its tuple.
    const uint64_t *traceHashes;
    uint32_t nTrace;
    uint32_t instance;
    uint32_t *traceLen;
    uint64_t *traceVals;           // BUS_MAX_TUPLE per traced hash
    BusTraceRec *recs;
    unsigned long long *nRecs;
    uint64_t recCap;
};

__host__ __device__ __forceinline__ uint64_t busRotl(uint64_t x, uint32_t r) { return (x << r) | (x >> (64 - r)); }

// Must match SEEDS in debug_sketch.rs.
__device__ __forceinline__ uint64_t busSeed(uint32_t k) {
    return k == 0 ? 0x9e3779b97f4a7c15ULL : k == 1 ? 0xc2b2ae3d27d4eb4fULL : 0x165667b19e3779f9ULL;
}

// Sampled level t takes the values with >= t + this leading zeros. Must match SKETCH_LEVEL_SKIP.
constexpr uint32_t BUS_LEVEL_SKIP = 3;
// Must match LEVEL_SEED in debug_sketch.rs.
constexpr uint64_t BUS_LEVEL_SEED = 0x5851f42d4c957f2dULL;

__host__ __device__ __forceinline__ uint64_t busMix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t busHash(const uint64_t *v, uint32_t n) {
    uint64_t h = BUS_HASH_SEED;
    for (uint32_t i = 0; i < n; ++i) h = busRotl((h ^ v[i]) * 0x9e3779b97f4a7c15ULL, 29);
    uint64_t x = h ^ ((uint64_t)n * 0xff51afd7ed558ccdULL);
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

__device__ __forceinline__ void busAccAdd(unsigned long long *acc, uint64_t word, uint64_t v) {
    if (v == 0) return;
    unsigned long long *w = &acc[BUS_LIMBS * word];
    const uint64_t l0 = v & ((1ULL << 22) - 1), l1 = (v >> 22) & ((1ULL << 21) - 1), l2 = v >> 43;
    if (l0 != 0) atomicAdd(&w[0], (unsigned long long)l0);
    if (l1 != 0) atomicAdd(&w[1], (unsigned long long)l1);
    if (l2 != 0) atomicAdd(&w[2], (unsigned long long)l2);
}

// A slot is a (opid, sum/prod) pair: the two kinds of bus may reuse an opid. Injective for opid < 2^63.
__host__ __device__ __forceinline__ uint64_t busKey(uint64_t opid, uint32_t isProd) { return (opid << 1) | isProd; }

// Index of `key` in the sorted `a[0..n)`, or -1.
__device__ __forceinline__ int32_t busFind(const uint64_t *a, uint32_t n, uint64_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    return (lo < n && a[lo] == key) ? (int32_t)lo : -1;
}

__global__ void busSketchKernel(const BusHintDev *__restrict__ hints, const MulInsnDev *__restrict__ prog,
                                const uint32_t *__restrict__ exprRefs, MulBases bases, uint64_t rowMask,
                                BusSketchView sk) {
    const BusHintDev hd = hints[blockIdx.y];
    for (uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; row < hd.rows;
         row += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t sel = hd.selConstOne ? 1 : mulEvalField(hd.selOff, hd.selLen, prog, bases, row, rowMask);
        if (sel == 0) continue;
        int32_t slot = hd.slot;
        if (slot < 0) {
            const uint64_t busid = mulEvalField(hd.busOff, hd.busLen, prog, bases, row, rowMask);
            slot = (busid >> 63) ? -1 : busFind(sk.sortedOpids, sk.nSlots, busKey(busid, hd.meta & 1));
            if (slot >= 0) slot = (int32_t)sk.sortedSlot[slot];
            if (slot < 0) { atomicAdd(sk.unknown, 1ULL); continue; }
        }
        const uint64_t c = hd.assumes ? mulNegFEHD(sel) : sel;

        uint64_t v[BUS_MAX_TUPLE];
        uint32_t len = 0;
        for (uint32_t i = 0; i < hd.nExpr; ++i) {
            v[i] = mulEvalField(exprRefs[hd.exprRef + 2 * i], exprRefs[hd.exprRef + 2 * i + 1], prog, bases, row, rowMask);
            if (v[i] != 0) len = i + 1;
        }
        if (len == 0) len = 1;   // the host keeps one element of an all-zero tuple
        const uint32_t width = sk.slotWidth[slot];
        if (len + BUS_CELL_HEADER > width) { atomicAdd(sk.unknown + 1, 1ULL); continue; }

        const uint64_t hash = busHash(v, len);
        if (sk.nTrace != 0) {
            const int32_t t = busFind(sk.traceHashes, sk.nTrace, hash);
            if (t < 0) continue;
            const unsigned long long r = atomicAdd(sk.nRecs, 1ULL);
            if (r < sk.recCap)
                sk.recs[r] = BusTraceRec{(uint32_t)t, sk.instance, hd.hintId, (uint32_t)row, sel, (uint32_t)slot, hd.meta};
            // Every occurrence writes the same tuple.
            sk.traceLen[t] = len;
            for (uint32_t i = 0; i < len; ++i) sk.traceVals[(uint64_t)t * BUS_MAX_TUPLE + i] = v[i];
            continue;
        }
        const uint64_t cHash = mulMulFE(c, mulCanonHD(hash));
        const uint64_t cLen = mulMulFE(c, len);
        const uint32_t lz = (uint32_t)__clzll((long long)busMix(hash ^ BUS_LEVEL_SEED));
        const uint32_t level = min(lz > BUS_LEVEL_SKIP ? lz - BUS_LEVEL_SKIP : 0u, sk.levels);
        for (uint32_t t = 0; t <= level; ++t) {
            const uint64_t m = t == 0 ? sk.m : sk.ms;
            const uint64_t first = t == 0 ? 0 : BUS_PARTITIONS * (sk.m + (t - 1) * sk.ms);
            for (uint32_t k = 0; k < BUS_PARTITIONS; ++k) {
                const uint64_t cell = first + k * m + busMix(hash ^ busSeed(k)) % m;
                const uint64_t base = sk.slotBase[slot] + cell * width;
                busAccAdd(sk.acc, base, c);
                busAccAdd(sk.acc, base + 1, cHash);
                busAccAdd(sk.acc, base + 2, cLen);
                for (uint32_t i = 0; i < len; ++i) busAccAdd(sk.acc, base + BUS_CELL_HEADER + i, mulMulFE(c, v[i]));
            }
        }
    }
}

struct BusPlan {
    std::vector<BusHintDev> hints;
    std::vector<MulInsnDev> prog;
    std::vector<uint32_t> exprRefs;
    std::string error;
};

struct BusPlanDev {
    BusHintDev *hints = nullptr;
    MulInsnDev *prog = nullptr;
    uint32_t *exprRefs = nullptr;
    uint32_t nHints = 0;
};

struct BusSketchDev {
    unsigned long long *acc = nullptr, *unknown = nullptr, *nRecs = nullptr;
    uint64_t *slotBase = nullptr, *sortedOpids = nullptr, *traceHashes = nullptr, *traceVals = nullptr;
    uint32_t *slotWidth = nullptr, *sortedSlot = nullptr, *traceLen = nullptr;
    BusTraceRec *recs = nullptr;
    uint64_t adds = 0;   // bound on the additions any word got: each (hint, row) adds once at most
};

struct BusSketchState {
    bool active = false;
    uint64_t m = 0, ms = 0, levels = 0, totalWords = 0, recCap = 0;
    std::vector<uint64_t> opids, slotBase, traceHashes;
    std::map<uint64_t, uint32_t> slotOf;
    std::map<int, BusSketchDev> dev;                                   // by gpu id
    std::map<std::pair<uint64_t, uint64_t>, BusPlan> plans;            // by (airgroup, air)
    std::map<std::tuple<uint64_t, uint64_t, int>, BusPlanDev> planDev;  // by (airgroup, air, gpu)
};

BusSketchState &busState() { static BusSketchState s; return s; }
std::mutex &busMutex() { static std::mutex m; return m; }

const HintField *busField(const Hint &hint, const char *name) {
    for (const auto &f : hint.fields) if (f.name == name) return &f;
    return nullptr;
}

const HintFieldValue *busFirst(const HintField *f) { return f == nullptr || f->values.empty() ? nullptr : &f->values[0]; }

BusPlan busBuildPlan(SetupCtx &setupCtx, uint64_t airgroupId, uint64_t airId, const BusSketchState &st) {
    BusPlan plan;
    const uint64_t nRows = 1ULL << setupCtx.starkInfo.starkStruct.nBits;
    const uint64_t bufferCommitSize = 1 + setupCtx.starkInfo.nStages + 3 + setupCtx.starkInfo.customCommits.size();
    const std::string air = "air " + std::to_string(airgroupId) + "/" + std::to_string(airId);
    if (resolveLayout(setupCtx.starkInfo.starkStruct.nBits, setupCtx.starkInfo.mapSectionsN["cm1"]) != Layout::ColMajor) {
        plan.error = air + ": its trace is not column-major";
        return plan;
    }

    auto compile = [&](const HintFieldValue *v, uint32_t &off, uint32_t &len, const std::string &what) {
        MulProgram pg;
        if (v == nullptr || !mulCompileField(setupCtx, *v, bufferCommitSize, pg)) {
            if (plan.error.empty())
                plan.error = air + ": " + what + " does not compile ("
                           + (v == nullptr ? "missing" : (mulProgFailReason() ? mulProgFailReason() : "unknown")) + ")";
            return;
        }
        off = (uint32_t)plan.prog.size();
        len = (uint32_t)pg.insns.size();
        plan.prog.insert(plan.prog.end(), pg.insns.begin(), pg.insns.end());
    };

    for (const char *name : {"gsum_debug_data", "gprod_debug_data"}) {
        const bool isProd = std::string(name) == "gprod_debug_data";
        const uint64_t n = setupCtx.expressionsBin.getNumberHintIdsByName(name);
        std::vector<uint64_t> ids(n);
        if (n != 0) setupCtx.expressionsBin.getHintIdsByName(ids.data(), name);
        for (uint64_t i = 0; i < n; ++i) {
            const Hint &hint = setupCtx.expressionsBin.hints[ids[i]];
            const std::string where = std::string(name) + " " + std::to_string(i);
            const HintFieldValue *type = busFirst(busField(hint, "type_piop"));
            const HintFieldValue *degE = busFirst(busField(hint, "deg_expr"));
            const HintFieldValue *degS = busFirst(busField(hint, "deg_sel"));
            const HintFieldValue *bus = busFirst(busField(hint, "busid"));
            const HintFieldValue *sel = busFirst(busField(hint, "num_reps"));
            const HintField *exprs = busField(hint, "expressions");
            if (type == nullptr || degE == nullptr || degS == nullptr || bus == nullptr || exprs == nullptr
                || type->operand != opType::number || degE->operand != opType::number
                || degS->operand != opType::number) {
                plan.error = air + ": " + where + " is not readable";
                return plan;
            }
            if (exprs->values.size() > BUS_MAX_TUPLE) {
                plan.error = air + ": " + where + " sends " + std::to_string(exprs->values.size())
                           + " elements, more than " + std::to_string(BUS_MAX_TUPLE);
                return plan;
            }

            BusHintDev hd{};
            if (bus->operand == opType::number) {
                auto it = (bus->value >> 63) ? st.slotOf.end() : st.slotOf.find(busKey(bus->value, isProd));
                if (it == st.slotOf.end()) continue;   // an opid left out by bus.opids
                hd.slot = (int32_t)it->second;
            } else {
                hd.slot = -1;
                compile(bus, hd.busOff, hd.busLen, where + " busid");
            }
            hd.rows = (degE->value == 0 && degS->value == 0) ? 1 : nRows;
            hd.assumes = type->value == PIOP_ASSUMES ? 1 : 0;
            hd.hintId = (uint32_t)i;
            hd.meta = (isProd ? 1u : 0u) | ((uint32_t)type->value << 1);
            hd.selConstOne = sel != nullptr && sel->operand == opType::number && sel->value == 1;
            if (!hd.selConstOne) compile(sel, hd.selOff, hd.selLen, where + " num_reps");
            hd.nExpr = (uint32_t)exprs->values.size();
            hd.exprRef = (uint32_t)plan.exprRefs.size();
            for (uint32_t e = 0; e < hd.nExpr; ++e) {
                uint32_t off = 0, len = 0;
                compile(&exprs->values[e], off, len, where + " expressions[" + std::to_string(e) + "]");
                plan.exprRefs.push_back(off);
                plan.exprRefs.push_back(len);
            }
            if (!plan.error.empty()) return plan;
            plan.hints.push_back(hd);
        }
    }
    return plan;
}

template <typename T>
T *busUpload(const std::vector<T> &v) {
    if (v.empty()) return nullptr;
    T *d = nullptr;
    CHECKCUDAERR(cudaMalloc(&d, v.size() * sizeof(T)));
    CHECKCUDAERR(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

void busFreeAll(BusSketchState &st) {
    int prev = 0;
    CHECKCUDAERR(cudaGetDevice(&prev));
    for (auto &[gpu, d] : st.dev) {
        CHECKCUDAERR(cudaSetDevice(gpu));
        for (void *p : {(void *)d.acc, (void *)d.unknown, (void *)d.slotBase, (void *)d.sortedOpids,
                        (void *)d.slotWidth, (void *)d.sortedSlot, (void *)d.nRecs, (void *)d.traceHashes,
                        (void *)d.recs})   // traceVals and traceLen live inside the recs allocation
            if (p != nullptr) CHECKCUDAERR(cudaFree(p));
    }
    for (auto &[key, p] : st.planDev) {
        CHECKCUDAERR(cudaSetDevice(std::get<2>(key)));
        for (void *q : {(void *)p.hints, (void *)p.prog, (void *)p.exprRefs})
            if (q != nullptr) CHECKCUDAERR(cudaFree(q));
    }
    CHECKCUDAERR(cudaSetDevice(prev));
    st = BusSketchState{};
}

void busSetError(char *err, uint64_t errLen, const std::string &msg) {
    if (err == nullptr || errLen == 0) return;
    const size_t n = std::min<size_t>(msg.size(), errLen - 1);
    memcpy(err, msg.data(), n);
    err[n] = 0;
}

} // namespace

// One slot per tracked opid, `widths[i]` words per cell (3 + its longest tuple): a level of `capacity`
// cells per partition, then `levels` sampled levels of `sampledCapacity`. With `nTrace` sorted hashes it runs the detail pass instead, keeping up to `recCap`
// occurrences per GPU. Returns 0, or 1 when the device memory cannot be allocated.
uint64_t bus_sketch_init_gpu(void *d_buffers_, uint64_t *opids, uint64_t *widths, uint64_t nSlots, uint64_t capacity,
                             uint64_t levels, uint64_t sampledCapacity, uint64_t *traceHashes, uint64_t nTrace, uint64_t recCap) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    std::lock_guard<std::mutex> lk(busMutex());
    BusSketchState &st = busState();
    busFreeAll(st);
    st.m = capacity;
    st.ms = sampledCapacity;
    st.levels = levels;
    st.recCap = nTrace != 0 ? recCap : 0;
    st.traceHashes.assign(traceHashes, traceHashes + nTrace);
    st.opids.assign(opids, opids + nSlots);
    std::vector<uint32_t> width32(nSlots);
    for (uint64_t s = 0; s < nSlots; ++s) {
        st.slotOf[opids[s]] = (uint32_t)s;
        st.slotBase.push_back(st.totalWords);
        st.totalWords += BUS_PARTITIONS * (capacity + levels * sampledCapacity) * widths[s];
        width32[s] = (uint32_t)widths[s];
    }
    std::vector<uint64_t> sortedOpids;
    std::vector<uint32_t> sortedSlot;
    for (auto &[opid, slot] : st.slotOf) { sortedOpids.push_back(opid); sortedSlot.push_back(slot); }

    int prev = 0;
    CHECKCUDAERR(cudaGetDevice(&prev));
    for (uint32_t g = 0; g < d_buffers->n_gpus; ++g) {
        const int gpu = (int)d_buffers->my_gpu_ids[g];
        CHECKCUDAERR(cudaSetDevice(gpu));
        BusSketchDev &d = st.dev[gpu];
        // The detail pass needs no sketch; its own buffers are counted here instead.
        const uint64_t bytes = st.traceHashes.empty() ? std::max<uint64_t>(st.totalWords, 1) * BUS_LIMBS * sizeof(unsigned long long)
                                                      : st.recCap * sizeof(BusTraceRec)
                                                        + st.traceHashes.size() * (BUS_MAX_TUPLE + 2) * sizeof(uint64_t);
        if (cudaMalloc(&d.acc, bytes) != cudaSuccess) {
            cudaGetLastError();
            zklog.error("bus debug: cannot allocate " + std::to_string(bytes >> 20) + " MB on gpu "
                        + std::to_string(gpu) + " for the bus sketch; lower bus.capacity");
            CHECKCUDAERR(cudaSetDevice(prev));
            busFreeAll(st);
            return 1;
        }
        CHECKCUDAERR(cudaMemset(d.acc, 0, bytes));
        if (!st.traceHashes.empty()) {
            // Carve the detail buffers out of the one allocation.
            uint8_t *p = (uint8_t *)d.acc;
            d.recs = (BusTraceRec *)p;
            d.traceVals = (uint64_t *)(p + st.recCap * sizeof(BusTraceRec));
            d.traceLen = (uint32_t *)(d.traceVals + st.traceHashes.size() * BUS_MAX_TUPLE);
            d.acc = nullptr;
            d.traceHashes = busUpload(st.traceHashes);
            CHECKCUDAERR(cudaMalloc(&d.nRecs, sizeof(unsigned long long)));
            CHECKCUDAERR(cudaMemset(d.nRecs, 0, sizeof(unsigned long long)));
        }
        CHECKCUDAERR(cudaMalloc(&d.unknown, 2 * sizeof(unsigned long long)));
        CHECKCUDAERR(cudaMemset(d.unknown, 0, 2 * sizeof(unsigned long long)));
        d.slotBase = busUpload(st.slotBase);
        d.slotWidth = busUpload(width32);
        d.sortedOpids = busUpload(sortedOpids);
        d.sortedSlot = busUpload(sortedSlot);
    }
    CHECKCUDAERR(cudaSetDevice(prev));
    st.active = true;
    return 0;
}

// Adds one instance, already through calculate_trace_instance on `streamId`, to its GPU's sketch.
// Returns 0, or 1 with `err` set when the air's debug hints cannot be evaluated on the device.
uint64_t bus_sketch_instance_gpu(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t instanceId,
                                 void *d_buffers_, uint64_t streamId, char *err, uint64_t errLen) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    SetupCtx &setupCtx = *(SetupCtx *)pSetupCtx;
    StreamData &sd = d_buffers->streamsData[streamId];
    const int gpu = (int)sd.gpuId;
    CHECKCUDAERR(cudaSetDevice(gpu));

    std::lock_guard<std::mutex> lk(busMutex());
    BusSketchState &st = busState();
    if (!st.active) return 0;   // no tracked opid has a slot
    if (!setupCtx.starkInfo.verify_constraints) {
        busSetError(err, errLen, "bus debug: the GPU sketch needs a verify-constraints setup");
        return 1;
    }

    const auto key = std::make_pair(airgroupId, airId);
    auto planIt = st.plans.find(key);
    if (planIt == st.plans.end()) planIt = st.plans.emplace(key, busBuildPlan(setupCtx, airgroupId, airId, st)).first;
    const BusPlan &plan = planIt->second;
    if (!plan.error.empty()) { busSetError(err, errLen, "bus debug on GPU: " + plan.error); return 1; }
    if (plan.hints.empty()) return 0;

    const auto devKey = std::make_tuple(airgroupId, airId, gpu);
    auto pdIt = st.planDev.find(devKey);
    if (pdIt == st.planDev.end()) {
        BusPlanDev pd;
        pd.hints = busUpload(plan.hints);
        pd.prog = busUpload(plan.prog);
        pd.exprRefs = busUpload(plan.exprRefs);
        pd.nHints = (uint32_t)plan.hints.size();
        pdIt = st.planDev.emplace(devKey, pd).first;
    }
    const BusPlanDev &pd = pdIt->second;
    BusSketchDev &d = st.dev.at(gpu);
    if (st.traceHashes.empty()) {
        for (const auto &h : plan.hints) d.adds += h.rows;
        if (d.adds > BUS_MAX_ADDS) {
            busSetError(err, errLen, "bus debug: over 2^42 bus terms on gpu " + std::to_string(gpu)
                                         + ", the sketch could wrap; narrow the run with debug.json instances");
            return 1;
        }
    }

    gl64_t *aux = aux_trace_for_stream_gpu(d_buffers, (uint32_t)streamId);
    const auto &mo = setupCtx.starkInfo.mapOffsets;
    auto at = [&](const char *sec) { return (const uint64_t *)(aux + mo.at(std::make_pair(std::string(sec), false))); };
    MulBases bases{};
    bases.constPols = at("const");
    bases.trace = at("cm1");
    bases.aux = (const uint64_t *)aux;
    bases.publics = at("publics");
    bases.airValues = at("airvalues");
    bases.proofValues = at("proofvalues");
    bases.airgroupValues = at("airgroupvalues");
    bases.customFixed = at("custom_fixed");

    BusSketchView view{d.acc, d.slotBase, d.slotWidth, d.sortedOpids, d.sortedSlot, (uint32_t)st.opids.size(), st.m,
                       st.ms, (uint32_t)st.levels, d.unknown, d.traceHashes, (uint32_t)st.traceHashes.size(), (uint32_t)instanceId, d.traceLen,
                       d.traceVals, d.recs, d.nRecs, st.recCap};
    const uint64_t nRows = 1ULL << setupCtx.starkInfo.starkStruct.nBits;
    const uint32_t threads = 256;
    const dim3 grid((uint32_t)std::min<uint64_t>((nRows + threads - 1) / threads, 1024), pd.nHints);
    busSketchKernel<<<grid, threads, 0, sd.stream>>>(pd.hints, pd.prog, pd.exprRefs, bases, nRows - 1, view);
    CHECKCUDAERR(cudaGetLastError());
    return 0;
}

// Sums every GPU's sketch into `out` (`outLen` canonical field elements, slot after slot) and frees
// it. Returns the rows of computed buses no slot tracks; `tooWide` gets those wider than their slot.
uint64_t bus_sketch_collect_gpu(void *d_buffers_, uint64_t *out, uint64_t outLen, uint64_t *tooWide) {
    (void)d_buffers_;
    std::lock_guard<std::mutex> lk(busMutex());
    BusSketchState &st = busState();
    *tooWide = 0;
    if (!st.active) return 0;
    std::fill(out, out + outLen, 0);
    uint64_t unknown = 0;
    std::vector<unsigned long long> host(st.totalWords * BUS_LIMBS);
    int prev = 0;
    CHECKCUDAERR(cudaGetDevice(&prev));
    for (auto &[gpu, d] : st.dev) {
        CHECKCUDAERR(cudaSetDevice(gpu));
        CHECKCUDAERR(cudaDeviceSynchronize());
        CHECKCUDAERR(cudaMemcpy(host.data(), d.acc, host.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        unsigned long long u[2] = {0, 0};
        CHECKCUDAERR(cudaMemcpy(u, d.unknown, sizeof(u), cudaMemcpyDeviceToHost));
        unknown += u[0];
        *tooWide += u[1];
        for (uint64_t w = 0; w < std::min<uint64_t>(st.totalWords, outLen); ++w) {
            const unsigned long long *l = &host[BUS_LIMBS * w];
            const unsigned __int128 v = (unsigned __int128)l[0] + ((unsigned __int128)l[1] << 22) + ((unsigned __int128)l[2] << 43);
            out[w] = mulAddFE(out[w], (uint64_t)(v % MUL_P));
        }
    }
    CHECKCUDAERR(cudaSetDevice(prev));
    busFreeAll(st);
    return unknown;
}

// Detail pass: every GPU's records, 4 words each, into `recs` (as many as fit in `recWords`; `*kept`
// of them written), and per traced hash its tuple as (len, `tuple` values) into `vals`. Frees the
// device state. Returns the number of occurrences found, more than `*kept` when a GPU ran out of room.
uint64_t bus_trace_collect_gpu(void *d_buffers_, uint64_t *recs, uint64_t recWords, uint64_t *vals, uint64_t valWords,
                               uint64_t tuple, uint64_t *kept_) {
    (void)d_buffers_;
    *kept_ = 0;
    std::lock_guard<std::mutex> lk(busMutex());
    BusSketchState &st = busState();
    if (!st.active || st.traceHashes.empty()) return 0;
    if (tuple != BUS_MAX_TUPLE) {
        zklog.error("bus debug: the host expects " + std::to_string(tuple) + "-element tuples, the device has "
                    + std::to_string(BUS_MAX_TUPLE));
        busFreeAll(st);
        return 0;
    }
    const uint64_t nTrace = st.traceHashes.size();
    std::fill(vals, vals + valWords, 0);
    uint64_t found = 0, kept = 0;
    std::vector<BusTraceRec> host(st.recCap);
    std::vector<uint64_t> tv(nTrace * BUS_MAX_TUPLE);
    std::vector<uint32_t> tl(nTrace);
    int prev = 0;
    CHECKCUDAERR(cudaGetDevice(&prev));
    for (auto &[gpu, d] : st.dev) {
        CHECKCUDAERR(cudaSetDevice(gpu));
        CHECKCUDAERR(cudaDeviceSynchronize());
        unsigned long long n = 0;
        CHECKCUDAERR(cudaMemcpy(&n, d.nRecs, sizeof(n), cudaMemcpyDeviceToHost));
        found += n;
        const uint64_t take = std::min<uint64_t>(std::min<uint64_t>(n, st.recCap), recWords / 4 - kept);
        CHECKCUDAERR(cudaMemcpy(host.data(), d.recs, take * sizeof(BusTraceRec), cudaMemcpyDeviceToHost));
        memcpy(recs + 4 * kept, host.data(), take * sizeof(BusTraceRec));
        kept += take;
        CHECKCUDAERR(cudaMemcpy(tv.data(), d.traceVals, tv.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CHECKCUDAERR(cudaMemcpy(tl.data(), d.traceLen, tl.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint64_t t = 0; t < nTrace && (t + 1) * (BUS_MAX_TUPLE + 1) <= valWords; ++t) {
            if (tl[t] == 0) continue;
            uint64_t *dst = vals + t * (BUS_MAX_TUPLE + 1);
            dst[0] = tl[t];
            memcpy(dst + 1, &tv[t * BUS_MAX_TUPLE], BUS_MAX_TUPLE * sizeof(uint64_t));
        }
    }
    CHECKCUDAERR(cudaSetDevice(prev));
    busFreeAll(st);
    *kept_ = kept;
    return found;
}

// Releases the device sketch of a run that ended without collecting it.
void bus_sketch_free_gpu(void *) {
    std::lock_guard<std::mutex> lk(busMutex());
    busFreeAll(busState());
}
