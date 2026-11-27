#include "bn128.cuh"
#include "cuda_graph_cache.cuh"
#include "zkglobals.hpp"
#include "proof2zkinStark.hpp"
#include "starks.hpp"
#include "omp.h"
#include "starks_api.hpp"
#include "starks_api_internal.cuh"
#include "starks_api_internal.hpp"
#include "pack_columns.hpp"
#include <cstring>
#include <thread>
#include <chrono>
#include <util/gpu_t.cuh>
#include "multiplicity.hpp"
#include "multiplicity_decoders.hpp"
#include "multiplicity_stream.cuh"
#include "witness_hints_slot.hpp"
#include "multiplicity.cuh"
#include "gpu_witness.hpp"
#include "multiplicity_plan.hpp"
#include "unified_buffer_layout.hpp"
#include "late_arena.hpp"


struct FinalSnarkGPU;
extern void *initFinalSnarkProverGPU(char* zkeyFile, int gpuId);
extern void freeFinalSnarkProverGPU(void *snark_prover);
extern void genFinalSnarkProofGPU(void *proverSnark, void *circomWitnessFinal, uint8_t* proof, uint8_t* publicsSnark);
extern void preAllocateFinalSnarkProverGPU(void *snark_prover, void* unified_buffer_gpu);
extern uint64_t getFinalSnarkProverRequiredGpuSizeGPU(void *snark_prover);
extern uint64_t getFinalSnarkProtocolIdGPU(void *snark_prover);
#ifdef __USE_CUDA__
#include "verify_constraints.cuh"
#include "gen_proof.cuh"
#include "poseidon_goldilocks.cuh"
#include "poseidon2_goldilocks.cuh"
#include "blake3_goldilocks.cuh"
#include "merkle_noleaves.cuh"
#include "hints.cuh"
#include "gen_recursivef_proof.cuh"
#include "poseidon_bn128.cuh"
#include "proofman_sumcheck.cuh"
#include <cuda_runtime.h>
#include <mutex>
#include <algorithm>
#include <map>
#include "stream_commit.cuh"
#include "recursion_trace/gate_bands/gate_bands.hpp"

// gate_bands_gpu.cu
extern "C" void uploadGateBandConstantsGPU(uint64_t family);
extern "C" uint64_t gateBandScratchWordsGPU(uint64_t family);
extern "C" void expandGateBandsGPU(uint64_t *d_trace, uint64_t nCols, uint64_t nRows,
                                   const uint64_t *d_bands, uint64_t nBands, uint64_t aux,
                                   uint64_t family, uint64_t *d_scratch, void *stream);
extern "C" void widenCompactWitnessGPU(uint64_t *d_trace, uint64_t nCols, uint64_t nRows,
                                       const uint64_t *d_compact, uint64_t mapCols, void *stream);

using PrefetchZone = DeviceCommitBuffers::PrefetchZone;

// Process-global handle for stream_commit_pause: the gpu-mops borrower calls
// it from zisk's MO runner thread, which has no DeviceCommitBuffers pointer.
static std::atomic<DeviceCommitBuffers *> gStreamCommitBuffers{nullptr};
// Defined with the headroom getter below; the unified-buffer allocation sizes the graph budget from it.
static uint64_t minHeadroomBytes();

// reserve_best_stream_nonblock_gpu's "never fits" answer; mirrored by STREAM_NEVER_FITS in ffi_starks.rs.
static constexpr uint32_t STREAM_NEVER_FITS = UINT32_MAX - 1;

uint32_t selectStream(DeviceCommitBuffers* d_buffers, uint64_t airgroupId, uint64_t airId, std::string proofType, bool recursive = false, bool force_recursive = false);
void reserveStreamLocked(DeviceCommitBuffers* d_buffers, uint32_t streamId);
static void harvestPipelineStream(DeviceCommitBuffers *d_buffers, uint64_t streamId, bool blocking);
void closeStreamTimer(TimerGPU &timer, uint64_t instanceId, uint64_t airgroupId, uint64_t airId, bool isProve);
void get_proof(DeviceCommitBuffers *d_buffers, uint64_t streamId);


// Calls fn with a null pointer to the active hash family's GPU class for this arity.
template <class Fn>
static void withGpuHashFamily(uint32_t arity, Fn &&fn)
{
    if (get_hash_family() == HashFamily::Blake3) { fn((Blake3GoldilocksGPU *)nullptr); return; }
    const bool p1 = get_hash_family() == HashFamily::Poseidon1;
    switch (arity) {
    case 2: p1 ? fn((PoseidonGoldilocksGPU<8> *)nullptr) : fn((Poseidon2GoldilocksGPU<8> *)nullptr); return;
    case 3: p1 ? fn((PoseidonGoldilocksGPU<12> *)nullptr) : fn((Poseidon2GoldilocksGPU<12> *)nullptr); return;
    case 4: p1 ? fn((PoseidonGoldilocksGPU<16> *)nullptr) : fn((Poseidon2GoldilocksGPU<16> *)nullptr); return;
    default:
        zklog.error("Poseidon Merkle trees support arity 2, 3 or 4");
        exitProcess();
        exit(-1);
    }
}

// Can the proof reuse the slot commit's upper stage-1 tree (Cm1UpperTree)? BLAKE3, arity 2, no
// leaf level, and tall enough that the kept levels include the last-level verification.
static bool cm1UpperTreeEligible(const StarkInfo &si, StreamCommitHash hash)
{
    const uint64_t nExt = 1ull << si.starkStruct.nBitsExt;
    return hash == StreamCommitHash::Blake3 && si.dropLeafLevel && si.starkStruct.merkleTreeArity == 2 &&
           (nExt >> (CM1_UPPER_LEVEL + si.starkStruct.lastLevelVerification + 1)) > 0 &&
           streamCommitUpperWords(nExt, CM1_UPPER_LEVEL) <= CM1_UPPER_LEVEL_MAX_WORDS;
}

void buildMerkleTreeGPU(uint32_t arity, uint64_t *d_tree, uint64_t *d_input,
                         uint64_t nCols, uint64_t nRows, Layout layout, cudaStream_t stream)
{
    withGpuHashFamily(arity, [&](auto *h) {
        std::remove_pointer_t<decltype(h)>::merkletree(arity, d_tree, d_input, nCols, nRows, layout, stream);
    });
}

void buildMerkleTreeNoLeavesGPU(uint32_t arity, uint64_t *d_tree, uint64_t *d_input,
                                uint64_t nCols, uint64_t nRows, Layout layout, cudaStream_t stream)
{
    withGpuHashFamily(arity, [&](auto *h) {
        merkletreeNoLeaves<std::remove_pointer_t<decltype(h)>>(arity, d_tree, d_input, nCols, nRows, layout, stream);
    });
}

void leafSiblingsNoLeavesGPU(uint32_t arity, const uint64_t *d_trace, uint64_t nCols, uint64_t nRows, Layout layout,
                             const uint64_t *d_queries, uint64_t nQueries, uint64_t *d_scratch, uint64_t *d_proofBuf,
                             uint64_t bufferWidth, uint64_t maxTreeWidth, cudaStream_t stream)
{
    withGpuHashFamily(arity, [&](auto *h) {
        leafSiblingsNoLeaves<std::remove_pointer_t<decltype(h)>>((const gl64_t *)d_trace, nCols, nRows, layout, d_queries,
                                                                  nQueries, arity, (gl64_t *)d_scratch, (gl64_t *)d_proofBuf,
                                                                  bufferWidth, maxTreeWidth, stream);
    });
}

void runGrindingGPU(uint64_t *d_nonce, uint64_t *d_nonceBlock, const uint64_t *d_in,
                    uint32_t n_bits, cudaStream_t stream)
{
    if (get_hash_family() == HashFamily::Blake3) {
        Blake3GoldilocksGPU::grinding(d_nonce, d_nonceBlock, d_in, n_bits, stream);
    } else if (get_hash_family() == HashFamily::Poseidon1) {
        PoseidonGoldilocksGPU<8>::grinding(d_nonce, d_nonceBlock, d_in, n_bits, stream);
    } else {
        Poseidon2GoldilocksGPUGrinding::grinding(d_nonce, d_nonceBlock, d_in, n_bits, stream);
    }
}

uint32_t register_host_memory_gpu(void *ptr, uint64_t size) {
    if (ptr == nullptr || size == 0) return 0;
    cudaError_t err = cudaHostRegister(ptr, size, cudaHostRegisterPortable);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return 1;
}

void unregister_host_memory_gpu(void *ptr) {
    if (ptr == nullptr) return;
    cudaError_t err = cudaHostUnregister(ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
    }
}

// Host-trace release gates: each launch arms one per instance behind its trace H2D, and the caller
// waits on it before recycling the buffer. Per launch, not per stream: in pipeline mode the next
// prover can reuse the stream before this caller waits.

// Sync `g` outside the lock, then free it.
static void syncAndFreeTraceGate(StreamData &sd, StreamData::TraceGate &g, std::unique_lock<std::mutex> &lk) {
    g.state = StreamData::TraceGate::WAITING;
    cudaEvent_t ev = g.event;
    lk.unlock();
    CHECKCUDAERR(cudaEventSynchronize(ev));
    lk.lock();
    g.state = StreamData::TraceGate::FREE;
    sd.traceGateCv.notify_all();
}

// Arm `instanceId`'s gate on the stream that carried its H2D. If all gates are armed, the oldest is
// waited out first.
static void armTraceGate(StreamData &sd, uint64_t instanceId, cudaStream_t uploadStream) {
    using TG = StreamData::TraceGate;
    std::unique_lock<std::mutex> lk(sd.traceGateMutex);
    for (;;) {
        TG *free = nullptr, *oldest = nullptr;
        for (TG &g : sd.traceGates) {
            if (g.state == TG::FREE) { free = &g; break; }
            if (g.state == TG::ARMED && (oldest == nullptr || g.seq < oldest->seq)) oldest = &g;
        }
        if (free != nullptr) {
            free->state = TG::ARMED;
            free->instanceId = instanceId;
            free->seq = sd.traceGateSeq++;
            CHECKCUDAERR(cudaEventRecord(free->event, uploadStream));
            return;
        }
        if (oldest != nullptr) syncAndFreeTraceGate(sd, *oldest, lk);
        else sd.traceGateCv.wait(lk);   // every gate is being waited on by another thread
    }
}

// Block until `instanceId`'s host trace on `streamId` has been read. No-op if nothing is pending.
void wait_trace_h2d_done_gpu(void *d_buffers_, uint64_t streamId, uint64_t instanceId) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    // Guard the C-ABI surface: an out-of-range streamId would index streamsData OOB and segfault.
    if (streamId >= d_buffers->n_total_streams) return;
    using TG = StreamData::TraceGate;
    StreamData &sd = d_buffers->streamsData[streamId];
    cudaSetDevice(sd.gpuId);
    std::unique_lock<std::mutex> lk(sd.traceGateMutex);
    for (;;) {
        TG *armed = nullptr;
        bool inFlight = false;
        for (TG &g : sd.traceGates) {
            if (g.instanceId != instanceId) continue;
            if (g.state == TG::ARMED) { armed = &g; break; }
            if (g.state == TG::WAITING) inFlight = true;   // being evicted by armTraceGate
        }
        if (armed != nullptr) syncAndFreeTraceGate(sd, *armed, lk);
        else if (inFlight) sd.traceGateCv.wait(lk);
        else return;
    }
}

void *gen_device_buffers_gpu(uint32_t node_rank, uint32_t node_size, const int32_t* numa_nodes, uint32_t arity, uint32_t max_n_bits_ext)
{
    int32_t numa_node = (numa_nodes != nullptr && node_rank < node_size) ? numa_nodes[node_rank] : -1;

    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        std::cerr << "CUDA error getting device count: " << cudaGetErrorString(err) << std::endl;
        exit(1);
    }

    if (deviceCount < (int)node_size) {
        zklog.error("GPU sharing not supported: " + std::to_string(node_size) + 
                   " processes but only " + std::to_string(deviceCount) + " GPUs available");
        exit(1);
    }

    if (deviceCount % node_size != 0) {
        zklog.warning("Uneven GPU distribution: " + std::to_string(deviceCount) + 
                     " GPUs across " + std::to_string(node_size) + " processes");
    }

    // Helper lambda to get GPU NUMA node
    auto get_gpu_numa_node = [](int gpu_id) -> int {
        int numa_node = -1;
#if CUDART_VERSION >= 12000
        // CUDA 12+: cudaDevAttrHostNumaId
        cudaError_t err = cudaDeviceGetAttribute(&numa_node, cudaDevAttrHostNumaId, gpu_id);
#elif CUDART_VERSION >= 10020
        // CUDA 10.2-11.x: cudaDevAttrNumaNodeId
        cudaError_t err = cudaDeviceGetAttribute(&numa_node, cudaDevAttrNumaNodeId, gpu_id);
#else
        // Older CUDA: no NUMA support
        cudaError_t err = cudaErrorNotSupported;
#endif
        if (err != cudaSuccess || numa_node < 0) {
            return -1;
        }
        return numa_node;
    };

    // Build GPU NUMA affinity map
    // If no process NUMA info available, put all GPUs in bucket -1 for simple distribution
    std::vector<int> gpu_numa_nodes(deviceCount);
    std::map<int, std::vector<int>> gpus_by_numa;
    
    for (int gpu = 0; gpu < deviceCount; gpu++) {
        int gpu_numa = (numa_nodes != nullptr) ? get_gpu_numa_node(gpu) : -1;
        gpu_numa_nodes[gpu] = gpu_numa;
        gpus_by_numa[gpu_numa].push_back(gpu);
    }

    // Calculate how many GPUs each process should get
    uint32_t base_gpus_per_process = deviceCount / node_size;
    uint32_t remainder = deviceCount % node_size;
    uint32_t my_gpu_count = base_gpus_per_process + (node_rank < remainder ? 1 : 0);
    
    // Map: rank -> assigned GPUs
    std::map<uint32_t, std::vector<int>> rank_to_gpus;
    
    // First pass: each rank picks from its own NUMA node (or -1 if unknown)
    for (uint32_t r = 0; r < node_size; r++) {
        uint32_t r_gpu_count = base_gpus_per_process + (r < remainder ? 1 : 0);
        int r_numa = (numa_nodes != nullptr) ? numa_nodes[r] : -1;
        
        while (rank_to_gpus[r].size() < r_gpu_count && !gpus_by_numa[r_numa].empty()) {
            int gpu = gpus_by_numa[r_numa].back();
            gpus_by_numa[r_numa].pop_back();
            rank_to_gpus[r].push_back(gpu);
        }
    }
    
    // Collect remaining GPUs into a pool (deterministic order - std::map iterates by key)
    std::vector<int> remaining_gpus;
    for (auto& kv : gpus_by_numa) {
        for (int gpu : kv.second) {
            remaining_gpus.push_back(gpu);
        }
    }
    
    // Second pass: fill ranks that didn't get enough GPUs
    size_t remaining_idx = 0;
    for (uint32_t r = 0; r < node_size; r++) {
        uint32_t r_gpu_count = base_gpus_per_process + (r < remainder ? 1 : 0);
        while (rank_to_gpus[r].size() < r_gpu_count && remaining_idx < remaining_gpus.size()) {
            rank_to_gpus[r].push_back(remaining_gpus[remaining_idx++]);
        }
    }
    
    // Extract my assignment
    std::vector<uint32_t> assigned_gpus;
    for (int gpu : rank_to_gpus[node_rank]) {
        assigned_gpus.push_back(static_cast<uint32_t>(gpu));
    }
    
    // Verify we got the right number of GPUs (balance guarantee)
    if(assigned_gpus.size() != my_gpu_count){
        zklog.error("GPU assignment error: rank " + std::to_string(node_rank) + 
                   " expected " + std::to_string(my_gpu_count) + " GPUs but got " + 
                   std::to_string(assigned_gpus.size()));
        exit(1);
    }
    
    // Print GPU assignment for this rank
    {
        std::string gpu_info;
        for (size_t i = 0; i < assigned_gpus.size(); i++) {
            if (i > 0) gpu_info += " ";
            gpu_info += std::to_string(assigned_gpus[i]) + "(numa" + std::to_string(gpu_numa_nodes[assigned_gpus[i]]) + ")";
        }
        zklog.info("GPU assignment: node_rank=" + std::to_string(node_rank) + 
                  " numa=" + std::to_string(numa_node) + 
                  " GPUs=[" + gpu_info + "]");
    }
    
    // Warn only if NUMA affinity couldn't be fully satisfied    
    uint32_t numa_local_count = 0;
    for (auto g : assigned_gpus) {
        if (gpu_numa_nodes[g] == numa_node && numa_node >= 0) numa_local_count++;
    }
    if (numa_local_count < my_gpu_count) {
        std::string gpu_list;
        for (size_t i = 0; i < assigned_gpus.size(); i++) {
            if (i > 0) gpu_list += " ";
            auto g = assigned_gpus[i];
            gpu_list += std::to_string(g);
            if (gpu_numa_nodes[g] == numa_node && numa_node >= 0) {
                gpu_list += "(local)";
            } else {
                gpu_list += "(numa" + std::to_string(gpu_numa_nodes[g]) + ")";
            }
        }
        zklog.warning("GPU NUMA affinity: node_rank=" + std::to_string(node_rank) + 
                        " on NUMA " + std::to_string(numa_node) + " got " + 
                        std::to_string(numa_local_count) + "/" + std::to_string(my_gpu_count) + 
                        " NUMA-local GPUs: [" + gpu_list + "]");
    }
    
    
    uint32_t n_gpus = assigned_gpus.size();
    assert(n_gpus > 0 && n_gpus < 32);
    
    uint32_t my_gpu_ids[32];
    for (uint32_t i = 0; i < n_gpus; i++) {
        my_gpu_ids[i] = assigned_gpus[i];
    }

    // Scope sppark's GPU registry to this rank's devices before it probes all GPUs.
    {
        int ords[32];
        uint32_t n = n_gpus < 32 ? n_gpus : 32;
        for (uint32_t i = 0; i < n; i++) ords[i] = (int)my_gpu_ids[i];
        sppark_set_visible_devices(ords, (int)n);
    }

    // Create primary contexts only on this rank's assigned GPUs; never implicitly touch GPU 0.
    // Non-owning ranks would each create a ~300 MB context there and starve GPU 0's owner, so
    // we end on an assigned GPU rather than syncing back to GPU 0.
    for (uint32_t i = 0; i < n_gpus; i++) {
        cudaSetDevice(my_gpu_ids[i]);
        cudaFree(0);
        cudaDeviceSynchronize();
    }
    cudaSetDevice(my_gpu_ids[0]);

    // Initialize small GPU constants for BOTH Poseidon families unconditionally.
    switch(arity){
        case 2:
            PoseidonGoldilocksGPU<8>::initConstants(my_gpu_ids, n_gpus);
            Poseidon2GoldilocksGPU<8>::initConstants(my_gpu_ids, n_gpus);
            break;
        case 3:
            PoseidonGoldilocksGPU<12>::initConstants(my_gpu_ids, n_gpus);
            Poseidon2GoldilocksGPU<12>::initConstants(my_gpu_ids, n_gpus);
            break;
        case 4:
            PoseidonGoldilocksGPU<16>::initConstants(my_gpu_ids, n_gpus);
            Poseidon2GoldilocksGPU<16>::initConstants(my_gpu_ids, n_gpus);
            break;
        default:
            zklog.error("Unsupported merkle tree arity. Supported arities are 2, 3 and 4.");
            exit(1);
    }
    PoseidonGoldilocksGPUGrinding::initConstants(my_gpu_ids, n_gpus);
    Poseidon2GoldilocksGPUGrinding::initConstants(my_gpu_ids, n_gpus);
    TranscriptGL_GPU::init_const(my_gpu_ids, n_gpus, arity);


    cudaDeviceSynchronize();

    // Create and initialize DeviceCommitBuffers structure
    DeviceCommitBuffers *d_buffers = new DeviceCommitBuffers();
    d_buffers->n_gpus = n_gpus;
    d_buffers->gpus_g2l = (uint32_t *)malloc(deviceCount * sizeof(uint32_t));
    d_buffers->my_gpu_ids = (uint32_t *)malloc(d_buffers->n_gpus * sizeof(uint32_t));
    for (uint32_t i = 0; i < d_buffers->n_gpus; i++) {
        d_buffers->my_gpu_ids[i] = my_gpu_ids[i];
        d_buffers->gpus_g2l[d_buffers->my_gpu_ids[i]] = i;
    }
    d_buffers->d_aux_trace = (gl64_t ***)malloc(d_buffers->n_gpus * sizeof(gl64_t**));
    d_buffers->d_aux_traceAggregation = (gl64_t ***)malloc(d_buffers->n_gpus * sizeof(gl64_t**));
    d_buffers->d_constPols = (gl64_t **)malloc(d_buffers->n_gpus * sizeof(gl64_t*));
    d_buffers->d_constPolsAggregation = (gl64_t **)malloc(d_buffers->n_gpus * sizeof(gl64_t*));
    d_buffers->gpuMemoryBuffer = (gl64_t **)malloc(d_buffers->n_gpus * sizeof(gl64_t*));
    for (uint32_t i = 0; i < d_buffers->n_gpus; i++) {
        d_buffers->gpuMemoryBuffer[i] = nullptr;
    }
    
    return (void *)d_buffers;
}

void use_packed_trace_gpu(void *d_buffers_, bool packed) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    d_buffers->packedTrace = packed;
}

// Upload (per program) the instruction table for an indexed air onto every local GPU's
// AirInstanceInfo. Non-indexed instances (d_col_source == nullptr) are skipped.
void register_instruction_table_gpu(void *d_buffers_, uint64_t airgroupId, uint64_t airId,
                                    uint64_t *table, uint64_t num_entries, uint64_t words_per_entry) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    std::pair<uint64_t, uint64_t> key = {airgroupId, airId};
    uint64_t uploaded = 0;
    auto it = d_buffers->air_instances.find(key);
    if (it != d_buffers->air_instances.end()) {
        for (auto &per_proof_type : it->second) {
            std::vector<AirInstanceInfo *> &instances = per_proof_type.second;
            for (int i = 0; i < d_buffers->n_gpus && i < (int)instances.size(); ++i) {
                AirInstanceInfo *aii = instances[i];
                if (aii == nullptr || aii->d_col_source == nullptr) continue; // indexed airs only
                cudaSetDevice(d_buffers->my_gpu_ids[i]);
                aii->set_instruction_table(table, num_entries, words_per_entry);
                uploaded++;
            }
        }
    }
    // Nothing uploaded means the air was not set up yet (register before load_device_setups) or it
    // carries no indexed descriptor. Either way the later unpack aborts, so say so at the actual
    // cause rather than letting it fail silently here.
    if (uploaded == 0) {
        zklog.warning("register_instruction_table: air (" + std::to_string(airgroupId) + "," +
                      std::to_string(airId) + ") matched no indexed AirInstanceInfo; the table was "
                      "NOT uploaded (register after load_device_setups, and only for indexed airs)");
    }
}

// Non-recursive areas are sized per stream from d_buffers->aux_trace_sizes, not one uniform size.
void alloc_device_large_buffers_gpu(void *d_buffers_, uint64_t auxTraceRecursiveArea, uint64_t totalConstPols, uint64_t totalConstPolsAggregation, uint64_t unifiedBufferPadArea, uint64_t prefetchRegionArea, uint64_t phaseAAliasOffset, uint64_t lateRegionBytes, uint64_t nSlots, uint64_t slotBytes, uint64_t headroomBytes) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    uint64_t constPolsSize = totalConstPols * sizeof(Goldilocks::Element);
    uint64_t constPolsAggregationSize = totalConstPolsAggregation * sizeof(Goldilocks::Element);
    uint64_t auxTraceRecursiveSize = auxTraceRecursiveArea * sizeof(Goldilocks::Element);
    uint64_t unifiedBufferPadSize = unifiedBufferPadArea * sizeof(Goldilocks::Element);
    uint64_t prefetchRegionSize = prefetchRegionArea * sizeof(Goldilocks::Element);

    uint64_t totalAuxTraceArea = 0;
    for (uint32_t j = 0; j < d_buffers->n_streams; ++j) {
        totalAuxTraceArea += d_buffers->aux_trace_sizes[j];
    }
    uint64_t totalAuxTraceSize = totalAuxTraceArea * sizeof(Goldilocks::Element);
    // Phase-B aliases live inside the basic stream's buffer: no area of their own.
    uint64_t totalAuxTraceRecursiveSize =
        d_buffers->phaseBAliased ? 0 : d_buffers->n_recursive_streams * auxTraceRecursiveSize;
    // Phase B: two halves (localStreamId 0, 1) and, when the Rust side found room beside the largest
    // basic, the phase-A alias (localStreamId 2) at phaseAAliasOffset.
    const bool phaseAAlias = d_buffers->phaseBAliased && phaseAAliasOffset > 0;
    // The alias's capacity (stream minus offset) is what the reservation scan checks per launch; the
    // Rust side only creates it when that holds the recursive class.
    if (d_buffers->phaseBAliased &&
        (d_buffers->n_streams != 1 || d_buffers->n_recursive_streams != (phaseAAlias ? 3u : 2u) ||
         d_buffers->aux_trace_sizes[0] < 2 * auxTraceRecursiveArea ||
         (phaseAAlias && phaseAAliasOffset >= d_buffers->aux_trace_sizes[0]))) {
        zklog.error("Phase B needs one basic stream holding two recursive classes (" +
                    std::to_string(d_buffers->n_streams) + " basic, " +
                    std::to_string(d_buffers->n_recursive_streams) + " recursive, basic " +
                    std::to_string(d_buffers->aux_trace_sizes[0]) + " vs 2 x " +
                    std::to_string(auxTraceRecursiveArea) + " elements, phase-A alias offset " +
                    std::to_string(phaseAAliasOffset) + ")");
        exitProcess();
    }

    ubl::In in;
    in.basicConst = constPolsSize;
    in.lateRegion = lateRegionBytes;
    in.prefetch = prefetchRegionSize;
    in.auxTotal = totalAuxTraceSize;
    in.recursiveTotal = totalAuxTraceRecursiveSize;
    // 1 MiB keeps slot bases 16-byte aligned for vectorized kernel accesses.
    d_buffers->streamCommitSlotBytes = ubl::alignUp(slotBytes, ubl::AUX_ALIGN);
    // The slots live inside the first basic stream; fewer slots beat none, and none is the caller's to report.
    const uint64_t firstStreamBytes = d_buffers->n_streams > 0 ? d_buffers->aux_trace_sizes[0] * sizeof(Goldilocks::Element) : 0;
    if (d_buffers->streamCommitSlotBytes > 0 && nSlots * d_buffers->streamCommitSlotBytes > firstStreamBytes) {
        const uint64_t fit = firstStreamBytes / d_buffers->streamCommitSlotBytes;
        zklog.warning("streaming-commit slots: " + std::to_string(nSlots) + " x " +
                      std::to_string(d_buffers->streamCommitSlotBytes >> 20) + " MB exceed the first basic stream (" +
                      std::to_string(firstStreamBytes >> 20) + " MB); using " + std::to_string(fit));
        nSlots = fit;
    }
    in.slots = nSlots * d_buffers->streamCommitSlotBytes;
    in.aggConst = constPolsAggregationSize;
    in.snarkPad = unifiedBufferPadSize;
    const ubl::Layout L = ubl::plan(in);
    d_buffers->layout = L;
    const uint64_t totalGpuMemoryPerGpu = L.end;
    auto gb = [](uint64_t v) { return std::to_string(v / (1024.0 * 1024.0 * 1024.0)); };

    // Per-stream proof double-buffer only (traces DMA from a page-locked pool; the other fixed
    // slots are negligible). n_total_streams spans every GPU, and this line is printed per GPU.
    const uint64_t streamsPerGpu =
        d_buffers->n_gpus > 0 ? d_buffers->n_total_streams / d_buffers->n_gpus : d_buffers->n_total_streams;
    uint64_t totalPinnedMemoryPerGpu =
        streamsPerGpu * d_buffers->max_size_proof * 2 * sizeof(Goldilocks::Element);

    zklog.info("Memory allocation per GPU:");
    zklog.info("  - Constant polynomials: " + std::to_string(constPolsSize / (1024.0 * 1024.0 * 1024.0)) + " GB");
    zklog.info("  - Constant polynomials aggregation: " + std::to_string(constPolsAggregationSize / (1024.0 * 1024.0 * 1024.0)) + " GB");
    zklog.info("  - Snark floor padding: " + std::to_string(unifiedBufferPadSize / (1024.0 * 1024.0 * 1024.0)) + " GB");
    zklog.info("  - Prefetch region: " + std::to_string(prefetchRegionSize / (1024.0 * 1024.0 * 1024.0)) + " GB");
    zklog.info("  - Late region: " + gb(lateRegionBytes) + " GB");
    // Collapse the per-stream sizes back into "count x size" classes; they arrive grouped.
    std::string auxTraceClasses;
    for (uint32_t j = 0; j < d_buffers->n_streams; ) {
        uint32_t k = j;
        while (k < d_buffers->n_streams && d_buffers->aux_trace_sizes[k] == d_buffers->aux_trace_sizes[j]) ++k;
        if (j != 0) auxTraceClasses += " + ";
        auxTraceClasses += std::to_string(k - j) + " x " +
            std::to_string(d_buffers->aux_trace_sizes[j] * sizeof(Goldilocks::Element) / (1024.0 * 1024.0 * 1024.0)) +
            " GB";
        j = k;
    }
    zklog.info("  - Auxiliary trace (" + std::to_string(d_buffers->n_streams) + " streams): " + std::to_string(totalAuxTraceSize / (1024.0 * 1024.0 * 1024.0)) + " GB [" + auxTraceClasses + "]");
    zklog.info("  - Auxiliary trace recursive (" + std::to_string(d_buffers->n_recursive_streams) + " streams): " + std::to_string(totalAuxTraceRecursiveSize / (1024.0 * 1024.0 * 1024.0)) + " GB" +
               (d_buffers->phaseBAliased ? " (phase B: aliased over the basic stream)" : ""));
    zklog.info("  - Unified buffer per GPU: " + std::to_string(totalGpuMemoryPerGpu / (1024.0 * 1024.0 * 1024.0)) + " GB");
    zklog.info("  - Pinned host memory per GPU: " + std::to_string(totalPinnedMemoryPerGpu / (1024.0 * 1024.0 * 1024.0)) + " GB");

    d_buffers->constPolsSize = constPolsSize;
    d_buffers->unifiedBufferSize = totalGpuMemoryPerGpu;
    d_buffers->firstGpuBufferBorrowed.store(0, std::memory_order_relaxed);
   
    gStreamCommitBuffers.store(d_buffers, std::memory_order_release);

    d_buffers->auxTraceRecursiveBytes = auxTraceRecursiveSize;

    // Allocate large GPU buffers with a single malloc per GPU
    for (int i = 0; i < d_buffers->n_gpus; i++) {
        cudaSetDevice(d_buffers->my_gpu_ids[i]);
        
        // Check available GPU memory
        size_t freeMem, totalMem;
        CHECKCUDAERR(cudaMemGetInfo(&freeMem, &totalMem));
        zklog.info("GPU " + std::to_string(d_buffers->my_gpu_ids[i]) + ": Available memory: " + 
                   std::to_string(freeMem / (1024.0 * 1024.0 * 1024.0)) + " GB / " + 
                   std::to_string(totalMem / (1024.0 * 1024.0 * 1024.0)) + " GB");
        
        if (freeMem < totalGpuMemoryPerGpu) {
            zklog.error("GPU " + std::to_string(d_buffers->my_gpu_ids[i]) +
                       ": Insufficient memory. Need " + std::to_string(totalGpuMemoryPerGpu / (1024.0 * 1024.0 * 1024.0)) +
                       " GB but only " + std::to_string(freeMem / (1024.0 * 1024.0 * 1024.0)) + " GB available");
            exit(1);
        }

        // Allocate one large contiguous block of GPU memory (unified buffer)
        gl64_t *gpuMemoryBlock;
        CHECKCUDAERR(cudaMalloc(&gpuMemoryBlock, totalGpuMemoryPerGpu));
        d_buffers->gpuMemoryBuffer[i] = gpuMemoryBlock;  // Store the base pointer

        zklog.info("GPU " + std::to_string(d_buffers->my_gpu_ids[i]) +
                   ": Allocated " + std::to_string(totalGpuMemoryPerGpu / (1024.0 * 1024.0 * 1024.0)) +
                   " GB unified (const pols and floor padding included)");

        // The CUDA graphs' share of the headroom the plan was made with: headroom - min headroom.
        {
            const uint64_t minHeadroom = minHeadroomBytes();
            const uint64_t graphBudget = headroomBytes > minHeadroom ? headroomBytes - minHeadroom : 0;
            cudagraph::setBudget((int)d_buffers->my_gpu_ids[i], graphBudget);
            const std::string what = " (headroom " + std::to_string(headroomBytes >> 20) + " MB, min headroom " +
                                     std::to_string(minHeadroom >> 20) + " MB)";
            if (graphBudget == 0)
                zklog.warning("GPU " + std::to_string(d_buffers->my_gpu_ids[i]) + ": no room for CUDA graphs" + what +
                              "; every region runs directly");
            else
                zklog.info("GPU " + std::to_string(d_buffers->my_gpu_ids[i]) + ": CUDA graph budget " +
                           std::to_string(graphBudget >> 20) + " MB" + what);
        }

        uint8_t *b = (uint8_t *)gpuMemoryBlock;
        auto at = [&](uint64_t off) { return (gl64_t *)(b + off); };
        d_buffers->d_constPols[i] = at(0);
        lateArenaBind((int)d_buffers->my_gpu_ids[i], b + L.late, lateRegionBytes);
        if (i == 0) {
            d_buffers->prefetchZones = new DeviceCommitBuffers::PrefetchZone[d_buffers->n_gpus];
            d_buffers->prefetchRegionBytes = prefetchRegionSize;
        }
        d_buffers->prefetchZones[i].base = prefetchRegionArea > 0 ? at(L.prefetch) : nullptr;
        uint64_t off = L.auxBase;
        for (int j = 0; j < d_buffers->n_streams; ++j) {
            d_buffers->d_aux_trace[i][j] = at(off);
            off += d_buffers->aux_trace_sizes[j] * sizeof(Goldilocks::Element);
        }
        // Phase B: [0..A) and [A..2A) over the basic stream (validated above); the alias is its tail.
        for (int j = 0; j < d_buffers->n_recursive_streams; ++j) {
            if (d_buffers->phaseBAliased && j == 2) {
                d_buffers->d_aux_traceAggregation[i][j] = at(L.auxBase + phaseAAliasOffset * sizeof(Goldilocks::Element));
                StreamData &alias = d_buffers->streamsData[(uint64_t)i * (d_buffers->n_streams + d_buffers->n_recursive_streams) + d_buffers->n_streams + j];
                alias.auxTraceCapacity = d_buffers->aux_trace_sizes[0] - phaseAAliasOffset;
            } else if (d_buffers->phaseBAliased) {
                d_buffers->d_aux_traceAggregation[i][j] = at(L.auxBase + (uint64_t)j * auxTraceRecursiveSize);
            } else {
                d_buffers->d_aux_traceAggregation[i][j] = at(L.recursiveBase + (uint64_t)j * auxTraceRecursiveSize);
            }
        }
        d_buffers->phaseAAliasOffset = phaseAAlias ? phaseAAliasOffset : 0;
        d_buffers->d_constPolsAggregation[i] = at(L.aggBase);

        if (i == 0)
            zklog.info("Unified buffer carve (GB): basic 0 | late " + gb(L.late) + " | prefetch " + gb(L.prefetch) +
                       " | aux/slots " + gb(L.auxBase) + " | mops " + gb(L.mopsBase) + " | agg " + gb(L.aggBase) +
                       " | end " + gb(L.end));
    }

    zklog.info("All GPU memory allocations successful");
}

// `auxTraceSizes`: field elements per non-recursive stream, largest class first (plan_stream_layout).
uint64_t gen_device_streams_gpu(void *d_buffers_, uint64_t n_streams, uint64_t n_recursive_streams, const uint64_t *auxTraceSizes, uint64_t maxSizeProverBufferAggregation, uint64_t maxProofSize, uint64_t merkleTreeArity) {

    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    d_buffers->n_streams = n_streams;
    d_buffers->n_recursive_streams = n_recursive_streams;
    d_buffers->n_total_streams = d_buffers->n_gpus * (d_buffers->n_streams + d_buffers->n_recursive_streams);

    // Retained for the whole run: the memory carve below and every stream selection read it.
    free(d_buffers->aux_trace_sizes);
    d_buffers->aux_trace_sizes = (uint64_t *)malloc(n_streams * sizeof(uint64_t));
    for (uint64_t j = 0; j < n_streams; ++j) {
        d_buffers->aux_trace_sizes[j] = auxTraceSizes[j];
    }

    // Allocate d_aux_trace arrays now that we know stream counts
    for (uint32_t i = 0; i < d_buffers->n_gpus; i++) {
        d_buffers->d_aux_trace[i] = (gl64_t **)malloc(n_streams * sizeof(gl64_t*));
        d_buffers->d_aux_traceAggregation[i] = (gl64_t **)malloc(n_recursive_streams * sizeof(gl64_t*));
    }
    d_buffers->max_size_proof = maxProofSize;

    if (d_buffers->streamsData != nullptr) {
        for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
            d_buffers->streamsData[i].free();
        }
        delete[] d_buffers->streamsData;
    }
    d_buffers->streamsData = new StreamData[d_buffers->n_total_streams];

    for(uint64_t i=0; i< d_buffers->n_gpus; ++i){
        uint64_t gpu_stream_start = i * (d_buffers->n_streams + d_buffers->n_recursive_streams);

        for (uint64_t j = 0; j < d_buffers->n_streams; j++) {
            StreamData &sd = d_buffers->streamsData[gpu_stream_start + j];
            sd.initialize(maxProofSize, d_buffers->my_gpu_ids[i], j, false, merkleTreeArity);
            sd.auxTraceCapacity = auxTraceSizes[j];
        }

        for (uint64_t j = 0; j < d_buffers->n_recursive_streams; j++) {
            StreamData &sd = d_buffers->streamsData[gpu_stream_start + d_buffers->n_streams + j];
            sd.initialize(maxProofSize, d_buffers->my_gpu_ids[i], j, true, merkleTreeArity);
            sd.auxTraceCapacity = maxSizeProverBufferAggregation;
        }
    }

    return d_buffers->n_gpus;
}

// Fence all device work before a terminal free: wait (bounded) for the entries counted by
// InFlightScope to leave, then fence the work they queued. Bounded so a wedged stream degrades to a
// diagnostic, not an unbounded hang. `cancelled` is raised for entries that opt into checking it
// (see InFlightScope::cancelled); today none do, so this relies on the refcount wait alone.
static void wait_device_idle_before_teardown(DeviceCommitBuffers *d_buffers) {
    d_buffers->cancelled.store(true, std::memory_order_seq_cst);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (d_buffers->device_active.load(std::memory_order_seq_cst) > 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    const int64_t still_active = d_buffers->device_active.load(std::memory_order_acquire);
    if (still_active > 0) {
        printf("[teardown] WARNING: %ld device operation(s) still in flight after 30s; freeing anyway\n",
               (long)still_active);
        fflush(stdout);
    }

    // Fence work queued by entries that already returned, before freeing the memory it references.
    // Bounded per-stream so a wedged stream degrades to a diagnostic, not an unbounded hang. All
    // proof work runs on the three named streams of each StreamData, so polling those covers it.
    if (d_buffers->streamsData != nullptr) {
        bool any_timed_out = false;
        for (uint32_t s = 0; s < d_buffers->n_total_streams; ++s) {
            StreamData &sd = d_buffers->streamsData[s];
            cudaSetDevice(sd.gpuId);
            // The custom-commit and fixed-tree lanes too: the proof waits their completion events only
            // where it first reads their output, so a job that ends before that leaves their work
            // unfenced by `stream`.
            const cudaStream_t lanes[] = {sd.stream, sd.customStream, sd.fixedStream};
            for (cudaStream_t stream : lanes) {
                // Per-stream deadline so one wedged stream can't starve the fencing of the rest: a
                // shared deadline let a stuck stream burn the whole budget, freeing later streams still in use.
                const auto stream_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (cudaStreamQuery(stream) == cudaErrorNotReady &&
                       std::chrono::steady_clock::now() < stream_deadline) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                if (stream == sd.stream && d_buffers->pipelineMode) harvestPipelineStream(d_buffers, s, true);
                if (std::chrono::steady_clock::now() >= stream_deadline) {
                    any_timed_out = true;
                }
                cudaGetLastError();  // clear the sticky status left by the last query
            }
        }
        if (any_timed_out) {
            printf("[teardown] WARNING: a device stream did not drain within 10s; freeing anyway\n");
            fflush(stdout);
        }
    }
    // A queued staging still reads its host trace: fence every zone's copy stream too.
    if (d_buffers->prefetchArmed) {
        for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
            cudaStream_t zs = d_buffers->prefetchZones[g].stream;
            if (zs == nullptr) continue;
            cudaSetDevice(d_buffers->my_gpu_ids[g]);
            const auto stream_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (cudaStreamQuery(zs) == cudaErrorNotReady && std::chrono::steady_clock::now() < stream_deadline) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            cudaGetLastError();
        }
    }
}

// Wait for every staging in flight on the zones' copy streams: their host traces are then free
// to recycle.
static void prefetchZonesSync(DeviceCommitBuffers *d_buffers) {
    if (d_buffers == nullptr || !d_buffers->prefetchArmed) return;
    for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
        if (d_buffers->prefetchZones[g].stream == nullptr) continue;
        cudaSetDevice(d_buffers->my_gpu_ids[g]);
        CHECKCUDAERR(cudaStreamSynchronize(d_buffers->prefetchZones[g].stream));
    }
}

void reset_device_streams_gpu(void *d_buffers_) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    prefetchZonesSync(d_buffers);
    // Drained, so drop the stagings no commit consumed (a cancelled run's): left marked, they
    // would hold their units and refuse every later staging.
    if (d_buffers->prefetchArmed) {
        for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
            PrefetchZone &z = d_buffers->prefetchZones[g];
            std::lock_guard<std::mutex> lk(z.mutex);
            for (uint32_t s = 0; s < DeviceCommitBuffers::PREFETCH_UNITS_MAX; s++) {
                z.instanceId[s] = -1;
                z.spanUnits[s] = 0;
                z.traceBytes[s] = 0;
            }
        }
    }

    for(uint64_t i=0; i< d_buffers->n_total_streams; ++i){
        // Fence the stream BEFORE taking the lock: this sync can block indefinitely on a wedged
        // cancelled stream, and holding the per-stream lock across it would wedge every concurrent
        // harvest/selectStream on that stream too.
        cudaSetDevice(d_buffers->streamsData[i].gpuId);
        CHECKCUDAERR(cudaStreamSynchronize(d_buffers->streamsData[i].stream));
        // Mutate under the per-stream lock or SEGV: a concurrent get_stream_proofs harvest reads
        // `proofType` (a std::string) under this same lock; unlocked, invalidateContext()'s
        // `proofType = ""` frees it mid-read.
        StreamData &sd = d_buffers->streamsData[i];
        std::lock_guard<std::mutex> lg(sd.mutex_stream_selection);
        sd.invalidateContext();
        sd.instanceId = -1;   // full teardown: drop the instance association
        sd.reset(true);
        // Completion ring: a job cancelled with proofs in flight leaves finished slots here, and
        // the next job's first harvest would write them into a dead host buffer and fire
        // completions for instance ids that now belong to another block (seen as a recursive1
        // witness failing VerifyEvaluations 100 ms into the proofs phase). Drop them unharvested.
        {
            std::lock_guard<std::mutex> hlk(sd.harvestMutex);
            std::lock_guard<std::mutex> plk(sd.pipeMutex);
            for (StreamData::PipelineSlot &ps : sd.pipeSlots) {
                ps.instanceId = -1;
                ps.proofBuffer = nullptr;
                ps.pSetupCtx = nullptr;
                ps.pinnedProof = nullptr;
                ps.timer = nullptr;
            }
            sd.pipeCount = 0;
            sd.pipeHead = 0;
            sd.launchSeq = 0;
        }
        for (TimerGPU &t : sd.timers) t.clear();   // events of the dropped proofs
    }
    // Const slot cache: tags stay (a warm cache across jobs is the point). Hit/miss counts are per job.
    {
        std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
        for (size_t g = 0; g < d_buffers->constCache.size(); g++) {
            DeviceCommitBuffers::ConstSlotCache &cache = d_buffers->constCache[g];
            if (cache.armed() && cache.hits + cache.misses > 0) {
                zklog.info("const slot cache (gpu " + std::to_string(g) + "): " + std::to_string(cache.hits) + " hits / " +
                           std::to_string(cache.misses) + " misses");
            }
            cache.hits = 0;
            cache.misses = 0;
        }
    }
    // Phase B is per job; the streams above are fenced and their identities dropped already.
    d_buffers->phaseBClosing.store(false, std::memory_order_release);
    d_buffers->phaseBState.store(0, std::memory_order_release);

    // Clear a stranded first-GPU-buffer borrow: zisk's Phase-1 error paths skip release, so a cancel
    // can leave it set and then selectStream skips every first-GPU stream forever. Safe here because
    // reset() runs between jobs, so no legitimate borrow is live.
    d_buffers->firstGpuBufferBorrowed.store(0, std::memory_order_release);
}

static void slotConstCacheClear(int gpuId = -1);
static void slotAirPlansClear();

void free_device_buffers_gpu(void *d_buffers_)
{
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;

    wait_device_idle_before_teardown(d_buffers);
    slotConstCacheClear();
    slotAirPlansClear();

    if (d_buffers->streamsData != nullptr) {
        for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
            d_buffers->streamsData[i].free();
        }
        delete[] d_buffers->streamsData;
        d_buffers->streamsData = nullptr;
    }

    // Their device programs point into the late region.
    for (int i = 0; i < d_buffers->n_gpus; ++i) {
        mul_release_device(d_buffers->my_gpu_ids[i]);
        lateArenaUnbind(d_buffers->my_gpu_ids[i]);
    }

    for (int i = 0; i < d_buffers->n_gpus; ++i) {
        cudaSetDevice(d_buffers->my_gpu_ids[i]);
        
        // All other GPU pointers point into this single large block, so free it once via the base pointer.
        cudagraph::clearBudget((int)d_buffers->my_gpu_ids[i]);
        if (d_buffers->gpuMemoryBuffer != nullptr && d_buffers->gpuMemoryBuffer[i] != nullptr) {
            CHECKCUDAERR(cudaFree(d_buffers->gpuMemoryBuffer[i]));
        }
        if (i < (int)d_buffers->constCache.size()) {
            DeviceCommitBuffers::ConstSlotCache &cache = d_buffers->constCache[i];
            for (uint32_t s = 0; cache.eventsCreated && s < ConstSlotTable::MAX_SLOTS; s++) {
                if (cache.ready[s] != nullptr) CHECKCUDAERR(cudaEventDestroy(cache.ready[s]));
                if (cache.consumed[s] != nullptr) CHECKCUDAERR(cudaEventDestroy(cache.consumed[s]));
            }
            cache.eventsCreated = false;
            cache.t = ConstSlotTable();
        }

        // Free CPU pointer arrays
        if (d_buffers->d_aux_trace[i] != nullptr) {
            free(d_buffers->d_aux_trace[i]);
        }
        if (d_buffers->d_aux_traceAggregation[i] != nullptr) {
            free(d_buffers->d_aux_traceAggregation[i]);
        }
    }
    int prevDevice = 0;
    CHECKCUDAERR(cudaGetDevice(&prevDevice));
    if (d_buffers->prefetchArmed) {
        for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
            CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[g]));
            PrefetchZone &z = d_buffers->prefetchZones[g];
            for (uint32_t s = 0; s < DeviceCommitBuffers::PREFETCH_UNITS_MAX; s++) {
                if (z.ready[s] != nullptr) CHECKCUDAERR(cudaEventDestroy(z.ready[s]));
                if (z.drained[s] != nullptr) CHECKCUDAERR(cudaEventDestroy(z.drained[s]));
            }
            if (z.stream != nullptr) CHECKCUDAERR(cudaStreamDestroy(z.stream));
        }
        // The zones themselves are part of the unified buffers, already freed above.
        d_buffers->prefetchArmed = false;
    }
    delete[] d_buffers->prefetchZones;
    d_buffers->prefetchZones = nullptr;
    if (d_buffers->streamCommitStreams != nullptr) {
        // A slot stream belongs to its GPU's context: destroying it from another one is invalid.
        for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
            CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[g]));
            for (uint64_t j = 0; j < d_buffers->streamCommitSlots; j++)
                CHECKCUDAERR(cudaStreamDestroy(d_buffers->streamCommitStreams[g * d_buffers->streamCommitSlots + j]));
        }
        free(d_buffers->streamCommitStreams);
        d_buffers->streamCommitStreams = nullptr;
        if (d_buffers->streamCommitAuxValues != nullptr) {
            cudaFreeHost(d_buffers->streamCommitAuxValues);
            d_buffers->streamCommitAuxValues = nullptr;
        }
        if (d_buffers->streamCommitHost != nullptr) {
            cudaFreeHost(d_buffers->streamCommitHost);
            d_buffers->streamCommitHost = nullptr;
        }
        if (d_buffers->streamCommitUpperHost != nullptr) {
            cudaFreeHost(d_buffers->streamCommitUpperHost);
            d_buffers->streamCommitUpperHost = nullptr;
        }
        d_buffers->streamCommitSlots = 0;
    }
    delete[] d_buffers->streamCommitRegions;
    d_buffers->streamCommitRegions = nullptr;
    CHECKCUDAERR(cudaSetDevice(prevDevice));
    // Drop the process-global pause handle if it points at this instance.
    DeviceCommitBuffers *expected = d_buffers;
    gStreamCommitBuffers.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
    free(d_buffers->d_aux_trace);
    free(d_buffers->d_aux_traceAggregation);
    free(d_buffers->aux_trace_sizes);
    d_buffers->aux_trace_sizes = nullptr;
    free(d_buffers->d_constPols);
    free(d_buffers->d_constPolsAggregation);
    free(d_buffers->gpuMemoryBuffer);
    {
        // The const cache's pinned host copies: every aggregation set since the unified cache.
        std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
        for (auto &kv : d_buffers->hostConstPols) cudaFreeHost(kv.second.ptr);
        d_buffers->hostConstPols.clear();
    }
    for (auto &kv : d_buffers->hostBasicFixed) cudaFreeHost(kv.second);
    d_buffers->hostBasicFixed.clear();

    for (auto &outer_pair : d_buffers->air_instances) {
        for (auto &inner_pair : outer_pair.second) {
            for (AirInstanceInfo *ptr : inner_pair.second) {
                if (ptr != nullptr) {
                    delete ptr;
                }
            }
            inner_pair.second.clear();
        }
        outer_pair.second.clear();
    }
    d_buffers->air_instances.clear();

    if (d_buffers->gpus_g2l != nullptr) {
        free(d_buffers->gpus_g2l);
    }
    if (d_buffers->my_gpu_ids != nullptr) {
        free(d_buffers->my_gpu_ids);
    }
    
    delete d_buffers;
}


void load_device_setup_gpu(uint64_t airgroupId, uint64_t airId, char *proofType, void *pSetupCtx_, void *d_buffers_, void *verkeyRoot_, void *packed_info, uint64_t *execData, uint64_t execWords) {
    
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    Goldilocks::Element *verkeyRoot = (Goldilocks::Element *)verkeyRoot_;

    std::pair<uint64_t, uint64_t> key = {airgroupId, airId};

    PackedInfo *packedInfo = (PackedInfo *)packed_info;

    if (d_buffers->air_instances[key][proofType].empty()) {
        d_buffers->air_instances[key][proofType].resize(d_buffers->n_gpus, nullptr);
    }

    // Circom setups carry the hash gates' row bands past their exec map. Uploaded here, with
    // the setup, so a proof that finds an AirInstanceInfo finds its bands too.
    gate_bands::BandsView bandView;
    if (execData != nullptr) {
        bandView = gate_bands::band_section(execData, execWords);
        const std::string air = "air (" + std::to_string(airgroupId) + "," + std::to_string(airId) + ")";
        if (bandView.status == gate_bands::BandSection::Malformed) {
            zklog.error("load_device_setup: " + air + " has a gate-band section that does not describe "
                        "its exec buffer; the proving key is corrupt");
            exitProcess();
        }
        if (bandView.status == gate_bands::BandSection::UnsupportedExecFormat) {
            zklog.error("load_device_setup: " + air + ": " + exec_layout::refused_version(bandView.version));
            exitProcess();
        }
        if (bandView.status == gate_bands::BandSection::UnsupportedVersion) {
            zklog.error("load_device_setup: " + air + " has gate-band section format version " +
                        std::to_string(bandView.version) + ", but this build understands version " +
                        std::to_string(gate_bands::GATE_BAND_FORMAT_VERSION) +
                        "; the proving key and this build disagree on the exec format -- "
                        "regenerate the proving key with a matching setup");
            exitProcess();
        }
    }
    const uint64_t *hostBands = bandView.bands;
    const uint64_t nBands = bandView.n;
    // The exec map's width. Narrower than cm1 exactly when an expander owns the rest of the
    // columns, which is what lets the host hand over a compact trace.
    uint64_t execMapCols = 0;
    if (execData != nullptr) {
        const exec_layout::Header h = exec_layout::header(execData, execWords);
        if (h.valid) execMapCols = h.mapCols;
    }
    if (nBands > 0) {
        // Checked once here rather than per thread in the kernel.
        uint64_t nRows = 1ULL << setupCtx->starkInfo.starkStruct.nBits;
        uint64_t bad = gate_bands::first_bad_band(hostBands, nBands, nRows);
        if (bad != nBands) {
            zklog.error("load_device_setup: air (" + std::to_string(airgroupId) + "," + std::to_string(airId) +
                        ") band " + std::to_string(bad) + " is row " + std::to_string(hostBands[bad * 3]) +
                        " kind " + std::to_string(hostBands[bad * 3 + 1]) +
                        ", which this build cannot expand into a trace of " + std::to_string(nRows) + " rows");
            exitProcess();
        }
    }

    // A band list is one hash family: each back-end skips kinds it does not own, so a mixed list
    // would leave the other family's bands unwritten rather than failing. Decided once, at setup.
    const gate_bands::Family family = gate_bands::family_of_bands(hostBands, nBands);
    if (family == gate_bands::Family::Mixed) {
        zklog.error("load_device_setup: air (" + std::to_string(airgroupId) + "," + std::to_string(airId) +
                    ") has gate bands of two different hash families; no expander owns them all");
        exitProcess();
    }
    // LANES and the band width both have to have travelled for a BLAKE3 air: the kernel can recover
    // neither, and a wrong value silently writes the whole band into the wrong columns. Checked once,
    // at setup.
    if (family == gate_bands::Family::Blake3 && ((bandView.aux & 0xFFFFFFFFull) == 0 || (bandView.aux >> 32) == 0)) {
        zklog.error("load_device_setup: air (" + std::to_string(airgroupId) + "," + std::to_string(airId) +
                    ") has BLAKE3 gate bands but its exec file carries no LANES or no band width");
        exitProcess();
    }

    // Checked on the host copy, before upload to every GPU. PackedInfo::with_indexed asserts
    // the same Rust-side, but it is one optional constructor on a struct of public fields.
    if (packedInfo != nullptr && packedInfo->col_source != nullptr) {
        const uint64_t nCols = setupCtx->starkInfo.mapSectionsN.at("cm1");
        uint64_t bad_col = 0;
        const char *why = indexedDescriptorError(nCols, packedInfo->num_packed_words,
                                                 packedInfo->index_bits, packedInfo->lanes,
                                                 packedInfo->col_lane, &bad_col);
        if (why != nullptr) {
            zklog.error("load_device_setup: air (" + std::to_string(airgroupId) + "," +
                        std::to_string(airId) + ") has an invalid indexed descriptor: " + why +
                        " (lanes=" + std::to_string(packedInfo->lanes) + ", index_bits=" +
                        std::to_string(packedInfo->index_bits) + ", words_per_row=" +
                        std::to_string(packedInfo->num_packed_words) + ", col " +
                        std::to_string(bad_col) + ")");
            exitProcess();
        }
    }

    for(int i=0; i<d_buffers->n_gpus; ++i){
        cudaSetDevice(d_buffers->my_gpu_ids[i]);
        if (d_buffers->air_instances[key][proofType][i] != nullptr) {
            delete d_buffers->air_instances[key][proofType][i];
        }
        d_buffers->air_instances[key][proofType][i] = new AirInstanceInfo(airgroupId, airId, setupCtx, verkeyRoot, packedInfo);
        // The exec map's width, so the proof path knows the host trace's row stride. See
        // AirInstanceInfo::witness_map_cols.
        d_buffers->air_instances[key][proofType][i]->set_witness_map(execMapCols);
        if (nBands > 0) {
            uploadGateBandConstantsGPU((uint64_t)family);
            d_buffers->air_instances[key][proofType][i]->set_gate_bands(hostBands, nBands, bandView.aux, (uint64_t)family);
        }
    }
}

void load_device_const_pols_gpu(uint64_t airgroupId, uint64_t airId, uint64_t initial_offset, void *d_buffers_, char *constFilename, uint64_t constSize, char *proofType, bool onlyFirstGPU, bool alreadyLoaded) {
    if (constSize == 0) return;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    uint64_t sizeConstPols = constSize * sizeof(Goldilocks::Element);

    std::pair<uint64_t, uint64_t> key = {airgroupId, airId};

    uint64_t const_pols_offset = initial_offset;

    // Host mode keeps a basic set in one pinned blob per offset (shared by groups and restores) that
    // the readers use in place; otherwise it is copied to the device, once per slot.
    const bool basic = strcmp(proofType, "basic") == 0;
    const bool onHost = basic && d_buffers->basicFixedOnHost;
    Goldilocks::Element *constPols = nullptr;
    if (onHost) {
        Goldilocks::Element *&blob = d_buffers->hostBasicFixed[const_pols_offset];
        if (blob == nullptr) {
            CHECKCUDAERR(cudaMallocHost((void **)&blob, sizeConstPols));
            loadFileParallel(blob, constFilename, sizeConstPols);
        }
        constPols = blob;
    } else if (!alreadyLoaded) {
        constPols = new Goldilocks::Element[constSize];
        loadFileParallel(constPols, constFilename, sizeConstPols);
    }

    for (int i = 0; i < d_buffers->n_gpus; ++i) {
        if (onlyFirstGPU && i > 0) break;
        if (!onHost && !alreadyLoaded) {
            cudaSetDevice(d_buffers->my_gpu_ids[i]);
            gl64_t *d_constPols = basic ? d_buffers->d_constPols[i] : d_buffers->d_constPolsAggregation[i];
            CHECKCUDAERR(cudaMemcpy(d_constPols + const_pols_offset, constPols, sizeConstPols, cudaMemcpyHostToDevice));
        }
        AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][proofType][i];
        air_instance_info->const_pols_offset = const_pols_offset;
        if (onHost) air_instance_info->hostConstPols = constPols;
    }

    if (!onHost) delete[] constPols;
}

void debug_clobber_unified_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d = (DeviceCommitBuffers *)d_buffers_;
    CHECKCUDAERR(cudaSetDevice(d->my_gpu_ids[0]));
    CHECKCUDAERR(cudaDeviceSynchronize());
    CHECKCUDAERR(cudaMemset(d->gpuMemoryBuffer[0], 0xFF, d->unifiedBufferSize));
    CHECKCUDAERR(cudaDeviceSynchronize());
}

// Every stream's context on `gpuId` (-1: all GPUs).
static void invalidateStreamContexts(DeviceCommitBuffers *d, int gpuId) {
    for (uint64_t i = 0; i < d->n_total_streams; i++) {
        if (gpuId >= 0 && (int)d->streamsData[i].gpuId != gpuId) continue;
        std::lock_guard<std::mutex> lg(d->streamsData[i].mutex_stream_selection);
        d->streamsData[i].invalidateContext();
    }
    // The aux scratch may also have covered the slots' cached const expansions.
    slotConstCacheClear(gpuId);
}

void invalidate_stream_contexts_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return;
    invalidateStreamContexts((DeviceCommitBuffers *)d_buffers_, -1);
}

// After a snark carved GPU 0's buffer (basic fixed pols reloaded by the caller): the aggregation
// sets come back from their host copies, the late region and every cached const are refilled on next use.
void restore_after_carve_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d = (DeviceCommitBuffers *)d_buffers_;
    {
        std::lock_guard<std::mutex> lk(d->constCacheMutex);
        if (!d->constCache.empty() && d->constCache[0].armed()) d->constCache[0].t.forget();
    }
    lateArenaInvalidate((int)d->my_gpu_ids[0]);
    invalidateStreamContexts(d, (int)d->my_gpu_ids[0]);
}

// ---- Aggregation const slot cache (DeviceCommitBuffers::constCache) ----

// Carve the LRU slots (slot 0 = bigElems, then nLru-1 slots of normalElems) at the bottom of every
// GPU's aggregation const buffer, then pin_const_slot appends the pins. Init only: a restore drops
// GPU 0's tags instead (restore_after_carve). Returns the end offset.
uint64_t configure_const_slot_cache_gpu(void *d_buffers_, uint64_t bigElems, uint64_t normalElems, uint32_t nLru) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr) return 0;
    if (nLru == 0 || nLru > ConstSlotTable::MAX_SLOTS || normalElems > bigElems) {
        zklog.error("const slot cache: invalid layout (" + std::to_string(nLru) + " LRU slots, large " +
                    std::to_string(bigElems) + ", normal " + std::to_string(normalElems) + " elements)");
        exitProcess();
    }
    std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
    if (d_buffers->constCache.empty()) d_buffers->constCache.resize(d_buffers->n_gpus);
    for (int i = 0; i < d_buffers->n_gpus; i++) {
        DeviceCommitBuffers::ConstSlotCache &cache = d_buffers->constCache[i];
        cudaSetDevice(d_buffers->my_gpu_ids[i]);
        if (!cache.eventsCreated) {
            for (uint32_t s = 0; s < ConstSlotTable::MAX_SLOTS; s++) {
                CHECKCUDAERR(cudaEventCreateWithFlags(&cache.ready[s], cudaEventDisableTiming));
                CHECKCUDAERR(cudaEventCreateWithFlags(&cache.consumed[s], cudaEventDisableTiming));
            }
            cache.eventsCreated = true;
        }
        cache.t.layout(bigElems, normalElems, nLru);
    }
    zklog.info("Const slot cache: " + std::to_string(nLru) + " LRU slots (" +
               std::to_string((bigElems * sizeof(Goldilocks::Element)) >> 20) + " MB + " + std::to_string(nLru - 1) +
               " x " + std::to_string((normalElems * sizeof(Goldilocks::Element)) >> 20) + " MB)");
    return d_buffers->constCache[0].t.end();
}

// Append a pinned slot of `elems` for the set `key` on every GPU; returns the cache's new end offset.
uint64_t pin_const_slot_gpu(void *d_buffers_, int64_t key, uint64_t elems) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr) return 0;
    std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
    if (d_buffers->constCache.empty() || !d_buffers->constCache[0].armed()) {
        zklog.error("const slot cache: pin before configure");
        exitProcess();
    }
    for (DeviceCommitBuffers::ConstSlotCache &cache : d_buffers->constCache) {
        if (cache.t.pin(key, elems) < 0) {
            zklog.error("const slot cache: no room for another pinned slot (" + std::to_string(ConstSlotTable::MAX_SLOTS) +
                        " slots)");
            exitProcess();
        }
    }
    return d_buffers->constCache[0].t.end();
}

// Keep `constFilename`'s packed const pols in host pinned memory under `key` (the caller's set
// identity) and mark the air cached. Idempotent: a recurser swapped back keeps its copy and warm slot.
void load_host_const_pols_gpu(uint64_t airgroupId, uint64_t airId, char *proofType, int64_t key, char *constFilename,
                              uint64_t constSize, void *d_buffers_) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    std::pair<uint64_t, uint64_t> airKey = {airgroupId, airId};
    bool present;
    {
        std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
        present = d_buffers->hostConstPols.count(key) != 0;
    }
    // Pin and read outside the lock: launches on every GPU take it.
    if (!present) {
        DeviceCommitBuffers::HostConstPols host;
        host.elems = constSize;
        CHECKCUDAERR(cudaMallocHost((void **)&host.ptr, constSize * sizeof(Goldilocks::Element)));
        loadFileParallel(host.ptr, constFilename, constSize * sizeof(Goldilocks::Element));
        std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
        if (!d_buffers->hostConstPols.emplace(key, host).second) cudaFreeHost(host.ptr);
    }
    for (int i = 0; i < d_buffers->n_gpus; ++i) {
        AirInstanceInfo *air = d_buffers->air_instances[airKey][proofType][i];
        air->constCached = true;
        air->constKey = key;
        air->const_pols_offset = UINT64_MAX;
    }
}

// `air`'s packed const pols for a launch whose unpack runs after `stream`: the slot holding them,
// its pinned slot, or the least recently used LRU slot that fits with no pending reader after
// uploading them there (waits for one when every fitting slot has a reader whose unpack is not
// enqueued yet). The caller must releaseConstSlot once that unpack is enqueued. Returns the slot.
static int32_t acquireConstSlot(DeviceCommitBuffers *d_buffers, uint32_t gpuLocalId, AirInstanceInfo *air,
                                const char *proofType, cudaStream_t stream) {
    std::unique_lock<std::mutex> lk(d_buffers->constCacheMutex);
    DeviceCommitBuffers::ConstSlotCache &cache = d_buffers->constCache[gpuLocalId];
    ConstSlotTable &t = cache.t;
    const int64_t key = air->constKey;
    auto who = [&]() {
        return std::string(proofType) + " (" + std::to_string(air->airgroupId) + "," + std::to_string(air->airId) + ")";
    };
    auto host = d_buffers->hostConstPols.find(key);
    if (!cache.armed() || host == d_buffers->hostConstPols.end()) {
        zklog.error("const slot cache: no host copy for " + who());
        exitProcess();
    }
    const uint64_t need = host->second.elems;
    int32_t slot = t.find(key);
    if (slot < 0) slot = t.pinnedSlot(key);
    if (slot >= 0 && t.elems[slot] < need) {
        zklog.error("const slot cache: " + who() + " needs " + std::to_string(need) + " elements, its slot has " +
                    std::to_string(t.elems[slot]));
        exitProcess();
    }
    if (slot < 0 && !t.fitsAnyLru(need)) {
        zklog.error("const slot cache: " + who() + " needs " + std::to_string(need) + " elements, the largest slot has " +
                    std::to_string(t.elems[0]));
        exitProcess();
    }
    while (slot < 0) {
        slot = t.pickLru(need);
        if (slot >= 0) break;
        d_buffers->constCacheCv.wait(lk);
        slot = t.find(key);  // the tag may have landed while we waited
    }
    if (t.tag[slot] == key) {
        cache.hits++;
        // Another stream may still be uploading it.
        CHECKCUDAERR(cudaStreamWaitEvent(stream, cache.ready[slot], 0));
    } else {
        t.fill(slot, key, need);
        cache.misses++;
        // Its previous readers must have unpacked it before the overwrite.
        CHECKCUDAERR(cudaStreamWaitEvent(stream, cache.consumed[slot], 0));
        gl64_t *dst = d_buffers->d_constPolsAggregation[gpuLocalId] + t.offset[slot];
        CHECKCUDAERR(cudaMemcpyAsync(dst, host->second.ptr, need * sizeof(Goldilocks::Element), cudaMemcpyHostToDevice,
                                     stream));
        CHECKCUDAERR(cudaEventRecord(cache.ready[slot], stream));
    }
    t.lastUse[slot] = ++t.useClock;
    t.pending[slot]++;
    return slot;
}

static uint64_t constSlotOffset(DeviceCommitBuffers *d_buffers, uint32_t gpuLocalId, int32_t slot) {
    const ConstSlotTable &t = d_buffers->constCache[gpuLocalId].t;
    return t.offset[slot];
}

// The reader's unpack of `slot` is enqueued on `stream`: the slot may be recycled once it runs.
static void releaseConstSlot(DeviceCommitBuffers *d_buffers, uint32_t gpuLocalId, int32_t slot, cudaStream_t stream) {
    {
        std::lock_guard<std::mutex> lk(d_buffers->constCacheMutex);
        DeviceCommitBuffers::ConstSlotCache &cache = d_buffers->constCache[gpuLocalId];
        // Chained, so the event left by the last release covers every reader, in any order. A pinned
        // slot is only rewritten with its own bytes while nothing reads it: no chain to couple streams.
        if ((uint32_t)slot < cache.t.nLru) {
            CHECKCUDAERR(cudaStreamWaitEvent(stream, cache.consumed[slot], 0));
            CHECKCUDAERR(cudaEventRecord(cache.consumed[slot], stream));
        }
        cache.t.pending[slot]--;
    }
    d_buffers->constCacheCv.notify_all();
}

// Host mode reads the pinned blob in place (device-accessible under UVA); else the resident copy.
static inline gl64_t *basicConstPols(DeviceCommitBuffers *d, uint32_t gpu, AirInstanceInfo *air) {
    if (air->setupCtx != nullptr && !air->setupCtx->starkInfo.hasConstants()) return nullptr;
    return d->basicFixedOnHost ? (gl64_t *)air->hostConstPols : d->d_constPols[gpu] + air->const_pols_offset;
}
static inline bool constPolsResident(const AirInstanceInfo *air) {
    return constPolsResident(air->const_pols_offset, air->setupCtx == nullptr || air->setupCtx->starkInfo.hasConstants());
}
static inline gl64_t *basicCustomPols(DeviceCommitBuffers *d, uint32_t gpu, AirInstanceInfo *air) {
    return d->basicFixedOnHost ? (gl64_t *)air->hostCustomPols : d->d_constPols[gpu] + air->custom_pols_offset;
}

void set_basic_fixed_on_host_gpu(void *d_buffers_, bool onHost) {
    if (d_buffers_ != nullptr) ((DeviceCommitBuffers *)d_buffers_)->basicFixedOnHost = onHost;
}

// Rebuild the region from the packed blob on the stream's LOWEST-priority lane: unpack, then LDE +
// merkelize with the same calls that produced the root. No explicit H2D: the source is the resident
// blob, or in host mode the pinned one read in place. preserve_src keeps the small domain, which the
// expressions read. customFixedFork fences against the previous proof's reads of custom_fixed
// (conservatively: all prior work on `stream`); the caller waits customFixedDone before the first
// use, AFTER enqueuing the witness copies, or the overlap is lost.
static void rebuildCustomCommitsFixed(DeviceCommitBuffers *d_buffers, SetupCtx *setupCtx, AirInstanceInfo *air,
                                      uint32_t gpuLocalId, Goldilocks::Element *dst, StreamData &sd,
                                      TimerGPU &timer) {
    if (air == nullptr || air->customPolsPackedWords == 0) {
        zklog.error("rebuildCustomCommitsFixed: no resident packed custom commit for this air");
        exitProcess();
    }
    StarkInfo &si = setupCtx->starkInfo;
    uint64_t N = 1ull << si.starkStruct.nBits;
    uint64_t w = si.mapSectionsN[si.customCommits[0].name + "0"];

    // Custom commits are a basic-air section, so they only ever live in the basic const buffer.
    Goldilocks::Element *packed = (Goldilocks::Element *)basicCustomPols(d_buffers, gpuLocalId, air);

    CHECKCUDAERR(cudaEventRecord(sd.customFixedFork, sd.stream));
    CHECKCUDAERR(cudaStreamWaitEvent(sd.customStream, sd.customFixedFork, 0));

    unpack_fixed((uint64_t *)packed, (uint64_t *)(packed + 1), (uint64_t *)(packed + 1 + w),
                 (uint64_t *)dst, w, N, sd.customStream, timer);
    extendAndMerkelizeSection(w, si.starkStruct.nBits, si.starkStruct.nBitsExt,
                              si.starkStruct.merkleTreeArity,
                              si.getNumNodesMT(1ull << si.starkStruct.nBitsExt),
                              dst, dst + N * w, true, timer, sd.customStream);

    CHECKCUDAERR(cudaEventRecord(sd.customFixedDone, sd.customStream));
}

// Unpack + extend + merkelize the fixed pols on the stream's low-priority fixedStream, forked
// after the previous proof's work, so the rebuild overlaps this proof's witness upload instead of
// running inline. Every air with constants takes this path -- the const tree and the small-domain
// pols are distinct regions, so the LDE cannot destroy what stages 1 and 2 still read. The caller
// waits fixedPolsDone before genProof_gpu (stage 1 reads the small domain) and passes
// fixedTreePending so genProof_gpu skips both steps and waits fixedTreeDone only where Q first
// reads the extended pols.
static void prebuildFixedTree(SetupCtx *setupCtx, gl64_t *d_aux_trace, gl64_t *d_const_pols, gl64_t *d_const_tree,
                              StreamData &sd, TimerGPU &timer, DeviceCommitBuffers *d_buffers = nullptr,
                              uint32_t gpuLocalId = 0, int32_t constSlot = -1) {
    StarkInfo &si = setupCtx->starkInfo;
    uint64_t N = 1ull << si.starkStruct.nBits;
    Goldilocks::Element *packed = (Goldilocks::Element *)d_const_pols;
    Goldilocks::Element *unpacked = (Goldilocks::Element *)d_aux_trace + si.mapOffsets[std::make_pair("const", false)];
    CHECKCUDAERR(cudaEventRecord(sd.fixedTreeFork, sd.stream));
    CHECKCUDAERR(cudaStreamWaitEvent(sd.fixedStream, sd.fixedTreeFork, 0));
    unpack_fixed((uint64_t *)packed, (uint64_t *)(packed + 1), (uint64_t *)(packed + 1 + si.nConstants),
                 (uint64_t *)unpacked, si.nConstants, N, sd.fixedStream, timer);
    if (constSlot >= 0) releaseConstSlot(d_buffers, gpuLocalId, constSlot, sd.fixedStream);
    CHECKCUDAERR(cudaEventRecord(sd.fixedPolsDone, sd.fixedStream));
    extendAndMerkelizeFixed(*setupCtx, unpacked, (Goldilocks::Element *)d_const_tree, true, timer, sd.fixedStream);
    CHECKCUDAERR(cudaEventRecord(sd.fixedTreeDone, sd.fixedStream));
}

// Fill the slot reserved by reserve_custom_commit_slot. Once per air per GPU, from
// register_custom_commits: the blob then stays resident, so no proof ever DMAs a custom commit.
void upload_custom_commit_packed_gpu(uint64_t airgroupId, uint64_t airId, char *proofType, char *customFile, uint64_t wordsPerRow, void *pSetupCtx_, void *d_buffers_, bool onlyFirstGPU) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    StarkInfo &si = setupCtx->starkInfo;
    uint64_t N = 1ull << si.starkStruct.nBits;
    uint64_t w = si.mapSectionsN[si.customCommits[0].name + "0"];
    uint64_t words = 1 + w + N * wordsPerRow;

    std::pair<uint64_t, uint64_t> key = {airgroupId, airId};
    auto itK = d_buffers->air_instances.find(key);
    if (itK == d_buffers->air_instances.end()) return;
    auto itT = itK->second.find(std::string(proofType));
    if (itT == itK->second.end()) return;

    // Reserved-only: a path that reserved just GPU 0 leaves the others at offset 0, which is the const
    // pols' own slot. Every GPU's air shares GPU 0's reserve (the group's slot).
    AirInstanceInfo *first = itT->second.empty() ? nullptr : itT->second[0];
    if (first == nullptr || first->customPolsReservedWords == 0) return;
    if (words > first->customPolsReservedWords) {
        zklog.error("upload_custom_commit_packed: " + std::to_string(words) + " words exceeds the reserved " +
                    std::to_string(first->customPolsReservedWords));
        exitProcess();
    }

    // Header word + widths + rows: the blob keeps the file layout, so its own header describes it.
    // Host mode keeps it pinned for the readers to use in place, reloaded on every call (a
    // re-registration may name another file); otherwise a temporary new[] (no 256 MB zero-init).
    const bool onHost = d_buffers->basicFixedOnHost;
    std::unique_ptr<uint64_t[]> tmp;
    uint64_t *blob;
    if (onHost) {
        Goldilocks::Element *&pinned = d_buffers->hostBasicFixed[first->custom_pols_offset];
        if (pinned == nullptr) {
            // A caller thread with no device would open a context on GPU 0, maybe another rank's.
            CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[0]));
            CHECKCUDAERR(cudaMallocHost((void **)&pinned, first->customPolsReservedWords * sizeof(uint64_t)));
        } else {
            // Kernels read the blob in place: let every reader on every GPU finish before the reload.
            for (uint32_t g = 0; g < d_buffers->n_gpus; ++g) {
                CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[g]));
                CHECKCUDAERR(cudaDeviceSynchronize());
            }
        }
        blob = (uint64_t *)pinned;
    } else {
        tmp.reset(new uint64_t[words]);
        blob = tmp.get();
    }
    loadFileParallel(blob, std::string(customFile), words * sizeof(uint64_t), true, CUSTOM_COMMIT_ROOT_BYTES);

    for (int i = 0; i < d_buffers->n_gpus && i < (int)itT->second.size(); ++i) {
        if (onlyFirstGPU && i > 0) break;
        AirInstanceInfo *air = itT->second[i];
        if (air == nullptr || air->customPolsReservedWords == 0) continue;
        if (onHost) {
            air->hostCustomPols = (Goldilocks::Element *)blob;
        } else {
            cudaSetDevice(d_buffers->my_gpu_ids[i]);
            CHECKCUDAERR(cudaMemcpy(d_buffers->d_constPols[i] + air->custom_pols_offset, blob, words * sizeof(uint64_t),
                                    cudaMemcpyHostToDevice));
        }
        air->customPolsPackedWords = words;
    }
}

// Record the custom-commit slot this air was given in the const-pols buffer. Nothing is uploaded
// here: the commit's file path only arrives with register_custom_commits, later.
void reserve_custom_commit_slot_gpu(uint64_t airgroupId, uint64_t airId, char *proofType, uint64_t offset, uint64_t reservedWords, void *d_buffers_, bool onlyFirstGPU) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    std::pair<uint64_t, uint64_t> key = {airgroupId, airId};
    auto itK = d_buffers->air_instances.find(key);
    if (itK == d_buffers->air_instances.end()) return;
    auto itT = itK->second.find(std::string(proofType));
    if (itT == itK->second.end()) return;
    for (int i = 0; i < d_buffers->n_gpus && i < (int)itT->second.size(); ++i) {
        if (onlyFirstGPU && i > 0) break;
        AirInstanceInfo *air = itT->second[i];
        if (air == nullptr) continue;
        air->custom_pols_offset = offset;
        air->customPolsReservedWords = reservedWords;
    }
}

// Stage `trace` into the cursor slot on the copy stream and tag it for `instanceId`.
static bool isPhaseAAlias(DeviceCommitBuffers* d_buffers, const StreamData &sd);

// A const-cached set's reuse identity on a stream (StreamData::adoptFixedSlot's recurser key).
static std::string constCacheReuseId(const AirInstanceInfo *air) { return "cache:" + std::to_string(air->constKey); }

// The aux trace a launch on `streamId` works in: a recursive-class stream's buffer is its own
// (or, under phase B, a half of the basic stream's), a basic-class one's is its size class.
// Every proof kind resolves through this, so any kind may run on either class.
static gl64_t *auxTraceFor(DeviceCommitBuffers *d_buffers, uint32_t streamId) {
    const StreamData &sd = d_buffers->streamsData[streamId];
    const uint32_t gpuLocalId = d_buffers->gpus_g2l[sd.gpuId];
    return sd.recursive ? (gl64_t *)d_buffers->d_aux_traceAggregation[gpuLocalId][sd.localStreamId]
                        : (gl64_t *)d_buffers->d_aux_trace[gpuLocalId][sd.localStreamId];
}

// The largest trace the zone can take: PREFETCH_UNIT_SPAN consecutive units.
static inline uint64_t prefetchSpanBytes(const DeviceCommitBuffers *d) {
    return d->prefetchSlotStride * sizeof(gl64_t) * DeviceCommitBuffers::PREFETCH_UNIT_SPAN;
}

// Units a trace of `bytes` occupies.
static inline uint32_t prefetchUnitsFor(const DeviceCommitBuffers *d, uint64_t bytes) {
    const uint64_t unit = d->prefetchSlotStride * sizeof(gl64_t);
    return unit == 0 ? 0 : (uint32_t)((bytes + unit - 1) / unit);
}

// The zone of the GPU with device id `gpuId`.
static inline PrefetchZone &zoneOf(DeviceCommitBuffers *d, uint32_t gpuId) {
    return d->prefetchZones[d->gpus_g2l[gpuId]];
}

// The three below take a span HEAD and need the zone's mutex held.

// Retag every unit of the span -- the id for a staging, -2 while a reader holds it.
static inline void prefetchMarkSpanLocked(PrefetchZone &z, int head, int64_t value) {
    for (uint32_t k = 0; k < z.spanUnits[head]; k++) z.instanceId[head + k] = value;
}

// Order a future staging behind this span's read. Must precede the free, which clears the length.
static inline void prefetchRecordDrainedLocked(PrefetchZone &z, int head, cudaStream_t stream) {
    for (uint32_t k = 0; k < z.spanUnits[head]; k++)
        CHECKCUDAERR(cudaEventRecord(z.drained[head + k], stream));
}

static inline void prefetchFreeSpanLocked(PrefetchZone &z, int head) {
    for (uint32_t k = 0; k < z.spanUnits[head]; k++) z.instanceId[head + k] = -1;
    z.spanUnits[head] = 0;
    z.traceBytes[head] = 0;
}

// Head of the span holding `instanceId`, or -1. Frees by id land here too: a tail keeps
// traceBytes == 0, so only the head can match a sized lookup.
static inline int prefetchFindSpanLocked(const PrefetchZone &z, uint64_t instanceId) {
    for (uint32_t s = 0; s < z.nUnits; s++)
        if (z.instanceId[s] == (int64_t)instanceId) return (int)s;
    return -1;
}

static inline gl64_t *prefetchUnitBase(const DeviceCommitBuffers *d, const PrefetchZone &z, int head) {
    return z.base + (uint64_t)head * d->prefetchSlotStride;
}

// Host->device upload with one chunk in flight: the stream runs dry between chunks, handing the
// copy engine to other streams. The last chunk may still be in flight on return.
static void uploadOneChunkInFlight(void *dst, const void *src, uint64_t bytes, cudaStream_t stream) {
    const uint64_t chunk = DeviceCommitBuffers::HOST_UPLOAD_CHUNK_BYTES;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        CHECKCUDAERR(cudaMemcpyAsync((uint8_t *)dst + off, (const uint8_t *)src + off,
                                     std::min(chunk, bytes - off), cudaMemcpyHostToDevice, stream));
        if (off + chunk < bytes) CHECKCUDAERR(cudaStreamSynchronize(stream));
    }
}

// Caller MUST hold the zone's mutex. First run of `need` FREE units, or -1. Never evicts: several
// workers stage at once and a sibling's upload still has a consumer coming.
static int prefetchFindFreeRunLocked(const PrefetchZone &z, uint32_t need) {
    if (need == 0 || need > DeviceCommitBuffers::PREFETCH_UNIT_SPAN) return -1;
    for (uint32_t s = 0; s + need <= z.nUnits; s++) {
        uint32_t k = 0;
        while (k < need && z.instanceId[s + k] == -1) k++;
        if (k == need) return (int)s;
        s += k; // next viable start is past the unit that blocked this one
    }
    return -1;
}

// Caller MUST hold the zone's mutex and have its GPU current. Claims a run of consecutive free
// units, orders the copy behind each one's drain, records `ready` on the head. Returns the head.
static int stageWitnessSlotLocked(DeviceCommitBuffers *d_buffers, PrefetchZone &z, uint64_t instanceId,
                                  const void *trace, uint64_t total_size) {
    const uint32_t need = prefetchUnitsFor(d_buffers, total_size);
    const int slot = prefetchFindFreeRunLocked(z, need);
    if (slot < 0) return -1;
    uint8_t *slotBase = (uint8_t *)prefetchUnitBase(d_buffers, z, slot);
    // Never overwrite a unit the proof stream has not drained yet. Waiting on a
    // never-recorded event is a no-op, so the first staging passes through.
    for (uint32_t k = 0; k < need; k++)
        CHECKCUDAERR(cudaStreamWaitEvent(z.stream, z.drained[slot + k], 0));
    // Chunked so no single transfer monopolizes PCIe.
    const uint64_t blockBytes = 32ull << 20;
    for (uint64_t off = 0; off < total_size; off += blockBytes) {
        uint64_t len = std::min(blockBytes, total_size - off);
        CHECKCUDAERR(cudaMemcpyAsync(slotBase + off, (const uint8_t *)trace + off, len,
                                     cudaMemcpyHostToDevice, z.stream));
    }
    CHECKCUDAERR(cudaEventRecord(z.ready[slot], z.stream));
    for (uint32_t k = 0; k < need; k++) z.instanceId[slot + k] = (int64_t)instanceId;
    z.spanUnits[slot] = need;
    z.traceBytes[slot] = total_size;
    return slot;
}

// Stage a witness into a GPU's prefetch zone before its commit is scheduled, so its host buffer
// can be recycled once the copy lands. Blocks on the H2D only. The zone is the one with the most
// free units (ties rotate), so stagings spread over the GPUs. Returns the zone's GPU local index,
// or -1 when no zone has a free run (the commit then uploads for itself).
int64_t stage_witness_gpu(void *d_buffers_, uint64_t instanceId, void *trace, uint64_t total_size, bool hostSync) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr || !d_buffers->prefetchArmed || trace == nullptr) return -1;
    if (total_size > prefetchSpanBytes(d_buffers)) return -1;
    InFlightScope in_flight(d_buffers);
    // Claim under the lock, copy outside it, publish at the end. Until then the units read -3
    // (occupied, matching no instance) so no consumer finds a half-written staging.
    const uint32_t need = prefetchUnitsFor(d_buffers, total_size);
    static std::atomic<uint32_t> rotate{0};
    const uint32_t first = rotate.fetch_add(1, std::memory_order_relaxed);
    // Zones with a free run of `need` units first, then most free units (a hint: the claim below
    // re-checks under the lock): free units alone can point at a fragmented zone that fails.
    std::vector<std::pair<int, uint32_t>> order;
    for (uint32_t k = 0; k < d_buffers->n_gpus; k++) {
        const uint32_t g = (first + k) % d_buffers->n_gpus;
        int nFree = 0, run = 0, bestRun = 0;
        PrefetchZone &zr = d_buffers->prefetchZones[g];
        std::lock_guard<std::mutex> lk(zr.mutex);   // instanceId is written under it, not atomically
        for (uint32_t u = 0; u < zr.nUnits; u++) {
            const bool isFree = zr.instanceId[u] == -1;
            nFree += isFree;
            run = isFree ? run + 1 : 0;
            bestRun = std::max(bestRun, run);
        }
        const int fits = bestRun >= (int)need ? 1 : 0;
        order.push_back({-(fits * (int)DeviceCommitBuffers::PREFETCH_UNITS_MAX + nFree), g});
    }
    std::stable_sort(order.begin(), order.end(),
                     [](const auto &x, const auto &y) { return x.first < y.first; });
    int slot = -1;
    uint32_t gl = 0;
    // A library entry: restore the caller's device, but only one of ours -- a thread that never set
    // one reads device 0, and setting it would create a context on another rank's GPU.
    int prevDevice = 0;
    CHECKCUDAERR(cudaGetDevice(&prevDevice));
    bool prevOwned = false;
    for (uint32_t k = 0; k < d_buffers->n_gpus; k++) prevOwned |= (int)d_buffers->my_gpu_ids[k] == prevDevice;
    struct RestoreDevice { int d; bool on; ~RestoreDevice() { if (on) cudaSetDevice(d); } } restoreDevice{prevDevice, prevOwned};
    for (const auto &o : order) {
        PrefetchZone &z = d_buffers->prefetchZones[o.second];
        std::lock_guard<std::mutex> lk(z.mutex);
        slot = prefetchFindFreeRunLocked(z, need);
        if (slot < 0) continue;
        gl = o.second;
        CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[gl]));
        for (uint32_t k = 0; k < need; k++) {
            CHECKCUDAERR(cudaStreamWaitEvent(z.stream, z.drained[slot + k], 0));
            z.instanceId[slot + k] = -3;
        }
        z.spanUnits[slot] = need;
        z.traceBytes[slot] = total_size;
        break;
    }
    if (slot < 0) return -1;
    PrefetchZone &z = d_buffers->prefetchZones[gl];
    uint8_t *dst = (uint8_t *)prefetchUnitBase(d_buffers, z, slot);
    {
        std::lock_guard<std::mutex> lk(z.copyMutex);
        uploadOneChunkInFlight(dst, trace, total_size, z.stream);
    }
    // With hostSync the caller releases the host buffer on return, so wait for the H2D -- while the
    // units still read -3: nothing can be consumed, freed or re-staged over them, so `ready` is still
    // this upload's. Publishing later costs nothing: the commit is dispatched only after this returns.
    // Without it the consumer waits on `ready` on the device and the caller keeps the buffer.
    {
        std::lock_guard<std::mutex> lk(z.mutex);
        CHECKCUDAERR(cudaEventRecord(z.ready[slot], z.stream));
        if (!hostSync)
            for (uint32_t k = 0; k < need; k++) z.instanceId[slot + k] = (int64_t)instanceId;
    }
    if (hostSync) {
        CHECKCUDAERR(cudaEventSynchronize(z.ready[slot]));
        std::lock_guard<std::mutex> lk(z.mutex);
        for (uint32_t k = 0; k < need; k++) z.instanceId[slot + k] = (int64_t)instanceId;
    }
    return gl;
}

// Hand back a staging no commit will consume (the commit may already have run with its own copy).
// No drain event needed: nothing read it, and the next staging over these units is queued on the
// same zone stream, so it runs after this one's H2D even when that was asynchronous.
void release_staged_witness_gpu(void *d_buffers_, uint64_t instanceId) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr || !d_buffers->prefetchArmed) return;
    for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
        PrefetchZone &z = d_buffers->prefetchZones[g];
        std::lock_guard<std::mutex> lk(z.mutex);
        int head = prefetchFindSpanLocked(z, instanceId);
        if (head >= 0) { prefetchFreeSpanLocked(z, head); return; }
    }
}

/// Produce this air's cm1 with a registered GPU kernel instead of uploading a host trace.
/// `params->trace` holds the kernel's INPUTS (`witnessOps` x `bytesPerOp`), staged in the tail
/// of [staging_base, staging_base + staging_words), a part of the aux trace nothing reads before the fill (cm1ext when
/// proving, cm2 onwards when verifying). Preconditions are fatal: a kernel air has no host trace,
/// so falling back to an upload would silently prove garbage.
/// Returns false only when the air has no kernel (the caller uploads).
static bool gpuWitnessFillTrace(DeviceCommitBuffers *d_buffers, StepsParams *params,
                                uint64_t airgroupId, uint64_t airId, uint64_t instanceId,
                                bool is_packed, uint64_t *dst, uint64_t dst_bytes,
                                gl64_t *staging_base, uint64_t staging_words, int gpuId,
                                uint64_t streamId, cudaStream_t stream) {
    GpuWitnessAirReg regCopy;
    if (!gpu_witness_for(d_buffers, airgroupId, airId, &regCopy)) return false;
    const GpuWitnessAirReg *reg = &regCopy;

    const std::string air = std::to_string(airgroupId) + ":" + std::to_string(airId);
    // A kernel emitting the other layout would decode into a silently wrong trace.
    const bool emits_packed = reg->emits == GPU_WITNESS_PACKED_CM1;
    if (emits_packed != is_packed) {
        zklog.error("gpu witness: air " + air + " is " + (is_packed ? "packed" : "unpacked") +
                    " but its kernel emits " + (emits_packed ? "packed" : "unpacked"));
        exitProcess();
    }
    const uint64_t num_ops = params->witnessOps;
    if (num_ops == 0 || reg->bytesPerOp == 0) {
        zklog.error("gpu witness: air " + air + " staged " + std::to_string(num_ops) +
                    " ops of " + std::to_string(reg->bytesPerOp) + " bytes; nothing to run on");
        exitProcess();
    }
    const uint64_t input_bytes = num_ops * reg->bytesPerOp;

    // Private to this stream. Not the prefetch slots: their protocol assumes a single staging producer.
    const uint64_t input_words = (input_bytes + sizeof(gl64_t) - 1) / sizeof(gl64_t);
    if (input_words > staging_words) {
        zklog.error("gpu witness: air " + air + " needs " + std::to_string(input_bytes) +
                    " bytes of input staging but only " + std::to_string(staging_words * sizeof(gl64_t)) +
                    " bytes are free in its extended cm1 section");
        exitProcess();
    }
    void *d_ops = (void *)(staging_base + staging_words - input_words);
    if (params->trace == nullptr) {
        zklog.error("gpu witness: air " + air + " instance " + std::to_string(instanceId) +
                    " has a registered kernel but its host inputs are gone (trace is null): the "
                    "witness side staged or released this buffer as if it were a trace");
        exitProcess();
    }
    // Synchronous: the caller may recycle `params->trace` on return. On this stream, since the
    // prover streams are blocking and a plain cudaMemcpy would wait for all of them.
    CHECKCUDAERR(cudaMemcpyAsync(d_ops, params->trace, input_bytes, cudaMemcpyHostToDevice, stream));
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    // Zero first: a kernel writes only the rows its operations occupy, and the gap would
    // otherwise keep the previous instance's bytes, which the lookup scatter then decodes.
    CHECKCUDAERR(cudaMemsetAsync(dst, 0, dst_bytes, stream));

    const int rc = reg->fill((const void *)d_ops, num_ops, dst, gpuId, (void *)stream);
    if (rc != 0) {
        zklog.error("gpu witness: air " + air + " kernel returned " + std::to_string(rc));
        exitProcess();
    }
    return true;
}


uint64_t gen_proof_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void *params_, void *globalChallenge, uint64_t* proofBuffer, char *proofFile, void *d_buffers_, uint64_t streamId_, char *constPolsPath,  char *constTreePath, char *customCommitsFixedPath, bool selfContained, void *contributionRoot) {
    // Before any stream or device work: the self-contained seed absorbs the verkey root.
    if (selfContained && !((SetupCtx *)pSetupCtx_)->starkInfo.hasConstants()) {
        zklog.error("gen_proof_gpu: a self-contained GPU proof needs a verkey root, and air " + std::to_string(airgroupId) +
                    ":" + std::to_string(airId) + " has no fixed columns");
        exitProcess();
    }

    auto key = std::make_pair(airgroupId, airId);
    std::string proofType = "basic";

    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    // Count this thread as inside device work so a concurrent teardown waits for it before freeing.
    InFlightScope in_flight(d_buffers);
    uint32_t streamId;
    if (streamId_ == UINT64_MAX) {
        // No reservation supplied (one-off / non-scheduler caller): select internally.
        streamId = selectStream(d_buffers, airgroupId, airId, proofType, false, false);
        if (streamId == UINT32_MAX) return UINT64_MAX;
    } else {
        // The scheduler already reserved this stream (status=1).
        streamId = (uint32_t)streamId_;
    }
    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];
    cudaSetDevice(gpuId);

    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    StepsParams *params = (StepsParams *)params_;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();

    gl64_t *d_aux_trace = auxTraceFor(d_buffers, streamId);

    uint64_t N = (1 << setupCtx->starkInfo.starkStruct.nBits);
    uint64_t nCols = setupCtx->starkInfo.mapSectionsN["cm1"];
    uint64_t sizeTrace = N * (setupCtx->starkInfo.mapSectionsN["cm1"]) * sizeof(Goldilocks::Element);
    AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][proofType][gpuLocalId];

    // The ring exists on basic-class streams only: a basic on a phase-B half (recursive class)
    // takes the legacy path -- proofBuffer set, collected at the next reservation.
    const bool pipeline = d_buffers->pipelineMode && !d_buffers->streamsData[streamId].recursive;

    // Read the prior context before overwriting it below. Fixed columns are keyed by slot,
    // so an air sharing them with the stream's previous air reuses them; custom_fixed is
    // per-air.
    StreamData &sd = d_buffers->streamsData[streamId];
    bool reuse_custom_fixed = sd.airgroupId == airgroupId && sd.airId == airId && sd.proofType == string("basic");
    const bool hasConstants = setupCtx->starkInfo.hasConstants();
    bool reuse_constants = sd.claimBasicFixedSlot(hasConstants, air_instance_info->const_pols_offset,
                                                  setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)]);
    bool reuse_const_tree = reuse_constants && sd.constTreeResident;

    sd.pSetupCtx = pSetupCtx_;
    // Pipeline: completion metadata lives in the ring (per proof); leaving
    // proofBuffer set would make a stray collectStreamResult read stale fields.
    sd.proofBuffer = pipeline ? nullptr : proofBuffer;
    sd.proofFile = string(proofFile);
    sd.airgroupId = airgroupId;
    sd.airId = airId;
    sd.instanceId = instanceId;
    sd.proofType = "basic";

    uint64_t offsetStage1 = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", false)];
    uint64_t offsetStage1Extended = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", true)];
    uint64_t offsetPublicInputs = setupCtx->starkInfo.mapOffsets[std::make_pair("publics", false)];

    gl64_t *d_const_pols = basicConstPols(d_buffers, gpuLocalId, air_instance_info);
    // find(), not operator[]: operator[] would silently insert offset 0 for a starkinfo with no
    // aux tree slot -- the tree would then be written over the aux BASE.
    auto itConstTree = setupCtx->starkInfo.mapOffsets.find(std::make_pair("const", true));
    if (itConstTree == setupCtx->starkInfo.mapOffsets.end()) {
        zklog.error("air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                    " has no aux const-tree slot");
        exitProcess();
    }
    gl64_t *d_const_tree = hasConstants ? d_aux_trace + itConstTree->second : nullptr;

    // No proof reads the consttree file: every GPU air with constants rebuilds its tree on
    // device (calculateFixedExtended). Reaching here without that flag means the tree slot
    // would stay uninitialised, which used to be masked by a silent file upload.
    if (hasConstants && !setupCtx->starkInfo.calculateFixedExtended) {
        zklog.error("air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                    " has no on-device const-tree rebuild (calculateFixedExtended is false)"
                    " -- nothing would initialise (\"const\", true)");
        exitProcess();
    }
    if (hasConstants) sd.constTreeResident = true;

    // Fixed pols rebuild on the lane, overlapping the witness upload below.
    bool fixedPrebuilt = false;
    if (hasConstants && !reuse_const_tree && setupCtx->starkInfo.calculateFixedExtended) {
        prebuildFixedTree(setupCtx, d_aux_trace, d_const_pols, d_const_tree, sd, timer);
        fixedPrebuilt = true;
    }

    bool customFixedRebuilt = false;
    if (setupCtx->starkInfo.mapTotalNCustomCommitsFixed > 0) {
        if (!reuse_custom_fixed) {
            Goldilocks::Element *pCustomCommitsFixed = (Goldilocks::Element *)d_aux_trace + setupCtx->starkInfo.mapOffsets[std::make_pair("custom_fixed", false)];
            rebuildCustomCommitsFixed(d_buffers, setupCtx, air_instance_info, gpuLocalId, pCustomCommitsFixed, sd, timer);
            customFixedRebuilt = true;
        }
    }

    uint64_t total_size = (d_buffers->packedTrace && air_instance_info->is_packed) ? air_instance_info->num_packed_words * N * sizeof(Goldilocks::Element) : N * nCols * sizeof(Goldilocks::Element);
    if (!setupCtx->starkInfo.inplaceStageCommit) {
        zklog.error("gen_proof_gpu: basic GPU setups must use the in-place stage commit layout");
        exitProcess();
    }
    // The raw trace lands in cm1ext's upper half.
    uint64_t *dst = (uint64_t *)(d_aux_trace + setupCtx->starkInfo.getTraceLandingOffset());
    // Device-owned table: re-derive cm1 from the live accumulator (reset per proof, not per phase).
    // Must match the slot commit (commit_witness_streaming_gpu), or the contribution root will not match.
    const bool mulExported = !air_instance_info->is_packed &&
                             mul_export_to_trace(mulAirKey(airgroupId, airId), (int)sd.gpuId, dst, N, nCols, stream);
    // A virtual table is never also a caller's kernel air, so the order is free.
    const bool kernelFilled = !mulExported &&
                              gpuWitnessFillTrace(d_buffers, params, airgroupId, airId, instanceId,
                                                  air_instance_info->is_packed, dst, total_size,
                                                  // The small cm1, below the landing: written only by the unpack.
                                                  d_aux_trace + setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", true)], N * nCols,
                                                  (int)sd.gpuId, streamId, stream);
    // Stream that does the H2D: the proof stream, or the zone's copy stream.
    cudaStream_t gateStream = stream;
    if (mulExported || kernelFilled) {
        // nothing to upload
    } else
    // Not gated with the producer: the miss path stages on the copy stream rather than queueing
    // the H2D behind the previous proof's kernels. The caller releases every contributions
    // staging before the first proof, so none can be matched here.
    if (d_buffers->prefetchArmed) {
        PrefetchZone &z = zoneOf(d_buffers, sd.gpuId);
        {
            std::lock_guard<std::mutex> lk(z.mutex);
            // Find the slot holding this instance's staged witness.
            int slot = prefetchFindSpanLocked(z, instanceId);
            if (slot >= 0 && z.traceBytes[slot] != total_size) slot = -1;
            if (slot < 0 && params->trace != nullptr) {
                // Miss: nothing staged for this instance. Stage host -> slot here, asynchronously: the
                // caller waits on its trace gate.
                slot = stageWitnessSlotLocked(d_buffers, z, instanceId, params->trace, total_size);
            }
            // Hit or miss, the proof stream waits on the copy's event; no host sync here.
            if (slot >= 0) CHECKCUDAERR(cudaStreamWaitEvent(stream, z.ready[slot], 0));
            if (slot < 0 && params->trace == nullptr) {
                zklog.error("gen_proof: instance " + std::to_string(instanceId) +
                            " has no host trace and no staging in its GPU's prefetch zone");
                exitProcess();
            }
            if (slot < 0) {
                // Every slot busy: the legacy upload, same as no zone at all.
                copy_to_device_in_chunks(d_buffers, params->trace, dst, total_size, streamId, timer);
            } else {
                // Land the staged trace into cm1ext with one D2D on the proof stream, then mark
                // the span recyclable for the next staging.
                CHECKCUDAERR(cudaMemcpyAsync(dst, prefetchUnitBase(d_buffers, z, slot), total_size,
                                                cudaMemcpyDeviceToDevice, stream));
                prefetchRecordDrainedLocked(z, slot, stream);
                prefetchFreeSpanLocked(z, slot);
                gateStream = z.stream;
            }
        }
    } else {
        copy_to_device_in_chunks(d_buffers, params->trace, dst, total_size, streamId, timer);
    }
    armTraceGate(sd, instanceId, gateStream);  // outside z.mutex: it may block
    
    size_t totalCopySize = 0;
    totalCopySize += setupCtx->starkInfo.nPublics;
    totalCopySize += setupCtx->starkInfo.proofValuesSize;
    totalCopySize += setupCtx->starkInfo.airgroupValuesSize;
    totalCopySize += setupCtx->starkInfo.airValuesSize;
    totalCopySize += FIELD_EXTENSION;

    // Stage into the per-stream pinned region for an async copy (no stream sync);
    // reuse gated by end_event on stream reselect. Runtime check survives NDEBUG.
    if (totalCopySize > PINNED_AUX_VALUES_MAX) {
        zklog.error("gen_proof_gpu: aux_values size " + std::to_string(totalCopySize) +
                    " exceeds PINNED_AUX_VALUES_MAX " + std::to_string(PINNED_AUX_VALUES_MAX));
        exitProcess();
    }
    // Parity slot: proof N+1's CPU staging must not overwrite the region proof N's
    // still-pending async H2D reads (launchSeq increments at ring push, below). Every ring launch
    // must follow the parity: forcing one to slot 0 puts it on the same half as the next proof
    // whenever launchSeq is odd, and that proof's D2H then overwrites its proof bytes before the
    // harvester reads them -- a valid proof of another instance delivered under this one's id
    // (recursive1 VerifyEvaluations failure, ~1 job in 100 when this was last got wrong).
    const uint32_t pinnedSlot = pipeline ? (uint32_t)(d_buffers->streamsData[streamId].launchSeq & 1) : 0;
    Goldilocks::Element *aux_values = d_buffers->streamsData[streamId].pinned_aux_values
        + (uint64_t)pinnedSlot * PINNED_AUX_VALUES_MAX;
    uint64_t offset = 0;
    memcpy(aux_values + offset, params->publicInputs, setupCtx->starkInfo.nPublics * sizeof(Goldilocks::Element));
    offset += setupCtx->starkInfo.nPublics;
    if (setupCtx->starkInfo.proofValuesSize > 0) {
        memcpy(aux_values + offset, params->proofValues, setupCtx->starkInfo.proofValuesSize * sizeof(Goldilocks::Element));
        offset += setupCtx->starkInfo.proofValuesSize;
    }
    if (setupCtx->starkInfo.airgroupValuesSize > 0) {
        memcpy(aux_values + offset, params->airgroupValues, setupCtx->starkInfo.airgroupValuesSize * sizeof(Goldilocks::Element));
        offset += setupCtx->starkInfo.airgroupValuesSize;
    }
    if (setupCtx->starkInfo.airValuesSize > 0) {
        memcpy(aux_values + offset, params->airValues, setupCtx->starkInfo.airValuesSize * sizeof(Goldilocks::Element));
        offset += setupCtx->starkInfo.airValuesSize;
    }
    memcpy(aux_values + offset, (Goldilocks::Element *)globalChallenge, FIELD_EXTENSION * sizeof(Goldilocks::Element));

    CHECKCUDAERR(cudaMemcpyAsync((uint8_t*)(d_aux_trace + offsetPublicInputs), aux_values, totalCopySize * sizeof(Goldilocks::Element), cudaMemcpyHostToDevice, stream));


    proofman_sumcheck_set_context(instanceId, airgroupId, airId);
    // The tree-aware flag, not the slot one: genProof_gpu's reuse also gates the
    // calculateFixedExtended merkelize, and a slot claimed by commit_witness has pols but no
    // tree. Costs a redundant unpack in exactly that case.
    if (customFixedRebuilt) CHECKCUDAERR(cudaStreamWaitEvent(stream, sd.customFixedDone, 0));
    if (fixedPrebuilt) CHECKCUDAERR(cudaStreamWaitEvent(stream, sd.fixedPolsDone, 0));
    // Take the slot commit's upper tree only if air and root match (ids repeat across jobs); erase it
    // either way.
    Cm1UpperTree cm1Upper;
    bool haveCm1Upper = false;
    if (contributionRoot != nullptr && !selfContained) {
        std::lock_guard<std::mutex> lk(d_buffers->cm1UpperMutex);
        auto it = d_buffers->cm1Upper.find(instanceId);
        if (it != d_buffers->cm1Upper.end()) {
            haveCm1Upper = it->second.airgroupId == airgroupId && it->second.airId == airId &&
                           memcmp(it->second.root, contributionRoot, sizeof(it->second.root)) == 0;
            if (haveCm1Upper) cm1Upper = std::move(it->second);
            d_buffers->cm1Upper.erase(it);
        }
    }
    genProof_gpu(*setupCtx, d_aux_trace, d_const_pols, d_const_tree, streamId, instanceId, d_buffers, air_instance_info, timer, stream, selfContained, reuse_const_tree || fixedPrebuilt, fixedPrebuilt, haveCm1Upper ? &cm1Upper : nullptr);
    if (pipeline) {
        // Snapshot the completion into the ring (the per-stream sd fields will be
        // overwritten by the next launch); the harvester writeProofs + fires the callback.
        std::lock_guard<std::mutex> plk(sd.pipeMutex);
        StreamData::PipelineSlot &ps = sd.pipeSlots[(sd.pipeHead + sd.pipeCount) % 2];
        ps.instanceId = (int64_t)instanceId;
        ps.airgroupId = airgroupId;
        ps.airId = airId;
        ps.pSetupCtx = pSetupCtx_;
        ps.proofBuffer = proofBuffer;
        ps.proofFile = string(proofFile);
        ps.proofType = "basic";
        ps.pinnedProof = sd.pinned_buffer_proof + (uint64_t)pinnedSlot * sd.maxProofSize;
        ps.timer = &sd.curTimer();
        CHECKCUDAERR(cudaEventRecord(ps.done, stream));
        sd.pipeCount++;
        sd.launchSeq++;
    }
    cudaEventRecord(sd.end_event, stream);
    sd.status = 2;
    return streamId;
}

uint64_t initialize_instance_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void* params_, void *d_buffers_, char *customCommitsFixedPath) {
    auto key = std::make_pair(airgroupId, airId);
    std::string proofType = "basic";

    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    uint32_t streamId = selectStream(d_buffers, airgroupId, airId, proofType, false);
    if (streamId == UINT32_MAX) return UINT64_MAX;
    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];
    cudaSetDevice(gpuId);

    AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][string(proofType)][gpuLocalId];

    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    StepsParams *params = (StepsParams *)params_;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();

    gl64_t *d_aux_trace = auxTraceFor(d_buffers, streamId);

    uint64_t N = (1 << setupCtx->starkInfo.starkStruct.nBits);
    uint64_t nCols = setupCtx->starkInfo.mapSectionsN["cm1"];
    uint64_t sizeTrace = N * (setupCtx->starkInfo.mapSectionsN["cm1"]) * sizeof(Goldilocks::Element);
   
    // Same split as gen_proof_gpu. This path never loads the tree, so it must not claim
    // constTreeResident; adoptFixedSlot clears it on a slot change and leaves it otherwise.
    StreamData &sd = d_buffers->streamsData[streamId];
    bool reuse_custom_fixed = sd.airgroupId == airgroupId && sd.airId == airId && sd.proofType == string("basic");
    const bool hasConstants = setupCtx->starkInfo.hasConstants();
    bool reuse_constants = sd.claimBasicFixedSlot(hasConstants, air_instance_info->const_pols_offset,
                                                  setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)]);

    sd.pSetupCtx = pSetupCtx_;
    sd.airgroupId = airgroupId;
    sd.airId = airId;
    sd.proofType = "basic";
    sd.instanceId = instanceId;

    proofman_sumcheck_set_context(instanceId, airgroupId, airId);

    uint64_t offsetStage1 = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", false)];
    uint64_t offsetPublicInputs = setupCtx->starkInfo.mapOffsets[std::make_pair("publics", false)];

    // Rebuild now, wait at the end of the function: whatever consumes this instance next runs on
    // the same stream, so the wait there orders it.
    bool customFixedRebuilt = false;
    if (setupCtx->starkInfo.mapTotalNCustomCommitsFixed > 0) {
        if (!reuse_custom_fixed) {
            Goldilocks::Element *pCustomCommitsFixed = (Goldilocks::Element *)d_aux_trace + setupCtx->starkInfo.mapOffsets[std::make_pair("custom_fixed", false)];
            rebuildCustomCommitsFixed(d_buffers, setupCtx, air_instance_info, gpuLocalId, pCustomCommitsFixed, sd, timer);
            customFixedRebuilt = true;
        }
    }

    uint64_t total_size = (d_buffers->packedTrace && air_instance_info->is_packed) ? air_instance_info->num_packed_words * N * sizeof(Goldilocks::Element) : N * nCols * sizeof(Goldilocks::Element);
    uint64_t *dst = (uint64_t *)(d_aux_trace + offsetStage1 + N * nCols);
    // The verify-constraints / stats path needs both device producers too: without them those
    // airs are all-zero, which only the global lookup balance rejects.
    const bool mulExported = !air_instance_info->is_packed &&
                             mul_export_to_trace(mulAirKey(airgroupId, airId), (int)gpuId, dst, N, nCols, stream);
    // The verify layout has no extended section: stage the kernel's inputs past the raw trace, in the
    // rest of this air's aux trace (cm2 onwards), which nothing reads before stage 2. Bounded by
    // mapTotalN, so it never reaches the next stream.
    const uint64_t stagingStart = offsetStage1 + N * nCols + total_size / sizeof(gl64_t);
    const uint64_t stagingEnd = setupCtx->starkInfo.mapTotalN;
    const bool kernelFilled = !mulExported &&
                              gpuWitnessFillTrace(d_buffers, params, airgroupId, airId, instanceId,
                                                  air_instance_info->is_packed, dst, total_size,
                                                  d_aux_trace + stagingStart,
                                                  stagingEnd > stagingStart ? stagingEnd - stagingStart : 0,
                                                  (int)gpuId, streamId, stream);
    if (!mulExported && !kernelFilled) {
        copy_to_device_in_chunks(d_buffers, params->trace, dst, total_size, streamId, timer);
    }
    armTraceGate(d_buffers->streamsData[streamId], instanceId, stream);
    PROOFMAN_SUMCHECK("proof_before_unpack", dst, total_size / sizeof(uint64_t), stream);

    size_t totalCopySize = 0;
    totalCopySize += setupCtx->starkInfo.nPublics;
    totalCopySize += setupCtx->starkInfo.proofValuesSize;
    totalCopySize += setupCtx->starkInfo.airgroupValuesSize;
    totalCopySize += setupCtx->starkInfo.airValuesSize;
    totalCopySize += 2 * FIELD_EXTENSION;

    // Stage into the per-stream pinned region for an async copy (no stream sync);
    // reuse gated by end_event on stream reselect. Runtime check survives NDEBUG.
    if (totalCopySize > PINNED_AUX_VALUES_MAX) {
        zklog.error("initialize_instance_gpu: aux_values size " + std::to_string(totalCopySize) +
                    " exceeds PINNED_AUX_VALUES_MAX " + std::to_string(PINNED_AUX_VALUES_MAX));
        exitProcess();
    }
    Goldilocks::Element *aux_values = d_buffers->streamsData[streamId].pinned_aux_values;
    uint64_t offset = 0;
    memcpy(aux_values + offset, params->publicInputs, setupCtx->starkInfo.nPublics * sizeof(Goldilocks::Element));
    offset += setupCtx->starkInfo.nPublics;
    if (setupCtx->starkInfo.proofValuesSize > 0) {
        memcpy(aux_values + offset, params->proofValues, setupCtx->starkInfo.proofValuesSize * sizeof(Goldilocks::Element));
        offset += setupCtx->starkInfo.proofValuesSize;
    }
    if (setupCtx->starkInfo.airgroupValuesSize > 0) {
        memcpy(aux_values + offset, params->airgroupValues, setupCtx->starkInfo.airgroupValuesSize * sizeof(Goldilocks::Element));
        offset += setupCtx->starkInfo.airgroupValuesSize;
    }
    if (setupCtx->starkInfo.airValuesSize > 0) {
        memcpy(aux_values + offset, params->airValues, setupCtx->starkInfo.airValuesSize * sizeof(Goldilocks::Element));
        offset += setupCtx->starkInfo.airValuesSize;
    }
    memcpy(aux_values + offset, (Goldilocks::Element *)params->challenges, 2 * FIELD_EXTENSION * sizeof(Goldilocks::Element));

    CHECKCUDAERR(cudaMemcpyAsync((uint8_t*)(d_aux_trace + offsetPublicInputs), aux_values, totalCopySize * sizeof(Goldilocks::Element), cudaMemcpyHostToDevice, stream));
    
    gl64_t *d_const_pols = basicConstPols(d_buffers, gpuLocalId, air_instance_info);
    
    uint64_t offsetConstPols = setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)];
    Goldilocks::Element *d_const_pols_unpacked = (Goldilocks::Element *)d_aux_trace + offsetConstPols;
    if (hasConstants && !reuse_constants) {
        unpack_fixed((uint64_t*)d_const_pols, (uint64_t*)(d_const_pols + 1), (uint64_t*)(d_const_pols + 1 + setupCtx->starkInfo.nConstants), (uint64_t*)d_const_pols_unpacked, setupCtx->starkInfo.nConstants, N, stream, timer);
        CHECKCUDAERR(cudaGetLastError());
    }

    uint64_t offsetCm1 = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", false)];
    if (d_buffers->packedTrace && air_instance_info->is_packed) {
        unpack_trace(air_instance_info, (uint64_t*)(d_aux_trace + offsetCm1 + N * nCols), (uint64_t*)(d_aux_trace + offsetCm1), nCols, N, stream, timer);
    } else {
        fromRowMajorToColMajor(N, nCols, (gl64_t *)(d_aux_trace + offsetCm1 + N * nCols), (gl64_t*)(d_aux_trace + offsetCm1), resolveLayout(setupCtx->starkInfo.starkStruct.nBits, nCols), stream);
    }
    PROOFMAN_SUMCHECK("proof_after_unpack", d_aux_trace + offsetCm1, N * nCols, stream);

    if (customFixedRebuilt) CHECKCUDAERR(cudaStreamWaitEvent(stream, sd.customFixedDone, 0));

    return streamId;
}

void calculate_trace_instance_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, void *params_, void *d_buffers_, uint64_t streamId) {
    auto key = std::make_pair(airgroupId, airId);
    std::string proofType = "basic";

    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;

    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];
    cudaSetDevice(gpuId);

    AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][string(proofType)][gpuLocalId];

    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    StepsParams *params = (StepsParams *)params_;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();

    gl64_t *d_aux_trace = auxTraceFor(d_buffers, streamId);

    calculateTraceInstance(*setupCtx, d_aux_trace, streamId, d_buffers, air_instance_info, params->airgroupValues, airgroupId, airId, timer, stream);
}

void verify_constraints_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, void* params_, void* constraintsInfo, void *d_buffers_, uint64_t streamId) {

    auto key = std::make_pair(airgroupId, airId);
    std::string proofType = "basic";

    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;

    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];
    cudaSetDevice(gpuId);

    AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][string(proofType)][gpuLocalId];

    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();

    gl64_t *d_aux_trace = auxTraceFor(d_buffers, streamId);

    verifyConstraintsGPU(*setupCtx, d_aux_trace, streamId, d_buffers, air_instance_info, (ConstraintInfo *)constraintsInfo, timer, stream);
    cudaEventRecord(d_buffers->streamsData[streamId].end_event, stream);
    d_buffers->streamsData[streamId].status = 2;
}

void get_proof(DeviceCommitBuffers *d_buffers, uint64_t streamId) {
    SetupCtx *setupCtx = (SetupCtx*) d_buffers->streamsData[streamId].pSetupCtx;
    uint64_t airgroupId = d_buffers->streamsData[streamId].airgroupId;
    uint64_t airId = d_buffers->streamsData[streamId].airId;
    uint64_t instanceId = d_buffers->streamsData[streamId].instanceId;
    uint64_t * proofBuffer = d_buffers->streamsData[streamId].proofBuffer;
    string proofType = d_buffers->streamsData[streamId].proofType;
    string proofFile = d_buffers->streamsData[streamId].proofFile;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();

    closeStreamTimer(timer, instanceId, airgroupId, airId, true);

    writeProof(*setupCtx, d_buffers->streamsData[streamId].pinned_buffer_proof, proofBuffer, airgroupId, airId, instanceId, proofFile);

    if (proof_done_callback != nullptr) {
        proof_done_callback(instanceId, proofType.c_str());
    }
}

static void collectStreamResult(DeviceCommitBuffers *d_buffers, uint64_t streamId) {
    StreamData &sd = d_buffers->streamsData[streamId];
    if (sd.proofBuffer != nullptr) get_proof(d_buffers, streamId);
    // reset() leaves instanceId/proofType untouched: proofType drives stream-affinity reuse
    // in selectStream, so a finished stream keeps advertising the air it last ran.
    sd.reset(false);
}

// Requires the caller to hold streamsData[streamId].mutex_stream_selection.
// Deep pipeline: a busy basic stream is reservable while it holds fewer than 2
// in-flight proofs. pipeCount has its own lock.
static bool pipelineReservable(DeviceCommitBuffers *d_buffers, StreamData &sd) {
    if (!d_buffers->pipelineMode || sd.recursive) return false;
    if (sd.status.load(std::memory_order_relaxed) != 2) return false;
    std::lock_guard<std::mutex> plk(sd.pipeMutex);
    return sd.pipeCount < 2;
}

// Harvest fired pipeline ring entries on one stream: writeProof from the per-proof
// pinned slot + completion callback. Never touches sd.* proof fields (stale under
// pipelining) and never host-blocks unless `blocking`.
static void harvestPipelineStream(DeviceCommitBuffers *d_buffers, uint64_t streamId, bool blocking) {
    StreamData &sd = d_buffers->streamsData[streamId];
    // One harvester at a time: a non-blocking caller yields to whoever is already
    // draining (the entries WILL be collected); a blocking caller must wait for
    // the ring to be truly empty, so it takes the lock unconditionally.
    std::unique_lock<std::mutex> hlk(sd.harvestMutex, std::defer_lock);
    if (blocking) {
        hlk.lock();
    } else if (!hlk.try_lock()) {
        return;
    }
    for (;;) {
        StreamData::PipelineSlot *ps = nullptr;
        {
            std::lock_guard<std::mutex> plk(sd.pipeMutex);
            if (sd.pipeCount == 0) return;
            ps = &sd.pipeSlots[sd.pipeHead];
        }
        cudaSetDevice(sd.gpuId);
        if (blocking) {
            CHECKCUDAERR(cudaEventSynchronize(ps->done));
        } else if (cudaEventQuery(ps->done) != cudaSuccess) {
            return;
        }
        // Every event of this proof precedes `done` on the stream, so the syncs inside are immediate.
        closeStreamTimer(*ps->timer, (uint64_t)ps->instanceId, ps->airgroupId, ps->airId, true);
        SetupCtx *setupCtx = (SetupCtx *)ps->pSetupCtx;
        writeProof(*setupCtx, ps->pinnedProof, ps->proofBuffer, ps->airgroupId, ps->airId,
                   (uint64_t)ps->instanceId, ps->proofFile);
        if (proof_done_callback != nullptr) {
            proof_done_callback((uint64_t)ps->instanceId, ps->proofType.c_str());
        }
        {
            std::lock_guard<std::mutex> plk(sd.pipeMutex);
            sd.pipeHead = (sd.pipeHead + 1) % 2;
            sd.pipeCount--;
        }
    }
}

// Diagnostic for a wedged proofs phase (called from the settle-timeout path): every stream's
// status, ring occupancy and slot identities, and whether its last event has fired.
void dump_pipeline_state_gpu(void *d_buffers_) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr) return;
    fprintf(stderr, "[pipeline] mode=%d streams=%u phaseB=%d state=%u closing=%d\n", (int)d_buffers->pipelineMode,
            d_buffers->n_total_streams, (int)d_buffers->phaseBAliased, d_buffers->phaseBState.load(),
            (int)d_buffers->phaseBClosing.load());
    for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
        StreamData &sd = d_buffers->streamsData[i];
        cudaSetDevice(sd.gpuId);
        cudaError_t ev = cudaEventQuery(sd.end_event);
        uint32_t cnt, head;
        { std::lock_guard<std::mutex> plk(sd.pipeMutex); cnt = sd.pipeCount; head = sd.pipeHead; }
        fprintf(stderr, "[pipeline] stream %lu gpu %u recursive=%d status=%u end_event=%s inst=%ld type=%s ring count=%u head=%u\n",
                i, sd.gpuId, (int)sd.recursive, sd.status.load(), ev == cudaSuccess ? "done" : cudaGetErrorName(ev),
                (long)sd.instanceId, sd.proofType.c_str(), cnt, head);
        for (uint32_t k = 0; k < cnt; k++) {
            StreamData::PipelineSlot &ps = sd.pipeSlots[(head + k) % 2];
            cudaError_t d = ps.done ? cudaEventQuery(ps.done) : cudaErrorInvalidValue;
            fprintf(stderr, "[pipeline]    slot %u: inst=%ld air %lu:%lu type=%s done=%s\n", (head + k) % 2, (long)ps.instanceId,
                    ps.airgroupId, ps.airId, ps.proofType.c_str(), d == cudaSuccess ? "yes" : cudaGetErrorName(d));
        }
        cudaGetLastError();
    }
    fflush(stderr);
}

void harvest_pipeline_gpu(void *d_buffers_) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr || !d_buffers->pipelineMode) return;
    for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
        harvestPipelineStream(d_buffers, i, false);
    }
}

// Toggle deep pipelining (proofs phase only: the contributions phase relies on
// harvest-on-reserve for commit roots, so it must stay off there).
void set_pipeline_mode_gpu(void *d_buffers_, bool enable) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr) return;
    d_buffers->pipelineMode = enable;
}

// Phase B registration, before gen_device_streams: the two recursive streams alias the basic
// stream's buffer (see DeviceCommitBuffers::phaseBAliased).
void configure_phase_b_gpu(void *d_buffers_) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr) return;
    d_buffers->phaseBAliased = true;
}

// Phase-B transitions. 0: job start, phase A. 1: every basic and compressor completed -- close
// the basic stream to new reservations; the aliases open once it has drained (tryOpenPhaseB).
// 2: recursion complete -- hand the basic stream back for VadcopFinal. Whenever the aliases may
// have run (leaving 1, or a pending request), fence them and drop the basic stream's const
// identity: the aliases overwrote its buffer. A cluster worker never runs VadcopFinal, so the
// job-start reset to 0 is what closes its phase B. Returns 0, or -1 when phase B is not configured.
int64_t set_phase_b_gpu(void *d_buffers_, uint32_t state) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr || !d_buffers->phaseBAliased) return -1;
    if (state == 1) {
        d_buffers->phaseBClosing.store(true, std::memory_order_release);
        return 0;
    }
    const bool aliasesRan = d_buffers->phaseBState.load(std::memory_order_acquire) == 1 ||
                            d_buffers->phaseBClosing.load(std::memory_order_acquire);
    if (state == 2 || aliasesRan) {
        for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
            StreamData &sd = d_buffers->streamsData[i];
            cudaSetDevice(sd.gpuId);
            if (sd.recursive && !isPhaseAAlias(d_buffers, sd)) {
                CHECKCUDAERR(cudaStreamSynchronize(sd.stream));
            } else {
                // The basic stream and the phase-A alias: the halves overwrote their buffers.
                std::lock_guard<std::mutex> lk(sd.mutex_stream_selection);
                sd.invalidateContext();
            }
        }
    }
    d_buffers->phaseBClosing.store(false, std::memory_order_release);
    d_buffers->phaseBState.store(state, std::memory_order_release);
    return 0;
}

void get_stream_proofs_gpu(void *d_buffers_){
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
        d_buffers->streamsData[i].mutex_stream_selection.lock();
        uint32_t status = d_buffers->streamsData[i].status;
        if (status != 2) {
            if (status == 1) {
                zklog.warning("get_stream_proofs: skipping stream " + std::to_string(i) +
                              " still being enqueued (instanceId " +
                              std::to_string(d_buffers->streamsData[i].instanceId) + ")");
            }
            d_buffers->streamsData[i].mutex_stream_selection.unlock();
            continue;
        }
        cudaSetDevice(d_buffers->streamsData[i].gpuId);
        CHECKCUDAERR(cudaStreamSynchronize(d_buffers->streamsData[i].stream));
        if (d_buffers->pipelineMode) harvestPipelineStream(d_buffers, i, true);
        collectStreamResult(d_buffers, i);
        d_buffers->streamsData[i].mutex_stream_selection.unlock();
    }
}

void get_stream_proofs_non_blocking_gpu(void *d_buffers_){
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
        if (d_buffers->pipelineMode) harvestPipelineStream(d_buffers, i, false);
        if (d_buffers->streamsData[i].mutex_stream_selection.try_lock()) {
            if(d_buffers->streamsData[i].status==2 &&  cudaEventQuery(d_buffers->streamsData[i].end_event) == cudaSuccess) {
                cudaSetDevice(d_buffers->streamsData[i].gpuId);
                collectStreamResult(d_buffers, i);
            }
            d_buffers->streamsData[i].mutex_stream_selection.unlock();
        }
    }
}

void get_stream_id_proof_gpu(void *d_buffers_, uint64_t streamId) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    // Guard the C-ABI surface: an out-of-range streamId would index streamsData OOB and segfault.
    if (streamId >= d_buffers->n_total_streams) {
        zklog.warning("get_stream_id_proof: stream " + std::to_string(streamId) +
                      " out of range (n_total_streams " + std::to_string(d_buffers->n_total_streams) +
                      "); ignoring");
        return;
    }
    cudaSetDevice(d_buffers->streamsData[streamId].gpuId);
    // Hold the per-stream lock across harvest + reset or SEGV: a concurrent reset_device_streams_gpu
    // (same lock) races the `proofType` (std::string) read and frees the string mid-read.
    std::lock_guard<std::mutex> lock(d_buffers->streamsData[streamId].mutex_stream_selection);
    if (d_buffers->streamsData[streamId].status != 2) {
        if (d_buffers->streamsData[streamId].status == 1) {
            zklog.warning("get_stream_id_proof: stream " + std::to_string(streamId) +
                          " already re-assigned and being enqueued (instanceId " +
                          std::to_string(d_buffers->streamsData[streamId].instanceId) +
                          "); caller's proof was already collected");
        }
        return;
    }
    CHECKCUDAERR(cudaStreamSynchronize(d_buffers->streamsData[streamId].stream));
    if (d_buffers->pipelineMode) harvestPipelineStream(d_buffers, streamId, true);
    collectStreamResult(d_buffers, streamId);
}

uint64_t gen_recursive_proof_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void *trace, void *aux_trace, void *pConstPols, void *pConstTree, void *pPublicInputs, uint64_t* proofBuffer, char *proof_file, bool vadcop, void *d_buffers_, char *constPolsPath, char *constTreePath, char *proofType, bool force_recursive_stream, char *recurser_id, uint64_t streamId_)
{
    if (!((SetupCtx *)pSetupCtx_)->starkInfo.hasConstants()) {
        zklog.error("gen_recursive_proof_gpu: air " + std::to_string(airgroupId) + ":" + std::to_string(airId) + " has no fixed columns");
        exitProcess();
    }
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    bool aggregation = false;
    if(string(proofType) == "recursive1" || string(proofType) == "recursive2") {
        aggregation = true;
    }
    // streamId_ == UINT64_MAX: select internally (one-off launches). Otherwise the scheduler
    // already reserved this stream — use it directly.
    uint32_t streamId = (streamId_ == UINT64_MAX)
        ? selectStream(d_buffers, airgroupId, airId, proofType, aggregation, force_recursive_stream)
        : (uint32_t)streamId_;
    if (streamId == UINT32_MAX) return UINT64_MAX;
    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];

    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();
    
    uint64_t N = (1 << setupCtx->starkInfo.starkStruct.nBits);
    uint64_t nCols = setupCtx->starkInfo.mapSectionsN["cm1"];

    gl64_t * d_aux_trace = auxTraceFor(d_buffers, streamId);
    uint64_t sizeTrace = N * nCols * sizeof(Goldilocks::Element);

    auto key = std::make_pair(airgroupId, airId);
    AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][string(proofType)][gpuLocalId];

    // Keyed on the resident offset, so airs with identical fixed reuse each other's pols; a cached set
    // (offset UINT64_MAX) on its cache key alone: which slot carried it does not matter once unpacked.
    StreamData &sd = d_buffers->streamsData[streamId];
    const bool constCached = air_instance_info->constCached;
    const std::string constKey =
        constCached ? constCacheReuseId(air_instance_info) : std::string(recurser_id);
    bool reuse_constants = sd.adoptFixedSlot(air_instance_info->const_pols_offset,
                                             setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)], true,
                                             constKey);
    bool reuse_const_tree = reuse_constants && sd.constTreeResident;
    // A cached set takes a slot (and maybe an upload) only when this stream has to unpack it again.
    uint64_t constPolsOffset = air_instance_info->const_pols_offset;
    int32_t constSlot = -1;
    if (constCached && !reuse_const_tree) {
        constSlot = acquireConstSlot(d_buffers, gpuLocalId, air_instance_info, proofType, stream);
        constPolsOffset = constSlotOffset(d_buffers, gpuLocalId, constSlot);
    }

    sd.pSetupCtx = pSetupCtx_;
    // Pipeline on the shared stream: completion metadata rides the ring below.
    sd.proofBuffer = (d_buffers->pipelineMode && !sd.recursive) ? nullptr : proofBuffer;
    sd.proofFile = string(proof_file);
    sd.recurserId = string(recurser_id);
    sd.airgroupId = airgroupId;
    sd.airId = airId;
    sd.instanceId = instanceId;
    sd.proofType = string(proofType);

    uint64_t offsetStage1Extended = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", true)];
    // When the exec map is narrower than cm1 the host hands over a COMPACT N x mapCols trace and the
    // columns it omits -- the expander's, which getWitnessTrace could only zero -- never cross PCIe.
    // Every Rust caller that can reach this function fills compactly under the same condition, since
    // both sides read mapCols out of the same exec header. See widenCompactWitnessKernel.
    const uint64_t mapCols = air_instance_info->witness_map_cols;
    const bool compactWitness = mapCols > 0 && mapCols < nCols;
    // The compact trace lands in the stream's WITNESS TAIL past mapTotalN: every recursive-capable
    // class is planned as mapTotalN + the largest compact trace of its repository (staging cols x N,
    // SetupsVadcop max_compact_trace_size) and nothing on the device addresses past mapTotalN.
    gl64_t *d_witnessTail = d_aux_trace + setupCtx->starkInfo.mapTotalN;
    if (compactWitness && sd.auxTraceCapacity < setupCtx->starkInfo.mapTotalN + N * mapCols) {
        zklog.error("gen_recursive_proof: stream " + std::to_string(streamId) + " (capacity " +
                    std::to_string(sd.auxTraceCapacity) + " elements) has no witness tail for the compact witness of air (" +
                    std::to_string(airgroupId) + "," + std::to_string(airId) + ") " + proofType);
        exitProcess();
    }
    // Getting the witness onto the device happens BEFORE genProof_gpu opens STARK_GPU_PROOF, so it
    // is a timer of its own rather than a category: a category here would be divided by a window
    // that does not contain it, which is what made that table total 102% with OTHER pinned at zero.
    // Unread (nullptr) when the stream reuses its unpacked copy of a cached set.
    gl64_t *d_const_pols = (constCached && constSlot < 0)
        ? nullptr : d_buffers->d_constPolsAggregation[gpuLocalId] + constPolsOffset;
    // find(), not operator[]: operator[] would silently insert offset 0 for a starkinfo with no
    // aux tree slot -- the tree would then be written over the aux BASE.
    auto itConstTree = setupCtx->starkInfo.mapOffsets.find(std::make_pair("const", true));
    if (itConstTree == setupCtx->starkInfo.mapOffsets.end()) {
        zklog.error("air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                    " has no aux const-tree slot");
        exitProcess();
    }
    gl64_t *d_const_tree = d_aux_trace + itConstTree->second;

    // No proof reads the consttree file: every GPU air with constants rebuilds its tree on
    // device (calculateFixedExtended). Reaching here without that flag means the tree slot
    // would stay uninitialised, which used to be masked by a silent file upload.
    if (!setupCtx->starkInfo.calculateFixedExtended) {
        zklog.error("air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                    " has no on-device const-tree rebuild (calculateFixedExtended is false)"
                    " -- nothing would initialise (\"const\", true)");
        exitProcess();
    }
    sd.constTreeResident = true;

    // Fixed pols rebuild on the lane, overlapping the witness upload below.
    bool fixedPrebuilt = false;
    if (!reuse_const_tree && setupCtx->starkInfo.calculateFixedExtended) {
        prebuildFixedTree(setupCtx, d_aux_trace, d_const_pols, d_const_tree, sd, timer, d_buffers, gpuLocalId, constSlot);
        fixedPrebuilt = true;
        constSlot = -1;
    }

    TimerStartGPU(timer, STARK_GPU_WITNESS);
    if (compactWitness) {
        CHECKCUDAERR(cudaMemsetAsync((uint8_t*)(d_aux_trace + offsetStage1Extended), 0, sizeTrace, stream));
        copy_to_device_in_chunks(d_buffers, trace, (uint8_t*)d_witnessTail,
                                 N * mapCols * sizeof(Goldilocks::Element), streamId, timer, false);
        widenCompactWitnessGPU((uint64_t*)(d_aux_trace + offsetStage1Extended), nCols, N,
                               (const uint64_t*)d_witnessTail, mapCols, stream);
    } else {
        copy_to_device_in_chunks(d_buffers, trace, (uint8_t*)(d_aux_trace + offsetStage1Extended), sizeTrace, streamId, timer, false);
    }
    armTraceGate(sd, instanceId, stream);

    // Stream-owned scratch; see StreamData::d_gate_band_scratch. Once per stream, and only for a
    // family that asks for one.
    const uint64_t gateBandScratchWords = gateBandScratchWordsGPU(air_instance_info->gate_band_family);
    if (gateBandScratchWords > 0 && sd.d_gate_band_scratch == nullptr) {
        cudaSetDevice(gpuId);
        CHECKCUDAERR(cudaMalloc(&sd.d_gate_band_scratch, gateBandScratchWords * sizeof(uint64_t)));
    }

    // The host copied up the boundary cells; the interiors get rebuilt here. Stream-ordered
    // behind the copy. Airs whose setup registered no bands skip it.
    //
    // Part of STARK_GPU_WITNESS above: like the copy, it runs before the proof window opens.
    expandGateBandsGPU((uint64_t*)(d_aux_trace + offsetStage1Extended), nCols,
                       1ULL << setupCtx->starkInfo.starkStruct.nBits,
                       air_instance_info->d_gate_bands, air_instance_info->n_gate_bands,
                       air_instance_info->gate_band_aux,
                       air_instance_info->gate_band_family,
                       sd.d_gate_band_scratch, stream);
    TimerStopGPU(timer, STARK_GPU_WITNESS);
    
    uint64_t offsetPublicInputs = setupCtx->starkInfo.mapOffsets[std::make_pair("publics", false)];
    // Stage publics into the per-stream pinned region for an async copy (no stream
    // sync); reuse gated by end_event on stream reselect. Runtime check survives NDEBUG.
    if (setupCtx->starkInfo.nPublics > PINNED_AUX_VALUES_MAX) {
        zklog.error("gen_recursive_proof_gpu: nPublics " + std::to_string(setupCtx->starkInfo.nPublics) +
                    " exceeds PINNED_AUX_VALUES_MAX " + std::to_string(PINNED_AUX_VALUES_MAX));
        exitProcess();
    }
    // Pinned staging parity, as in gen_proof_gpu. `sd.recursive` is the STREAM class: on the
    // shared basic stream this recursive proof rides the ring; a dedicated recursive-class
    // stream has no ring (launchSeq stays 0), so it always uses slot 0.
    const uint32_t pipeSlot = (d_buffers->pipelineMode && !d_buffers->streamsData[streamId].recursive)
        ? (uint32_t)(d_buffers->streamsData[streamId].launchSeq & 1) : 0;
    Goldilocks::Element *pinned_publics = d_buffers->streamsData[streamId].pinned_aux_values
        + (uint64_t)pipeSlot * PINNED_AUX_VALUES_MAX;
    memcpy(pinned_publics, pPublicInputs, setupCtx->starkInfo.nPublics * sizeof(Goldilocks::Element));
    CHECKCUDAERR(cudaMemcpyAsync((uint8_t*)(d_aux_trace + offsetPublicInputs), pinned_publics, setupCtx->starkInfo.nPublics * sizeof(Goldilocks::Element), cudaMemcpyHostToDevice, stream));

    // See gen_proof_gpu: the tree-aware flag, not the slot one.
    if (fixedPrebuilt) CHECKCUDAERR(cudaStreamWaitEvent(stream, sd.fixedPolsDone, 0));
    genProof_gpu(*setupCtx, d_aux_trace, d_const_pols, d_const_tree, streamId, instanceId, d_buffers, air_instance_info, timer, stream, true, reuse_const_tree || fixedPrebuilt, fixedPrebuilt);
    if (constSlot >= 0) releaseConstSlot(d_buffers, gpuLocalId, constSlot, stream);
    if (d_buffers->pipelineMode && !sd.recursive) {
        // Depth-2 in-flight on the shared stream: snapshot the completion into the ring
        // (the per-stream sd fields will be overwritten by the next launch) and let the
        // harvester writeProof + fire the callback with the REAL proof type.
        std::lock_guard<std::mutex> plk(sd.pipeMutex);
        StreamData::PipelineSlot &ps = sd.pipeSlots[(sd.pipeHead + sd.pipeCount) % 2];
        ps.instanceId = (int64_t)instanceId;
        ps.airgroupId = airgroupId;
        ps.airId = airId;
        ps.pSetupCtx = pSetupCtx_;
        ps.proofBuffer = proofBuffer;
        ps.proofFile = string(proof_file);
        ps.proofType = string(proofType);
        ps.pinnedProof = sd.pinned_buffer_proof + (uint64_t)(sd.launchSeq & 1) * sd.maxProofSize;
        ps.timer = &sd.curTimer();
        CHECKCUDAERR(cudaEventRecord(ps.done, stream));
        sd.pipeCount++;
        sd.launchSeq++;
    }
    cudaEventRecord(d_buffers->streamsData[streamId].end_event, stream);
    d_buffers->streamsData[streamId].status = 2;
    return streamId;
}

void calculate_const_tree_fixed_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, char *proofType, void *d_buffers_) {
    if (!((SetupCtx *)pSetupCtx_)->starkInfo.hasConstants()) {
        zklog.error("calculate_const_tree_fixed_gpu: air " + std::to_string(airgroupId) + ":" + std::to_string(airId) + " has no fixed columns");
        exitProcess();
    }
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    uint32_t streamId = selectStream(d_buffers, airgroupId, airId, proofType, false, false);
    // Unplaceable (logged): the proof launch builds the tree itself, or fails and reports it.
    if (streamId == UINT32_MAX) return;
    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];

    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;
    TimerGPU &timer = d_buffers->streamsData[streamId].curTimer();

    auto key = std::make_pair(airgroupId, airId);
    AirInstanceInfo *air_instance_info = d_buffers->air_instances[key][string(proofType)][gpuLocalId];

    StreamData &sd = d_buffers->streamsData[streamId];
    sd.airgroupId = airgroupId;
    sd.airId = airId;
    sd.proofType = string(proofType);
    uint64_t constPolsOffset = air_instance_info->const_pols_offset;
    std::string constKey;
    int32_t constSlot = -1;
    if (air_instance_info->constCached) {
        constSlot = acquireConstSlot(d_buffers, gpuLocalId, air_instance_info, proofType, stream);
        constPolsOffset = constSlotOffset(d_buffers, gpuLocalId, constSlot);
        constKey = constCacheReuseId(air_instance_info);
    }
    // Same identity as gen_recursive_proof_gpu, so its launch on this stream reuses the tree.
    sd.adoptFixedSlot(air_instance_info->const_pols_offset, setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)],
                      true, constKey);

    gl64_t *d_const_pols = d_buffers->d_constPolsAggregation[gpuLocalId] + constPolsOffset;

    gl64_t * d_aux_trace = auxTraceFor(d_buffers, streamId);

    uint64_t N = 1 << setupCtx->starkInfo.starkStruct.nBits;
    uint64_t offsetConstPols = setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)];
    auto itConstTree = setupCtx->starkInfo.mapOffsets.find(std::make_pair("const", true));
    if (itConstTree == setupCtx->starkInfo.mapOffsets.end()) {
        zklog.error("const-tree rebuild: air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                    " has no aux const-tree slot");
        exitProcess();
    }
    uint64_t offsetConstTree = itConstTree->second;
    Goldilocks::Element *packed_const_pols = (Goldilocks::Element *)d_const_pols;
    Goldilocks::Element *d_const_pols_unpacked = (Goldilocks::Element *)d_aux_trace + offsetConstPols;
    uint64_t* d_num_packed_words = (uint64_t*) d_const_pols;
    unpack_fixed(d_num_packed_words, (uint64_t*)(packed_const_pols + 1), (uint64_t*)(packed_const_pols + 1 + setupCtx->starkInfo.nConstants), (uint64_t*)d_const_pols_unpacked, setupCtx->starkInfo.nConstants, N, stream, timer);
    if (constSlot >= 0) releaseConstSlot(d_buffers, gpuLocalId, constSlot, stream);

    gl64_t *d_const_tree = d_aux_trace + offsetConstTree;
    extendAndMerkelizeFixed(*setupCtx, d_const_pols_unpacked, (Goldilocks::Element *)d_const_tree, true, timer, stream);
    CHECKCUDAERR(cudaStreamSynchronize(stream));
    // Both regions now hold this slot's data, so any air in the group can skip both.
    sd.constTreeResident = true;
    sd.status = 3;
}

void tile_const_pols_gpu(void *pStarkinfo, void *pConstPols, char *constFile, void *pConstTree, char *constTreeFile, void *unified_buffer_gpu) {

    StarkInfo &starkInfo = *(StarkInfo *)pStarkinfo;
    uint64_t *h_constPols = (uint64_t *)pConstPols;
    uint64_t *h_constTree = (uint64_t *)pConstTree;

    uint64_t N = (1 << starkInfo.starkStruct.nBits);
    uint64_t NExtended = (1 << starkInfo.starkStruct.nBitsExt);
    uint64_t nConst = starkInfo.nConstants;
    uint64_t sizeConstPols = N * nConst * sizeof(Goldilocks::Element);
    uint64_t sizeConstPolsExtended = NExtended * nConst * sizeof(Goldilocks::Element);
    uint64_t sizeConstTree = get_const_tree_size((void *)&starkInfo) * sizeof(Goldilocks::Element);
    uint64_t sizeConstOnlyTree = sizeConstTree - sizeConstPolsExtended;

    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreate(&stream));

    gl64_t *d_helper;
    gl64_t *d_helperAux;
    if (unified_buffer_gpu == nullptr) {
        CHECKCUDAERR(cudaMalloc(&d_helper, sizeConstPolsExtended));
        CHECKCUDAERR(cudaMalloc(&d_helperAux, sizeConstPolsExtended));
    } else {
        gl64_t * d_unifiedBuffer = (gl64_t *)unified_buffer_gpu;
        d_helper = d_unifiedBuffer;
        d_helperAux = d_unifiedBuffer + sizeConstPolsExtended / sizeof(gl64_t);
    }

    Goldilocks::Element *h_helperTiled = (Goldilocks::Element *)malloc(sizeConstTree);

    dim3 gridSize;
    dim3 blockSize(32,32,1);
    
    // ConstPols 
    CHECKCUDAERR(cudaMemcpy(d_helper, h_constPols, sizeConstPols, cudaMemcpyHostToDevice));
    gridSize = dim3((N + blockSize.x - 1) / blockSize.x, (nConst + blockSize.y - 1) / blockSize.y, 1);
    fromRowMajorToColMajor<<<gridSize, blockSize, 0, stream>>>(N, nConst, (uint64_t*)d_helper, (uint64_t*)d_helperAux, fixedLayout());
    CHECKCUDAERR(cudaMemcpy(h_helperTiled, d_helperAux, sizeConstPols, cudaMemcpyDeviceToHost));
    ofstream fw(constFile, std::ios::out | std::ios::binary);
    if (!fw.is_open()) {
        zklog.error("Failed to open file for writing: " + string(constFile));
        exitProcess();
    }
    fw.write((const char *)h_helperTiled, sizeConstPols);
    fw.close();

    // ConstTree
    CHECKCUDAERR(cudaMemcpy(d_helper, h_constTree, sizeConstPolsExtended, cudaMemcpyHostToDevice));
    gridSize = dim3((NExtended + blockSize.x - 1) / blockSize.x, (nConst + blockSize.y - 1) / blockSize.y, 1);
    fromRowMajorToColMajor<<<gridSize, blockSize, 0, stream>>>(NExtended, nConst, (uint64_t*)d_helper, (uint64_t*)d_helperAux, fixedLayout());
    CHECKCUDAERR(cudaMemcpy(h_helperTiled, d_helperAux, sizeConstPolsExtended, cudaMemcpyDeviceToHost));
    memcpy(h_helperTiled + (sizeConstPolsExtended / sizeof(Goldilocks::Element)), (uint8_t*)pConstTree + sizeConstPolsExtended, sizeConstOnlyTree);
    ofstream fwTree(constTreeFile, std::ios::out | std::ios::binary);
    if (!fwTree.is_open()) {
        zklog.error("Failed to open file for writing: " + string(constTreeFile));
        exitProcess();
    }
    fwTree.write((const char *)h_helperTiled, sizeConstTree);
    fwTree.close();

    free(h_helperTiled);
    if (unified_buffer_gpu == nullptr) {
        CHECKCUDAERR(cudaFree(d_helper));
        CHECKCUDAERR(cudaFree(d_helperAux));
    }
    CHECKCUDAERR(cudaStreamDestroy(stream));

}

void *gen_device_buffers_recursivef_gpu(void *pSetupCtx_, uint64_t proverBufferSize, void *d_commit_buffer_,  char* verkey) {
    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    uint32_t gpuId = 0;
    DeviceCommitBuffers *d_commit_buffer = (DeviceCommitBuffers *)d_commit_buffer_;
    if (d_commit_buffer != nullptr) {
        gpuId = d_commit_buffer->my_gpu_ids[0];
    }

    // Scope sppark's GPU registry to this rank's devices before ngpus() below builds it, else a
    // standalone SNARK-wrap process (no prior gen_device_buffers_gpu) probes every GPU on the node.
    {
        int ords[32];
        uint32_t n = (d_commit_buffer != nullptr) ? d_commit_buffer->n_gpus : 1;
        if (n > 32) n = 32;
        for (uint32_t i = 0; i < n; i++)
            ords[i] = (int)((d_commit_buffer != nullptr) ? d_commit_buffer->my_gpu_ids[i] : gpuId);
        sppark_set_visible_devices(ords, (int)n);
    }

    // Force sppark's lazy GPU registry to init now, while we control the device. Its first entry
    // point builds a static gpus_t that ends with cudaSetDevice(0), clobbering the caller's device;
    // triggering it here and restoring the device makes later cudaSetDevice(N) stick.
    (void)ngpus();
    cudaSetDevice(gpuId);

    DeviceRecursiveFBuffers *d_buffers = new DeviceRecursiveFBuffers();
    d_buffers->gpuId = gpuId;

    // Initialize BN128 Poseidon GPU constants for merkletree and transcript
    PoseidonBN128GPU::initGPUConstants(&gpuId, 1);
    uint64_t transcriptArity = setupCtx->starkInfo.starkStruct.merkleTreeCustom ? setupCtx->starkInfo.starkStruct.merkleTreeArity : 16;
    TranscriptBN128_GPU::init_const(&gpuId, 1, transcriptArity);

    uint64_t sizeConstTree = get_const_tree_size((void *)&setupCtx->starkInfo) * sizeof(Goldilocks::Element);
    uint64_t sizeAuxTrace = proverBufferSize * sizeof(Goldilocks::Element);
    // The trees' nodes follow the prover buffer, in the same allocation (layTreeNodes_bn128_gpu).
    d_buffers->tree_nodes_offset = (sizeAuxTrace + 255) & ~uint64_t(255);
    d_buffers->tree_nodes_bytes = treeNodesBytes_bn128_gpu(*setupCtx);
    const uint64_t sizeAuxRegion = d_buffers->tree_nodes_offset + d_buffers->tree_nodes_bytes;

    if (d_commit_buffer_ == nullptr) {
        // Allocate new device buffers
        d_buffers->owns_aux_trace = true;
        d_buffers->owns_const_tree = true;
        CHECKCUDAERR(cudaMalloc(&d_buffers->d_aux_trace, sizeAuxRegion));
        CHECKCUDAERR(cudaMalloc(&d_buffers->d_const_tree, sizeConstTree));
        d_buffers->aux_trace_size = sizeAuxRegion;
    } else {
        DeviceCommitBuffers *d_commit_buffer = (DeviceCommitBuffers *)d_commit_buffer_;
        if (sizeConstTree + sizeAuxRegion > d_commit_buffer->unifiedBufferSize) {
            zklog.error("recursiveF needs " + std::to_string(sizeConstTree + sizeAuxRegion) +
                        " bytes of the unified buffer (const tree, prover buffer and trees' nodes), and it holds " +
                        std::to_string(d_commit_buffer->unifiedBufferSize));
            delete d_buffers;
            return nullptr;
        }
        gl64_t *d_unifiedBuffer = d_commit_buffer->gpuMemoryBuffer[d_commit_buffer->gpus_g2l[gpuId]];
        // Always reuse first buffer for d_aux_trace
        d_buffers->owns_aux_trace = false;
        d_buffers->owns_const_tree = false;
        d_buffers->d_const_tree = d_unifiedBuffer;
        d_buffers->d_aux_trace = d_unifiedBuffer + (sizeConstTree / 8);
    }

    RawFr rawFr;
    RawFr::Element verkeyElement;
    rawFr.fromString(verkeyElement, verkey);
    
    // Allocate GPU memory and copy verkey to device
    CHECKCUDAERR(cudaMalloc(&d_buffers->d_verkey, sizeof(RawFr::Element)));
    CHECKCUDAERR(cudaMemcpy(d_buffers->d_verkey, &verkeyElement, sizeof(RawFr::Element), cudaMemcpyHostToDevice));

    return (void*)d_buffers;
}   

void load_fixed_pols_recursivef_gpu(void *pSetupCtx_, void *pConstTree, void *d_buffers_) {
    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    DeviceRecursiveFBuffers *d_buffers = (DeviceRecursiveFBuffers *)d_buffers_;
    
    uint32_t gpuId = d_buffers->gpuId;
    cudaSetDevice(gpuId);

    uint64_t sizeConstTree = get_const_tree_size((void *)&setupCtx->starkInfo) * sizeof(Goldilocks::Element);

    gl64_t * d_const_tree = (gl64_t *)d_buffers->d_const_tree;
    uint8_t * pinnedBuffer = d_buffers->pinnedBufferConstTree;
    uint64_t pinnedBufferSize = d_buffers->pinnedBufferSize;
    cudaStream_t stream = d_buffers->stream_const_tree;
    // Reset const tree loaded flag before starting a new copy
    d_buffers->const_tree_loaded.store(false, std::memory_order_relaxed);
    
    // Copy const tree to device (synchronizes internally)
    copy_to_device_in_chunks((const uint8_t*)pConstTree, (uint8_t*)d_const_tree, sizeConstTree, pinnedBuffer, pinnedBufferSize, stream);
    CHECKCUDAERR(cudaGetLastError());
    
    // Signal that const tree copy is complete
    d_buffers->const_tree_loaded.store(true, std::memory_order_release);
    
}

void free_device_buffers_recursivef_gpu(void *d_buffers_) {
    DeviceRecursiveFBuffers *d_buffers = (DeviceRecursiveFBuffers *)d_buffers_;
    cudaSetDevice(d_buffers->gpuId);
    // Fence work queued on this context before freeing the memory it references, bounded so a wedged
    // context can't hang teardown forever. All recursivef work runs on these two streams.
    cudaStream_t recursivef_streams[2] = { d_buffers->stream, d_buffers->stream_const_tree };
    for (cudaStream_t st : recursivef_streams) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (cudaStreamQuery(st) == cudaErrorNotReady &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            printf("[teardown] WARNING: a recursivef stream did not drain within 10s; freeing anyway\n");
            fflush(stdout);
        }
        cudaGetLastError();  // clear the sticky status left by the last query
    }
    if (d_buffers->owns_const_tree) {
        CHECKCUDAERR(cudaFree(d_buffers->d_const_tree));
    }
    if (d_buffers->owns_aux_trace) {
        CHECKCUDAERR(cudaFree(d_buffers->d_aux_trace));
    }
    delete d_buffers;
}

void *gen_recursive_proof_final_gpu(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void* witness, void* aux_trace, void *pConstPols, void *pConstTree, void* pPublicInputs, char* proof_file, uint64_t proverBufferSize, void* d_buffers_) {
    SetupCtx *setupCtx = (SetupCtx *)pSetupCtx_;
    DeviceRecursiveFBuffers *d_buffers = (DeviceRecursiveFBuffers *)d_buffers_;
    
    uint32_t gpuId = d_buffers->gpuId;
    cudaSetDevice(gpuId);

    // A buffer of its own that reserve_recursivef_aux_trace_gpu could not grow nor restore.
    const uint64_t sizeAuxRegion = d_buffers->tree_nodes_offset + d_buffers->tree_nodes_bytes;
    if (d_buffers->owns_aux_trace && d_buffers->aux_trace_size < sizeAuxRegion) {
        CHECKCUDAERR(cudaFree(d_buffers->d_aux_trace));
        d_buffers->d_aux_trace = nullptr;
        d_buffers->aux_trace_size = 0;
        CHECKCUDAERR(cudaMalloc((void **)&d_buffers->d_aux_trace, sizeAuxRegion));
        d_buffers->aux_trace_size = sizeAuxRegion;
    }

    uint64_t N = (1 << setupCtx->starkInfo.starkStruct.nBits);
    uint64_t nCols = setupCtx->starkInfo.mapSectionsN["cm1"];
    uint64_t sizeWitness = N * nCols * sizeof(Goldilocks::Element);
    uint64_t sizePublicInputs = setupCtx->starkInfo.nPublics * sizeof(Goldilocks::Element);

    gl64_t* d_aux_trace = d_buffers->d_aux_trace;
    uint8_t* pinnedBuffer = d_buffers->pinnedBuffer;
    uint64_t pinnedBufferSize = d_buffers->pinnedBufferSize;

    dim3 gridSize;
    dim3 blockSize(32,32,1);

    // Copy and tile witness
    uint64_t offsetCm1Extended = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", true)];
    uint64_t offsetCm1 = setupCtx->starkInfo.mapOffsets[std::make_pair("cm1", false)];
    gl64_t * d_witness_temp = d_aux_trace + offsetCm1Extended;
    gl64_t * d_witness = d_aux_trace + offsetCm1;
    copy_to_device_in_chunks((const uint8_t*)witness, (uint8_t*)d_witness_temp, sizeWitness, pinnedBuffer, pinnedBufferSize, d_buffers->stream);
    gridSize = dim3((N + blockSize.x - 1) / blockSize.x, (nCols + blockSize.y - 1) / blockSize.y, 1);
    fromRowMajorToColMajor<<<gridSize, blockSize, 0, d_buffers->stream>>>(N, nCols, (uint64_t*)d_witness_temp, (uint64_t*)d_witness, resolveLayout(setupCtx->starkInfo.starkStruct.nBits, nCols));
    CHECKCUDAERR(cudaGetLastError());

    // Copy public inputs
    uint64_t offsetPublicInputs = setupCtx->starkInfo.mapOffsets[std::make_pair("publics", false)];
    CHECKCUDAERR(cudaMemcpyAsync(d_aux_trace + offsetPublicInputs, (const gl64_t*)pPublicInputs, sizePublicInputs, cudaMemcpyHostToDevice, d_buffers->stream));

    uint64_t nConst = setupCtx->starkInfo.nConstants;
    uint64_t sizeConstPols = N * nConst * sizeof(Goldilocks::Element);
    uint64_t offsetConstPols = setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)];
    copy_to_device_in_chunks((const uint8_t*)pConstPols, (uint8_t*)(d_aux_trace + offsetConstPols), sizeConstPols, pinnedBuffer, pinnedBufferSize, d_buffers->stream);
    CHECKCUDAERR(cudaGetLastError());

    void* result = genRecursiveProofBN128_gpu(*setupCtx, airgroupId, airId, instanceId, (Goldilocks::Element *)d_aux_trace, (Goldilocks::Element *)pPublicInputs, string(proof_file), d_buffers);

    cudaStreamSynchronize(d_buffers->stream);

    return result;
}

void init_gpu_setup_gpu(uint64_t arity) {
    int deviceId;
    CHECKCUDAERR(cudaGetDevice(&deviceId));
    cudaSetDevice(deviceId);
    uint32_t my_gpu_ids[1] = {(uint32_t)deviceId};

    // Initialize Poseidon1 + Poseidon2 GPU constants unconditionally.
    switch (arity) {
        case 2:
            PoseidonGoldilocksGPU<8>::initConstants(my_gpu_ids, 1);
            Poseidon2GoldilocksGPU<8>::initConstants(my_gpu_ids, 1);
            break;
        case 3:
            PoseidonGoldilocksGPU<12>::initConstants(my_gpu_ids, 1);
            Poseidon2GoldilocksGPU<12>::initConstants(my_gpu_ids, 1);
            break;
        case 4:
            PoseidonGoldilocksGPU<16>::initConstants(my_gpu_ids, 1);
            Poseidon2GoldilocksGPU<16>::initConstants(my_gpu_ids, 1);
            break;
        default:
            zklog.error("init_gpu_setup_gpu: supports merkle tree arity 2, 3 or 4");
            exit(1);
    }
}

void prepare_blocks_gpu(uint64_t *pol, uint64_t N, uint64_t nCols, void *unified_buffer_gpu) {
    gl64_t *d_pol;
    gl64_t *d_aux;
    if (unified_buffer_gpu == nullptr) {
        CHECKCUDAERR(cudaMalloc(&d_pol, N * nCols * sizeof(gl64_t)));
        CHECKCUDAERR(cudaMalloc(&d_aux, N * nCols * sizeof(gl64_t)));
    } else {
        gl64_t *d_unifiedBuffer = (gl64_t *)unified_buffer_gpu;
        d_pol = d_unifiedBuffer;
        d_aux = d_unifiedBuffer + (N * nCols);
    }
    cudaMemcpy(d_pol, pol, N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    TimerGPU timer;
    int deviceId;
    CHECKCUDAERR(cudaGetDevice(&deviceId));
    cudaSetDevice(deviceId);
    // prepare_blocks transposes const pols into fixedLayout() (ColMajor) on the host -- this is the
    // input layout calculate_const_tree_gpu (via ldeColMajor) expects.
    fromRowMajorToColMajor(N, nCols, d_pol, d_aux, fixedLayout(), stream);

    cudaMemcpy(pol, d_aux, N * nCols * sizeof(gl64_t), cudaMemcpyDeviceToHost);
    if (unified_buffer_gpu == nullptr) {
        CHECKCUDAERR(cudaFree(d_pol));
        CHECKCUDAERR(cudaFree(d_aux));
    }
    cudaStreamDestroy(stream);
}

void write_custom_commit_gpu(void* root, uint64_t arity, uint64_t nBits, uint64_t nBitsExt, uint64_t nCols, void *d_buffers_, void *buffer, char *bufferFile)
{
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    cudaSetDevice(d_buffers->my_gpu_ids[0]);

    uint64_t N = 1 << nBits;
    uint64_t NExtended = 1 << nBitsExt;

    // Not allocating: only numNodes is wanted, the tree itself stays on the device.
    MerkleTreeGL mt(arity, 0, true, NExtended, nCols);

    uint64_t treeSize = (NExtended * nCols) + mt.numNodes;

    uint32_t streamId = 0;
    cudaStream_t stream = d_buffers->streamsData[streamId].stream;

    uint32_t gpuId = d_buffers->streamsData[streamId].gpuId;
    uint32_t gpuLocalId = d_buffers->gpus_g2l[gpuId];

    gl64_t *d_aux_trace = auxTraceFor(d_buffers, streamId);

    gl64_t* d_buffer = d_aux_trace;
    gl64_t* d_customCommitsPols = d_aux_trace + N * nCols;
    gl64_t* d_customCommitsTree = d_customCommitsPols + N * nCols;
    cudaMemset(d_customCommitsTree, 0, treeSize * sizeof(gl64_t));
    cudaMemcpy(d_buffer, buffer, N * nCols * sizeof(gl64_t), cudaMemcpyHostToDevice);

    // Custom commits are a fixed/preprocessed section -> fixedLayout() (ColMajor). Transpose the
    // row-major input into the storage layout.
    fromRowMajorToColMajor(N, nCols, d_buffer, d_customCommitsPols, fixedLayout(), stream);

    NTTGoldilocksGPU ntt;
    Goldilocks::Element *pNodes = (Goldilocks::Element *)&d_customCommitsTree[nCols * NExtended];
    ntt.ldeColMajor((gl64_t *)d_customCommitsTree, (gl64_t *)d_customCommitsPols, nBits, nBitsExt, nCols, stream, false, (gl64_t *)pNodes, mt.numNodes);
    buildMerkleTreeGPU(arity, (uint64_t*)pNodes, (uint64_t*)d_customCommitsTree, nCols, 1ULL << nBitsExt, fixedLayout(), stream);

    // Only the root leaves the device: the file no longer stores the tree it came from.
    Goldilocks::Element *rootGL = (Goldilocks::Element *)root;
    CHECKCUDAERR(cudaMemcpyAsync(rootGL, pNodes + (mt.numNodes - HASH_SIZE), HASH_SIZE * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost, stream));
    CHECKCUDAERR(cudaStreamSynchronize(stream));

    if(std::string(bufferFile) != "") {
        // The packed rows are LOGICAL rows, so this file is layout-agnostic: the same file serves
        // the CPU and GPU provers.
        std::vector<uint64_t> pack_info(nCols, 0);
        uint64_t words_per_row = packWidthsRowMajor((const uint64_t *)buffer, N, nCols, pack_info.data());
        std::vector<uint64_t> packed(N * words_per_row, 0);
        packRowsBits((const uint64_t *)buffer, packed.data(), N, nCols, pack_info.data(), words_per_row);

        std::string buffFile = string(bufferFile);
        ofstream fw(buffFile.c_str(), std::fstream::out | std::fstream::binary);
        writeFileParallel(buffFile, root, 32, 0);
        writeFileParallel(buffFile, &words_per_row, sizeof(uint64_t), 32);
        writeFileParallel(buffFile, pack_info.data(), nCols * sizeof(uint64_t), 40);
        writeFileParallel(buffFile, packed.data(), N * words_per_row * sizeof(uint64_t), 40 + nCols * sizeof(uint64_t));
        fw.close();
    }
}

void calculate_const_tree_gpu(void *pStarkInfo, void *pConstPolsAddress, void *pConstTreeAddress_, void *unified_buffer_gpu) {
    int deviceId;
    CHECKCUDAERR(cudaGetDevice(&deviceId));
    cudaSetDevice(deviceId);

    StarkInfo &starkInfo = *((StarkInfo *)pStarkInfo);
    assert(starkInfo.starkStruct.verificationHashType == "GL");

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    TimerGPU timer;
    TimerStartGPU(timer, STARK_GPU_CONST_TREE);

    uint64_t N = 1 << starkInfo.starkStruct.nBits;
    uint64_t NExtended = 1 << starkInfo.starkStruct.nBitsExt;
    MerkleTreeGL mt(starkInfo.starkStruct.merkleTreeArity, starkInfo.starkStruct.lastLevelVerification, true, NExtended, starkInfo.nConstants);
    uint64_t treeSize = (NExtended * starkInfo.nConstants) + mt.numNodes;

    Goldilocks::Element* d_fixedPols;
    Goldilocks::Element* d_fixedTree;
    if (unified_buffer_gpu == nullptr) {
        cudaMalloc((void**)&d_fixedPols, NExtended * starkInfo.nConstants * sizeof(Goldilocks::Element));
        cudaMalloc((void**)&d_fixedTree, treeSize * sizeof(Goldilocks::Element));
    } else {
        Goldilocks::Element *d_unifiedBuffer = (Goldilocks::Element *)unified_buffer_gpu;
        d_fixedPols = d_unifiedBuffer;
        d_fixedTree = d_unifiedBuffer + (NExtended * starkInfo.nConstants);
    }
    
    cudaMemcpy(d_fixedPols, pConstPolsAddress, N * starkInfo.nConstants * sizeof(Goldilocks::Element), cudaMemcpyHostToDevice);
    cudaMemset(d_fixedTree, 0, treeSize * sizeof(Goldilocks::Element));

    NTTGoldilocksGPU ntt;

    Goldilocks::Element *pNodes = d_fixedTree + starkInfo.nConstants * NExtended;
    // Const tree uses fixedLayout() (ColMajor). d_fixedPols is a throwaway copy of the host const
    // pols, so preserve_src=false is fine even where the serial flow runs its iNTT in place on it.
    ntt.ldeColMajor((gl64_t *)d_fixedTree, (gl64_t *)d_fixedPols, starkInfo.starkStruct.nBits, starkInfo.starkStruct.nBitsExt, starkInfo.nConstants, stream, false, (gl64_t *)pNodes, mt.numNodes);
    buildMerkleTreeGPU(starkInfo.starkStruct.merkleTreeArity, (uint64_t*)pNodes, (uint64_t*)d_fixedTree, starkInfo.nConstants, 1ULL << starkInfo.starkStruct.nBitsExt, fixedLayout(), stream);

    Goldilocks::Element *pConstTreeAddress = (Goldilocks::Element *)pConstTreeAddress_;
    cudaMemcpy(pConstTreeAddress, d_fixedTree, treeSize * sizeof(Goldilocks::Element), cudaMemcpyDeviceToHost);
    if (unified_buffer_gpu == nullptr) {
        cudaFree(d_fixedPols);
        cudaFree(d_fixedTree);
    }
    TimerStopGPU(timer, STARK_GPU_CONST_TREE);
    cudaStreamDestroy(stream);
}

uint64_t check_device_memory_gpu(uint32_t node_rank, uint32_t node_size)
{
    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        std::cerr << "CUDA error getting device count: "
                  << cudaGetErrorString(err) << std::endl;
        exit(1);
    }

    if (deviceCount == 0) {
        std::cerr << "No CUDA devices found." << std::endl;
        return 0;
    }

    uint64_t min_free_mem = std::numeric_limits<uint64_t>::max();
    bool multi_gpu_per_process = deviceCount >= (int)node_size;
    uint32_t n_gpus;
    
    if (multi_gpu_per_process) {
        n_gpus = (uint32_t)deviceCount / node_size;
        uint32_t first_gpu = node_rank * n_gpus;
        
        for (uint32_t i = 0; i < n_gpus; i++) {
            uint32_t device_id = first_gpu + i;
            
            if (device_id >= (uint32_t)deviceCount) {
                std::cerr << "Invalid device_id " << device_id
                          << " (deviceCount=" << deviceCount << ")"
                          << std::endl;
                continue;
            }
            
            cudaSetDevice(device_id);
            
            uint64_t freeMem, totalMem;
            err = cudaMemGetInfo(&freeMem, &totalMem);
            if (err != cudaSuccess) {
                std::cerr << "CUDA error on GPU " << device_id << ": "
                          << cudaGetErrorString(err) << std::endl;
                continue;
            }
            
            zklog.info("Process rank " + std::to_string(node_rank) +
                       " - GPU " + std::to_string(device_id) +
                       " [" + std::to_string(i) + "/" + std::to_string(n_gpus) + "]: " +
                       std::to_string(freeMem / (1024.0 * 1024.0 * 1024.0)) + " GB free / " +
                       std::to_string(totalMem / (1024.0 * 1024.0 * 1024.0)) + " GB total");
            
            min_free_mem = std::min(min_free_mem, freeMem);
        }
        
        if (min_free_mem != std::numeric_limits<uint64_t>::max()) {
            zklog.info("Process rank " + std::to_string(node_rank) +
                       ": Using minimum memory across " + std::to_string(n_gpus) +
                       " GPUs: " + std::to_string(min_free_mem / (1024.0 * 1024.0 * 1024.0)) + " GB");
        }
    } else {
        uint32_t device_id = node_rank % deviceCount;
        cudaSetDevice(device_id);
        
        uint64_t freeMem, totalMem;
        err = cudaMemGetInfo(&freeMem, &totalMem);
        if (err != cudaSuccess) {
            std::cerr << "CUDA error on GPU " << device_id << ": "
                      << cudaGetErrorString(err) << std::endl;
            return 0;
        }
        
        zklog.info("Process rank " + std::to_string(node_rank) +
                   " uses shared GPU " + std::to_string(device_id) +
                   ": " + std::to_string(freeMem / (1024.0 * 1024.0 * 1024.0)) + " GB free / " +
                   std::to_string(totalMem / (1024.0 * 1024.0 * 1024.0)) + " GB total");
        
        min_free_mem = freeMem;
    }
    
    // Check if we got valid memory info
    if (min_free_mem == std::numeric_limits<uint64_t>::max()) {
        std::cerr << "Failed to get memory info from any GPU for process rank " 
                  << node_rank << std::endl;
        return 0;
    }

    zklog.info("Minimum free memory available for GPU usage: " + 
               std::to_string(min_free_mem / (1024.0 * 1024.0 * 1024.0)) + " GB");

    return min_free_mem;
}

uint64_t get_num_gpus_gpu() {
    int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        std::cerr << "CUDA error getting device count: " << cudaGetErrorString(err) << std::endl;
        exit(1);
    }
    return deviceCount;
}

// Buffer of the caller's CURRENT device: callers that run kernels on a specific GPU bind the
// device first and get that device's buffer.
void *get_unified_buffer_gpu_gpu(void *d_buffers_) {
    int deviceId;
    CHECKCUDAERR(cudaGetDevice(&deviceId));

    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    return (void *)d_buffers->gpuMemoryBuffer[d_buffers->gpus_g2l[deviceId]];
}

// Buffer of the FIRST GPU (my_gpu_ids[0], not necessarily device 0 — NUMA can reorder), for
// consumers of the acquire/release_first_gpu_buffer borrow.
void *get_first_gpu_buffer_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return nullptr;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    return (void *)d_buffers->gpuMemoryBuffer[0];
}

// 0 late, 1 prefetch, 2 auxBase, 3 mopsBase, 4 aggBase, 5 end, 6 recursiveBase (bytes from the buffer base);
// ffi_starks.rs LayoutBoundary names them.
uint64_t get_layout_offset_gpu(void *d_buffers_, uint32_t which) {
    if (d_buffers_ == nullptr) return 0;
    const ubl::Layout &L = ((DeviceCommitBuffers *)d_buffers_)->layout;
    switch (which) {
        case 0: return L.late;
        case 1: return L.prefetch;
        case 2: return L.auxBase;
        case 3: return L.mopsBase;
        case 4: return L.aggBase;
        case 5: return L.end;
        case 6: return L.recursiveBase;
        default:
            zklog.error("get_layout_offset: unknown boundary " + std::to_string(which));
            exitProcess();
            return 0;
    }
}

uint64_t get_unified_buffer_gpu_size_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return 0;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    return d_buffers->unifiedBufferSize;
}

uint64_t get_stream_commit_slots_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return 0;
    return ((DeviceCommitBuffers *)d_buffers_)->streamCommitSlots;
}

uint64_t get_stream_commit_gpus_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return 0;
    return ((DeviceCommitBuffers *)d_buffers_)->n_gpus;
}

static_assert(STREAM_COMMIT_HOST_WIDTH_WORDS >= SC_MAX_COLS, "a slot's pinned widths must hold its widest air");

// The slot kernels for the active hash family.
static StreamCommitHash streamCommitHashFor(HashFamily f) {
    switch (f) {
        case HashFamily::Blake3:    return StreamCommitHash::Blake3;
        case HashFamily::Poseidon2: return StreamCommitHash::Poseidon2;
        default:                    return StreamCommitHash::Poseidon1;
    }
}

// Bytes a slot commit works in for the given packed-AIR shape (the layout in
// streamCommitSlotElems). 0 = shape not slot-committable.
// inputBytes: a GPU-witness air's staged inputs, which the commit places after the packed rows.
static uint64_t slotCommitBaseBytes(uint64_t nBits, uint64_t nBitsExt, uint64_t nCols, uint64_t wordsPerRow,
                                    uint64_t inputBytes) {
    if (nCols == 0 || nCols > SC_MAX_COLS || nBitsExt <= nBits || wordsPerRow == 0) return 0;
    StreamCommitDims dims{nBits, nBitsExt, nCols, wordsPerRow};
    const uint64_t commitElems = streamCommitSlotElems(dims, streamCommitHashFor(get_hash_family()));
    // Must match the commit's check: SC_MAX_COLS + packedWords + inputWords <= slotElems.
    const uint64_t inputElems = SC_MAX_COLS + (1ull << nBits) * wordsPerRow +
                                inputBytes / sizeof(gl64_t) + (inputBytes % sizeof(gl64_t) != 0);
    return std::max(commitElems, inputElems) * sizeof(Goldilocks::Element);
}

// One air's slot: its commit area (with the col-major tail) and, after it, its own scratch.
struct SlotAirPlan {
    uint64_t commitBytes = 0, tailBytes = 0;
    uint64_t sideBytes = 0, constBytes = 0, customBytes = 0;
    ubl::SlotAir at{};
};

// The slot sizing (Rust, through stream_commit_slot_bytes) and the commit both lay an air out here.
static SlotAirPlan slotAirPlan(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t nBits,
                               uint64_t nBitsExt, uint64_t nCols, uint64_t wordsPerRow, uint64_t inputBytes,
                               bool packed, bool indexed) {
    SlotAirPlan p;
    const uint64_t base = slotCommitBaseBytes(nBits, nBitsExt, nCols, wordsPerRow, inputBytes);
    if (base == 0) return p;
    if (packed && pSetupCtx != nullptr &&
        mul_scatter_wants_colmajor(pSetupCtx, airgroupId, airId, wordsPerRow, indexed ? 1 : 0) != 0)
        p.tailBytes = (1ull << nBits) * wordsPerRow * sizeof(uint64_t);
    p.commitBytes = base + p.tailBytes;
    if (pSetupCtx != nullptr) {
        uint64_t side = 0, cons = 0, custom = 0;
        stream_commit_scratch_elems(pSetupCtx, airgroupId, airId, &side, &cons, &custom);
        p.sideBytes = side * sizeof(uint64_t);
        p.constBytes = cons * sizeof(uint64_t);
        p.customBytes = custom * sizeof(uint64_t);
    }
    p.at = ubl::slotAir(p.commitBytes, p.sideBytes, p.constBytes, p.customBytes);
    return p;
}

// The commit's lookup: slotAirPlan walks the air's hints, too slow for every commit.
static std::mutex slotAirPlansMutex;
static std::map<std::tuple<void *, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool>, SlotAirPlan> &slotAirPlans() {
    static std::map<std::tuple<void *, uint64_t, uint64_t, uint64_t, uint64_t, bool, bool>, SlotAirPlan> m;
    return m;
}

// A later prover may reuse a freed setup's address.
static void slotAirPlansClear() {
    std::lock_guard<std::mutex> lk(slotAirPlansMutex);
    slotAirPlans().clear();
}

static SlotAirPlan slotAirPlanCached(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t nBits,
                                     uint64_t nBitsExt, uint64_t nCols, uint64_t wordsPerRow, uint64_t inputBytes,
                                     bool packed, bool indexed) {
    // A setup fixes nBits, nBitsExt and nCols.
    const auto key = std::make_tuple(pSetupCtx, airgroupId, airId, wordsPerRow, inputBytes, packed, indexed);
    std::lock_guard<std::mutex> lk(slotAirPlansMutex);
    auto it = slotAirPlans().find(key);
    if (it != slotAirPlans().end()) return it->second;
    const SlotAirPlan p =
        slotAirPlan(pSetupCtx, airgroupId, airId, nBits, nBitsExt, nCols, wordsPerRow, inputBytes, packed, indexed);
    slotAirPlans()[key] = p;
    return p;
}

uint64_t stream_commit_slot_bytes_gpu(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t nBits,
                                      uint64_t nBitsExt, uint64_t nCols, uint64_t wordsPerRow, uint64_t inputBytes,
                                      uint64_t packed, uint64_t indexed) {
    const SlotAirPlan p = slotAirPlan(pSetupCtx, airgroupId, airId, nBits, nBitsExt, nCols, wordsPerRow, inputBytes,
                                      packed != 0, indexed != 0);
    return p.commitBytes == 0 ? 0 : p.at.end;
}

// Enable the streaming-commit slots alloc_device_large_buffers_gpu carved at the aux bottom (same
// offsets on every GPU): flags the legacy streams whose aux regions they overlap, and creates one
// lowest-priority stream per slot.
// The gpu-mops borrow window starts above them, which is what lets commits run while it is borrowed.
//
// LOWEST priority streams: during the gpu-mops borrow window the commit
// kernels saturate the SMs back-to-back; at default priority they starve the
// (light) mops kernels and stretch the whole window. Low priority makes the
// device dispatch mops first at each block boundary, so commits fill the true
// gaps instead of creating a queue in front of mops.
// A stream overlaps the slots by its full extent: no stream commits a contribution any more.
void configure_stream_commit_slots_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers->streamCommitSlots != 0) return;  // already configured
    const ubl::Layout &L = d_buffers->layout;
    const uint64_t slotBytes = d_buffers->streamCommitSlotBytes;
    const uint64_t nSlots = slotBytes == 0 ? 0 : (L.mopsBase - L.auxBase) / slotBytes;
    if (nSlots == 0) return;

    // The slot area overlaps legacy aux-trace regions (the first basic stream,
    // and the phase-B half or recursive streams it reaches). Overlapped first-GPU
    // streams are flagged: slot commits hold their selection mutexes while in
    // flight, so legacy work never runs on an overlapped region concurrently
    // with a slot commit, and the streams return to full rotation the moment
    // the slots go idle.
    uint32_t overlappedBasic = 0, overlappedRecursive = 0;
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        StreamData &sd = d_buffers->streamsData[i];
        // Where the carve put it (aliases included), relative to auxBase.
        const uint8_t *base = (const uint8_t *)d_buffers->gpuMemoryBuffer[d_buffers->gpus_g2l[sd.gpuId]];
        const uint64_t start = (uint64_t)((const uint8_t *)auxTraceFor(d_buffers, i) - base) - L.auxBase;
        const uint64_t end = start + sd.auxTraceCapacity * sizeof(Goldilocks::Element);
        sd.overlapsStreamCommitRegion = ubl::overlapsSlots(L, start, end);
        if (sd.overlapsStreamCommitRegion && d_buffers->gpus_g2l[sd.gpuId] == 0) {
            if (sd.recursive) overlappedRecursive++; else overlappedBasic++;
        }
    }

    // A stream belongs to the device current at creation. Restore the caller's device: this is a
    // library entry, it should not leave thread state changed under its caller.
    const uint64_t nAll = (uint64_t)d_buffers->n_gpus * nSlots;
    CHECKCUDAERR(cudaMallocHost((void **)&d_buffers->streamCommitAuxValues,
                                (size_t)nAll * PINNED_AUX_VALUES_MAX * sizeof(Goldilocks::Element)));
    CHECKCUDAERR(cudaMallocHost((void **)&d_buffers->streamCommitHost,
                                (size_t)nAll * STREAM_COMMIT_HOST_WORDS * sizeof(uint64_t)));
    CHECKCUDAERR(cudaMallocHost((void **)&d_buffers->streamCommitUpperHost,
                                (size_t)nAll * CM1_UPPER_LEVEL_MAX_WORDS * sizeof(uint64_t)));
    d_buffers->streamCommitStreams = (cudaStream_t *)malloc(nAll * sizeof(cudaStream_t));
    d_buffers->streamCommitRegions = new DeviceCommitBuffers::SlotRegion[d_buffers->n_gpus];
    int prevDevice = 0;
    CHECKCUDAERR(cudaGetDevice(&prevDevice));
    for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
        CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[g]));
        int leastPriority = 0, greatestPriority = 0;
        CHECKCUDAERR(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
        for (uint64_t j = 0; j < nSlots; j++)
            CHECKCUDAERR(cudaStreamCreateWithPriority(&d_buffers->streamCommitStreams[g * nSlots + j],
                                                      cudaStreamNonBlocking, leastPriority));
    }
    CHECKCUDAERR(cudaSetDevice(prevDevice));
    // Set last: the count is the enable flag readers check.
    d_buffers->streamCommitSlots = nSlots;

    zklog.info("Streaming-commit slots: " + std::to_string(nSlots) + " per GPU x " +
               std::to_string(slotBytes >> 20) + " MB (derived), floor at " +
               std::to_string(L.auxBase / (1024.0 * 1024.0 * 1024.0)) +
               " GB (overlapping " + std::to_string(overlappedBasic) + " basic + " +
               std::to_string(overlappedRecursive) + " recursive streams on each GPU; the layout is the same on all)");
}

// Shared hold of a GPU's legacy streams whose aux regions overlap its slot area: the FIRST
// in-flight slot commit there sets every overlapped stream's `slotHeld` (only if the stream is
// idle/drained); the LAST clears them. While held, the reserve paths skip them, so no legacy work ever touches an overlapped region concurrently with a slot commit
// -- and the streams return to full rotation as soon as the GPU's slots go idle.
// Caller holds the GPU's region mutex.
static bool streamCommitClaimRegionLocked(DeviceCommitBuffers *d_buffers, uint32_t gl) {
    DeviceCommitBuffers::SlotRegion &r = d_buffers->streamCommitRegions[gl];
    if (r.inFlight != 0) return true;
    const uint32_t gpuId = d_buffers->my_gpu_ids[gl];
    std::vector<uint32_t> held;
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        StreamData &sd = d_buffers->streamsData[i];
        if (!sd.overlapsStreamCommitRegion || sd.gpuId != gpuId) continue;
        bool ok = sd.mutex_stream_selection.try_lock();
        if (ok) {
            // Selected streams stay locked by their owner, so a successful
            // try_lock means unselected -- but kernels may still be draining.
            bool drained = sd.status == 2 && cudaEventQuery(sd.end_event) == cudaSuccess;
            ok = sd.status == 0 || sd.status == 3 || drained;
            // Under the lock: a reserve path that takes it next sees the flag.
            if (ok) sd.slotHeld.store(true, std::memory_order_release);
            sd.mutex_stream_selection.unlock();
        }
        if (!ok) {
            for (uint32_t j : held) d_buffers->streamsData[j].slotHeld.store(false, std::memory_order_release);
            return false;
        }
        held.push_back(i);
    }
    return true;
}

// Enter a slot commit on GPU `gl`: not quiesced (first GPU only), and the overlapped region
// claimed. Waits up to 60 s, then -20/-21. The wait polls every ms because an overlapped stream
// frees without a notify.
// `gen` is the slot area's generation, stable until this commit releases the region.
static int streamCommitEnter(DeviceCommitBuffers *d_buffers, uint32_t gl, uint32_t *gen) {
    DeviceCommitBuffers::SlotRegion &r = d_buffers->streamCommitRegions[gl];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    std::unique_lock<std::mutex> lk(r.mutex);
    for (;;) {
        const bool quiesced = gl == 0 && d_buffers->streamCommitQuiesced.load(std::memory_order_acquire) != 0;
        if (!quiesced && streamCommitClaimRegionLocked(d_buffers, gl)) {
            r.inFlight++;
            *gen = r.gen;
            return 0;
        }
        if (std::chrono::steady_clock::now() >= deadline) return quiesced ? -20 : -21;
        r.cv.wait_for(lk, std::chrono::milliseconds(1));
    }
}

static void streamCommitReleaseRegion(DeviceCommitBuffers *d_buffers, uint32_t gl) {
    DeviceCommitBuffers::SlotRegion &r = d_buffers->streamCommitRegions[gl];
    std::lock_guard<std::mutex> lk(r.mutex);
    if (--r.inFlight == 0) {
        ++r.gen;
        const uint32_t gpuId = d_buffers->my_gpu_ids[gl];
        for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
            StreamData &sd = d_buffers->streamsData[i];
            if (sd.overlapsStreamCommitRegion && sd.gpuId == gpuId)
                sd.slotHeld.store(false, std::memory_order_release);
        }
        r.cv.notify_all();
    }
}

static void streamCommitSetQuiesced(DeviceCommitBuffers *d_buffers, uint32_t v) {
    if (d_buffers->streamCommitRegions == nullptr) {
        d_buffers->streamCommitQuiesced.store(v, std::memory_order_release);
        return;
    }
    DeviceCommitBuffers::SlotRegion &r = d_buffers->streamCommitRegions[0];
    std::lock_guard<std::mutex> lk(r.mutex);
    d_buffers->streamCommitQuiesced.store(v, std::memory_order_release);
    if (v == 0) r.cv.notify_all();
}

// Whether this air's host rows are packed: packing info alone is not enough, the run must write
// packed traces too (options.packed). Same test as the proof path's upload size.
static bool slotAirPacked(const DeviceCommitBuffers *d, const AirInstanceInfo *aii) {
    return d->packedTrace && aii != nullptr && aii->is_packed;
}

// The column widths a slot reads the rows with: the packing, or for an unpacked air the identity
// packing (64 bits per column, one word each). Stable references: the plans cache them.
static const std::vector<uint64_t> &slotWidthsFor(AirInstanceInfo *aii, uint64_t airgroupId, uint64_t airId,
                                                  uint64_t nCols, bool packed) {
    if (packed && !aii->unpack_info_host.empty()) return aii->unpack_info_host;
    static std::mutex idwMtx;
    static std::map<std::pair<uint64_t,uint64_t>, std::vector<uint64_t>> idw;
    std::lock_guard<std::mutex> lk(idwMtx);
    auto &v = idw[{airgroupId, airId}];
    if (v.empty()) v.assign(nCols, 64);
    return v;
}

static uint64_t slotWordsPerRow(const AirInstanceInfo *aii, uint64_t nCols, bool packed) {
    return (packed && !aii->unpack_info_host.empty()) ? aii->num_packed_words : nCols;
}

// How the slot's hints and scatter read the packed rows, from the setup alone. Shared with the
// warm-up, which must build the same cached programs the commit would.
static MulPackedLayout slotPackedLayout(AirInstanceInfo *aii, uint64_t airgroupId, uint64_t airId,
                                        uint64_t nCols, bool packed) {
    MulPackedLayout L;
    L.widths      = &slotWidthsFor(aii, airgroupId, airId, nCols, packed);
    L.wordsPerRow = slotWordsPerRow(aii, nCols, packed);
    if (packed && aii->d_col_source != nullptr) {    // indexed: columns may live in the table
        L.colSource = &aii->col_source_host;
        L.colLane   = aii->col_lane_host.empty() ? nullptr : &aii->col_lane_host;
        L.indexBits = aii->index_bits;
        L.lanes     = aii->lanes;
    }
    return L;
}

static void slotMulLayout(AirInstanceInfo *aii, uint64_t airgroupId, uint64_t airId, uint64_t nCols,
                          bool packed, const SlotHintPlan *hintPlan, MulStreamCtx &mulCtx) {
    mulCtx.layout   = slotPackedLayout(aii, airgroupId, airId, nCols, packed);
    mulCtx.hintPlan = hintPlan;
    if (mulCtx.layout.indexed()) {
        mulCtx.wordsPerEntry = aii->words_per_entry;
        mulCtx.numEntries    = aii->num_entries;
    }
}

// Whether slot `j` of `gpu` already holds these packed const pols expanded in `buf`; records them if
// not. The scratch outlives the commit; a setup's packed const pols never change in place.
struct SlotConstTag { const uint64_t *buf = nullptr; const void *setup = nullptr, *src = nullptr; uint32_t gen = 0; };
static std::mutex slotConstTagsMutex;
static std::map<std::pair<int, uint64_t>, SlotConstTag> &slotConstTags() {
    static std::map<std::pair<int, uint64_t>, SlotConstTag> tags;
    return tags;
}
static std::map<std::pair<int, uint64_t>, const void *> &slotLastSetup() {
    static std::map<std::pair<int, uint64_t>, const void *> last;
    return last;
}

// Forget the expansions on `gpuId` (-1: every GPU): the next buffers may reuse these addresses.
static void slotConstCacheClear(int gpuId) {
    std::lock_guard<std::mutex> lk(slotConstTagsMutex);
    auto eraseOnGpu = [gpuId](auto &m) {
        for (auto it = m.begin(); it != m.end();) it = (gpuId < 0 || it->first.first == gpuId) ? m.erase(it) : std::next(it);
    };
    eraseOnGpu(slotConstTags());
    eraseOnGpu(slotLastSetup());
}

// Every commit on slot j calls this: another air's commit area may overlap this air's scratch.
static void slotConstNoteCommit(int gpu, uint64_t j, const void *setupCtx) {
    std::lock_guard<std::mutex> lk(slotConstTagsMutex);
    const void *&last = slotLastSetup()[{gpu, j}];
    if (last == setupCtx) return;
    last = setupCtx;
    slotConstTags().erase({gpu, j * 2});
    slotConstTags().erase({gpu, j * 2 + 1});
}

static bool slotConstCached(int gpu, uint64_t j, const uint64_t *buf, const void *setupCtx,
                            const void *packedConst, bool custom, uint32_t gen) {
    using Tag = SlotConstTag;
    std::lock_guard<std::mutex> lk(slotConstTagsMutex);
    // The const and the custom-commit scratches of a slot keep separate tags.
    Tag &t = slotConstTags()[{gpu, j * 2 + (custom ? 1 : 0)}];
    if (t.buf == buf && t.setup == setupCtx && t.src == packedConst && t.gen == gen) return true;
    t = Tag{buf, setupCtx, packedConst, gen};
    return false;
}

// Expand bit-packed fixed columns (const pols, or the first fixed custom commit) into slot j's
// scratch `dst`, unless it already holds them. `gen`: the slot area's generation (streamCommitEnter).
static void slotExpandFixed(int gpu, uint64_t j, bool custom, uint64_t *dst, gl64_t *packed, uint64_t nCols,
                            uint64_t nRows, const void *setupCtx, uint32_t gen, cudaStream_t stream,
                            TimerGPU &timer) {
    if (slotConstCached(gpu, j, dst, setupCtx, packed, custom, gen)) return;
    unpack_fixed((uint64_t *)packed, (uint64_t *)(packed + 1), (uint64_t *)(packed + 1 + nCols), dst, nCols, nRows,
                 stream, timer);
    CHECKCUDAERR(cudaGetLastError());
}

// Width of the first fixed custom commit, the one a slot serves (MUL_SLOT_CUSTOM_OK).
static uint64_t slotCustomWidth(const StarkInfo &si) {
    return si.mapSectionsN.at(si.customCommits[0].name + "0");
}

struct SlotCommitCtx {
    const MulInsnDev *prog = nullptr;
    const SlotHintOp *ops = nullptr;
    uint32_t          nOps = 0;
    uint64_t         *side = nullptr;
    const uint32_t   *destCols = nullptr, *destSlots = nullptr;
    uint32_t          nDest = 0;
    const uint64_t   *constPols = nullptr;
    const uint64_t   *customPols = nullptr;     // first fixed custom commit, when a hint reads it
    uint64_t         *dVals = nullptr;          // device copy, at the tail of `side`
    const uint64_t   *hVals = nullptr;          // pinned source for it
    const uint64_t   *dTable = nullptr;         // an INDEXED air's instruction table, for the hints
    uint64_t          wordsPerEntry = 0, numEntries = 0, indexBits = 0;
    uint64_t          nVals = 0, nRows = 0;
    SlotHintValOffsets valOff{};
    MulStreamCtx     *mul = nullptr;            // null when this air feeds no prover-owned table
};

static void slotCommitHook(const uint64_t *dPacked, const StreamCommitDims &dims,
                           cudaStream_t stream, void *user) {
    SlotCommitCtx *c = (SlotCommitCtx *)user;
    if (c == nullptr) return;
    if (c->dVals != nullptr && c->hVals != nullptr && c->nVals != 0)
        CHECKCUDAERR(cudaMemcpyAsync(c->dVals, c->hVals, c->nVals * sizeof(uint64_t),
                                     cudaMemcpyHostToDevice, stream));
    if (c->nOps != 0)
        // `dPacked` is the transposed copy when colMajorForHook; both readers must agree.
        slotHintEvalLaunch(c->prog, c->ops, c->nOps, dPacked, dims.wordsPerRow,
                           dims.colMajorForHook, c->dTable, c->wordsPerEntry, c->numEntries,
                           c->indexBits, c->constPols, c->customPols,
                           c->dVals, c->valOff, c->side, c->nRows, stream);
    // Inline on the commit stream: the device is saturated, so a separate stream gains nothing.
    // The counts are final once the scatter is enqueued (the fold waits on its event), so the
    // commit counts (mul_commit_count) here, not after its LDE and Merkle tree.
    if (c->mul != nullptr) {
        mulStreamHook(dPacked, dims, stream, c->mul);
        mul_note_commit();
    }
}

static void slotCommitChunkHook(uint64_t *dst, uint32_t c0, uint32_t cc, uint64_t nRows,
                                cudaStream_t stream, void *user) {
    SlotCommitCtx *c = (SlotCommitCtx *)user;
    if (c == nullptr || c->nDest == 0) return;
    slotHintPatchLaunch(dst, c0, cc, nRows, 0, c->nRows, c->side, c->destCols, c->destSlots,
                        c->nDest, stream);
}

// Commit a bit-packed witness on streaming-commit slot `slotIdx` (global: slot j of GPU gl):
// upload, chunked unpack+LDE+sponge absorb, node reduction, root (4 u64) to `root`.
// Poseidon1/Poseidon2 arity 4 or blake3 arity 2 (family checked here, arity by the caller).
// Synchronous; safe to call concurrently on distinct slots, and while the
// first GPU's buffer is borrowed by gpu-mops (touches only the slot).
//
// Indexed airs are supported: the compact-row descriptor and the uploaded
// instruction table are read from that GPU's AirInstanceInfo (separate
// cudaMalloc'd allocations, so the gpu-mops borrow of gpuMemoryBuffer[0] does
// not disturb them) -- hence airgroupId/airId.
//
// Returns 0 on success, negative on misuse or refusal. The quiesce (first GPU) and the
// overlapped region are waited out (up to 60 s, then -20/-21); there is no other commit
// path, so the caller treats any refusal as an error.
int64_t commit_witness_streaming_gpu(void *d_buffers_, uint64_t slotIdx,
                                     uint64_t instanceId, uint64_t airgroupId, uint64_t airId,
                                     void *packed, uint64_t nBits, uint64_t nBitsExt,
                                     uint64_t nCols, uint64_t wordsPerRow,
                                     void *colWidths, void *root, void *params_) {
    if (d_buffers_ == nullptr) return -10;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers->streamCommitSlots == 0) return -11;
    if (slotIdx >= (uint64_t)d_buffers->n_gpus * d_buffers->streamCommitSlots) return -12;
    // Global slot index: slot `j` of GPU `gl`.
    const uint32_t gl = (uint32_t)(slotIdx / d_buffers->streamCommitSlots);
    const uint64_t j = slotIdx % d_buffers->streamCommitSlots;
    const int gpu = (int)d_buffers->my_gpu_ids[gl];
    // The slot pipeline has kernels for Poseidon1 and Poseidon2 W=16 (arity 4) and blake3
    // (arity 2) -- the caller checks the arity, this checks the family.
    const HashFamily scFamily = get_hash_family();
    if (scFamily != HashFamily::Poseidon1 && scFamily != HashFamily::Poseidon2 &&
        scFamily != HashFamily::Blake3) return -15;

    StreamCommitDims dims{nBits, nBitsExt, nCols, wordsPerRow};

    // Indexed descriptor from this GPU's AirInstanceInfo (d_col_source is set
    // at setup from PackedInfo; d_instr_table arrives per program via
    // register_instruction_table). Both live outside the unified buffer.
    const uint8_t *dColSource = nullptr;
    const uint8_t *dColLane = nullptr;
    const uint64_t *dTable = nullptr;
    AirInstanceInfo *aii = nullptr;
    auto it = d_buffers->air_instances.find({airgroupId, airId});
    if (it != d_buffers->air_instances.end()) {
        auto pit = it->second.find("basic");
        if (pit != it->second.end() && pit->second.size() > gl) aii = pit->second[gl];
    }
    // The indexed descriptor and the packing widths only describe packed host rows.
    const bool packedAir = slotAirPacked(d_buffers, aii);
    if (packedAir && aii->d_col_source != nullptr) {
        if (aii->d_instr_table == nullptr) {
            // Indexed air with no table yet: the plain walk would decode the compact
            // rows as full ones, so refuse rather than emit a wrong root. Distinct
            // from -14 so the caller surfaces it.
            zklog.error("commit_witness_streaming: air (" + std::to_string(airgroupId) + "," +
                        std::to_string(airId) + ") is indexed but no instruction table is "
                        "registered; call register_instruction_table first");
            return -16;
        }
        dColSource = aii->d_col_source;
        dColLane = aii->d_col_lane;
        dTable = aii->d_instr_table;
        dims.indexBits = aii->index_bits;
        dims.wordsPerEntry = aii->words_per_entry;
        dims.numEntries = aii->num_entries;
        dims.lanes = aii->lanes;
    }

    const StreamCommitHash scHash = streamCommitHashFor(scFamily);
    // A GPU-witness air has no host trace: `packed` holds its kernel's INPUTS. The kernel writes
    // the packed rows straight into the slot; otherwise the commit would hash the inputs.
    GpuWitnessAirReg gwRegCopy;
    const GpuWitnessAirReg *gwReg = gpu_witness_for(d_buffers, airgroupId, airId, &gwRegCopy) ? &gwRegCopy : nullptr;
    // The same layout the slot sizing took, so this air's scratch fits behind its commit area.
    const SlotAirPlan slot = slotAirPlanCached(aii != nullptr ? aii->setupCtx : nullptr, airgroupId, airId, nBits,
                                               nBitsExt, nCols, wordsPerRow,
                                               gwReg != nullptr ? gwReg->inputBytesMax : 0, packedAir,
                                               dColSource != nullptr);
    if (slot.commitBytes == 0 || slot.commitBytes > d_buffers->streamCommitSlotBytes) return -13;

    // Transpose the packed rows once into the commit area's tail so the unpack and scatter read
    // column-major (coalesced). Decided before any work: it cannot be refused mid-commit.
    const uint64_t slotElems = slot.commitBytes / sizeof(Goldilocks::Element);
    dims.colMajorForHook = slot.tailBytes != 0 && streamCommitColMajorFits(dims, scHash, slotElems);

    if (nCols > STREAM_COMMIT_HOST_WIDTH_WORDS) return -1;
    // streamCommitPacked's own shape refusals, here: past this point the witness is consumed (a
    // zone staging freed, a released host buffer gone), so the commit must not refuse after it.
    if (const int64_t rc = streamCommitCheck(dims, dColSource, dColLane, dTable, scHash); rc != 0) return rc;
    uint32_t slotGen = 0;
    if (const int enterRc = streamCommitEnter(d_buffers, gl, &slotGen); enterRc != 0) return enterRc;
    // Every return below must drain the slot's stream first: once released, legacy streams may write the slot.
    auto releaseRegion = [&] {
        const cudaError_t drain = cudaStreamSynchronize(d_buffers->streamCommitStreams[slotIdx]);
        if (drain != cudaSuccess)
            zklog.error("commit_witness_streaming: draining slot " + std::to_string(slotIdx) + ": " +
                        std::string(cudaGetErrorString(drain)));
        streamCommitReleaseRegion(d_buffers, gl);
    };
    uint64_t *hRoot = d_buffers->streamCommitHost + slotIdx * STREAM_COMMIT_HOST_WORDS;
    uint64_t *hWidths = hRoot + STREAM_COMMIT_HOST_ROOT_WORDS;
    void *hGw = (void *)(hWidths + STREAM_COMMIT_HOST_WIDTH_WORDS);

    cudaSetDevice(gpu);
    gl64_t *slotBase = d_buffers->gpuMemoryBuffer[gl] +
                       ubl::slotOffset(d_buffers->layout, d_buffers->streamCommitSlotBytes, j) / sizeof(Goldilocks::Element);
    slotConstNoteCommit(gpu, j, aii != nullptr ? aii->setupCtx : nullptr);
    // This air's scratch part `name`, at its planned offset; past the plan is a sizing bug, so fatal.
    auto slotScratch = [&](const char *name, uint64_t off, uint64_t plannedBytes, uint64_t elems) -> uint64_t * {
        const uint64_t bytes = elems * sizeof(uint64_t);
        if (bytes > plannedBytes || off + bytes > d_buffers->streamCommitSlotBytes) {
            zklog.error("commit_witness_streaming: " + std::string(name) + "." + std::to_string(j) + " of air " +
                        std::to_string(airgroupId) + "/" + std::to_string(airId) + " needs " + std::to_string(bytes) +
                        " B at offset " + std::to_string(off) + " but the plan gives " + std::to_string(plannedBytes) +
                        " B in a " + std::to_string(d_buffers->streamCommitSlotBytes) + " B slot");
            exitProcess();
        }
        return (uint64_t *)((uint8_t *)slotBase + off);
    };
    // The hook runs between the upload and the chunk loop, the only window where the whole
    // witness is readable. Own timer so slot commits show up in the phase's kernel accounting.
    TimerGPU timer(d_buffers->streamCommitStreams[slotIdx]);
    MulStreamCtx mulCtx{};
    SlotCommitCtx slotCtx{};
    StreamCommitHook hook = nullptr;
    StreamCommitChunkHook chunkHook = nullptr;
    const uint64_t nRowsSlot = 1ull << dims.nBits;
    StepsParams *params = (StepsParams *)params_;

    // Publics and the three value pools, packed consecutively into one host window (the slot has
    // no aux trace). Offsets must come from THIS packing, not mapOffsets: a uniform term's
    // `sectionOffset` is a flat index into its own pool.
    const uint64_t *hVals = nullptr;
    uint64_t nVals = 0, offPublics = 0, offProofValues = 0, offAirgroupValues = 0, offAirValues = 0;
    if (aii != nullptr && aii->setupCtx != nullptr && params != nullptr) {
        const StarkInfo &si = aii->setupCtx->starkInfo;
        const uint64_t n = si.nPublics + si.proofValuesSize + si.airgroupValuesSize + si.airValuesSize;
        if (n > 0 && n <= PINNED_AUX_VALUES_MAX) {
            Goldilocks::Element *h = d_buffers->streamCommitAuxValues + slotIdx * PINNED_AUX_VALUES_MAX;
            uint64_t o = 0;
            auto put = [&](void *src, uint64_t k) {
                if (k) { memcpy(h + o, src, k * sizeof(Goldilocks::Element)); o += k; }
            };
            put(params->publicInputs, si.nPublics);
            put(params->proofValues, si.proofValuesSize);
            put(params->airgroupValues, si.airgroupValuesSize);
            put(params->airValues, si.airValuesSize);
            hVals = (const uint64_t *)h;
            nVals = n;
            offProofValues    = si.nPublics;
            offAirgroupValues = si.nPublics + si.proofValuesSize;
            offAirValues      = si.nPublics + si.proofValuesSize + si.airgroupValuesSize;
        }
    }

    // witness_calc hints: evaluated from the packed rows into a side buffer and patched over each
    // chunk before its LDE. An air whose hints cannot be expressed here must refuse the slot.
    SlotHintPlanDev hintDev{};
    uint64_t *dSide = nullptr;
    uint32_t nHintOps = 0;
    const SlotHintPlan *hintPlan = nullptr;
    if (aii != nullptr && aii->setupCtx != nullptr) {
        // An unpacked air reads its rows with the identity packing, as the scatter does.
        hintPlan = &slotHintPlanFor(*aii->setupCtx, airgroupId, airId,
                                    slotPackedLayout(aii, airgroupId, airId, nCols, packedAir));
        if (!hintPlan->ok) {
            static std::once_flag once;
            std::call_once(once, [&] {
                zklog.info("commit_witness_streaming: air " + std::to_string(airgroupId) + "/"
                           + std::to_string(airId) + " has witness_calc hints a slot cannot run ("
                           + hintPlan->why + "); refusing the slot");
            });
            releaseRegion();
            return -14;
        }
        nHintOps = (uint32_t)hintPlan->ops.size();
        if (nHintOps != 0) {
            hintDev = slotHintPlanDevice(*hintPlan, airgroupId, airId, gpu);
            if (!hintDev.ready) { releaseRegion(); return -14; }
        }
    }
    // One scratch part for the hint columns and the value window: same lifetime.
    if (nHintOps != 0 || nVals != 0) {
        dSide = slotScratch("slot.side", slot.at.sideOff, slot.sideBytes, (uint64_t)hintDev.nDest * nRowsSlot + nVals);
    }

    MulAcc *mulAcc = aii != nullptr ? mulAccOnGpu(gpu) : nullptr;
    // Packing layout for the scatter; an unpacked air is the identity packing (64 bits per column).
    if (aii != nullptr) slotMulLayout(aii, airgroupId, airId, nCols, packedAir, hintPlan, mulCtx);

    bool needsCount = false, countReadsCustom = false;
    if (aii != nullptr && aii->setupCtx != nullptr && !mulDecoders().empty()) {
        const MulPlan &p = mulPlanFor(*aii->setupCtx, airgroupId, airId);
        needsCount = !p.jobs.empty();
        countReadsCustom = needsCount && (p.srcMask & (1u << MUL_SRC_CUSTOM)) != 0;
        // If this air feeds a prover-owned table it MUST be counted here, or the root is valid
        // and the multiplicities silently wrong. Jobs that read what a slot does not hold refuse it.
        if (needsCount && !mulPlanStreamable(p)) {
            static std::once_flag once;
            std::call_once(once, [&] {
                zklog.info("commit_witness_streaming: air " + std::to_string(airgroupId) + "/"
                           + std::to_string(airId) + " cannot be counted on a slot (reads "
                           + mulSrcMaskNames(p.srcMask) + "); refusing the slot");
            });
            releaseRegion();
            return -14;
        }
        // The scatter must also be able to read the packed rows (a slot never materialises cm1).
        // Decided here: the hook cannot refuse once the commit is under way.
        if (needsCount && !mulPackedProgramFor(p, mulCtx, airgroupId, airId, gpu).ok) {
            static std::once_flag once;
            std::call_once(once, [&] {
                zklog.info("commit_witness_streaming: air " + std::to_string(airgroupId) + "/"
                           + std::to_string(airId) + " cannot scatter from the packed rows; "
                           "refusing the slot");
            });
            releaseRegion();
            return -23;
        }
    }
    if (needsCount && (mulAcc == nullptr || !constPolsResident(aii))) {
        releaseRegion();
        return -22;  // countable but no accumulator / const pols on this device
    }
    // Hints and the scatter must not run against a null value window.
    if ((nHintOps != 0 || needsCount) && aii->setupCtx != nullptr && hVals == nullptr) {
        const StarkInfo &si = aii->setupCtx->starkInfo;
        const uint64_t n = si.nPublics + si.proofValuesSize + si.airgroupValuesSize + si.airValuesSize;
        if (n != 0) {
            zklog.error("commit_witness_streaming: air " + std::to_string(airgroupId) + "/" + std::to_string(airId)
                        + (n > PINNED_AUX_VALUES_MAX ? " has more values than PINNED_AUX_VALUES_MAX"
                                                     : " has values but no StepsParams"));
            releaseRegion();
            return -14;
        }
    }

    // The const pols, unpacked into a slot scratch: d_constPols is BIT-PACKED behind a header, and
    // must never be handed to a consumer as field elements.
    const uint64_t *dConstUnpacked = nullptr;
    // Only for an air that reads them: an air that feeds no prover-owned table and has no hints
    // would pay a full unpack for nothing.
    const bool wantConst = (needsCount || nHintOps != 0)
                        && aii != nullptr && constPolsResident(aii);
    if (wantConst) {
        const uint64_t nConst = aii->setupCtx->starkInfo.nConstants;
        if (nConst > 0) {
            uint64_t *dConst = slotScratch("slot.const", slot.at.constOff, slot.constBytes, nConst * nRowsSlot);
            // A slot's scratch keeps the last air it expanded while the region stays held: consecutive
            // instances of one air unpack once. Ordered by the slot's own stream, which alone uses it.
            slotExpandFixed(gpu, j, false, dConst, basicConstPols(d_buffers, gl, aii), nConst,
                            nRowsSlot, aii->setupCtx, slotGen, d_buffers->streamCommitStreams[slotIdx], timer);
            dConstUnpacked = dConst;
        }
    }

    // The first fixed custom commit, when a hint or the scatter reads it: unpacked into a slot
    // scratch like the const pols (its small domain only; rebuildCustomCommitsFixed also extends).
    const uint64_t *dCustomUnpacked = nullptr;
    if (countReadsCustom || (hintPlan != nullptr && hintPlan->readsCustom)) {
        const StarkInfo &si = aii->setupCtx->starkInfo;
        if (aii->customPolsPackedWords == 0 || si.customCommits.empty()) {
            releaseRegion();
            return -22;  // reads a custom commit this device does not hold
        }
        const uint64_t w = slotCustomWidth(si);
        uint64_t *dCustom = slotScratch("slot.custom", slot.at.customOff, slot.customBytes, w * nRowsSlot);
        slotExpandFixed(gpu, j, true, dCustom, basicCustomPols(d_buffers, gl, aii), w, nRowsSlot,
                        aii->setupCtx, slotGen, d_buffers->streamCommitStreams[slotIdx], timer);
        dCustomUnpacked = dCustom;
    }

    // needsCount implies an accumulator and const pols (refused with -22 above otherwise).
    if (needsCount) {
        mulCtx.setupCtx = aii->setupCtx;
        mulCtx.airgroupId = airgroupId;
        mulCtx.airId = airId;
        mulCtx.acc = mulAcc->d_acc;
        mulCtx.oob = mulOob(gpu);
        mulCtx.dTable = dTable;
        mulCtx.packedColMajor = dims.colMajorForHook ? 1u : 0u;
        mulCtx.constPols = dConstUnpacked;
        mulCtx.customPols = dCustomUnpacked;
        mulCtx.dVals = (dSide != nullptr && nVals != 0)
                     ? dSide + (size_t)hintDev.nDest * nRowsSlot : nullptr;
        mulCtx.valOff = SlotHintValOffsets{offPublics, offProofValues, offAirgroupValues, offAirValues};
        mulCtx.hintSide      = dSide;
        mulCtx.timer         = &timer;
        slotCtx.mul = &mulCtx;
    }

    if (slotCtx.mul != nullptr || nHintOps != 0) {
        slotCtx.prog = hintDev.prog;
        slotCtx.ops = nHintOps ? hintPlan->ops.data() : nullptr;
        slotCtx.nOps = nHintOps;
        slotCtx.side = dSide;
        slotCtx.destCols = hintDev.destCols;
        slotCtx.destSlots = hintDev.destSlots;
        slotCtx.nDest = hintDev.nDest;
        slotCtx.constPols = dConstUnpacked;
        slotCtx.customPols = dCustomUnpacked;
        slotCtx.dVals = (dSide != nullptr && nVals != 0)
                      ? dSide + (size_t)hintDev.nDest * nRowsSlot : nullptr;
        slotCtx.hVals = hVals;
        slotCtx.nVals = nVals;
        slotCtx.nRows = nRowsSlot;
        slotCtx.valOff = SlotHintValOffsets{offPublics, offProofValues, offAirgroupValues, offAirValues};
        slotCtx.dTable = dTable;
        slotCtx.wordsPerEntry = dims.wordsPerEntry;
        slotCtx.numEntries = dims.numEntries;
        slotCtx.indexBits = dims.indexBits;
        hook = slotCommitHook;
        if (hintDev.nDest != 0) chunkHook = slotCommitChunkHook;
    }

    // A witness staged ahead (stage_witness_gpu) is sourced from the zone, and its span freed.
    // Claimed only after every early return above, so a refused commit leaves it to the reset.
    const void *packedSrc = packed;
    int stagedSlot = -1;

    uint64_t *dPacked = (uint64_t *)slotBase + SC_MAX_COLS;   // where streamCommitPacked reads the rows
    const uint64_t packedWords = nRowsSlot * dims.wordsPerRow;
    if (gwReg != nullptr) {
        StepsParams *gwParams = (StepsParams *)params_;
        if (gwParams == nullptr || packed == nullptr) {
            zklog.error("gpu witness: air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                        " instance " + std::to_string(instanceId) + " has a registered kernel but no host "
                        "inputs (params " + std::string(gwParams ? "set" : "null") + ", trace " +
                        std::string(packed ? "set" : "null") + "): the witness side treated it as a "
                        "host-filled air. Is gpu_witness_airs declared for this run?");
            exitProcess();
        }
        if ((gwReg->emits == GPU_WITNESS_PACKED_CM1) != packedAir) {
            zklog.error("gpu witness: air " + std::to_string(airgroupId) + ":" +
                        std::to_string(airId) + " packing disagrees with its kernel");
            exitProcess();
        }
        const uint64_t nOps = gwParams->witnessOps;
        if (nOps == 0 || gwReg->bytesPerOp == 0) {
            zklog.error("gpu witness: air " + std::to_string(airgroupId) + ":" +
                        std::to_string(airId) + " reached a slot commit with no operations");
            exitProcess();
        }
        const uint64_t inputBytes = nOps * gwReg->bytesPerOp;
        const uint64_t inputWords = (inputBytes + sizeof(gl64_t) - 1) / sizeof(gl64_t);
        // The inputs ride in the commit area's tail, untouched before the commit on the same stream.
        if (SC_MAX_COLS + packedWords + inputWords > slotElems) {
            zklog.error("gpu witness: air " + std::to_string(airgroupId) + ":" + std::to_string(airId) +
                        " does not fit a streaming slot with its inputs");
            exitProcess();
        }
        void *dOps = (void *)((uint64_t *)slotBase + slotElems - inputWords);
        cudaStream_t gwStream = d_buffers->streamCommitStreams[slotIdx];
        timer.startCategory("GW_INPUT_H2D");
        // Through the slot's pinned bounce (free: the previous commit synced this stream), since a
        // pageable copy blocks behind the copy engine.
        const void *gwSrc = packed;
        if (inputBytes <= STREAM_COMMIT_HOST_GW_BYTES) {
            memcpy(hGw, packed, inputBytes);
            gwSrc = hGw;
        }
        CHECKCUDAERR(cudaMemcpyAsync(dOps, gwSrc, inputBytes, cudaMemcpyHostToDevice, gwStream));
        timer.stopCategory("GW_INPUT_H2D");
        timer.startCategory("GW_MEMSET");
        CHECKCUDAERR(cudaMemsetAsync(dPacked, 0, packedWords * sizeof(uint64_t), gwStream));
        timer.stopCategory("GW_MEMSET");
        timer.startCategory("GW_KERNEL");
        const int gwRc = gwReg->fill((const void *)dOps, nOps, dPacked,
                                     gpu, (void *)gwStream);
        if (gwRc != 0) {
            // The kernel's own failure: hand it to the caller's cancellation, not a process exit.
            zklog.error("gpu witness: air " + std::to_string(airgroupId) + ":" +
                        std::to_string(airId) + " kernel returned " + std::to_string(gwRc));
            timer.stopCategory("GW_KERNEL");
            releaseRegion();
            return -24;
        }
        timer.stopCategory("GW_KERNEL");
        packedSrc = (const void *)dPacked;
    }

    // A prover-owned virtual table: its rows come from the device accumulator, as in the legacy
    // commit (row-major, one word per column). After every refusal: the export folds across GPUs.
    const bool exported = gwReg == nullptr && aii != nullptr && !aii->is_packed &&
                          mul_export_to_trace(mulAirKey(airgroupId, airId), gpu, dPacked, nRowsSlot, nCols,
                                              d_buffers->streamCommitStreams[slotIdx]);
    if (exported) packedSrc = (const void *)dPacked;

    PrefetchZone *zone = d_buffers->prefetchArmed ? &d_buffers->prefetchZones[gl] : nullptr;
    if (gwReg == nullptr && !exported && zone != nullptr) {
        const uint64_t packedBytes = nRowsSlot * dims.wordsPerRow * sizeof(Goldilocks::Element);
        std::lock_guard<std::mutex> lk(zone->mutex);
        stagedSlot = prefetchFindSpanLocked(*zone, instanceId);
        if (stagedSlot >= 0 && zone->traceBytes[stagedSlot] != packedBytes) stagedSlot = -1;
        if (stagedSlot >= 0) {
            packedSrc = (const void *)prefetchUnitBase(d_buffers, *zone, stagedSlot);
            // Wait for the upload: the id is published under the lock but the H2D is async, and
            // this commit can already be running while the staging is mid-copy.
            CHECKCUDAERR(cudaStreamWaitEvent(d_buffers->streamCommitStreams[slotIdx],
                                             zone->ready[stagedSlot], 0));
        }
        // -2 = in use: the read outlives this lock, and release_staged_witness matches by id.
        // Marks the whole span, or a tail could be freed out from under the head.
        if (stagedSlot >= 0) prefetchMarkSpanLocked(*zone, stagedSlot, -2);
    }

    // Null `packed` means the caller released the host buffer after staging; no staging found
    // leaves nothing to read.
    if (packedSrc == nullptr) {
        zklog.error("commit_witness_streaming: air " + std::to_string(airgroupId) + "/" +
                    std::to_string(airId) + " instance " + std::to_string(instanceId) +
                    " has no host trace and no staging in gpu " + std::to_string(gpu) + "'s prefetch zone");
        releaseRegion();
        return -17;
    }

    // Land the rows in the slot first, so a zone staging can be freed once the copy is enqueued
    // (the drained event orders the next staging).
    if (packedSrc != (const void *)dPacked) {
        cudaStream_t st = d_buffers->streamCommitStreams[slotIdx];
        const uint64_t bytes = packedWords * sizeof(uint64_t);
        timer.startCategory("H2D_COPY");
        if (stagedSlot >= 0) {
            CHECKCUDAERR(cudaMemcpyAsync(dPacked, packedSrc, bytes, cudaMemcpyDeviceToDevice, st));
        } else {
            uploadOneChunkInFlight(dPacked, packedSrc, bytes, st);
        }
        timer.stopCategory("H2D_COPY");
        packedSrc = (const void *)dPacked;
    }
    if (stagedSlot >= 0) {
        std::lock_guard<std::mutex> lk(zone->mutex);
        prefetchRecordDrainedLocked(*zone, stagedSlot, d_buffers->streamCommitStreams[slotIdx]);
        prefetchFreeSpanLocked(*zone, stagedSlot);
        stagedSlot = -1;
    }

    // An air that scatters nothing holds no count back (a failed commit is fatal, see the caller).
    if (slotCtx.mul == nullptr) mul_note_commit();

    // Upper tree levels kept for the instance's proof (Cm1UpperTree), via the slot's pinned area.
    uint64_t upperWords = 0;
    uint64_t *hUpper = nullptr;
    if (aii != nullptr && aii->setupCtx != nullptr && d_buffers->streamCommitUpperHost != nullptr &&
        cm1UpperTreeEligible(aii->setupCtx->starkInfo, scHash)) {
        upperWords = streamCommitUpperWords(1ull << nBitsExt, CM1_UPPER_LEVEL);
        hUpper = d_buffers->streamCommitUpperHost + slotIdx * CM1_UPPER_LEVEL_MAX_WORDS;
    }

    TimerStartGPU(timer, STARK_GPU_COMMIT);
    memcpy(hWidths, colWidths, nCols * sizeof(uint64_t));
    int64_t rc = streamCommitPacked(slotBase, dims, hWidths, packedSrc,
                                    hRoot, d_buffers->streamCommitStreams[slotIdx],
                                    dColSource, dColLane, dTable, scHash,
                                    hook, hook ? (void *)&slotCtx : nullptr, &timer,
                                    chunkHook, chunkHook ? (void *)&slotCtx : nullptr,
                                    slotElems, hUpper, CM1_UPPER_LEVEL);
    TimerStopGPU(timer, STARK_GPU_COMMIT);
    if (rc == 0) memcpy(root, hRoot, STREAM_COMMIT_HOST_ROOT_WORDS * sizeof(uint64_t));
    if (rc == 0) {
        std::vector<uint64_t> upper;
        if (hUpper != nullptr) upper.assign(hUpper, hUpper + upperWords);   // empty when ineligible
        std::lock_guard<std::mutex> lk(d_buffers->cm1UpperMutex);
        if (upper.empty()) {
            d_buffers->cm1Upper.erase(instanceId);
        } else {
            Cm1UpperTree &e = d_buffers->cm1Upper[instanceId];
            e.airgroupId = airgroupId;
            e.airId = airId;
            memcpy(e.root, hRoot, sizeof(e.root));
            e.words = std::move(upper);
        }
    }
    closeStreamTimer(timer, instanceId, airgroupId, airId, false);
    releaseRegion();
    return rc;
}

// Build, before the phase, everything a slot commit would otherwise build on first use (NTT
// tables, hash constants, hint and scatter programs), and name the airs a slot will refuse, which
// would otherwise surface only at their first commit. The scratch is in the slot (slotAirPlan).
static void streamCommitWarmupOn(DeviceCommitBuffers *d_buffers, uint32_t gl, std::string &refused) {
    const int gpu = (int)d_buffers->my_gpu_ids[gl];
    CHECKCUDAERR(cudaSetDevice(gpu));
    NTTGoldilocksGPU::warmTables();
    streamCommitWarmConstants(streamCommitHashFor(get_hash_family()));
    for (uint64_t j = 0; j < d_buffers->streamCommitSlots; j++)
        mul_warm_stream_event(gpu, d_buffers->streamCommitStreams[gl * d_buffers->streamCommitSlots + j]);

    MulAcc *mulAcc = mulAccOnGpu(gpu);

    for (auto &air : d_buffers->air_instances) {
        auto pit = air.second.find("basic");
        if (pit == air.second.end() || pit->second.size() <= gl) continue;
        AirInstanceInfo *aii = pit->second[gl];
        if (aii == nullptr || aii->setupCtx == nullptr) continue;
        const uint64_t airgroupId = air.first.first, airId = air.first.second;
        StarkInfo &si = aii->setupCtx->starkInfo;
        auto cm1 = si.mapSectionsN.find("cm1");
        if (cm1 == si.mapSectionsN.end()) continue;
        const uint64_t nCols = cm1->second;
        const bool packed = slotAirPacked(d_buffers, aii);

        const uint64_t n = si.nPublics + si.proofValuesSize + si.airgroupValuesSize + si.airValuesSize;

        const SlotHintPlan &hintPlan = slotHintPlanFor(*aii->setupCtx, airgroupId, airId,
                                                       slotPackedLayout(aii, airgroupId, airId, nCols, packed));
        // The commit's refusals, in its order.
        const std::string tag = " " + std::to_string(airgroupId) + "/" + std::to_string(airId) + "@gpu"
                              + std::to_string(gpu);
        const bool hints = hintPlan.ok && !hintPlan.ops.empty();
        if (!hintPlan.ok) refused += tag + " (witness_calc hints: " + hintPlan.why + ")";
        SlotHintPlanDev hintDev{};
        if (hints) {
            hintDev = slotHintPlanDevice(hintPlan, airgroupId, airId, gpu);
            if (!hintDev.ready) refused += tag + " (hint program not on the device)";
        }

        bool counts = false, countReadsCustom = false;
        const MulPlan *p = mulDecoders().empty() ? nullptr : &mulPlanFor(*aii->setupCtx, airgroupId, airId);
        const bool needsCount = p != nullptr && !p->jobs.empty();
        if (needsCount && !mulPlanStreamable(*p)) {
            refused += tag + " (lookups read " + mulSrcMaskNames(p->srcMask) + ")";
        } else if (needsCount) {
            MulStreamCtx mulCtx{};
            slotMulLayout(aii, airgroupId, airId, nCols, packed, hintPlan.ok ? &hintPlan : nullptr, mulCtx);
            mulPlanDevice(*p, airgroupId, airId, gpu);
            counts = mulPackedProgramFor(*p, mulCtx, airgroupId, airId, gpu).ok;
            if (!counts) refused += tag + " (lookups cannot be read from the packed rows)";
            countReadsCustom = counts && (p->srcMask & (1u << MUL_SRC_CUSTOM)) != 0;
            if (mulAcc == nullptr || !constPolsResident(aii))
                refused += tag + " (no accumulator or const pols on this gpu)";
        }
        if ((hints || needsCount) && n > PINNED_AUX_VALUES_MAX)
            refused += tag + " (more values than PINNED_AUX_VALUES_MAX)";
        if ((countReadsCustom || (hintPlan.ok && hintPlan.readsCustom)) &&
            (aii->customPolsPackedWords == 0 || si.customCommits.empty()))
            refused += tag + " (reads a custom commit this gpu does not hold)";
    }
}

void stream_commit_warmup_gpu(void *d_buffers_) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr || d_buffers->streamCommitSlots == 0) return;
    int prevDevice = 0;
    CHECKCUDAERR(cudaGetDevice(&prevDevice));
    std::string refused;
    for (uint32_t gl = 0; gl < d_buffers->n_gpus; gl++) streamCommitWarmupOn(d_buffers, gl, refused);
    CHECKCUDAERR(cudaSetDevice(prevDevice));
    static std::once_flag logged;
    std::call_once(logged, [&] {
        // A warning: a run may never prove those airs (prove-snark's), and one that does fails at the commit.
        if (!refused.empty())
            zklog.warning("Streaming-commit warm-up: a slot will refuse air(s)" + refused
                          + "; an instance of any of them fails its commit");
    });
}

// Quiesce the streaming-commit slots: reject new slot commits and wait for the
// in-flight ones to drain. Called by the gpu-mops borrower RIGHT BEFORE its
// final planning phase
void stream_commit_pause_gpu() {
    DeviceCommitBuffers *d_buffers = gStreamCommitBuffers.load(std::memory_order_acquire);
    if (d_buffers == nullptr || d_buffers->streamCommitSlots == 0) return;
    streamCommitSetQuiesced(d_buffers, 1);
    // Unbounded: the pause only keeps slot commits off the SMs during mops' final phase.
    DeviceCommitBuffers::SlotRegion &r = d_buffers->streamCommitRegions[0];
    std::unique_lock<std::mutex> lk(r.mutex);
    if (!r.cv.wait_for(lk, std::chrono::seconds(2), [&] { return r.inFlight == 0; })) {
        zklog.warning("stream_commit_pause: slot commits still in flight after 2 s; waiting");
        r.cv.wait(lk, [&] { return r.inFlight == 0; });
    }
}

// Acquires exclusive use of the FIRST GPU's unified buffer (my_gpu_ids[0]) for the
// caller.
void acquire_first_gpu_buffer_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    // New borrow cycle: slots are usable again until the next quiesce.
    streamCommitSetQuiesced(d_buffers, 0);
    const uint32_t firstGpuId = d_buffers->my_gpu_ids[0];

    // Flip the flag atomically w.r.t. stream selection on the first GPU.
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        if (d_buffers->streamsData[i].gpuId == firstGpuId)
            d_buffers->streamsData[i].mutex_stream_selection.lock();
    }
    d_buffers->firstGpuBufferBorrowed.store(1, std::memory_order_release);
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        if (d_buffers->streamsData[i].gpuId == firstGpuId)
            d_buffers->streamsData[i].mutex_stream_selection.unlock();
    }

    // Drain: wait until no prover work is queued or running on the first GPU.
    bool firstGpuIdle = false;
    while (!firstGpuIdle) {
        firstGpuIdle = true;
        for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
            if (d_buffers->streamsData[i].gpuId != firstGpuId) continue;
            d_buffers->streamsData[i].mutex_stream_selection.lock();
            uint32_t st = d_buffers->streamsData[i].status;
            bool idle = (st == 0 || st == 3 ||
                         (st == 2 && cudaEventQuery(d_buffers->streamsData[i].end_event) == cudaSuccess));
            d_buffers->streamsData[i].mutex_stream_selection.unlock();
            if (!idle) { firstGpuIdle = false; break; }
        }
        if (!firstGpuIdle) std::this_thread::sleep_for(std::chrono::microseconds(300));
    }
    CHECKCUDAERR(cudaSetDevice(firstGpuId));
    CHECKCUDAERR(cudaDeviceSynchronize());
}


// The mops window the mem-ops planner needs; the Rust side grows the basic streams to it.
uint64_t get_mops_floor_bytes_gpu() {
    return DeviceCommitBuffers::MOPS_FLOOR_BYTES;
}

// `name` as megabytes (a full-string integer), else `defaultBytes` with a warning.
static uint64_t envMegabytes(const char *name, uint64_t defaultBytes) {
    const char *e = getenv(name);
    if (e == nullptr || *e == '\0') return defaultBytes;
    char *end = nullptr;
    const unsigned long long mb = strtoull(e, &end, 10);
    if (end == e || *end != '\0') {
        zklog.warning(std::string(name) + "='" + e + "' is not an integer; using the default");
        return defaultBytes;
    }
    return (uint64_t)mb << 20;
}

// The headroom kept free after the unified buffer: PROOFMAN_GPU_HEADROOM_MB, default 1536 MiB. The
// Rust side reserves it up front (and falls back to less when the plan does not fit).
uint64_t get_post_alloc_headroom_bytes_gpu() {
    static const uint64_t bytes = envMegabytes("PROOFMAN_GPU_HEADROOM_MB", 1536ull << 20);
    return bytes;
}

// The part of the headroom everything but the CUDA graphs needs: PROOFMAN_GPU_MIN_HEADROOM_MB,
// default 1024 MiB. Only compared with the headroom the plan was made with: the graphs get the
// difference, or nothing.
static uint64_t minHeadroomBytes() {
    static const uint64_t bytes = envMegabytes("PROOFMAN_GPU_MIN_HEADROOM_MB", 1024ull << 20);
    return bytes;
}


// Arm the witness prefetch zone with `nUnits` units of half `witnessBytes` each (idempotent; no-op
// when either is 0, i.e. the feature is off). `witnessBytes` is the largest trace the zone stages.
void configure_prefetch_zone_gpu(void *d_buffers_, uint64_t witnessBytes, uint32_t nUnits) {
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    if (d_buffers == nullptr || witnessBytes == 0 || nUnits == 0 || d_buffers->prefetchArmed) return;
    if (nUnits > DeviceCommitBuffers::PREFETCH_UNITS_MAX) {
        zklog.error("Prefetch zone: " + std::to_string(nUnits) + " units exceed the maximum of " +
                    std::to_string(DeviceCommitBuffers::PREFETCH_UNITS_MAX));
        exitProcess();
    }
    // witnessBytes is the largest trace (power-of-two rows), so it must split exactly into units.
    if (witnessBytes % (DeviceCommitBuffers::PREFETCH_UNIT_SPAN * sizeof(gl64_t)) != 0) {
        zklog.warning("Prefetch witness size " + std::to_string(witnessBytes) + " B does not split into " +
                      std::to_string(DeviceCommitBuffers::PREFETCH_UNIT_SPAN) + " units; prefetch zone NOT armed");
        return;
    }
    const uint64_t unitBytes = witnessBytes / DeviceCommitBuffers::PREFETCH_UNIT_SPAN;
    const uint64_t needed = unitBytes * nUnits;
    d_buffers->prefetchSlotStride = unitBytes / sizeof(gl64_t);
    // The zone IS the unified buffer's prefetch region, always: the Rust side sizes the
    // region from the same numbers it passes here, so a mismatch is a bug -- refuse to
    // arm (proofs fall back to the legacy upload) rather than allocate elsewhere.
    if (d_buffers->prefetchZones[0].base == nullptr || d_buffers->prefetchRegionBytes < needed) {
        zklog.warning("Prefetch region absent or too small (" +
                      std::to_string(d_buffers->prefetchRegionBytes >> 20) + " MB < " +
                      std::to_string(needed >> 20) + " MB); prefetch zone NOT armed");
        return;
    }
    zklog.info("Prefetch zone armed (" + std::to_string(needed >> 20) + " MB of " +
               std::to_string(d_buffers->prefetchRegionBytes >> 20) + " MB region): " +
               std::to_string(nUnits) + " units x " + std::to_string(unitBytes >> 20) + " MB, up to " +
               std::to_string(DeviceCommitBuffers::PREFETCH_UNIT_SPAN) + " per witness, on each of " +
               std::to_string(d_buffers->n_gpus) + " GPUs");
    int prevDevice = 0;
    CHECKCUDAERR(cudaGetDevice(&prevDevice));
    for (uint32_t g = 0; g < d_buffers->n_gpus; g++) {
        CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[g]));
        PrefetchZone &z = d_buffers->prefetchZones[g];
        CHECKCUDAERR(cudaStreamCreateWithFlags(&z.stream, cudaStreamNonBlocking));
        z.nUnits = nUnits;
        for (uint32_t s = 0; s < nUnits; s++) {
            CHECKCUDAERR(cudaEventCreateWithFlags(&z.ready[s], cudaEventDisableTiming));
            CHECKCUDAERR(cudaEventCreateWithFlags(&z.drained[s], cudaEventDisableTiming));
            z.instanceId[s] = -1;
            z.spanUnits[s] = 0;
            z.traceBytes[s] = 0;
        }
    }
    CHECKCUDAERR(cudaSetDevice(prevDevice));
    d_buffers->prefetchArmed = true;
}

void release_first_gpu_buffer_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    CHECKCUDAERR(cudaSetDevice(d_buffers->my_gpu_ids[0]));
    CHECKCUDAERR(cudaDeviceSynchronize());
    // The borrower overwrote this GPU's aux traces (incl. the cached const pols/tree),
    // so invalidate every affected stream's reuse context, forcing a constants reload.
    const uint32_t firstGpuId = d_buffers->my_gpu_ids[0];
    for (uint64_t i = 0; i < d_buffers->n_total_streams; i++) {
        if (d_buffers->streamsData[i].gpuId != firstGpuId) continue;
        // Under the per-stream lock: a harvest reads `proofType` (a std::string) under it, and
        // invalidateContext() frees it (see reset_device_streams_gpu).
        std::lock_guard<std::mutex> lg(d_buffers->streamsData[i].mutex_stream_selection);
        d_buffers->streamsData[i].invalidateContext();
        d_buffers->streamsData[i].instanceId = -1;        // clobbered witness, not ready
    }
    // Quiesce only covers the borrow; clear it so slot commits run after the last one.
    streamCommitSetQuiesced(d_buffers, 0);
    d_buffers->firstGpuBufferBorrowed.store(0, std::memory_order_release);
}

// Device id of the FIRST GPU (my_gpu_ids[0]) — the borrowed buffer's GPU. NOT
// necessarily 0 (NUMA can reorder). Consumers bind this before using the buffer.
uint32_t get_first_gpu_id_gpu(void *d_buffers_) {
    if (d_buffers_ == nullptr) return 0;
    DeviceCommitBuffers *d_buffers = (DeviceCommitBuffers *)d_buffers_;
    return d_buffers->my_gpu_ids[0];
}

void *get_unified_buffer_gpu_for_recursivef_gpu(void *d_buffers_, void *d_buffers_recursivef_) {
    if (d_buffers_ == nullptr) return nullptr;
    if (d_buffers_recursivef_ == nullptr) return get_unified_buffer_gpu_gpu(d_buffers_);
    DeviceRecursiveFBuffers *d_bufs_rec = (DeviceRecursiveFBuffers *)d_buffers_recursivef_;
    CHECKCUDAERR(cudaSetDevice(d_bufs_rec->gpuId));
    return get_unified_buffer_gpu(d_buffers_);
}

// The AirInstanceInfo a request will use, whose const_pols_offset is the slot it lands on (UINT64_MAX
// for a const-cached set, recursers included, placed at launch); nullptr when there is none.
static const AirInstanceInfo *requestedAirInstance(DeviceCommitBuffers* d_buffers, uint64_t airgroupId, uint64_t airId, const std::string &proofType){
    // commit_witness tags its stream "witness", but its setup key is the basic one.
    const std::string keyType = (proofType == "witness") ? std::string("basic") : proofType;
    auto air = d_buffers->air_instances.find({airgroupId, airId});
    if (air == d_buffers->air_instances.end()) return nullptr;
    auto byType = air->second.find(keyType);
    if (byType == air->second.end() || byType->second.empty()) return nullptr;
    // Every GPU places a given air at the same offset, so gpu 0 is representative.
    return byType->second[0];
}

// A forced request may only be held to a pool that exists: the Rust carve drops it when an
// aggregation-only stream costs what a basic one does.
// The phase-A recursion alias (see DeviceCommitBuffers::phaseAAliasOffset).
static bool isPhaseAAlias(DeviceCommitBuffers* d_buffers, const StreamData &sd){
    return d_buffers->hasPhaseAAlias() && sd.recursive && sd.localStreamId == 2;
}

static bool hasRecursivePool(DeviceCommitBuffers* d_buffers){
    // Phase-B halves count as a pool only while open; otherwise a forced recursive request would
    // refuse the basic-stream fallback for the whole phase A. With the phase-A alias there is a
    // pool in phase A too, and the fallback is refused on purpose: recursion belongs beside the
    // basics, not between them.
    if (d_buffers->phaseBAliased && d_buffers->phaseBState.load(std::memory_order_acquire) != 1) {
        return d_buffers->hasPhaseAAlias();
    }
    return d_buffers->n_recursive_streams > 0;
}

// Phase B (DeviceCommitBuffers::phaseBAliased): may `sd` be reserved in the current phase? The
// halves in phase B only; the basic stream and the phase-A alias outside it (and not while the
// switch is pending: they share the halves' range).
static bool phaseBEligible(DeviceCommitBuffers* d_buffers, const StreamData &sd){
    if (!d_buffers->phaseBAliased) return true;
    const uint32_t st = d_buffers->phaseBState.load(std::memory_order_acquire);
    if (sd.recursive && !isPhaseAAlias(d_buffers, sd)) return st == 1;
    return st != 1 && !d_buffers->phaseBClosing.load(std::memory_order_acquire);
}

// Completes a requested phase-B switch once every basic stream is idle: no reservation held
// (status 1, or a pick in progress holding its selection mutex), nothing queued (status 2 with
// the end event pending, or ring entries). Then a hard stream fence, and the aliases' const
// identity is dropped: the basic stream's proofs overwrote their buffers. Caller holds
// stream_selection_mutex, so no basic reservation can slip in between the check and the flip.
static void tryOpenPhaseB(DeviceCommitBuffers* d_buffers){
    if (!d_buffers->phaseBClosing.load(std::memory_order_acquire)) return;
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        StreamData &sd = d_buffers->streamsData[i];
        if (sd.recursive && !isPhaseAAlias(d_buffers, sd)) continue;
        if (!sd.mutex_stream_selection.try_lock()) return;
        const uint32_t st = sd.status.load(std::memory_order_acquire);
        uint32_t ring;
        { std::lock_guard<std::mutex> plk(sd.pipeMutex); ring = sd.pipeCount; }
        cudaSetDevice(sd.gpuId);
        const bool idle = ring == 0 && !sd.slotHeld.load(std::memory_order_acquire) &&
            (st == 0 || st == 3 || (st == 2 && cudaEventQuery(sd.end_event) == cudaSuccess));
        sd.mutex_stream_selection.unlock();
        if (!idle) return;
    }
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        StreamData &sd = d_buffers->streamsData[i];
        cudaSetDevice(sd.gpuId);
        if (!sd.recursive || isPhaseAAlias(d_buffers, sd)) {
            // Phase-A streams: fenced, their buffers are the halves' from here.
            CHECKCUDAERR(cudaStreamSynchronize(sd.stream));
        } else {
            std::lock_guard<std::mutex> lk(sd.mutex_stream_selection);
            sd.invalidateContext();
        }
    }
    d_buffers->phaseBState.store(1, std::memory_order_release);
    d_buffers->phaseBClosing.store(false, std::memory_order_release);
    zklog.info("Phase B open: recursion and the remaining basics continue on the two halves");
}

static uint64_t largestBasicCapacity(DeviceCommitBuffers* d_buffers){
    uint64_t largest = 0;
    for (uint32_t j = 0; j < d_buffers->n_streams; ++j) {
        largest = std::max(largest, d_buffers->aux_trace_sizes[j]);
    }
    return largest;
}

// Aux-trace elements this launch needs, 0 when the air is not registered (see requirementFor).
// Always full mapTotalN, even for a "witness" (contributions) launch. Sizing those by the regions the
// commit touches looked safe and is not: besides cm1/mt1 the commit also writes const, custom_fixed,
// publics, airgroupvalues, airvalues and proofvalues, so a stream sized below mapTotalN lets those
// writes run past its slice into the next stream's buffer -- observed as a contribution-challenge
// mismatch, not a crash. Any narrower bound must cover every one of those sections.
// A compact recursive witness also needs its tail past mapTotalN (see gen_recursive_proof_gpu): a
// recurser registers after the carve, so a phase-B half can hold mapTotalN and still not the tail.
static uint64_t requiredAuxTrace(DeviceCommitBuffers* d_buffers, uint64_t airgroupId, uint64_t airId, const std::string &proofType){
    const AirInstanceInfo *air = requestedAirInstance(d_buffers, airgroupId, airId, proofType);
    if (air == nullptr || air->setupCtx == nullptr) return 0;
    const StarkInfo &starkInfo = air->setupCtx->starkInfo;
    const uint64_t mapCols = air->witness_map_cols;
    const bool compactWitness = proofType != "basic" && proofType != "witness" && mapCols > 0 &&
                                mapCols < starkInfo.mapSectionsN.at("cm1");
    const uint64_t N = 1ULL << starkInfo.starkStruct.nBits;
    return starkInfo.mapTotalN + (compactWitness ? N * mapCols : 0);
}

// What `stream` must hold for this launch. An unknown requirement falls back to the largest class on
// the sized non-recursive pool (the old uniform placement); the recursive pool is one size, so
// holding it to that guess would leave a forced recursive request with no eligible stream at all.
static uint64_t requirementFor(DeviceCommitBuffers* d_buffers, const StreamData &stream, uint64_t known){
    if (known != 0) return known;
    return stream.recursive ? 0 : largestBasicCapacity(d_buffers);
}

// One non-blocking scan+pick+reserve pass (the body of selectStream's old while-loop).
// Returns a reserved streamId (status=1), or UINT32_MAX if none is free right now. Lets the
// Rust scheduler drive stream assignment; selectStream just retries this in a loop.
uint32_t reserve_best_stream_scan(DeviceCommitBuffers* d_buffers, uint64_t airgroupId, uint64_t airId, std::string proofType, bool recursive, bool force_recursive){
    // Affinity follows the fixed columns, not the air: a stream that last served a different
    // air sharing this slot is just as warm, since that is what gen_*_proof keys reuse on.
    const AirInstanceInfo *wantAir = requestedAirInstance(d_buffers, airgroupId, airId, proofType);
    // Must match adoptFixedSlot's key exactly, or this steers to a stream that then cannot
    // reuse anyway.
    const bool slotUsable = wantAir != nullptr && wantAir->setupCtx != nullptr;
    const uint64_t wantSlot = slotUsable ? wantAir->const_pols_offset : UINT64_MAX;
    const uint64_t wantAux = slotUsable
        ? wantAir->setupCtx->starkInfo.mapOffsets[std::make_pair("const", false)] : 0;
    const bool wantAgg = !(proofType == "basic" || proofType == "witness");
    // Streams come in size classes, so a free one is only a candidate when its buffer holds this launch.
    const uint64_t needAux = requiredAuxTrace(d_buffers, airgroupId, airId, proofType);
    auto fitsCapacity = [&](const StreamData &sd) {
        return sd.auxTraceCapacity >= requirementFor(d_buffers, sd, needAux);
    };
    auto isWarm = [&](const StreamData &sd, bool drained) {
        if (!(sd.status==3 || drained)) return false;
        if (sd.airgroupId == airgroupId && sd.airId == airId && sd.proofType == proofType) return true;
        return wantSlot != UINT64_MAX && sd.constPolsOffset == wantSlot && sd.constAuxOffset == wantAux
               && sd.constAggBuffer == wantAgg && sd.constRecurserId.empty();
    };
    // The best free stream on one GPU, and how much it has free (which picks between GPUs).
    struct GpuPick { int stream = -1; uint32_t free = 0, unused = 0; bool warm = false, wasUnused = false; };
    std::vector<GpuPick> picks(d_buffers->n_gpus);

    // Tightest fit first, so larger classes stay free for the airs with nowhere else to go. Only free
    // streams are compared, so a busy tight class never idles the big one. Within a class: warm, then unused.
    auto betterCandidate = [&](uint32_t cand, const GpuPick &best, bool candWarm, bool candUnused) {
        if (best.stream < 0) return true;
        const uint64_t candCap = d_buffers->streamsData[cand].auxTraceCapacity;
        const uint64_t bestCap = d_buffers->streamsData[best.stream].auxTraceCapacity;
        if (candCap != bestCap) return candCap < bestCap;
        if (candWarm != best.warm) return candWarm;
        return candUnused && !best.wasUnused;
    };

    bool someFree = false;

    std::vector<bool> streams_locked(d_buffers->n_total_streams, false);

    const uint32_t firstGpuId = d_buffers->my_gpu_ids[0];

    {
        // Serialize the scan so this caller sees the full set of free streams
        // (kills the fragmented try_lock race). Scoped to the scan only: released
        // before the pick/reserve below, so the global lock is NEVER held across
        // proof execution (the deadlock trap). Per-stream locks are still taken via
        // try_lock, so this never blocks on harvest/reserve.
        std::lock_guard<std::mutex> gsel(d_buffers->stream_selection_mutex);
        const bool firstGpuBorrowed = d_buffers->firstGpuBufferBorrowed.load(std::memory_order_acquire);
        tryOpenPhaseB(d_buffers);
        // One pool pass; the best candidate per GPU is left locked.
        auto scanPool = [&](auto pool) {
            for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
                StreamData &sd = d_buffers->streamsData[i];
                if (firstGpuBorrowed && sd.gpuId == firstGpuId) continue;
                if (!phaseBEligible(d_buffers, sd)) continue;
                if (!pool(sd) || !sd.mutex_stream_selection.try_lock()) continue;
                // Re-check the borrow flag under the lock; a stream under a slot commit is busy.
                if ((sd.gpuId == firstGpuId && d_buffers->firstGpuBufferBorrowed.load(std::memory_order_acquire))
                    || sd.slotHeld.load(std::memory_order_acquire)) {
                    sd.mutex_stream_selection.unlock();
                    continue;
                }
                // Ran to completion but not yet harvested: free to take, and its const-tree is still
                // loaded. Queried once and reused by the warm test.
                const bool drained = (sd.status==2 && cudaEventQuery(sd.end_event) == cudaSuccess)
                    || pipelineReservable(d_buffers, sd);
                if (!(sd.status==0 || sd.status==3 || drained) || !fitsCapacity(sd)) {
                    sd.mutex_stream_selection.unlock();
                    continue;
                }
                GpuPick &pick = picks[d_buffers->gpus_g2l[sd.gpuId]];
                const bool unused = sd.status==0;
                pick.free++;
                pick.unused += unused;
                // status==0 is deliberately absent from isWarm: the only path to it
                // (reset_device_streams_gpu) calls invalidateContext() first, so the key comparison
                // there can never match an unused stream anyway.
                const bool warm = isWarm(sd, drained);
                if (betterCandidate(i, pick, warm, unused)) {
                    pick.stream = i;
                    pick.warm = warm;
                    pick.wasUnused = unused;
                }
                someFree = true;
                streams_locked[i] = true;
            }
        };

        if (recursive) {
            scanPool([](const StreamData &sd) { return sd.recursive; });
        }

        // A recursive request with no free recursive stream falls back here.
        if (!someFree && (!recursive || !(force_recursive && hasRecursivePool(d_buffers)))) {
            scanPool([](const StreamData &sd) { return !sd.recursive; });
        }
        // Phase B: the basic stream is closed and the halves are open, so a basic that fits a half
        // runs there (every launch resolves its aux trace by stream class, see auxTraceFor). The
        // eligibility filter above is what keeps this to phase B; the capacity check to the small airs.
        if (!someFree && !recursive && d_buffers->phaseBAliased) {
            scanPool([](const StreamData &sd) { return sd.recursive; });
        }
    }

    if (!someFree) return UINT32_MAX;  // nothing free this pass; caller retries

    // Most free streams wins; ties break on unused count. someFree guarantees a candidate.
    int bestGpu = -1;
    for (uint32_t i = 0; i < d_buffers->n_gpus; i++) {
        if (picks[i].stream < 0) continue;
        if (bestGpu == -1 || picks[i].free > picks[bestGpu].free ||
            (picks[i].free == picks[bestGpu].free && picks[i].unused > picks[bestGpu].unused)) {
            bestGpu = i;
        }
    }
    uint32_t selectedStreamId = picks[bestGpu].stream;
    for (uint32_t i = 0; i < d_buffers->n_total_streams; i++) {
        if (streams_locked[i] && i != selectedStreamId) {
            d_buffers->streamsData[i].mutex_stream_selection.unlock();
        }
    }

    reserveStreamLocked(d_buffers, selectedStreamId);
    d_buffers->streamsData[selectedStreamId].mutex_stream_selection.unlock();

    return selectedStreamId;
}

// Streams that could ever hold `need` in the current phase, busy or not; `largest` gets the biggest
// eligible capacity. A pending phase-B switch leaves none eligible for a moment, so callers only take
// 0 as permanent when `switching` is false.
static uint32_t streamsThatFit(DeviceCommitBuffers* d_buffers, uint64_t need, bool force_recursive, uint64_t &largest, bool &switching){
    switching = d_buffers->phaseBClosing.load(std::memory_order_acquire);
    uint32_t eligible = 0;
    largest = 0;
    for (uint32_t i = 0; i < d_buffers->n_total_streams; ++i) {
        const StreamData &sd = d_buffers->streamsData[i];
        if (!phaseBEligible(d_buffers, sd)) continue;
        if (force_recursive && hasRecursivePool(d_buffers) && !sd.recursive) continue;
        largest = std::max(largest, sd.auxTraceCapacity);
        if (sd.auxTraceCapacity >= requirementFor(d_buffers, sd, need)) eligible++;
    }
    return eligible;
}

// Blocking wrapper: retry the scan until a stream is reserved. Used by the paths that
// select internally (contributions/commit/setup, and one-off recursive launches). Returns
// UINT32_MAX when no stream can ever hold the launch; the caller must fail rather than proceed.
uint32_t selectStream(DeviceCommitBuffers* d_buffers, uint64_t airgroupId, uint64_t airId, std::string proofType, bool recursive, bool force_recursive){
    for (uint64_t spins = 1;; ++spins) {
        uint32_t s = reserve_best_stream_scan(d_buffers, airgroupId, airId, proofType, recursive, force_recursive);
        if (s != UINT32_MAX) return s;
        // Two very different causes spin here: no stream is large enough (permanent), or every
        // eligible stream is merely busy (transient, and a sign the class is under-provisioned).
        if (spins % 20000 == 0) {
            const uint64_t need = requiredAuxTrace(d_buffers, airgroupId, airId, proofType);
            uint64_t largest;
            bool switching;
            const uint32_t eligible = streamsThatFit(d_buffers, need, force_recursive, largest, switching);
            const double gb = sizeof(Goldilocks::Element) / (1024.0 * 1024.0 * 1024.0);
            const std::string what = proofType + " [" + std::to_string(airgroupId) + ":" +
                                     std::to_string(airId) + "] (needs " + std::to_string(need * gb) + " GB)";
            if (eligible == 0 && !switching) {
                zklog.error("selectStream: " + what + " exceeds every stream -- largest holds " +
                            std::to_string(largest * gb) + " GB (phase B state " +
                            std::to_string(d_buffers->phaseBState.load()) + "), so this can never be placed");
                return UINT32_MAX;
            }
            if (eligible > 0 && spins == 20000) {
                zklog.warning("selectStream: " + what + " starved 6s behind " + std::to_string(eligible) +
                              " eligible stream(s) -- that class may be under-provisioned");
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(300));
    }
}

// GPU backend entry for the Rust scheduler: reserve a stream, then pass it to
// gen_*_proof(..., streamId_). Returns UINT32_MAX when nothing is free (caller retries), and
// STREAM_NEVER_FITS when no stream in the current phase can hold the launch at all.
uint32_t reserve_best_stream_nonblock_gpu(void* d_buffers_, uint64_t airgroupId, uint64_t airId, char* proofType, bool recursive, bool force_recursive){
    DeviceCommitBuffers* d_buffers = (DeviceCommitBuffers*)d_buffers_;
    const std::string type(proofType);
    const uint32_t s = reserve_best_stream_scan(d_buffers, airgroupId, airId, type, recursive, force_recursive);
    if (s != UINT32_MAX) return s;
    uint64_t largest;
    bool switching;
    const uint64_t need = requiredAuxTrace(d_buffers, airgroupId, airId, type);
    if (streamsThatFit(d_buffers, need, force_recursive, largest, switching) == 0 && !switching) {
        return STREAM_NEVER_FITS;
    }
    return UINT32_MAX;
}

// Is some other free non-recursive stream on this GPU a tighter fit for `need` than `cap`? Advisory:
// statuses are read unlocked, so a wrong answer costs a cold scan or one oversized placement, no more.
static bool tighterFreeStreamExists(DeviceCommitBuffers* d_buffers, uint64_t need, uint64_t cap, uint32_t self, uint32_t gpuId){
    for (uint32_t i = 0; i < d_buffers->n_total_streams; ++i) {
        if (i == self) continue;
        const StreamData &sd = d_buffers->streamsData[i];
        if (sd.recursive || sd.gpuId != gpuId) continue;
        if (sd.auxTraceCapacity < need || sd.auxTraceCapacity >= cap) continue;
        const uint32_t status = sd.status.load(std::memory_order_relaxed);
        if (status == 0 || status == 3) return true;
    }
    return false;
}

// Warm-affinity fast path: reserve `streamId` IFF free right now (and a recursive stream
// for a forced request). Returns 1 on success, 0 otherwise. Same lock order as
// reserve_best_stream_scan (gsel, then per-stream try_lock) so they can't deadlock.
uint32_t reserve_stream_if_free_gpu(void* d_buffers_, uint32_t streamId, uint64_t airgroupId, uint64_t airId, char* proofType, bool force_recursive){
    DeviceCommitBuffers* d_buffers = (DeviceCommitBuffers*)d_buffers_;
    if (streamId >= d_buffers->n_total_streams) return 0;
    StreamData& sd = d_buffers->streamsData[streamId];
    if (!phaseBEligible(d_buffers, sd)) return 0;
    // A forced recursive launch must stay on a recursive stream while a pool exists; refuse
    // otherwise so the caller falls back to the cold scan.
    if (force_recursive && hasRecursivePool(d_buffers) && !sd.recursive) return 0;
    // Warm is worthless if the launch does not fit; the cold scan will find a class that does.
    const uint64_t known = requiredAuxTrace(d_buffers, airgroupId, airId, std::string(proofType));
    const uint64_t need = requirementFor(d_buffers, sd, known);
    if (sd.auxTraceCapacity < need) return 0;
    const uint32_t firstGpuId = d_buffers->my_gpu_ids[0];
    if (d_buffers->firstGpuBufferBorrowed.load(std::memory_order_acquire) && sd.gpuId == firstGpuId) return 0;

    {
        // Scoped like the cold scan's: reserving harvests a proof, and the global lock must never be
        // held across that. The per-stream lock, which guards the state, stays held.
        std::lock_guard<std::mutex> gsel(d_buffers->stream_selection_mutex);
        if (!sd.mutex_stream_selection.try_lock()) return 0;
        if ((sd.gpuId == firstGpuId && d_buffers->firstGpuBufferBorrowed.load(std::memory_order_acquire))
            || sd.slotHeld.load(std::memory_order_acquire)) {
            sd.mutex_stream_selection.unlock();
            return 0;
        }
        bool free = sd.status==0 || sd.status==3 || (sd.status==2 && cudaEventQuery(sd.end_event) == cudaSuccess)
                    || pipelineReservable(d_buffers, sd);
        if (!free) { sd.mutex_stream_selection.unlock(); return 0; }
        // Warm but too roomy: taking it would park this launch on a stream some larger air may be the
        // only user of. Refuse, and let the scan apply its tightest-fit rule. Sized pool only -- the
        // recursive streams are one class, and comparing them against basic ones just loses affinity.
        if (!sd.recursive && sd.auxTraceCapacity > need
            && tighterFreeStreamExists(d_buffers, need, sd.auxTraceCapacity, streamId, sd.gpuId)) {
            sd.mutex_stream_selection.unlock();
            return 0;
        }
    }
    reserveStreamLocked(d_buffers, streamId);
    sd.mutex_stream_selection.unlock();
    return 1;
}

// Give back a reservation the caller bailed out of. A reserved stream sits at status==1, which every
// selection pass treats as busy, so a caller that reserves and then fails would strand the slot for
// the process lifetime. Only status==1 is released, so this can never steal a stream that has since
// been launched on (2) or torn down (0).
// The caller may already have queued work (initialize/trace in verify-constraints), so the stream is
// finished behind end_event (2), never marked idle (3): the next reserve waits on it before reset()
// recycles the aux buffer. With nothing queued the event fires at once, and a drained 2 is as free as 3.
// Takes ONLY the per-stream lock -- never stream_selection_mutex. The reserve paths take gsel then
// the per-stream lock; acquiring them in the other order here would close a deadlock cycle.
void release_stream_reservation_gpu(void* d_buffers_, uint32_t streamId){
    DeviceCommitBuffers* d_buffers = (DeviceCommitBuffers*)d_buffers_;
    if (d_buffers == nullptr || d_buffers->streamsData == nullptr) return;
    if (streamId >= d_buffers->n_total_streams) return;
    StreamData& sd = d_buffers->streamsData[streamId];
    std::lock_guard<std::mutex> lg(sd.mutex_stream_selection);
    if (sd.status != 1) return;
    cudaSetDevice(sd.gpuId);
    CHECKCUDAERR(cudaEventRecord(sd.end_event, sd.stream));
    sd.status = 2;
}

// Requires the caller to hold streamsData[streamId].mutex_stream_selection
void reserveStreamLocked(DeviceCommitBuffers* d_buffers, uint32_t streamId){
    StreamData &sd = d_buffers->streamsData[streamId];
    cudaSetDevice(sd.gpuId);
    if(sd.status==2) {
        // A proof launched outside the ring (sd.proofBuffer set: legacy path, e.g. before the
        // pipeline was enabled) is collected only by the sync-and-collect below; skipping it
        // would drop its completion for good.
        if (d_buffers->pipelineMode && !sd.recursive && sd.proofBuffer == nullptr) {
            // Pipeline: harvest whatever already fired, and reserve WITHOUT the
            // host sync as long as a ring slot is free -- that is the whole point.
            harvestPipelineStream(d_buffers, streamId, false);
            bool slotFree;
            {
                std::lock_guard<std::mutex> plk(sd.pipeMutex);
                slotFree = sd.pipeCount < 2;
            }
            if (slotFree) {
                // No reset: warm/const identity fields stay valid (maintained at
                // enqueue), and the ring keeps the in-flight proof's metadata.
                sd.status = 1;
                return;
            }
            CHECKCUDAERR(cudaEventSynchronize(sd.end_event));
            harvestPipelineStream(d_buffers, streamId, true);
        } else {
            // No-op via selectStream (event already fired); any other caller must wait.
            CHECKCUDAERR(cudaEventSynchronize(sd.end_event));
            collectStreamResult(d_buffers, streamId);
        }
    }
    sd.reset(false);
    sd.status = 1;
}

void closeStreamTimer(TimerGPU &timer, uint64_t instance_id, uint64_t airgroup_id, uint64_t air_id, bool isProve) {
    TimerSyncAndLogAllGPU(timer, instance_id, airgroup_id, air_id);
    TimerSyncCategoriesGPU(timer);
    if(isProve)
        TimerLogCategoryContributionsGPU(timer, STARK_GPU_PROOF);
    else
        TimerLogCategoryContributionsGPU(timer, STARK_GPU_COMMIT);
    TimerResetGPU(timer);
}

void *init_final_snark_prover_gpu(char* zkeyFile, void* d_buffers_recursivef) {
    int gpuId = 0;
    if (d_buffers_recursivef != nullptr) {
        DeviceRecursiveFBuffers *d_bufs = (DeviceRecursiveFBuffers *)d_buffers_recursivef;
        gpuId = d_bufs->gpuId;
        cudaSetDevice(gpuId);
    }
    return initFinalSnarkProverGPU(zkeyFile, gpuId);
}

void free_final_snark_prover_gpu(void *snark_prover) {
    freeFinalSnarkProverGPU(snark_prover);
}

uint64_t get_snark_protocol_id_gpu(void *snark_prover) {
    return getFinalSnarkProtocolIdGPU(snark_prover);
}

void gen_final_snark_proof_gpu(void *prover, void *circomWitnessFinal, uint8_t* proof, uint8_t* publicsSnark, void* d_buffers_recursivef) {
    if (d_buffers_recursivef != nullptr) {
        DeviceRecursiveFBuffers *d_buffers = (DeviceRecursiveFBuffers *)d_buffers_recursivef;
        cudaSetDevice(d_buffers->gpuId);
    }
    genFinalSnarkProofGPU(prover, circomWitnessFinal, proof, publicsSnark);
}

void pre_allocate_final_snark_prover_gpu(void *snark_prover, void* unified_buffer_gpu, void* d_buffers_recursivef) {

    if (unified_buffer_gpu != nullptr) {
        uint64_t requiredSize = getFinalSnarkProverRequiredGpuSizeGPU(snark_prover);
        DeviceCommitBuffers *d_commit_buffers = gStreamCommitBuffers.load(std::memory_order_acquire);
        uint64_t availableSize = d_commit_buffers != nullptr ? d_commit_buffers->unifiedBufferSize : 0;
        zklog.info("Final snark prover GPU requirement: " + std::to_string(requiredSize) +
                   " bytes; unified buffer holds " + std::to_string(availableSize) + " bytes (margin " +
                   std::to_string((int64_t)availableSize - (int64_t)requiredSize) + ")");
        if (requiredSize > availableSize) {
            zklog.warning("Final snark prover does not fit the unified buffer; falling back to a dedicated allocation");
            unified_buffer_gpu = nullptr;
        }
    }
    if (d_buffers_recursivef != nullptr) {
        DeviceRecursiveFBuffers *d_buffers = (DeviceRecursiveFBuffers *)d_buffers_recursivef;
        cudaSetDevice(d_buffers->gpuId);
        if (unified_buffer_gpu == nullptr && d_buffers->owns_aux_trace) {
            uint64_t requiredSize = getFinalSnarkProverRequiredGpuSizeGPU(snark_prover);
            if (requiredSize > 0) {
                if (requiredSize > d_buffers->aux_trace_size) {
                    CHECKCUDAERR(cudaFree(d_buffers->d_aux_trace));
                    CHECKCUDAERR(cudaMalloc((void **)&d_buffers->d_aux_trace, requiredSize));
                    d_buffers->aux_trace_size = requiredSize;
                }
                unified_buffer_gpu = d_buffers->d_aux_trace;
            }
        }
    }
    preAllocateFinalSnarkProverGPU(snark_prover, unified_buffer_gpu);
}

void *reserve_recursivef_aux_trace_gpu(void *d_buffers_recursivef, uint64_t bytes, uint64_t *out_bytes) {
    *out_bytes = 0;
    if (d_buffers_recursivef == nullptr) {
        return nullptr;
    }
    DeviceRecursiveFBuffers *d_buffers = (DeviceRecursiveFBuffers *)d_buffers_recursivef;
    if (!d_buffers->owns_aux_trace) {
        return nullptr;
    }
    CHECKCUDAERR(cudaSetDevice(d_buffers->gpuId));
    if (bytes > d_buffers->aux_trace_size) {
        // As pre_allocate_final_snark_prover_gpu for PLONK, but refused rather than aborted when the
        // device cannot hold it: the old buffer's bytes come back once it is freed.
        size_t freeBytes = 0, totalBytes = 0;
        CHECKCUDAERR(cudaMemGetInfo(&freeBytes, &totalBytes));
        const uint64_t most = (uint64_t)freeBytes + d_buffers->aux_trace_size;
        if (bytes > most) {
            *out_bytes = most;
            return nullptr;
        }
        const uint64_t held = d_buffers->aux_trace_size;
        CHECKCUDAERR(cudaFree(d_buffers->d_aux_trace));
        d_buffers->d_aux_trace = nullptr;
        d_buffers->aux_trace_size = 0;
        if (cudaMalloc((void **)&d_buffers->d_aux_trace, bytes) != cudaSuccess) {
            // Refused too, with the buffer back at its size, or none if the device no longer holds
            // that: the recursivef's next proof allocates it again (gen_recursive_proof_final_gpu).
            cudaGetLastError();
            d_buffers->d_aux_trace = nullptr;
            if (held > 0 && cudaMalloc((void **)&d_buffers->d_aux_trace, held) == cudaSuccess) {
                d_buffers->aux_trace_size = held;
            } else {
                cudaGetLastError();
                d_buffers->d_aux_trace = nullptr;
            }
            *out_bytes = d_buffers->aux_trace_size;
            return nullptr;
        }
        d_buffers->aux_trace_size = bytes;
    }
    *out_bytes = d_buffers->aux_trace_size;
    return d_buffers->d_aux_trace;
}
#endif