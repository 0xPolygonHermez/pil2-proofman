#ifndef STARKS_BACKEND_H
#define STARKS_BACKEND_H

#include <stdint.h>
#include <stdbool.h>
#include <atomic>

// Backend interface: function pointer table for CPU/GPU dispatched functions.
// Only functions with distinct CPU and GPU implementations are listed here.
// Shared functions (hints, goldilocks arithmetic, etc.) are called directly.
struct StarksBackend {
    // Const Pols
    void (*init_gpu_setup)(uint64_t arity);
    void (*tile_const_pols)(void *pStarkInfo, void *pConstPols, char *constFile, void *pConstTree, char *constTreeFile, void *unified_buffer_gpu);
    void (*prepare_blocks)(uint64_t* pol, uint64_t N, uint64_t nCols, void *unified_buffer_gpu);
    void (*calculate_const_tree)(void *pStarkInfo, void *pConstPolsAddress, void *pConstTree, void *unified_buffer_gpu);

    // Witness
    void (*write_custom_commit)(void *root, uint64_t arity, uint64_t nBits, uint64_t nBitsExt, uint64_t nCols, void *d_buffers_, void *buffer, char *bufferFile);
    uint64_t (*commit_witness)(void *pSetupCtx, void *params, uint64_t instanceId, uint64_t airgroupId, uint64_t airId, void *root, void *d_buffers, char *customCommitsFixedPath);

    // Constraints
    uint64_t (*initialize_instance)(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void* params_, void *d_buffers_, char *customCommitsFixedPath);
    void (*calculate_trace_instance)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, void *stepsParams, void *d_buffers, uint64_t streamId);
    void (*verify_constraints)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, void *stepsParams, void *constraintsInfo, void *d_buffers, uint64_t streamId);

    // Proof generation
    // customCommitsFixedPath: path to the on-disk custom-commits-fixed file for this
    // (airgroupId, airId). Empty string means no custom commits for this instance.
    uint64_t (*gen_proof)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void *params, void *globalChallenge, uint64_t* proofBuffer, char *proofFile, void *d_buffers, uint64_t streamId, char *constPolsPath, char *constTreePath, char *customCommitsFixedPath, bool selfContained, void *contributionRoot);
    void (*get_stream_proofs)(void *d_buffers_);
    void (*get_stream_proofs_non_blocking)(void *d_buffers_);
    void (*get_stream_id_proof)(void *d_buffers_, uint64_t streamId);
    // Stream arbiter used by the Rust key-affinity scheduler. GPU backend only: the CPU
    // backend has no streams, so these stay nullptr and the dispatchers return
    // "nothing reserved" (UINT32_MAX / 0).
    uint32_t (*reserve_best_stream_nonblock)(void *d_buffers_, uint64_t airgroupId, uint64_t airId, char *proofType, bool recursive, bool force_recursive);
    uint32_t (*reserve_stream_if_free)(void *d_buffers_, uint32_t streamId, uint64_t airgroupId, uint64_t airId, char *proofType, bool force_recursive);
    void (*release_stream_reservation)(void *d_buffers_, uint32_t streamId);
    uint64_t (*gen_recursive_proof)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void* witness, void* aux_trace, void *pConstPols, void *pConstTree, void* pPublicInputs, uint64_t* proofBuffer, char *proof_file, bool vadcop, void *d_buffers, char *constPolsPath, char *constTreePath, char *proofType, bool force_recursive_stream, char *recurser_id, uint64_t streamId_);
    void *(*gen_recursive_proof_final)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void* witness, void* aux_trace, void *pConstPols, void *pConstTree, void* pPublicInputs, char* proof_file, uint64_t proverBufferSize, void* d_buffers);
    void (*calculate_const_tree_fixed)(void *pSetupCtx_, uint64_t airgroupId, uint64_t airId, char *proofType, void *d_buffers_);

    // Host-memory pinning for direct H2D (GPU backend pins; CPU backend no-ops)
    uint32_t (*register_host_memory)(void *ptr, uint64_t size);
    void (*unregister_host_memory)(void *ptr);
    // Wait for a stream's async commit (incl. the now-unsynced trace H2D) to
    // finish, so the shared trace buffer can be reused. GPU backend only.
    void (*wait_trace_h2d_done)(void *d_buffers, uint64_t stream_id, uint64_t instance_id);

    // Bus sketch of `-d` on the device (bus_sketch.cu). GPU backend only.
    uint64_t (*bus_sketch_init)(void *d_buffers, uint64_t *opids, uint64_t *widths, uint64_t nSlots, uint64_t capacity, uint64_t levels, uint64_t sampledCapacity, uint64_t *traceHashes, uint64_t nTrace, uint64_t recCap);
    uint64_t (*bus_sketch_instance)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t instanceId, void *d_buffers, uint64_t streamId, char *err, uint64_t errLen);
    uint64_t (*bus_sketch_collect)(void *d_buffers, uint64_t *out, uint64_t outLen, uint64_t *tooWide);
    void (*bus_sketch_free)(void *d_buffers);
    uint64_t (*bus_trace_collect)(void *d_buffers, uint64_t *recs, uint64_t recWords, uint64_t *vals, uint64_t valWords, uint64_t tuple, uint64_t *kept);

    // Device management
    void *(*gen_device_buffers)(uint32_t node_rank, uint32_t node_size, const int32_t* numa_nodes, uint32_t arity, uint32_t max_n_bits_ext);
    void (*use_packed_trace)(void *d_buffers, bool packed);
    void (*register_instruction_table)(void *d_buffers, uint64_t airgroupId, uint64_t airId, uint64_t *table, uint64_t num_entries, uint64_t words_per_entry);
    void (*free_device_buffers)(void *d_buffers);
    void *(*gen_device_buffers_recursivef)(void *pSetupCtx_, uint64_t proverBufferSize, void *d_commit_buffers, char* verkey);
    void (*free_device_buffers_recursivef)(void *d_buffers);
    void (*upload_custom_commit_packed)(uint64_t airgroupId, uint64_t airId, char *proofType, char *customFile, uint64_t wordsPerRow, void *pSetupCtx_, void *d_buffers_, bool onlyFirstGPU);
    void (*reserve_custom_commit_slot)(uint64_t airgroupId, uint64_t airId, char *proofType, uint64_t offset, uint64_t reservedWords, void *d_buffers_, bool onlyFirstGPU);
    void (*load_device_const_pols)(uint64_t airgroupId, uint64_t airId, uint64_t initial_offset, void *d_buffers, char *constFilename, uint64_t constSize, char* proofType, bool onlyFirstGPU, bool alreadyLoaded);
    void (*load_device_setup)(uint64_t airgroupId, uint64_t airId, char *proofType, void *pSetupCtx_, void *d_buffers_, void *verkeyRoot_, void *packedInfo, uint64_t *execData, uint64_t execWords);
    uint64_t (*gen_device_streams)(void *d_buffers_, uint64_t n_streams, uint64_t n_recursive_streams, const uint64_t *auxTraceSizes, uint64_t maxSizeProverBufferAggregation, uint64_t maxProofSize, uint64_t merkleTreeArity);
    void (*alloc_device_large_buffers)(void *d_buffers_, uint64_t auxTraceRecursiveArea, uint64_t totalConstPols, uint64_t totalConstPolsAggregation, uint64_t unifiedBufferPadArea, uint64_t prefetchRegionArea, uint64_t phaseAAliasOffset, uint64_t lateRegionBytes, uint64_t nSlots, uint64_t slotBytes, uint64_t headroomBytes);
    void (*reset_device_streams)(void *d_buffers_);
    uint64_t (*check_device_memory)(uint32_t node_rank, uint32_t node_size);
    uint64_t (*get_num_gpus)();
    void *(*get_unified_buffer_gpu)(void *d_buffers_);
    uint64_t (*get_unified_buffer_gpu_size)(void *d_buffers_);
    void (*acquire_first_gpu_buffer)(void *d_buffers_);
    void (*release_first_gpu_buffer)(void *d_buffers_);
    uint32_t (*is_first_gpu_buffer_borrowed)(void *d_buffers_);
    uint32_t (*get_first_gpu_id)(void *d_buffers_);
    void *(*get_first_gpu_buffer)(void *d_buffers_);
    uint64_t (*get_layout_offset)(void *d_buffers_, uint32_t which);
    void (*restore_after_carve)(void *d_buffers_);
    void (*debug_clobber_unified)(void *d_buffers_);
    void (*invalidate_stream_contexts)(void *d_buffers_);
    uint64_t (*get_stream_commit_slots)(void *d_buffers_);
    uint64_t (*get_stream_commit_gpus)(void *d_buffers_);
    uint64_t (*stream_commit_slot_bytes)(void *pSetupCtx, uint64_t airgroupId, uint64_t airId, uint64_t nBits, uint64_t nBitsExt, uint64_t nCols, uint64_t wordsPerRow, uint64_t inputBytes, uint64_t packed, uint64_t indexed);
    void (*configure_stream_commit_slots)(void *d_buffers_);
    void (*configure_prefetch_zone)(void *d_buffers_, uint64_t witnessBytes, uint32_t nUnits);
    int64_t (*stage_witness)(void *d_buffers_, uint64_t instanceId, void *trace, uint64_t total_size, bool hostSync);
    void (*release_staged_witness)(void *d_buffers_, uint64_t instanceId);
    uint64_t (*get_mops_floor_bytes)();
    uint64_t (*get_post_alloc_headroom_bytes)();
    uint64_t (*configure_const_slot_cache)(void *d_buffers_, uint64_t bigElems, uint64_t normalElems, uint32_t nLru);
    uint64_t (*pin_const_slot)(void *d_buffers_, int64_t key, uint64_t elems);
    void (*set_basic_fixed_on_host)(void *d_buffers_, bool onHost);
    void (*load_host_const_pols)(uint64_t airgroupId, uint64_t airId, char *proofType, int64_t key, char *constFilename, uint64_t constSize, void *d_buffers_);
    void (*set_pipeline_mode)(void *d_buffers_, bool enable);
    void (*configure_phase_b)(void *d_buffers_);
    int64_t (*set_phase_b)(void *d_buffers_, uint32_t state);
    void (*harvest_pipeline)(void *d_buffers_);
    void (*dump_pipeline_state)(void *d_buffers_);
    int64_t (*commit_witness_streaming)(void *d_buffers_, uint64_t slotIdx, uint64_t instanceId, uint64_t airgroupId, uint64_t airId, void *packed, uint64_t nBits, uint64_t nBitsExt, uint64_t nCols, uint64_t wordsPerRow, void *colWidths, void *root, void *params_);
    void (*stream_commit_pause)();
    void *(*get_unified_buffer_gpu_for_recursivef)(void *d_buffers_, void *d_buffers_recursivef_);
    void (*load_fixed_pols_recursivef)(void *pSetupCtx_, void *pConstTree, void *d_buffers_);

    // Final SNARK
    void *(*init_final_snark_prover)(char* zkeyFile, void* d_buffers_recursivef);
    void (*free_final_snark_prover)(void *snark_prover);
    uint64_t (*get_snark_protocol_id)(void *snark_prover);
    void (*gen_final_snark_proof)(void *snark_prover, void *circomWitnessFinal, uint8_t* proof, uint8_t* publicsSnark, void* d_buffers_recursivef);
    void (*pre_allocate_final_snark_prover)(void *snark_prover, void* unified_buffer_gpu, void* d_buffers_recursivef);
    void *(*reserve_recursivef_aux_trace)(void *d_buffers_recursivef, uint64_t bytes, uint64_t *out_bytes);
};

// Active backend pointer — set via set_gpu_mode()
extern std::atomic<StarksBackend*> active_backend;

// True when the GPU backend is active, as opposed to merely compiled in.
bool starks_gpu_mode_active();

// CPU backend (always available)
extern StarksBackend cpu_backend;

#ifdef __USE_CUDA__
// GPU backend (only in unified build)
extern StarksBackend gpu_backend;
#endif

#endif
