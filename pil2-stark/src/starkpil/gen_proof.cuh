#ifndef GEN_PROOF_CUH
#define GEN_PROOF_CUH

#include "starks.hpp"
#include "starks_api_internal.cuh"
#include "cuda_utils.cuh"
#include "goldilocks_tooling.cuh"
#include "expressions_gpu.cuh"
#include "starks_gpu.cuh"
#include "hints.cuh"
#include "gpu_timer.cuh"
#include "cuda_graph_cache.cuh"
#include "stir/stir_gpu.cuh"
#include "blake3_goldilocks.cuh"
#include "stream_commit.cuh"
#include <iomanip>

// TOTO list: //rick
// carregar-me els d_trees
// _inplace not good name

void calculateWitnessExpr_gpu(SetupCtx& setupCtx, StepsParams& h_params, StepsParams *d_params, ExpressionsGPU *expressionsCtxGPU, ExpsArguments *d_expsArgs, DestParamsGPU *d_destParams, Goldilocks::Element *pinned_exps_params, Goldilocks::Element *pinned_exps_args, uint64_t& countId, TimerGPU &timer, cudaStream_t stream) {

    uint64_t nWitnessHints = setupCtx.expressionsBin.getNumberHintIdsByName("witness_calc");
    if(nWitnessHints > 0) {
        uint64_t witnessHints[nWitnessHints];
        setupCtx.expressionsBin.getHintIdsByName(witnessHints, "witness_calc");
        std::string hintFieldDest[nWitnessHints];
        std::string hintField[nWitnessHints];
        HintFieldOptions hintOptions[nWitnessHints];
        for(uint64_t i = 0; i < nWitnessHints; i++) {
            hintFieldDest[i] = "reference";
            hintField[i] = "expression";
            HintFieldOptions options;
            hintOptions[i] = options;
        }

        calculateExprGPU(setupCtx, h_params, d_params, nWitnessHints, witnessHints, hintFieldDest, hintField, hintOptions, expressionsCtxGPU, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
    }
}

// The im_col/im_airval hints do not depend on `prod`: they read cm1 + stage-2 challenges and write
// the same "reference" destinations either way, so evaluating them inside calculateWitnessSTD_gpu ran
// the whole set twice whenever an AIR has both a gprod and a gsum column.
void calculateImHints_gpu(SetupCtx& setupCtx, StepsParams& h_params, StepsParams *d_params, ExpressionsGPU *expressionsCtxGPU, ExpsArguments *d_expsArgs, DestParamsGPU *d_destParams, Goldilocks::Element *pinned_exps_params, Goldilocks::Element *pinned_exps_args, uint64_t& countId, TimerGPU &timer, cudaStream_t stream) {
    if(setupCtx.expressionsBin.getNumberHintIdsByName("gprod_col") == 0 && setupCtx.expressionsBin.getNumberHintIdsByName("gsum_col") == 0) return;

    uint64_t nImHints = setupCtx.expressionsBin.getNumberHintIdsByName("im_col");
    uint64_t nImHintsAirVals = setupCtx.expressionsBin.getNumberHintIdsByName("im_airval");
    uint64_t nImTotalHints = nImHints + nImHintsAirVals;
    if(nImTotalHints == 0) return;

    uint64_t imHints[nImTotalHints];
    setupCtx.expressionsBin.getHintIdsByName(imHints, "im_col");
    setupCtx.expressionsBin.getHintIdsByName(&imHints[nImHints], "im_airval");
    std::string hintFieldDest[nImTotalHints];
    std::string hintField1[nImTotalHints];
    std::string hintField2[nImTotalHints];
    HintFieldOptions hintOptions1[nImTotalHints];
    HintFieldOptions hintOptions2[nImTotalHints];
    for(uint64_t i = 0; i < nImTotalHints; i++) {
        hintFieldDest[i] = "reference";
        hintField1[i] = "numerator";
        hintField2[i] = "denominator";
        HintFieldOptions options1;
        HintFieldOptions options2;
        options2.inverse = true;
        hintOptions1[i] = options1;
        hintOptions2[i] = options2;
    }

    multiplyHintFieldsGPU(setupCtx, h_params, d_params, nImTotalHints, imHints, hintFieldDest, hintField1, hintField2, hintOptions1, hintOptions2, expressionsCtxGPU, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
}

void calculateWitnessSTD_gpu(SetupCtx& setupCtx, StepsParams& h_params, StepsParams *d_params, bool prod, ExpressionsGPU *expressionsCtxGPU, ExpsArguments *d_expsArgs, DestParamsGPU *d_destParams, Goldilocks::Element *pinned_exps_params, Goldilocks::Element *pinned_exps_args, uint64_t& countId, TimerGPU &timer, cudaStream_t stream) {

    std::string name = prod ? "gprod_col" : "gsum_col";
    if(setupCtx.expressionsBin.getNumberHintIdsByName(name) == 0) return;
    uint64_t hint[1];
    setupCtx.expressionsBin.getHintIdsByName(hint, name);

    HintFieldOptions options1;
    HintFieldOptions options2;
    options2.inverse = true;

    std::string hintFieldNameAirgroupVal = setupCtx.starkInfo.airgroupValuesMap.size() > 0 ? "result" : "";

    accMulHintFieldsGPU(setupCtx, h_params, d_params, hint[0], "reference", hintFieldNameAirgroupVal, "numerator_air", "denominator_air",options1, options2, !prod,expressionsCtxGPU, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
    updateAirgroupValueGPU(setupCtx, h_params, d_params, hint[0], hintFieldNameAirgroupVal, "numerator_direct", "denominator_direct", options1, options2, !prod, expressionsCtxGPU, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
}

// cm1Upper: this proof's upper stage-1 tree from its slot commit; uploaded instead of built.
void genProof_gpu(SetupCtx& setupCtx, gl64_t *d_aux_trace, gl64_t *d_const_pols, gl64_t *d_const_tree, uint32_t stream_id, uint64_t instance_id, DeviceCommitBuffers *d_buffers, AirInstanceInfo *air_instance_info, TimerGPU &timer, cudaStream_t stream, bool recursive = false, bool reuse_constants = false, bool fixedTreePending = false, const Cm1UpperTree *cm1Upper = nullptr) {
    const bool stirLdt = setupCtx.starkInfo.starkStruct.lowDegreeTest == LowDegreeTestKind::STIR;
    if (stirLdt && setupCtx.starkInfo.starkStruct.verificationHashType != "GL") {
        zklog.error("genProof_gpu: STIR supports GL verification hashes only");
        exitProcess();
    }
    // On a basic air `recursive` means selfContained, whose cm1 root must precede stage 2.
    if (recursive && setupCtx.starkInfo.inplaceStageCommit) {
        zklog.error("genProof_gpu: self-contained proofs of basic airs are not supported by the "
                    "in-place stage commit (the cm1 root would be needed before stage 2)");
        exitProcess();
    }
    // Per-stream timer is reused: drop categories left open by an aborted job, and the load
    // phase's, so KERNELS CONTRIBUTIONS covers the proof window only.
    TimerResetCategoriesGPU(timer);
    TimerClearCategoriesGPU(timer);
    TimerStartGPU(timer, STARK_GPU_PROOF);
    TimerStartGPU(timer, STARK_STEP_0);

#ifdef USE_CUDA_GRAPH
    // Point the thread-local capture cache at THIS stream's cache for the duration of the
    // proof, and clear it on exit. Every capture region lives in this call tree, so clearing
    // here means any future beginCapture reached from another path (with current() unset)
    // faults loudly instead of silently reusing this stream's cache with another's buffers.
    cudagraph::current() = d_buffers->streamsData[stream_id].graph_cache.get();
    cudaGetLastError();
    struct GraphCtxGuard {
        ~GraphCtxGuard() { cudagraph::current() = nullptr; }
    } graphCtxGuard;
#endif

    uint64_t countId = 0;
    // Per-air identity for every capture-region key on this proof (setups are stable
    // heap objects for the process lifetime; caches are per-stream).
    //
    // Capture-region key tags (ASCII), all mixed with graphCtxId so every
    // (air, stream, region) gets its own graph:
    //   0x57455850 "WEXP"  witness expressions
    //   0x434d5431 "CM1"   commit stage 1 (+ recursive)
    //   0x53544432 "STD2"  stage-2 getFields + circuitType put + gsum/gprod + im hints (+ recursive)
    //   0x494d504c "IMPL"  im pols
    //   0x434d5432 "CM2"   commit stage 2 + airValues transcript puts
    //   0x51455850 "QEXP"  Q expression
    //   0x434d5451 "CMQ"   commit stage Q
    //   0x4556414c "EVAL"  evals memset + LEv/evmap + evals transcript + FRI challenges
    //   0x46524950 "FRIP"  calculateXis + computeX
    //   0x46524558 "FREX"  FRI expression
    //   0x465249   "FRI"   FRI fold+merkelize step (+ step in key)
    //   0x4752494e "GRIN"  grinding (+ grindingBits in key)
    //   0x515559   "QUY"   query proofs (+ d_const_tree in key: preloaded trees repoint it)
    //   0x53544952 "STIR"  whole STIR low-degree test incl. stage-tree openings (+ d_const_tree)
    const uint64_t graphCtxId = (uint64_t)(uintptr_t)&setupCtx;

    // Pipeline: pinned params/proof staging is parity-sliced by launchSeq (incremented at
    // the ring push after this call), so the proof enqueued behind the running one never
    // overwrites staging it may still be copying. Every ring launch follows the parity;
    // recursive-class streams have no ring.
    const uint32_t pipeSlot = d_buffers->pipelineMode
        ? (uint32_t)(d_buffers->streamsData[stream_id].launchSeq & 1) : 0;
    StepsParams *params_pinned = d_buffers->streamsData[stream_id].pinned_params + pipeSlot;
    Goldilocks::Element *proof_buffer_pinned = d_buffers->streamsData[stream_id].pinned_buffer_proof
        + (uint64_t)pipeSlot * d_buffers->streamsData[stream_id].maxProofSize;
    // Same parity for the interpreter's exps staging (stageExpsSlot poisons captures, so a
    // replay never reads it; the hazard is the queued H2D of the previous proof).
    Goldilocks::Element *pinned_exps_params = d_buffers->streamsData[stream_id].pinned_buffer_exps_params
        + (uint64_t)pipeSlot * ((uint64_t)PINNED_EXPS_SLOTS * 2 * sizeof(DestParamsGPU) / sizeof(Goldilocks::Element));
    Goldilocks::Element *pinned_exps_args = d_buffers->streamsData[stream_id].pinned_buffer_exps_args
        + (uint64_t)pipeSlot * ((uint64_t)PINNED_EXPS_SLOTS * sizeof(ExpsArguments) / sizeof(Goldilocks::Element));
    TranscriptGL_GPU *d_transcript = d_buffers->streamsData[stream_id].transcript;
    TranscriptGL_GPU *d_transcript_helper = d_buffers->streamsData[stream_id].transcript_helper;
    StepsParams *d_params =  d_buffers->streamsData[stream_id].params;
    ExpsArguments *d_expsArgs = d_buffers->streamsData[stream_id].d_expsArgs;
    DestParamsGPU *d_destParams = d_buffers->streamsData[stream_id].d_destParams;

    uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;
    uint64_t NExtended = 1 << setupCtx.starkInfo.starkStruct.nBitsExt;

    Goldilocks::Element *pConstPolsExtendedTreeAddress = (Goldilocks::Element *)d_const_tree;
    Goldilocks::Element *pCustomCommitsFixed = (Goldilocks::Element *)d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("custom_fixed", false)];
    
    Starks<Goldilocks::Element> starks(setupCtx, nullptr, nullptr, false, false);
    // Every tree's source/nodes is set HERE, outside every capture region: a graph replay skips
    // host code, so a setter inside a region body leaves a fresh (per-proof) tree object with
    // its pointers unset for anything that runs after the replay (proveQueries_inplace).
    for (uint64_t s = 0; s < setupCtx.starkInfo.nStages + 1; s++) {
        std::string sec = "cm" + std::to_string(s + 1);
        starks.treesGL[s]->setSource((Goldilocks::Element *)d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair(sec, true)]);
        starks.treesGL[s]->setNodes((Goldilocks::Element *)d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("mt" + std::to_string(s + 1), true)]);
    }
    starks.treesGL[setupCtx.starkInfo.nStages + 1]->setSource(pConstPolsExtendedTreeAddress);
    starks.treesGL[setupCtx.starkInfo.nStages + 1]->setNodes(&pConstPolsExtendedTreeAddress[setupCtx.starkInfo.nConstants * NExtended]);
    for(uint64_t i = 0; i < setupCtx.starkInfo.customCommits.size(); i++) {
        uint64_t nCols = setupCtx.starkInfo.mapSectionsN[setupCtx.starkInfo.customCommits[i].name + "0"];
            starks.treesGL[setupCtx.starkInfo.nStages + 2 + i]->setSource(&pCustomCommitsFixed[N * nCols]);
            starks.treesGL[setupCtx.starkInfo.nStages + 2 + i]->setNodes(&pCustomCommitsFixed[(N + NExtended) * nCols]);
    }

    uint64_t nFieldElements = setupCtx.starkInfo.starkStruct.verificationHashType == std::string("BN128") ? 1 : HASH_SIZE;
    
    uint64_t offsetCm1 = setupCtx.starkInfo.mapOffsets[std::make_pair("cm1", false)];
    uint64_t offsetPublicInputs = setupCtx.starkInfo.mapOffsets[std::make_pair("publics", false)];
    uint64_t offsetAirgroupValues = setupCtx.starkInfo.mapOffsets[std::make_pair("airgroupvalues", false)];
    uint64_t offsetAirValues = setupCtx.starkInfo.mapOffsets[std::make_pair("airvalues", false)];
    uint64_t offsetProofValues = setupCtx.starkInfo.mapOffsets[std::make_pair("proofvalues", false)];
    uint64_t offsetEvals = setupCtx.starkInfo.mapOffsets[std::make_pair("evals", false)];
    uint64_t offsetChallenges = setupCtx.starkInfo.mapOffsets[std::make_pair("challenges", false)];
    uint64_t offsetFriQueries = setupCtx.starkInfo.mapOffsets[std::make_pair("fri_queries", false)];
    uint64_t offsetChallenge = setupCtx.starkInfo.mapOffsets[std::make_pair("challenge", false)];
    uint64_t offsetNonce = setupCtx.starkInfo.mapOffsets[std::make_pair("nonce", false)];
    uint64_t offsetNonceBlocks = setupCtx.starkInfo.mapOffsets[std::make_pair("nonce_blocks", false)];
    uint64_t offsetInputHashNonce = setupCtx.starkInfo.mapOffsets[std::make_pair("input_hash_nonce", false)];
    uint64_t offsetProofQueries = setupCtx.starkInfo.mapOffsets[std::make_pair("proof_queries", false)];
    uint64_t offsetConstPols = setupCtx.starkInfo.mapOffsets[std::make_pair("const", false)];

    Goldilocks::Element *packed_const_pols = (Goldilocks::Element *)d_const_pols;
    Goldilocks::Element *d_const_pols_unpacked = (Goldilocks::Element *)d_aux_trace + offsetConstPols;
    if(!reuse_constants) {
        uint64_t* d_num_packed_words = (uint64_t*) d_const_pols;
        unpack_fixed(d_num_packed_words, (uint64_t*)(packed_const_pols + 1), (uint64_t*)(packed_const_pols + 1 + setupCtx.starkInfo.nConstants), (uint64_t*)d_const_pols_unpacked, setupCtx.starkInfo.nConstants, N, stream, timer);
        CHECKCUDAERR(cudaGetLastError());
    }

    StepsParams h_params = {
        trace : (Goldilocks::Element *)d_aux_trace + offsetCm1,
        aux_trace : (Goldilocks::Element *)d_aux_trace,
        publicInputs : (Goldilocks::Element *)d_aux_trace + offsetPublicInputs,
        proofValues : (Goldilocks::Element *)d_aux_trace + offsetProofValues,
        challenges : (Goldilocks::Element *)d_aux_trace + offsetChallenges,
        airgroupValues : (Goldilocks::Element *)d_aux_trace + offsetAirgroupValues,
        airValues : (Goldilocks::Element *)d_aux_trace + offsetAirValues,
        evals : (Goldilocks::Element *)d_aux_trace + offsetEvals,
        xDivXSub : nullptr,
        pConstPolsAddress: d_const_pols_unpacked,
        pConstPolsExtendedTreeAddress,
        pCustomCommitsFixed,
    };

    memcpy(params_pinned, &h_params, sizeof(StepsParams));
    
    CHECKCUDAERR(cudaMemcpyAsync(d_params, params_pinned, sizeof(StepsParams), cudaMemcpyHostToDevice, stream));
    
    Goldilocks::Element *d_challenge = (Goldilocks::Element *)d_aux_trace + offsetChallenge;
    
    Goldilocks::Element *d_nonce = (Goldilocks::Element *)d_aux_trace + offsetNonce;

    Goldilocks::Element *d_nonceBlocks = (Goldilocks::Element *)d_aux_trace + offsetNonceBlocks;

    uint64_t *friQueries_gpu = (uint64_t *)d_aux_trace + offsetFriQueries;

    gl64_t *d_queries_buff = (gl64_t *)d_aux_trace + offsetProofQueries;
    uint64_t nTrees = setupCtx.starkInfo.nStages + setupCtx.starkInfo.customCommits.size() + 2;

    TimerStartCategoryGPU(timer, TRANSCRIPT);
    d_transcript->reset(stream);
    if (recursive) {
        d_transcript->put(air_instance_info->verkeyRoot, HASH_SIZE, stream);
        if (setupCtx.starkInfo.nPublics > 0)
        {
            if (!setupCtx.starkInfo.starkStruct.hashCommits)
            {
                d_transcript->put(h_params.publicInputs, setupCtx.starkInfo.nPublics, stream);
            }
            else
            {
                calculateHash(d_transcript_helper, h_params.challenges, setupCtx, h_params.publicInputs, setupCtx.starkInfo.nPublics, stream);
                d_transcript->put(h_params.challenges, HASH_SIZE, stream);
            }
        }
    } else {
       if (air_instance_info->d_circuitType == nullptr || setupCtx.starkInfo.nStages < 2) {
           zklog.error("genProof_gpu: a basic air needs a circuitType and stage 2 to absorb it after; regenerate the setup");
           exitProcess();
       }
       d_transcript->put(d_challenge, FIELD_EXTENSION, stream);
    }
    TimerStopCategoryGPU(timer, TRANSCRIPT);

    uint64_t offsetTraceLanding = setupCtx.starkInfo.getTraceLandingOffset();
    if (d_buffers->packedTrace && air_instance_info->is_packed) {
        uint64_t nCols = setupCtx.starkInfo.mapSectionsN["cm1"];
        unpack_trace(air_instance_info, (uint64_t*)h_params.aux_trace + offsetTraceLanding, (uint64_t*)h_params.trace, nCols, N, stream, timer);
    } else {
        fromRowMajorToColMajor(N, setupCtx.starkInfo.mapSectionsN["cm1"], (gl64_t *)h_params.aux_trace + offsetTraceLanding, (gl64_t*)h_params.trace, resolveLayout(setupCtx.starkInfo.starkStruct.nBits, setupCtx.starkInfo.mapSectionsN["cm1"]), stream);
    }
    
    cudagraph::run(cudagraph::key(0x57455850ULL, graphCtxId), countId, stream, [&] {
        calculateWitnessExpr_gpu(setupCtx, h_params, d_params, air_instance_info->expressions_gpu, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
    });
    TimerStopGPU(timer, STARK_STEP_0);

    // In place, cm1 is extended over itself, so it commits after the stage-2 witness has read it.
    // The transcript is unchanged: a non-recursive proof never absorbs the cm1 root.
    const uint64_t NExtCm1 = 1ull << setupCtx.starkInfo.starkStruct.nBitsExt;
    uint64_t *cm1UpperPinned = nullptr;
    uint64_t cm1UpperAt = 0;
    if (cm1Upper != nullptr && !recursive && !stirLdt && d_buffers->streamsData[stream_id].pinned_cm1_upper != nullptr &&
        cm1Upper->words.size() <= CM1_UPPER_LEVEL_MAX_WORDS) {
        const uint64_t fullAt = streamCommitUpperOffset(NExtCm1, CM1_UPPER_LEVEL);
        if (fullAt >= NExtCm1 * HASH_SIZE &&
            fullAt - NExtCm1 * HASH_SIZE + cm1Upper->words.size() == setupCtx.starkInfo.getNumNodesMTCommit(NExtCm1)) {
            cm1UpperAt = fullAt - NExtCm1 * HASH_SIZE;
            cm1UpperPinned = d_buffers->streamsData[stream_id].pinned_cm1_upper + (uint64_t)pipeSlot * CM1_UPPER_LEVEL_MAX_WORDS;
            memcpy(cm1UpperPinned, cm1Upper->words.data(), cm1Upper->words.size() * sizeof(uint64_t));
        }
    }
    gl64_t *d_nodesCm1 = d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("mt1", true)];
    auto commitStage1 = [&] {
        TimerStartGPU(timer, STARK_COMMIT_STAGE_1);
        const bool upload = cm1UpperPinned != nullptr;
        cudagraph::run(cudagraph::key(0x434d5431ULL, graphCtxId, recursive, upload), countId, stream, [&] {
        commitStage_inplace(1, setupCtx, starks.treesGL, (gl64_t*) h_params.trace, (gl64_t*)h_params.aux_trace, recursive ? d_transcript : nullptr, timer, stream, 0, upload);
        });
        if (upload) {
            // After the LDE, which uses the tree area as scratch.
            CHECKCUDAERR(cudaMemcpyAsync(d_nodesCm1 + cm1UpperAt, cm1UpperPinned, cm1Upper->words.size() * sizeof(uint64_t),
                                         cudaMemcpyHostToDevice, stream));
        }
        TimerStopGPU(timer, STARK_COMMIT_STAGE_1);
    };
    if (!setupCtx.starkInfo.inplaceStageCommit) commitStage1();

    TimerStartGPU(timer, STARK_CALCULATE_WITNESS_STD);
    cudagraph::run(cudagraph::key(0x53544432ULL, graphCtxId, recursive), countId, stream, [&] {
    TimerStartCategoryGPU(timer, TRANSCRIPT);
    for (uint64_t i = 0; i < setupCtx.starkInfo.challengesMap.size(); i++) {
        if(setupCtx.starkInfo.challengesMap[i].stage == 2) {
            d_transcript->getField((uint64_t *)&h_params.challenges[i * FIELD_EXTENSION], stream);
        }
    }
    // The air's identity, after the stage-2 (bus) challenges every air shares.
    if (!recursive) d_transcript->put(air_instance_info->d_circuitType, 1, stream);
    TimerStopCategoryGPU(timer, TRANSCRIPT);
    calculateImHints_gpu(setupCtx, h_params, d_params, air_instance_info->expressions_gpu, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
    calculateWitnessSTD_gpu(setupCtx, h_params, d_params, true, air_instance_info->expressions_gpu, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
    calculateWitnessSTD_gpu(setupCtx, h_params, d_params, false, air_instance_info->expressions_gpu, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);

    });
    TimerStopGPU(timer, STARK_CALCULATE_WITNESS_STD);

    // Own capture region so the section timers stay outside every region body: a replay returns
    // before the body, so a start/stop pair split across it loses the stop event.
    TimerStartGPU(timer, CALCULATE_IM_POLS);
    cudagraph::run(cudagraph::key(0x494d504cULL, graphCtxId), countId, stream, [&] {
        calculateImPolsExpressions(setupCtx, air_instance_info->expressions_gpu, h_params, d_params, 2, d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream);
    });
    TimerStopGPU(timer, CALCULATE_IM_POLS);

    if (setupCtx.starkInfo.inplaceStageCommit) commitStage1();
    
    TimerStartGPU(timer, STARK_COMMIT_STAGE_2);
    cudagraph::run(cudagraph::key(0x434d5432ULL, graphCtxId), countId, stream, [&] {
    commitStage_inplace(2, setupCtx, starks.treesGL, (gl64_t*)h_params.trace, (gl64_t*)h_params.aux_trace, d_transcript, timer, stream);

    uint64_t a = 0;
    TimerStartCategoryGPU(timer, TRANSCRIPT);
    for(uint64_t i = 0; i < setupCtx.starkInfo.airValuesMap.size(); i++) {
        if(setupCtx.starkInfo.airValuesMap[i].stage == 1) a++;
        if(setupCtx.starkInfo.airValuesMap[i].stage == 2) {
            d_transcript->put(&h_params.airValues[a], FIELD_EXTENSION, stream);
            a += 3;
        }
    }
    // Bind airgroupvalues to the transcript.
    uint64_t ag_off = 0;
    for(uint64_t i = 0; i < setupCtx.starkInfo.airgroupValuesMap.size(); i++) {
        uint64_t width = setupCtx.starkInfo.airgroupValuesMap[i].stage == 1 ? 1 : FIELD_EXTENSION;
        if(setupCtx.starkInfo.airgroupValuesMap[i].stage <= 2) {
            d_transcript->put(&h_params.airgroupValues[ag_off], width, stream);
        }
        ag_off += width;
    }
    TimerStopCategoryGPU(timer, TRANSCRIPT);
    });
    TimerStopGPU(timer, STARK_COMMIT_STAGE_2);
    TimerStartGPU(timer, STARK_STEP_Q);
    TimerStartCategoryGPU(timer, TRANSCRIPT);
    for (uint64_t i = 0; i < setupCtx.starkInfo.challengesMap.size(); i++)
    {
        if(setupCtx.starkInfo.challengesMap[i].stage == setupCtx.starkInfo.nStages + 1) {
            d_transcript->getField((uint64_t *)&h_params.challenges[i * FIELD_EXTENSION], stream);
        }
    }
    TimerStopCategoryGPU(timer, TRANSCRIPT);
    uint64_t zi_offset = setupCtx.starkInfo.mapOffsets[std::make_pair("zi", true)];
    // The zerofier is what the Q expression divides by, and it spans the extended domain.
    TimerStartCategoryGPU(timer, EXPRESSIONS);
    computeZerofier(h_params.aux_trace + zi_offset, setupCtx.starkInfo.starkStruct.nBits, setupCtx.starkInfo.starkStruct.nBitsExt, stream);
    TimerStopCategoryGPU(timer, EXPRESSIONS);

    if (fixedTreePending) {
        // Rebuilt on the stream's lane since launch (prebuildFixedTree); Q is its first reader.
        // Outside the capture regions: an event from another stream cannot be waited inside one.
        CHECKCUDAERR(cudaStreamWaitEvent(stream, d_buffers->streamsData[stream_id].fixedTreeDone, 0));
    }

    TimerStartGPU(timer, STARK_QUOTIENT_POLYNOMIAL);
    cudagraph::run(cudagraph::key(0x51455850ULL, graphCtxId), countId, stream, [&] {
        calculateExpressionQ(setupCtx, air_instance_info->expressions_gpu, d_params, (Goldilocks::Element *)(h_params.aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)]), d_expsArgs, d_destParams, pinned_exps_params, pinned_exps_args, countId, timer, stream, qStepLgFor(setupCtx.starkInfo));
    });
    TimerStopGPU(timer, STARK_QUOTIENT_POLYNOMIAL);
    const uint32_t qStepLg = air_instance_info->expressions_gpu->qStepLgUsed;
    cudagraph::run(cudagraph::key(0x434d5451ULL, graphCtxId), countId, stream, [&] {
        commitStage_inplace(setupCtx.starkInfo.nStages + 1, setupCtx, starks.treesGL, (gl64_t *)h_params.trace, (gl64_t *)h_params.aux_trace, d_transcript, timer, stream, qStepLg);
    });
    TimerStopGPU(timer, STARK_STEP_Q);
    TimerStartGPU(timer, STARK_STEP_EVALS);
    
    uint64_t xiChallengeIndex = 0;
    TimerStartCategoryGPU(timer, TRANSCRIPT);
    for (uint64_t i = 0; i < setupCtx.starkInfo.challengesMap.size(); i++)
    {
        if(setupCtx.starkInfo.challengesMap[i].stage == setupCtx.starkInfo.nStages + 2) {
            if(setupCtx.starkInfo.challengesMap[i].stageId == 0) xiChallengeIndex = i;
            d_transcript->getField((uint64_t *)&h_params.challenges[i * FIELD_EXTENSION], stream);
        }
    }
    TimerStopCategoryGPU(timer, TRANSCRIPT);

    Goldilocks::Element *d_xiChallenge = &h_params.challenges[xiChallengeIndex * FIELD_EXTENSION];
    gl64_t * d_LEv = (gl64_t *) h_params.aux_trace +setupCtx.starkInfo.mapOffsets[std::make_pair("lev", false)];

    cudagraph::run(cudagraph::key(0x4556414cULL, graphCtxId), countId, stream, [&] {
    computeLEv_inplace(d_xiChallenge, setupCtx.starkInfo.starkStruct.nBits, setupCtx.starkInfo.starkStruct.nBitsExt, d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("lev_helper", false)], d_LEv, timer, stream);
    evmap_inplace(setupCtx, h_params, air_instance_info, (Goldilocks::Element*)d_LEv, timer, stream);
    
    TimerStartCategoryGPU(timer, TRANSCRIPT);
    if(!setupCtx.starkInfo.starkStruct.hashCommits) {
        d_transcript->put(h_params.evals, setupCtx.starkInfo.evMap.size() * FIELD_EXTENSION, stream);
    } else {
        calculateHash(d_transcript_helper, d_challenge, setupCtx, h_params.evals, setupCtx.starkInfo.evMap.size() * FIELD_EXTENSION, stream);
        d_transcript->put(d_challenge, HASH_SIZE, stream);
    }

    // Challenges for the DEEP polynomial
    for (uint64_t i = 0; i < setupCtx.starkInfo.challengesMap.size(); i++)
    {
        if(setupCtx.starkInfo.challengesMap[i].stage == setupCtx.starkInfo.nStages + 3) {
            d_transcript->getField((uint64_t *)&h_params.challenges[i * FIELD_EXTENSION], stream);
        }
    }
    TimerStopCategoryGPU(timer, TRANSCRIPT);
    });
    TimerStopGPU(timer, STARK_STEP_EVALS);
    //--------------------------------
    // 6. Compute FRI
    //--------------------------------
    TimerStartGPU(timer, STARK_STEP_FRI);
    // Own capture region, as CALCULATE_IM_POLS: inside the FRIP body these two lost every replay.
    TimerStartGPU(timer, STARK_FRI_POLYNOMIAL);
    TimerStartCategoryGPU(timer, EXPRESSIONS);
    cudagraph::run(cudagraph::key(0x46524558ULL, graphCtxId), countId, stream, [&] {
        calculateFRIExpression(setupCtx, h_params, air_instance_info, d_xiChallenge, stream);
    });
    TimerStopCategoryGPU(timer, EXPRESSIONS);
    TimerStopGPU(timer, STARK_FRI_POLYNOMIAL);
    uint64_t deepPol_offset = setupCtx.starkInfo.mapOffsets[std::make_pair("f", true)];
    gl64_t *d_deepPol = (gl64_t *)(h_params.aux_trace + deepPol_offset);
    if (stirLdt) {
        // STIR replaces FRI's fold, grinding and query phase; f_0 is the DEEP polynomial in "f".
        StirParams stirParams = stirParamsFromStarkInfo(setupCtx.starkInfo);
        StirGpuIo io{(gl64_t *)d_aux_trace, setupCtx.starkInfo.stirLayout(), d_deepPol, friQueries_gpu,
                     (uint64_t *)((Goldilocks::Element *)d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("fri_queries_perm", false)]),
                     (uint64_t *)d_nonce, (uint64_t *)d_nonceBlocks,
                     (uint64_t *)((Goldilocks::Element *)d_aux_trace + offsetInputHashNonce),
                     &d_queries_buff[nTrees * setupCtx.starkInfo.starkStruct.nQueries * setupCtx.starkInfo.maxProofBuffSize],
                     setupCtx.starkInfo.starkStruct.nQueries * setupCtx.starkInfo.maxProofBuffSize};
        auto openStageTrees = [&] {
            proveQueries_inplace(setupCtx, d_queries_buff, friQueries_gpu, setupCtx.starkInfo.starkStruct.nQueries, starks.treesGL, nTrees,
                                 d_aux_trace, d_const_tree, setupCtx.starkInfo.nStages, stream);
        };
        // Not FRI: foldStir's fold_inplace opens FRI itself, and a nested start drops the outer pair.
        TimerStartCategoryGPU(timer, STIR);
        // d_const_tree joins the key as in QUY: openStageTrees reads the const tree through it.
        cudagraph::run(cudagraph::key(0x53544952ULL, graphCtxId, (uint64_t)(uintptr_t)d_const_tree), countId, stream, [&] {
            stirProve_gpu(stirParams, io, d_transcript, d_transcript_helper, openStageTrees, timer, stream);
        });
        TimerStopCategoryGPU(timer, STIR);
    } else {
        for(uint64_t step = 0; step < setupCtx.starkInfo.starkStruct.logDomainSizes.size() - 1; ++step) { 
            Goldilocks::Element *src = h_params.aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("fri_" + to_string(step + 1), true)];
            starks.treesFRI[step]->setSource(src);

            if(setupCtx.starkInfo.starkStruct.verificationHashType == "GL") {
                Goldilocks::Element *pBuffNodesGL = h_params.aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("mt_fri_" + to_string(step + 1), true)];
                starks.treesFRI[step]->setNodes(pBuffNodesGL);
            }
        }

        uint64_t nBitsExt =  setupCtx.starkInfo.starkStruct.logDomainSizes[0];

        for (uint64_t step = 0; step < setupCtx.starkInfo.starkStruct.logDomainSizes.size(); step++)
        {
            uint64_t currentBits = setupCtx.starkInfo.starkStruct.logDomainSizes[step];

            cudagraph::run(cudagraph::key(0x465249ULL, graphCtxId, step, nBitsExt, currentBits), countId, stream, [&] {
                if (step > 0) {
                    uint64_t prevBits = setupCtx.starkInfo.starkStruct.logDomainSizes[step - 1];
                    fold_inplace(step, deepPol_offset, d_challenge, nBitsExt, prevBits, currentBits, d_aux_trace, timer, stream);
                }
                if (step < setupCtx.starkInfo.starkStruct.logDomainSizes.size() - 1)
                {
                    merkelizeFRI_inplace(setupCtx, h_params, step, d_deepPol, starks.treesFRI[step], currentBits, setupCtx.starkInfo.starkStruct.logDomainSizes[step + 1], d_transcript, timer, stream);
                }
                else
                {
                    // With finalPolCoefs f_M is sent as its coefficients, which overwrite its values at d_deepPol.
                    uint64_t nFinalCoefs = setupCtx.starkInfo.starkStruct.friFinalPolSize();
                    if (setupCtx.starkInfo.starkStruct.finalPolCoefs) friFinalPolCoefficientsGPU((gl64_t *)d_deepPol, currentBits, nFinalCoefs, stream);
                    if(!setupCtx.starkInfo.starkStruct.hashCommits) {
                        d_transcript->put((Goldilocks::Element *)d_deepPol, nFinalCoefs * FIELD_EXTENSION, stream);
                    } else {
                        calculateHash(d_transcript_helper, d_challenge, setupCtx, (Goldilocks::Element *)d_deepPol, nFinalCoefs * FIELD_EXTENSION, stream);
                        d_transcript->put(d_challenge, HASH_SIZE, stream);
                    }
                }
                d_transcript->getField((uint64_t *)d_challenge, stream);
            });
        }

        TimerStartCategoryGPU(timer, GRINDING);
        Goldilocks::Element *d_input_hash_nonce = (Goldilocks::Element *)d_aux_trace + offsetInputHashNonce;
        CHECKCUDAERR(cudaMemcpyAsync(d_input_hash_nonce, d_challenge, FIELD_EXTENSION * sizeof(Goldilocks::Element), cudaMemcpyDeviceToDevice, stream));
        cudagraph::run(cudagraph::key(0x4752494EULL, graphCtxId, setupCtx.starkInfo.starkStruct.grindingBitsQueries), countId, stream, [&] {
            runGrindingGPU((uint64_t *)d_nonce, (uint64_t *)d_nonceBlocks, (uint64_t *)d_input_hash_nonce, setupCtx.starkInfo.starkStruct.grindingBitsQueries, stream);
        });
        CHECKCUDAERR(cudaGetLastError());
        TimerStopCategoryGPU(timer, GRINDING);

        TimerStartCategoryGPU(timer, FRI);
        d_transcript_helper->reset(stream);
        d_transcript_helper->put2(d_challenge, FIELD_EXTENSION, d_nonce, 1, stream);
        Goldilocks::Element *permScratch = (Goldilocks::Element *)d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("fri_queries_perm", false)];
        d_transcript_helper->getPermutations(friQueries_gpu, setupCtx.starkInfo.starkStruct.nQueries, setupCtx.starkInfo.starkStruct.logDomainSizes[0], permScratch, stream);
        if (cm1UpperPinned != nullptr) {
            // Rebuild the lower levels the queries open.
            const uint64_t nColsCm1 = setupCtx.starkInfo.mapSectionsN["cm1"];
            Blake3GoldilocksGPU::rebuildQueriedSubtreesNoLeaves(
                (uint64_t *)d_nodesCm1, (const uint64_t *)(d_aux_trace + setupCtx.starkInfo.mapOffsets[std::make_pair("cm1", true)]),
                nColsCm1, NExtCm1, resolveLayout(setupCtx.starkInfo.starkStruct.nBits, nColsCm1), friQueries_gpu,
                setupCtx.starkInfo.starkStruct.nQueries, CM1_UPPER_LEVEL, stream);
        }

        // d_const_tree joins the key: preloaded const trees give the same air a different
        // (but per-stream-stable) tree pointer, and the query kernels read through it.
        cudagraph::run(cudagraph::key(0x515559ULL, graphCtxId, (uint64_t)(uintptr_t)d_const_tree, nTrees, setupCtx.starkInfo.starkStruct.nQueries, setupCtx.starkInfo.starkStruct.logDomainSizes.size()), countId, stream, [&] {
            proveQueries_inplace(setupCtx, d_queries_buff, friQueries_gpu, setupCtx.starkInfo.starkStruct.nQueries, starks.treesGL, nTrees, d_aux_trace, d_const_tree, setupCtx.starkInfo.nStages, stream);
            for(uint64_t step = 0; step < setupCtx.starkInfo.starkStruct.logDomainSizes.size() - 1; ++step) {
                proveFRIQueries_inplace(setupCtx, &d_queries_buff[(nTrees + step) * setupCtx.starkInfo.starkStruct.nQueries * setupCtx.starkInfo.maxProofBuffSize], step + 1, setupCtx.starkInfo.starkStruct.logDomainSizes[step + 1], friQueries_gpu, setupCtx.starkInfo.starkStruct.nQueries, starks.treesFRI[step], stream);
            }
        });
        TimerStopCategoryGPU(timer, FRI);
    }
    TimerStopGPU(timer, STARK_STEP_FRI);

    TimerStartCategoryGPU(timer, SET_PROOF);
    setProof(setupCtx, (Goldilocks::Element *)d_aux_trace, (Goldilocks::Element *)d_const_tree, proof_buffer_pinned, stream);
    TimerStopCategoryGPU(timer, SET_PROOF);

    TimerStopGPU(timer, STARK_GPU_PROOF);
}

#endif