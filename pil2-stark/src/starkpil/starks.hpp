#ifndef STARKS_HPP
#define STARKS_HPP

#include <algorithm>
#include <cmath>
#include "utils.hpp"
#include "timer.hpp"
#include "const_pols.hpp"
#include "proof_stark.hpp"
#include "fri.hpp"
#include "transcriptGL.hpp"
#include "steps.hpp"
#include "zklog.hpp"
#include "merkleTreeBN128.hpp"
#include "transcriptBN128.hpp"
#include "exit_process.hpp"
#include "expressions_bin.hpp"
#include "expressions_pack.hpp"
#include "hints.hpp"
#include "deep.hpp"

class gl64_t;
struct DeviceCommitBuffers;

template <typename ElementType>
class Starks
{
public:
    SetupCtx& setupCtx;
    using TranscriptType = std::conditional_t<std::is_same<ElementType, Goldilocks::Element>::value, TranscriptGL, TranscriptBN128>;
    using MerkleTreeType = std::conditional_t<std::is_same<ElementType, Goldilocks::Element>::value, MerkleTreeGL, MerkleTreeBN128>;

    MerkleTreeType **treesGL;
    MerkleTreeType **treesFRI;
    uint64_t nTreesFRI;

public:
    Starks(SetupCtx& setupCtx_,Goldilocks::Element *pConstPolsExtendedTreeAddress, Goldilocks::Element *pConstPolsCustomCommitsTree, bool allocateTrees, bool allocateNodes) : setupCtx(setupCtx_)                    
    {

        uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;
        uint64_t NExtended = 1 << setupCtx.starkInfo.starkStruct.nBitsExt;

        treesGL = new MerkleTreeType*[setupCtx.starkInfo.nStages + setupCtx.starkInfo.customCommits.size() + 2];
        if (!setupCtx.starkInfo.hasConstants()) {
            treesGL[setupCtx.starkInfo.nStages + 1] = nullptr;
        } else if (pConstPolsExtendedTreeAddress != nullptr) {
            treesGL[setupCtx.starkInfo.nStages + 1] = new MerkleTreeType(setupCtx.starkInfo.starkStruct.merkleTreeArity, setupCtx.starkInfo.starkStruct.lastLevelVerification, setupCtx.starkInfo.starkStruct.merkleTreeCustom, pConstPolsExtendedTreeAddress, NExtended, setupCtx.starkInfo.nConstants);
        } else {
            treesGL[setupCtx.starkInfo.nStages + 1] = new MerkleTreeType(setupCtx.starkInfo.starkStruct.merkleTreeArity,  setupCtx.starkInfo.starkStruct.lastLevelVerification, setupCtx.starkInfo.starkStruct.merkleTreeCustom, NExtended, setupCtx.starkInfo.nConstants, allocateTrees, allocateNodes);
        }
        for (uint64_t i = 0; i < setupCtx.starkInfo.nStages + 1; i++)
        {
            std::string section = "cm" + to_string(i + 1);
            uint64_t nCols = setupCtx.starkInfo.mapSectionsN[section];
            treesGL[i] = new MerkleTreeType(setupCtx.starkInfo.starkStruct.merkleTreeArity, setupCtx.starkInfo.starkStruct.lastLevelVerification, setupCtx.starkInfo.starkStruct.merkleTreeCustom, NExtended, nCols, allocateTrees, allocateNodes);
        }

        for(uint64_t i = 0; i < setupCtx.starkInfo.customCommits.size(); i++) {
            uint64_t nCols = setupCtx.starkInfo.mapSectionsN[setupCtx.starkInfo.customCommits[i].name + "0"];
            treesGL[setupCtx.starkInfo.nStages + 2 + i] = new MerkleTreeType(setupCtx.starkInfo.starkStruct.merkleTreeArity, setupCtx.starkInfo.starkStruct.lastLevelVerification, setupCtx.starkInfo.starkStruct.merkleTreeCustom, NExtended, nCols, allocateTrees, allocateNodes);
            if (pConstPolsCustomCommitsTree != nullptr) {        
                treesGL[setupCtx.starkInfo.nStages + 2 + i]->setSource(&pConstPolsCustomCommitsTree[N * nCols]);
                ElementType *nodes = (ElementType *)&pConstPolsCustomCommitsTree[(N + NExtended) * nCols];
                treesGL[setupCtx.starkInfo.nStages + 2 + i]->setNodes(nodes);
            }
        }

        // FRI's folded-oracle trees. STIR's prover owns its oracles, so it needs none here.
        nTreesFRI = setupCtx.starkInfo.starkStruct.lowDegreeTest == LowDegreeTestKind::FRI
                        ? setupCtx.starkInfo.numLowDegreeTestTrees()
                        : 0;
        treesFRI = new MerkleTreeType*[nTreesFRI];
        for(uint64_t step = 0; step < nTreesFRI; ++step) {
            uint64_t nGroups = 1 << setupCtx.starkInfo.starkStruct.logDomainSizes[step + 1];
            uint64_t groupSize = (1 << setupCtx.starkInfo.starkStruct.logDomainSizes[step]) / nGroups;

            treesFRI[step] = new MerkleTreeType(setupCtx.starkInfo.starkStruct.merkleTreeArity, setupCtx.starkInfo.starkStruct.lastLevelVerification, setupCtx.starkInfo.starkStruct.merkleTreeCustom, nGroups, groupSize * FIELD_EXTENSION, allocateTrees, allocateNodes);
        }
    };
    ~Starks()
    {
        for (uint i = 0; i < setupCtx.starkInfo.nStages + setupCtx.starkInfo.customCommits.size() + 2; i++)
        {
            delete treesGL[i];
        }
        delete[] treesGL;

        for (uint64_t i = 0; i < nTreesFRI; i++)
        {
            delete treesFRI[i];
        }
        delete[] treesFRI;
    };
    
    void extendAndMerkelizeCustomCommit(uint64_t commitId, uint64_t step, Goldilocks::Element *buffer, FRIProof<ElementType> &proof, Goldilocks::Element *pBuffHelper, NTT_Goldilocks &ntt);
    void extendAndMerkelize(uint64_t step, Goldilocks::Element *trace, Goldilocks::Element *buffer, FRIProof<ElementType> &proof, NTT_Goldilocks &ntt, Goldilocks::Element* pBuffHelper = nullptr);

    void commitStage(uint64_t step, Goldilocks::Element *trace, Goldilocks::Element *buffer, FRIProof<ElementType> &proof, NTT_Goldilocks &ntt, Goldilocks::Element* pBuffHelper = nullptr);
    void computeQ(uint64_t step, Goldilocks::Element *buffer, FRIProof<ElementType> &proof, NTT_Goldilocks &nttExtended, Goldilocks::Element* pBuffHelper = nullptr);
    
    void calculateImPolsExpressions(uint64_t step, StepsParams& params, ExpressionsCtx& expressionsCtx);
    void calculateQuotientPolynomial(StepsParams& params, ExpressionsCtx& expressionsCtx);
    void calculateDeepPolynomial(StepsParams& params, ExpressionsCtx& expressionsCtx);

    void computeLEv(Goldilocks::Element *xiChallenge, Goldilocks::Element *LEv, NTT_Goldilocks &ntt);
    void computeEvals(StepsParams &params, Goldilocks::Element *LEv, FRIProof<ElementType> &proof);

    void calculateHash(ElementType* hash, Goldilocks::Element* buffer, uint64_t nElements);

    void addTranscriptGL(TranscriptType &transcript, Goldilocks::Element* buffer, uint64_t nElements);
    void addTranscript(TranscriptType &transcript, ElementType* buffer, uint64_t nElements);
    void getChallenge(TranscriptType &transcript, Goldilocks::Element& challenge);

    // Following function are created to be used by the ffi interface
    void ffi_treesGL_get_root(uint64_t index, ElementType *dst);

    void evmap(StepsParams& params, Goldilocks::Element *LEv);
};

template <typename ElementType>
void Starks<ElementType>::extendAndMerkelizeCustomCommit(uint64_t commitId, uint64_t step, Goldilocks::Element *buffer, FRIProof<ElementType> &proof, Goldilocks::Element *pBuffHelper, NTT_Goldilocks &ntt)
{   
    uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;
    uint64_t NExtended = 1 << setupCtx.starkInfo.starkStruct.nBitsExt;

    std::string section = setupCtx.starkInfo.customCommits[commitId].name + to_string(step);
    uint64_t nCols = setupCtx.starkInfo.mapSectionsN[section];
    Goldilocks::Element *pBuff = &buffer[setupCtx.starkInfo.mapOffsets[make_pair(section, false)]];
    Goldilocks::Element *pBuffExtended = &buffer[setupCtx.starkInfo.mapOffsets[make_pair(section, true)]];

    if(pBuffHelper != nullptr) {
        ntt.LDE(pBuffExtended, pBuff, NExtended, N, nCols, pBuffHelper);
    } else {
        ntt.LDE(pBuffExtended, pBuff, NExtended, N, nCols);
    }
    
    uint64_t pos = setupCtx.starkInfo.nStages + 2 + commitId;
    treesGL[pos]->setSource(pBuffExtended);
    if(setupCtx.starkInfo.starkStruct.verificationHashType == "GL") {
        Goldilocks::Element *pBuffNodesGL = &buffer[(N + NExtended) * nCols];
        ElementType *pBuffNodes = (ElementType *)pBuffNodesGL;
        treesGL[pos]->setNodes(pBuffNodes);
    }
    treesGL[pos]->merkelize();
    treesGL[pos]->getRoot(&proof.proof.roots[pos - 1][0]);
    treesGL[pos]->getLevel(&proof.proof.last_levels[pos - 1][0]);
}

template <typename ElementType>
void Starks<ElementType>::extendAndMerkelize(uint64_t step, Goldilocks::Element *trace, Goldilocks::Element *aux_trace, FRIProof<ElementType> &proof, NTT_Goldilocks &ntt, Goldilocks::Element *pBuffHelper)
{   
    uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;
    uint64_t NExtended = 1 << setupCtx.starkInfo.starkStruct.nBitsExt;

    std::string section = "cm" + to_string(step);  
    uint64_t nCols = setupCtx.starkInfo.mapSectionsN["cm" + to_string(step)];
    
    Goldilocks::Element *pBuff = step == 1 ? trace : &aux_trace[setupCtx.starkInfo.mapOffsets[make_pair(section, false)]];
    Goldilocks::Element *pBuffExtended = &aux_trace[setupCtx.starkInfo.mapOffsets[make_pair(section, true)]];

    if(pBuffHelper != nullptr) {
        ntt.LDEBlocked(pBuffExtended, pBuff, NExtended, N, nCols, pBuffHelper);
    } else {
        std::vector<Goldilocks::Element> scratch(NTT_Goldilocks::LDEBlockedScratchSize(NExtended, nCols));
        ntt.LDEBlocked(pBuffExtended, pBuff, NExtended, N, nCols, scratch.data());
    }
    
    treesGL[step - 1]->setSource(pBuffExtended);
    if(setupCtx.starkInfo.starkStruct.verificationHashType == "GL") {
        Goldilocks::Element *pBuffNodesGL = &aux_trace[setupCtx.starkInfo.mapOffsets[make_pair("mt" + to_string(step), true)]];
        ElementType *pBuffNodes = (ElementType *)pBuffNodesGL;
        treesGL[step - 1]->setNodes(pBuffNodes);
    }
    treesGL[step - 1]->merkelize();
    treesGL[step - 1]->getRoot(&proof.proof.roots[step - 1][0]);
    treesGL[step - 1]->getLevel(&proof.proof.last_levels[step - 1][0]);
}

template <typename ElementType>
void Starks<ElementType>::commitStage(uint64_t step, Goldilocks::Element *trace, Goldilocks::Element *aux_trace, FRIProof<ElementType> &proof,  NTT_Goldilocks &ntt, Goldilocks::Element* pBuffHelper)
{  

    if (step <= setupCtx.starkInfo.nStages)
    {
        extendAndMerkelize(step, trace, aux_trace, proof, ntt, pBuffHelper);
    }
    else
    {
        computeQ(step, aux_trace, proof, ntt, pBuffHelper);
    }
}

template <typename ElementType>
void Starks<ElementType>::computeQ(uint64_t step, Goldilocks::Element *buffer, FRIProof<ElementType> &proof, NTT_Goldilocks &nttExtended, Goldilocks::Element *pBuffHelper)
{
    uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;
    uint64_t NExtended = 1 << setupCtx.starkInfo.starkStruct.nBitsExt;

    std::string section = "cm" + to_string(setupCtx.starkInfo.nStages + 1);
    uint64_t nCols = setupCtx.starkInfo.mapSectionsN["cm" + to_string(setupCtx.starkInfo.nStages + 1)];
    Goldilocks::Element *cmQ = &buffer[setupCtx.starkInfo.mapOffsets[make_pair(section, true)]];
    
    if(pBuffHelper != nullptr) {
        nttExtended.INTT(&buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)]], &buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)]], NExtended, setupCtx.starkInfo.qDim, pBuffHelper);
    } else {
        nttExtended.INTT(&buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)]], &buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)]], NExtended, setupCtx.starkInfo.qDim);
    }

    Goldilocks::Element S[setupCtx.starkInfo.qDeg];
    Goldilocks::Element shiftIn = Goldilocks::exp(Goldilocks::inv(Goldilocks::shift()), N);
    S[0] = Goldilocks::one();
    for(uint64_t i = 1; i < setupCtx.starkInfo.qDeg; i++) {
        S[i] = Goldilocks::mul(S[i - 1], shiftIn);
    }

#pragma omp parallel for collapse(2)
    for (uint64_t p = 0; p < setupCtx.starkInfo.qDeg; p++)
    {   
        for(uint64_t i = 0; i < N; i++)
        { 
            Goldilocks3::mul((Goldilocks3::Element &)cmQ[(i * setupCtx.starkInfo.qDeg + p) * FIELD_EXTENSION], (Goldilocks3::Element &)buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)] + (p * N + i) * FIELD_EXTENSION], S[p]);
        }
    }

#pragma omp parallel for
    for(uint64_t i = 0; i < (NExtended - N) * setupCtx.starkInfo.qDeg * setupCtx.starkInfo.qDim; ++i) {
        cmQ[N * setupCtx.starkInfo.qDeg * setupCtx.starkInfo.qDim + i] = Goldilocks::zero();
    }
    if(pBuffHelper != nullptr) {
        nttExtended.NTT(cmQ, cmQ, NExtended, nCols, pBuffHelper);
    } else {
        nttExtended.NTT(cmQ, cmQ, NExtended, nCols);
    }

    treesGL[step - 1]->setSource(&buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("cm" + to_string(step), true)]]);
    if(setupCtx.starkInfo.starkStruct.verificationHashType == "GL") {
        Goldilocks::Element *pBuffNodesGL = &buffer[setupCtx.starkInfo.mapOffsets[std::make_pair("mt" + to_string(step), true)]];
        ElementType *pBuffNodes = (ElementType *)pBuffNodesGL;
        treesGL[step - 1]->setNodes(pBuffNodes);
    }
    
    treesGL[step - 1]->merkelize();
    treesGL[step - 1]->getRoot(&proof.proof.roots[step - 1][0]);
    treesGL[step - 1]->getLevel(&proof.proof.last_levels[step - 1][0]);
    
}


// Opening 0's Lagrange vector L_i(z), z = xi / s: the INTT of the powers of z.
template <typename ElementType>
void Starks<ElementType>::computeLEv(Goldilocks::Element *xiChallenge, Goldilocks::Element *LEv, NTT_Goldilocks &ntt) {
    uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;

    Goldilocks3::Element z;
    Goldilocks3::mul(z, (Goldilocks3::Element &)xiChallenge[0], Goldilocks::inv(Goldilocks::shift()));

    #pragma omp parallel for
    for (uint64_t k = 0; k < N; k += 4096)
    {
        Goldilocks3::pow((Goldilocks3::Element &)(LEv[k * FIELD_EXTENSION]), z, k);
        for (uint64_t j = k + 1; j < std::min(k + 4096, N); ++j) {
            Goldilocks3::mul((Goldilocks3::Element &)(LEv[j * FIELD_EXTENSION]), (Goldilocks3::Element &)(LEv[(j - 1) * FIELD_EXTENSION]), z);
        }
    }

    ntt.INTT(&LEv[0], &LEv[0], N, FIELD_EXTENSION);
}


template <typename ElementType>
void Starks<ElementType>::computeEvals(StepsParams &params, Goldilocks::Element *LEv, FRIProof<ElementType> &proof)
{
    evmap(params, LEv);
}

// Every opening point is z w^o, so L_j(z w^o) = L_{j-o}(z) and p(xi w^o) = SUM_k L_k(z) * p[(k + o) mod N].
template <typename ElementType>
void Starks<ElementType>::evmap(StepsParams& params, Goldilocks::Element *LEv)
{
    uint64_t extendBits = setupCtx.starkInfo.starkStruct.nBitsExt - setupCtx.starkInfo.starkStruct.nBits;
    u_int64_t size_eval = setupCtx.starkInfo.evMap.size();

    uint64_t N = 1 << setupCtx.starkInfo.starkStruct.nBits;
    
    uint64_t dims[size_eval];
    uint64_t strides[size_eval];
    uint64_t shifts[size_eval];
    Goldilocks::Element *pointers[size_eval];
    for (uint64_t i = 0; i < size_eval; i++)
    {
        EvMap ev = setupCtx.starkInfo.evMap[i];
        string type = ev.type == EvMap::eType::cm ? "cm" : ev.type == EvMap::eType::custom ? "custom" : "fixed";
        Goldilocks::Element *pAddress = type == "cm" ? params.aux_trace : type == "custom"
            ? params.pCustomCommitsFixed
            : params.pConstPolsExtendedTreeAddress;
        PolMap polInfo = type == "cm" ? setupCtx.starkInfo.cmPolsMap[ev.id] : type == "custom" ? setupCtx.starkInfo.customCommitsMap[ev.commitId][ev.id] : setupCtx.starkInfo.constPolsMap[ev.id];
        dims[i] = polInfo.dim;
        std::string stage = type == "cm" ? "cm" + to_string(polInfo.stage) : type == "custom" ? setupCtx.starkInfo.customCommits[polInfo.commitId].name + "0" : "const";
        uint64_t nCols = setupCtx.starkInfo.mapSectionsN[stage];
        uint64_t offset = setupCtx.starkInfo.mapOffsets[std::make_pair(stage, true)] + polInfo.stagePos;
        pointers[i] = &pAddress[offset];
        strides[i] = nCols;
        shifts[i] = (uint64_t)ev.prime & (N - 1);
    }

    int num_threads = omp_get_max_threads();
    int size_thread = size_eval * FIELD_EXTENSION;
    // Per-thread partial sums: a few MB at most, so local rather than a region of the prover buffer.
    std::vector<Goldilocks::Element> evals_acc_buf(num_threads * size_thread, Goldilocks::zero());
    Goldilocks::Element *evals_acc = evals_acc_buf.data();

#pragma omp parallel
    {
        int thread_idx = omp_get_thread_num();
        Goldilocks::Element *evals_acc_thread = &evals_acc[thread_idx * size_thread];
#pragma omp for
        for (uint64_t k = 0; k < N; k++)
        {
            Goldilocks3::Element &L = (Goldilocks3::Element &)LEv[k * FIELD_EXTENSION];
            for (uint64_t i = 0; i < size_eval; i++)
            {
                uint64_t row = ((k + shifts[i]) & (N - 1)) << extendBits;
                Goldilocks3::Element res;
                if (dims[i] == 1) {
                    Goldilocks3::mul(res, L, pointers[i][row*strides[i]]);
                } else {
                    Goldilocks3::mul(res, L, (Goldilocks3::Element &)(pointers[i][row*strides[i]]));
                }
                Goldilocks3::add((Goldilocks3::Element &)(evals_acc_thread[i * FIELD_EXTENSION]), (Goldilocks3::Element &)(evals_acc_thread[i * FIELD_EXTENSION]), res);
            }
        }
#pragma omp for
        for (uint64_t i = 0; i < size_eval; ++i)
        {
            Goldilocks3::Element sum = { Goldilocks::zero(), Goldilocks::zero(), Goldilocks::zero() };
            for (int k = 0; k < num_threads; ++k)
            {
                Goldilocks3::add(sum, sum, (Goldilocks3::Element &)(evals_acc[k * size_thread + i * FIELD_EXTENSION]));
            }
            std::memcpy((Goldilocks3::Element &)(params.evals[i * FIELD_EXTENSION]), sum, FIELD_EXTENSION * sizeof(Goldilocks::Element));
        }
    }
}

template <typename ElementType>
void Starks<ElementType>::getChallenge(TranscriptType &transcript, Goldilocks::Element &challenge)
{
    transcript.getField((uint64_t *)&challenge);
}

template <typename ElementType>
void Starks<ElementType>::calculateHash(ElementType* hash, Goldilocks::Element* buffer, uint64_t nElements) {
    TranscriptType transcriptHash(setupCtx.starkInfo.starkStruct.transcriptArity, setupCtx.starkInfo.starkStruct.merkleTreeCustom);
    transcriptHash.put(buffer, nElements);
    transcriptHash.getState(hash);
};

template <typename ElementType>
void Starks<ElementType>::addTranscriptGL(TranscriptType &transcript, Goldilocks::Element *buffer, uint64_t nElements)
{
    transcript.put(buffer, nElements);
};

template <typename ElementType>
void Starks<ElementType>::addTranscript(TranscriptType &transcript, ElementType *buffer, uint64_t nElements)
{
    transcript.put(buffer, nElements);
};

template <typename ElementType>
void Starks<ElementType>::ffi_treesGL_get_root(uint64_t index, ElementType *dst)
{
    treesGL[index]->getRoot(dst);
}

template <typename ElementType>
void Starks<ElementType>::calculateImPolsExpressions(uint64_t step, StepsParams &params, ExpressionsCtx &expressionsCtx) {
    uint64_t domainSize = (1 << setupCtx.starkInfo.starkStruct.nBits);
    std::vector<Dest> dests;
    for(uint64_t i = 0; i < setupCtx.starkInfo.cmPolsMap.size(); i++) {
        if(setupCtx.starkInfo.cmPolsMap[i].imPol && setupCtx.starkInfo.cmPolsMap[i].stage == step) {
            Goldilocks::Element* pAddress = setupCtx.starkInfo.cmPolsMap[i].stage == 1 ? params.trace : params.aux_trace;
            Dest destStruct(&pAddress[setupCtx.starkInfo.mapOffsets[std::make_pair("cm" + to_string(step), false)] + setupCtx.starkInfo.cmPolsMap[i].stagePos], domainSize, setupCtx.starkInfo.mapSectionsN["cm" + to_string(step)]);
            destStruct.addParams(setupCtx.starkInfo.cmPolsMap[i].expId, setupCtx.starkInfo.cmPolsMap[i].dim, false);
            
            expressionsCtx.calculateExpressions(params, destStruct, domainSize, false, false);
        }
    }
}

template <typename ElementType>
void Starks<ElementType>::calculateQuotientPolynomial(StepsParams &params, ExpressionsCtx &expressionsCtx) {
    expressionsCtx.calculateExpression(params, &params.aux_trace[setupCtx.starkInfo.mapOffsets[std::make_pair("q", true)]], setupCtx.starkInfo.cExpId);
}

template <typename ElementType>
void Starks<ElementType>::calculateDeepPolynomial(StepsParams &params, ExpressionsCtx &expressionsCtx) {
    using F3 = Goldilocks3;
    StarkInfo &si = setupCtx.starkInfo;
    const DeepTables &t = *si.deepTables;
    const DeepConsts c = deepConstants(t, params.challenges, params.evals, si.starkStruct.nBits);

    const uint64_t NExtended = 1 << si.starkStruct.nBitsExt;
    const uint64_t nOpenings = t.openings.size();
    const Goldilocks::Element *x = expressionsCtx.proverHelpers->x;
    Goldilocks::Element *f = &params.aux_trace[si.mapOffsets[std::make_pair("f", true)]];

    // Extended row-major buffers, point = row of the extended domain.
    const DeepSource src = deepSource(si, t, true, params.aux_trace, params.aux_trace,
                                      params.pConstPolsExtendedTreeAddress, params.pCustomCommitsFixed);

    constexpr uint64_t BLOCK = 256;
#pragma omp parallel
    {
    std::vector<F3::Element> denBuf(BLOCK * nOpenings); // heap: 0.6 MB at 97 openings vs a 2 MB Rust thread stack
    F3::Element *den = denBuf.data();
#pragma omp for
    for (uint64_t b = 0; b < NExtended; b += BLOCK) {
        const uint64_t n = std::min(BLOCK, NExtended - b);
        for (uint64_t i = 0; i < n; i++) deepDenominators(c, x[b + i], &den[i * nOpenings]);
        F3::batchInverse(den, den, n * nOpenings);
        for (uint64_t i = 0; i < n; i++) {
            const uint64_t r = b + i;
            deepEvalPoint(t, c, &den[i * nOpenings], src.at(r), *(F3::Element *)&f[r * FIELD_EXTENSION]);
        }
    }
    }

    for(uint64_t step = 0; step < nTreesFRI; ++step) { 
        Goldilocks::Element *src = &params.aux_trace[setupCtx.starkInfo.mapOffsets[std::make_pair("fri_" + to_string(step + 1), true)]];
        treesFRI[step]->setSource(src);

        if(setupCtx.starkInfo.starkStruct.verificationHashType == "GL") {
            Goldilocks::Element *pBuffNodesGL = &params.aux_trace[setupCtx.starkInfo.mapOffsets[std::make_pair("mt_fri_" + to_string(step + 1), true)]];
            ElementType *pBuffNodes = (ElementType *)pBuffNodesGL;
            treesFRI[step]->setNodes(pBuffNodes);
        }
    }
}


#endif // STARKS_H
