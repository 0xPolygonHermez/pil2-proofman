#include "build_const_tree.hpp"
#include <string>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <fstream>
#include <filesystem>
#include <cstdint>

using namespace std;
using json = nlohmann::json;

void buildConstTree(const string constFile, const string starkInfoFile, const string constTreeFile, const string verKeyFile, uint64_t *outRoot)
{
    TimerStart(BUILD_CONST_TREE);

    json starkInfoJson;
    file2json(starkInfoFile, starkInfoJson);

    uint64_t lastLevelVerification = starkInfoJson["starkStruct"]["lastLevelVerification"];
    uint64_t nBits = starkInfoJson["starkStruct"]["nBits"];
    uint64_t nBitsExt = starkInfoJson["starkStruct"]["nBitsExt"];
    uint64_t N = 1 << nBits;
    uint64_t NExtended = 1 << nBitsExt;
    uint64_t nPols = starkInfoJson["nConstants"];
    std::string verificationHashType = starkInfoJson["starkStruct"]["verificationHashType"];
    uint64_t arity = starkInfoJson["starkStruct"]["merkleTreeArity"];
    bool custom = starkInfoJson["starkStruct"]["merkleTreeCustom"].get<bool>();
    if (verificationHashType != "GL") {
        throw runtime_error("Invalid Hash Type: " + verificationHashType);
    }
    uintmax_t constPolsSize = nPols * sizeof(Goldilocks::Element) * N;
    
    TimerStart(LOADING_CONST_POLS);
    Goldilocks::Element *pConstPols = (Goldilocks::Element *)loadFileParallel(constFile, constPolsSize);
    Goldilocks::Element *pConstPolsExt = new Goldilocks::Element[NExtended * nPols];
    TimerStopAndLog(LOADING_CONST_POLS);

    TimerStart(EXTEND_CONST_POLS);
    NTT_Goldilocks ntt(N);
    ntt.LDE(pConstPolsExt, pConstPols, NExtended, N, nPols);
    TimerStopAndLog(EXTEND_CONST_POLS);

    // loadFileParallel's allocating overload returns malloc'd memory (utils.cpp),
    // so this must be free(). munmap() here unmapped whole pages out from under
    // glibc's arena -- destroying neighbouring live allocations and malloc's own
    // metadata -- which crashed a later, unrelated allocation.
    free(pConstPols);

    TimerStart(MERKELIZE_CONST_TREE);
    Goldilocks::Element root[4];
    MerkleTreeGL mt(arity, lastLevelVerification, custom, NExtended, nPols);
    Goldilocks::Element *buffNodes = new Goldilocks::Element[mt.numNodes];
    mt.setSource(pConstPolsExt);
    mt.setNodes(buffNodes);
    mt.merkelize();
    mt.getRoot(root);
    TimerStopAndLog(MERKELIZE_CONST_TREE);

    if (outRoot) {
        outRoot[0] = Goldilocks::toU64(root[0]);
        outRoot[1] = Goldilocks::toU64(root[1]);
        outRoot[2] = Goldilocks::toU64(root[2]);
        outRoot[3] = Goldilocks::toU64(root[3]);
    }

    TimerStart(GENERATING_FILES);

    if (verKeyFile != "") {
        json value;
        value[0] = Goldilocks::toU64(root[0]);
        value[1] = Goldilocks::toU64(root[1]);
        value[2] = Goldilocks::toU64(root[2]);
        value[3] = Goldilocks::toU64(root[3]);
        json2file(value, verKeyFile);
    }

    // ConstTree
    if(constTreeFile != "") {
       mt.writeFile(constTreeFile);
    }

    TimerStopAndLog(GENERATING_FILES);

    // setNodes leaves isNodesAllocated false, so ~MerkleTreeGL does not
    // free this; without the delete the whole node buffer leaks per call.
    delete[] buffNodes;

    delete[] pConstPolsExt;
    TimerStopAndLog(BUILD_CONST_TREE);
}