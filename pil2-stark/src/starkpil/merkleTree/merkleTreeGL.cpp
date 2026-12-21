#include "merkleTreeGL.hpp"
#include <cassert>
#include <algorithm> // std::max



MerkleTreeGL::MerkleTreeGL(uint64_t _arity, uint64_t _last_level_verification, uint64_t _height, uint64_t _width, bool allocateSource, bool allocateNodes) : height(_height), width(_width)
{
    arity = _arity;
    last_level_verification = _last_level_verification;
    numNodes = getNumNodes(height);

    if(allocateSource) {
        initSource();
    }

    if(allocateNodes) {
        initNodes();
    }
};

MerkleTreeGL::MerkleTreeGL(uint64_t _arity, uint64_t _last_level_verification, Goldilocks::Element *tree, uint64_t height_, uint64_t width_)
{
    width = width_;
    height = height_;
    source = tree;
    arity = _arity;
    last_level_verification = _last_level_verification;
    numNodes = getNumNodes(height);
    nodes = &tree[height * width];
};

MerkleTreeGL::~MerkleTreeGL()
{
    if(isSourceAllocated) {
        free(source);
    }
    
    if(isNodesAllocated) {
        free(nodes);
    }
}

uint64_t MerkleTreeGL::getNumSiblings() 
{
    return (arity - 1) * nFieldElements;
}

uint64_t MerkleTreeGL::getMerkleTreeWidth() 
{
    return width;
}

uint64_t MerkleTreeGL::getMerkleProofLength() {
    if(height > 1) {
        // Saturating: last_level_verification can exceed a short tree's depth.
        uint64_t levels = (uint64_t)ceil(std::log2(height) / std::log2(arity));
        return levels > last_level_verification ? levels - last_level_verification : 0;
    } 
    return 0;
}

uint64_t MerkleTreeGL::getMerkleProofSize() {
    return getMerkleProofLength() * (arity - 1) * nFieldElements;
}

uint64_t MerkleTreeGL::getNumNodes(uint64_t height)
{
    uint64_t numNodes = height;
    uint64_t nodesLevel = height;
    
    while (nodesLevel > 1) {
        uint64_t extraZeros = (arity - (nodesLevel % arity)) % arity;
        numNodes += extraZeros;
        uint64_t nextN = (nodesLevel + (arity - 1))/arity;        
        numNodes += nextN;
        nodesLevel = nextN;
    }


    return numNodes * nFieldElements;
}

void MerkleTreeGL::getLevel(Goldilocks::Element *level)
{
    if (last_level_verification != 0) {
        uint64_t n = height;
        uint64_t offset = 0;
        while (n > std::pow(arity, last_level_verification)) {
            n = (n + (arity - 1))/arity;
            offset += n * arity * nFieldElements;
        }

        std::memcpy(level, &nodes[offset], n * nFieldElements * sizeof(Goldilocks::Element));
        for (uint64_t i = n; i < std::pow(arity, last_level_verification); i++) {
            for (uint64_t j = 0; j < nFieldElements; j++) {
                level[i * nFieldElements + j] = Goldilocks::zero();
            }
        }
    }
}

void MerkleTreeGL::getRoot(Goldilocks::Element *root)
{
    std::memcpy(root, &nodes[numNodes - nFieldElements], nFieldElements * sizeof(Goldilocks::Element));
}


void MerkleTreeGL::setSource(Goldilocks::Element *_source)
{
    if(isSourceAllocated) {
        zklog.error("MerkleTreeGL: Source was allocated when initializing");
        exitProcess();
        exit(-1);
    }
    source = _source;
}

void MerkleTreeGL::setNodes(Goldilocks::Element *_nodes)
{
    if(isNodesAllocated) {
        zklog.error("MerkleTreeGL: Nodes were allocated when initializing");
        exitProcess();
        exit(-1);
    }
    nodes = _nodes;
}

void MerkleTreeGL::initSource() {
    source = (Goldilocks::Element *)malloc(height * width * sizeof(Goldilocks::Element));
    isSourceAllocated = true;
}

void MerkleTreeGL::initNodes() {
    nodes = (Goldilocks::Element *)malloc(numNodes * sizeof(Goldilocks::Element));
    isNodesAllocated = true;
}

Goldilocks::Element MerkleTreeGL::getElement(uint64_t idx, uint64_t subIdx)
{
    assert((idx > 0) || (idx < width));
    return source[idx * width + subIdx];
};

void MerkleTreeGL::getGroupProof(Goldilocks::Element *proof, uint64_t idx) {
    assert(idx < height);

    for (uint64_t i = 0; i < width; i++)
    {
        proof[i] = getElement(idx, i);
    }

    genMerkleProof(&proof[width], idx, 0, height);
}

void MerkleTreeGL::genMerkleProof(Goldilocks::Element *proof, uint64_t idx, uint64_t offset, uint64_t n)
{
    if ((last_level_verification == 0 && n == 1) || (last_level_verification > 0 && (n <= std::pow(arity, last_level_verification)))) return;
    
    uint64_t currIdx = idx % arity;
    uint64_t nextIdx = idx / arity;
    uint64_t si = idx - currIdx;

    Goldilocks::Element *proofPtr = proof;
    for (uint64_t i = 0; i < arity; i++)
    {
        if (i == currIdx) continue;  // Skip the current index
        std::memcpy(proofPtr, &nodes[(offset + (si + i)) * nFieldElements], nFieldElements * sizeof(Goldilocks::Element));
        proofPtr += nFieldElements;
    }
   
    // Compute new offset for parent level
    uint64_t nextN = (n + (arity - 1))/arity;
    genMerkleProof(&proof[(arity - 1) * nFieldElements], nextIdx, offset + nextN * arity, nextN);
}

bool MerkleTreeGL::verifyGroupProof(Goldilocks::Element* root, Goldilocks::Element* level, std::vector<std::vector<Goldilocks::Element>> &mp, uint64_t idx, std::vector<Goldilocks::Element> &v) {
    Goldilocks::Element value[4] = { Goldilocks::zero(), Goldilocks::zero(), Goldilocks::zero(), Goldilocks::zero() };

    withCpuHashFamily("MerkleTreeGL::verifyGroupProof", [&](auto *h) {
        std::remove_pointer_t<decltype(h)>::linearHash(value, v.data(), v.size());
    });

    uint64_t queryIdx = idx;
    calculateRootFromProof(value, mp, queryIdx, 0);

    if (last_level_verification == 0) {
        for(uint64_t i = 0; i < nFieldElements; ++i) {
            if(Goldilocks::toU64(value[i]) != Goldilocks::toU64(root[i])) {
                return false;
            }
        }
    } else {
        for(uint64_t i = 0; i < nFieldElements; ++i) {
            if(Goldilocks::toU64(value[i]) != Goldilocks::toU64(level[queryIdx * nFieldElements + i])) {
                return false;
            }
        }
    }

    return true;
}

void MerkleTreeGL::calculateRootFromProof(Goldilocks::Element (&value)[4], std::vector<std::vector<Goldilocks::Element>> &mp, uint64_t &idx, uint64_t offset) {
    if(offset == mp.size()) return;

    uint64_t currIdx = idx % arity;
    idx = idx / arity;

    // A node is the commitment hash's node function over its children.
    constexpr uint64_t maxArity = 4;
    if (arity > maxArity) {
        zklog.error("MerkleTreeGL::calculateRootFromProof: Unsupported arity (at most 4)");
        exitProcess();
        exit(-1);
    }
    Goldilocks::Element inputs[maxArity * 4];
    for (uint64_t i = 0; i < arity * nFieldElements; ++i) inputs[i] = Goldilocks::zero();
    uint64_t p = 0;
    for (uint64_t i = 0; i < arity; ++i) {
        if (i == currIdx) continue;
        std::memcpy(&inputs[i*nFieldElements], &mp[offset][nFieldElements * (p++)], nFieldElements * sizeof(Goldilocks::Element));
    }
    std::memcpy(&inputs[currIdx*nFieldElements], value, nFieldElements * sizeof(Goldilocks::Element));
    withCpuHashFamily("MerkleTreeGL::calculateRootFromProof", [&](auto *h) {
        std::remove_pointer_t<decltype(h)>::merkleNode(value, inputs, arity * nFieldElements);
    });

    calculateRootFromProof(value, mp, idx, offset + 1);
}


void MerkleTreeGL::merkelize()
{
    withCpuHashFamily("MerkleTreeGL::merkelize", [&](auto *h) {
        std::remove_pointer_t<decltype(h)>::merkletree(nodes, source, width, height, arity);
    });
}

void MerkleTreeGL::writeFile(std::string constTreeFile)
{
    ofstream fw(constTreeFile.c_str(), std::fstream::out | std::fstream::binary);
    uint64_t nodesOffset = width * height * sizeof(Goldilocks::Element);
    fw.close();
    writeFileParallel(constTreeFile, source, width * height * sizeof(Goldilocks::Element), 0);
    writeFileParallel(constTreeFile, nodes, numNodes * sizeof(Goldilocks::Element), nodesOffset);
}