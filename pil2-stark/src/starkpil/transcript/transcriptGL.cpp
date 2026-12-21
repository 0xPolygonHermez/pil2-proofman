#include "transcriptGL.hpp"
#include "blake3_goldilocks.hpp"
#include "math.h"

void TranscriptGL::put(Goldilocks::Element *input, uint64_t size)
{
    if (size == 0) return;   // an empty put leaves the XOF position untouched
    for (uint64_t i = 0; i < size; i++)
    {
        const uint64_t w = Goldilocks::toU64(input[i]);
        b3.absorb(&w, 1);
    }
    b3_xof_valid = false;   // the stream changed; old XOF material is stale
    b3_offset = 0;
    b3_ob = 0;
}

void TranscriptGL::getField(uint64_t* output)
{
    for (int i = 0; i < 3; i++)
    {
        Goldilocks::Element val = getFields1();
        output[i] = val.fe;
    }
}

void TranscriptGL::getState(Goldilocks::Element* output) {
    getState(output, HASH_SIZE);
}

void TranscriptGL::getState(Goldilocks::Element* output, uint64_t nOutputs) {
    // The BLAKE3 digest so far; does not consume.
    if (nOutputs > 8) {
        zklog.error("TranscriptGL::getState: blake3 yields at most 8 words per XOF block");
        exitProcess();
        exit(-1);
    }
    uint64_t xof[8];
    b3.finalize_xof(0, xof);
    for (uint64_t i = 0; i < nOutputs; ++i)
        output[i] = Goldilocks::fromU64(xof[i]);
}

Goldilocks::Element TranscriptGL::getFields1()
{
    // A refill advances only the output-block counter; the root is unchanged.
    if (!b3_xof_valid)
    {
        b3_ob = 0;
        b3.finalize_xof(b3_ob, b3_xof);
        b3_offset = 0;
        b3_xof_valid = true;
    }
    else if (b3_offset == 8)
    {
        ++b3_ob;
        b3.finalize_xof(b3_ob, b3_xof);
        b3_offset = 0;
    }
    return Goldilocks::fromU64(b3_xof[b3_offset++]);
}

void TranscriptGL::getPermutations(uint64_t *res, uint64_t n, uint64_t nBits)
{
    uint64_t totalBits = n * nBits;

    uint64_t NFields = floor((float)(totalBits - 1) / 63) + 1;
    Goldilocks::Element fields[NFields];

    for (uint64_t i = 0; i < NFields; i++)
    {
        fields[i] = getFields1();
    }
    
    uint64_t curField = 0;
    uint64_t curBit = 0;
    for (uint64_t i = 0; i < n; i++)
    {
        uint64_t a = 0;
        for (uint64_t j = 0; j < nBits; j++)
        {
            uint64_t bit = (Goldilocks::toU64(fields[curField]) >> curBit) & 1;
            if (bit)
                a = a + (1 << j);
            curBit++;
            if (curBit == 63)
            {
                curBit = 0;
                curField++;
            }
        }
        res[i] = a;
    }
}