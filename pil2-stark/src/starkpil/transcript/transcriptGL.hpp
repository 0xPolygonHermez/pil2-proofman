#ifndef TRANSCRIPT_CLASS
#define TRANSCRIPT_CLASS

#include "goldilocks_base_field.hpp"
#include "goldilocks_cubic_extension.hpp"
#include "starks_api_internal.hpp"
#include "blake3_goldilocks.hpp"  // HASH_SIZE
#include "blake3_core.hpp"
#include "zklog.hpp"

// The blake3 transcript: blake3(canonical-LE stream), challenges from its XOF.
class TranscriptGL
{
private:
    Goldilocks::Element getFields1();

    blake3core::Hasher b3;
    uint64_t b3_xof[8];
    uint32_t b3_offset = 0;  // words consumed from b3_xof
    uint32_t b3_ob = 0;      // which XOF output block b3_xof holds
    bool b3_xof_valid = false;

public:
    TranscriptGL() { b3.init(); }

    void put(Goldilocks::Element *input, uint64_t size);
    void getField(uint64_t *output);
    void getState(Goldilocks::Element* output);
    void getState(Goldilocks::Element* output, uint64_t nOutputs);
    void getPermutations(uint64_t *res, uint64_t n, uint64_t nBits);
};

#endif
