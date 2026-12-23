#ifndef TRANSCRIPT_CLASS
#define TRANSCRIPT_CLASS

#include "goldilocks_base_field.hpp"
#include "goldilocks_cubic_extension.hpp"
#include "starks_api_internal.hpp"
#include "blake3_goldilocks.hpp"  // HASH_SIZE
#include "blake3_core.hpp"
#include "sha256_core.hpp"
#include "keccak_core.hpp"
#include "stream_transcript.hpp"
#include "zklog.hpp"

// The transcript: the active family's hash of the canonical-LE stream, challenges from its XOF.
class TranscriptGL
{
private:
    Goldilocks::Element getFields1();

    StreamTranscript<blake3core::Hasher> b3;
    StreamTranscript<hashcore::Hasher<sha256core::Core>> sha256;
    StreamTranscript<hashcore::Hasher<keccakcore::Core>> keccak256;

    // Calls fn with the active family's transcript.
    template <class Fn>
    void withStream(Fn &&fn)
    {
        switch (get_hash_family()) {
            case HashFamily::Blake3: fn(b3); return;
            case HashFamily::Sha256: fn(sha256); return;
            case HashFamily::Keccak256: fn(keccak256); return;
            default: unsupportedHashFamily("TranscriptGL");
        }
    }

public:
    TranscriptGL()
    {
        b3.init();
        sha256.init();
        keccak256.init();
    }

    void put(Goldilocks::Element *input, uint64_t size);
    void getField(uint64_t *output);
    void getState(Goldilocks::Element* output);
    void getState(Goldilocks::Element* output, uint64_t nOutputs);
    void getPermutations(uint64_t *res, uint64_t n, uint64_t nBits);
};

#endif
