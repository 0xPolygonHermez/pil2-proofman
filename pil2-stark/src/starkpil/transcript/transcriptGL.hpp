#ifndef TRANSCRIPT_CLASS
#define TRANSCRIPT_CLASS

#include <memory>
#include <vector>
#include "goldilocks_base_field.hpp"
#include "goldilocks_cubic_extension.hpp"
#include "starks_api_internal.hpp"
#include "poseidon_goldilocks.hpp"
#include "poseidon2_goldilocks.hpp"
#include "blake3_core.hpp"
#include "zklog.hpp"

// One commitment hash's Fiat-Shamir construction. TranscriptGL picks it once, at construction.
class TranscriptBackendGL
{
public:
    virtual ~TranscriptBackendGL() = default;
    virtual void absorb(Goldilocks::Element input) = 0;
    // The next challenge word.
    virtual Goldilocks::Element squeeze() = 0;
    // The first nOutputs words of the state; does not consume.
    virtual void state(Goldilocks::Element *output, uint64_t nOutputs) = 0;
};

// Poseidon1/Poseidon2: a sponge of width 4 * arity, rate 4 * (arity - 1).
class SpongeTranscriptGL : public TranscriptBackendGL
{
    HashFamily family;
    uint32_t arity;
    uint32_t stateSize, pendingSize, outSize;
    std::vector<Goldilocks::Element> st, pending, out, inputs;
    uint32_t pendingCursor = 0, outCursor = 0;

    void updateState();

public:
    SpongeTranscriptGL(HashFamily family, uint32_t arity);
    void absorb(Goldilocks::Element input) override;
    Goldilocks::Element squeeze() override;
    void state(Goldilocks::Element *output, uint64_t nOutputs) override;
};

// blake3: the transcript is blake3(canonical-LE stream) and challenges come from its XOF.
class Blake3TranscriptGL : public TranscriptBackendGL
{
    blake3core::Hasher b3;
    uint64_t xof[8];
    uint32_t offset = 0;  // words consumed from xof
    uint32_t ob = 0;      // which XOF output block xof holds
    bool xofValid = false;

public:
    Blake3TranscriptGL() { b3.init(); }
    void absorb(Goldilocks::Element input) override;
    Goldilocks::Element squeeze() override;
    void state(Goldilocks::Element *output, uint64_t nOutputs) override;
};

class TranscriptGL
{
    std::unique_ptr<TranscriptBackendGL> backend;

public:
    TranscriptGL(uint64_t arity);

    void put(Goldilocks::Element *input, uint64_t size);
    void getField(uint64_t *output);
    void getState(Goldilocks::Element* output);
    void getState(Goldilocks::Element* output, uint64_t nOutputs);
    void getPermutations(uint64_t *res, uint64_t n, uint64_t nBits);
};

#endif
