#include "transcriptGL.hpp"
#include "blake3_goldilocks.hpp"
#include "math.h"

// ─── Poseidon sponge ─────────────────────────────────────────────────────────

SpongeTranscriptGL::SpongeTranscriptGL(HashFamily family, uint32_t arity)
    : family(family), arity(arity), stateSize(HASH_SIZE), pendingSize(4 * (arity - 1)), outSize(4 * arity),
      st(outSize, Goldilocks::zero()), pending(pendingSize, Goldilocks::zero()), out(outSize, Goldilocks::zero()),
      inputs(outSize)
{
}

void SpongeTranscriptGL::updateState()
{
    while (pendingCursor < pendingSize) {
        pending[pendingCursor] = Goldilocks::zero();
        pendingCursor++;
    }
    std::memcpy(inputs.data(), pending.data(), pendingSize * sizeof(Goldilocks::Element));
    std::memcpy(&inputs[pendingSize], st.data(), stateSize * sizeof(Goldilocks::Element));
    Goldilocks::Element *o = out.data(), *in = inputs.data();
    const bool p1 = family == HashFamily::Poseidon1;
    switch (arity) {
        case 2: p1 ? PoseidonGoldilocks<8>::permute((Goldilocks::Element(&)[8])*o, (const Goldilocks::Element(&)[8])*in, PoseidonMode::Scalar)
                   : Poseidon2Goldilocks<8>::permute((Goldilocks::Element(&)[8])*o, (const Goldilocks::Element(&)[8])*in, Poseidon2Mode::Scalar); break;
        case 3: p1 ? PoseidonGoldilocks<12>::permute((Goldilocks::Element(&)[12])*o, (const Goldilocks::Element(&)[12])*in, PoseidonMode::Scalar)
                   : Poseidon2Goldilocks<12>::permute((Goldilocks::Element(&)[12])*o, (const Goldilocks::Element(&)[12])*in, Poseidon2Mode::Scalar); break;
        case 4: p1 ? PoseidonGoldilocks<16>::permute((Goldilocks::Element(&)[16])*o, (const Goldilocks::Element(&)[16])*in, PoseidonMode::Scalar)
                   : Poseidon2Goldilocks<16>::permute((Goldilocks::Element(&)[16])*o, (const Goldilocks::Element(&)[16])*in, Poseidon2Mode::Scalar); break;
        default: zklog.error(std::string("SpongeTranscriptGL: ") + toString(family) + " supports arity 2, 3 or 4"); exitProcess(); exit(-1);
    }
    outCursor = outSize;
    std::fill(pending.begin(), pending.end(), Goldilocks::zero());
    pendingCursor = 0;
    std::copy(out.begin(), out.end(), st.begin());
}

void SpongeTranscriptGL::absorb(Goldilocks::Element input)
{
    pending[pendingCursor] = input;
    pendingCursor++;
    outCursor = 0;
    if (pendingCursor == pendingSize) updateState();
}

Goldilocks::Element SpongeTranscriptGL::squeeze()
{
    if (outCursor == 0) updateState();
    Goldilocks::Element res = out[(outSize - outCursor) % outSize];
    outCursor--;
    return res;
}

void SpongeTranscriptGL::state(Goldilocks::Element *output, uint64_t nOutputs)
{
    if (pendingCursor > 0) updateState();
    std::memcpy(output, st.data(), nOutputs * sizeof(Goldilocks::Element));
}

// ─── blake3 ──────────────────────────────────────────────────────────────────

void Blake3TranscriptGL::absorb(Goldilocks::Element input)
{
    const uint64_t w = Goldilocks::toU64(input);
    b3.absorb(&w, 1);
    xofValid = false;   // the stream changed; old XOF material is stale
    offset = 0;
    ob = 0;
}

Goldilocks::Element Blake3TranscriptGL::squeeze()
{
    // A refill advances only the output-block counter; the root is unchanged.
    if (!xofValid) {
        ob = 0;
        b3.finalize_xof(ob, xof);
        offset = 0;
        xofValid = true;
    } else if (offset == 8) {
        ++ob;
        b3.finalize_xof(ob, xof);
        offset = 0;
    }
    return Goldilocks::fromU64(xof[offset++]);
}

void Blake3TranscriptGL::state(Goldilocks::Element *output, uint64_t nOutputs)
{
    // The BLAKE3 digest so far; does not consume, as the sponge does not.
    if (nOutputs > 8) {
        zklog.error("TranscriptGL::getState: blake3 yields at most 8 words per XOF block");
        exitProcess();
        exit(-1);
    }
    uint64_t digest[8];
    b3.finalize_xof(0, digest);
    for (uint64_t i = 0; i < nOutputs; ++i) output[i] = Goldilocks::fromU64(digest[i]);
}

// ─── TranscriptGL ────────────────────────────────────────────────────────────

TranscriptGL::TranscriptGL(uint64_t arity)
{
    const HashFamily h = get_hash_family();
    switch (h) {
        case HashFamily::Poseidon1:
        case HashFamily::Poseidon2: backend = std::make_unique<SpongeTranscriptGL>(h, (uint32_t)arity); break;
        case HashFamily::Blake3:    backend = std::make_unique<Blake3TranscriptGL>(); break;
        default: zklog.error(std::string("TranscriptGL: no transcript for ") + toString(h)); exitProcess(); exit(-1);
    }
}

void TranscriptGL::put(Goldilocks::Element *input, uint64_t size)
{
    for (uint64_t i = 0; i < size; i++) backend->absorb(input[i]);
}

void TranscriptGL::getField(uint64_t* output)
{
    for (int i = 0; i < 3; i++) output[i] = backend->squeeze().fe;
}

void TranscriptGL::getState(Goldilocks::Element* output)
{
    backend->state(output, HASH_SIZE);
}

void TranscriptGL::getState(Goldilocks::Element* output, uint64_t nOutputs)
{
    backend->state(output, nOutputs);
}

void TranscriptGL::getPermutations(uint64_t *res, uint64_t n, uint64_t nBits)
{
    uint64_t totalBits = n * nBits;

    uint64_t NFields = floor((float)(totalBits - 1) / 63) + 1;
    Goldilocks::Element fields[NFields];

    for (uint64_t i = 0; i < NFields; i++) fields[i] = backend->squeeze();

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
