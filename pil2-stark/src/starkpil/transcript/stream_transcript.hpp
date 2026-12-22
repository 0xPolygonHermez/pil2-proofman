#ifndef STREAM_TRANSCRIPT_HPP
#define STREAM_TRANSCRIPT_HPP

// Fiat-Shamir transcript of a hash family, compiled by both g++ and nvcc so the CPU and
// GPU transcripts are one implementation. The transcript is the hash H of everything absorbed
// so far, and challenges are read word by word from its XOF: a refill only advances the
// output-block index, and absorbing discards the unread words.
//
// H provides XOF_WORDS (words per XOF block, at most 8), init(), absorb(words, n) and
// finalize_xof(block, out) const. Block 0 starts with the digest of the stream.

#include <cstdint>

#if defined(__CUDACC__)
#define ST_HD __host__ __device__ __forceinline__
#define ST_UNROLL _Pragma("unroll")
#else
#define ST_HD inline
#define ST_UNROLL
#endif

template <class H>
struct StreamTranscript
{
    static constexpr uint32_t XOF_WORDS = H::XOF_WORDS;

    H h;
    uint64_t xof[8];
    uint32_t offset;  // words consumed from xof
    uint32_t ob;      // which output block xof holds
    uint32_t valid;   // xof reflects the absorbed stream

    ST_HD void init()
    {
        h.init();
        offset = 0;
        ob = 0;
        valid = 0;
    }

    // Words need not be canonical: H reduces them. Absorbing nothing leaves the stream, and so
    // the position in its XOF, as they were.
    ST_HD void absorb(const uint64_t *in, uint64_t n)
    {
        if (n == 0) return;
        h.absorb(in, (uint32_t)n);
        valid = 0;
        offset = 0;
        ob = 0;
    }

    ST_HD uint64_t next()
    {
        if (!valid)
        {
            ob = 0;
            h.finalize_xof(ob, xof);
            offset = 0;
            valid = 1;
        }
        else if (offset == XOF_WORDS)
        {
            ++ob;
            h.finalize_xof(ob, xof);
            offset = 0;
        }
        return xof[offset++];
    }

    // The first n <= XOF_WORDS words of block 0. Does not consume.
    ST_HD void state(uint64_t *out, uint64_t n) const
    {
        uint64_t x[8];
        h.finalize_xof(0, x);
        // Fixed bounds and a predicate: a loop to n would index x at run time and put it on the stack.
        ST_UNROLL
        for (uint32_t i = 0; i < XOF_WORDS; ++i)
            if (i < n) out[i] = x[i];
    }
};

#endif  // STREAM_TRANSCRIPT_HPP
